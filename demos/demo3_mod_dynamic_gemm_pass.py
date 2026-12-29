"""
Demo 3: Honest Crossover Test — Dynamic Token Routing (`Gather` -> `MLP` -> `Scatter-Add`)
==========================================================================================
Workload: Mixture-of-Depths (Raposo et al., DeepMind 2024) / Dynamic Token-Skipping Block
  - Router picks top-K tokens per sequence at runtime (`topk_idx` of shape `(BS, K)`).
  - `x_sel = torch.gather(x, 1, topk_idx_expanded)`
  - `h = w2(F.silu(w1(x_sel)))`
  - `out = torch.scatter_add(x, 1, topk_idx_expanded, h * weights)`

Why this demo is crucial for an HONEST research evaluation:
  - Here, eliminating `gather` and `scatter_add` requires replacing `cuBLAS` (`nn.Linear`) with
    indirect-I/O Triton GEMM kernels (`gather_gemm_silu` + `gemm_scatter_add`).
  - We test BOTH regimes (small/medium routed tokens vs. large compute-bound token batches) on H20
    so you can see WITH YOUR OWN EYES:
      1) Where indirect Virtual-Tensor GEMM BEATS `torch.compile` (`cuBLAS + gather + scatter_add`), AND
      2) Where `cuBLAS` catches up or beats naive Triton GEMM when compute FLOPs dominate (why a real
         compiler MUST have a cost/profitability guard!).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx
import triton
import triton.language as tl
from torch._inductor.compile_fx import compile_fx


@triton.jit
def _indirect_gather_gemm_silu_kernel(
    X_ptr, Idx_ptr, W1_ptr, Hid_ptr,
    M_PER_B, K_DIM, N_DIM,
    s_xb, s_xm, s_xk,
    s_ib, s_im,
    s_w1n, s_w1k,       # W1 is (N_DIM, K_DIM) from nn.Linear
    s_hb, s_hm, s_hn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_PER_B
    mask_n = offs_n < N_DIM

    # Dynamic Virtual Tensor Stage-1: indirect row lookup `phys_row = Idx[b, m]` (each row is contiguous!)
    phys_row = tl.load(Idx_ptr + pid_b * s_ib + offs_m * s_im, mask=mask_m, other=0)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K_DIM, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K_DIM
        x_ptrs = X_ptr + pid_b * s_xb + phys_row[:, None] * s_xm + offs_k[None, :] * s_xk
        w_ptrs = W1_ptr + offs_n[None, :] * s_w1n + offs_k[:, None] * s_w1k
        a = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    # Fused SiLU epilogue
    out = (acc * tl.sigmoid(acc)).to(Hid_ptr.dtype.element_ty)
    h_ptrs = Hid_ptr + pid_b * s_hb + offs_m[:, None] * s_hm + offs_n[None, :] * s_hn
    tl.store(h_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _indirect_gemm_scatter_add_kernel(
    Hid_ptr, W2_ptr, Gate_ptr, Idx_ptr, Out_ptr,
    M_PER_B, K_INTER, N_OUT,
    s_hb, s_hm, s_hk,
    s_w2n, s_w2k,       # W2 is (N_OUT, K_INTER) from nn.Linear
    s_gb, s_gm,
    s_ib, s_im,
    s_ob, s_om, s_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_PER_B
    mask_n = offs_n < N_OUT

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K_INTER, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K_INTER
        h_ptrs = Hid_ptr + pid_b * s_hb + offs_m[:, None] * s_hm + offs_k[None, :] * s_hk
        w_ptrs = W2_ptr + offs_n[None, :] * s_w2n + offs_k[:, None] * s_w2k
        a = tl.load(h_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)

    gate = tl.load(Gate_ptr + pid_b * s_gb + offs_m * s_gm, mask=mask_m, other=0.0).to(tl.float32)
    phys_row = tl.load(Idx_ptr + pid_b * s_ib + offs_m * s_im, mask=mask_m, other=0)

    # Dynamic Virtual Tensor Stage-3: fuse residual + scatter_add directly into `Out[b, topk_idx[b, m], :]`!
    # Since topk indices within a sequence are unique, no atomicAdd contention is needed!
    out_ptrs = Out_ptr + pid_b * s_ob + phys_row[:, None] * s_om + offs_n[None, :] * s_on
    prev = tl.load(out_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
    res = (prev + acc * gate[:, None]).to(Out_ptr.dtype.element_ty)
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


@torch.library.custom_op("dyn_vt::routed_mlp_virtual", mutates_args=())
def routed_mlp_virtual(
    x: torch.Tensor,          # (BS, S, D)
    topk_idx: torch.Tensor,   # (BS, K)
    gate_w: torch.Tensor,     # (BS, K, 1)
    w1: torch.Tensor,         # (FFN, D)
    w2: torch.Tensor,         # (D, FFN)
) -> torch.Tensor:
    BS, _, D = x.shape
    K = topk_idx.shape[1]
    FFN = w1.shape[0]

    hid = torch.empty((BS, K, FFN), device=x.device, dtype=x.dtype)
    out = x.clone()

    BM = 32 if K <= 64 else 64
    BN = 64
    BK = 64
    grid1 = (triton.cdiv(K, BM), triton.cdiv(FFN, BN), BS)
    _indirect_gather_gemm_silu_kernel[grid1](
        x, topk_idx, w1, hid,
        K, D, FFN,
        x.stride(0), x.stride(1), x.stride(2),
        topk_idx.stride(0), topk_idx.stride(1),
        w1.stride(0), w1.stride(1),
        hid.stride(0), hid.stride(1), hid.stride(2),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        num_warps=4, num_stages=3,
    )

    gw = gate_w.squeeze(-1)
    grid2 = (triton.cdiv(K, BM), triton.cdiv(D, BN), BS)
    _indirect_gemm_scatter_add_kernel[grid2](
        hid, w2, gw, topk_idx, out,
        K, FFN, D,
        hid.stride(0), hid.stride(1), hid.stride(2),
        w2.stride(0), w2.stride(1),
        gw.stride(0), gw.stride(1),
        topk_idx.stride(0), topk_idx.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        num_warps=4, num_stages=3,
    )
    return out


@routed_mlp_virtual.register_fake
def _(x, topk_idx, gate_w, w1, w2):
    return torch.empty_like(x)


# -----------------------------------------------------------------------------
# Automatic FX Pass: Match `scatter_add(x, 1, exp_idx, linear(silu(linear(gather(x, 1, exp_idx)))) * gate)`
# -----------------------------------------------------------------------------
def _unwrap_expand_unsqueeze(idx_exp: fx.Node) -> fx.Node | None:
    cur = idx_exp
    if isinstance(cur, fx.Node) and cur.op == "call_method" and cur.target == "expand":
        cur = cur.args[0]
    if isinstance(cur, fx.Node) and cur.op == "call_method" and cur.target == "unsqueeze":
        return cur.args[0]
    return None


def eliminate_mod_gather_scatter_pass(gm: fx.GraphModule) -> int:
    rewritten = 0
    mod_dict = dict(gm.named_modules())

    def get_linear_weight(n: fx.Node):
        if n.op == "call_module" and isinstance(mod_dict.get(n.target), nn.Linear):
            lin = mod_dict[n.target]
            if lin.bias is None:
                with gm.graph.inserting_before(n):
                    return gm.graph.get_attr(f"{n.target}.weight")
        if n.op == "call_function" and n.target is F.linear and (len(n.args) < 3 or n.args[2] is None):
            return n.args[1]
        return None

    for node in list(gm.graph.nodes):
        if not (node.op == "call_function" and node.target is torch.scatter_add):
            continue
        x_base, dim, idx_exp, src = node.args[0], node.args[1], node.args[2], node.args[3]
        if dim != 1:
            continue
        topk_idx = _unwrap_expand_unsqueeze(idx_exp)
        if topk_idx is None:
            continue

        # Match `src = w2_out * gate_w`
        if not (isinstance(src, fx.Node) and src.op == "call_function" and src.target in (torch.mul, torch.ops.aten.mul.Tensor) or (isinstance(src, fx.Node) and src.op == "call_function" and getattr(src.target, "__name__", "") == "mul")):
            continue
        w2_node, gate_w = src.args[0], src.args[1]
        w2_weight = get_linear_weight(w2_node)
        if w2_weight is None:
            continue

        silu_node = w2_node.args[0]
        if not (isinstance(silu_node, fx.Node) and silu_node.op == "call_function" and silu_node.target is F.silu):
            continue
        w1_node = silu_node.args[0]
        w1_weight = get_linear_weight(w1_node)
        if w1_weight is None:
            continue

        gather_node = w1_node.args[0]
        if not (isinstance(gather_node, fx.Node) and gather_node.op == "call_function" and gather_node.target is torch.gather):
            continue
        if gather_node.args[0] is not x_base or gather_node.args[1] != 1 or gather_node.args[2] is not idx_exp:
            continue

        with gm.graph.inserting_before(node):
            vt_node = gm.graph.call_function(
                torch.ops.dyn_vt.routed_mlp_virtual.default,
                args=(x_base, topk_idx, gate_w, w1_weight, w2_weight),
            )
        node.replace_all_uses_with(vt_node)
        rewritten += 1

    if rewritten > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return rewritten


def make_mod_vt_backend(log_stats: list | None = None):
    def _backend(gm: fx.GraphModule, example_inputs):
        n = eliminate_mod_gather_scatter_pass(gm)
        if log_stats is not None:
            log_stats.append(n)
        return compile_fx(gm, example_inputs)
    return _backend


class MixtureOfDepthsBlock(nn.Module):
    """Standard DeepMind Mixture-of-Depths token-routing block."""

    def __init__(self, d_model=2048, ffn_dim=2048, route_k=64):
        super().__init__()
        self.route_k = route_k
        self.router = nn.Linear(d_model, 1, bias=False)
        self.w1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BS, S, D = x.shape
        scores = self.router(x).squeeze(-1)                              # (BS, S)
        top_vals, top_idx = torch.topk(scores, k=self.route_k, dim=-1)   # (BS, K)
        gate_w = torch.sigmoid(top_vals).unsqueeze(-1).to(x.dtype)       # (BS, K, 1)

        idx_exp = top_idx.unsqueeze(-1).expand(BS, self.route_k, D)
        x_sel = torch.gather(x, 1, idx_exp)                              # Dynamic Gather!
        h = self.w2(F.silu(self.w1(x_sel)))                              # Routed Compute
        return torch.scatter_add(x, 1, idx_exp, h * gate_w)              # Dynamic Scatter-Add!


def run_demo3():
    DEV, DTYPE = "cuda:0", torch.bfloat16
    print("=" * 84)
    print("DEMO 3: Mixture-of-Depths Dynamic Routing (Gather -> MLP -> Scatter-Add) Crossover")

    # Test across two regimes:
    #   Regime A: Sparse routing (BS=4, S=4096, K_routed=64, D=2048, FFN=2048) -> DM-heavy!
    #   Regime B: Dense/heavy routing (BS=16, S=4096, K_routed=1024, D=2048, FFN=4096) -> Compute-heavy (cuBLAS shines)!
    configs = [
        ("Regime A (Sparse K=64/4096, BS=4, FFN=2048)", 4, 4096, 64, 2048, 2048),
        ("Regime B (Heavy  K=1024/4096, BS=16, FFN=4096)", 16, 4096, 1024, 2048, 4096),
    ]

    with torch.inference_mode():
        for label, BS, S, K, D, FFN in configs:
            torch.manual_seed(0)
            model = MixtureOfDepthsBlock(d_model=D, ffn_dim=FFN, route_k=K).to(DEV, dtype=DTYPE).eval()
            x = torch.randn(BS, S, D, device=DEV, dtype=DTYPE)

            torch._dynamo.reset()
            ind_model = torch.compile(model)
            stats = []
            vt_model = torch.compile(model, backend=make_mod_vt_backend(stats))

            o_ind = ind_model(x)
            o_vt = vt_model(x)
            max_err = (o_ind - o_vt).abs().max().item()
            assert sum(stats) >= 1, "FX pass did not match!"
            assert torch.allclose(o_ind, o_vt, atol=3e-2, rtol=3e-2), f"Mismatch: {max_err}"

            def bench(fn, warmup=10, iters=30):
                for _ in range(warmup):
                    fn()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(DEV)
                m0 = torch.cuda.memory_allocated(DEV)
                fn()
                torch.cuda.synchronize()
                mem_mb = (torch.cuda.max_memory_allocated(DEV) - m0) / 1024**2
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(iters):
                    fn()
                e.record()
                torch.cuda.synchronize()
                return s.elapsed_time(e) / iters, mem_mb

            t_eag, m_eag = bench(lambda: model(x))
            t_ind, m_ind = bench(lambda: ind_model(x))
            t_vt, m_vt = bench(lambda: vt_model(x))

            print(f"\n  [{label}] (FX rewrites={sum(stats)}, max_diff={max_err:.5f})")
            print(f"    PyTorch Eager         : {t_eag:7.3f} ms | Peak Temp Memory: {m_eag:7.2f} MB")
            print(f"    PyTorch torch.compile : {t_ind:7.3f} ms | Peak Temp Memory: {m_ind:7.2f} MB")
            print(f"    Ours (Dynamic VT GEMM): {t_vt:7.3f} ms | Peak Temp Memory: {m_vt:7.2f} MB")
            print(
                f"    --> Speedup vs torch.compile: {t_ind / t_vt:.2f}x "
                f"(vs Eager: {t_eag / t_vt:.2f}x) | Temp Memory: {m_ind:.1f} -> {m_vt:.1f} MB"
            )


if __name__ == "__main__":
    run_demo3()
