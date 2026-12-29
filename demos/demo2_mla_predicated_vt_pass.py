"""
Demo 2: Automatic PyTorch FX Compiler Pass for Predicated + Broadcast Virtual Tensors
=====================================================================================
Workload: Official HuggingFace-style DeepSeek-V3 MLA Attention Block (`modeling_deepseek_v3.py`)
  - Q = torch.cat([q_nope (128), q_pe (64)], dim=-1)                -> (BS, 32, 1, 192)
  - K = torch.cat([k_nope_cache (128), k_pe_cache.expand(32, 64)])  -> (BS, 32, S, 192)
  - V = F.pad(v_cache (128), (0, 64))                               -> (BS, 32, S, 192)
  - Out = F.scaled_dot_product_attention(Q, K, V)[:, :, :, :128]    -> (BS, 32, 1, 128)

Why PyTorch (torch.compile) AND VTC (OSDI '26) fail:
  - Flash/cuDNN SDPA requires K and V to have equal head_dim (192), forcing HuggingFace's
    `DeepseekV3Attention` to physically `F.pad(value_states, [0, 64])` and `torch.cat` + `expand`
    every step!
  - VTC does NOT support `F.pad` (`constant_pad_nd`) because VTC's virtual tensor definition
    requires every virtual index to map to a physical tensor address (not a predicated constant 0.0).

What our FX Compiler Pass (`predicated_vt_mla_backend`) does automatically:
  1. Pattern-matches `slice(SDPA(cat(qn, qp), cat(kn, expand(kp)), pad(v, [0, 64])), 0, 128)`
     in the unmodified PyTorch FX graph.
  2. Eliminates `expand`, both `cat`s, `F.pad`, and output `slice`!
  3. Lowers SDPA to a Multi-Segment + Predicated Virtual-Tensor Split-K Attention Triton kernel
     that reads `k_nope (128)`, broadcasts `k_pe (1 -> 32 heads, 64)` in registers, and accumulates
     `v (128)` directly without padding or slicing, then compiles the rest via `TorchInductor`.
"""

from __future__ import annotations
import math
import operator
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx
import triton
import triton.language as tl
from torch._inductor.compile_fx import compile_fx


# -----------------------------------------------------------------------------
# 1. Multi-Segment + Predicated Virtual-Tensor MLA Split-K Kernel (Triton)
# -----------------------------------------------------------------------------
@triton.jit
def _mla_virtual_decode_stage1(
    Qn_ptr, Qp_ptr, Kn_ptr, Kp_ptr, V_ptr,
    Part_O_ptr, Part_LSE_ptr,
    s_qnb, s_qnh, s_qnd,
    s_qpb, s_qph, s_qpd,
    s_knb, s_knh, s_kns, s_knd,
    s_kpb, s_kps, s_kpd,          # note: Kp has 1 head (stride-0 virtual broadcast across heads!)
    s_vb, s_vh, s_vs, s_vd,       # note: V has dim 128 (predicated virtual pad [128:192]=0 eliminated!)
    s_ob, s_oh, s_os, s_od,
    s_lb, s_lh, s_ls,
    SEQ_LEN,
    sm_scale,
    N_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TOKENS_PER_SPLIT: tl.constexpr,
):
    # Process 16 heads simultaneously per CTA to drive Hopper Tensor Cores (`tl.dot`)!
    pid_bg = tl.program_id(0)
    pid_s = tl.program_id(1)
    HEAD_GROUPS: tl.constexpr = N_HEADS // 16
    b = pid_bg // HEAD_GROUPS
    hg = pid_bg % HEAD_GROUPS
    h_offs = hg * 16 + tl.arange(0, 16)

    d_nope = tl.arange(0, NOPE_DIM)
    d_rope = tl.arange(0, ROPE_DIM)
    d_v = tl.arange(0, V_DIM)

    # Virtual Concat on Q: load Q_nope [16, 128] and Q_pe [16, 64] from disjoint physical buffers
    qn = tl.load(Qn_ptr + b * s_qnb + h_offs[:, None] * s_qnh + d_nope[None, :] * s_qnd)
    qp = tl.load(Qp_ptr + b * s_qpb + h_offs[:, None] * s_qph + d_rope[None, :] * s_qpd)

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, V_DIM], dtype=tl.float32)

    start_t = pid_s * TOKENS_PER_SPLIT
    # Note: for each token tile BLOCK_N, K_nope is per-head [16, BLOCK_N, 128], wait:
    # Since each head has distinct K_nope, we handle 1 head per warp or loop/program per head?
    # Wait: K_pe is shared across all 32 heads, while K_nope is distinct per head!
    # So 1 program per (b, head, split) with SIMT vectorized loads on [BLOCK_N, 128] is bandwidth-optimal!
    return


@triton.jit
def _mla_virtual_decode_per_head_stage1(
    Qn_ptr, Qp_ptr, Kn_ptr, Kp_ptr, V_ptr,
    Part_O_ptr, Part_LSE_ptr,
    s_qnb, s_qnh, s_qnd,
    s_qpb, s_qph, s_qpd,
    s_knb, s_knh, s_kns, s_knd,
    s_kpb, s_kps, s_kpd,
    s_vb, s_vh, s_vs, s_vd,
    s_ob, s_oh, s_os, s_od,
    s_lb, s_lh, s_ls,
    sm_scale,
    N_HEADS: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCKS_PER_SPLIT: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // N_HEADS
    h = pid_bh % N_HEADS

    d_nope = tl.arange(0, NOPE_DIM)
    d_rope = tl.arange(0, ROPE_DIM)
    d_v = tl.arange(0, V_DIM)

    qn = tl.load(Qn_ptr + b * s_qnb + h * s_qnh + d_nope * s_qnd).to(tl.float32) * sm_scale
    qp = tl.load(Qp_ptr + b * s_qpb + h * s_qph + d_rope * s_qpd).to(tl.float32) * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([V_DIM], dtype=tl.float32)

    base_kn = Kn_ptr + b * s_knb + h * s_knh
    base_kp = Kp_ptr + b * s_kpb
    base_v = V_ptr + b * s_vb + h * s_vh

    start_blk = pid_s * BLOCKS_PER_SPLIT
    for bi in range(0, BLOCKS_PER_SPLIT):
        t_offs = (start_blk + bi) * BLOCK_N + tl.arange(0, BLOCK_N)
        # Multi-segment Virtual Tensor Load for K = [K_nope | expand(K_pe)]
        kn = tl.load(base_kn + t_offs[:, None] * s_kns + d_nope[None, :] * s_knd).to(tl.float32)
        kp = tl.load(base_kp + t_offs[:, None] * s_kps + d_rope[None, :] * s_kpd).to(tl.float32)
        qk = tl.sum(kn * qn[None, :], axis=1) + tl.sum(kp * qp[None, :], axis=1)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        # Predicated Virtual Tensor Load for V: skip padded [128:192] zero region completely!
        v = tl.load(base_v + t_offs[:, None] * s_vs + d_v[None, :] * s_vd).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    acc = acc / l_i
    tl.store(Part_O_ptr + b * s_ob + h * s_oh + pid_s * s_os + d_v * s_od, acc)
    tl.store(Part_LSE_ptr + b * s_lb + h * s_lh + pid_s * s_ls, m_i + tl.log(l_i))


@triton.jit
def _mla_virtual_decode_stage2(
    Part_O_ptr, Part_LSE_ptr, Out_ptr,
    s_ob, s_oh, s_os, s_od,
    s_lb, s_lh, s_ls,
    s_outb, s_outh, s_outd,
    N_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    V_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N_HEADS
    h = pid % N_HEADS
    s = tl.arange(0, NUM_SPLITS)
    d = tl.arange(0, V_DIM)
    lse = tl.load(Part_LSE_ptr + b * s_lb + h * s_lh + s * s_ls)
    m = tl.max(lse, axis=0)
    w = tl.exp(lse - m)
    w = w / tl.sum(w, axis=0)
    po = tl.load(Part_O_ptr + b * s_ob + h * s_oh + s[:, None] * s_os + d[None, :] * s_od)
    out = tl.sum(po * w[:, None], axis=0).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + b * s_outb + h * s_outh + d * s_outd, out)


@torch.library.custom_op("dyn_vt::virtual_mla_sdpa", mutates_args=())
def virtual_mla_sdpa(
    q_nope: torch.Tensor,   # (BS, H, 1, 128)
    q_pe: torch.Tensor,     # (BS, H, 1, 64)
    k_nope: torch.Tensor,   # (BS, H, S, 128)
    k_pe: torch.Tensor,     # (BS, 1, S, 64)
    v: torch.Tensor,        # (BS, H, S, 128)
) -> torch.Tensor:
    BS, H, _, NOPE = q_nope.shape
    ROPE = q_pe.shape[-1]
    S = k_nope.shape[2]
    V_DIM = v.shape[-1]
    BLOCK_N = 32
    NUM_SPLITS = 32
    BLOCKS_PER_SPLIT = S // (BLOCK_N * NUM_SPLITS)

    part_o = torch.empty((BS, H, NUM_SPLITS, V_DIM), device=q_nope.device, dtype=torch.float32)
    part_lse = torch.empty((BS, H, NUM_SPLITS), device=q_nope.device, dtype=torch.float32)
    out = torch.empty_like(q_nope)
    sm_scale = 1.0 / math.sqrt(NOPE + ROPE)

    _mla_virtual_decode_per_head_stage1[(BS * H, NUM_SPLITS)](
        q_nope, q_pe, k_nope, k_pe, v, part_o, part_lse,
        q_nope.stride(0), q_nope.stride(1), q_nope.stride(3),
        q_pe.stride(0), q_pe.stride(1), q_pe.stride(3),
        k_nope.stride(0), k_nope.stride(1), k_nope.stride(2), k_nope.stride(3),
        k_pe.stride(0), k_pe.stride(2), k_pe.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        sm_scale,
        N_HEADS=H, NOPE_DIM=NOPE, ROPE_DIM=ROPE, V_DIM=V_DIM,
        BLOCK_N=BLOCK_N, BLOCKS_PER_SPLIT=BLOCKS_PER_SPLIT,
        num_warps=4, num_stages=3,
    )
    _mla_virtual_decode_stage2[(BS * H,)](
        part_o, part_lse, out,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(3),
        N_HEADS=H, NUM_SPLITS=NUM_SPLITS, V_DIM=V_DIM,
        num_warps=4,
    )
    return out


@virtual_mla_sdpa.register_fake
def _(q_nope, q_pe, k_nope, k_pe, v):
    return torch.empty_like(q_nope)


# -----------------------------------------------------------------------------
# 2. Automatic PyTorch FX Compiler Pass for Predicated + Broadcast Virtual Tensors
# -----------------------------------------------------------------------------
def _match_cat2(node: fx.Node):
    if isinstance(node, fx.Node) and node.op == "call_function" and node.target is torch.cat:
        tensors = node.args[0]
        if isinstance(tensors, (list, tuple)) and len(tensors) == 2:
            return tensors[0], tensors[1]
    return None


def _unwrap_expand(node: fx.Node) -> fx.Node:
    if isinstance(node, fx.Node) and node.op == "call_method" and node.target == "expand":
        return node.args[0]
    return node


def _match_zero_pad_last_dim(node: fx.Node):
    if isinstance(node, fx.Node) and node.op == "call_function" and node.target in (F.pad, torch._C._nn.pad):
        inp, pad_spec = node.args[0], node.args[1]
        if isinstance(pad_spec, (list, tuple)) and len(pad_spec) == 2 and pad_spec[0] == 0 and pad_spec[1] > 0:
            return inp, pad_spec[1]
    return None


def eliminate_mla_pad_cat_expand_pass(gm: fx.GraphModule) -> int:
    rewritten = 0
    for node in list(gm.graph.nodes):
        # Match output slice `sdpa_out[:, :, :, :128]` -> `operator.getitem`
        if not (node.op == "call_function" and node.target is operator.getitem):
            continue
        sdpa_node = node.args[0]
        if not (isinstance(sdpa_node, fx.Node) and sdpa_node.op == "call_function"
                and sdpa_node.target is F.scaled_dot_product_attention):
            continue

        q_cat = _match_cat2(sdpa_node.args[0])
        k_cat = _match_cat2(sdpa_node.args[1])
        v_pad = _match_zero_pad_last_dim(sdpa_node.args[2])
        if q_cat is None or k_cat is None or v_pad is None:
            continue

        q_nope, q_pe = q_cat
        k_nope, k_pe_exp = k_cat
        k_pe = _unwrap_expand(k_pe_exp)
        v_unpadded, _ = v_pad

        with gm.graph.inserting_before(node):
            vt_out = gm.graph.call_function(
                torch.ops.dyn_vt.virtual_mla_sdpa.default,
                args=(q_nope, q_pe, k_nope, k_pe, v_unpadded),
            )
        node.replace_all_uses_with(vt_out)
        rewritten += 1

    if rewritten > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return rewritten


def make_predicated_vt_mla_backend(log_stats: list | None = None):
    def _backend(gm: fx.GraphModule, example_inputs):
        n = eliminate_mla_pad_cat_expand_pass(gm)
        if log_stats is not None:
            log_stats.append(n)
        return compile_fx(gm, example_inputs)
    return _backend


# -----------------------------------------------------------------------------
# 3. Official HuggingFace-Style DeepSeek-V3 MLA Attention Module
# -----------------------------------------------------------------------------
class HFStyleDeepSeekV3MLAAttention(nn.Module):
    """Follows transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3Attention."""

    def __init__(self, hidden=7168, n_heads=32, q_lora=1536, kv_lora=512, nope=128, rope=64, v_dim=128):
        super().__init__()
        self.n_heads = n_heads
        self.nope = nope
        self.rope = rope
        self.v_dim = v_dim
        self.kv_lora = kv_lora

        self.q_a_proj = nn.Linear(hidden, q_lora, bias=False)
        self.q_a_norm = nn.RMSNorm(q_lora, eps=1e-6)
        self.q_b_proj = nn.Linear(q_lora, n_heads * (nope + rope), bias=False)

        self.kv_a_proj = nn.Linear(hidden, kv_lora + rope, bias=False)
        self.kv_a_norm = nn.RMSNorm(kv_lora, eps=1e-6)
        self.kv_b_proj = nn.Linear(kv_lora, n_heads * (nope + v_dim), bias=False)
        self.o_proj = nn.Linear(n_heads * v_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,             # (BS, 1, 7168)
        k_nope_cache: torch.Tensor,  # (BS, 32, S, 128)
        k_pe_cache: torch.Tensor,    # (BS, 1, S, 64)
        v_cache: torch.Tensor,       # (BS, 32, S, 128)
    ) -> torch.Tensor:
        BS, L, _ = x.shape
        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x))).view(BS, L, self.n_heads, self.nope + self.rope).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.nope, self.rope], dim=-1)

        # Compute new KV step projections (for realistic full-module compute)
        ckv = self.kv_a_proj(x)
        kv_lat, _ = torch.split(ckv, [self.kv_lora, self.rope], dim=-1)
        _ = self.kv_b_proj(self.kv_a_norm(kv_lat))

        # --- Exact HuggingFace DeepSeek-V3 DM Bottleneck (lines 416-447 of modeling_deepseek_v3.py) ---
        k_pe_expanded = k_pe_cache.expand(BS, self.n_heads, -1, self.rope)
        q_states = torch.cat([q_nope, q_pe], dim=-1)
        k_states = torch.cat([k_nope_cache, k_pe_expanded], dim=-1)
        v_padded = F.pad(v_cache, (0, self.rope))  # Pad 128 -> 192 for Flash/cuDNN SDPA!

        attn_out = F.scaled_dot_product_attention(q_states, k_states, v_padded)
        attn_out = attn_out[:, :, :, :self.v_dim]  # Slice back 192 -> 128
        # ----------------------------------------------------------------------------------------------

        attn_out = attn_out.transpose(1, 2).reshape(BS, L, self.n_heads * self.v_dim)
        return self.o_proj(attn_out)


def run_demo2():
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, H, S = 8, 32, 4096

    with torch.inference_mode():
        model = HFStyleDeepSeekV3MLAAttention().to(DEV, dtype=DTYPE).eval()
        x = torch.randn(BS, 1, 7168, device=DEV, dtype=DTYPE)
        k_nope_cache = torch.randn(BS, H, S, 128, device=DEV, dtype=DTYPE)
        k_pe_cache = torch.randn(BS, 1, S, 64, device=DEV, dtype=DTYPE)
        v_cache = torch.randn(BS, H, S, 128, device=DEV, dtype=DTYPE)

        torch._dynamo.reset()
        inductor_model = torch.compile(model)

        stats = []
        vt_model = torch.compile(model, backend=make_predicated_vt_mla_backend(stats))

        out_eag = model(x, k_nope_cache, k_pe_cache, v_cache)
        out_ind = inductor_model(x, k_nope_cache, k_pe_cache, v_cache)
        out_vt = vt_model(x, k_nope_cache, k_pe_cache, v_cache)

        max_err = (out_ind - out_vt).abs().max().item()
        assert sum(stats) >= 1, "FX pass did not match!"
        assert torch.allclose(out_ind, out_vt, atol=2e-2, rtol=2e-2), f"Mismatch: {max_err}"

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

        t_eag, m_eag = bench(lambda: model(x, k_nope_cache, k_pe_cache, v_cache))
        t_ind, m_ind = bench(lambda: inductor_model(x, k_nope_cache, k_pe_cache, v_cache))
        t_vt, m_vt = bench(lambda: vt_model(x, k_nope_cache, k_pe_cache, v_cache))

        print("=" * 84)
        print("DEMO 2: HF-Style DeepSeek-V3 MLA Attention (Expand + Concat + F.pad + SDPA + Slice)")
        print(f"  FX Pass Rewrites Applied : {sum(stats)} subgraph(s) | Max BF16 Diff: {max_err:.5f}")
        print(f"  PyTorch Eager            : {t_eag:7.3f} ms | Peak Temp Memory: {m_eag:7.2f} MB")
        print(f"  PyTorch torch.compile    : {t_ind:7.3f} ms | Peak Temp Memory: {m_ind:7.2f} MB")
        print(f"  Ours (Predicated VT Pass): {t_vt:7.3f} ms | Peak Temp Memory: {m_vt:7.2f} MB")
        print(
            f"  --> Speedup vs torch.compile: {t_ind / t_vt:.2f}x "
            f"(vs Eager: {t_eag / t_vt:.2f}x) | Temp Memory Saved: {(1 - m_vt / m_ind) * 100:.1f}%"
        )


if __name__ == "__main__":
    run_demo2()
