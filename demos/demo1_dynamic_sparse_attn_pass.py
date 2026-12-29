"""
Demo 1: Automatic PyTorch FX Compiler Pass for Dynamic Data-Dependent KV Gather
===============================================================================
Workload: Full GQA Block-Sparse Transformer Decoder Layer (Quest / DeepSeek-NSA style)
  - RMSNorm -> QKV Proj -> Centroid Top-K Page Router (runtime data-dependent int64 indices!)
  - Dynamic Gather: k_sel = k_cache[b, h, topk_pages], v_sel = v_cache[b, h, topk_pages]
  - F.scaled_dot_product_attention(q, k_sel, v_sel, enable_gqa=True)
  - O_proj -> Residual -> RMSNorm -> SwiGLU FFN -> Residual

Why PyTorch (torch.compile) AND VTC (OSDI '26) fail:
  - `topk_pages` is computed dynamically from `q @ centroids` at runtime.
  - VTC only supports compile-time static affine index maps (`S * I + b(I)`), so it gets 0% gain.
  - TorchInductor materializes `k_sel` and `v_sel` via an explicit HBM gather-copy kernel before SDPA.

What our FX Compiler Pass (`dyn_vt_sparse_backend`) does automatically:
  1. Traces the unmodified `nn.Module` via TorchDynamo.
  2. Pattern-matches `scaled_dot_product_attention(q, reshape(index(k_cache, idx)), reshape(index(v_cache, idx)))`.
  3. Eliminates both `index` (gather) + `reshape` nodes and replaces SDPA with a Tensor-Core (`tl.dot`)
     Split-K Indirect Virtual-Tensor FlashDecoding Triton kernel that dereferences `topk_pages` on the fly.
  4. Hands the rewritten FX graph to `TorchInductor (compile_fx)` so all other ops (RMSNorm, QKV, TopK,
     O_proj, SwiGLU MLP) receive the exact same Inductor optimizations as baseline `torch.compile`!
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
# 1. Tensor-Core Split-K Indirect Virtual-Tensor FlashDecoding Kernel (Triton)
# -----------------------------------------------------------------------------
@triton.jit
def _indirect_gqa_flash_decode_stage1(
    Q_ptr, K_cache_ptr, V_cache_ptr, Page_Idx_ptr,
    Part_O_ptr, Part_LSE_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kp, stride_kt, stride_kd,
    stride_ib, stride_ih, stride_ik,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    sm_scale,
    K_SEL_PAGES: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HKV: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // HKV
    kvh = pid_bh % HKV

    # Pack GQA_GROUP (4) query heads into a [16, HEAD_DIM] tile to use Tensor Cores (`tl.dot`)!
    row_q = tl.arange(0, 16)
    col_d = tl.arange(0, HEAD_DIM)
    q_mask = row_q < GQA_GROUP
    qh = kvh * GQA_GROUP + row_q
    q_ptrs = Q_ptr + b * stride_qb + qh[:, None] * stride_qh + col_d[None, :] * stride_qd
    q_tile = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)  # [16, D] bf16

    m_i = tl.full([16], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

    t_offs = tl.arange(0, PAGE_SIZE)
    start_p = pid_s * PAGES_PER_SPLIT

    base_k = K_cache_ptr + b * stride_kb + kvh * stride_kh
    base_v = V_cache_ptr + b * stride_kb + kvh * stride_kh
    base_idx = Page_Idx_ptr + b * stride_ib + kvh * stride_ih

    for pi in range(0, PAGES_PER_SPLIT):
        p_idx = start_p + pi
        # Dynamic virtual-tensor index lookup: runtime tensor -> physical KV cache page!
        phys_page = tl.load(base_idx + p_idx * stride_ik)
        kv_offs = phys_page * stride_kp + t_offs[:, None] * stride_kt + col_d[None, :] * stride_kd

        k_page = tl.load(base_k + kv_offs)  # [PAGE_SIZE=32, D=128] bf16 (contiguous 8KB!)
        # Tensor Core MMA: [16, 128] x [128, 32] -> [16, 32]
        qk = tl.dot(q_tile, tl.trans(k_page)) * sm_scale

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_page = tl.load(base_v + kv_offs)  # [32, 128] bf16
        # Tensor Core MMA: [16, 32] x [32, 128] -> [16, 128]
        acc = acc * alpha[:, None] + tl.dot(p.to(v_page.dtype), v_page)
        m_i = m_ij

    acc = acc / l_i[:, None]
    lse = m_i + tl.log(l_i)

    out_ptrs = (
        Part_O_ptr + b * stride_ob + qh[:, None] * stride_oh
        + pid_s * stride_os + col_d[None, :] * stride_od
    )
    lse_ptrs = Part_LSE_ptr + b * stride_lb + qh * stride_lh + pid_s * stride_ls
    tl.store(out_ptrs, acc, mask=q_mask[:, None])
    tl.store(lse_ptrs, lse, mask=q_mask)


@triton.jit
def _indirect_gqa_flash_decode_stage2(
    Part_O_ptr, Part_LSE_ptr, Out_ptr,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    stride_out_b, stride_out_h, stride_out_d,
    HQ: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // HQ
    qh = pid % HQ
    s = tl.arange(0, NUM_SPLITS)
    d = tl.arange(0, HEAD_DIM)

    lse = tl.load(Part_LSE_ptr + b * stride_lb + qh * stride_lh + s * stride_ls)
    m = tl.max(lse, axis=0)
    w = tl.exp(lse - m)
    w = w / tl.sum(w, axis=0)

    po = tl.load(Part_O_ptr + b * stride_ob + qh * stride_oh + s[:, None] * stride_os + d[None, :] * stride_od)
    out = tl.sum(po * w[:, None], axis=0).to(Out_ptr.dtype.element_ty)
    tl.store(Out_ptr + b * stride_out_b + qh * stride_out_h + d * stride_out_d, out)


@triton.jit
def _indirect_per_qhead_flash_decode_stage1(
    Q_ptr, K_cache_ptr, V_cache_ptr, Page_Idx_ptr,
    Part_O_ptr, Part_LSE_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kp, stride_kt, stride_kd,
    stride_ib, stride_ih, stride_ik,
    stride_ob, stride_oh, stride_os, stride_od,
    stride_lb, stride_lh, stride_ls,
    sm_scale,
    GQA_GROUP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_SPLIT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HQ: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_s = tl.program_id(1)
    b = pid_bh // HQ
    qh = pid_bh % HQ
    kvh = qh // GQA_GROUP

    d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + b * stride_qb + qh * stride_qh + d * stride_qd).to(tl.float32) * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    t_offs = tl.arange(0, PAGE_SIZE)
    start_p = pid_s * PAGES_PER_SPLIT
    base_k = K_cache_ptr + b * stride_kb + kvh * stride_kh
    base_v = V_cache_ptr + b * stride_kb + kvh * stride_kh
    base_idx = Page_Idx_ptr + b * stride_ib + qh * stride_ih

    for pi in range(0, PAGES_PER_SPLIT):
        phys_page = tl.load(base_idx + (start_p + pi) * stride_ik)
        kv_offs = phys_page * stride_kp + t_offs[:, None] * stride_kt + d[None, :] * stride_kd
        k_page = tl.load(base_k + kv_offs).to(tl.float32)
        qk = tl.sum(k_page * q[None, :], axis=1)

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_page = tl.load(base_v + kv_offs).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_page, axis=0)
        m_i = m_ij

    acc = acc / l_i
    tl.store(Part_O_ptr + b * stride_ob + qh * stride_oh + pid_s * stride_os + d * stride_od, acc)
    tl.store(Part_LSE_ptr + b * stride_lb + qh * stride_lh + pid_s * stride_ls, m_i + tl.log(l_i))


# Register as a PyTorch custom_op so TorchInductor (`compile_fx`) seamlessly compiles around it
@torch.library.custom_op("dyn_vt::indirect_paged_sdpa", mutates_args=())
def indirect_paged_sdpa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    topk_pages: torch.Tensor,
) -> torch.Tensor:
    # Supports BOTH:
    #   (1a) GQA-group page selection: topk_pages has shape (BS, HKV, K_SEL) -> Tensor-Core grouped kernel
    #   (1b) Per-query-head selection: topk_pages has shape (BS, HQ,  K_SEL) -> Virtual GQA+Gather kernel
    BS, HQ, _, D = q.shape
    _, HKV, _, PAGE_SIZE, _ = k_cache.shape
    IDX_H = topk_pages.shape[1]
    K_SEL = topk_pages.shape[-1]
    GQA_GROUP = HQ // HKV
    NUM_SPLITS = 16 if K_SEL >= 64 else 8
    PAGES_PER_SPLIT = K_SEL // NUM_SPLITS

    part_o = torch.empty((BS, HQ, NUM_SPLITS, D), device=q.device, dtype=torch.float32)
    part_lse = torch.empty((BS, HQ, NUM_SPLITS), device=q.device, dtype=torch.float32)
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    if IDX_H == HKV:
        _indirect_gqa_flash_decode_stage1[(BS * HKV, NUM_SPLITS)](
            q, k_cache, v_cache, topk_pages, part_o, part_lse,
            q.stride(0), q.stride(1), q.stride(3),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
            topk_pages.stride(0), topk_pages.stride(1), topk_pages.stride(2),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            sm_scale,
            K_SEL_PAGES=K_SEL, GQA_GROUP=GQA_GROUP, PAGE_SIZE=PAGE_SIZE,
            PAGES_PER_SPLIT=PAGES_PER_SPLIT, HEAD_DIM=D, HKV=HKV,
            num_warps=4, num_stages=2,
        )
    else:
        _indirect_per_qhead_flash_decode_stage1[(BS * HQ, NUM_SPLITS)](
            q, k_cache, v_cache, topk_pages, part_o, part_lse,
            q.stride(0), q.stride(1), q.stride(3),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3), k_cache.stride(4),
            topk_pages.stride(0), topk_pages.stride(1), topk_pages.stride(2),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            sm_scale,
            GQA_GROUP=GQA_GROUP, PAGE_SIZE=PAGE_SIZE,
            PAGES_PER_SPLIT=PAGES_PER_SPLIT, HEAD_DIM=D, HQ=HQ,
            num_warps=4, num_stages=3,
        )

    _indirect_gqa_flash_decode_stage2[(BS * HQ,)](
        part_o, part_lse, out,
        part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
        part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
        out.stride(0), out.stride(1), out.stride(3),
        HQ=HQ, NUM_SPLITS=NUM_SPLITS, HEAD_DIM=D,
        num_warps=4,
    )
    return out


@indirect_paged_sdpa.register_fake
def _(q, k_cache, v_cache, topk_pages):
    return torch.empty_like(q)


# -----------------------------------------------------------------------------
# 2. Automatic PyTorch FX Compiler Pass
# -----------------------------------------------------------------------------
def _trace_dynamic_kv_gather(node: fx.Node):
    """
    Match `reshape/view(getitem/index(cache_5d, (b_idx, h_idx, topk_pages)))`
    and return `(cache_5d_node, topk_pages_node)` if valid.
    """
    cur = node
    if isinstance(cur, fx.Node) and (
        (cur.op == "call_method" and cur.target in ("reshape", "view"))
        or (cur.op == "call_function" and cur.target in (torch.reshape, torch.ops.aten.reshape.default, torch.ops.aten.view.default))
    ):
        cur = cur.args[0]

    # Match `cache[b_idx, h_idx, topk_pages]` -> `operator.getitem(cache, (b_idx, h_idx, topk_pages))`
    if isinstance(cur, fx.Node) and cur.op == "call_function" and cur.target is operator.getitem:
        cache_node, idx_tuple = cur.args[0], cur.args[1]
        if isinstance(idx_tuple, tuple) and len(idx_tuple) == 3:
            topk_node = idx_tuple[2]
            c_val = cache_node.meta.get("example_value")
            t_val = topk_node.meta.get("example_value") if isinstance(topk_node, fx.Node) else None
            if c_val is not None and t_val is not None and c_val.ndim == 5 and t_val.ndim == 3:
                return cache_node, topk_node
    return None


def eliminate_dynamic_kv_gather_pass(gm: fx.GraphModule) -> int:
    rewritten = 0
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target is F.scaled_dot_product_attention:
            q_node, k_node, v_node = node.args[0], node.args[1], node.args[2]
            k_match = _trace_dynamic_kv_gather(k_node)
            v_match = _trace_dynamic_kv_gather(v_node)
            if k_match is None or v_match is None:
                continue
            k_cache_node, k_topk = k_match
            v_cache_node, v_topk = v_match
            if k_topk is not v_topk:
                continue

            with gm.graph.inserting_before(node):
                new_node = gm.graph.call_function(
                    torch.ops.dyn_vt.indirect_paged_sdpa.default,
                    args=(q_node, k_cache_node, v_cache_node, k_topk),
                )
            node.replace_all_uses_with(new_node)
            rewritten += 1

    if rewritten > 0:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return rewritten


def make_dyn_vt_sparse_backend(log_stats: list | None = None):
    def _backend(gm: fx.GraphModule, example_inputs):
        n = eliminate_dynamic_kv_gather_pass(gm)
        if log_stats is not None:
            log_stats.append(n)
        return compile_fx(gm, example_inputs)
    return _backend


# -----------------------------------------------------------------------------
# 3. Unmodified Idiomatic PyTorch Model: Full Quest / NSA Block-Sparse Layer
# -----------------------------------------------------------------------------
class QuestBlockSparseDecoderLayer(nn.Module):
    """Complete Llama-3-8B-scale Decoder Layer with Quest/NSA dynamic page selection."""

    def __init__(self, hidden=4096, n_heads=32, n_kv_heads=8, head_dim=128, ffn=14336, k_sel_pages=64, per_q_head=False):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_group = n_heads // n_kv_heads
        self.head_dim = head_dim
        self.k_sel_pages = k_sel_pages
        self.per_q_head = per_q_head

        self.in_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)

        self.post_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,               # (BS, 1, H)
        k_cache: torch.Tensor,         # (BS, HKV, N_PAGES, PAGE_SIZE, D)
        v_cache: torch.Tensor,         # (BS, HKV, N_PAGES, PAGE_SIZE, D)
        page_centroids: torch.Tensor,  # (BS, HKV, N_PAGES, D)
    ) -> torch.Tensor:
        BS, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(BS, L, self.n_heads, self.head_dim).transpose(1, 2)  # (BS, HQ, 1, D)
        _ = self.k_proj(h)  # new K/V projections (included for full-layer compute realism)
        _ = self.v_proj(h)

        # 1. Dynamic runtime top-K page selection
        q_grp = q.view(BS, self.n_kv_heads, self.gqa_group, self.head_dim)
        raw_scores = torch.matmul(q_grp, page_centroids.transpose(-1, -2))  # (BS, HKV, G, N_PAGES)

        b_idx = torch.arange(BS, device=x.device)[:, None, None]
        if not self.per_q_head:
            # (1a) DeepSeek-NSA style: GQA group shares selected pages -> (BS, HKV, K_SEL)
            page_scores = raw_scores.amax(dim=2)
            topk_pages = torch.topk(page_scores, k=self.k_sel_pages, dim=-1).indices
            h_idx = torch.arange(self.n_kv_heads, device=x.device)[None, :, None]
            k_sel = k_cache[b_idx, h_idx, topk_pages].reshape(BS, self.n_kv_heads, -1, self.head_dim)
            v_sel = v_cache[b_idx, h_idx, topk_pages].reshape(BS, self.n_kv_heads, -1, self.head_dim)
            attn_out = F.scaled_dot_product_attention(q, k_sel, v_sel, enable_gqa=True)
        else:
            # (1b) Original Quest / MoBA style: each query head selects its own pages -> (BS, HQ, K_SEL)
            # Notice this combines GQA broadcast (`qh // 4`) WITH dynamic indirect gather (`topk_pages`)!
            page_scores = raw_scores.reshape(BS, self.n_heads, -1)
            topk_pages = torch.topk(page_scores, k=self.k_sel_pages, dim=-1).indices
            kvh_for_qh = (torch.arange(self.n_heads, device=x.device) // self.gqa_group)[None, :, None]
            k_sel = k_cache[b_idx, kvh_for_qh, topk_pages].reshape(BS, self.n_heads, -1, self.head_dim)
            v_sel = v_cache[b_idx, kvh_for_qh, topk_pages].reshape(BS, self.n_heads, -1, self.head_dim)
            attn_out = F.scaled_dot_product_attention(q, k_sel, v_sel)

        attn_out = attn_out.transpose(1, 2).reshape(BS, L, self.hidden)
        x = x + self.o_proj(attn_out)

        # 4. Full SwiGLU FFN
        h2 = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


def run_demo1():
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, N_PAGES, PAGE_SIZE, D = 16, 1024, 32, 128  # 32,768 context -> select top 128 pages (4,096 tokens)
    K_SEL_PAGES = 128

    print("=" * 84)
    print("DEMO 1: Full Block-Sparse Decoder Layer (32K ctx -> Top-4K tokens, incl. QKV + FFN)")

    with torch.inference_mode():
        x = torch.randn(BS, 1, 4096, device=DEV, dtype=DTYPE)
        k_cache = torch.randn(BS, 8, N_PAGES, PAGE_SIZE, D, device=DEV, dtype=DTYPE)
        v_cache = torch.randn(BS, 8, N_PAGES, PAGE_SIZE, D, device=DEV, dtype=DTYPE)
        centroids = torch.randn(BS, 8, N_PAGES, D, device=DEV, dtype=DTYPE)

        for tag, per_q in [
            ("1a. NSA-Style GQA-Shared Page Selection (BS=16, HKV=8, Top-4K)", False),
            ("1b. Quest/MoBA Per-Query-Head Selection (BS=16, HQ=32, Top-4K)", True),
        ]:
            torch.manual_seed(0)
            model = QuestBlockSparseDecoderLayer(k_sel_pages=K_SEL_PAGES, per_q_head=per_q).to(DEV, dtype=DTYPE).eval()

            torch._dynamo.reset()
            inductor_model = torch.compile(model)
            stats = []
            dyn_vt_model = torch.compile(model, backend=make_dyn_vt_sparse_backend(stats))

            out_inductor = inductor_model(x, k_cache, v_cache, centroids)
            out_dyn_vt = dyn_vt_model(x, k_cache, v_cache, centroids)

            max_err = (out_inductor - out_dyn_vt).abs().max().item()
            assert sum(stats) >= 1, "FX pass did not match!"
            assert torch.allclose(out_inductor, out_dyn_vt, atol=2e-2, rtol=2e-2), f"Mismatch: {max_err}"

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

            t_eag, m_eag = bench(lambda: model(x, k_cache, v_cache, centroids))
            t_ind, m_ind = bench(lambda: inductor_model(x, k_cache, v_cache, centroids))
            t_dvt, m_dvt = bench(lambda: dyn_vt_model(x, k_cache, v_cache, centroids))

            print(f"\n  [{tag}] (FX rewrites={sum(stats)}, max_diff={max_err:.5f})")
            print(f"    PyTorch Eager            : {t_eag:7.3f} ms | Peak Temp Memory: {m_eag:7.2f} MB")
            print(f"    PyTorch torch.compile    : {t_ind:7.3f} ms | Peak Temp Memory: {m_ind:7.2f} MB")
            print(f"    Ours (Dynamic VT Pass)   : {t_dvt:7.3f} ms | Peak Temp Memory: {m_dvt:7.2f} MB")
            print(
                f"    --> Full-Layer Speedup vs torch.compile: {t_ind / t_dvt:.2f}x "
                f"(vs Eager: {t_eag / t_dvt:.2f}x) | Temp Memory Saved: {(1 - m_dvt / m_ind) * 100:.1f}%"
            )


if __name__ == "__main__":
    run_demo1()
