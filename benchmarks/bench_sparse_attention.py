"""
Benchmark 1: Dynamic Data-Dependent KV Gather in Block-Sparse Decoder Layer
===========================================================================
Models a full Llama-3-8B-scale Transformer Decoder Layer (QKV + Top-K Page Router
+ Dynamic KV Page Gather + SDPA + O_proj + 14336 SwiGLU FFN) as in Quest / DeepSeek-NSA.

Also verifies DVT's Structural JIT Cache: changing context length / selected page count
reuses the compiled Triton kernel (`cache_hits` increments, 0 new kernel compilation!).
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison
from dvt.codegen import get_jit_stats


class BlockSparseDecoderLayer(nn.Module):
    def __init__(self, hidden=4096, n_heads=32, n_kv_heads=8, head_dim=128, ffn=14336, k_sel_pages=128):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.gqa_group = n_heads // n_kv_heads
        self.head_dim = head_dim
        self.k_sel_pages = k_sel_pages

        self.in_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.q_proj = nn.Linear(hidden, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden, bias=False)

        self.post_norm = nn.RMSNorm(hidden, eps=1e-5)
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, centroids: torch.Tensor):
        BS, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(BS, L, self.n_heads, self.head_dim).transpose(1, 2)
        _ = self.k_proj(h)
        _ = self.v_proj(h)

        # Runtime data-dependent Top-K page selection
        q_grp = q.view(BS, self.n_kv_heads, self.gqa_group, self.head_dim)
        scores = torch.matmul(q_grp, centroids.transpose(-1, -2)).amax(dim=2)
        topk_pages = torch.topk(scores, k=self.k_sel_pages, dim=-1).indices

        # Dynamic gather of selected KV pages -> SDPA
        b_idx = torch.arange(BS, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_kv_heads, device=x.device)[None, :, None]
        k_sel = k_cache[b_idx, h_idx, topk_pages].reshape(BS, self.n_kv_heads, -1, self.head_dim)
        v_sel = v_cache[b_idx, h_idx, topk_pages].reshape(BS, self.n_kv_heads, -1, self.head_dim)

        attn_out = F.scaled_dot_product_attention(q, k_sel, v_sel, enable_gqa=True)
        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(BS, L, self.hidden))

        h2 = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


def run_benchmark() -> list[BenchResult]:
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, PAGE, D = 16, 32, 128
    results = []

    for n_pages, k_sel, label in [
        (512, 64, "Block-Sparse Layer (16K->Top2K, BS=16)"),
        (1024, 128, "Block-Sparse Layer (32K->Top4K, BS=16)"),
    ]:
        before_stats = get_jit_stats()
        model = BlockSparseDecoderLayer(k_sel_pages=k_sel).to(DEV, dtype=DTYPE).eval()
        x = torch.randn(BS, 1, 4096, device=DEV, dtype=DTYPE)
        k_cache = torch.randn(BS, 8, n_pages, PAGE, D, device=DEV, dtype=DTYPE)
        v_cache = torch.randn(BS, 8, n_pages, PAGE, D, device=DEV, dtype=DTYPE)
        centroids = torch.randn(BS, 8, n_pages, D, device=DEV, dtype=DTYPE)

        res = run_comparison(label, model, (x, k_cache, v_cache, centroids), device=DEV)
        after_stats = get_jit_stats()
        print(
            f"  [JIT Cache] compiled={after_stats['compiled'] - before_stats['compiled']} new kernel(s), "
            f"cache_hits={after_stats['cache_hits'] - before_stats['cache_hits']}"
        )
        results.append(res)

    return results


if __name__ == "__main__":
    run_benchmark()
