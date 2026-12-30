"""
Benchmark 3: Paged KV-Cache Decode Layer (Fair PyTorch `enable_gqa=True` Baseline)
==================================================================================
Models a full Llama-3-8B Decoder Layer reading from a non-contiguous Paged KV Pool
indexed by a runtime `block_table` (vLLM / PagedAttention style), written in normal
PyTorch WITH `enable_gqa=True` enabled (ZERO `repeat_kv`!).

Even with `enable_gqa=True`, standard PyTorch SDPA cannot consume a non-contiguous
paged KV pool directly and must materialize gathered contiguous K/V tensors every step.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison


class PagedKVDecoderLayer(nn.Module):
    def __init__(self, hidden=4096, n_heads=32, n_kv_heads=8, head_dim=128, ffn=14336):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim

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
        x: torch.Tensor,            # (BS, 1, H)
        k_pool: torch.Tensor,       # (BS, HKV, N_POOL_PAGES, PAGE_SIZE, D)
        v_pool: torch.Tensor,       # (BS, HKV, N_POOL_PAGES, PAGE_SIZE, D)
        block_table: torch.Tensor,  # (BS, HKV, NUM_ACTIVE_PAGES) runtime int64 page map
    ) -> torch.Tensor:
        BS, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(BS, L, self.n_heads, self.head_dim).transpose(1, 2)
        _ = self.k_proj(h)
        _ = self.v_proj(h)

        # Standard PyTorch paged KV gather -> native SDPA(enable_gqa=True)
        b_idx = torch.arange(BS, device=x.device)[:, None, None]
        h_idx = torch.arange(self.n_kv_heads, device=x.device)[None, :, None]
        k_contig = k_pool[b_idx, h_idx, block_table].reshape(BS, self.n_kv_heads, -1, self.head_dim)
        v_contig = v_pool[b_idx, h_idx, block_table].reshape(BS, self.n_kv_heads, -1, self.head_dim)

        attn_out = F.scaled_dot_product_attention(q, k_contig, v_contig, enable_gqa=True)
        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(BS, L, self.hidden))

        h2 = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


def run_benchmark() -> list[BenchResult]:
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, HKV, POOL_PAGES, PAGE, D = 16, 8, 512, 32, 128
    results = []

    for active_pages, label in [
        (128, "Paged-KV Llama-3 Layer (ctx=4K, BS=16)"),
        (256, "Paged-KV Llama-3 Layer (ctx=8K, BS=16)"),
    ]:
        model = PagedKVDecoderLayer().to(DEV, dtype=DTYPE).eval()
        x = torch.randn(BS, 1, 4096, device=DEV, dtype=DTYPE)
        k_pool = torch.randn(BS, HKV, POOL_PAGES, PAGE, D, device=DEV, dtype=DTYPE)
        v_pool = torch.randn(BS, HKV, POOL_PAGES, PAGE, D, device=DEV, dtype=DTYPE)
        # Simulated fragmented logical->physical page table per sequence (shared across KV heads)
        seq_table = torch.stack([torch.randperm(POOL_PAGES, device=DEV)[:active_pages] for _ in range(BS)])
        block_table = seq_table[:, None, :].expand(BS, HKV, active_pages).contiguous()
        results.append(run_comparison(label, model, (x, k_pool, v_pool, block_table), device=DEV))

    return results


if __name__ == "__main__":
    run_benchmark()
