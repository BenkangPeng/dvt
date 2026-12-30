"""
Benchmark 2: Multi-Segment `Expand + Concat` in DeepSeek-V3 MLA (Fair Unpadded Baseline)
========================================================================================
Compares strictly against the STRONGEST PyTorch 2.13 baseline:
  - NO `F.pad` on `v_cache` (PyTorch 2.13 SDPA natively accepts `K=192, V=128`!).
  - NO `repeat_kv` (`k_nope` has 32 heads, `k_pe` has 1 shared head -> `enable_gqa=True`
    cannot be used because K is a heterogeneous concat of `[32-head nope | 1-head rope]`).

The ONLY data movement eliminated by DVT here is the genuinely unavoidable
`k_pe.expand(32)` + `torch.cat([k_nope, k_pe_exp], dim=-1)` + `torch.cat([q_nope, q_pe], dim=-1)`.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison


class DeepSeekV3MLAAttention(nn.Module):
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
        x: torch.Tensor,
        k_nope_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        BS, L, _ = x.shape
        q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x))).view(BS, L, self.n_heads, self.nope + self.rope).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.nope, self.rope], dim=-1)

        ckv = self.kv_a_proj(x)
        kv_lat, _ = torch.split(ckv, [self.kv_lora, self.rope], dim=-1)
        _ = self.kv_b_proj(self.kv_a_norm(kv_lat))

        # Strongest PyTorch 2.13 MLA: NO F.pad on V! Only unavoidable Expand + Concat for K and Q.
        k_pe_exp = k_pe_cache.expand(BS, self.n_heads, -1, self.rope)
        q_states = torch.cat([q_nope, q_pe], dim=-1)
        k_states = torch.cat([k_nope_cache, k_pe_exp], dim=-1)

        attn_out = F.scaled_dot_product_attention(q_states, k_states, v_cache)
        return self.o_proj(attn_out.transpose(1, 2).reshape(BS, L, self.n_heads * self.v_dim))


def run_benchmark() -> list[BenchResult]:
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, H = 8, 32
    results = []

    for S, label in [
        (4096, "DeepSeek-V3 MLA Unpadded (ctx=4K, BS=8)"),
        (8192, "DeepSeek-V3 MLA Unpadded (ctx=8K, BS=8)"),
    ]:
        model = DeepSeekV3MLAAttention().to(DEV, dtype=DTYPE).eval()
        x = torch.randn(BS, 1, 7168, device=DEV, dtype=DTYPE)
        kn = torch.randn(BS, H, S, 128, device=DEV, dtype=DTYPE)
        kp = torch.randn(BS, 1, S, 64, device=DEV, dtype=DTYPE)
        v = torch.randn(BS, H, S, 128, device=DEV, dtype=DTYPE)
        results.append(run_comparison(label, model, (x, kn, kp, v), device=DEV))

    return results


if __name__ == "__main__":
    run_benchmark()
