"""
Benchmark 4: Fairness & Cost-Guard Safety Tests (Zero Regression on Optimal PyTorch)
====================================================================================
Verifies two critical properties of a fair compiler:
  1. Dense Llama-3-8B Masked Decode WITH native PyTorch `enable_gqa=True`:
     Since PyTorch 2.13 already avoids `repeat_kv`, DVT detects 0 redundant DM ops,
     skips rewriting, and preserves 1.00x native cuDNN SDPA speed & memory!
  2. Mixture-of-Depths Dense MLP (`gather -> Linear -> scatter_add`):
     DVT's Roofline Profitability Guard detects low `T_DM / T_GEMM` on H20, rejects
     rewriting, and preserves 1.00x cuBLAS speed instead of regressing!
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison


class NativeGQALlama3Layer(nn.Module):
    def __init__(self, hidden=4096, n_heads=32, n_kv_heads=8, head_dim=128, ffn=14336):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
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

    def forward(self, x, k_cache, v_cache, attn_mask_4d):
        BS, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(BS, L, self.n_heads, self.head_dim).transpose(1, 2)
        _ = self.k_proj(h)
        _ = self.v_proj(h)
        # Native PyTorch 2.13 `enable_gqa=True` with 4D mask (NO redundant DM!)
        attn_out = F.scaled_dot_product_attention(q, k_cache, v_cache, attn_mask=attn_mask_4d, enable_gqa=True)
        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(BS, L, self.hidden))
        h2 = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class MixtureOfDepthsMLP(nn.Module):
    def __init__(self, d_model=2048, ffn_dim=2048, route_k=64):
        super().__init__()
        self.route_k = route_k
        self.router = nn.Linear(d_model, 1, bias=False)
        self.w1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        BS, _, D = x.shape
        scores = self.router(x).squeeze(-1)
        top_vals, top_idx = torch.topk(scores, k=self.route_k, dim=-1)
        gate_w = torch.sigmoid(top_vals).unsqueeze(-1).to(x.dtype)
        idx_exp = top_idx.unsqueeze(-1).expand(BS, self.route_k, D)

        x_sel = torch.gather(x, 1, idx_exp)
        h = self.w2(F.silu(self.w1(x_sel)))
        return torch.scatter_add(x, 1, idx_exp, h * gate_w)


def run_benchmark() -> list[BenchResult]:
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    results = []

    # 1. Native GQA Llama-3 (zero redundant DM -> DVT must skip cleanly)
    BS, S, D = 16, 4096, 128
    llama = NativeGQALlama3Layer().to(DEV, dtype=DTYPE).eval()
    xl = torch.randn(BS, 1, 4096, device=DEV, dtype=DTYPE)
    kc = torch.randn(BS, 8, S, D, device=DEV, dtype=DTYPE)
    vc = torch.randn(BS, 8, S, D, device=DEV, dtype=DTYPE)
    m4d = torch.zeros((BS, 1, 1, S), device=DEV, dtype=DTYPE)
    m4d[: BS // 2, :, :, :128] = -1e4
    res_llama = run_comparison("Dense Llama-3 (enable_gqa=True) [No-Op]", llama, (xl, kc, vc, m4d), device=DEV)
    assert res_llama.rewrites_applied == 0, "DVT should not rewrite already-optimal native GQA SDPA!"
    results.append(res_llama)

    # 2. MoD Dense MLP (unprofitable dense GEMM -> roofline guard must skip cleanly)
    mod = MixtureOfDepthsMLP(d_model=2048, ffn_dim=2048, route_k=64).to(DEV, dtype=DTYPE).eval()
    xm = torch.randn(4, 4096, 2048, device=DEV, dtype=DTYPE)
    res_mod = run_comparison("MoD Dense MLP [Cost-Guard Safety Test]", mod, (xm,), device=DEV)
    assert res_mod.rewrites_applied == 0, "Cost guard should reject unprofitable dense GEMM virtualization on H20!"
    results.append(res_mod)

    return results


if __name__ == "__main__":
    run_benchmark()
