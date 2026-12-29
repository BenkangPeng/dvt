"""
Benchmark 4: Roofline Cost-Model Guard Verification (Mixture-of-Depths Dense MLP)
=================================================================================
Verifies that DVT's Roofline Profitability Guard (`dvt/cost_model.py`) automatically
detects when dynamic `gather + scatter_add` around a compute-bound dense `nn.Linear`
MLP has too low a DM-to-compute ratio (`T_DM / T_GEMM < cuBLAS advantage`), safely
skipping the rewrite and preserving 1.00x cuBLAS performance instead of regressing!
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison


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
    model = MixtureOfDepthsMLP(d_model=2048, ffn_dim=2048, route_k=64).to(DEV, dtype=DTYPE).eval()
    x = torch.randn(4, 4096, 2048, device=DEV, dtype=DTYPE)
    res = run_comparison("MoD Dense MLP [Cost-Guard Safety Test]", model, (x,), device=DEV)
    assert res.rewrites_applied == 0, "Cost guard should reject unprofitable dense GEMM virtualization on H20!"
    return [res]


if __name__ == "__main__":
    run_benchmark()
