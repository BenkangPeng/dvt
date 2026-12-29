"""
Benchmark 3: Llama-3-8B Batched Masked Decode (`repeat_kv` + 4D Padding Mask)
=============================================================================
In HuggingFace `transformers` (`integrations/sdpa_attention.py`), passing a 4D
additive padding `attention_mask` during batched decoding disables `enable_gqa=True`
and triggers `repeat_kv(key, 4)` + `repeat_kv(value, 4)`—duplicating the entire KV cache 4x!

DVT automatically traces through `repeat_kv` (`reshape <- expand <- unsqueeze`) AND
fuses the 4D `attn_mask` into a Tensor-Core GQA Virtual-Tensor kernel.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from bench_utils import BenchResult, run_comparison


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, num_kv_heads, n_rep, slen, head_dim)
        .reshape(batch, num_kv_heads * n_rep, slen, head_dim)
    )


class HFLlama3MaskedDecoderLayer(nn.Module):
    def __init__(self, hidden=4096, n_heads=32, n_kv_heads=8, head_dim=128, ffn=14336):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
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
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_mask_4d: torch.Tensor,
    ) -> torch.Tensor:
        BS, L, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(BS, L, self.n_heads, self.head_dim).transpose(1, 2)
        _ = self.k_proj(h)
        _ = self.v_proj(h)

        # Exact HuggingFace fallback when `attention_mask is not None`
        key_states = repeat_kv(k_cache, self.n_rep)
        value_states = repeat_kv(v_cache, self.n_rep)
        attn_out = F.scaled_dot_product_attention(q, key_states, value_states, attn_mask=attn_mask_4d)

        x = x + self.o_proj(attn_out.transpose(1, 2).reshape(BS, L, self.hidden))
        h2 = self.post_norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


def run_benchmark() -> list[BenchResult]:
    torch.manual_seed(0)
    DEV, DTYPE = "cuda:0", torch.bfloat16
    BS, S, D = 16, 4096, 128

    model = HFLlama3MaskedDecoderLayer().to(DEV, dtype=DTYPE).eval()
    x = torch.randn(BS, 1, 4096, device=DEV, dtype=DTYPE)
    k_cache = torch.randn(BS, 8, S, D, device=DEV, dtype=DTYPE)
    v_cache = torch.randn(BS, 8, S, D, device=DEV, dtype=DTYPE)

    # Simulate left-padded batch mask: first 128 tokens masked out on half the batch
    mask_4d = torch.zeros((BS, 1, 1, S), device=DEV, dtype=DTYPE)
    mask_4d[: BS // 2, :, :, :128] = -1e4

    return [run_comparison("Llama-3-8B Masked Decode (ctx=4K, BS=16)", model, (x, k_cache, v_cache, mask_4d), device=DEV)]


if __name__ == "__main__":
    run_benchmark()
