"""
Verify whether redundant data movement operators actually exist and cost meaningful
GPU time/memory in REAL official PyTorch models (under both eager and torch.compile).

Models tested (from official source code):
  1. HuggingFace transformers LlamaDecoderLayer (Llama 3 8B config, StaticCache):
     - (a) SDPA with attention_mask=None (enables native GQA in PyTorch >= 2.5)
     - (b) SDPA with causal/padding attention_mask (triggers repeat_kv fallback in HF!)
  2. Official Meta llama3/llama/model.py TransformerBlock (with RoPE, cache slice write, repeat_kv)
  3. Official Google gemma_pytorch GemmaDecoderLayer (qkv split, RoPE, index_copy_, repeat_interleave)
  4. Official Ultralytics YOLOv11 C3k2 block (cv1 -> chunk -> Bottleneck -> cat -> cv2)
  5. Official MIT EfficientViT LiteMLA block (qkv -> aggreg -> cat -> slice -> pad -> matmul -> slice/div)
"""

import math
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from transformers import LlamaConfig, StaticCache
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
DEVICE = "cuda:0"


# ---------------------------------------------------------------------------
# Helpers to classify CUDA kernels into Compute vs Data Movement
# ---------------------------------------------------------------------------
def classify_kernel(name: str) -> str:
    n = name.lower()
    # Explicit data-movement / copy / layout kernels
    dm_keywords = [
        "catarray", "cat_", "elementwise_kernel.*copy", "direct_copy",
        "unrolled_elementwise_kernel.*copy", "vectorized_elementwise_kernel.*copy",
        "index_copy", "scatter", "slice", "copy", "memcpy", "memset",
        "transpose", "permute", "repeat", "expand", "pad", "split",
        "triton_poi_fused_cat", "triton_poi_fused_clone", "triton_poi_fused_copy",
        "triton_poi_fused_repeat", "triton_poi_fused_constant_pad",
        "triton_poi_fused_index", "triton_poi_fused_scatter",
        "triton_poi_fused_slice", "triton_poi_fused_split",
        "triton_poi_fused_transpose", "triton_poi_fused_expand",
        "triton_poi_fused_as_strided",
        "index_elementwise", "indexput", "index_put",
    ]
    compute_keywords = [
        "gemm", "cutlass", "cublas", "cudnn", "conv", "flash", "fmha",
        "sdpa", "softmax", "rms", "norm", "silu", "gelu", "sigmoid",
        "relu", "mul", "add", "div", "rotary", "rope", "mm_", "bmm",
        "splitk", "nvjet", "ampere_", "hopper_", "sm90", "sm80",
        "triton_red_", "triton_per_fused", "triton_tem_fused",
    ]
    # Check specific Triton fused names first: if a triton_poi kernel ONLY has
    # data-movement ops (clone, copy, cat, pad, repeat, index, etc.) and NO math ops
    if "triton_poi_fused_" in n:
        suffix = n.split("triton_poi_fused_", 1)[1]
        # Strip trailing _<digits>
        math_tokens = ["mul", "add", "sub", "div", "silu", "sigmoid", "gelu",
                       "relu", "rsqrt", "pow", "mean", "tanh", "neg", "cos",
                       "sin", "softmax", "exp", "sum", "dot", "conv", "mm"]
        if any(t in suffix for t in math_tokens):
            # Could be compute+DM fused (e.g. cat fused with add/silu)
            dm_tokens = ["cat", "clone", "copy", "pad", "repeat", "index", "scatter"]
            if any(t in suffix for t in dm_tokens):
                return "FUSED_COMPUTE+DM"
            return "COMPUTE"
        return "DATA_MOVEMENT"

    for kw in ["memcpy", "memset", "catarray", "index_copy", "index_put",
               "index_elementwise", "scatter", "direct_copy_kernel",
               "unrolled_elementwise_kernel", "vectorized_elementwise_kernel"]:
        if kw in n:
            if "copy" in n or "cat" in n or "index" in n or "scatter" in n or "memcpy" in n or "memset" in n:
                return "DATA_MOVEMENT"
            if any(m in n for m in ["mul", "add", "silu", "sigmoid", "relu", "div", "tanh", "rsqrt", "gelu"]):
                return "COMPUTE"
            return "DATA_MOVEMENT"

    for kw in compute_keywords:
        if kw in n:
            return "COMPUTE"

    return "OTHER"


def profile_fn(label: str, fn, warmup: int = 10, iters: int = 20):
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # Measure peak memory delta during one call
    torch.cuda.reset_peak_memory_stats(DEVICE)
    mem_before = torch.cuda.memory_allocated(DEVICE)
    _ = fn()
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated(DEVICE) - mem_before

    # Accurate wall-clock GPU time via CUDA events
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    avg_ms = start.elapsed_time(end) / iters

    # Kernel breakdown via torch.profiler (single run after warmup)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()

    totals = {"COMPUTE": 0.0, "DATA_MOVEMENT": 0.0, "FUSED_COMPUTE+DM": 0.0, "OTHER": 0.0}
    kernels = []
    for evt in prof.key_averages():
        cuda_us = getattr(evt, "self_device_time_total", 0) or getattr(evt, "self_cuda_time_total", 0)
        if cuda_us <= 0:
            continue
        cat = classify_kernel(evt.key)
        per_iter_us = cuda_us / 5.0
        totals[cat] += per_iter_us
        kernels.append((per_iter_us, evt.count / 5.0, cat, evt.key))

    kernels.sort(reverse=True)
    tot_us = sum(totals.values()) or 1e-9

    print(f"\n{'='*80}")
    print(f"[{label}]")
    print(f"  Avg CUDA Event Latency: {avg_ms:.4f} ms | Peak Temp Memory: {peak_alloc / 1024**2:.2f} MB")
    print(
        f"  Kernel Breakdown (sum={tot_us/1000:.4f} ms): "
        f"COMPUTE={totals['COMPUTE']/tot_us*100:.1f}% ({totals['COMPUTE']/1000:.4f}ms) | "
        f"DATA_MOVEMENT={totals['DATA_MOVEMENT']/tot_us*100:.1f}% ({totals['DATA_MOVEMENT']/1000:.4f}ms) | "
        f"FUSED_C+DM={totals['FUSED_COMPUTE+DM']/tot_us*100:.1f}% ({totals['FUSED_COMPUTE+DM']/1000:.4f}ms) | "
        f"OTHER={totals['OTHER']/tot_us*100:.1f}% ({totals['OTHER']/1000:.4f}ms)"
    )
    print("  Top kernels (per iter):")
    for us, cnt, cat, name in kernels[:15]:
        short = name if len(name) <= 95 else name[:92] + "..."
        print(f"    {us:8.1f} us ({us/tot_us*100:5.1f}%) [x{cnt:4.1f}] [{cat:16s}] {short}")


# ---------------------------------------------------------------------------
# 1. Official Meta Llama 3 TransformerBlock (exact logic from meta-llama/llama3/llama/model.py)
# ---------------------------------------------------------------------------
def apply_rotary_emb_meta(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.view(1, xq_.shape[1], 1, xq_.shape[-1])
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv_meta(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class MetaLlama3Layer(nn.Module):
    def __init__(self, bs=16, max_seq_len=4096):
        super().__init__()
        self.dim = 4096
        self.n_heads = 32
        self.n_kv_heads = 8
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = 128
        self.ffn_hidden = 14336

        self.wq = nn.Linear(self.dim, self.n_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.wk = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.wv = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.wo = nn.Linear(self.n_heads * self.head_dim, self.dim, bias=False, dtype=torch.bfloat16)

        self.w1 = nn.Linear(self.dim, self.ffn_hidden, bias=False, dtype=torch.bfloat16)
        self.w2 = nn.Linear(self.ffn_hidden, self.dim, bias=False, dtype=torch.bfloat16)
        self.w3 = nn.Linear(self.dim, self.ffn_hidden, bias=False, dtype=torch.bfloat16)

        self.attn_norm_w = nn.Parameter(torch.ones(self.dim, dtype=torch.bfloat16))
        self.ffn_norm_w = nn.Parameter(torch.ones(self.dim, dtype=torch.bfloat16))
        self.register_buffer("cache_k", torch.randn(bs, max_seq_len, self.n_kv_heads, self.head_dim, dtype=torch.bfloat16))
        self.register_buffer("cache_v", torch.randn(bs, max_seq_len, self.n_kv_heads, self.head_dim, dtype=torch.bfloat16))

    def rms_norm(self, x, w):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        return out.type_as(x) * w

    def forward(self, x, start_pos: int, freqs_cis):
        h = self.rms_norm(x, self.attn_norm_w)
        bsz, seqlen, _ = h.shape
        xq, xk, xv = self.wq(h), self.wk(h), self.wv(h)
        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        xq, xk = apply_rotary_emb_meta(xq, xk, freqs_cis)

        self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
        self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv

        keys = self.cache_k[:bsz, : start_pos + seqlen]
        values = self.cache_v[:bsz, : start_pos + seqlen]

        keys = repeat_kv_meta(keys, self.n_rep)
        values = repeat_kv_meta(values, self.n_rep)

        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        h = x + self.wo(output)
        h_norm = self.rms_norm(h, self.ffn_norm_w)
        return h + self.w2(F.silu(self.w1(h_norm)) * self.w3(h_norm))


# ---------------------------------------------------------------------------
# 2. Official Google gemma_pytorch GemmaDecoderLayer (exact logic from gemma/model.py)
# ---------------------------------------------------------------------------
class OfficialGemma2Layer(nn.Module):
    def __init__(self, bs=16, max_seq_len=4096):
        super().__init__()
        self.hidden_size = 3584
        self.num_heads = 16
        self.num_kv_heads = 8
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = 256
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.intermediate_size = 14336
        self.scaling = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(self.hidden_size, self.q_size + 2 * self.kv_size, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.q_size, self.hidden_size, bias=False, dtype=torch.bfloat16)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False, dtype=torch.bfloat16)
        self.in_norm_w = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.bfloat16))
        self.post_attn_norm_w = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.bfloat16))
        self.pre_ff_norm_w = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.bfloat16))
        self.post_ff_norm_w = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.bfloat16))
        self.register_buffer("k_cache", torch.randn(bs, max_seq_len, self.num_kv_heads, self.head_dim, dtype=torch.bfloat16))
        self.register_buffer("v_cache", torch.randn(bs, max_seq_len, self.num_kv_heads, self.head_dim, dtype=torch.bfloat16))

    def rms_norm(self, x, w):
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        return (out * (1.0 + w.float())).type_as(x)

    def forward(self, hidden_states, freqs_cis, kv_write_indices):
        residual = hidden_states
        h = self.rms_norm(hidden_states, self.in_norm_w)
        bsz, input_len, _ = h.shape
        qkv = self.qkv_proj(h)
        xq, xk, xv = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        xq = xq.view(bsz, input_len, self.num_heads, self.head_dim)
        xk = xk.view(bsz, input_len, self.num_kv_heads, self.head_dim)
        xv = xv.view(bsz, input_len, self.num_kv_heads, self.head_dim)
        xq, xk = apply_rotary_emb_meta(xq, xk, freqs_cis)

        self.k_cache.index_copy_(1, kv_write_indices, xk)
        self.v_cache.index_copy_(1, kv_write_indices, xv)

        key = torch.repeat_interleave(self.k_cache, self.num_queries_per_kv, dim=2)
        value = torch.repeat_interleave(self.v_cache, self.num_queries_per_kv, dim=2)

        q = xq.transpose(1, 2) * self.scaling
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3))
        scores = torch.tanh(scores / 50.0) * 50.0
        scores = F.softmax(scores.float(), dim=-1).type_as(q)
        output = torch.matmul(scores, v)
        output = output.transpose(1, 2).contiguous().view(bsz, input_len, -1)
        h = residual + self.rms_norm(self.o_proj(output), self.post_attn_norm_w)
        residual = h
        h = self.rms_norm(h, self.pre_ff_norm_w)
        h = self.down_proj(F.gelu(self.gate_proj(h), approximate="tanh") * self.up_proj(h))
        return residual + self.rms_norm(h, self.post_ff_norm_w)


# ---------------------------------------------------------------------------
# 3. Official Ultralytics YOLOv11 C3k2 Block (exact logic from ultralytics/nn/modules/block.py)
# ---------------------------------------------------------------------------
class ConvSiLU(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None):
        super().__init__()
        p = k // 2 if p is None else p
        self.conv = nn.Conv2d(c1, c2, k, s, p, bias=True)  # BN folded for inference
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.conv(x))


class UltralyticsBottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = ConvSiLU(c1, c_, 3, 1)
        self.cv2 = ConvSiLU(c_, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class OfficialYOLOv11C3k2(nn.Module):
    def __init__(self, c1=32, c2=32, n=1, shortcut=True, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = ConvSiLU(c1, 2 * self.c, 1, 1)
        self.cv2 = ConvSiLU((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(UltralyticsBottleneck(self.c, self.c, shortcut, e=0.5) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# ---------------------------------------------------------------------------
# 4. Official MIT EfficientViT LiteMLA (exact logic from efficientvit/models/nn/ops.py)
# ---------------------------------------------------------------------------
class OfficialEfficientViTLiteMLA(nn.Module):
    def __init__(self, in_channels=128, out_channels=128, dim=16, scales=(5,)):
        super().__init__()
        self.dim = dim
        self.eps = 1e-15
        heads = in_channels // dim
        total_dim = heads * dim
        self.qkv = nn.Conv2d(in_channels, 3 * total_dim, 1, bias=False)
        self.aggreg = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3 * total_dim, 3 * total_dim, s, padding=s // 2, groups=3 * total_dim, bias=False),
                nn.Conv2d(3 * total_dim, 3 * total_dim, 1, groups=3 * heads, bias=False),
            )
            for s in scales
        ])
        self.proj = nn.Conv2d(total_dim * (1 + len(scales)), out_channels, 1, bias=False)

    def forward(self, x):
        qkv = self.qkv(x)
        multi_scale_qkv = [qkv]
        for op in self.aggreg:
            multi_scale_qkv.append(op(qkv))
        qkv = torch.cat(multi_scale_qkv, dim=1)
        B, _, H, W = qkv.size()
        qkv = torch.reshape(qkv, (B, -1, 3 * self.dim, H * W))
        q, k, v = qkv[:, :, 0:self.dim], qkv[:, :, self.dim:2*self.dim], qkv[:, :, 2*self.dim:]
        q = F.relu(q)
        k = F.relu(k)
        trans_k = k.transpose(-1, -2)
        v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1)
        vk = torch.matmul(v, trans_k)
        out = torch.matmul(vk, q)
        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)
        out = torch.reshape(out, (B, -1, H, W))
        return self.proj(out)


def main():
    torch.manual_seed(0)
    with torch.inference_mode():
        # =====================================================================
        # TEST 1: HuggingFace Official LlamaDecoderLayer (Llama 3 8B)
        # =====================================================================
        cfg = LlamaConfig(
            hidden_size=4096,
            intermediate_size=14336,
            num_hidden_layers=1,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=4096,
            rms_norm_eps=1e-5,
        )
        cfg._attn_implementation = "sdpa"
        hf_layer = LlamaDecoderLayer(cfg, layer_idx=0).to(DEVICE, dtype=torch.bfloat16).eval()
        rotary = LlamaRotaryEmbedding(cfg).to(DEVICE)

        BS, SEQ = 16, 4096
        x = torch.randn(BS, 1, 4096, device=DEVICE, dtype=torch.bfloat16)
        cache_pos = torch.tensor([SEQ - 1], device=DEVICE)
        pos_ids = cache_pos.unsqueeze(0).expand(BS, -1)
        pos_emb = rotary(x, pos_ids)

        # StaticCache pre-filled up to 4096
        cache = StaticCache(config=cfg, max_batch_size=BS, max_cache_len=SEQ, device=DEVICE, dtype=torch.bfloat16)
        # Initialize cache tensors
        dummy_k = torch.randn(BS, 8, SEQ, 128, device=DEVICE, dtype=torch.bfloat16)
        dummy_v = torch.randn(BS, 8, SEQ, 128, device=DEVICE, dtype=torch.bfloat16)
        cache.update(dummy_k, dummy_v, 0, {"cache_position": torch.arange(SEQ, device=DEVICE)})

        # (1a) HF Llama SDPA without attention_mask (uses native enable_gqa=True!)
        def run_hf_no_mask():
            return hf_layer(x, attention_mask=None, position_ids=pos_ids, past_key_values=cache, cache_position=cache_pos, position_embeddings=pos_emb)

        profile_fn("1a. HF Llama 3 8B (SDPA, mask=None -> native GQA) [Eager]", run_hf_no_mask)
        hf_no_mask_compiled = torch.compile(run_hf_no_mask)
        profile_fn("1a. HF Llama 3 8B (SDPA, mask=None -> native GQA) [torch.compile]", hf_no_mask_compiled)

        # (1b) HF Llama SDPA WITH 4D attention_mask (batched decode with padding -> triggers repeat_kv!)
        mask_4d = torch.zeros(BS, 1, 1, SEQ, device=DEVICE, dtype=torch.bfloat16)
        def run_hf_with_mask():
            return hf_layer(x, attention_mask=mask_4d, position_ids=pos_ids, past_key_values=cache, cache_position=cache_pos, position_embeddings=pos_emb)

        profile_fn("1b. HF Llama 3 8B (SDPA, 4D mask -> triggers repeat_kv!) [Eager]", run_hf_with_mask)
        hf_mask_compiled = torch.compile(run_hf_with_mask)
        profile_fn("1b. HF Llama 3 8B (SDPA, 4D mask -> triggers repeat_kv!) [torch.compile]", hf_mask_compiled)

        del hf_layer, cache, dummy_k, dummy_v, mask_4d
        torch.cuda.empty_cache()

        # =====================================================================
        # TEST 2: Official Meta llama3/llama/model.py TransformerBlock
        # =====================================================================
        meta_layer = MetaLlama3Layer(bs=BS, max_seq_len=SEQ).to(DEVICE).eval()
        freqs_cis = torch.polar(torch.ones(1, 64, device=DEVICE), torch.randn(1, 64, device=DEVICE))
        def run_meta():
            return meta_layer(x, SEQ - 1, freqs_cis)
        profile_fn("2. Meta Official llama3/llama/model.py (with RoPE + repeat_kv) [Eager]", run_meta)
        meta_compiled = torch.compile(meta_layer)
        profile_fn("2. Meta Official llama3/llama/model.py (with RoPE + repeat_kv) [torch.compile]", lambda: meta_compiled(x, SEQ - 1, freqs_cis))

        del meta_layer, meta_compiled
        torch.cuda.empty_cache()

        # =====================================================================
        # TEST 3: Official Google gemma_pytorch GemmaDecoderLayer
        # =====================================================================
        gemma_layer = OfficialGemma2Layer(bs=BS, max_seq_len=SEQ).to(DEVICE).eval()
        xg = torch.randn(BS, 1, 3584, device=DEVICE, dtype=torch.bfloat16)
        freqs_g = torch.polar(torch.ones(1, 128, device=DEVICE), torch.randn(1, 128, device=DEVICE))
        kv_idx = torch.tensor([SEQ - 1], device=DEVICE)
        profile_fn("3. Google Official gemma_pytorch Gemma2 (with RoPE + index_copy_ + repeat_interleave) [Eager]", lambda: gemma_layer(xg, freqs_g, kv_idx))
        gemma_compiled = torch.compile(gemma_layer)
        profile_fn("3. Google Official gemma_pytorch Gemma2 (with RoPE + index_copy_ + repeat_interleave) [torch.compile]", lambda: gemma_compiled(xg, freqs_g, kv_idx))

        del gemma_layer, gemma_compiled, xg, freqs_g, kv_idx
        torch.cuda.empty_cache()

        # =====================================================================
        # TEST 4: Official Ultralytics YOLOv11 C3k2 (BS=16, 160x160)
        # =====================================================================
        c3k2 = OfficialYOLOv11C3k2(32, 32, n=1, shortcut=True).to(DEVICE).eval()
        xy = torch.randn(16, 32, 160, 160, device=DEVICE)
        profile_fn("4. Official Ultralytics YOLOv11 C3k2 (BS=16, 160x160) [Eager]", lambda: c3k2(xy))
        c3k2_compiled = torch.compile(c3k2)
        profile_fn("4. Official Ultralytics YOLOv11 C3k2 (BS=16, 160x160) [torch.compile]", lambda: c3k2_compiled(xy))

        # =====================================================================
        # TEST 5: Official MIT EfficientViT LiteMLA (BS=16, 128x128 spatial -> 16384 tokens)
        # =====================================================================
        litemla = OfficialEfficientViTLiteMLA(in_channels=128, out_channels=128, dim=16, scales=(5,)).to(DEVICE).eval()
        xv = torch.randn(16, 128, 64, 64, device=DEVICE)
        profile_fn("5. Official MIT EfficientViT LiteMLA (BS=16, 64x64) [Eager]", lambda: litemla(xv))
        litemla_compiled = torch.compile(litemla)
        profile_fn("5. Official MIT EfficientViT LiteMLA (BS=16, 64x64) [torch.compile]", lambda: litemla_compiled(xv))


if __name__ == "__main__":
    main()
