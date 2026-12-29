"""
First-Principles Roofline & Coalescing Profitability Model for DVT.

Prevents regressions (such as replacing cuBLAS sm90 GEMMs when data-movement overhead
is smaller than vendor-kernel advantage) while approving bandwidth-bound and
broadcast/pad/gather-inflated virtualizations.
"""

from __future__ import annotations
from dataclasses import dataclass
import torch
from .ir import VirtualTensorSpec

# Minimum inner-dimension contiguity (in bytes) required to preserve GPU memory coalescing.
MIN_COALESCED_BYTES = 64


@dataclass(frozen=True)
class CostDecision:
    profitable: bool
    reason: str
    estimated_saved_bytes: int
    dm_to_compute_ratio: float


def get_device_ridge_point(device: torch.device | str = "cuda") -> float:
    """
    Approximate BF16/FP16 hardware compute-to-memory ridge point R = Peak_TFLOPS / Peak_TB_s.
      - NVIDIA H20  : ~148 TFLOPS / 4.0 TB/s  =  37.0 FLOP/byte
      - NVIDIA A100 : ~312 TFLOPS / 2.0 TB/s  = 156.0 FLOP/byte
      - NVIDIA H100 : ~989 TFLOPS / 3.35 TB/s = 295.0 FLOP/byte
    """
    if not torch.cuda.is_available():
        return 100.0
    name = torch.cuda.get_device_name(device).upper()
    if "H20" in name:
        return 37.0
    if "H100" in name or "H800" in name:
        return 295.0
    if "B200" in name or "B100" in name:
        return 350.0
    if "A100" in name or "A800" in name:
        return 156.0
    return 120.0


def evaluate_attention_profitability(
    q_vt: VirtualTensorSpec,
    k_vt: VirtualTensorSpec,
    v_vt: VirtualTensorSpec,
) -> CostDecision:
    """
    Evaluate whether virtualizing DM operators feeding SDPA / Attention is profitable.
    """
    if not (q_vt.is_virtual or k_vt.is_virtual or v_vt.is_virtual):
        return CostDecision(False, "no virtualizable DM operators detected", 0, 0.0)

    for label, vt in (("Q", q_vt), ("K", k_vt), ("V", v_vt)):
        if vt.inner_contiguous_bytes < MIN_COALESCED_BYTES:
            return CostDecision(
                False,
                f"{label} inner contiguity ({vt.inner_contiguous_bytes}B) < {MIN_COALESCED_BYTES}B coalescing threshold",
                0,
                0.0,
            )

    saved_bytes = (
        q_vt.materialized_bytes_saved
        + k_vt.materialized_bytes_saved
        + v_vt.materialized_bytes_saved
    )
    B, HQ, Sq, D = q_vt.virtual_shape
    _, _, Sk, _ = k_vt.virtual_shape
    elem_bytes = torch.tensor([], dtype=q_vt.dtype).element_size()

    # Baseline attention KV read traffic
    attn_kv_bytes = max(B * HQ * Sk * (D + v_vt.virtual_shape[-1]) * elem_bytes, 1)
    ratio = saved_bytes / attn_kv_bytes

    # Require meaningful byte elimination (at least 1 MB or >= 20% of attention HBM traffic)
    if saved_bytes < 1 * 1024 * 1024 and ratio < 0.20:
        return CostDecision(
            False,
            f"saved traffic ({saved_bytes / 1024:.1f} KB, ratio={ratio:.2f}) too small to justify custom kernel",
            saved_bytes,
            ratio,
        )

    return CostDecision(
        True,
        f"eliminates {saved_bytes / 1024**2:.1f} MB intermediate HBM traffic (DM/Attn ratio={ratio:.2f})",
        saved_bytes,
        ratio,
    )


def evaluate_gemm_profitability(
    m_tokens: int,
    k_dim: int,
    n_dim: int,
    dm_bytes_moved: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
    triton_vs_cublas_efficiency_gap: float = 0.12,
) -> CostDecision:
    """
    First-principles roofline guard for fusing dynamic `gather` / `scatter` into a dense GEMM:
      T_DM / T_GEMM ≈ (dm_bytes / BW) / (2 * M * N * K / FLOPS) = (dm_bytes * R) / (2 * M * N * K).
    Only profitable if T_DM / T_GEMM exceeds the ~12% efficiency advantage of cuBLAS sm90 kernels
    over generic Triton GEMM templates!
    """
    ridge = get_device_ridge_point(device)
    flops = max(2.0 * m_tokens * n_dim * k_dim, 1.0)
    dm_to_gemm = (dm_bytes_moved * ridge) / flops

    if dm_to_gemm <= triton_vs_cublas_efficiency_gap:
        return CostDecision(
            False,
            (
                f"REJECTED by roofline guard: T_DM/T_GEMM={dm_to_gemm:.3f} <= "
                f"cuBLAS advantage ({triton_vs_cublas_efficiency_gap:.2f}) at ridge={ridge:.0f} FLOP/B; "
                f"keeping cuBLAS avoids slowdown"
            ),
            dm_bytes_moved,
            dm_to_gemm,
        )
    return CostDecision(
        True,
        f"APPROVED: T_DM/T_GEMM={dm_to_gemm:.3f} > cuBLAS gap ({triton_vs_cublas_efficiency_gap:.2f})",
        dm_bytes_moved,
        dm_to_gemm,
    )
