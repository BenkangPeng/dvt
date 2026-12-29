"""
dvt: Dynamic & Predicated Virtual Tensor Compiler Plugin for PyTorch 2.

Usage (no PyTorch fork required):
    import dvt
    compiled_model = torch.compile(model, backend="dvt")
"""

from .ir import (
    BroadcastIndexing,
    DirectIndexing,
    IndirectPageIndexing,
    PredicatedPad,
    SegmentView,
    VirtualTensorSpec,
)
from .cost_model import CostDecision, evaluate_attention_profitability, evaluate_gemm_profitability
from .plugin import compile_dvt, dvt_backend, get_last_compile_report

__all__ = [
    "BroadcastIndexing",
    "DirectIndexing",
    "IndirectPageIndexing",
    "PredicatedPad",
    "SegmentView",
    "VirtualTensorSpec",
    "CostDecision",
    "evaluate_attention_profitability",
    "evaluate_gemm_profitability",
    "dvt_backend",
    "compile_dvt",
    "get_last_compile_report",
]
