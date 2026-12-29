"""
Out-of-Tree PyTorch 2 Compiler Plugin Registration for DVT.

Registers `backend="dvt"` with TorchDynamo (`torch.compile(model, backend="dvt")`)
without modifying a single line of PyTorch's source tree:
  1. TorchDynamo captures the unmodified PyTorch `nn.Module` as an FX GraphModule.
  2. `apply_dvt_passes(gm)` analyzes virtual tensor layouts, checks roofline profitability,
     and lowers profitable dynamic/predicated DM subgraphs to cached JIT Triton ops.
  3. Standard `TorchInductor (compile_fx)` compiles and fuses the remaining graph!
"""

from __future__ import annotations
from typing import List, Optional
import torch
import torch.fx as fx
from torch._inductor.compile_fx import compile_fx
from .passes import CompileReport, apply_dvt_passes

_REPORTS: List[CompileReport] = []


def get_last_compile_report() -> Optional[CompileReport]:
    return _REPORTS[-1] if _REPORTS else None


def clear_compile_reports() -> None:
    _REPORTS.clear()


def dvt_backend(gm: fx.GraphModule, example_inputs):
    report = apply_dvt_passes(gm)
    _REPORTS.append(report)
    return compile_fx(gm, example_inputs)


def register_dvt_backend() -> None:
    existing = torch._dynamo.list_backends(exclude_tags=())
    if "dvt" not in existing:
        torch._dynamo.register_backend(name="dvt")(dvt_backend)


def compile_dvt(model, **kwargs):
    """Convenience wrapper around `torch.compile(model, backend='dvt', **kwargs)`."""
    register_dvt_backend()
    return torch.compile(model, backend="dvt", **kwargs)


# Auto-register on `import dvt`
register_dvt_backend()
