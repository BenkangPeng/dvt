"""
Core Virtual Tensor Intermediate Representation (IR) for DVT.

Generalizes VTC (OSDI '26) across three axes that static-affine virtual tensors cannot express:
  1. Runtime Data-Dependent Indirection (`IndirectPageIndexing`): V[..., p*P + t, d] -> Base[..., Idx[..., p], t, d]
  2. Virtual Head Broadcast (`BroadcastIndexing`): V[b, qh, s, d] -> Base[b, qh // group, s, d] or Base[b, 0, s, d]
  3. Multi-Segment Concat & Predicated Constant Padding (`SegmentView` + `PredicatedPad`):
     - Virtual concatenation along feature/head_dim without materializing `torch.cat`
     - Predicated zero-valued regions without materializing `F.pad`
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Union
import torch
import torch.fx as fx


@dataclass(frozen=True)
class DirectIndexing:
    """Standard 4D head-major physical access: Base[b, h, s, d]."""
    kind: Literal["direct"] = "direct"


@dataclass(frozen=True)
class BroadcastIndexing:
    """
    Virtual head broadcast: Base has `phys_heads` heads while virtual tensor has `virt_heads`.
      - If `phys_heads == 1`: shared across all heads (e.g., DeepSeek MLA `k_pe`).
      - If `1 < phys_heads < virt_heads`: GQA broadcast (`phys_h = virt_h // group_size`).
    """
    group_size: int
    phys_heads: int
    kind: Literal["broadcast"] = "broadcast"


@dataclass(frozen=True)
class IndirectPageIndexing:
    """
    Runtime data-dependent block/page gather on sequence axis:
      Base has 5D shape `(B, H_kv, N_pages, Page_size, D)`.
      Index tensor `index_node` has 3D runtime int64 shape `(B, H_idx, K_sel_pages)`.
      Virtual sequence position `s = p * page_size + t` maps dynamically to:
        `Base[b, h // head_group, Idx[b, idx_h, p], t, d]`.
    """
    index_node: fx.Node
    page_size: int
    head_group: int       # HQ // HKV for Base
    index_per_qhead: bool # True if Idx has HQ heads; False if Idx shares HKV heads
    kind: Literal["indirect_page"] = "indirect_page"


IndexingMode = Union[DirectIndexing, BroadcastIndexing, IndirectPageIndexing]


@dataclass(frozen=True)
class SegmentView:
    """
    One contiguous feature slice `[dim_start : dim_end]` along the last dimension (`D`)
    backed by `source_node` via `indexing`. Multiple segments represent a virtual `torch.cat`.
    """
    source_node: fx.Node
    dim_start: int
    dim_end: int
    indexing: IndexingMode = field(default_factory=DirectIndexing)
    permute_12: bool = False  # True if physical source is (B, S, H, D) transposed(1, 2)

    @property
    def width(self) -> int:
        return self.dim_end - self.dim_start


@dataclass(frozen=True)
class PredicatedPad:
    """
    Represents trailing constant-zero padding `[valid_width : padded_width]` along the last
    dimension (e.g., `F.pad(v, (0, 64))` in MLA), allowing consumers to predicate/elide the
    padded region without allocating or reading zeros from HBM.
    """
    valid_width: int
    padded_width: int
    pad_value: float = 0.0


@dataclass
class VirtualTensorSpec:
    """
    Complete virtual layout specification of a 4D tensor `(B, H, S, D_virt)` flowing into
    a compute operator.
    """
    orig_node: fx.Node
    virtual_shape: Tuple[int, int, int, int]  # (B, H, S, D_virt)
    dtype: torch.dtype
    segments: Tuple[SegmentView, ...]
    pad: Optional[PredicatedPad] = None
    materialized_bytes_saved: int = 0
    eliminated_ops: Tuple[str, ...] = ()

    @property
    def is_virtual(self) -> bool:
        return len(self.eliminated_ops) > 0

    @property
    def valid_dim(self) -> int:
        return self.pad.valid_width if self.pad is not None else self.virtual_shape[-1]

    @property
    def inner_contiguous_bytes(self) -> int:
        elem_size = torch.tensor([], dtype=self.dtype).element_size()
        min_seg = min(seg.width for seg in self.segments)
        return min_seg * elem_size

    def structural_signature(self) -> Tuple:
        """
        Compile-time cache key for JIT kernel generation.
        Notice dynamic runtime sizes (`B`, `S`, `K_sel_pages`) and runtime `index_node` values
        are NOT baked into the signature—only structural properties (dtypes, feature widths,
        indexing kinds, GQA ratio, page_size). Thus dynamic batch/sequence lengths reuse the
        cached compiled Triton cubin with 0 us JIT overhead at runtime!
        """
        seg_sigs = []
        for s in self.segments:
            if isinstance(s.indexing, DirectIndexing):
                idx_sig = ("direct",)
            elif isinstance(s.indexing, BroadcastIndexing):
                idx_sig = ("bcast", s.indexing.group_size, 1 if s.indexing.phys_heads == 1 else 2)
            elif isinstance(s.indexing, IndirectPageIndexing):
                idx_sig = ("indirect", s.indexing.page_size, s.indexing.head_group, s.indexing.index_per_qhead)
            else:
                idx_sig = ("unknown",)
            seg_sigs.append((s.width, idx_sig))
        pad_sig = (self.pad.valid_width, self.pad.padded_width) if self.pad else None
        return (str(self.dtype), tuple(seg_sigs), pad_sig)
