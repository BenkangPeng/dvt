"""
FX Graph Backward Virtual-Tensor Tracer & Transformation Passes for DVT.

Walks backward from compute sinks (`F.scaled_dot_product_attention`, dense GEMMs)
through arbitrary compositions of data-movement operators (`F.pad`, `torch.cat`,
`expand`, `repeat_kv`, `repeat_interleave`, `transpose`, `reshape`/`view`,
`contiguous`/`clone`, and runtime dynamic indexing `cache[b, h, topk]`) to
construct `VirtualTensorSpec` IR nodes, consults `cost_model`, and lowers
profitable subgraphs via `codegen`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import operator
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fx as fx

from .ir import (
    BroadcastIndexing,
    DirectIndexing,
    IndirectPageIndexing,
    PredicatedPad,
    SegmentView,
    VirtualTensorSpec,
)
from .cost_model import (
    CostDecision,
    evaluate_attention_profitability,
    evaluate_gemm_profitability,
)
from .codegen import get_or_compile_virtual_sdpa_op


@dataclass
class RewriteEntry:
    sink_op: str
    decision: CostDecision
    eliminated_ops: Tuple[str, ...]
    applied: bool


@dataclass
class CompileReport:
    entries: List[RewriteEntry] = field(default_factory=list)

    @property
    def num_applied(self) -> int:
        return sum(1 for e in self.entries if e.applied)


def _ex_val(node) -> Optional[torch.Tensor]:
    if isinstance(node, fx.Node):
        return node.meta.get("example_value", node.meta.get("val", None))
    return None


def _elem_bytes(t: torch.Tensor) -> int:
    return t.element_size()


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _is_reshape_or_view(node: fx.Node) -> bool:
    return (node.op == "call_method" and node.target in ("reshape", "view")) or (
        node.op == "call_function"
        and node.target in (torch.reshape, torch.ops.aten.reshape.default, torch.ops.aten.view.default)
    )


def _is_transpose_12(node: fx.Node) -> bool:
    if node.op == "call_method" and node.target == "transpose":
        dims = {int(node.args[1]), int(node.args[2])}
        return dims == {1, 2}
    if node.op == "call_function" and node.target in (torch.transpose, torch.ops.aten.transpose.int):
        dims = {int(node.args[1]), int(node.args[2])}
        return dims == {1, 2}
    if node.op == "call_method" and node.target == "permute":
        p = list(node.args[1]) if isinstance(node.args[1], (list, tuple)) else list(node.args[1:])
        return p == [0, 2, 1, 3]
    return False


def _is_unsqueeze(node: fx.Node) -> bool:
    if node.op == "call_method" and node.target == "unsqueeze":
        return True
    if node.op == "call_function" and node.target in (torch.unsqueeze, torch.ops.aten.unsqueeze.default):
        return True
    # Slice indexing with `None`, e.g. `x[:, :, None, :, :]` or `x[:, :, :, None, :]`
    if node.op == "call_function" and node.target is operator.getitem:
        idx = node.args[1]
        if isinstance(idx, tuple) and any(x is None for x in idx):
            return True
    return False


def _trace_single_segment(
    node: fx.Node,
    virt_hq: int,
    dim_start: int,
    dim_end: int,
) -> Tuple[SegmentView, int, List[str]]:
    """
    Trace a single feature segment backward through `contiguous`/`clone`, `transpose(1,2)`,
    GQA `repeat_kv` (`reshape <- expand <- unsqueeze` or `repeat_interleave`), single-head
    `expand`, or dynamic 5D page gather `cache[b, h, topk_pages].reshape(...)`.
    """
    cur = node
    saved_bytes = 0
    ops: List[str] = []
    perm_12 = False

    # Peel `.contiguous()` / `.clone()`
    while isinstance(cur, fx.Node) and (
        (cur.op == "call_method" and cur.target in ("contiguous", "clone"))
        or (cur.op == "call_function" and cur.target is torch.clone)
    ):
        v = _ex_val(cur)
        if v is not None:
            saved_bytes += _nbytes(v)
        ops.append(str(cur.target))
        cur = cur.args[0]

    # Peel optional `.transpose(1, 2)` (e.g. Meta Llama `repeat_kv` before `transpose(1, 2)`)
    if isinstance(cur, fx.Node) and _is_transpose_12(cur):
        # Note: if `transpose(1, 2)` is applied to a materialized `repeat_kv`, the physical
        # base tensor below may also be `(B, S, HKV, D)` (`perm_12 = True`).
        perm_12 = True
        cur = cur.args[0]
        while isinstance(cur, fx.Node) and cur.op == "call_method" and cur.target in ("contiguous", "clone"):
            v = _ex_val(cur)
            if v is not None:
                saved_bytes += _nbytes(v)
            ops.append(cur.target)
            cur = cur.args[0]

    # Case A: `torch.repeat_interleave(base, repeats, dim=1 or 2)`
    if isinstance(cur, fx.Node) and (
        (cur.op == "call_function" and cur.target is torch.repeat_interleave)
        or (cur.op == "call_method" and cur.target == "repeat_interleave")
    ):
        base = cur.args[0]
        b_val, c_val = _ex_val(base), _ex_val(cur)
        if b_val is not None and c_val is not None and b_val.ndim == 4:
            phys_h = int(b_val.shape[2] if perm_12 else b_val.shape[1])
            saved_bytes += _nbytes(c_val)
            ops.append("repeat_interleave")
            return (
                SegmentView(
                    base, dim_start, dim_end,
                    BroadcastIndexing(group_size=virt_hq // phys_h, phys_heads=phys_h),
                    permute_12=perm_12,
                ),
                saved_bytes,
                ops,
            )

    # Case B: `reshape/view` wrapping either:
    #   (B1) Dynamic 5D page gather: `getitem(cache_5d, (b_idx, h_idx, topk_pages))`
    #   (B2) `repeat_kv`: `expand(unsqueeze(base_4d))`
    if isinstance(cur, fx.Node) and _is_reshape_or_view(cur):
        inner = cur.args[0]
        c_val = _ex_val(cur)

        # (B1) Dynamic data-dependent 5D page gather
        if isinstance(inner, fx.Node) and inner.op == "call_function" and inner.target is operator.getitem:
            cache_node, idx_tuple = inner.args[0], inner.args[1]
            cache_val = _ex_val(cache_node)
            if isinstance(idx_tuple, tuple) and len(idx_tuple) == 3 and cache_val is not None and cache_val.ndim == 5:
                topk_node = idx_tuple[2]
                topk_val = _ex_val(topk_node)
                if isinstance(topk_node, fx.Node) and topk_val is not None and topk_val.ndim == 3:
                    hkv = int(cache_val.shape[1])
                    page_sz = int(cache_val.shape[3])
                    idx_h = int(topk_val.shape[1])
                    if c_val is not None:
                        saved_bytes += _nbytes(c_val)
                    ops += ["dynamic_gather(getitem)", "reshape"]
                    return (
                        SegmentView(
                            cache_node, dim_start, dim_end,
                            IndirectPageIndexing(
                                index_node=topk_node,
                                page_size=page_sz,
                                head_group=virt_hq // hkv,
                                index_per_qhead=(idx_h == virt_hq and virt_hq != hkv),
                            ),
                            permute_12=False,
                        ),
                        saved_bytes,
                        ops,
                    )

        # (B2) `repeat_kv`: `reshape(expand(unsqueeze(base_4d)))`
        if isinstance(inner, fx.Node) and inner.op == "call_method" and inner.target == "expand":
            unsq = inner.args[0]
            if isinstance(unsq, fx.Node) and _is_unsqueeze(unsq):
                base = unsq.args[0]
                b_val = _ex_val(base)
                if isinstance(base, fx.Node) and b_val is not None and b_val.ndim == 4:
                    phys_h = int(b_val.shape[2] if perm_12 else b_val.shape[1])
                    if c_val is not None and saved_bytes == 0:
                        saved_bytes += _nbytes(c_val)
                    ops += ["unsqueeze", "expand", "reshape"]
                    return (
                        SegmentView(
                            base, dim_start, dim_end,
                            BroadcastIndexing(group_size=virt_hq // phys_h, phys_heads=phys_h),
                            permute_12=perm_12,
                        ),
                        saved_bytes,
                        ops,
                    )

    # Case C: Direct `.expand(...)` on a 4D tensor with `phys_heads == 1` (e.g., MLA `k_pe.expand(...)`)
    if isinstance(cur, fx.Node) and cur.op == "call_method" and cur.target == "expand":
        base = cur.args[0]
        b_val = _ex_val(base)
        if isinstance(base, fx.Node) and b_val is not None and b_val.ndim == 4:
            phys_h = int(b_val.shape[2] if perm_12 else b_val.shape[1])
            ops.append("expand")
            return (
                SegmentView(
                    base, dim_start, dim_end,
                    BroadcastIndexing(group_size=virt_hq // phys_h, phys_heads=phys_h),
                    permute_12=perm_12,
                ),
                saved_bytes,
                ops,
            )

    # Base case: Physical 4D tensor (possibly with native GQA `HKV < virt_hq` via `enable_gqa=True`)
    cur_val = _ex_val(cur)
    if cur_val is not None and cur_val.ndim == 4:
        phys_h = int(cur_val.shape[2] if perm_12 else cur_val.shape[1])
        if phys_h < virt_hq and virt_hq % phys_h == 0:
            indexing = BroadcastIndexing(group_size=virt_hq // phys_h, phys_heads=phys_h)
        else:
            indexing = DirectIndexing()
        # If we only peeled a zero-cost `transpose(1, 2)` view on a base tensor, pass `cur` or `node` cleanly
        if not ops and perm_12:
            return SegmentView(node, dim_start, dim_end, indexing, permute_12=False), 0, []
        return SegmentView(cur, dim_start, dim_end, indexing, permute_12=perm_12), saved_bytes, ops

    return SegmentView(node, dim_start, dim_end, DirectIndexing(), permute_12=False), 0, []


def trace_virtual_tensor(node: fx.Node, virt_hq: int) -> Optional[VirtualTensorSpec]:
    """
    Build a `VirtualTensorSpec` for a 4D SDPA input `(B, H, S, D)` by tracing backward
    through `F.pad`, `torch.cat(..., dim=-1)`, and per-segment broadcast/indirect ops.
    """
    top_val = _ex_val(node)
    if top_val is None or top_val.ndim != 4:
        return None

    B, H_in, S, D_virt = [int(x) for x in top_val.shape]
    H = virt_hq
    dtype = top_val.dtype

    cur = node
    pad_spec: Optional[PredicatedPad] = None
    total_saved = 0
    all_ops: List[str] = []

    # 1. Peel trailing zero-pad `F.pad(x, (0, pad_r))`
    if cur.op == "call_function" and cur.target in (F.pad, torch._C._nn.pad):
        inp, pad_arg = cur.args[0], cur.args[1]
        mode = cur.args[2] if len(cur.args) > 2 else cur.kwargs.get("mode", "constant")
        val = cur.args[3] if len(cur.args) > 3 else cur.kwargs.get("value", 0.0)
        inp_val = _ex_val(inp)
        if (
            isinstance(inp, fx.Node)
            and inp_val is not None
            and isinstance(pad_arg, (list, tuple))
            and len(pad_arg) == 2
            and int(pad_arg[0]) == 0
            and int(pad_arg[1]) > 0
            and mode == "constant"
            and (val is None or float(val) == 0.0)
        ):
            valid_w = int(inp_val.shape[-1])
            pad_spec = PredicatedPad(valid_width=valid_w, padded_width=D_virt, pad_value=0.0)
            total_saved += _nbytes(top_val)
            all_ops.append(f"F.pad({valid_w}->{D_virt})")
            cur = inp

    # 2. Peel `torch.cat([seg_0, seg_1, ...], dim=-1 or 3)`
    segments: List[SegmentView] = []
    if cur.op == "call_function" and cur.target is torch.cat:
        cat_inputs = cur.args[0]
        dim = cur.args[1] if len(cur.args) > 1 else cur.kwargs.get("dim", 0)
        cur_val = _ex_val(cur)
        if isinstance(cat_inputs, (list, tuple)) and dim in (-1, 3) and cur_val is not None:
            total_saved += _nbytes(cur_val)
            all_ops.append(f"cat({len(cat_inputs)}x)")
            offset = 0
            for sub in cat_inputs:
                sub_val = _ex_val(sub)
                if not isinstance(sub, fx.Node) or sub_val is None:
                    return None
                w = int(sub_val.shape[-1])
                seg, sb, sops = _trace_single_segment(sub, virt_hq, offset, offset + w)
                segments.append(seg)
                total_saved += sb
                all_ops.extend(sops)
                offset += w
    else:
        cur_val = _ex_val(cur)
        if cur_val is None:
            return None
        w = int(cur_val.shape[-1])
        seg, sb, sops = _trace_single_segment(cur, virt_hq, 0, w)
        segments.append(seg)
        total_saved += sb
        all_ops.extend(sops)

    return VirtualTensorSpec(
        orig_node=node,
        virtual_shape=(B, H, S, D_virt),
        dtype=dtype,
        segments=tuple(segments),
        pad=pad_spec,
        materialized_bytes_saved=total_saved,
        eliminated_ops=tuple(all_ops),
    )


def _match_output_last_dim_slice(user_node: fx.Node, valid_dim: int) -> bool:
    """Match `sdpa_out[:, :, :, :valid_dim]` following a zero-padded V."""
    if user_node.op == "call_function" and user_node.target is operator.getitem:
        idx = user_node.args[1]
        if isinstance(idx, tuple) and len(idx) == 4 and isinstance(idx[3], slice):
            s = idx[3]
            return (s.start in (None, 0)) and (s.stop == valid_dim) and (s.step in (None, 1))
    return False


def _audit_routed_gemm_candidates(gm: fx.GraphModule, report: CompileReport) -> None:
    """
    Inspect `torch.gather -> Linear -> ... -> torch.scatter_add` patterns with the
    roofline GEMM profitability guard and record why dense GEMMs are kept on cuBLAS
    when DM/compute ratio is below the vendor-kernel threshold.
    """
    mod_dict = dict(gm.named_modules())
    for node in gm.graph.nodes:
        if not (node.op == "call_function" and node.target is torch.scatter_add):
            continue
        src = node.args[3] if len(node.args) > 3 else None
        src_val = _ex_val(src)
        if src_val is None or src_val.ndim != 3:
            continue
        BS, K, D = [int(s) for s in src_val.shape]
        # Estimate FFN width from child Linear modules if present
        ffn_dim = D
        for m in mod_dict.values():
            if isinstance(m, nn.Linear) and m.in_features == D and m.out_features >= D:
                ffn_dim = m.out_features
                break
        # Gather reads+writes (BS*K*D) + Scatter reads+writes (BS*K*D) -> ~4 * BS * K * D elements
        dm_bytes = 4 * BS * K * D * _elem_bytes(src_val)
        # Two GEMMs (D->FFN and FFN->D) -> equivalent M=BS*K, K=D, N=2*FFN
        decision = evaluate_gemm_profitability(
            m_tokens=BS * K, k_dim=D, n_dim=2 * ffn_dim, dm_bytes_moved=dm_bytes, dtype=src_val.dtype
        )
        report.entries.append(
            RewriteEntry(
                sink_op="routed_gemm(gather+linear+scatter_add)",
                decision=decision,
                eliminated_ops=("gather", "scatter_add"),
                applied=False,
            )
        )


def apply_dvt_passes(gm: fx.GraphModule) -> CompileReport:
    """
    Run DVT backward virtual-tensor analysis, profitability guard, and JIT kernel
    substitution on a TorchDynamo FX GraphModule before handing off to TorchInductor.
    """
    report = CompileReport()
    _audit_routed_gemm_candidates(gm, report)

    mutated = False
    for node in list(gm.graph.nodes):
        if not (node.op == "call_function" and node.target is F.scaled_dot_product_attention):
            continue

        q_node, k_node, v_node = node.args[0], node.args[1], node.args[2]
        mask_node = node.args[3] if len(node.args) > 3 else node.kwargs.get("attn_mask", None)
        dropout_p = node.args[4] if len(node.args) > 4 else node.kwargs.get("dropout_p", 0.0)
        is_causal = node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)

        q_val = _ex_val(q_node)
        if q_val is None or q_val.ndim != 4 or int(q_val.shape[2]) != 1 or is_causal or float(dropout_p) != 0.0:
            continue

        has_mask = False
        if mask_node is not None:
            m_val = _ex_val(mask_node)
            if not isinstance(mask_node, fx.Node) or m_val is None or not m_val.is_floating_point():
                continue
            has_mask = True

        virt_hq = int(q_val.shape[1])
        q_vt = trace_virtual_tensor(q_node, virt_hq)
        k_vt = trace_virtual_tensor(k_node, virt_hq)
        v_vt = trace_virtual_tensor(v_node, virt_hq)
        if q_vt is None or k_vt is None or v_vt is None:
            continue

        # Prototype supports single physical V segment (with optional PredicatedPad)
        if len(v_vt.segments) != 1:
            continue

        elim_ops = q_vt.eliminated_ops + k_vt.eliminated_ops + v_vt.eliminated_ops
        decision = evaluate_attention_profitability(q_vt, k_vt, v_vt)
        if not decision.profitable:
            report.entries.append(RewriteEntry("scaled_dot_product_attention", decision, elim_ops, False))
            continue

        # If V was zero-padded (`PredicatedPad`), verify all users slice back to `v_vt.valid_dim`
        slice_users: List[fx.Node] = []
        if v_vt.pad is not None:
            users = list(node.users.keys())
            if not users or not all(_match_output_last_dim_slice(u, v_vt.valid_dim) for u in users):
                continue
            slice_users = users
            elim_ops = elim_ops + (f"slice(:{v_vt.valid_dim})",)

        op_overload, call_args = get_or_compile_virtual_sdpa_op(q_vt, k_vt, v_vt, has_mask)
        if has_mask:
            call_args = list(call_args) + [mask_node]

        with gm.graph.inserting_before(node):
            vt_call = gm.graph.call_function(op_overload, args=tuple(call_args))

        if slice_users:
            for su in slice_users:
                su.replace_all_uses_with(vt_call)
        else:
            node.replace_all_uses_with(vt_call)

        report.entries.append(RewriteEntry("scaled_dot_product_attention", decision, elim_ops, True))
        mutated = True

    if mutated:
        gm.graph.eliminate_dead_code()
        gm.recompile()

    return report
