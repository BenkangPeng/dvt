"""
Structural JIT Triton Kernel Generator & Custom-Op Cache for DVT.

Key Design Principles:
  1. Compile-Time Structural JIT, Zero Runtime JIT Overhead:
     Kernels are synthesized from `(q_vt, k_vt, v_vt, has_mask)` and cached by their
     *structural signature* (dtypes, feature widths, indexing kinds, GQA group).
  2. Dynamic Shapes & Data-Dependent Indices Without Recompilation:
     Batch size `B`, sequence length `S`, selected page count `K_sel`, tensor strides,
     and runtime `Idx_ptr` tensors are passed as runtime kernel arguments (NOT `tl.constexpr`),
     so dynamic runtime values never trigger Triton recompilation.
  3. Automatic Tensor-Core GQA Grouping:
     Whenever all K/V segments share KV heads across a GQA group (`G >= 2`), codegen packs
     the query-head group into a `[16, D]` Tensor-Core `tl.dot` tile automatically.
"""

from __future__ import annotations
import hashlib
import importlib.util
import math
import os
import tempfile
from typing import Callable, Dict, List, Tuple
import torch
import triton
from .ir import (
    BroadcastIndexing,
    DirectIndexing,
    IndirectPageIndexing,
    SegmentView,
    VirtualTensorSpec,
)

_JIT_OP_CACHE: Dict[Tuple, Tuple[torch._ops.OpOverload, str]] = {}
_JIT_STATS = {"compiled": 0, "cache_hits": 0}


def get_jit_stats() -> Dict[str, int]:
    return dict(_JIT_STATS)


def _can_use_tensor_core_gqa(k_vt: VirtualTensorSpec, v_vt: VirtualTensorSpec, hq: int) -> Tuple[bool, int]:
    """
    Use Tensor-Core grouped-head `tl.dot` when:
      - Every K/V segment shares heads across the exact same GQA group (`2 <= G <= 16`),
      - Every segment width >= 16 and power-of-two (required by `tl.dot`).
    """
    group = None
    for seg in list(k_vt.segments) + list(v_vt.segments):
        if seg.width < 16 or (seg.width & (seg.width - 1)) != 0:
            return False, 1
        idx = seg.indexing
        if isinstance(idx, BroadcastIndexing) and idx.phys_heads > 1:
            g = idx.group_size
        elif isinstance(idx, IndirectPageIndexing) and not idx.index_per_qhead and idx.head_group > 1:
            g = idx.head_group
        else:
            return False, 1
        if group is None:
            group = g
        elif group != g:
            return False, 1
    if group is None or group < 2 or group > 16 or (hq % group != 0):
        return False, 1
    return True, group


def _determine_block_n(k_vt: VirtualTensorSpec, v_vt: VirtualTensorSpec, use_tc_gqa: bool) -> Tuple[int, bool]:
    for seg in list(k_vt.segments) + list(v_vt.segments):
        if isinstance(seg.indexing, IndirectPageIndexing):
            return seg.indexing.page_size, True
    return (32 if use_tc_gqa else 64), False


def _synthesize_triton_module_source(
    q_vt: VirtualTensorSpec,
    k_vt: VirtualTensorSpec,
    v_vt: VirtualTensorSpec,
    has_mask: bool,
    use_tc_gqa: bool,
    gqa_group: int,
    block_n: int,
    is_paged: bool,
    num_splits: int = 16,
) -> str:
    hq = q_vt.virtual_shape[1]
    hkv = hq // gqa_group if use_tc_gqa else hq
    v_dim = v_vt.valid_dim
    assert len(v_vt.segments) == 1, "Prototype supports single physical source for V (with optional PredicatedPad)"
    v_seg = v_vt.segments[0]

    params: List[str] = []
    # Q segment pointers & strides (B, HQ, 1, W) -> strides (b, h, d)
    for i in range(len(q_vt.segments)):
        params += [f"Q{i}_ptr", f"s_q{i}b", f"s_q{i}h", f"s_q{i}d"]

    # K segment pointers, strides, and optional indirect index pointers
    for i, seg in enumerate(k_vt.segments):
        if isinstance(seg.indexing, IndirectPageIndexing):
            params += [
                f"K{i}_ptr", f"s_k{i}b", f"s_k{i}h", f"s_k{i}p", f"s_k{i}t", f"s_k{i}d",
                f"KIdx{i}_ptr", f"s_ki{i}b", f"s_ki{i}h", f"s_ki{i}k",
            ]
        else:
            params += [f"K{i}_ptr", f"s_k{i}b", f"s_k{i}h", f"s_k{i}s", f"s_k{i}d"]

    # V pointer, strides, and optional indirect index pointer
    if isinstance(v_seg.indexing, IndirectPageIndexing):
        params += [
            "V_ptr", "s_vb", "s_vh", "s_vp", "s_vt", "s_vd",
            "VIdx_ptr", "s_vib", "s_vih", "s_vik",
        ]
    else:
        params += ["V_ptr", "s_vb", "s_vh", "s_vs", "s_vd"]

    if has_mask:
        params += ["Mask_ptr", "s_mb", "s_mh", "s_ms"]

    params += [
        "Part_O_ptr", "s_ob", "s_oh", "s_os", "s_od",
        "Part_LSE_ptr", "s_lb", "s_lh", "s_ls",
        "TOTAL_BLOCKS", "SEQ_LEN", "sm_scale",
        f"HQ: tl.constexpr",
        f"HKV: tl.constexpr",
        f"GQA_GROUP: tl.constexpr",
        f"BLOCK_N: tl.constexpr",
        f"V_DIM: tl.constexpr",
        f"NUM_SPLITS: tl.constexpr",
    ]

    lines = [
        "import triton",
        "import triton.language as tl",
        "",
        "@triton.jit",
        f"def stage1_kernel({', '.join(params)}):",
        "    pid_0 = tl.program_id(0)",
        "    pid_s = tl.program_id(1)",
        "    blocks_per_split = tl.cdiv(TOTAL_BLOCKS, NUM_SPLITS)",
        "    start_blk = pid_s * blocks_per_split",
        "    end_blk = tl.minimum(start_blk + blocks_per_split, TOTAL_BLOCKS)",
        "    t_local = tl.arange(0, BLOCK_N)",
        "    d_v = tl.arange(0, V_DIM)",
    ]

    if use_tc_gqa:
        lines += [
            "    b = pid_0 // HKV",
            "    kvh = pid_0 % HKV",
            "    row_q = tl.arange(0, 16)",
            "    q_mask = row_q < GQA_GROUP",
            "    qh = kvh * GQA_GROUP + row_q",
        ]
        for i, seg in enumerate(q_vt.segments):
            lines += [
                f"    d_q{i} = tl.arange(0, {seg.width})",
                f"    q{i} = tl.load(Q{i}_ptr + b * s_q{i}b + qh[:, None] * s_q{i}h + d_q{i}[None, :] * s_q{i}d, mask=q_mask[:, None], other=0.0)",
            ]
        lines += [
            "    if start_blk >= end_blk:",
            "        tl.store(Part_O_ptr + b * s_ob + qh[:, None] * s_oh + pid_s * s_os + d_v[None, :] * s_od, tl.zeros([16, V_DIM], dtype=tl.float32), mask=q_mask[:, None])",
            "        tl.store(Part_LSE_ptr + b * s_lb + qh * s_lh + pid_s * s_ls, tl.full([16], -float('inf'), dtype=tl.float32), mask=q_mask)",
            "        return",
            "    m_i = tl.full([16], -float('inf'), dtype=tl.float32)",
            "    l_i = tl.zeros([16], dtype=tl.float32)",
            "    acc = tl.zeros([16, V_DIM], dtype=tl.float32)",
            "    for blk in range(start_blk, end_blk):",
            "        qk = tl.zeros([16, BLOCK_N], dtype=tl.float32)",
        ]
        if not is_paged:
            lines += [
                "        t_abs = blk * BLOCK_N + t_local",
                "        t_mask = t_abs < SEQ_LEN",
            ]
        for i, seg in enumerate(k_vt.segments):
            if isinstance(seg.indexing, IndirectPageIndexing):
                lines += [
                    f"        kp_{i} = tl.load(KIdx{i}_ptr + b * s_ki{i}b + kvh * s_ki{i}h + blk * s_ki{i}k)",
                    f"        k_tile_{i} = tl.load(K{i}_ptr + b * s_k{i}b + kvh * s_k{i}h + kp_{i} * s_k{i}p + t_local[:, None] * s_k{i}t + d_q{i}[None, :] * s_k{i}d)",
                ]
            else:
                lines += [
                    f"        k_tile_{i} = tl.load(K{i}_ptr + b * s_k{i}b + kvh * s_k{i}h + t_abs[:, None] * s_k{i}s + d_q{i}[None, :] * s_k{i}d, mask=t_mask[:, None], other=0.0)",
                ]
            lines.append(f"        qk += tl.dot(q{i}, tl.trans(k_tile_{i}))")

        lines.append("        qk = qk * sm_scale")
        if has_mask:
            t_idx_expr = "blk * BLOCK_N + t_local" if is_paged else "t_abs"
            m_cond = "" if is_paged else ", mask=q_mask[:, None] & t_mask[None, :], other=0.0"
            lines.append(
                f"        qk += tl.load(Mask_ptr + b * s_mb + qh[:, None] * s_mh + ({t_idx_expr})[None, :] * s_ms{m_cond}).to(tl.float32)"
            )
        if not is_paged:
            lines.append("        qk = tl.where(t_mask[None, :], qk, -float('inf'))")

        lines += [
            "        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))",
            "        p = tl.exp(qk - m_ij[:, None])",
            "        alpha = tl.exp(m_i - m_ij)",
            "        l_i = l_i * alpha + tl.sum(p, axis=1)",
        ]
        if isinstance(v_seg.indexing, IndirectPageIndexing):
            lines += [
                "        vp = tl.load(VIdx_ptr + b * s_vib + kvh * s_vih + blk * s_vik)",
                "        v_tile = tl.load(V_ptr + b * s_vb + kvh * s_vh + vp * s_vp + t_local[:, None] * s_vt + d_v[None, :] * s_vd)",
            ]
        else:
            lines += [
                "        v_tile = tl.load(V_ptr + b * s_vb + kvh * s_vh + t_abs[:, None] * s_vs + d_v[None, :] * s_vd, mask=t_mask[:, None], other=0.0)",
            ]
        lines += [
            "        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)",
            "        m_i = m_ij",
            "    acc = acc / l_i[:, None]",
            "    tl.store(Part_O_ptr + b * s_ob + qh[:, None] * s_oh + pid_s * s_os + d_v[None, :] * s_od, acc, mask=q_mask[:, None])",
            "    tl.store(Part_LSE_ptr + b * s_lb + qh * s_lh + pid_s * s_ls, m_i + tl.log(l_i), mask=q_mask)",
        ]
    else:
        # Per-head Vectorized Multi-Segment / Predicated Split-K Mode
        lines += [
            "    b = pid_0 // HQ",
            "    qh = pid_0 % HQ",
        ]
        for i, seg in enumerate(q_vt.segments):
            lines += [
                f"    d_q{i} = tl.arange(0, {seg.width})",
                f"    q{i} = tl.load(Q{i}_ptr + b * s_q{i}b + qh * s_q{i}h + d_q{i} * s_q{i}d).to(tl.float32) * sm_scale",
            ]
        lines += [
            "    if start_blk >= end_blk:",
            "        tl.store(Part_O_ptr + b * s_ob + qh * s_oh + pid_s * s_os + d_v * s_od, tl.zeros([V_DIM], dtype=tl.float32))",
            "        tl.store(Part_LSE_ptr + b * s_lb + qh * s_lh + pid_s * s_ls, -float('inf'))",
            "        return",
            "    m_i = -float('inf')",
            "    l_i = 0.0",
            "    acc = tl.zeros([V_DIM], dtype=tl.float32)",
            "    for blk in range(start_blk, end_blk):",
            "        qk = tl.zeros([BLOCK_N], dtype=tl.float32)",
        ]
        if not is_paged:
            lines += [
                "        t_abs = blk * BLOCK_N + t_local",
                "        t_mask = t_abs < SEQ_LEN",
            ]
        for i, seg in enumerate(k_vt.segments):
            idx = seg.indexing
            if isinstance(idx, IndirectPageIndexing):
                kh_expr = f"(qh // {idx.head_group})" if idx.head_group > 1 else "qh"
                ih_expr = "qh" if idx.index_per_qhead else kh_expr
                lines += [
                    f"        kp_{i} = tl.load(KIdx{i}_ptr + b * s_ki{i}b + {ih_expr} * s_ki{i}h + blk * s_ki{i}k)",
                    f"        k_tile_{i} = tl.load(K{i}_ptr + b * s_k{i}b + {kh_expr} * s_k{i}h + kp_{i} * s_k{i}p + t_local[:, None] * s_k{i}t + d_q{i}[None, :] * s_k{i}d).to(tl.float32)",
                ]
            else:
                if isinstance(idx, BroadcastIndexing):
                    kh_expr = "0" if idx.phys_heads == 1 else f"(qh // {idx.group_size})"
                else:
                    kh_expr = "qh"
                lines += [
                    f"        k_tile_{i} = tl.load(K{i}_ptr + b * s_k{i}b + {kh_expr} * s_k{i}h + t_abs[:, None] * s_k{i}s + d_q{i}[None, :] * s_k{i}d, mask=t_mask[:, None], other=0.0).to(tl.float32)",
                ]
            lines.append(f"        qk += tl.sum(k_tile_{i} * q{i}[None, :], axis=1)")

        if has_mask:
            t_idx_expr = "blk * BLOCK_N + t_local" if is_paged else "t_abs"
            m_cond = "" if is_paged else ", mask=t_mask, other=0.0"
            lines.append(
                f"        qk += tl.load(Mask_ptr + b * s_mb + qh * s_mh + ({t_idx_expr}) * s_ms{m_cond}).to(tl.float32)"
            )
        if not is_paged:
            lines.append("        qk = tl.where(t_mask, qk, -float('inf'))")

        lines += [
            "        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))",
            "        p = tl.exp(qk - m_ij)",
            "        alpha = tl.exp(m_i - m_ij)",
            "        l_i = l_i * alpha + tl.sum(p, axis=0)",
        ]
        v_idx = v_seg.indexing
        if isinstance(v_idx, IndirectPageIndexing):
            vh_expr = f"(qh // {v_idx.head_group})" if v_idx.head_group > 1 else "qh"
            vih_expr = "qh" if v_idx.index_per_qhead else vh_expr
            lines += [
                f"        vp = tl.load(VIdx_ptr + b * s_vib + {vih_expr} * s_vih + blk * s_vik)",
                f"        v_tile = tl.load(V_ptr + b * s_vb + {vh_expr} * s_vh + vp * s_vp + t_local[:, None] * s_vt + d_v[None, :] * s_vd).to(tl.float32)",
            ]
        else:
            if isinstance(v_idx, BroadcastIndexing):
                vh_expr = "0" if v_idx.phys_heads == 1 else f"(qh // {v_idx.group_size})"
            else:
                vh_expr = "qh"
            lines += [
                f"        v_tile = tl.load(V_ptr + b * s_vb + {vh_expr} * s_vh + t_abs[:, None] * s_vs + d_v[None, :] * s_vd, mask=t_mask[:, None], other=0.0).to(tl.float32)",
            ]
        lines += [
            "        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)",
            "        m_i = m_ij",
            "    acc = acc / l_i",
            "    tl.store(Part_O_ptr + b * s_ob + qh * s_oh + pid_s * s_os + d_v * s_od, acc)",
            "    tl.store(Part_LSE_ptr + b * s_lb + qh * s_lh + pid_s * s_ls, m_i + tl.log(l_i))",
        ]

    # Stage-2 Split-K Reduction Kernel
    lines += [
        "",
        "@triton.jit",
        "def stage2_kernel(",
        "    Part_O_ptr, Part_LSE_ptr, Out_ptr,",
        "    s_ob, s_oh, s_os, s_od,",
        "    s_lb, s_lh, s_ls,",
        "    s_outb, s_outh, s_outd,",
        "    HQ: tl.constexpr, NUM_SPLITS: tl.constexpr, V_DIM: tl.constexpr,",
        "):",
        "    pid = tl.program_id(0)",
        "    b = pid // HQ",
        "    qh = pid % HQ",
        "    s = tl.arange(0, NUM_SPLITS)",
        "    d = tl.arange(0, V_DIM)",
        "    lse = tl.load(Part_LSE_ptr + b * s_lb + qh * s_lh + s * s_ls)",
        "    m = tl.max(lse, axis=0)",
        "    w = tl.exp(lse - m)",
        "    w = w / tl.sum(w, axis=0)",
        "    po = tl.load(Part_O_ptr + b * s_ob + qh * s_oh + s[:, None] * s_os + d[None, :] * s_od)",
        "    out = tl.sum(po * w[:, None], axis=0).to(Out_ptr.dtype.element_ty)",
        "    tl.store(Out_ptr + b * s_outb + qh * s_outh + d * s_outd, out)",
        "",
    ]
    return "\n".join(lines)


def _stride_4d(t: torch.Tensor, permute_12: bool) -> Tuple[int, int, int, int]:
    """Return `(s_b, s_h, s_s, s_d)` whether physical tensor is `(B, H, S, D)` or `(B, S, H, D)`."""
    if permute_12:
        return (t.stride(0), t.stride(2), t.stride(1), t.stride(3))
    return (t.stride(0), 0 if t.shape[1] == 1 else t.stride(1), t.stride(2), t.stride(3))


def get_or_compile_virtual_sdpa_op(
    q_vt: VirtualTensorSpec,
    k_vt: VirtualTensorSpec,
    v_vt: VirtualTensorSpec,
    has_mask: bool,
) -> Tuple[torch._ops.OpOverload, List]:
    """
    Synthesize (or retrieve from structural cache) a specialized Triton custom_op
    and return `(custom_op_overload, ordered_fx_arg_nodes)`.
    """
    hq = q_vt.virtual_shape[1]
    qk_dim = q_vt.virtual_shape[-1]
    v_dim = v_vt.valid_dim
    use_tc_gqa, gqa_group = _can_use_tensor_core_gqa(k_vt, v_vt, hq)
    block_n, is_paged = _determine_block_n(k_vt, v_vt, use_tc_gqa)
    num_splits = 16

    q_perms = tuple(s.permute_12 for s in q_vt.segments)
    k_perms = tuple(s.permute_12 for s in k_vt.segments)
    v_perm = v_vt.segments[0].permute_12

    sig = (
        hq,
        qk_dim,
        v_dim,
        q_vt.structural_signature(),
        k_vt.structural_signature(),
        v_vt.structural_signature(),
        q_perms,
        k_perms,
        v_perm,
        has_mask,
        use_tc_gqa,
        gqa_group,
        block_n,
        is_paged,
        num_splits,
    )

    # Collect runtime FX node arguments in deterministic order
    fx_args = []
    for s in q_vt.segments:
        fx_args.append(s.source_node)
    for s in k_vt.segments:
        fx_args.append(s.source_node)
        if isinstance(s.indexing, IndirectPageIndexing):
            fx_args.append(s.indexing.index_node)
    v_seg = v_vt.segments[0]
    fx_args.append(v_seg.source_node)
    if isinstance(v_seg.indexing, IndirectPageIndexing):
        fx_args.append(v_seg.indexing.index_node)

    if sig in _JIT_OP_CACHE:
        _JIT_STATS["cache_hits"] += 1
        return _JIT_OP_CACHE[sig][0], fx_args

    _JIT_STATS["compiled"] += 1
    src = _synthesize_triton_module_source(
        q_vt, k_vt, v_vt, has_mask, use_tc_gqa, gqa_group, block_n, is_paged, num_splits
    )
    digest = hashlib.sha256(repr(sig).encode("utf-8")).hexdigest()[:12]
    mod_path = os.path.join(tempfile.gettempdir(), f"dvt_jit_sdpa_{digest}.py")
    with open(mod_path, "w", encoding="utf-8") as f:
        f.write(src)

    spec = importlib.util.spec_from_file_location(f"dvt_jit_sdpa_{digest}", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    stage1_fn = mod.stage1_kernel
    stage2_fn = mod.stage2_kernel

    n_q = len(q_vt.segments)
    k_is_ind = [isinstance(s.indexing, IndirectPageIndexing) for s in k_vt.segments]
    v_is_ind = isinstance(v_seg.indexing, IndirectPageIndexing)
    hkv = hq // gqa_group if use_tc_gqa else hq
    sm_scale_default = 1.0 / math.sqrt(qk_dim)

    # Build typed custom_op wrapper dynamically so torch.library / TorchInductor accepts exact arity
    n_total_tensors = len(fx_args) + (1 if has_mask else 0)
    arg_names = [f"t{i}" for i in range(n_total_tensors)]
    typed_sig = ", ".join(f"{a}: torch.Tensor" for a in arg_names)

    def _run_kernel(*tensors: torch.Tensor) -> torch.Tensor:
        q0 = tensors[0]
        BS = q0.shape[0]
        cursor = 0
        kargs = []

        # Q segments
        for i in range(n_q):
            qt = tensors[cursor]
            cursor += 1
            sb, sh, _, sd = _stride_4d(qt, q_perms[i])
            kargs += [qt, sb, sh, sd]

        # K segments
        total_blocks = 0
        seq_len = 0
        for i, is_ind in enumerate(k_is_ind):
            kt = tensors[cursor]
            cursor += 1
            if is_ind:
                idx_t = tensors[cursor]
                cursor += 1
                total_blocks = idx_t.shape[-1]
                seq_len = total_blocks * block_n
                kargs += [
                    kt, kt.stride(0), kt.stride(1), kt.stride(2), kt.stride(3), kt.stride(4),
                    idx_t, idx_t.stride(0), idx_t.stride(1), idx_t.stride(2),
                ]
            else:
                sb, sh, ss, sd = _stride_4d(kt, k_perms[i])
                seq_len = kt.shape[1] if k_perms[i] else kt.shape[2]
                total_blocks = triton.cdiv(seq_len, block_n)
                kargs += [kt, sb, sh, ss, sd]

        # V segment
        vt_t = tensors[cursor]
        cursor += 1
        if v_is_ind:
            vidx_t = tensors[cursor]
            cursor += 1
            kargs += [
                vt_t, vt_t.stride(0), vt_t.stride(1), vt_t.stride(2), vt_t.stride(3), vt_t.stride(4),
                vidx_t, vidx_t.stride(0), vidx_t.stride(1), vidx_t.stride(2),
            ]
        else:
            sb, sh, ss, sd = _stride_4d(vt_t, v_perm)
            kargs += [vt_t, sb, sh, ss, sd]

        if has_mask:
            mt = tensors[cursor]
            cursor += 1
            s_mb = 0 if mt.shape[0] == 1 else mt.stride(0)
            s_mh = 0 if mt.shape[1] == 1 else mt.stride(1)
            s_ms = 0 if mt.shape[-1] == 1 else mt.stride(-1)
            kargs += [mt, s_mb, s_mh, s_ms]

        part_o = torch.empty((BS, hq, num_splits, v_dim), device=q0.device, dtype=torch.float32)
        part_lse = torch.empty((BS, hq, num_splits), device=q0.device, dtype=torch.float32)
        out = torch.empty((BS, hq, 1, v_dim), device=q0.device, dtype=q0.dtype)

        kargs += [
            part_o, part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse, part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            total_blocks, seq_len, sm_scale_default,
        ]
        grid1 = (BS * (hkv if use_tc_gqa else hq), num_splits)
        stage1_fn[grid1](
            *kargs,
            HQ=hq, HKV=hkv, GQA_GROUP=gqa_group, BLOCK_N=block_n,
            V_DIM=v_dim, NUM_SPLITS=num_splits,
            num_warps=4, num_stages=2 if use_tc_gqa else 3,
        )
        stage2_fn[(BS * hq,)](
            part_o, part_lse, out,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2),
            out.stride(0), out.stride(1), out.stride(3),
            HQ=hq, NUM_SPLITS=num_splits, V_DIM=v_dim,
            num_warps=4,
        )
        return out

    def _fake_kernel(*tensors: torch.Tensor) -> torch.Tensor:
        q0 = tensors[0]
        return q0.new_empty((q0.shape[0], hq, 1, v_dim))

    op_name = f"virtual_sdpa_{digest}"
    ns = {"torch": torch, "_run": _run_kernel, "_fake": _fake_kernel}
    exec(
        f"def launch_fn({typed_sig}) -> torch.Tensor:\n"
        f"    return _run({', '.join(arg_names)})\n"
        f"def fake_fn({typed_sig}) -> torch.Tensor:\n"
        f"    return _fake({', '.join(arg_names)})\n",
        ns,
    )
    custom_op = torch.library.custom_op(f"dvt::{op_name}", mutates_args=())(ns["launch_fn"])
    custom_op.register_fake(ns["fake_fn"])
    overload = getattr(torch.ops.dvt, op_name).default
    _JIT_OP_CACHE[sig] = (overload, mod_path)
    return overload, fx_args
