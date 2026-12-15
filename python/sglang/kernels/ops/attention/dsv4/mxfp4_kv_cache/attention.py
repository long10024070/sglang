"""Native sparse attention over the V4.1 row-interleaved MXFP4 layout.

NoPE nibbles and UE8M0 scales are read inside the QK/PV kernel; RoPE remains
BF16, as in the admitted V4-layout FP8 baseline. There is no dequantized cache
or alternate serving fallback.

The kernel uses explicit gfx950 CDNA4 MFMA and padded-LDS layouts (Gluon).
MFMA/LDS layout choices follow the MIT-licensed AMD AITER gfx950 sparse_mla
reference (e75f988551757bed3d3a9a1920f5a8e88b12ebb6459874e1375a40c9885c685e);
the native UE8M0/32 reader and its BF16 RoPE tail are separate code. Each
128-value slab loads its packed payload words and scale bytes directly in the
LDS store layout. Prefill and decode are separate kernels: prefill is one
program per (query row, head block); decode splits the sparse KV window
across programs and merges FP32 partials, with its own dispatch table.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .format import DSV41MXFP4Views, make_dsv41_mxfp4_views


@gluon.jit
def _word_pair(word, scale, BYTE: gl.constexpr):
    pair = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_bf16_fp4 $0, $1, $2;",
        constraints="=v,v,v",
        args=[word >> (BYTE * 8), scale << 23],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )
    return gl.where(scale == 255, 0x7FC07FC0, pair).to(gl.uint32)


@gluon.jit
def _decode_slab_direct(
    Raw, Rope, slots, valid, RS: gl.constexpr, RPS: gl.constexpr, OFFSET: gl.constexpr
):
    word_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 1],
        threads_per_warp=[4, 16],
        warps_per_cta=[gl.num_warps(), 1],
        order=[1, 0],
    )
    value_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 16],
        warps_per_cta=[gl.num_warps(), 1],
        order=[1, 0],
    )
    rs = gl.convert_layout(slots, gl.SliceLayout(1, word_layout))
    vs = gl.convert_layout(valid, gl.SliceLayout(1, word_layout))
    row = gl.where(vs, rs, 0).to(gl.int64)
    w = OFFSET // 8 + gl.arange(0, 16, layout=gl.SliceLayout(0, word_layout))
    mask = vs[:, None] & (w[None, :] < 56)
    base = Raw + row[:, None] * RS
    # Row strides are 16-byte aligned (see make_dsv41_mxfp4_views).
    payload = gl.load((base + w[None, :] * 4).to(gl.pointer_type(gl.uint32)), mask, 0)
    scales = gl.load(base + 224 + w[None, :] // 4, mask, 0).to(gl.uint32)
    p0 = _word_pair(payload, scales, BYTE=0)
    p1 = _word_pair(payload, scales, BYTE=1)
    p2 = _word_pair(payload, scales, BYTE=2)
    p3 = _word_pair(payload, scales, BYTE=3)
    pairs = gl.permute(gl.join(gl.join(p0, p1), gl.join(p2, p3)), (0, 1, 3, 2))
    lo = (pairs & 65535).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    hi = (pairs >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    values = gl.convert_layout(
        gl.reshape(gl.join(lo, hi), (slots.shape[0], 128)), value_layout
    )
    if OFFSET == 384:
        d = OFFSET + gl.arange(0, 128, layout=gl.SliceLayout(0, value_layout))
        rv = gl.convert_layout(row, gl.SliceLayout(1, value_layout))
        vv = gl.convert_layout(vs, gl.SliceLayout(1, value_layout))
        rope = gl.load(
            Rope + rv[:, None] * RPS + d[None, :] - 448,
            vv[:, None] & (d[None, :] >= 448),
            0,
        )
        values = gl.where(d[None, :] < 448, values, rope)
    return values


@gluon.jit
def _split_store(
    acc,
    factor,
    keep,
    Out,
    t,
    OS: gl.constexpr,
    OH: gl.constexpr,
    H: gl.constexpr,
    HEAD0,
    live,
    Freqs,
    Positions,
    FS: gl.constexpr,
    FN: gl.constexpr,
    HAS_ROPE: gl.constexpr,
    OFFSET: gl.constexpr,
    HEAD_BLOCK: gl.constexpr,
):
    """Normalize one 128-column accumulator slice, apply inverse RoPE to the
    last slice's BF16 tail, and store it."""
    out_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 16],
        warps_per_cta=[gl.num_warps(), 1],
        order=[1, 0],
    )
    o = gl.where(keep[:, None], acc * factor[:, None], 0.0).to(gl.bfloat16)
    o = gl.convert_layout(o, out_layout)
    heads = HEAD0 + gl.arange(0, HEAD_BLOCK, layout=gl.SliceLayout(1, out_layout))
    dl = gl.arange(0, 128, layout=gl.SliceLayout(0, out_layout))
    d = OFFSET + dl
    if HAS_ROPE:
        pos = gl.load(Positions + t, live, -1)
        valid_pos = live & (pos >= 0) & (pos < FN)
        if OFFSET == 384:
            is_rope = d >= 448
            freq_index = ((d - 448) // 2) * 2
            cos = gl.load(
                Freqs + pos.to(gl.int64) * FS + freq_index, valid_pos & is_rope, 0
            )
            sin = gl.load(
                Freqs + pos.to(gl.int64) * FS + freq_index + 1, valid_pos & is_rope, 0
            )
            x = o.to(gl.float32)
            partners = gl.gather(x, (dl[None, :] ^ 1) + heads[:, None] * 0, axis=1)
            swapped = gl.where((dl[None, :] & 1) == 0, partners, -partners)
            rotated = gl.fma(x, cos[None, :], swapped * sin[None, :])
            o = gl.where(is_rope[None, :], rotated.to(gl.bfloat16), o)
        o = gl.where(valid_pos, o, 0.0)
    gl.store(Out + t * OS + heads[:, None] * OH + d[None, :], o, heads[:, None] < H)


@gluon.jit
def _split_qk(q0, q1, q2, q3, kv_shared, k_layout: gl.constexpr, acc):
    acc = gl.amd.cdna4.mfma(
        q0, kv_shared.slice(0, 128, dim=1).permute([1, 0]).load(k_layout), acc
    )
    acc = gl.amd.cdna4.mfma(
        q1, kv_shared.slice(128, 128, dim=1).permute([1, 0]).load(k_layout), acc
    )
    acc = gl.amd.cdna4.mfma(
        q2, kv_shared.slice(256, 128, dim=1).permute([1, 0]).load(k_layout), acc
    )
    acc = gl.amd.cdna4.mfma(
        q3, kv_shared.slice(384, 128, dim=1).permute([1, 0]).load(k_layout), acc
    )
    return acc


@gluon.jit
def _split_step(
    q0,
    q1,
    q2,
    q3,
    kv_shared,
    valid,
    maximum,
    denominator,
    a0,
    a1,
    a2,
    a3,
    k_layout: gl.constexpr,
    v_layout: gl.constexpr,
    p_layout: gl.constexpr,
    column_layout: gl.constexpr,
    matrix: gl.constexpr,
    SCALE: gl.constexpr,
    HEAD_BLOCK: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """One online-softmax step of the column-split kernels over a staged tile."""
    logits = _split_qk(
        q0,
        q1,
        q2,
        q3,
        kv_shared,
        k_layout,
        gl.zeros((HEAD_BLOCK, BLOCK), gl.float32, layout=matrix),
    ) * (SCALE * 1.4426950408889634)
    valid_scores = gl.convert_layout(valid, column_layout)
    logits = gl.where(valid_scores[None, :], logits, -float("inf"))
    next_maximum = gl.maximum(maximum, gl.max(logits, axis=1))
    origin = gl.where(next_maximum == -float("inf"), 0.0, next_maximum)
    old_weight = gl.exp2(maximum - origin)
    probabilities = gl.exp2(logits - origin[:, None])
    p_dot = gl.convert_layout(probabilities.to(gl.bfloat16), p_layout)
    a0 = gl.amd.cdna4.mfma(
        p_dot, kv_shared.slice(0, 128, dim=1).load(v_layout), a0 * old_weight[:, None]
    )
    a1 = gl.amd.cdna4.mfma(
        p_dot, kv_shared.slice(128, 128, dim=1).load(v_layout), a1 * old_weight[:, None]
    )
    a2 = gl.amd.cdna4.mfma(
        p_dot, kv_shared.slice(256, 128, dim=1).load(v_layout), a2 * old_weight[:, None]
    )
    a3 = gl.amd.cdna4.mfma(
        p_dot, kv_shared.slice(384, 128, dim=1).load(v_layout), a3 * old_weight[:, None]
    )
    denominator = denominator * old_weight + gl.sum(probabilities, axis=1)
    return next_maximum, denominator, a0, a1, a2, a3


@gluon.jit(do_not_specialize=["N", "LN"])
def _decode_partial(
    Q,
    K,
    KR,
    E,
    ER,
    Indices,
    EI,
    L,
    EL,
    Sink,
    Active,
    Loc,
    Freqs,
    Positions,
    Out,
    PartAcc,
    PartMax,
    PartDen,
    N,
    LN,
    H: gl.constexpr,
    QS: gl.constexpr,
    QH: gl.constexpr,
    OS: gl.constexpr,
    OH: gl.constexpr,
    KS: gl.constexpr,
    KRS: gl.constexpr,
    ES: gl.constexpr,
    ERS: gl.constexpr,
    KN: gl.constexpr,
    EN: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    HAS_SINK: gl.constexpr,
    HAS_ACTIVE: gl.constexpr,
    HAS_LOC: gl.constexpr,
    HAS_ROPE: gl.constexpr,
    FS: gl.constexpr,
    FN: gl.constexpr,
    SCALE: gl.constexpr,
    BLOCK: gl.constexpr,
    HEAD_BLOCK: gl.constexpr,
    KV_PAD: gl.constexpr,
    SPLITS0: gl.constexpr,
    SPLITS1: gl.constexpr,
    CHUNK0: gl.constexpr,
    CHUNK1: gl.constexpr,
):
    matrix: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, gl.num_warps()],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, matrix, 16)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, matrix, 16)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, matrix, 16)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, matrix, 16)
    row_layout: gl.constexpr = gl.SliceLayout(1, matrix)
    column_layout: gl.constexpr = gl.SliceLayout(0, matrix)
    gather_layout: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[1, 8],
        threads_per_warp=[4, 16],
        warps_per_cta=[gl.num_warps(), 1],
        order=[1, 0],
    )
    slot_layout: gl.constexpr = gl.SliceLayout(1, gather_layout)
    if KV_PAD == 0:
        shared_layout: gl.constexpr = (
            gl.amd.cdna4.compute_efficient_padded_shared_layout(
                k_layout, [BLOCK, 512], gl.bfloat16, is_k_contig=False
            )
        )
    else:
        shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[512, KV_PAD]], [BLOCK, 512], [1, 0]
        )
    SPLITS: gl.constexpr = SPLITS0 + SPLITS1
    kv_shared = gl.allocate_shared_memory(gl.bfloat16, [BLOCK, 512], shared_layout)
    t = gl.program_id(0).to(gl.int64)
    split = gl.program_id(2)
    live_count = N
    if HAS_ACTIVE:
        live_count = gl.minimum(gl.maximum(gl.load(Active), 0), N)
    live = t < live_count
    if HAS_LOC:
        # Allocator location 0 marks graph padding or a ragged-verify hole.
        live = live & (t < LN)
        live = live & (gl.load(Loc + t, live, 0) > 0)
    head0 = gl.program_id(1) * HEAD_BLOCK
    # Load Q straight into the MFMA A-operand layout (no LDS round trip);
    # small decode grids are latency bound and the convert costs a barrier.
    qh = head0 + gl.arange(0, HEAD_BLOCK, layout=gl.SliceLayout(1, q_layout))
    qd = gl.arange(0, 128, layout=gl.SliceLayout(0, q_layout))
    qm = live & (qh[:, None] < H)
    qb = Q + t * QS + qh[:, None] * QH + qd[None, :]
    q0 = gl.load(qb, qm, 0)
    q1 = gl.load(qb + 128, qm, 0)
    q2 = gl.load(qb + 256, qm, 0)
    q3 = gl.load(qb + 384, qm, 0)
    maximum = gl.full((HEAD_BLOCK,), -float("inf"), gl.float32, layout=row_layout)
    denominator = gl.zeros((HEAD_BLOCK,), gl.float32, layout=row_layout)
    a0 = gl.zeros((HEAD_BLOCK, 128), gl.float32, layout=matrix)
    a1 = gl.zeros((HEAD_BLOCK, 128), gl.float32, layout=matrix)
    a2 = gl.zeros((HEAD_BLOCK, 128), gl.float32, layout=matrix)
    a3 = gl.zeros((HEAD_BLOCK, 128), gl.float32, layout=matrix)
    for segment in gl.static_range(2):
        if segment == 0 or HAS_EXTRA:
            if segment == 0:
                raw, rope, indices, lengths = K, KR, Indices, L
                stride, rope_stride, capacity, width, index_stride = KS, KRS, KN, NK, IS
                first = split * CHUNK0
                last = first + CHUNK0
                mine = split < SPLITS0
            else:
                raw, rope, indices, lengths = E, ER, EI, EL
                stride, rope_stride, capacity, width, index_stride = (
                    ES,
                    ERS,
                    EN,
                    NE,
                    EIS,
                )
                first = (split - SPLITS0) * CHUNK1
                last = first + CHUNK1
                mine = split >= SPLITS0
                if SPLITS1 == 0:
                    # No dedicated extra-stream splits: split 0 reads it in full.
                    first = split * 0
                    last = first + NE
                    mine = split == 0
            length = gl.minimum(gl.maximum(gl.load(lengths + t, live, 0), 0), width)
            last = gl.minimum(last, length)
            last = gl.where(mine, last, 0)
            first = gl.where(mine, first, 0)
            tile_col = gl.arange(0, BLOCK, layout=slot_layout)
            for start in range(first, last, BLOCK):
                col = start + tile_col
                slots = gl.load(indices + t * index_stride + col, col < last, -1)
                valid = (col < last) & (slots >= 0) & (slots < capacity)
                for slab in gl.static_range(4):
                    values = _decode_slab_direct(
                        raw, rope, slots, valid, stride, rope_stride, OFFSET=slab * 128
                    )
                    kv_shared.slice(slab * 128, 128, dim=1).store(values)
                maximum, denominator, a0, a1, a2, a3 = _split_step(
                    q0,
                    q1,
                    q2,
                    q3,
                    kv_shared,
                    valid,
                    maximum,
                    denominator,
                    a0,
                    a1,
                    a2,
                    a3,
                    k_layout,
                    v_layout,
                    p_layout,
                    column_layout,
                    matrix,
                    SCALE,
                    HEAD_BLOCK,
                    BLOCK,
                )
    head_row = gl.program_id(1) * HEAD_BLOCK + gl.arange(
        0, HEAD_BLOCK, layout=row_layout
    )
    if SPLITS == 1:
        sink = gl.full((HEAD_BLOCK,), -float("inf"), gl.float32, layout=row_layout)
        if HAS_SINK:
            sink = (
                gl.load(Sink + head_row, head_row < H, -float("inf"))
                * 1.4426950408889634
            )
        final_maximum = gl.maximum(maximum, sink)
        origin = gl.where(gl.abs(final_maximum) == float("inf"), 0.0, final_maximum)
        old_weight = gl.exp2(maximum - origin)
        denominator = denominator * old_weight + gl.exp2(sink - origin)
        factor = old_weight / denominator
        keep = live & (denominator > 0) & (sink != float("inf"))
        _split_store(
            a0,
            factor,
            keep,
            Out,
            t,
            OS,
            OH,
            H,
            head0,
            live,
            Freqs,
            Positions,
            FS,
            FN,
            HAS_ROPE,
            0,
            HEAD_BLOCK,
        )
        _split_store(
            a1,
            factor,
            keep,
            Out,
            t,
            OS,
            OH,
            H,
            head0,
            live,
            Freqs,
            Positions,
            FS,
            FN,
            HAS_ROPE,
            128,
            HEAD_BLOCK,
        )
        _split_store(
            a2,
            factor,
            keep,
            Out,
            t,
            OS,
            OH,
            H,
            head0,
            live,
            Freqs,
            Positions,
            FS,
            FN,
            HAS_ROPE,
            256,
            HEAD_BLOCK,
        )
        _split_store(
            a3,
            factor,
            keep,
            Out,
            t,
            OS,
            OH,
            H,
            head0,
            live,
            Freqs,
            Positions,
            FS,
            FN,
            HAS_ROPE,
            384,
            HEAD_BLOCK,
        )
    else:
        cols = gl.arange(0, 128, layout=column_layout)
        base = (t * SPLITS + split) * H + head_row
        pa = PartAcc + base[:, None] * 512 + cols[None, :]
        pm = (head_row < H)[:, None]
        gl.store(pa, a0, pm)
        gl.store(pa + 128, a1, pm)
        gl.store(pa + 256, a2, pm)
        gl.store(pa + 384, a3, pm)
        gl.store(PartMax + base, maximum, head_row < H)
        gl.store(PartDen + base, denominator, head_row < H)


@triton.jit(do_not_specialize=["N", "LN"])
def _decode_combine(
    PartAcc,
    PartMax,
    PartDen,
    Sink,
    Active,
    Loc,
    Freqs,
    Positions,
    Out,
    N,
    LN,
    H: tl.constexpr,
    OS: tl.constexpr,
    OH: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_POW2: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HAS_ACTIVE: tl.constexpr,
    HAS_LOC: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    FS: tl.constexpr,
    FN: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    live_count = N
    if HAS_ACTIVE:
        live_count = tl.minimum(tl.maximum(tl.load(Active), 0), N)
    live = t < live_count
    if HAS_LOC:
        live = live & (t < LN)
        live = live & (tl.load(Loc + t, live, 0) > 0)
    s = tl.arange(0, SPLIT_POW2)
    smask = (s < SPLITS) & live
    base = (t * SPLITS + s) * H + h
    m = tl.load(PartMax + base, smask, -float("inf"))
    den = tl.load(PartDen + base, smask, 0.0)
    sink = -float("inf")
    if HAS_SINK:
        sink = tl.load(Sink + h) * 1.4426950408889634
    final_maximum = tl.maximum(tl.max(m, 0), sink)
    origin = tl.where(tl.abs(final_maximum) == float("inf"), 0.0, final_maximum)
    weight = tl.where(smask, tl.exp2(m - origin), 0.0)
    denominator = tl.sum(den * weight, 0) + tl.exp2(sink - origin)
    d = tl.arange(0, 512)
    acc = tl.load(PartAcc + base[:, None] * 512 + d[None, :], smask[:, None], 0.0)
    acc = tl.sum(acc * weight[:, None], 0)
    output = acc / denominator
    keep = live & (denominator > 0) & (sink != float("inf"))
    output = tl.where(keep, output, 0.0).to(tl.bfloat16)
    if HAS_ROPE:
        pos = tl.load(Positions + t, live, -1)
        valid_pos = live & (pos >= 0) & (pos < FN)
        x = tl.reshape(output.to(tl.float32), (256, 2))
        even, odd = tl.split(x)
        pair = tl.arange(0, 256)
        is_rope = pair >= 224
        fi = (pair - 224) * 2
        cos = tl.load(Freqs + pos.to(tl.int64) * FS + fi, valid_pos & is_rope, 0.0)
        sin = tl.load(Freqs + pos.to(tl.int64) * FS + fi + 1, valid_pos & is_rope, 0.0)
        rot_even = tl.fma(even, cos, odd * sin)
        rot_odd = tl.fma(odd, cos, -even * sin)
        new_even = tl.where(is_rope, rot_even.to(tl.bfloat16), even.to(tl.bfloat16))
        new_odd = tl.where(is_rope, rot_odd.to(tl.bfloat16), odd.to(tl.bfloat16))
        output = tl.reshape(tl.join(new_even, new_odd), (512,))
        output = tl.where(valid_pos, output, 0.0).to(tl.bfloat16)
    tl.store(Out + t * OS + h * OH + d, output)


# Decode with a compressed stream or more than 16 SWA-only rows runs the HIP
# split-KV kernel. Small SWA-only batches (DSPARK verify of a few requests)
# run the Gluon kernel below, with (BLOCK, num_warps, num_stages, KV_PAD,
# target programs) chosen by paired CUDA-graph timing against FP8 at TP2
# (32 query heads per rank).
_HIP_SWA_MIN_ROWS = 17
_GLUON_DECODE_CONFIG = (32, 4, 1, 16, 1024)


_DECODE_MAX_PARTIAL_ROWS = 1024


def _decode_head_block(n: int) -> int:
    """Heads per decode program: 16 for small batches (more programs to
    cover the GPU), 32 otherwise."""
    return 16 if n <= 64 else 32


def _decode_splits(
    n: int, h: int, nk: int, ne: int, block: int, target_programs: int
) -> tuple[int, int, int, int]:
    """KV splits for the decode kernel: (primary splits, extra splits, primary
    chunk, extra chunk). One split when the row/head grid already fills the GPU."""
    head_blocks = triton.cdiv(h, _decode_head_block(n))
    tiles0 = max(1, triton.cdiv(nk, block))
    tiles1 = triton.cdiv(ne, block) if ne else 0
    total = tiles0 + tiles1
    want = max(1, math.ceil(target_programs / max(1, n * head_blocks)))
    cap = max(1, _DECODE_MAX_PARTIAL_ROWS // max(1, n * head_blocks))
    splits = max(1, min(total, want, cap))
    if splits == 1:
        # One program reads both streams in full (the kernel treats SPLITS1 == 0
        # with an extra stream as "split 0 owns the whole extra stream").
        return 1, 0, tiles0 * block, block
    s1 = max(1, min(tiles1, round(splits * tiles1 / total))) if tiles1 else 0
    s0 = max(1, min(tiles0, splits - s1))
    chunk0 = triton.cdiv(tiles0, s0) * block
    chunk1 = triton.cdiv(tiles1, s1) * block if s1 else block
    return s0, s1, chunk0, chunk1


def _check_cache(cache: DSV41MXFP4Views, device: torch.device) -> None:
    validated = make_dsv41_mxfp4_views(cache.raw, layout_version=cache.layout_version)
    if cache.raw.device != device:
        raise ValueError("All attention tensors must share the query device")
    for actual, expected in (
        (cache.nope.payload, validated.nope.payload),
        (cache.nope.scales, validated.nope.scales),
        (cache.rope, validated.rope),
    ):
        if (
            actual.data_ptr() != expected.data_ptr()
            or actual.shape != expected.shape
            or actual.stride() != expected.stride()
            or actual.dtype != expected.dtype
            or actual.device != expected.device
        ):
            raise ValueError("V4.1 cache views must describe the declared physical row")
    if (
        cache.nope.logical_width != validated.nope.logical_width
        or cache.nope.layout_version != validated.nope.layout_version
    ):
        raise ValueError("V4.1 cache views must describe the declared physical row")


def _check_indices(
    indices: torch.Tensor,
    lengths: torch.Tensor,
    n: int | None,
    device: torch.device,
) -> None:
    rows = indices.shape[0] if indices.ndim == 2 else -1
    if (
        indices.device != device
        or lengths.device != device
        or indices.ndim != 2
        or (n is not None and rows != n)
        or indices.stride(1) != 1
        or indices.stride(0) < indices.shape[1]
        or indices.dtype not in (torch.int32, torch.int64)
        or lengths.shape != (rows,)
        or not lengths.is_contiguous()
        or lengths.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Sparse indices require integer [n, width] and lengths [n]")


def _check_query(q: torch.Tensor, softmax_scale: float) -> None:
    if q.device.type != "cuda" or torch.version.hip is None:
        raise ValueError("Native V4.1 MXFP4 attention requires ROCm gfx950")
    if not torch.cuda.get_device_properties(q.device).gcnArchName.startswith("gfx950"):
        raise ValueError("Native V4.1 MXFP4 attention requires ROCm gfx950")
    if (
        q.ndim != 3
        or q.shape[1] <= 0
        or q.shape[2] != 512
        or q.dtype != torch.bfloat16
        or q.stride(2) != 1
        or q.stride(1) < 512
        or q.stride(0) < q.shape[1] * q.stride(1)
    ):
        raise ValueError("V4.1 queries require non-overlapping BF16 [n, h, 512]")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")


def _check_row_controls(
    *,
    sink: torch.Tensor | None,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    heads: int,
    device: torch.device,
) -> None:
    if live_locations is not None and (
        live_locations.device != device
        or live_locations.ndim != 1
        or not live_locations.is_contiguous()
        or live_locations.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("live_locations requires a contiguous device integer [rows]")
    if sink is not None and (
        sink.device != device
        or sink.dtype != torch.float32
        or sink.ndim != 1
        or sink.numel() < heads
        or sink.stride(0) != 1
    ):
        raise ValueError("sink requires at least h contiguous FP32 logits")
    if active_rows is not None and (
        active_rows.device != device
        or active_rows.numel() != 1
        or not active_rows.is_contiguous()
        or active_rows.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("active_rows requires one device integer")


def _check_or_alloc_out(q: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    if out is None:
        return torch.empty_like(q, memory_format=torch.contiguous_format)
    if (
        out.device != q.device
        or out.dtype != q.dtype
        or out.shape != q.shape
        or out.stride(2) != 1
        or out.stride(1) < 512
        or out.stride(0) < q.shape[1] * out.stride(1)
    ):
        raise ValueError("out requires non-overlapping BF16 [n, h, 512]")
    return out


def _check_inv_rope(
    inv_rope: tuple[torch.Tensor, torch.Tensor], *, rows: int, device: torch.device
) -> None:
    freqs, positions = inv_rope
    if (
        freqs.device != device
        or freqs.dtype != torch.float32
        or freqs.ndim != 2
        or freqs.shape[1] != 64
        or freqs.stride(1) != 1
        or freqs.stride(0) < 64
        or positions.device != device
        or positions.dtype not in (torch.int32, torch.int64)
        or positions.shape != (rows,)
        or not positions.is_contiguous()
    ):
        raise ValueError("Inverse RoPE requires FP32 [positions, 64] and integer [n]")


def _prepare(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> tuple:
    _check_query(q, softmax_scale)
    n, h, _ = q.shape
    # With live_locations, metadata rows may be fewer or more than the queries:
    # rows past any metadata tensor, or with location <= 0, are inactive.
    rows = None if live_locations is not None else n
    _check_cache(cache, q.device)
    _check_indices(indices, lengths, rows, q.device)
    _check_row_controls(
        sink=sink,
        active_rows=active_rows,
        live_locations=live_locations,
        heads=h,
        device=q.device,
    )
    has_extra = extra_cache is not None
    if has_extra:
        if extra_indices is None or extra_lengths is None:
            raise ValueError("The extra cache requires both sparse indices and lengths")
        _check_cache(extra_cache, q.device)
        _check_indices(extra_indices, extra_lengths, rows, q.device)
    else:
        if extra_indices is not None or extra_lengths is not None:
            raise ValueError("Extra sparse metadata requires an extra cache")
        extra_cache, extra_indices, extra_lengths = cache, indices, lengths
    out = _check_or_alloc_out(q, out)
    if inv_rope is not None:
        _check_inv_rope(inv_rope, rows=n, device=q.device)
        freqs, positions = inv_rope
    else:
        freqs = positions = out
    live_rows = n
    if live_locations is not None:
        live_rows = min(n, live_locations.shape[0], indices.shape[0])
        if has_extra:
            live_rows = min(live_rows, extra_indices.shape[0])
    return (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        inv_rope is not None,
    )


def _run_prefill(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        has_rope,
    ) = _prepare(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
    if n:
        from .attention_hip import hip_prefill

        return hip_prefill(
            q,
            cache,
            indices,
            extra_cache if has_extra else None,
            extra_indices if has_extra else None,
            lengths=lengths,
            sink=sink,
            extra_lengths=extra_lengths if has_extra else None,
            softmax_scale=softmax_scale,
            active_rows=active_rows,
            live_locations=live_locations,
            live_rows=live_rows,
            inv_rope=(freqs, positions) if has_rope else None,
            out=out,
        )
    return out


def _gluon_decode(
    *,
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    extra_cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    extra_indices: torch.Tensor,
    lengths: torch.Tensor,
    extra_lengths: torch.Tensor,
    sink: torch.Tensor | None,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    freqs: torch.Tensor,
    positions: torch.Tensor,
    out: torch.Tensor,
    live_rows: int,
    has_extra: bool,
    has_rope: bool,
    softmax_scale: float,
) -> None:
    """Short SWA-only decode: Gluon split-KV partials, then the FP32 combine."""
    n, h, _ = q.shape
    block, warps, stages, kv_pad, target = _GLUON_DECODE_CONFIG
    nk = indices.shape[1]
    ne = extra_indices.shape[1] if has_extra else 0
    s0, s1, c0, c1 = _decode_splits(n, h, nk, ne, block, target)
    total = s0 + s1
    if total > 1:
        part_acc = torch.empty(
            (n * total * h, 512), device=q.device, dtype=torch.float32
        )
        part_max = torch.empty((n * total * h,), device=q.device, dtype=torch.float32)
        part_den = torch.empty_like(part_max)
    else:
        part_acc = part_max = part_den = out
    sink_arg = sink if sink is not None else out
    active_arg = active_rows if active_rows is not None else out
    loc_arg = live_locations if live_locations is not None else out
    flags = dict(
        HAS_SINK=sink is not None,
        HAS_ACTIVE=active_rows is not None,
        HAS_LOC=live_locations is not None,
        HAS_ROPE=has_rope,
        FS=freqs.stride(0) if has_rope else 0,
        FN=freqs.shape[0] if has_rope else 0,
    )
    head_block = _decode_head_block(n)
    _decode_partial[(n, triton.cdiv(h, head_block), total)](
        q,
        cache.raw,
        cache.rope,
        extra_cache.raw,
        extra_cache.rope,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink_arg,
        active_arg,
        loc_arg,
        freqs,
        positions,
        out,
        part_acc,
        part_max,
        part_den,
        N=n,
        LN=live_rows,
        H=h,
        QS=q.stride(0),
        QH=q.stride(1),
        OS=out.stride(0),
        OH=out.stride(1),
        KS=cache.raw.stride(0),
        KRS=cache.rope.stride(0),
        ES=extra_cache.raw.stride(0),
        ERS=extra_cache.rope.stride(0),
        KN=cache.raw.shape[0],
        EN=extra_cache.raw.shape[0],
        IS=indices.stride(0),
        EIS=extra_indices.stride(0),
        NK=nk,
        NE=ne,
        HAS_EXTRA=has_extra,
        SCALE=softmax_scale,
        BLOCK=block,
        HEAD_BLOCK=head_block,
        KV_PAD=kv_pad,
        SPLITS0=s0,
        SPLITS1=s1,
        CHUNK0=c0,
        CHUNK1=c1,
        num_warps=warps,
        num_stages=stages,
        **flags,
    )
    if total > 1:
        _decode_combine[(n, h)](
            part_acc,
            part_max,
            part_den,
            sink_arg,
            active_arg,
            loc_arg,
            freqs,
            positions,
            out,
            N=n,
            LN=live_rows,
            H=h,
            OS=out.stride(0),
            OH=out.stride(1),
            SPLITS=total,
            SPLIT_POW2=triton.next_power_of_2(total),
            num_warps=4,
            enable_fp_fusion=False,
            **flags,
        )


def _run_decode(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None,
    extra_indices: torch.Tensor | None,
    extra_lengths: torch.Tensor | None,
    softmax_scale: float,
    active_rows: torch.Tensor | None,
    live_locations: torch.Tensor | None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    (
        n,
        live_rows,
        h,
        has_extra,
        cache,
        extra_cache,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        sink,
        active_rows,
        freqs,
        positions,
        out,
        has_rope,
    ) = _prepare(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
    if not n:
        return out
    if has_extra or n >= _HIP_SWA_MIN_ROWS:
        from .attention_hip import hip_decode

        return hip_decode(
            q,
            cache,
            indices,
            extra_cache if has_extra else None,
            extra_indices if has_extra else None,
            lengths=lengths,
            sink=sink,
            extra_lengths=extra_lengths if has_extra else None,
            softmax_scale=softmax_scale,
            active_rows=active_rows,
            live_locations=live_locations,
            live_rows=live_rows,
            inv_rope=(freqs, positions) if has_rope else None,
            out=out,
        )
    _gluon_decode(
        q=q,
        cache=cache,
        extra_cache=extra_cache,
        indices=indices,
        extra_indices=extra_indices,
        lengths=lengths,
        extra_lengths=extra_lengths,
        sink=sink,
        active_rows=active_rows,
        live_locations=live_locations,
        freqs=freqs,
        positions=positions,
        out=out,
        live_rows=live_rows,
        has_extra=has_extra,
        has_rope=has_rope,
        softmax_scale=softmax_scale,
    )
    return out


def dsv41_mxfp4_prefill(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    softmax_scale: float = 512**-0.5,
    active_rows: torch.Tensor | None = None,
    live_locations: torch.Tensor | None = None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attend BF16 [n, h, 512] queries to sparse SWA and compressed rows.

    For each query, the first clamped ``lengths[t]`` entries of ``indices[t]``
    name logical SWA slots. Optional ``extra_*`` appends an independent set of
    compressed slots. Negative/out-of-capacity slots are skipped; repeated
    slots count repeatedly. Causality and request ownership are encoded by the
    caller's indices. K and V share the decoded 512 values. A natural-log sink
    per head contributes a zero-valued virtual key exactly once.

    ``active_rows`` is read on every graph replay: inactive queries write zero
    and read no query/cache/position data. Empty/all-invalid rows return zero,
    including absent or -inf sinks; +inf sinks also return zero. ``inv_rope``
    is (FP32 interleaved cosine/sine table [positions, 64], integer [n]); it
    inverse-rotates the BF16-rounded output tail. Out-of-range positions yield
    a zero row. ``out`` permits allocation-free graph output reuse.

    ``live_locations`` (integer [rows], read on every replay) folds graph
    padding into the kernel: query t is inactive when t is past the rows of
    ``live_locations`` or of any sparse metadata, or when its location is
    <= 0. Metadata may then have any row count; no host-side padding,
    slicing or length masking is needed.
    """
    return _run_prefill(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )


def dsv41_mxfp4_decode(
    q: torch.Tensor,
    cache: DSV41MXFP4Views,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    sink: torch.Tensor | None,
    *,
    extra_cache: DSV41MXFP4Views | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lengths: torch.Tensor | None = None,
    softmax_scale: float = 512**-0.5,
    active_rows: torch.Tensor | None = None,
    live_locations: torch.Tensor | None = None,
    inv_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode/target-verify attention with the ``dsv41_mxfp4_prefill`` contract.

    Decode runs its own split-KV kernels (partial + combine) and dispatch
    table; it shares only host-side validation with prefill.
    """
    return _run_decode(
        q,
        cache,
        indices,
        lengths,
        sink,
        extra_cache=extra_cache,
        extra_indices=extra_indices,
        extra_lengths=extra_lengths,
        softmax_scale=softmax_scale,
        active_rows=active_rows,
        live_locations=live_locations,
        inv_rope=inv_rope,
        out=out,
    )
