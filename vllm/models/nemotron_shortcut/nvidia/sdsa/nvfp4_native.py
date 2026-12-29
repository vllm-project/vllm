# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA decode attention straight from the NVFP4 K/V cache.

Each decode row attends to its Top-K key positions (the indexer's row): the
kernel reads the selected tokens' packed values and block scales from the
paged cache through the block table, with no FP8 copy of them. It decodes each
token to the FP8 E4M3 bytes FlashInfer's conversion (compact_nvfp4_kv_cache)
writes: E2M1 value times E4M3 block scale over 6, rounded to nearest and
saturated (the 6 stays in the BMM scales). Per block of 16 values, the bytes of
the 8 E2M1 magnitudes are computed once; each packed byte then selects its two
values' bytes (prmt), and the sign is XORed in.

Q.K and P.V are E4M3 dots with FP32 accumulation, with keys and head dims on
the MMA's M side and the row's query heads on N. The online softmax is FP32
over the row's keys in list order, a tile at a time; P is RN_E4M3(448 p) with
an FP32 row sum, as in trtllm-gen's token-sparse kernel. The output is BF16,
with an optional base-2 LSE (decode context parallelism). With few rows, each
row's keys are split over several programs whose partial outputs merge by
their LSEs. Outputs are not bit-identical to trtllm-gen's over the converted
rows: the accumulation order differs.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

_LOG2E = 1.4426950408889634
# E2M1's largest magnitude: the decoded values are divided by it to fit E4M3.
_E2M1_MAX = tl.constexpr(6.0)
# P is scaled by E4M3's largest normal before it is rounded to E4M3.
_P_SCALE = 448.0
# Keys per tile, warps, pipeline stages and the register cap per thread of
# the attention kernel; rows split their keys over 2 to _MAX_SPLITS programs
# while they number fewer than the GPU's SMs.
_BLOCK_N = 64
_NUM_WARPS = 8
_NUM_STAGES = 3
_MAXNREG = 128
_MAX_SPLITS = 16


@triton.jit
def _magnitude_bytes(sf):
    """FP32 block scales `sf` -> (lo, hi, sign) int32: the E4M3 bytes the
    conversion gives E2M1 magnitudes 0, 0.5, 1, 1.5 (lo, byte c for code c)
    and 2, 3, 4, 6 (hi) under each scale, and the sign mask (0x80808080; 0 for
    a NaN scale). The conversion's (m x sf) / 6 compiles to a product with
    c = fl(1/6) = (1 + 2^-25) / 6, so for m = 1.5, 3, 6 it is sf / 4, sf / 2
    and sf exactly (sf has 4 significant bits, and the 2^-25 relative excess
    is below half an FP32 ulp); for m = 0, 0.5, 1, 2, 4 it is m times its
    y1 = sf / 6, an exact scaling."""
    y1 = sf / _E2M1_MAX
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b16 a, b, c, d;
        .reg .f32 z, h1, h3, t2, t4, y3;
        .reg .pred isn;
        mul.rn.f32 z, $3, 0f00000000;
        mul.rn.f32 h1, $3, 0f3F000000;
        mul.rn.f32 t2, $3, 0f40000000;
        mul.rn.f32 t4, $3, 0f40800000;
        mul.rn.f32 h3, $4, 0f3E800000;
        mul.rn.f32 y3, $4, 0f3F000000;
        cvt.rn.satfinite.e4m3x2.f32 a, h1, z;
        cvt.rn.satfinite.e4m3x2.f32 b, h3, $3;
        cvt.rn.satfinite.e4m3x2.f32 c, y3, t2;
        cvt.rn.satfinite.e4m3x2.f32 d, $4, t4;
        mov.b32 $0, {a, b};
        mov.b32 $1, {c, d};
        testp.notanumber.f32 isn, $4;
        selp.b32 $2, 0, 0x80808080, isn;
        }""",
        constraints="=r,=r,=r,f,f",
        args=[y1, sf],
        dtype=(tl.int32, tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _select_bytes(packed, lo, hi, sign):
    """Packed uint8 E2M1 codes (4 consecutive bytes: 8 consecutive dims, low
    nibble first) -> (first, second) uint8: the E4M3 bytes of dims 0-3 and 4-7
    of each 4 packed bytes. prmt selects each code's magnitude byte (code & 7)
    from its block's `lo` / `hi`; each nibble's bit 3, replicated by prmt and
    masked by `sign`, is XORed in as the sign."""
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 m, h, a, g;
        and.b32 m, $2, 0x77777777;
        prmt.b32 $0, $3, $7, m;
        shr.u32 h, m, 16;
        prmt.b32 $1, $3, $7, h;
        shl.b32 a, $2, 4;
        prmt.b32 g, a, $2, 0xD9C8;
        and.b32 g, g, $11;
        xor.b32 $0, $0, g;
        prmt.b32 g, a, $2, 0xFBEA;
        and.b32 g, g, $11;
        xor.b32 $1, $1, g;
        }""",
        constraints="=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        args=[packed, lo, hi, sign],
        dtype=(tl.uint8, tl.uint8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _scale_offsets(token, group, SWIZZLED: tl.constexpr):
    """Byte offsets of tokens' block scales in a page: linear, or in TRT-LLM's
    swizzle of V scales (token and group axes transposed in 4 x 4 tiles)."""
    if SWIZZLED:
        offsets = (
            (token[:, None] // 4 * 4 + group[None, :] // 4) * 16
            + group[None, :] % 4 * 4
            + token[:, None] % 4
        )
    else:
        offsets = token[:, None] * 16 + group[None, :]
    return offsets


@triton.jit
def _decode_fp8(
    DATA,
    SF,
    PAGE_STRIDE,
    SF_PAGE_STRIDE,
    page,
    token,
    live,
    BLOCK_N: tl.constexpr,
    SWIZZLED: tl.constexpr,
    scales=None,
    HAS_SCALES: tl.constexpr = False,
):
    """FP8 E4M3 [BLOCK_N, 256] of the given tokens, the conversion's bytes,
    zero where not live; their block scales `scales` if HAS_SCALES."""
    byte = tl.arange(0, 128)
    group = tl.arange(0, 16)
    packed = tl.load(
        DATA + page[:, None] * PAGE_STRIDE + token[:, None] * 128 + byte[None, :],
        mask=live[:, None],
        other=0,
    )
    if HAS_SCALES:
        sf = scales
    else:
        sf = tl.load(
            SF
            + page[:, None] * SF_PAGE_STRIDE
            + _scale_offsets(token, group, SWIZZLED),
            mask=live[:, None],
            other=0.0,
        )
    # Each packed byte's block scale: one layout conversion, the table shared.
    # Triton compiles only the HAS_SCALES branch it takes, and callers that
    # set HAS_SCALES pass `scales`, so `sf` is never None here.
    sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BLOCK_N, 16, 8)), (BLOCK_N, 128))  # ty: ignore[not-subscriptable]
    lo, hi, sign = _magnitude_bytes(sf.to(tl.float32))
    first, second = _select_bytes(packed, lo, hi, sign)
    dims = tl.join(
        tl.reshape(first, (BLOCK_N, 32, 4)), tl.reshape(second, (BLOCK_N, 32, 4))
    )
    dims = tl.reshape(tl.permute(dims, (0, 1, 3, 2)), (BLOCK_N, 256))
    return dims.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _slots_kernel(
    Positions,
    POS_ROW,
    Lengths,
    Requests,
    BlockTable,
    TABLE_ROW,
    Slots,
    TOP_K: tl.constexpr,
    PAGE: tl.constexpr,
    CHUNK: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
):
    """Slots[row, j] = block_table[request, key // PAGE] * PAGE + key % PAGE for
    the row's live keys, else -1; with lengths, the chunks wholly past a row's
    length are skipped (the attention reads its slots below it only)."""
    row = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * CHUNK
    count = tl.load(Lengths + row) if HAS_LENGTHS else TOP_K
    if first < count:
        cols = first + tl.arange(0, CHUNK)
        key = tl.load(Positions + row * POS_ROW + cols)
        live = (key >= 0) & (cols < count)
        key = tl.maximum(key, 0)
        request = tl.load(Requests + row).to(tl.int64)
        page = tl.load(
            BlockTable + request * TABLE_ROW + key // PAGE, mask=live, other=0
        )
        slot = tl.where(live, page * PAGE + key % PAGE, -1)
        tl.store(Slots + row * TOP_K + cols, slot)


@triton.jit
def _decode_kernel(
    Q,
    Out,
    Lse,
    PartO,
    PartML,
    K,
    V,
    KS,
    VS,
    PAGE_STRIDE,
    SF_PAGE_STRIDE,
    Slots,
    Lengths,
    qk_scale_log2,
    out_scale,
    H: tl.constexpr,
    HB: tl.constexpr,
    TOP_K: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_LENGTHS: tl.constexpr,
    HAS_LSE: tl.constexpr,
    P_SCALE: tl.constexpr,
    SPLITS: tl.constexpr,
):
    """One row's heads [HB block], over split program_id(2) of its keys: the
    output and LSE, or with SPLITS > 1 the FP32 partial output and its
    (max, sum) for _combine_kernel."""
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(2)
    rows = tl.num_programs(0)
    heads = tl.program_id(1) * HB + tl.arange(0, HB)
    hmask = heads < H
    d = tl.arange(0, 256)
    qT = tl.load(
        Q + (row * H + heads[None, :]) * 256 + d[:, None],
        mask=hmask[None, :],
        other=0.0,
    )
    count = tl.minimum(tl.load(Lengths + row), TOP_K) if HAS_LENGTHS else TOP_K
    per = (TOP_K // SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    lo = split * per
    hi = tl.minimum(lo + per, count)
    m_i = tl.full([HB], float("-inf"), tl.float32)
    accT = tl.zeros([256, HB], tl.float32)
    # Row sums per key slot, reduced once at the end.
    l_acc = tl.zeros([BLOCK_N, HB], tl.float32)
    cols = lo + tl.arange(0, BLOCK_N)
    slot = tl.load(Slots + row * TOP_K + cols, mask=cols < hi, other=-1)
    group = tl.arange(0, 16)
    # The V scales of a tile are loaded a tile ahead: they are byte gathers
    # that the loop does not pipeline.
    live = slot >= 0
    sl = tl.maximum(slot, 0).to(tl.int64)
    sf_v = tl.load(
        VS
        + (sl // PAGE)[:, None] * SF_PAGE_STRIDE
        + _scale_offsets(sl % PAGE, group, 1),
        mask=live[:, None],
        other=0.0,
    )
    for start in tl.range(lo, hi, BLOCK_N):
        live = slot >= 0
        sl = tl.maximum(slot, 0).to(tl.int64)
        page = sl // PAGE
        token = sl % PAGE
        cols = start + BLOCK_N + tl.arange(0, BLOCK_N)
        slot = tl.load(Slots + row * TOP_K + cols, mask=cols < hi, other=-1)
        next_live = slot >= 0
        next_sl = tl.maximum(slot, 0).to(tl.int64)
        next_sf_v = tl.load(
            VS
            + (next_sl // PAGE)[:, None] * SF_PAGE_STRIDE
            + _scale_offsets(next_sl % PAGE, group, 1),
            mask=next_live[:, None],
            other=0.0,
        )
        k = _decode_fp8(
            K, KS, PAGE_STRIDE, SF_PAGE_STRIDE, page, token, live, BLOCK_N, 0
        )
        sT = tl.dot(k, qT)  # [BLOCK_N, HB]
        sT = tl.where(live[:, None], sT * qk_scale_log2, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sT, 0))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_use)
        p = tl.exp2(sT - m_use[None, :])
        l_acc = l_acc * alpha[None, :] + p
        p8 = (p * P_SCALE).to(tl.float8e4nv)  # [BLOCK_N, HB]
        v = _decode_fp8(
            V,
            VS,
            PAGE_STRIDE,
            SF_PAGE_STRIDE,
            page,
            token,
            live,
            BLOCK_N,
            1,
            sf_v,
            True,
        )
        accT = tl.dot(tl.trans(v), p8, accT * alpha[None, :])  # [256, HB]
        m_i = m_new
        sf_v = next_sf_v
    l_i = tl.sum(l_acc, 0)
    has = l_i > 0
    if SPLITS == 1:
        inv = tl.where(has, out_scale / tl.where(has, l_i, 1.0), 0.0)
        tl.store(
            Out + (row * H + heads[None, :]) * 256 + d[:, None],
            (accT * inv[None, :]).to(tl.bfloat16),
            mask=hmask[None, :],
        )
        if HAS_LSE:
            lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
            tl.store(Lse + row * H + heads, lse, mask=hmask)
    else:
        inv = tl.where(has, 1.0 / tl.where(has, l_i, 1.0), 0.0)
        tl.store(
            PartO + ((split * rows + row) * H + heads[None, :]) * 256 + d[:, None],
            accT * inv[None, :],
            mask=hmask[None, :],
        )
        partial = PartML + ((split * rows + row) * H + heads) * 2
        tl.store(partial, m_i, mask=hmask)
        tl.store(partial + 1, l_i, mask=hmask)


@triton.jit
def _combine_kernel(
    PartO,
    PartML,
    Out,
    Lse,
    out_scale,
    H: tl.constexpr,
    SPLITS: tl.constexpr,
    HAS_LSE: tl.constexpr,
):
    """A row's head from its splits' partial outputs (FP32), weighted by their
    LSEs: BF16 output, and its base-2 LSE if HAS_LSE."""
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    rows = tl.num_programs(0)
    d = tl.arange(0, 256)
    splits = tl.arange(0, SPLITS)
    partial = PartML + ((splits * rows + row) * H + h) * 2
    m = tl.load(partial)
    sums = tl.load(partial + 1)
    top = tl.max(m, 0)
    top = tl.where(top == float("-inf"), 0.0, top)
    w = tl.where(sums > 0, sums * tl.exp2(m - top), 0.0)
    total = tl.sum(w, 0)
    o = tl.load(PartO + ((splits[:, None] * rows + row) * H + h) * 256 + d[None, :])
    acc = tl.sum(o * w[:, None], 0)
    inv = tl.where(total > 0, out_scale / tl.where(total > 0, total, 1.0), 0.0)
    tl.store(Out + (row * H + h) * 256 + d, (acc * inv).to(tl.bfloat16))
    if HAS_LSE:
        lse = tl.where(
            total > 0, top + tl.log2(tl.where(total > 0, total, 1.0)), float("-inf")
        )
        tl.store(Lse + row * H + h, lse)


def check_supported(top_k: int, head_size: int) -> None:
    """Raise ValueError unless decode() serves this layer: heads 256 wide (the
    kernels' fixed head dim: 128 packed bytes and 16 block scales per token),
    and Top-K rows of a power of two of at least _MAX_SPLITS keys, so that the
    slot chunks (1024 or 512 keys, or all of them) and the splits' shares divide
    them exactly; another Top-K would leave slots unwritten and the attention
    would read stale ones. The rest needs no check: any head count (programs
    pad the heads to a power of two of at least 16 and mask the rest), the
    backend's one page size (64 keys, a whole number of the V scales' 4-token
    swizzle tiles), and the query, FP8 E4M3 by construction (the backend takes
    it quantized wherever K/V are)."""
    if head_size != 256:
        raise ValueError(
            f"SDSA decode from the NVFP4 cache serves head size 256, not {head_size}"
        )
    if top_k < _MAX_SPLITS or top_k & (top_k - 1):
        raise ValueError(
            "SDSA decode from the NVFP4 cache needs a power-of-two Top-K of at "
            f"least {_MAX_SPLITS}, not {top_k}"
        )


def decode(
    query: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    kv_scales: tuple[torch.Tensor, torch.Tensor],
    positions: torch.Tensor,
    requests: torch.Tensor,
    block_table: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
    scratch: tuple[torch.Tensor, torch.Tensor],
    lengths: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> None:
    """Attention of `query`'s rows (FP8 E4M3 [rows, heads, 256], contiguous)
    over their selected NVFP4 tokens into `out` (BF16, the same shape), with
    each row's base-2 LSE into `lse` ([rows, heads] FP32) if given.

    `kv` and `kv_scales` are the cache's K and V packed values ([pages, 1,
    PAGE, 128] uint8) and block scales ([pages, 1, PAGE, 16] E4M3, V's
    swizzled), as nvfp4_split_data_scale views them. `positions` ([rows,
    top_k] int32) holds each row's key positions, valid ones first, then -1
    (or past its `lengths` entry, anything); `requests` ([rows] int32) each
    row's `block_table` row. bmm1 / bmm2 are the scales trtllm-gen takes over
    FlashInfer's conversion of these tokens, its 6 included. `scratch` is an
    int32 tensor for the rows' slots and a tensor for the split partials (see
    scratch_views). No host synchronization: CUDA graph safe."""
    rows, heads, _ = query.shape
    if rows == 0:
        return
    top_k = positions.shape[1]
    k, v = kv
    k_scales, v_scales = kv_scales
    splits = num_splits(rows, num_compute_units(query.device.index))
    slots, part = scratch_views(*scratch, rows, top_k, heads, splits)
    chunk = min(1024 if lengths is None else 512, top_k)
    _slots_kernel[(rows, top_k // chunk)](
        positions,
        positions.stride(0),
        requests if lengths is None else lengths,
        requests,
        block_table,
        block_table.stride(0),
        slots,
        TOP_K=top_k,
        PAGE=k.shape[2],
        CHUNK=chunk,
        HAS_LENGTHS=lengths is not None,
        num_warps=4,
    )
    heads_per_program = max(16, triton.next_power_of_2(heads))
    part_out, part_ml = (out, out) if part is None else part
    out_scale = float(bmm2_scale) / _P_SCALE
    _decode_kernel[(rows, triton.cdiv(heads, heads_per_program), splits)](
        query,
        out,
        out if lse is None else lse,
        part_out,
        part_ml,
        k,
        v,
        k_scales,
        v_scales,
        k.stride(0),
        k_scales.stride(0),
        slots,
        requests if lengths is None else lengths,
        float(bmm1_scale) * _LOG2E,
        out_scale,
        H=heads,
        HB=heads_per_program,
        TOP_K=top_k,
        PAGE=k.shape[2],
        BLOCK_N=_BLOCK_N,
        HAS_LENGTHS=lengths is not None,
        HAS_LSE=lse is not None and splits == 1,
        P_SCALE=_P_SCALE,
        SPLITS=splits,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        maxnreg=_MAXNREG,
    )
    if splits > 1:
        _combine_kernel[(rows, heads)](
            part_out,
            part_ml,
            out,
            out if lse is None else lse,
            out_scale,
            H=heads,
            SPLITS=splits,
            HAS_LSE=lse is not None,
            num_warps=4,
        )


def num_splits(rows: int, sms: int) -> int:
    """Programs per row: one while the rows fill the GPU's `sms` SMs, else 2 to
    _MAX_SPLITS, each over a share of the row's keys."""
    splits = 1
    while splits < _MAX_SPLITS and rows * splits < sms:
        splits *= 2
    return splits


def scratch_views(
    slot_scratch: torch.Tensor,
    part_scratch: torch.Tensor,
    rows: int,
    top_k: int,
    heads: int,
    splits: int,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
    """The rows' slots (int32 [rows, top_k]) in `slot_scratch` and, with
    splits, their partial outputs and (max, sum) pairs (FP32 [splits, rows,
    heads, 256] and [splits, rows, heads, 2]) in `part_scratch`."""
    slots = slot_scratch.view(-1)[: rows * top_k].view(rows, top_k)
    if splits == 1:
        return slots, None
    num_out, num_ml = splits * rows * heads * 256, splits * rows * heads * 2
    flat = part_scratch.view(-1).view(torch.uint8)[: 4 * (num_out + num_ml)]
    parts = flat.view(torch.float32)
    partial_out = parts[:num_out].view(splits, rows, heads, 256)
    return slots, (partial_out, parts[num_out:].view(splits, rows, heads, 2))
