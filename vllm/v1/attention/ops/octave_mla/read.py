# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-side unpack for the octave3_mla KV cache: gathered rows -> bf16 tile in
the rotated space (layout in `__init__`). Four codes become four centroid bytes
with one v_perm_b32 (ROCM_OCTAVE's trick); the bytes are the int8 centroids
offset by 128, so each converts with one v_cvt_f32_ubyte and one FMA."""

from vllm.triton_utils import tl, triton

# Lloyd-Max 3-bit centroids (x 59) + 128 as bytes: codes 0..3 in _LUT_LO,
# 4..7 in _LUT_HI.
_LUT_LO = tl.constexpr(1 | 49 << 8 | 83 << 16 | 114 << 24)
_LUT_HI = tl.constexpr(-3166834)  # 142 | 173 << 8 | 207 << 16 | 255 << 24 as int32
_ASM_PERM = tl.constexpr("v_perm_b32 $0, $1, $2, $3")


@triton.jit
def _perm(sel):
    return tl.inline_asm_elementwise(
        asm=_ASM_PERM,
        constraints="=v,v,v,v",
        args=[
            tl.full(sel.shape, _LUT_HI, tl.int32),
            tl.full(sel.shape, _LUT_LO, tl.int32),
            sel,
        ],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _byte(u, J: tl.constexpr, s):
    """Centroid byte J of four looked-up codes, scaled: (b - 128) * s, bf16."""
    return (((u >> (8 * J)) & 255).to(tl.float32) * s - 128.0 * s).to(tl.bfloat16)


@triton.jit
def _quad_values(w2, h2, s, QI: tl.constexpr):
    """Dims 16 w + 4 QI + j (j = 0..3) of every 2-bit word w, as four [K, W] tiles."""
    u = _perm(((w2 >> (2 * QI)) & 0x03030303) | (((h2 >> QI) & 0x01010101) << 2))
    return _byte(u, 0, s), _byte(u, 1, s), _byte(u, 2, s), _byte(u, 3, s)


@triton.jit
def load_octave3_rows(
    cache_ptr, slots, valid, row_pitch, BLOCK_K: tl.constexpr, LATENT: tl.constexpr
):
    """Gather BLOCK_K packed rows as a bf16 [BLOCK_K, LATENT] tile (rotated space).

    2-bit word w holds dims 16 w + 4 i + j at bits 2 i of byte j; 1-bit word v
    holds dims 32 v + 4 k + j at bit k of byte j. Per 2-bit word, quad i is one
    v_perm; the 16 per-word streams are woven into dim order with interleaves
    (no reshape), like the mxfp4 read.
    """
    base = cache_ptr + slots[:, None].to(tl.int64) * row_pitch  # [K, 1]
    m = valid[:, None]
    wp = base.to(tl.pointer_type(tl.int32))
    w2 = tl.load(wp + tl.arange(0, LATENT // 16)[None, :], mask=m, other=0)
    w1 = tl.load(
        wp + LATENT // 16 + tl.arange(0, LATENT // 32)[None, :], mask=m, other=0
    )
    # 1-bit word for 2-bit word w: w1[w // 2] >> 4 (w % 2).
    h2 = tl.interleave(w1, w1 >> 4)
    sp = (base + 3 * (LATENT // 8)).to(tl.pointer_type(tl.float16))
    s = tl.load(sp + tl.arange(0, LATENT // 64)[None, :], mask=m, other=0.0).to(
        tl.float32
    )
    s = tl.interleave(s, s)
    s = tl.interleave(s, s)  # [K, LATENT // 16]: the scale of word w
    a0, a1, a2, a3 = _quad_values(w2, h2, s, 0)
    b0, b1, b2, b3 = _quad_values(w2, h2, s, 1)
    c0, c1, c2, c3 = _quad_values(w2, h2, s, 2)
    d0, d1, d2, d3 = _quad_values(w2, h2, s, 3)
    # Within word w the dim offset is 4 i + j: interleave over i's high bit,
    # i's low bit, j's high bit, then j's low bit.
    t00 = tl.interleave(tl.interleave(a0, c0), tl.interleave(b0, d0))
    t01 = tl.interleave(tl.interleave(a1, c1), tl.interleave(b1, d1))
    t10 = tl.interleave(tl.interleave(a2, c2), tl.interleave(b2, d2))
    t11 = tl.interleave(tl.interleave(a3, c3), tl.interleave(b3, d3))
    val = tl.interleave(tl.interleave(t00, t10), tl.interleave(t01, t11))
    return tl.where(valid[:, None], val, 0.0)


@triton.jit
def load_octave3_rope(
    cache_ptr, slots, valid, row_pitch, LATENT: tl.constexpr, ROPE: tl.constexpr
):
    """The fp8 rope dims of the gathered rows as a bf16 [BLOCK_K, ROPE] tile."""
    base = (
        cache_ptr
        + slots[:, None].to(tl.int64) * row_pitch
        + 3 * (LATENT // 8)
        + 2 * (LATENT // 64)
    )
    m = valid[:, None]
    pe = tl.load(base + tl.arange(0, ROPE)[None, :], mask=m, other=0)
    s = tl.load((base + ROPE).to(tl.pointer_type(tl.float32)), mask=m, other=0.0)
    pe = pe.to(tl.float8e4nv, bitcast=True).to(tl.float32) * s
    return tl.where(m, pe, 0.0).to(tl.bfloat16)


@triton.jit
def _expand_octave3_kernel(
    cache_ptr,
    slots_ptr,
    out_ptr,
    n,
    row_pitch,
    num_slots,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
    live = rows < n
    slots = tl.load(slots_ptr + rows, mask=live, other=-1)
    valid = live & (slots >= 0) & (slots < num_slots)
    tile = load_octave3_rows(
        cache_ptr, tl.where(valid, slots, 0), valid, row_pitch, BLOCK_K, LATENT
    )
    out = out_ptr + rows[:, None].to(tl.int64) * (LATENT + ROPE)
    tl.store(out + tl.arange(0, LATENT)[None, :], tile, mask=live[:, None])
    if ROPE > 0:
        pe = load_octave3_rope(
            cache_ptr, tl.where(valid, slots, 0), valid, row_pitch, LATENT, ROPE
        )
        tl.store(out + LATENT + tl.arange(0, ROPE)[None, :], pe, mask=live[:, None])


def expand_octave3_rows(cache, slots, head_size: int):
    """BF16 heads (latent in the rotated space, then the rope dims) of `slots`
    of a [rows, row_bytes] cache; out-of-range slots give zero rows."""
    import torch

    from vllm.v1.attention.ops.octave_mla import split_head

    latent_dim, rope_dim = split_head(head_size)
    out = torch.empty(
        slots.shape[0], head_size, dtype=torch.bfloat16, device=cache.device
    )
    block_k = 32
    _expand_octave3_kernel[(triton.cdiv(slots.shape[0], block_k),)](
        cache,
        slots,
        out,
        slots.shape[0],
        cache.stride(0),
        cache.shape[0],
        LATENT=latent_dim,
        ROPE=rope_dim,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out
