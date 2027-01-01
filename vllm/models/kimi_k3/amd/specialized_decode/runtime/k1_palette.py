# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless BF16 K1 packets, packed and checked once before graph capture.

Each 224-word lane shares four common high magnitude bytes and has four
private ones per quarter. A 3-bit selector, sign and low byte encode each
word. A 16-byte header per lane includes all four tables and the common
window offset. The original packed buffer remains available; the signed
one does unless K31_K1_RELEASE frees it once the exit key is settled.
"""

from typing import NamedTuple

import numpy as np
import torch

from .k1_signs import SignedInput

# Select one of four private tables per MFMA quarter, cyclically permuted
# across the seven chunks. The device must use precisely this permutation.
ROT = (0, 0, 0, 1, 3, 2, 0)


# The AttnRes block writers (bw) by block count, DSA 11 23 35 47 59 71 83: no
# per-block-count rotation above fits their K1 shards (the block-write layer
# overflows), these fit every rank's three K1 matrices (found by a CPU search
# over all 4096 rotations with the codec's own _choose, then serialize + verify).
WRITER_ROT = {
    2: (0, 0, 3, 2, 3, 2, 0),
    3: (0, 0, 2, 1, 0, 3, 2),
    4: (0, 0, 0, 0, 0, 1, 0),
    5: (0, 0, 0, 0, 0, 0, 2),
    6: (0, 0, 0, 0, 0, 1, 2),
    7: (0, 0, 0, 1, 1, 0, 0),
    8: (0, 0, 1, 0, 0, 2, 0),
}


# NB1 (DSA 3, 7), the NB4 join without LN GO (DSA 43; its rank 3
# reads a shifted K1 column, so it never runs GO) and the NB5 BF16 join
# without router X (DSA 55). ROT overflows on DSA 43 ranks 3 and 4 and on four
# DSA 55 matrices. NB1_ROT fits all 24 rank-local K1 matrices of DSA 3 and 7,
# NB4_ROT those of 43 and 39, NB5J_ROT those of 55 and 51.
NB1_ROT = (0, 2, 1, 0, 1, 1, 0)
NB4_ROT = (0, 3, 3, 0, 3, 3, 2)
NB5J_ROT = (0, 0, 1, 1, 3, 0, 2)


def rotation(
    nblocks: int, bw: int = 0, ln_go: int = 1, router_x: int = 1
) -> tuple[int, ...]:
    """A compile-time constant shared by the packer, verifier and projection."""
    if bw:
        if nblocks not in WRITER_ROT:
            raise ValueError("Unsupported K1 palette block count")
        return WRITER_ROT[nblocks]
    if nblocks == 1:
        return NB1_ROT
    if nblocks == 4 and not ln_go:
        return NB4_ROT
    if nblocks == 5 and not router_x:
        return NB5J_ROT
    if nblocks == 2:
        return (0, 1, 2, 1, 3, 0, 1)
    if nblocks == 3:
        return (0, 0, 0, 1, 1, 2, 3)
    if nblocks == 6:
        return (0, 0, 0, 2, 0, 2, 1)
    if nblocks == 7:
        return (0, 1, 0, 0, 0, 2, 2)
    if nblocks in (4, 5, 8):
        return ROT
    raise ValueError("Unsupported K1 palette block count")


def _choices(x, rot):
    # Seed a 32-bit mask of magnitude bytes 40..71 per eight-value operand.
    h = (
        x.reshape(-1, 7, 8, 4, 4, 8).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 7, 4, 8)
        >> 8
    ) & 127
    if (h < 40).any() or (h >= 72).any():
        raise ValueError("unsupported magnitude")
    hits = np.bitwise_or.reduce((np.uint32(1) << (h.astype("u4") - 40)), axis=-1)
    t = np.zeros((len(h), 4), dtype="u4")
    for i in range(7):
        t |= np.roll(hits[:, i], rot[i], axis=1)
    return t


_POPCOUNT = np.array([v.bit_count() for v in range(256)], "u1")


def _choose(t):
    # Four consecutive common bytes plus four private bytes per quarter.
    chosen = np.full(len(t), -1, dtype="i1")
    left = np.arange(len(t))
    for low in (58, 57, 59, 56, 60, 55, 61, 54, 62, 53, 63, 52, 51, 50, 49, 48):
        z = t[left] & np.uint32(0xFFFFFFFF ^ (15 << (low - 40)))
        ok = (_POPCOUNT[z.view("u1")].reshape(-1, 4, 4).sum(2) <= 4).all(axis=1)
        chosen[left[ok]] = low
        left = left[~ok]
        if not len(left):
            break
    return chosen


def _u32(x):
    return np.ascontiguousarray(x, dtype="u1").view("<u4").reshape(x.shape[:-1])


def _bytes4(x):
    return np.ascontiguousarray(x, dtype="<u4").view("u1").reshape(x.shape + (4,))


def _encode(x, rot=ROT):
    """Map 16-row blocks to 64 lanes per wave. All shifts operate on raw BF16."""
    if x.dtype != np.dtype("<u2") or x.ndim != 2 or x.shape[1] != 7168 or len(x) % 16:
        raise ValueError("need full 16-row blocks, K=7168")
    n = len(x) // 16
    w = (
        x.reshape(n, 16, 7, 8, 4, 4, 8)
        .transpose(0, 3, 5, 1, 2, 4, 6)
        .reshape(-1, 7, 4, 8)
    )
    # Build four 8-byte palettes serving all seven chunks.
    zero = ((x & 32767) == 0).all(axis=1)
    if zero.any():
        source = x.copy()
        source[zero] = 0x3C00
    else:
        source = x
    hits = (
        _choices(source, rot)
        .reshape(n, 16, 8, 4, 4)
        .transpose(0, 2, 3, 1, 4)
        .reshape(-1, 4)
    )
    base = _choose(hits)
    if (base < 0).any():
        raise ValueError("palette overflow: keep original signed descriptor")
    common = base[:, None, None].astype("u1") + np.arange(4, dtype="u1")
    priv = np.zeros(hits.shape + (4,), dtype="u1")
    bits = hits & ~(np.uint32(15) << (base.astype("u4")[:, None] - 40))
    for j in range(4):
        low = bits & (-bits)
        # Nonzero bit is a power of two. log2 on each such uint32 is exact.
        priv[:, :, j] = 40 + np.log2(np.maximum(low, 1)).astype("u1")
        bits ^= low
    if bits.any():
        raise ValueError("K1 palette has excess private classes")
    if zero.any():
        # Empty padded rows still preserve the sign of each zero.
        lanes = np.broadcast_to(zero.reshape(n, 1, 1, 16), (n, 8, 4, 16)).ravel()
        priv[lanes] = 0
    pal = np.concatenate((np.broadcast_to(common, priv.shape), priv), axis=-1)
    # Four free high bits in the first local table carry the offset.
    priv[:, 0, :] |= (((base[:, None] - 48) >> np.arange(4)) & 1).astype("u1") << 7
    meta = _u32(priv).reshape(n, 8, 64, 4)
    payload = np.empty((n, 7, 8, 3, 64, 4), dtype="<u4")
    for i in range(7):
        a = w[:, i]
        hi = (a >> 8) & 127
        table = np.roll(pal, -rot[i], axis=1)
        digits = np.zeros_like(a, dtype="u1")
        for j in range(8):
            digits[hi == table[:, :, j, None]] = j
        # A four-bit rotate presents the second selector and its sign.
        z = (
            digits[:, :, :4]
            | (digits[:, :, 4:] << 4)
            | ((a[:, :, :4] >> 8) & 128)
            | np.roll((a[:, :, 4:] >> 12) & 8, 1, axis=-1)
        )
        for j, v in enumerate([a[:, :, :4], a[:, :, 4:], z]):
            payload[:, i, :, j] = _u32(v).reshape(n, 8, 64, 4)
    return meta, payload


def _decode(meta, payload, rot=ROT):
    """Invert the physical x4 load, byte permutation and sign-bit selection."""
    n = len(meta)
    p = meta.reshape(-1, 4)
    b = (p[:, 0] >> 7) & np.uint32(0x01010101)
    offset = (b * np.uint32(0x01020408)) >> 24
    common = np.uint32(0x33323130) + offset * np.uint32(0x01010101)
    y = np.empty((len(p), 7, 4, 8), dtype="<u2")
    for i in range(7):
        low, high, z = (payload[:, i, :, j].reshape(-1, 4) for j in range(3))
        for q in range(4):
            table = np.stack(
                (_bytes4(common), _bytes4(p[:, (q + rot[i]) % 4])), axis=1
            ).reshape(-1, 8)
            s = z[:, q]
            for shift, lo in [(0, low), (4, high)]:
                code = _bytes4((s >> shift) | (s << (32 - shift)))
                hb = np.take_along_axis(table, code & 7, axis=1)
                h = (hb & 127) | (code & 128)
                y[:, i, q, shift : shift + 4] = _bytes4(lo[:, q]).astype("<u2") | (
                    h.astype("<u2") << 8
                )
    return (
        y.reshape(n, 8, 4, 16, 7, 4, 8)
        .transpose(0, 3, 4, 1, 5, 2, 6)
        .reshape(n * 16, 7168)
    )


# Descriptor order follows the DMA and weight plane addressing in mono.run.
GROUPS = 393
SIZE = GROUPS * 8 * 22 * 1024


def serialize(x, *, nblocks: int = 4, bw: int = 0, ln_go: int = 1, router_x: int = 1):
    rot = rotation(nblocks, bw, ln_go, router_x)
    if x.shape != (6288, 7168) or np.any(x[-4:] & 32767):
        raise ValueError("projection shape")
    # Limit the largest temporary to eight 16-row groups.
    result = np.empty(SIZE // 4, dtype="<u4")
    end = GROUPS * 56 * 3 * 256
    payload = result[:end].reshape(GROUPS, 7, 8, 3, 64, 4)
    lut = result[end:].reshape(GROUPS, 8, 64, 4)
    for i in range(0, GROUPS, 8):
        w = x[i * 16 : (i + 8) * 16]
        priv, body = _encode(w, rot)
        lut[i : i + 8] = priv
        payload[i : i + 8] = body

    return result.view("<i4")


def verify(
    data, x, *, nblocks: int = 4, bw: int = 0, ln_go: int = 1, router_x: int = 1
):
    """Validate the uploaded descriptor against the original source words."""
    rot = rotation(nblocks, bw, ln_go, router_x)
    if (
        data.dtype != np.int32
        or data.shape != (SIZE // 4,)
        or not data.flags.c_contiguous
    ):
        raise ValueError("packed descriptor")
    u = data.view("<u4").reshape(-1)
    end = GROUPS * 56 * 3 * 256
    payload = u[:end].reshape(GROUPS, 7, 8, 3, 64, 4)
    lut = u[end:].reshape(GROUPS, 8, 64, 4)
    for i in range(0, GROUPS, 8):
        if not np.array_equal(
            _decode(lut[i : i + 8], payload[i : i + 8], rot), x[i * 16 : (i + 8) * 16]
        ):
            raise ValueError(f"unpacked K1 mismatch in row-group strip {i}")


class PaletteInput(NamedTuple):
    """One descriptor bound to the original signed and packed sources."""

    signed: SignedInput
    data: torch.Tensor
    address: int
    version: int | None
    rot: tuple[int, ...] = ROT
    # a block writer's descriptor (WRITER_ROT). A shifted signed
    # column is fine for any group: the palette encodes the original BF16
    # words and the column only applies to the signed / BF13 decode;
    # can_k1_palette decides which shifted keys may use it.
    bw: int = 0

    @classmethod
    def prepare(
        cls,
        signed: SignedInput,
        *,
        nblocks: int = 4,
        bw: int = 0,
        ln_go: int = 1,
        router_x: int = 1,
    ) -> "PaletteInput":
        source = signed.source
        signed.check(source, signed.old_address)
        weight = source.source
        if (
            weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (6288, 7168)
            or not weight.is_contiguous()
        ):
            raise ValueError("Invalid K1 palette source")
        words = weight.detach().view(torch.int16).cpu().numpy().view("<u2")
        data = torch.from_numpy(
            serialize(words, nblocks=nblocks, bw=bw, ln_go=ln_go, router_x=router_x)
        ).to(device=weight.device, copy=True)
        verify(
            data.cpu().numpy(),
            words,
            nblocks=nblocks,
            bw=bw,
            ln_go=ln_go,
            router_x=router_x,
        )
        version = None if data.is_inference() else data._version
        result = cls(
            signed,
            data,
            data.data_ptr(),
            version,
            rotation(nblocks, bw, ln_go, router_x),
            int(bool(bw)),
        )
        result.check(source, signed.old_address)
        return result

    def check(self, source, pointer: int) -> int:
        # a released signed input (K31_K1_RELEASE) vouches for the source
        signed = self.signed.origin(source, pointer)
        if (
            not self.address
            or self.address % 256
            or self.address in (signed, pointer)
            or self.data.data_ptr() != self.address
            or self.data.device != source.source.device
            or self.data.dtype != torch.int32
            or self.data.shape != (SIZE // 4,)
            or not self.data.is_contiguous()
            or self.data.storage_offset() * 4 + SIZE
            > self.data.untyped_storage().nbytes()
            or (self.version is not None and self.version != self.data._version)
        ):
            raise RuntimeError("K1 palette storage changed during capture")
        return self.address


def for_capture(head):
    """Reject mixed layouts before redirecting any private KDA row."""
    packed, original = head.palette_inputs, head.signed_inputs
    if (
        packed is None
        or original is None
        or len(packed) != 3
        or len(original) != 3
        or any(
            not isinstance(p, PaletteInput)
            or p.signed is not s
            or p.bw != getattr(head.exit_key, "bw", 0)
            or p.rot
            != rotation(
                head.exit_key.nblocks,
                p.bw,
                getattr(head.exit_key, "ln_go", 1),
                getattr(head.exit_key, "router_x", 1),
            )
            for p, s in zip(packed, original, strict=True)
        )
    ):
        raise RuntimeError("Missing or stale K1 palette weights")
    return packed
