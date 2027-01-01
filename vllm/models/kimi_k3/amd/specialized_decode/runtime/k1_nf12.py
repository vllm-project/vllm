# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_K1_NF12: lossless NF12 K1 packets in place of the K1 palette.

12.036 instead of 12.571 bits a value, packed and checked once per rank before
graph capture. The BF16 source and the signed copy stay untouched (until
K31_K1_RELEASE frees the signed one); the palette copy of an NF12 group is
never made.

Fragment = the 8 BF16 values one lane feeds one MFMA, exactly as the palette
(k1_palette): row group rg (16 rows), chunk i (0..6), wave w, lane l = 16 g + r
and quarter q hold row 16 rg + r, columns 1024 i + 128 w + 32 q + 8 g + e.

Value code (as nf12moe): sign, 3-bit offset h of the 7-bit high magnitude byte
(exponent >> 1) above the base of its ROW, literal low byte. A fragment is three
dwords in the palette's plane slots: lo (low bytes of values 0..3), hi (low
bytes of values 4..7), z (the eight 4-bit codes: values 0..3 at bits
8k + {0..2, 7}, values 4..7 rotated left by 4). The kernel rebuilds the
original four dwords:

    p = (z & 0x87878787) + db,  r = (rotr(z, 4) & 0x87878787) + db
    if z < 256 (escape): p, r = entry z of the row group (ds_bpermute)
    w0 = perm(p, lo, 0x05010400)  w1 = perm(p, lo, 0x07030602)
    w2 = perm(r, hi, 0x05010400)  w3 = perm(r, hi, 0x07030602)

with db = base * 0x01010101 of the lane's row (h + base <= 127: no carry into
the sign bit). p / r are the fragment's eight original high bytes.

Escapes: a fragment with a high magnitude byte outside [base, base + 7], or
whose code word would be < 256 (bytes 1..3 zero: the zero pad rows), stores
z = its entry index (< 56) and keeps its literal lo / hi; the row group's side
block holds its eight original high bytes. Identical entries are shared.

Layout of one packed shard (SIZE bytes):

    payload [rg 393][chunk 7][wave 8][plane lo/hi/z][lane 64][q 4] int32: the
            palette's payload addressing (3 KiB a row group, chunk and wave)
    side    [rg 393][128] int32: entries 0..55 (dwords 2e, 2e + 1: lane e of a
            dwordx2 a lane read), then the db words of rows 0..15 (dwords
            112..127): 512 B a row group
    67,809,792 B = 12.036 bits a value (palette 70,828,032 B).
There is no per (row group, wave) table: dma_prime's fourth packet, the palette
table's slot, carries chunk 0's z plane, so the K1 window streams 1 KiB less a
row group and wave than the palette.
"""

from typing import NamedTuple

import torch

from .k1_signs import SignedInput

GROUPS = 393
ROWS, K = GROUPS * 16, 7168
PAYLOAD_WORDS = GROUPS * 56 * 768  # three 1 KiB planes a (rg, chunk, wave)
SIDE_WORDS = 128
CAP = 56  # escape entries a row group; dwords 112..127 hold the row db words
DB_AT = 2 * CAP
SIZE = 4 * (PAYLOAD_WORDS + GROUPS * SIDE_WORDS)
MASK = 0x87878787
_SHIFT = (0, 8, 16, 24, 4, 12, 20, 28)
_SLICE = 48  # row groups a packing slice (bounds the int64 temporaries)


def _u32(x):
    """int64 holding 0 .. 2^32 - 1 -> int32 bits."""
    return torch.where(x >= 2**31, x - 2**32, x).to(torch.int32)


def fragments(x):
    """(rows, 7168) BF16 (rows % 16 == 0) -> int64 (rg, 7 i, 8 w, 64 l, 4 q, 8 e)."""
    n = x.shape[0] // 16
    v = x.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    v = v.view(n, 16, 7, 8, 4, 4, 8)  # rg, r, i, w, q, g, e
    return v.permute(0, 2, 3, 5, 1, 4, 6).reshape(n, 7, 8, 64, 4, 8)


def _dwords(f):
    """Fragments -> their four original dwords (even value in the low half)."""
    return f[..., 0::2] | (f[..., 1::2] << 16)


def row_bases(x):
    """Per row, the base in 0..120 whose window covers most of its fragments."""
    h = (x.contiguous().view(torch.int16).to(torch.int64) >> 8) & 127
    h = h.view(x.shape[0], 896, 8)
    lo = (h.amax(-1) - 7).clamp(min=0)
    hi = h.amin(-1)
    ok = (lo <= hi).to(torch.int32)
    cover = torch.zeros(x.shape[0], 130, dtype=torch.int32, device=x.device)
    cover.scatter_add_(1, lo, ok)
    cover.scatter_add_(1, (hi + 1).clamp(max=129), -ok)
    return cover.cumsum(1)[:, :121].argmax(1)


def _encode(f, base):
    """f: fragments of n row groups, base: (n, 16) -> (z, lo, hi, p, r, esc)."""
    n = f.shape[0]
    b = base[:, None, None, :].repeat(1, 1, 1, 4).view(n, 1, 1, 64, 1, 1)
    hb = f >> 8
    off = (hb & 127) - b
    inside = ((off >= 0) & (off <= 7)).all(-1)
    code = off.clamp(0, 7) | (hb & 128)
    sh = torch.tensor(_SHIFT, dtype=torch.int64, device=f.device)
    z = (((code << sh) | (code >> (32 - sh))) & 0xFFFFFFFF).sum(-1)  # disjoint
    low = f & 255
    lo = (low[..., :4] << sh[:4]).sum(-1)
    hi = (low[..., 4:] << sh[:4]).sum(-1)
    p = (hb[..., :4] << sh[:4]).sum(-1)
    r = (hb[..., 4:] << sh[:4]).sum(-1)
    esc = ~inside | (z < 256)
    return z, lo, hi, p, r, esc


def pack(x):
    """(6288, 7168) BF16 -> (int32 buffer of SIZE bytes, per row group entry
    counts, row bases), or (None, counts, bases) when a row group needs more
    than CAP distinct escape entries (keep the palette)."""
    if not (x.dtype == torch.bfloat16 and tuple(x.shape) == (ROWS, K)):
        raise ValueError("Expected a BF16 K1 shard 6288 x 7168")
    x = x.contiguous()
    if bool((x[-4:].view(torch.int16) & 0x7FFF).any()):
        raise ValueError("K1 pad rows must be zero")
    dev = x.device
    base = row_bases(x).view(GROUPS, 16)
    words = torch.zeros(SIZE // 4, dtype=torch.int32, device=dev)
    payload = words[:PAYLOAD_WORDS].view(GROUPS, 7, 8, 3, 64, 4)
    side = torch.zeros(GROUPS, SIDE_WORDS, dtype=torch.int64, device=dev)
    counts = torch.zeros(GROUPS, dtype=torch.int64, device=dev)
    for s in range(0, GROUPS, _SLICE):
        e = min(GROUPS, s + _SLICE)
        z, lo, hi, p, r, esc = _encode(fragments(x[16 * s : 16 * e]), base[s:e])
        where = esc.nonzero()
        if len(where):
            g = where[:, 0] + s
            key = torch.stack([g, p[esc], r[esc]], 1)
            uniq, inv = torch.unique(key, dim=0, return_inverse=True)
            groups = uniq[:, 0].contiguous()
            first = torch.searchsorted(groups, groups, right=False)
            idx = torch.arange(len(uniq), device=dev) - first  # per group index
            counts.index_add_(0, groups, torch.ones_like(groups))
            if not bool((idx < CAP).all()):
                continue  # reported through counts
            side[groups, 2 * idx] = uniq[:, 1]
            side[groups, 2 * idx + 1] = uniq[:, 2]
            z = z.clone()
            z[esc] = idx[inv]
        payload[s:e].copy_(_u32(torch.stack([lo, hi, z], 3)))
    if int(counts.max()) > CAP:
        return None, counts, base
    side[:, DB_AT : DB_AT + 16] = base * 0x01010101
    words[PAYLOAD_WORDS:].copy_(_u32(side).view(-1))
    return words, counts, base


def _perm(a, b, sel):
    """v_perm_b32: byte i = byte sel_i of {a (bytes 4..7), b (bytes 0..3)}."""
    out = torch.zeros_like(a)
    for i in range(4):
        s = (sel >> (8 * i)) & 255
        src = (b >> (8 * s)) & 255 if s < 4 else (a >> (8 * (s - 4))) & 255
        out |= src << (8 * i)
    return out


def decode(words, s=0, e=GROUPS):
    """The kernel's decoder on row groups s..e -> int64 dwords (rg, 7, 8, 64,
    4 q, 4): planes, the lane's row db, ds_bpermute lane z & 63 of the per-lane
    dwordx2 side read, masks exactly as run._nf12k1_frags."""
    if words.dtype != torch.int32 or words.numel() != SIZE // 4:
        raise ValueError("NF12 K1 buffer size")
    w = words.to(torch.int64) & 0xFFFFFFFF
    pay = w[:PAYLOAD_WORDS].view(GROUPS, 7, 8, 3, 64, 4)[s:e]
    n = e - s
    lane = torch.arange(64, device=words.device)
    side = w[PAYLOAD_WORDS:].view(GROUPS, SIDE_WORDS)[s:e]
    db = side[:, DB_AT + lane % 16].view(n, 1, 1, 64, 1)
    lo, hi, z = pay[:, :, :, 0], pay[:, :, :, 1], pay[:, :, :, 2]
    rz = ((z >> 4) | (z << 28)) & 0xFFFFFFFF
    p = ((z & MASK) + db) & 0xFFFFFFFF
    r = ((rz & MASK) + db) & 0xFFFFFFFF
    hit = (z & 0xFFFFFF00) == 0
    src = z & 63
    g = torch.arange(n, device=words.device).view(n, 1, 1, 1, 1).expand_as(src)
    p = torch.where(hit, side[g, 2 * src], p)
    r = torch.where(hit, side[g, 2 * src + 1], r)
    return torch.stack(
        [
            _perm(p, lo, 0x05010400),
            _perm(p, lo, 0x07030602),
            _perm(r, hi, 0x05010400),
            _perm(r, hi, 0x07030602),
        ],
        -1,
    )


def verify(words, x):
    """Bit-exact: every lane's decoded operand equals the original dwords."""
    for s in range(0, GROUPS, _SLICE):
        e = min(GROUPS, s + _SLICE)
        if not torch.equal(decode(words, s, e), _dwords(fragments(x[16 * s : 16 * e]))):
            return False
    return True


class NF12K1Input(NamedTuple):
    """One NF12 K1 descriptor bound to the original signed and packed sources
    (the palette's place: k1_signs.redirect calls ``check``)."""

    signed: SignedInput
    data: torch.Tensor
    address: int
    version: int | None
    entries: int  # most escape entries in one row group

    @classmethod
    def prepare(
        cls, signed: SignedInput, *, work_device: torch.device | None = None
    ) -> "NF12K1Input":
        """Pack the original BF16 K1 shard (on ``work_device``, e.g. the CPU)
        and verify every lane operand bitwise there; the payload lands on the
        source's device. ValueError if a row group overflows CAP entries."""
        source = signed.source
        signed.check(source, signed.old_address)
        weight = source.source
        if (
            weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (ROWS, K)
            or not weight.is_contiguous()
        ):
            raise ValueError("Invalid NF12 K1 source")
        x = weight.detach()
        if work_device is not None:
            x = x.to(work_device)
        words, counts, _ = pack(x)
        if words is None:
            raise ValueError(f"NF12 K1 escape overflow ({int(counts.max())} entries)")
        if not verify(words, x):
            raise ValueError("NF12 K1 failed bitwise BF16 verification")
        data = words
        if data.device != weight.device:
            data = words.to(device=weight.device, copy=True)
            if not torch.equal(data.cpu(), words.cpu()):
                raise ValueError("NF12 K1 copy failed")
        version = None if data.is_inference() else data._version
        result = cls(signed, data, data.data_ptr(), version, int(counts.max()))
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
            raise RuntimeError("NF12 K1 storage changed during capture")
        return self.address


def for_capture(head):
    """Reject mixed layouts before redirecting any private KDA row."""
    packed, original = head.nf12_k1_inputs, head.signed_inputs
    if (
        packed is None
        or original is None
        or len(packed) != 3
        or len(original) != 3
        or not getattr(head.exit_key, "k1_nf12", 0)
        or any(
            not isinstance(p, NF12K1Input) or p.signed is not s
            for p, s in zip(packed, original, strict=True)
        )
    ):
        raise RuntimeError("Missing or stale NF12 K1 weights")
    return packed
