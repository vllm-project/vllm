# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Descriptor-private, lossless K1 signs and BF16 DMA tail for TP8 C1."""

from typing import NamedTuple

import torch

from .bf16_pack import COLUMN_OFFSET, PackedInput

_GROUPS = 393  # 6288 rows, 16 rows per group
_PLANE = 56 * 768
_FLAGS = 56 * 64
_BASES = 56 * 16
_PREFIX = _PLANE + _FLAGS + _BASES
_RAW = 8 * 1024
_AUX = 8 * 480
_WORDS = _PREFIX + _RAW + _AUX


def _encode(src: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Keep the plane stride of the regular BF13 decoder.

    For each pair of 16-bit halves A and B, replace the top bit with
    their actual sign. The displaced top bits of C/D and their signs now
    occupy flags q, 4+q, 8+q and 12+q in each half. Chunk six travels as
    plain BF16. The last 480 words per wave store metadata for chunks
    0..3 and 4..5, in dwordx4 and dwordx2 order respectively.
    """
    groups = weight.shape[0] // 16
    size = _WORDS * groups
    pad = 63 if weight.device.type == "cpu" else 0
    buf = torch.empty(size + pad, dtype=torch.int32, device=weight.device)
    start = (-buf.data_ptr() % 256) // 4
    if start > pad or not buf.data_ptr():
        raise ValueError("Expected aligned K1 signs storage")
    data = buf.narrow(0, start, size)
    prefix, raw, meta = data.split([groups * n for n in (_PREFIX, _RAW, _AUX)])
    prefix.copy_(src)
    planes, flags, bases = prefix.split([groups * n for n in (_PLANE, _FLAGS, _BASES)])
    p = planes.view(-1, 3, 64, 4)
    sign = src.narrow(0, groups * _PLANE, groups * _FLAGS).view(-1, 64)
    aux = flags.view(-1, 64)
    aux.zero_()
    sign_bit = -2147450880  # 0x80008000
    one = 0x00010001
    for q in range(4):
        a, b = p[:, 0, :, q], p[:, 1, :, q]
        bits = (((a >> 15) & one) << q) | (((b >> 15) & one) << (8 + q))
        bits |= ((sign >> (13 - 4 * q)) & one) << (4 + q)
        bits |= ((sign >> (12 - 4 * q)) & one) << (12 + q)
        aux.bitwise_or_(bits)
        a.copy_((a & 0x7FFF7FFF) | ((sign << (4 * q)) & sign_bit))
        b.copy_((b & 0x7FFF7FFF) | ((sign << (4 * q + 1)) & sign_bit))

    x = weight.view(torch.int16).view(groups, 16, 7, 8, 4, 4, 8)
    raw.view(groups, 8, 4, 4, 16, 4).copy_(
        x[:, :, 6].permute(0, 2, 3, 4, 1, 5).view(torch.int32)
    )
    m = meta.view(groups, 8, 480)
    for k, width in ((0, 4), (4, 2)):
        for plane, n, offset in ((flags, 64, 0), (bases, 16, 64)):
            values = plane.view(groups, 7, 8, n)[:, k : k + width]
            at = k * 80 + offset * width
            m[:, :, at : at + n * width].view(groups, 8, n, width).copy_(
                values.permute(0, 2, 3, 1)
            )
    return data


def _validate(data: torch.Tensor, weight: torch.Tensor, column: int = -1) -> None:
    """Check the decoder addresses and both BF16 halves against the source."""
    groups = weight.shape[0] // 16
    prefix, raw, meta = data.split([groups * n for n in (_PREFIX, _RAW, _AUX)])
    x = weight.view(torch.int32).view(groups, 16, 7, 8, 4, 4, 4)
    x = x.permute(0, 2, 3, 5, 1, 4, 6)
    same = (
        x[:, 6] == raw.view(groups, 8, 4, 4, 16, 4).transpose(2, 3).transpose(3, 4)
    ).all()
    m = meta.view(groups, 8, 480)
    p = prefix[: groups * _PLANE].view(groups, 7, 8, 3, 4, 16, 4)
    direct = 0x8FFF8FFF - (1 << 32)
    fix = 0x88008800 - (1 << 32)
    for k in range(6):
        width, at = (4, k) if k < 4 else (2, 320 + k - 4)
        flags = m[:, :, at : at + 64 * width : width].unflatten(2, (4, 16))
        start = at + 64 * width
        base = m[:, :, start : start + 16 * width : width].unsqueeze(2)
        for q in range(4):
            a, b, d = p[:, k, :, :, :, :, q].unbind(2)
            c0 = ((a >> 4) & 0x07000700) | (d & 0x00FF00FF)
            d0 = ((b >> 4) & 0x07000700) | ((d >> 8) & 0x00FF00FF)
            c0 |= (flags << (11 - q)) & fix
            d0 |= (flags << (3 - q)) & fix
            for j, v in enumerate((a & direct, b & direct, c0, d0)):
                # The raw last chunk was copied from weight. Only the six
                # compressed chunks carry the per-column magnitude offset.
                result = base + v
                if column >= 0 and q == column // 32 and j == column % 8 // 2:
                    bias = COLUMN_OFFSET << (16 * (column % 2))
                    result[:, :, column // 8 % 4, :] -= bias
                same &= (result == x[:, k, :, :, :, q, j]).all()
    if not same.item():
        raise ValueError("K1 signs failed bitwise BF16 verification")


class SignedInput(NamedTuple):
    """Retain both descriptors for the lifetime of any captured graph.

    K31_K1_RELEASE: a group whose settled exit decodes K1 from a palette or
    NF12 copy never reads ``data``. ``release`` drops it; the released copy
    keeps its addresses, ``check`` refuses to hand it out and ``origin`` checks
    only the packed source the copies are bound to."""

    source: PackedInput
    old_address: int
    data: torch.Tensor | None
    address: int
    version: int | None
    released: bool = False

    @classmethod
    def prepare(cls, packed: PackedInput) -> "SignedInput":
        if not isinstance(packed, PackedInput) or not -1 <= packed.column < 128:
            raise ValueError("Expected K1 packed weights")
        weight = packed.source
        src = packed.for_weight(weight, packed.column)
        if (
            src.shape != (_GROUPS * _PREFIX,)
            or src.dtype != torch.int32
            or src.device != weight.device
            or not src.is_contiguous()
            or src.data_ptr() % 16
        ):
            raise ValueError("Invalid K1 BF13 storage")
        data = _encode(src, weight)
        _validate(data, weight, packed.column)
        version = None if data.is_inference() else data._version
        return cls(packed, src.data_ptr(), data, data.data_ptr(), version)

    def check(self, source: PackedInput, pointer: int) -> int:
        if self.released or self.data is None:
            raise RuntimeError("K1 signs storage was released (K31_K1_RELEASE)")
        if (
            source is not self.source
            or pointer != self.old_address
            or source.for_weight(source.source, source.column).data_ptr() != pointer
            or self.data.data_ptr() != self.address
            or not self.address
            or self.address % 256
            or self.data.device != source.source.device
            or self.data.shape != (_GROUPS * _WORDS,)
            or self.data.dtype != torch.int32
            or not self.data.is_contiguous()
            or self.data.storage_offset() * 4 + self.data.nbytes
            > self.data.untyped_storage().nbytes()
            or (self.version is not None and self.data._version != self.version)
        ):
            raise RuntimeError("K1 signs storage changed during capture")
        return self.address

    def origin(self, source: PackedInput, pointer: int) -> int:
        """A palette / NF12 copy's check of the signed input it is bound to:
        ``check``, or once released the packed source and address alone.
        Returns the signed address (the copies must differ from it)."""
        if not self.released:
            return self.check(source, pointer)
        if (
            self.data is not None
            or source is not self.source
            or pointer != self.old_address
            or source.for_weight(source.source, source.column).data_ptr() != pointer
        ):
            raise RuntimeError("K1 signs source changed during capture")
        return self.address

    def release(self) -> "SignedInput":
        """This input without its signed words (``released``). Only for a
        group whose exit reads a palette / NF12 copy instead
        (runs._release_k1_signs); the caller drops every reference to
        ``data``."""
        self.check(self.source, self.old_address)
        return self._replace(data=None, released=True)


def redirect(rows, sources, signed, first: int, at) -> None:
    """Called only on K2Tiles' private copies of the four exit descriptors."""
    if (
        len(rows) != 4
        or sources is None
        or signed is None
        or len(sources) != 3
        or len(signed) != 3
        or any(
            row[at("slot")] != first + i or row[at("skip_k1")] != int(i == 0)
            for i, row in enumerate(rows)
        )
    ):
        raise RuntimeError("K1 signs require three KDA rows following one DSA")
    index = at("w_in")
    pointers = [
        alternate.check(source, row[index])
        for row, source, alternate in zip(rows[1:], sources, signed, strict=True)
    ]
    for row, pointer in zip(rows[1:], pointers, strict=True):
        row[index] = pointer
