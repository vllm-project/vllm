# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless BF16 projection storage for the TP8 KDA run kernel."""

from typing import NamedTuple

import torch

_SHAPE = (6288, 7168)
# Units of the 15-bit BF16 magnitude field. Together with the 12-bit
# difference this covers an isolated low outlier up to 4383 counts away.
COLUMN_OFFSET = 288


class ColumnRetry(ValueError):
    """Retry the group with one biased column per 128-wide K tile."""

    def __init__(self, column: int):
        super().__init__("KDA BF16 row span exceeds 12 bits")
        self.column = column


def _lanes(x: torch.Tensor) -> torch.Tensor:
    # Tile, lane, MFMA quarter, word, half. Lane l gets row l % 16.
    return x.reshape(-1, 16, 4, 4, 8).permute(0, 3, 1, 2, 4).reshape(-1, 64, 4, 4, 2)


def _pack(weight: torch.Tensor, column: int = -1) -> torch.Tensor:
    """Encode each 16 x 128 BF16 tile in 848 dwords.

    Each row has one unsigned 15-bit base, 128 unsigned 12-bit differences
    and 128 signs. Store two differences per dword and fold the final two
    words of each MFMA operand into the spare bits and a third word.
    """
    if (
        weight.shape != _SHAPE
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
    ):
        raise ValueError("Expected a contiguous KDA BF16 input projection")
    if not -1 <= column < 128:
        raise ValueError("Invalid KDA BF16 pack column")
    tiles = weight.numel() // (16 * 128)
    payload = torch.empty(tiles * 848, dtype=torch.int32, device=weight.device)
    planes, signs, bases = payload.split((tiles * 768, tiles * 64, tiles * 16))
    shifts = torch.arange(15, -1, -1, dtype=torch.int32, device=weight.device)
    spans = []
    peaks = []
    start = 0
    # Bound temporary allocations. One synchronization on ordinary shards.
    chunks = weight.view(torch.int16).split(256)
    for rows in chunks:
        raw = rows.view(-1, 16, 56, 128).transpose(1, 2).reshape(-1, 16, 128)
        index = slice(start, start + len(raw))
        start += len(raw)
        mag = raw.int() & 0x7FFF
        if column >= 0:
            mag[..., column] += COLUMN_OFFSET
            peaks.append(mag[..., column].max())
        base, limit = torch.aminmax(mag, dim=-1)
        spans.append((limit - base).max())
        lo, hi = _lanes(mag - base[..., None]).unbind(-1)
        a, b, c, d = (lo | (hi << 16)).unbind(-1)
        dst = planes.view(-1, 3, 64, 4)[index]
        dst[:, 0] = a | ((c & 0x0F000F00) << 4)
        dst[:, 1] = b | ((d & 0x0F000F00) << 4)
        dst[:, 2] = (c & 0x00FF00FF) | ((d & 0x00FF00FF) << 8)
        # Place each sign at bit 15 or 31 after a left shift by the word index.
        low, high = (_lanes(raw).reshape(-1, 64, 16, 2) < 0).unbind(-1)
        flags = low.int() | (high.int() << 16)
        signs.view(-1, 64)[index] = (flags << shifts).sum(-1, dtype=torch.int32)
        bases.view(-1, 16)[index] = base | (base << 16)
    if peaks and torch.stack(peaks).max().item() > 0x7FFF:
        raise ValueError("KDA BF16 biased magnitude exceeds 15 bits")
    span = torch.stack(spans)
    if span.max().item() > 4095:
        if column >= 0:
            raise ValueError("KDA BF16 biased row span exceeds 12 bits")
        # Revisit only the failing chunk. The minimum of the widest row
        # is a candidate, subject to a full validation of the whole run.
        chunk = chunks[span.argmax().item()]
        mag = chunk.reshape(-1, 128).int() & 0x7FFF
        low, high = torch.aminmax(mag, dim=1)
        row = (high - low).argmax()
        raise ColumnRetry(int(mag[row].argmin().item()))
    return payload


class PackedInput(NamedTuple):
    """A run retains its payload and original weight throughout graph replay."""

    source: torch.Tensor
    address: int
    version: int | None
    data: torch.Tensor
    column: int = -1

    @classmethod
    def prepare(cls, weight: torch.Tensor, column: int = -1) -> "PackedInput":
        version = None if weight.is_inference() else weight._version
        return cls(weight, weight.data_ptr(), version, _pack(weight, column), column)

    def for_weight(self, weight: torch.Tensor, column: int = -1) -> torch.Tensor:
        if self.column != column:
            raise RuntimeError("KDA BF16 packed input column mismatch")
        # As elsewhere in specialized decode, weight reload is unsupported.
        # Reject stale sources while writing eager or captured descriptors.
        if (
            weight is not self.source
            or weight.data_ptr() != self.address
            or weight.shape != _SHAPE
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
            or (self.version is not None and weight._version != self.version)
        ):
            raise RuntimeError("KDA input projection changed after packing")
        return self.data


def pack_group(weights: list[torch.Tensor]) -> list[PackedInput]:
    """One K1 decoder serves all rows of a run on the local TP rank."""
    try:
        return [PackedInput.prepare(w) for w in weights]
    except ColumnRetry as exc:
        column = exc.column
    # Release the failed attempt before packing the complete group again.
    # A second failure propagates to the caller's collective fallback.
    return [PackedInput.prepare(w, column) for w in weights]
