# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory that secondary tiers read KV rows from and write rows into."""

import bisect
import ctypes
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class RowSegment:
    """One piece of every row of a region: row ``r``'s piece starts at byte
    ``offset + r * stride`` of the region and spans ``nbytes``."""

    offset: int
    stride: int
    nbytes: int


@dataclass(frozen=True, eq=False)
class KVRegion:
    """``num_rows`` equally shaped KV rows in one host buffer.

    A row is the concatenation, in segment order, of its piece in every
    segment; tiers store and load it as that concatenation. The CPU primary
    tier's rows are contiguous (one segment); a layer-major pool such as the
    HiSparse host pool has one segment per layer.
    """

    buffer: memoryview
    num_rows: int
    segments: tuple[RowSegment, ...]
    row_nbytes: int = field(init=False)
    base_addr: int = field(init=False)

    def __post_init__(self) -> None:
        buffer = self.buffer
        if buffer.ndim != 1 or buffer.format != "B":
            buffer = buffer.cast("B")
        object.__setattr__(self, "buffer", buffer)
        if not self.segments:
            raise ValueError("A KV region needs at least one row segment.")
        for segment in self.segments:
            if segment.nbytes <= 0 or segment.offset < 0 or segment.stride < 0:
                raise ValueError(f"Invalid row segment {segment}.")
            last = segment.offset + (self.num_rows - 1) * segment.stride
            if self.num_rows and last + segment.nbytes > len(buffer):
                raise ValueError(
                    f"Row segment {segment} exceeds the {len(buffer)}-byte region."
                )
        object.__setattr__(
            self, "row_nbytes", sum(segment.nbytes for segment in self.segments)
        )
        object.__setattr__(
            self,
            "base_addr",
            ctypes.addressof(ctypes.c_char.from_buffer(buffer)) if len(buffer) else 0,
        )

    @classmethod
    def from_rows(cls, rows: memoryview) -> "KVRegion":
        """Wrap a ``(num_rows, ...)`` view whose rows are contiguous."""
        assert rows.shape is not None and rows.strides is not None
        row_stride = rows.strides[0]
        return cls(
            buffer=rows,
            num_rows=rows.shape[0],
            segments=(RowSegment(0, row_stride, row_stride),),
        )

    @property
    def is_contiguous(self) -> bool:
        return len(self.segments) == 1

    def row_spans(self, row: int) -> list[tuple[int, int]]:
        """``(byte offset, nbytes)`` of each piece of ``row``."""
        if not 0 <= row < self.num_rows:
            raise IndexError(f"Row {row} is outside a {self.num_rows}-row region.")
        return [
            (segment.offset + row * segment.stride, segment.nbytes)
            for segment in self.segments
        ]


class KVRows:
    """The rows of several regions, numbered consecutively: region ``i``'s
    row ``r`` is row ``first_row[i] + r``. TransferJob.chunk_ids index this
    space, so a job may mix rows of different regions."""

    def __init__(self, regions: Sequence[KVRegion]) -> None:
        if not regions:
            raise ValueError("At least one KV region is required.")
        self.regions = tuple(regions)
        self.first_row: list[int] = []
        num_rows = 0
        for region in self.regions:
            self.first_row.append(num_rows)
            num_rows += region.num_rows
        self.num_rows = num_rows
        self._row_nbytes = np.array([region.row_nbytes for region in self.regions])

    def region_indices(self, rows: np.ndarray) -> np.ndarray:
        """Region index of each of ``rows``, which must be in range."""
        if len(self.regions) == 1:
            return np.zeros(len(rows), dtype=np.int64)
        return np.searchsorted(self.first_row, rows, side="right") - 1

    def row_nbytes_of(self, rows: np.ndarray) -> np.ndarray:
        """Bytes of each of ``rows``, which must be in range."""
        return self._row_nbytes[self.region_indices(rows)]

    def rows_nbytes(self, rows: np.ndarray) -> int:
        """Total bytes of ``rows``, which must be in range."""
        if len(self.regions) == 1:
            return len(rows) * self.regions[0].row_nbytes
        return int(self.row_nbytes_of(rows).sum())

    def locate(self, row: int) -> tuple[int, int]:
        """``(region index, row within the region)`` of global ``row``."""
        if not 0 <= row < self.num_rows:
            raise IndexError(f"Row {row} is outside {self.num_rows} KV rows.")
        index = bisect.bisect_right(self.first_row, row) - 1
        return index, row - self.first_row[index]

    def region_of(self, row: int) -> KVRegion:
        return self.regions[self.locate(row)[0]]

    def row_nbytes(self, row: int) -> int:
        return self.region_of(row).row_nbytes

    def row_pieces(self, row: int) -> list[memoryview]:
        """Writable views of each piece of ``row``, in order."""
        index, local = self.locate(row)
        region = self.regions[index]
        return [
            region.buffer[offset : offset + nbytes]
            for offset, nbytes in region.row_spans(local)
        ]

    def gather(self, rows: Sequence[int], out: np.ndarray) -> None:
        """Copy ``rows`` back to back into ``out`` (uint8), each row as the
        concatenation of its pieces."""
        position = 0
        for row in rows:
            for piece in self.row_pieces(row):
                end = position + len(piece)
                np.copyto(out[position:end], np.frombuffer(piece, np.uint8))
                position = end

    def scatter(self, rows: Sequence[int], src: np.ndarray) -> None:
        """Inverse of :meth:`gather`."""
        position = 0
        for row in rows:
            for piece in self.row_pieces(row):
                end = position + len(piece)
                np.copyto(np.frombuffer(piece, np.uint8), src[position:end])
                position = end
