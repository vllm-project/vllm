# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turns a batch of addresses into NIXL requests.

`RegionIndex` owns the region table, the prepped descriptor lists and the
address mapping. Given a batch it returns requests that each pair one local and
one remote region within the descriptor and byte bounds; the engine never sees
raw addresses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyShutdownError
from vllm.v1.kv_offload.cpu.engines.nixl.types import NixlAgent, NixlRegion

_INIT_AGENT = "NIXL_INIT_AGENT"
# Below this many ops, numpy's fixed per-call overhead outweighs the vector
# path; the scalar path is cheaper for the small transfers the worker issues.
_VECTOR_MIN_OPS = 64

logger = init_logger(__name__)


def _entry_stride(region: NixlRegion) -> int:
    """Distance between a row region's entries: its padded page size."""
    if region.entry_stride is not None:
        return region.entry_stride
    return region.entry_size


def _row_width(region: NixlRegion) -> int:
    """Bytes from a row region's first entry to the end of its last entry."""
    assert region.entries_per_row is not None
    return (region.entries_per_row - 1) * _entry_stride(region) + region.entry_size


class RegionArrays(NamedTuple):
    """The region table as parallel arrays, indexed by region number."""

    bases: np.ndarray
    strides: np.ndarray
    entry_sizes: np.ndarray
    counts: np.ndarray
    row_strides: np.ndarray
    entries_per_row: np.ndarray
    entry_strides: np.ndarray


@dataclass(slots=True)
class PreppedRegion:
    region: NixlRegion
    handle: Any
    local: bool


@dataclass(slots=True)
class Request:
    """One NIXL request: ops sharing a local and a remote region, within bounds."""

    local: PreppedRegion
    remote: PreppedRegion
    local_ids: list[int]
    remote_ids: list[int]
    num_bytes: int


class RegionIndex:
    """The addressable regions, their prepped descriptor lists and the mapping."""

    def __init__(
        self,
        regions: tuple[NixlRegion, ...],
        agent: NixlAgent,
        max_request_bytes: int,
        max_descriptors: int,
    ):
        if max_descriptors <= 0 or max_request_bytes <= 0:
            raise ValueError("request bounds must be positive")
        self._agent = agent
        self._regions = regions
        self._max_request_bytes = max_request_bytes
        self._max_descriptors = max_descriptors
        self._closed = False
        self._local, self._remote = self._split_regions(regions)
        self._local_prepped: list[PreppedRegion] = []
        self._remote_prepped: list[PreppedRegion] = []
        try:
            self._local_prepped = self._prep(self._local, local=True)
            self._remote_prepped = self._prep(self._remote, local=False)
            self._local_arrays = self._region_arrays(self._local)
            self._remote_arrays = self._region_arrays(self._remote)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _split_regions(
        regions: tuple[NixlRegion, ...],
    ) -> tuple[list[NixlRegion], list[NixlRegion]]:
        local: list[NixlRegion] = []
        remote: list[NixlRegion] = []
        for region in regions:
            RegionIndex._validate_region(region)
            (local if region.peer is None else remote).append(region)
            if region.peer is not None and region.remote_base is None:
                raise ValueError(f"remote region for {region.peer!r} needs remote_base")
        if not local or not remote:
            raise ValueError("a NIXL engine needs local and remote regions")
        # Each peer is its own address space; the local side is one space.
        groups = [local]
        peers = sorted({region.peer for region in remote if region.peer is not None})
        for peer in peers:
            groups.append([region for region in remote if region.peer == peer])
        for group in groups:
            RegionIndex._validate_group(group)
        local.sort(key=lambda region: region.base)
        remote.sort(key=lambda region: region.base)
        return local, remote

    @staticmethod
    def _validate_region(region: NixlRegion) -> None:
        if region.count <= 0 or region.entry_size <= 0:
            raise ValueError(
                f"region {region.base:#x} needs a positive count and entry size"
            )
        if region.row_stride is None:
            if region.stride < region.entry_size:
                raise ValueError(
                    f"region {region.base:#x}: stride {region.stride} is smaller "
                    f"than its entry size {region.entry_size}"
                )
            if region.entries_per_row is not None or region.entry_stride is not None:
                raise ValueError(
                    f"region {region.base:#x}: row fields need a row_stride"
                )
            return
        if region.entries_per_row is None or region.entries_per_row <= 0:
            raise ValueError(
                f"row region {region.base:#x} needs a positive entries_per_row"
            )
        if region.row_stride <= 0:
            raise ValueError(f"row region {region.base:#x} needs a positive row_stride")
        if region.count % region.entries_per_row:
            raise ValueError(
                f"row region {region.base:#x}: {region.count} entries do not fill "
                f"{region.entries_per_row} per row"
            )
        if _entry_stride(region) < region.entry_size:
            raise ValueError(
                f"row region {region.base:#x}: entry stride {_entry_stride(region)} "
                f"is smaller than its entry size {region.entry_size}"
            )
        if _row_width(region) > region.row_stride:
            raise ValueError(
                f"row region {region.base:#x}: its entries span {_row_width(region)} "
                f"bytes, more than its row_stride {region.row_stride}"
            )

    @staticmethod
    def _validate_group(group: list[NixlRegion]) -> None:
        group.sort(key=lambda region: region.base)
        row_regions = [region for region in group if region.row_stride is not None]
        if row_regions and len(row_regions) != len(group):
            raise ValueError(
                "mixed plain and row-structured regions in one address space"
            )
        if row_regions:
            row_stride = row_regions[0].row_stride
            if any(region.row_stride != row_stride for region in row_regions):
                raise ValueError(
                    "row-structured regions of one peer disagree on row_stride"
                )
            for previous, following in zip(group, group[1:]):
                RegionIndex._validate_row_pair(previous, following)
            return
        for previous, following in zip(group, group[1:]):
            end = (
                previous.base
                + (previous.count - 1) * previous.stride
                + previous.entry_size
            )
            if end > following.base:
                raise ValueError(
                    f"regions {previous.base:#x} and {following.base:#x} overlap"
                )

    @staticmethod
    def _validate_row_pair(previous: NixlRegion, following: NixlRegion) -> None:
        # Rows repeat every row_stride; two regions interleave only through
        # their relative phase within a row.
        assert previous.row_stride is not None
        if following.base == previous.base:
            raise ValueError(f"two regions start at {previous.base:#x}")
        phase = (following.base - previous.base) % previous.row_stride
        if phase == 0:
            return
        if phase < _row_width(previous) or previous.row_stride - phase < _row_width(
            following
        ):
            raise ValueError(
                f"row regions {previous.base:#x} and {following.base:#x} overlap"
            )

    @staticmethod
    def _region_arrays(regions: list[NixlRegion]) -> RegionArrays:
        return RegionArrays(
            bases=np.array([r.base for r in regions], dtype=np.uint64),
            strides=np.array([r.stride for r in regions], dtype=np.uint64),
            entry_sizes=np.array([r.entry_size for r in regions], dtype=np.uint64),
            counts=np.array([r.count for r in regions], dtype=np.int64),
            row_strides=np.array([r.row_stride or 0 for r in regions], dtype=np.uint64),
            entries_per_row=np.array(
                [r.entries_per_row or 0 for r in regions], dtype=np.int64
            ),
            entry_strides=np.array(
                [_entry_stride(r) for r in regions], dtype=np.uint64
            ),
        )

    def _prep(self, regions: list[NixlRegion], *, local: bool) -> list[PreppedRegion]:
        prepped: list[PreppedRegion] = []
        try:
            for region in regions:
                base = region.base if local else region.remote_base
                assert base is not None
                if region.row_stride is None:
                    descs = [
                        (base + i * region.stride, region.entry_size, region.device_id)
                        for i in range(region.count)
                    ]
                else:
                    assert region.entries_per_row is not None
                    rows = region.count // region.entries_per_row
                    stride = _entry_stride(region)
                    descs = [
                        (
                            base + row * region.row_stride + entry * stride,
                            region.entry_size,
                            region.device_id,
                        )
                        for row in range(rows)
                        for entry in range(region.entries_per_row)
                    ]
                with self._agent.lock:
                    xfer = self._agent.agent.get_xfer_descs(descs, region.mem_type)
                    handle = self._agent.agent.prep_xfer_dlist(
                        _INIT_AGENT if local else region.peer, xfer
                    )
                prepped.append(PreppedRegion(region, handle, local))
        except BaseException:
            self._release(prepped)
            raise
        return prepped

    def _release(self, prepped: list[PreppedRegion]) -> None:
        for entry in prepped:
            try:
                with self._agent.lock:
                    self._agent.agent.release_dlist_handle(entry.handle)
            except Exception:
                logger.warning("NIXL release_dlist_handle failed", exc_info=True)

    def close(self) -> None:
        """Release the prepped descriptor lists this index owns."""
        self._closed = True
        prepped = self._local_prepped + self._remote_prepped
        self._local_prepped = []
        self._remote_prepped = []
        self._release(prepped)

    def check_engine(
        self,
        regions: tuple[NixlRegion, ...],
        max_request_bytes: int,
        max_descriptors: int,
    ) -> None:
        """Reject an engine that borrowed an index over other regions or bounds."""
        if (
            regions != self._regions
            or max_request_bytes != self._max_request_bytes
            or max_descriptors != self._max_descriptors
        ):
            raise ValueError(
                "the shared NIXL region index was built for other regions or bounds"
            )

    def plan(
        self, batch: CopyBatch, num_ops: int, device_to_cpu: bool
    ) -> list[Request]:
        """Group ops by (local region, remote region) and by the request bounds."""
        if self._closed:
            raise CopyShutdownError("NIXL region index closed")
        src = batch.src_ptrs[:num_ops]
        dst = batch.dst_ptrs[:num_ops]
        sizes = batch.sizes[:num_ops]
        local = src if device_to_cpu else dst
        remote = dst if device_to_cpu else src
        if num_ops <= _VECTOR_MIN_OPS:
            return self._plan_per_op(local, remote, sizes)
        return self._plan_vectorized(local, remote, sizes)

    def _plan_per_op(
        self, local: np.ndarray, remote: np.ndarray, sizes: np.ndarray
    ) -> list[Request]:
        """Scalar path: numpy's fixed overhead dominates below a few dozen ops."""
        groups: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for local_address, remote_address, size in zip(
            local.tolist(), remote.tolist(), sizes.tolist()
        ):
            local_index, local_id = self._entry(self._local, local_address, size)
            remote_index, remote_id = self._entry(self._remote, remote_address, size)
            groups.setdefault((local_index, remote_index), []).append(
                (local_id, remote_id, size)
            )

        requests: list[Request] = []
        for (local_index, remote_index), ops in groups.items():
            local_region = self._local_prepped[local_index]
            remote_region = self._remote_prepped[remote_index]
            local_ids: list[int] = []
            remote_ids: list[int] = []
            num_bytes = 0
            for local_id, remote_id, size in ops:
                if local_ids and (
                    len(local_ids) >= self._max_descriptors
                    or num_bytes + size > self._max_request_bytes
                ):
                    requests.append(
                        Request(
                            local_region,
                            remote_region,
                            local_ids,
                            remote_ids,
                            num_bytes,
                        )
                    )
                    local_ids, remote_ids, num_bytes = [], [], 0
                local_ids.append(local_id)
                remote_ids.append(remote_id)
                num_bytes += size
            requests.append(
                Request(local_region, remote_region, local_ids, remote_ids, num_bytes)
            )
        return requests

    def _plan_vectorized(
        self, local: np.ndarray, remote: np.ndarray, sizes: np.ndarray
    ) -> list[Request]:
        local_index, local_id = self._entries(self._local_arrays, local, sizes)
        remote_index, remote_id = self._entries(self._remote_arrays, remote, sizes)
        group = local_index * len(self._remote) + remote_index
        order = np.argsort(group, kind="stable")
        grouped = group[order]
        starts = np.flatnonzero(np.concatenate(([True], grouped[1:] != grouped[:-1])))
        ends = np.concatenate((starts[1:], [len(order)]))

        requests: list[Request] = []
        # Groups in the order their first op was submitted.
        for position in np.argsort(order[starts]):
            ops = order[starts[position] : ends[position]]
            requests.extend(
                self._split(
                    self._local_prepped[int(local_index[ops[0]])],
                    self._remote_prepped[int(remote_index[ops[0]])],
                    local_id[ops],
                    remote_id[ops],
                    sizes[ops],
                )
            )
        return requests

    @staticmethod
    def _entry(regions: list[NixlRegion], address: int, size: int) -> tuple[int, int]:
        for index, region in enumerate(regions):
            delta = address - region.base
            if delta < 0 or size != region.entry_size:
                continue
            if region.row_stride is not None:
                assert region.entries_per_row is not None
                rows = region.count // region.entries_per_row
                row, remainder = divmod(delta, region.row_stride)
                entry, offset = divmod(remainder, _entry_stride(region))
                if row < rows and entry < region.entries_per_row and offset == 0:
                    return index, row * region.entries_per_row + entry
                continue
            entry_id, remainder = divmod(delta, region.stride)
            if remainder == 0 and entry_id < region.count:
                return index, entry_id
        raise ValueError(f"address {address:#x} is outside every NIXL region")

    def _split(
        self,
        local: PreppedRegion,
        remote: PreppedRegion,
        local_ids: np.ndarray,
        remote_ids: np.ndarray,
        sizes: np.ndarray,
    ) -> list[Request]:
        """Split one region pair's ops within the descriptor and byte bounds."""
        cumulative = np.cumsum(sizes)
        requests: list[Request] = []
        start = 0
        while start < len(local_ids):
            base_bytes = int(cumulative[start - 1]) if start else 0
            within_bytes = int(
                np.searchsorted(
                    cumulative, base_bytes + self._max_request_bytes, side="right"
                )
            )
            stop = min(
                max(within_bytes, start + 1),
                start + self._max_descriptors,
                len(local_ids),
            )
            requests.append(
                Request(
                    local,
                    remote,
                    local_ids[start:stop].tolist(),
                    remote_ids[start:stop].tolist(),
                    int(cumulative[stop - 1]) - base_bytes,
                )
            )
            start = stop
        return requests

    @staticmethod
    def _entries(
        arrays: RegionArrays,
        addresses: np.ndarray,
        sizes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map each address to its region index and entry id."""
        bases = arrays.bases
        strides = arrays.strides
        entry_sizes = arrays.entry_sizes
        counts = arrays.counts
        row_strides = arrays.row_strides
        per_rows = arrays.entries_per_row
        row_entry_strides = arrays.entry_strides
        # Keep the sum in uint64: uint64 + int64 would promote to float64 and
        # lose address precision above 2**53.
        sizes = sizes.astype(np.uint64, copy=False)
        indices = np.full(len(addresses), -1, dtype=np.int64)
        ids = np.zeros(len(addresses), dtype=np.int64)
        for index in range(len(bases)):
            unassigned = indices < 0
            if not unassigned.any():
                break
            base = int(bases[index])
            entry_size = int(entry_sizes[index])
            count = int(counts[index])
            row_stride = int(row_strides[index])
            per_row = int(per_rows[index])
            entry_stride = int(row_entry_strides[index])
            if row_stride:
                matches = unassigned & (sizes == entry_size) & (addresses >= base)
                if not matches.any():
                    continue
                delta = np.where(matches, addresses - base, 0)
                row = delta // row_stride
                remainder = delta % row_stride
                entry = remainder // entry_stride
                aligned = (
                    matches
                    & (remainder % entry_stride == 0)
                    & (row < count // per_row)
                    & (entry < per_row)
                )
                indices[aligned] = index
                ids[aligned] = (row * per_row + entry)[aligned]
                continue
            stride = int(strides[index])
            end = base + (count - 1) * stride + entry_size
            matches = (
                unassigned
                & (addresses >= base)
                & (addresses + sizes <= end)
                & (sizes == entry_size)
            )
            if not matches.any():
                continue
            delta = np.where(matches, addresses - base, 0)
            entries = delta // stride
            aligned = matches & (delta % stride == 0)
            indices[aligned] = index
            ids[aligned] = entries[aligned]
        if (indices < 0).any():
            bad = int(addresses[indices < 0][0])
            raise ValueError(f"address {bad:#x} is outside every NIXL region")
        return indices, ids
