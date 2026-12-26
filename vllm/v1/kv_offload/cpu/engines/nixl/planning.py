# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Turns a batch of addresses into NIXL requests.

`RegionIndex` owns the region table, the prepped descriptor lists and the
address mapping. Given a batch it returns requests that each pair one local and
one remote descriptor list within the descriptor and byte bounds; the engine
never sees raw addresses.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch
from vllm.v1.kv_offload.cpu.engines.nixl.types import NixlAgent, NixlRegion

_INIT_AGENT = "NIXL_INIT_AGENT"
# Below this many ops, numpy's fixed per-call overhead outweighs the vector
# path; the scalar path is cheaper for the small transfers the worker issues.
_VECTOR_MIN_OPS = 64

logger = init_logger(__name__)


@dataclass(slots=True)
class PreppedList:
    """A prepped descriptor list: every entry of the regions sharing a peer and
    memory type."""

    handle: Any
    peer: str | None


class RegionArrays(NamedTuple):
    """One side's region table as parallel arrays, in base order."""

    bases: np.ndarray  # uint64
    strides: np.ndarray  # uint64
    entry_sizes: np.ndarray  # uint64
    counts: np.ndarray  # uint64
    list_indices: np.ndarray  # int64: index of the region's PreppedList on its side
    first_ids: np.ndarray  # int64: descriptor id of the region's entry 0


class RegionRow(NamedTuple):
    """One region of a side: its geometry and where its entries sit in a
    prepped list."""

    base: int
    stride: int
    entry_size: int
    count: int
    list_index: int  # index of the region's PreppedList on its side
    first_id: int  # descriptor id of the region's entry 0


class RegionTable(NamedTuple):
    """One side's regions in base order: rows for the scalar path, columns for the
    vector path."""

    bases: list[int]
    rows: list[RegionRow]
    arrays: RegionArrays


@dataclass(slots=True)
class Request:
    """One NIXL request: ops sharing a local and a remote descriptor list,
    within bounds."""

    local: PreppedList
    remote: PreppedList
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
        self._max_request_bytes = max_request_bytes
        self._max_descriptors = max_descriptors
        local, remote = self._split_regions(regions)
        self._local_prepped: list[PreppedList] = []
        self._remote_prepped: list[PreppedList] = []
        try:
            self._local_prepped, self._local_table = self._prep(local, local=True)
            self._remote_prepped, self._remote_table = self._prep(remote, local=False)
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
            if (
                region.count <= 0
                or region.entry_size <= 0
                or region.stride < region.entry_size
            ):
                raise ValueError("region stride must be at least its entry size")
            (local if region.peer is None else remote).append(region)
            if region.peer is not None and region.remote_base is None:
                raise ValueError(f"remote region for {region.peer!r} needs remote_base")
        if not local or not remote:
            raise ValueError("a NIXL engine needs local and remote regions")
        for side in (local, remote):
            side.sort(key=lambda r: r.base)
            for previous, following in zip(side, side[1:]):
                end = previous.base + (previous.count - 1) * previous.stride
                if end + previous.entry_size > following.base:
                    raise ValueError("region ranges overlap")
        return local, remote

    @staticmethod
    def _region_arrays(rows: list[RegionRow]) -> RegionArrays:
        return RegionArrays(
            bases=np.array([r.base for r in rows], dtype=np.uint64),
            strides=np.array([r.stride for r in rows], dtype=np.uint64),
            entry_sizes=np.array([r.entry_size for r in rows], dtype=np.uint64),
            counts=np.array([r.count for r in rows], dtype=np.uint64),
            list_indices=np.array([r.list_index for r in rows], dtype=np.int64),
            first_ids=np.array([r.first_id for r in rows], dtype=np.int64),
        )

    def _prep(
        self, regions: list[NixlRegion], *, local: bool
    ) -> tuple[list[PreppedList], RegionTable]:
        group_of: dict[tuple[str | None, str], int] = {}
        descs_per_group: list[list[tuple[int, int, int, int, int]]] = []
        entries_per_group: list[int] = []
        rows: list[RegionRow] = []
        for region in regions:
            key = (region.peer, region.mem_type)
            index = group_of.get(key)
            if index is None:
                index = len(group_of)
                group_of[key] = index
                descs_per_group.append([])
                entries_per_group.append(0)
            first_id = entries_per_group[index]
            rows.append(
                RegionRow(
                    region.base,
                    region.stride,
                    region.entry_size,
                    region.count,
                    index,
                    first_id,
                )
            )
            base = region.base if local else region.remote_base
            assert base is not None
            descs_per_group[index].append(
                (
                    base,
                    region.entry_size,
                    region.device_id,
                    region.stride,
                    region.count,
                )
            )
            entries_per_group[index] = first_id + region.count

        prepped: list[PreppedList] = []
        try:
            for (peer, mem_type), descs in zip(group_of, descs_per_group):
                xfer_descs = np.array(descs, dtype=np.uint64)
                with self._agent.lock:
                    handle = self._agent.agent.prep_xfer_dlist(
                        _INIT_AGENT if local else peer, xfer_descs, mem_type=mem_type
                    )
                prepped.append(PreppedList(handle, peer))
        except BaseException:
            self._release(prepped)
            raise
        return prepped, RegionTable(
            [r.base for r in rows], rows, self._region_arrays(rows)
        )

    def _release(self, prepped: list[PreppedList]) -> None:
        for entry in prepped:
            try:
                with self._agent.lock:
                    self._agent.agent.release_dlist_handle(entry.handle)
            except Exception:
                logger.warning("NIXL release_dlist_handle failed", exc_info=True)

    def close(self) -> None:
        """Release the prepped descriptor lists this index owns."""
        prepped = self._local_prepped + self._remote_prepped
        self._local_prepped = []
        self._remote_prepped = []
        self._release(prepped)

    def plan(
        self, batch: CopyBatch, num_ops: int, device_to_cpu: bool
    ) -> list[Request]:
        """Group ops by (local list, remote list) and by the request bounds."""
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
            local_list, local_id = self._entry(self._local_table, local_address, size)
            remote_list, remote_id = self._entry(
                self._remote_table, remote_address, size
            )
            groups.setdefault((local_list, remote_list), []).append(
                (local_id, remote_id, size)
            )

        requests: list[Request] = []
        for (local_list, remote_list), ops in groups.items():
            local_prepped = self._local_prepped[local_list]
            remote_prepped = self._remote_prepped[remote_list]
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
                            local_prepped,
                            remote_prepped,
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
                Request(local_prepped, remote_prepped, local_ids, remote_ids, num_bytes)
            )
        return requests

    def _plan_vectorized(
        self, local: np.ndarray, remote: np.ndarray, sizes: np.ndarray
    ) -> list[Request]:
        local_list, local_id = self._entries(self._local_table.arrays, local, sizes)
        remote_list, remote_id = self._entries(self._remote_table.arrays, remote, sizes)
        group = local_list * len(self._remote_prepped) + remote_list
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
                    self._local_prepped[int(local_list[ops[0]])],
                    self._remote_prepped[int(remote_list[ops[0]])],
                    local_id[ops],
                    remote_id[ops],
                    sizes[ops],
                )
            )
        return requests

    @staticmethod
    def _entry(table: RegionTable, address: int, size: int) -> tuple[int, int]:
        index = bisect_right(table.bases, address) - 1
        if index >= 0:
            row = table.rows[index]
            if size == row.entry_size:
                entry, remainder = divmod(address - row.base, row.stride)
                if remainder == 0 and entry < row.count:
                    return row.list_index, row.first_id + entry
        raise ValueError(f"address {address:#x} is outside every NIXL region")

    def _split(
        self,
        local: PreppedList,
        remote: PreppedList,
        local_ids: np.ndarray,
        remote_ids: np.ndarray,
        sizes: np.ndarray,
    ) -> list[Request]:
        """Split one list pair's ops within the descriptor and byte bounds."""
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
        """Map each address to its descriptor list and descriptor id."""
        # Keep the comparison in uint64: uint64 vs int64 would promote to
        # float64 and lose precision above 2**53.
        sizes = sizes.astype(np.uint64, copy=False)
        region = np.searchsorted(arrays.bases, addresses, side="right") - 1
        found = region >= 0
        region = np.maximum(region, 0)
        base = arrays.bases[region]
        stride = arrays.strides[region]
        delta = addresses - base
        entry = delta // stride
        valid = (
            found
            & (sizes == arrays.entry_sizes[region])
            & (delta % stride == 0)
            & (entry < arrays.counts[region])
        )
        if not valid.all():
            bad = int(addresses[~valid][0])
            raise ValueError(f"address {bad:#x} is outside every NIXL region")
        entry = entry.astype(np.int64)
        return arrays.list_indices[region], arrays.first_ids[region] + entry
