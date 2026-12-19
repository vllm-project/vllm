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
from typing import Any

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
class _PreppedRegion:
    region: NixlRegion
    handle: Any
    local: bool


@dataclass(slots=True)
class _Request:
    """One NIXL request: ops sharing a local and a remote region, within bounds."""

    local: _PreppedRegion
    remote: _PreppedRegion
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
        self._local, self._remote = self._split_regions(regions)
        self._local_prepped: list[_PreppedRegion] = []
        self._remote_prepped: list[_PreppedRegion] = []
        try:
            self._local_prepped = self._prep(self._local, local=True)
            self._remote_prepped = self._prep(self._remote, local=False)
        except BaseException:
            self.close()
            raise
        self._local_arrays = self._region_arrays(self._local)
        self._remote_arrays = self._region_arrays(self._remote)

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
    def _region_arrays(
        regions: list[NixlRegion],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array([r.base for r in regions], dtype=np.uint64),
            np.array([r.stride for r in regions], dtype=np.uint64),
            np.array([r.entry_size for r in regions], dtype=np.uint64),
            np.array([r.count for r in regions], dtype=np.int64),
        )

    def _prep(self, regions: list[NixlRegion], *, local: bool) -> list[_PreppedRegion]:
        prepped: list[_PreppedRegion] = []
        try:
            for region in regions:
                base = region.base if local else region.remote_base
                assert base is not None
                descs = [
                    (base + i * region.stride, region.entry_size, region.device_id)
                    for i in range(region.count)
                ]
                with self._agent.lock:
                    xfer = self._agent.agent.get_xfer_descs(descs, region.mem_type)
                    handle = self._agent.agent.prep_xfer_dlist(
                        _INIT_AGENT if local else region.peer, xfer
                    )
                prepped.append(_PreppedRegion(region, handle, local))
        except BaseException:
            self._release(prepped)
            raise
        return prepped

    def _release(self, prepped: list[_PreppedRegion]) -> None:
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
    ) -> list[_Request]:
        """Group ops by (local region, remote region) and by the request bounds."""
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
    ) -> list[_Request]:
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

        requests: list[_Request] = []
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
                        _Request(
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
                _Request(local_region, remote_region, local_ids, remote_ids, num_bytes)
            )
        return requests

    def _plan_vectorized(
        self, local: np.ndarray, remote: np.ndarray, sizes: np.ndarray
    ) -> list[_Request]:
        local_index, local_id = self._entries(self._local_arrays, local, sizes)
        remote_index, remote_id = self._entries(self._remote_arrays, remote, sizes)
        group = local_index * len(self._remote) + remote_index
        order = np.argsort(group, kind="stable")
        grouped = group[order]
        starts = np.flatnonzero(np.concatenate(([True], grouped[1:] != grouped[:-1])))
        ends = np.concatenate((starts[1:], [len(order)]))

        requests: list[_Request] = []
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
            entry_id, remainder = divmod(delta, region.stride)
            if remainder == 0 and entry_id < region.count:
                return index, entry_id
        raise ValueError(f"address {address:#x} is outside every NIXL region")

    def _split(
        self,
        local: _PreppedRegion,
        remote: _PreppedRegion,
        local_ids: np.ndarray,
        remote_ids: np.ndarray,
        sizes: np.ndarray,
    ) -> list[_Request]:
        """Split one region pair's ops within the descriptor and byte bounds."""
        cumulative = np.cumsum(sizes)
        requests: list[_Request] = []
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
                _Request(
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
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        addresses: np.ndarray,
        sizes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map each address to its region index and entry id."""
        bases, strides, entry_sizes, counts = arrays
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
            stride = int(strides[index])
            end = base + (int(counts[index]) - 1) * stride + int(entry_sizes[index])
            matches = (
                unassigned
                & (addresses >= base)
                & (addresses + sizes <= end)
                & (sizes == entry_sizes[index])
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
