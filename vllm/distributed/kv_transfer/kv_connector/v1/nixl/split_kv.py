# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull KV from prefill peers that register K and V as separate regions.

Some producers (e.g. vllm-neuron on Trainium) register two NIXL regions per
attention layer, K and V, each block holding ``[H, N, D]``. A packed CUDA cache
holds one region per layer, ``[H, N, 2D]`` per block (LBHNC), so blocks can't
be read block-to-block. The decoder reads each request's K and V blocks into a
device staging buffer and interleaves them into the cache before the request
is reported as received.
"""

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

logger = init_logger(__name__)


def interleave_kv(
    cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_ids: torch.Tensor
) -> None:
    """Write K ``[n, H, N, D]`` and V into blocks ``block_ids`` of a packed
    ``[B, H, N, 2D]`` cache."""
    head_dim = k.shape[-1]
    cache[block_ids, ..., :head_dim] = k
    cache[block_ids, ..., head_dim:] = v


class StagingAllocator:
    """First-fit allocator of contiguous slot ranges in the staging buffer."""

    def __init__(self, num_slots: int):
        self._free = [(0, num_slots)]
        self._lock = threading.Lock()

    def alloc(self, n: int) -> tuple[int, int] | None:
        with self._lock:
            for i, (start, end) in enumerate(self._free):
                if end - start >= n:
                    if start + n == end:
                        self._free.pop(i)
                    else:
                        self._free[i] = (start + n, end)
                    return start, start + n
        return None

    def release(self, slots: tuple[int, int]) -> None:
        with self._lock:
            merged: list[tuple[int, int]] = []
            for start, end in sorted(self._free + [slots]):
                if merged and merged[-1][1] == start:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            self._free = merged


def split_kv_region_pairs(
    meta: "NixlAgentMetadata", local_regions_by_layer: dict[str, list[int]]
) -> list[tuple[int, int]] | None:
    """The peer's ``(K region, V region)`` for each local region, when the peer
    registers every local layer as two regions and the local side as one.
    None for any other layout."""
    num_local = sum(len(r) for r in local_regions_by_layer.values())
    if len(meta.kv_caches_base_addr) != 2 * num_local:
        return None
    if any(len(r) != 1 for r in local_regions_by_layer.values()):
        return None
    pairs: list[tuple[int, int] | None] = [None] * num_local
    if meta.region_members:
        remote_by_layer: dict[str, list[int]] = {}
        for region, layers in enumerate(meta.region_members):
            for layer in layers:
                remote_by_layer.setdefault(layer, []).append(region)
        for layer, (local,) in local_regions_by_layer.items():
            remote = remote_by_layer.get(layer, [])
            if len(remote) != 2:
                return None
            pairs[local] = (remote[0], remote[1])
    else:
        # Without per-region layer names, regions come in layer order, K first.
        pairs = [(2 * i, 2 * i + 1) for i in range(num_local)]
    return pairs if all(p is not None for p in pairs) else None  # type: ignore[return-value]


@dataclass
class _PeerRank:
    agent: str
    xfer_handle: int
    num_blocks: int


@dataclass
class _Staged:
    slots: tuple[int, int]
    local_block_ids: list[int]


@dataclass
class _Releasing:
    slots: list[tuple[int, int]]
    done: "torch.Event | None"
    keep_alive: list[torch.Tensor] = field(default_factory=list)


class SplitKVReceiver:
    """Per-worker state for pulling from split-K/V prefill peers."""

    def __init__(
        self,
        nixl_wrapper,
        memory_type: str,
        caches: list[torch.Tensor],
        block_len: int,
        num_staging_slots: int,
    ):
        """``caches`` are the local per-region packed views ``[B, H, N, 2D]``,
        in region order; ``block_len`` is their page size in bytes."""
        self._nixl = nixl_wrapper
        self._mem_type = memory_type
        self._caches = caches
        self._half = block_len // 2
        self._num_slots = num_staging_slots
        self._staging: torch.Tensor | None = None
        self._staging_handle: int | None = None
        self._allocator = StagingAllocator(num_staging_slots)
        # Row r = 2 * local region + kv of both prepared lists.
        self._rows = np.arange(2 * len(caches), dtype=np.int64)[:, None]
        self._pairs: dict[str, list[tuple[int, int]]] = {}
        self._ranks: dict[tuple[str, int], _PeerRank] = {}
        self._staged: dict[str, list[_Staged]] = {}
        self._finished: list[tuple[int, int]] = []
        self._keep_alive: list[torch.Tensor] = []
        self._releasing: list[_Releasing] = []

    def is_peer(self, engine_id: str) -> bool:
        return engine_id in self._pairs

    def add_peer(
        self,
        meta: "NixlAgentMetadata",
        remote_tp_rank: int,
        agent: str,
        pairs: list[tuple[int, int]],
    ) -> None:
        if any(length != self._half for length in meta.block_lens):
            raise NotImplementedError(
                f"Split-K/V peer {meta.engine_id} has blocks of "
                f"{sorted(set(meta.block_lens))} bytes; this worker needs "
                f"{self._half} (half its packed page). KV heads per rank, block "
                "size and KV dtype must match on both sides."
            )
        self._ensure_staging()
        strides = meta.block_strides or meta.block_lens
        blocks = np.arange(meta.num_blocks, dtype=np.int64)
        # One descriptor per peer block, rows in (local region, K/V) order.
        descs = np.empty((2 * len(pairs), meta.num_blocks, 3), dtype=np.int64)
        for local, kv_regions in enumerate(pairs):
            for kv, region in enumerate(kv_regions):
                row = descs[2 * local + kv]
                row[:, 0] = meta.kv_caches_base_addr[region] + blocks * strides[region]
                row[:, 1] = self._half
                row[:, 2] = meta.device_id
        old = self._ranks.pop((meta.engine_id, remote_tp_rank), None)
        if old is not None:
            self._nixl.release_dlist_handle(old.xfer_handle)
        handle = self._nixl.prep_xfer_dlist(
            agent,
            descs.reshape(-1, 3),
            mem_type=(meta.region_mem_types or [self._mem_type])[0],
        )
        self._pairs[meta.engine_id] = pairs
        self._ranks[(meta.engine_id, remote_tp_rank)] = _PeerRank(
            agent=agent, xfer_handle=handle, num_blocks=meta.num_blocks
        )

    def drop_peer(self, engine_id: str) -> None:
        self._pairs.pop(engine_id, None)
        for key in [k for k in self._ranks if k[0] == engine_id]:
            self._nixl.release_dlist_handle(self._ranks.pop(key).xfer_handle)

    def _ensure_staging(self) -> None:
        if self._staging is not None:
            return
        device = self._caches[0].device
        self._staging = torch.empty(
            (len(self._caches), 2, self._num_slots, self._half),
            dtype=torch.uint8,
            device=device,
        )
        dev_id = device.index or 0
        self._nixl.register_memory(
            self._nixl.get_reg_descs(
                [(self._staging.data_ptr(), self._staging.nbytes, dev_id, "")],
                self._mem_type,
            )
        )
        # One descriptor per staging slot, rows in (local region, K/V) order.
        slots = np.arange(2 * len(self._caches) * self._num_slots, dtype=np.int64)
        descs = np.stack(
            [
                self._staging.data_ptr() + slots * self._half,
                np.full_like(slots, self._half),
                np.full_like(slots, dev_id),
            ],
            axis=1,
        )
        self._staging_handle = self._nixl.prep_xfer_dlist(
            "NIXL_INIT_AGENT", descs, mem_type=self._mem_type
        )
        logger.info(
            "Split-K/V receive: %.2f GiB device staging (%d blocks)",
            self._staging.nbytes / 2**30,
            self._num_slots,
        )

    def read(
        self,
        engine_id: str,
        remote_tp_rank: int,
        request_id: str,
        local_block_ids: list[int],
        remote_block_ids: list[int],
        notif_msg: bytes,
    ):
        """Post one READ of the request's K and V blocks into staging and
        return its handle, or None when the staging buffer is full."""
        assert self._staging is not None and self._staging_handle is not None
        assert len(local_block_ids) == len(remote_block_ids)
        self.release_finished()
        slots = self._allocator.alloc(len(local_block_ids))
        if slots is None:
            logger.warning(
                "Split-K/V staging full (%d blocks): cannot receive %d blocks for %s",
                self._num_slots,
                len(local_block_ids),
                request_id,
            )
            return None
        peer = self._ranks[(engine_id, remote_tp_rank)]
        remote = np.asarray(remote_block_ids, dtype=np.int64)[None, :]
        local = np.arange(slots[0], slots[1], dtype=np.int64)[None, :]
        try:
            handle = self._nixl.make_prepped_xfer(
                "READ",
                self._staging_handle,
                (self._rows * self._num_slots + local).ravel(),
                peer.xfer_handle,
                (self._rows * peer.num_blocks + remote).ravel(),
                notif_msg=notif_msg,
            )
            self._nixl.transfer(handle)
        except Exception:
            self._allocator.release(slots)
            raise
        self._staged.setdefault(request_id, []).append(
            _Staged(slots, list(local_block_ids))
        )
        return handle

    def finish(self, request_id: str) -> bool:
        """Queue the interleave of a completed request's staged K/V on the
        current stream. Returns whether the request had staged reads."""
        staged = self._staged.pop(request_id, None)
        if not staged:
            return False
        assert self._staging is not None
        device = self._staging.device
        for entry in staged:
            start, end = entry.slots
            ids = torch.tensor(entry.local_block_ids, dtype=torch.long)
            if device.type != "cpu":
                ids = ids.pin_memory().to(device, non_blocking=True)
                self._keep_alive.append(ids)
            for layer, cache in enumerate(self._caches):
                shape = (end - start, *cache.shape[1:-1], cache.shape[-1] // 2)
                k = self._staging[layer, 0, start:end].view(cache.dtype).view(shape)
                v = self._staging[layer, 1, start:end].view(cache.dtype).view(shape)
                interleave_kv(cache, k, v, ids)
            self._finished.append(entry.slots)
        return True

    def release_finished(self) -> None:
        """Free staging whose interleave has landed, tracked with a CUDA
        event instead of a host sync."""
        if self._finished:
            done = None
            if self._staging is not None and self._staging.device.type != "cpu":
                done = torch.Event()
                done.record()
            self._releasing.append(_Releasing(self._finished, done, self._keep_alive))
            self._finished, self._keep_alive = [], []
        while self._releasing and (
            self._releasing[0].done is None or self._releasing[0].done.query()
        ):
            for slots in self._releasing.pop(0).slots:
                self._allocator.release(slots)

    def discard(self, request_id: str) -> None:
        """Release a failed request's staging without touching the cache."""
        for entry in self._staged.pop(request_id, []):
            self._allocator.release(entry.slots)
