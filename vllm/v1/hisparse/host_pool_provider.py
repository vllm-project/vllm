# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host pool providers for the HiSparse host layout."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, auto
from itertools import islice
from math import isfinite
from secrets import randbits
from time import monotonic
from typing import TYPE_CHECKING, Literal, Protocol, overload

import numpy as np
import torch

from vllm.config.kv_transfer import get_hisparse_host_pool_config
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

_DEFAULT_CALL_TIMEOUT_S = 0.010


class HostPoolReservation(Enum):
    """Only MAPPED confirms that the worker can access every requested layer."""

    MAPPED = auto()
    NO_CAPACITY = auto()
    RETRY = auto()


@dataclass(frozen=True, slots=True)
class PartialReservation:
    """Worker-confirmed subset of a batch limited by physical capacity."""

    mapped_block_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class BusyBlocks:
    """IDs in this attempt that cannot yet be rebound safely."""

    block_ids: tuple[int, ...]


class HostPoolFailure(Enum):
    LOCAL_SLOT_LIMIT = auto()
    SHARED_CAPACITY = auto()
    RETRY = auto()


class SchedulerHostPoolProvider(Protocol):
    """Reserve and retire mappings in the session shared with the worker.

    Scope bindings to (engine incarnation, logical ID, generation).
    Never share a session across engine restarts, including after a crash.
    Reserve and abort must finish by their local monotonic deadlines,
    including retries. Reject initialization if this cannot be met.
    The provider owns physical accounting, rollback and late RPC reconciliation.
    A crashed session must remain isolated until the backend can prove that
    its mappings have no outstanding users. The scheduler endpoint may supply
    a bounded call_timeout_s.

    Optional reclaim_budget is reserved for future use. It does not trigger
    eviction or keep an idle engine running.
    """

    def reserve_blocks(
        self, block_ids: tuple[int, ...], generation: int, deadline: float
    ) -> HostPoolReservation | PartialReservation | BusyBlocks:
        """Return MAPPED once the worker can access every requested layer.

        If local accounting rules out a grant, return NO_CAPACITY without
        an RPC. Handle the matching abort locally when no allocation was
        made and no late grant is possible.

        On capacity pressure, return NO_CAPACITY or a nonempty strict subset
        of confirmed IDs. No omitted ID may become mapped later. Return
        BusyBlocks for known conflicts with an earlier generation or RETRY
        to defer the whole attempt without identifying individual IDs.
        """
        ...

    def abort_reservation(
        self, generation: int, *, may_be_live: bool, deadline: float
    ) -> None:
        """Cancel even late grants for this attempt. Quarantine possibly live pages."""
        ...

    def release_blocks(self, block_bindings: tuple[tuple[int, int], ...]) -> None:
        """Accept all (block ID, generation) pairs locally or raise.

        IDs can be reserved again immediately. The provider owns reclamation
        and retries, even while the engine is idle. A late release must never
        affect a newer mapping. Do not wait for remote cleanup here.
        """
        ...

    def close(self) -> None:
        """Detach. Retire residual mappings only after all session users drain."""
        ...


@dataclass(frozen=True, slots=True)
class HostPageRef:
    """An immutable object from the selected loader, independent of local IDs."""

    key: bytes
    version: bytes

    def __post_init__(self) -> None:
        if not all(isinstance(x, bytes) and x for x in (self.key, self.version)):
            raise ValueError("A host page needs a key and an immutable version")


class HostPageSource(ABC):
    """Opt in to loading a mix of views and copies for the host group."""

    @abstractmethod
    def get_host_page_refs(
        self, request: "Request", start_page: int, end_page: int
    ) -> Mapping[int, HostPageRef]:
        """Offer verified full pages by absolute page index in [start, end).

        This is a side-effect-free query on the adopted prefix. At allocation
        commit copy only the coordinator's writable ranges, protecting the
        same source version through completion. Report any failed copy via
        the usual connector load result.
        """


class HostViewProvider(ABC):
    """Optional extension to a scheduler provider with a local worker binding."""

    @abstractmethod
    def reserve_blocks_with_views(
        self,
        block_ids: tuple[int, ...],
        generation: int,
        deadline: float,
        *,
        candidates: Mapping[int, HostPageRef],
    ) -> Mapping[int, HostPageRef] | HostPoolReservation:
        """Atomically bind ALL IDs, returning the exact read-only subset by ID.

        An empty mapping means all destinations are writable. Every returned
        view must already be protected, addressable in every layer and safe
        until release, including all in-flight reads. Map private storage for
        everything else. Return RETRY/NO_CAPACITY on reservation failure.
        Never substitute another version. Abort and release use the ordinary
        (session, ID, generation) protocol.
        """


class HostKVBinding(ABC):
    """Platform-owned addressing for a pool without a CPU tensor."""

    @abstractmethod
    def resolve_rows(
        self, layer_name: str, rows: np.ndarray, counts: np.ndarray | int
    ) -> np.ndarray:
        """Resolve logical token rows locally to one 64-bit address per run.

        Reject missing or stale mappings and runs crossing allocation boundaries.
        """

    def validate_write(self, block_ids: np.ndarray) -> None:
        """Bindings with read-only mappings must reject writes to those IDs."""
        return None

    def row_addresses(
        self,
        layer_name: str,
        rows: np.ndarray,
        counts: np.ndarray | int,
        block_size: int,
        *,
        writing: bool = False,
    ) -> np.ndarray:
        """Check logical runs and preserve all address bits in DMA descriptors."""
        if (
            np.any(rows < 0)
            or np.any(counts <= 0)
            or np.any(counts > block_size - rows % block_size)
        ):
            raise RuntimeError("HiSparse host DMA run crosses a block boundary")
        if writing:
            self.validate_write(rows // block_size)
        addresses = self.resolve_rows(layer_name, rows, counts)
        if (
            not isinstance(addresses, np.ndarray)
            or addresses.shape != rows.shape
            or addresses.dtype not in (np.int64, np.uint64)
            or np.any(addresses == 0)
            or np.any(addresses.view(np.int64) == -1)
        ):
            raise ValueError("Invalid HiSparse host addresses")
        return addresses.view(np.int64)


class WorkerHostPoolProvider(Protocol):
    """Bind the engine's logical KV layout, supplied at provider creation."""

    def bind(self, size: int) -> torch.Tensor | HostKVBinding:
        """Return a registered byte tensor or a binding for this logical size.

        Keep all layers of the null block mapped until close.
        """
        ...

    def close(self) -> None:
        """Detach without invalidating mappings still in use by the session."""
        ...


@overload
def create_host_pool_provider(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    *,
    is_worker: Literal[False],
) -> SchedulerHostPoolProvider | None: ...


@overload
def create_host_pool_provider(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
    *,
    is_worker: Literal[True],
) -> WorkerHostPoolProvider | None: ...


@overload
def create_host_pool_provider(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig", *, is_worker: bool
) -> SchedulerHostPoolProvider | WorkerHostPoolProvider | None: ...


def create_host_pool_provider(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig", *, is_worker: bool
) -> SchedulerHostPoolProvider | WorkerHostPoolProvider | None:
    attention = getattr(vllm_config, "attention_config", None)
    if attention is None or attention.hisparse_config is None:
        return None
    pool = get_hisparse_host_pool_config(vllm_config.kv_transfer_config)
    if pool is None or pool.provider is None:
        return None
    if (
        kv_cache_config.hisparse_shared_host_pool
        or vllm_config.parallel_config.world_size != 1
    ):
        raise ValueError("HiSparse host pool providers require one worker per engine")
    endpoint = get_hisparse_backend().create_host_pool_provider(
        pool.provider, vllm_config, kv_cache_config, is_worker=is_worker
    )
    methods = (
        ("bind",)
        if is_worker
        else ("reserve_blocks", "abort_reservation", "release_blocks")
    )
    for method in ("close", *methods):
        if not callable(getattr(endpoint, method, None)):
            if method != "close":
                endpoint.close()
            raise TypeError(f"Missing host pool provider method {method}")
    return endpoint


class ProviderHostBlockPool(SharedEventQueueBlockPool):
    """Manage local logical blocks backed by provider mappings."""

    def __init__(self, *args, provider: SchedulerHostPoolProvider, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.provider = provider
        self._timeout = getattr(provider, "call_timeout_s", _DEFAULT_CALL_TIMEOUT_S)
        if (
            isinstance(self._timeout, bool)
            or not isinstance(self._timeout, (float, int))
            or not isfinite(self._timeout)
            or self._timeout <= 0
        ):
            raise ValueError("Host pool call_timeout_s must be positive and finite")
        self._closed = False
        self._generation = randbits(62)
        self._session_failed = False
        # Find idle mappings in eviction order without scanning unmapped slots.
        self._idle_cached: dict[int, None] = {}
        self._block_generations: dict[int, int] = {}
        self._views: dict[int, HostPageRef] = {}

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.provider.close()

    def is_read_only(self, block_id: int) -> bool:
        return block_id in self._views

    def mapping_generations(self, block_ids: Sequence[int]) -> tuple[int, ...]:
        """Snapshot the active provider mappings held by a publication."""
        if self._session_failed or self._closed:
            raise RuntimeError("Host pool provider session requires recovery")
        return tuple(self._block_generations[i] for i in block_ids)

    def seal_blocks(self, views: Mapping[int, HostPageRef]) -> None:
        """Retire locally published versions like borrowed read-only mappings."""
        if any(
            i not in self._block_generations
            or not self.blocks[i].ref_cnt
            or self.is_read_only(i)
            for i in views
        ):
            raise ValueError("Cannot seal an unowned host page")
        self._views.update(views)

    def check_import(
        self,
        blocks: Sequence[KVCacheBlock],
        views: Mapping[int, HostPageRef],
        mapped: tuple[int, ...] | None,
    ) -> None:
        """Fail closed if the allocator's actual order differs from the plan."""
        actual = {i: self._views[i] for i in mapped or () if i in self._views}
        for offset, ref in views.items():
            block_id = blocks[offset].block_id
            if block_id in actual and actual.pop(block_id) != ref:
                raise RuntimeError("Host view bound to the wrong imported page")
        if actual:
            raise RuntimeError("Host view outside the imported prefix")

    def reserve_blocks(
        self,
        reserved_blocks: list[KVCacheBlock],
        new_computed_blocks: Sequence[KVCacheBlock],
        num_blocks_to_reserve: int,
        num_blocks_to_allocate: int,
        *,
        import_pages: int = 0,
        views: Mapping[int, HostPageRef] | None = None,
    ) -> tuple[int, ...] | HostPoolFailure | None:
        """Return newly mapped IDs, a refusal, or None for a no-op."""
        if self._session_failed or self._closed:
            raise RuntimeError("Host pool provider session requires recovery")
        num_blocks_needed = max(0, num_blocks_to_reserve - len(reserved_blocks))
        if not (num_blocks_needed or num_blocks_to_allocate or new_computed_blocks):
            return None
        free_blocks = self.get_num_free_blocks()
        if num_blocks_needed > free_blocks:
            return HostPoolFailure.LOCAL_SLOT_LIMIT
        skip: set[int] = {
            b.block_id
            for b in new_computed_blocks
            if b.pool is self._weak_self and b.prev_free_block is not None
        }
        if num_blocks_needed > free_blocks - len(skip):
            return HostPoolFailure.LOCAL_SLOT_LIMIT
        candidates = (
            b.block_id
            for b in self.free_block_queue.iter_blocks_after(None)
            if b.block_id not in skip
        )
        block_ids = tuple(islice(candidates, num_blocks_needed))

        unmapped = tuple(i for i in block_ids if i not in self._block_generations)
        offers = (
            self._view_candidates(block_ids, import_pages, views) if views else None
        )
        mapped = self._map_blocks(unmapped, offers)
        victims = []
        if mapped is not None and len(mapped) < len(unmapped):
            # Neither prefix hits nor cached blocks already in the plan are spare.
            skip.update(block_ids)
            idle = (i for i in self._idle_cached if i not in skip)
            victims = list(islice(idle, len(unmapped) - len(mapped)))
            if not mapped and 0 < len(victims) < len(unmapped):
                # An all-or-nothing provider can try the smaller batch once.
                remaining = unmapped[: -len(victims)]
                if views:
                    omitted = set(unmapped[len(remaining) :])
                    order = tuple(i for i in block_ids if i not in omitted)
                    offers = self._view_candidates(
                        order + tuple(victims), import_pages, views
                    )
                mapped = self._map_blocks(remaining, offers)

        if mapped is None:
            return HostPoolFailure.RETRY
        if len(mapped) + len(victims) < len(unmapped):
            if mapped:
                self._abort(may_be_live=False)
            return HostPoolFailure.SHARED_CAPACITY

        try:
            if victims:
                # A grant can have holes. Reorder only after the whole request fits.
                omitted = set(unmapped).difference(mapped)
                selected = [self.blocks[i] for i in block_ids if i not in omitted]
                selected.extend(self.blocks[i] for i in victims)
                for block in selected:
                    self.free_block_queue.remove(block)
                self.free_block_queue.prepend_n(selected)
            if mapped:
                self._block_generations.update(dict.fromkeys(mapped, self._generation))
            if reserved_blocks and num_blocks_to_allocate:
                # Return just the current chunk to the front of the queue.
                super().free_blocks(reserved_blocks[-num_blocks_to_allocate:])
                del reserved_blocks[-num_blocks_to_allocate:]
            return mapped
        except BaseException:
            self.abort_allocation(mapped)
            raise

    def abort_allocation(self, new_block_ids: tuple[int, ...] | None) -> None:
        if new_block_ids is None:
            return
        # Logical mutation may be partial even when all mappings were reused.
        self._session_failed = True
        for i in new_block_ids:
            self._block_generations.pop(i, None)
            self._views.pop(i, None)
        if new_block_ids:
            self._abort(may_be_live=True)

    def _abort(self, *, may_be_live: bool) -> None:
        try:
            self.provider.abort_reservation(
                self._generation,
                may_be_live=may_be_live,
                deadline=monotonic() + self._timeout,
            )
        except BaseException:
            self._session_failed = True
            raise

    def _view_candidates(
        self,
        order: tuple[int, ...],
        import_pages: int,
        views: Mapping[int, HostPageRef],
    ) -> dict[int, HostPageRef]:
        # Only the import batch is sorted. Recompute its order after APC reuse.
        imported_ids = sorted(order[:import_pages])
        return {
            imported_ids[offset]: ref
            for offset, ref in views.items()
            if imported_ids[offset] not in self._block_generations
        }

    def _map_blocks(
        self, block_ids: tuple[int, ...], candidates: dict[int, HostPageRef] | None
    ) -> tuple[int, ...] | None:
        """Return confirmed IDs, () on capacity refusal, or None to retry."""
        if not block_ids:
            return ()
        self._generation += 1
        deadline = monotonic() + self._timeout
        try:
            if candidates and isinstance(self.provider, HostViewProvider):
                grant = self.provider.reserve_blocks_with_views(
                    block_ids, self._generation, deadline, candidates=candidates.copy()
                )
                if isinstance(grant, Mapping):
                    accepted = dict(grant)
                    if any(
                        type(i) is not int
                        or not isinstance(ref, HostPageRef)
                        or candidates.get(i) != ref
                        for i, ref in accepted.items()
                    ):
                        raise ValueError("Unexpected host page ID or version")
                    if monotonic() <= deadline:
                        self._views.update(accepted)
                        return block_ids
                    result = HostPoolReservation.RETRY
                elif grant is HostPoolReservation.MAPPED:
                    raise ValueError("Missing host view acknowledgement")
                elif isinstance(grant, HostPoolReservation):
                    result = grant
                else:
                    raise ValueError("Invalid host view reservation response")
            else:
                result = self.provider.reserve_blocks(
                    block_ids, self._generation, deadline
                )
            if monotonic() > deadline:
                result = HostPoolReservation.RETRY
            if result is HostPoolReservation.MAPPED:
                return block_ids
            if isinstance(result, (PartialReservation, BusyBlocks)):
                ids = (
                    result.mapped_block_ids
                    if isinstance(result, PartialReservation)
                    else result.block_ids
                )
                if (
                    not isinstance(ids, tuple)
                    or not ids
                    or (
                        isinstance(result, PartialReservation)
                        and len(ids) == len(block_ids)
                    )
                    or any(type(i) is not int for i in ids)
                    or len(set(ids).intersection(block_ids)) != len(ids)
                ):
                    raise ValueError("Invalid partial or busy host block IDs")
                if isinstance(result, PartialReservation):
                    return ids
        except TimeoutError:
            result = HostPoolReservation.RETRY
        except BaseException:
            self._abort(may_be_live=False)
            raise

        self._abort(may_be_live=False)
        if isinstance(result, BusyBlocks):
            # A busy ID must yield even to an idle cached mapping.
            queue = self.free_block_queue
            for i in result.block_ids:
                queue.remove(self.blocks[i])
                queue.append(self.blocks[i])
            return None
        if result is HostPoolReservation.RETRY:
            return None
        if result is HostPoolReservation.NO_CAPACITY:
            return ()
        raise RuntimeError(f"Invalid host pool reservation response: {result!r}")

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        blocks = super().get_new_blocks(num_blocks)
        for block in blocks:
            if block.block_id not in self._block_generations:
                raise RuntimeError(
                    "HiSparse selected a host block without a provider mapping"
                )
            self._idle_cached.pop(block.block_id, None)
        return blocks

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        super().touch(blocks)
        for block in blocks:
            self._idle_cached.pop(block.block_id, None)

    def _release_unused_mappings(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Hand off retired mappings without changing the native free queue."""
        if self._closed or self._session_failed:
            return

        bindings = []
        for block in blocks:
            i = block.block_id
            # Native free_blocks forwards foreign blocks with overlapping IDs.
            if (
                block.ref_cnt
                or i not in self._block_generations
                or block is not self.blocks[i]
            ):
                continue
            # A sealed or borrowed page cannot become a writable APC victim.
            if self._views.pop(i, None) is not None and block.block_hash is not None:
                super().evict_blocks({i})
            if block.block_hash is not None:
                self._idle_cached[i] = None
                continue
            self._idle_cached.pop(i, None)
            bindings.append((i, self._block_generations.pop(i)))

        if not bindings:
            return
        try:
            self.provider.release_blocks(tuple(bindings))
        except BaseException:
            # Logical IDs are already free. Do not admit another generation.
            self._session_failed = True
            raise

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        blocks = list(ordered_blocks)
        super().free_blocks(blocks)
        self._release_unused_mappings(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        super().evict_blocks(block_ids)
        self._release_unused_mappings(self.blocks[i] for i in block_ids)

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self._release_unused_mappings(
            self.blocks[i] for i in list(self._block_generations)
        )
        return True
