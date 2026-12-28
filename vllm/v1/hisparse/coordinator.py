# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    KVCacheBlockCopy,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.hisparse.host_pool_provider import (
    HostPageRef,
    HostPageSource,
    HostPoolFailure,
    HostViewProvider,
    ProviderHostBlockPool,
    SchedulerHostPoolProvider,
)
from vllm.v1.hisparse.types import (
    ACTIVE_TAIL_PAGES,
    HiSparsePageTransfer,
    HiSparseResidencyUpdate,
    HiSparseRowMirror,
    HiSparseTransferCommand,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.v1.core.kv_cache_manager import KVCacheManager


@dataclass(frozen=True, slots=True)
class HostPublication:
    """A snapshot for a connector while it holds the request's blocks.

    Only full pages in [start_token, end_token) may enter a prefix index.
    The optional tail (logical ID, valid rows) is for a designated consumer.
    Storage owns pinning, versioning and the acknowledgement of each write.
    """

    start_token: int
    end_token: int
    block_ids: tuple[int, ...]
    private_tail: tuple[int, int] | None = None
    # Aligned with block_ids only. A snapshot is local to this admission,
    # even if a retry reuses the request object and the same cached pages.
    generations: tuple[int, ...] = ()
    _admission: object | None = field(default=None, repr=False)


@dataclass(slots=True)
class _PendingPublication:
    request: Request
    num_computed_tokens: int
    num_pages: int
    retention_interval: int | None
    replay_boundaries: Sequence[int]
    deferred_free_host_blocks: list[KVCacheBlock] | None = None
    num_cached_blocks: int = 0


@dataclass(slots=True)
class _HiSparseRequestState:
    """Residency bookkeeping for one request.

    A device page moves through three states: not yet host-synced (only the GPU
    copy exists), host-synced (`host_synced_pages`: its host copy is complete) and
    released (`released_pages`: host-synced, and its allocation reference was
    released so the pool may evict it). `pinned_host_synced_pages` tracks host-synced
    pages still holding their reference, which only happens before the request
    can read from host.
    """

    host_synced_pages: set[int] = field(default_factory=set)
    num_host_synced_prefix_pages: int = 0
    in_flight_transfers: dict[int, int] = field(default_factory=dict)
    pending_publication: _PendingPublication | None = None
    owner: Request | None = None
    publication_admission: object | None = None
    gpu_copies_recorded_up_to: int = 0
    pinned_host_synced_pages: set[int] = field(default_factory=set)
    released_pages: set[int] = field(default_factory=set)
    # Prefix pages whose GPU copies are revived after the admitting allocation.
    pages_to_revive: int = 0
    # The worker holds this request's residency for every page below
    # synced_pages, except the stale pages changed since it was sent.
    synced_pages: int = 0
    stale_pages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _PendingTransfer:
    transfer_id: int
    page: tuple[str, int]
    request_state: _HiSparseRequestState
    host_block: KVCacheBlock
    device_blocks: tuple[KVCacheBlock, ...]
    is_restore: bool = False
    expected_worker_completions: int = 0
    worker_completions: int = 0
    enqueue_applied: bool = False


class HiSparseCoordinator:
    """Own HiSparse host allocation, publication, page transfers, and GPU residency.

    Device pages are a write-back cache of the host tier. Once a page is
    host-synced and its request can read from host (it has, or has
    asked for, a hot buffer), the page's allocation reference is released with
    `BlockPool.unpin_blocks`: the block keeps being read, but the pool counts
    it as free and may hand it out, at which point the request stops reading it.
    Residency changes reach the worker through `take_residency_updates`, not
    the block table, which stays append-only.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        managers: tuple[SingleTypeKVCacheManager, ...],
        max_model_len: int,
        *,
        num_reprefillable_tokens: int,
        provider: SchedulerHostPoolProvider | None = None,
    ) -> None:
        self.num_reprefillable_tokens = num_reprefillable_tokens
        groups = kv_cache_config.kv_cache_groups
        self._prefix_replay = max((g.prefix_replay_tokens for g in groups), default=0)
        if provider is not None:
            # Reject groups that recycle slots before the admission gate.
            supported = (
                HiSparseHostManager,
                HiSparseDeviceManager,
                HiSparseHotManager,
                FullAttentionManager,
            )
            if any(type(m) not in supported for m in managers):
                raise ValueError(
                    "Unsupported cache group for a HiSparse host pool provider"
                )

        device_managers: list[HiSparseDeviceManager] = []
        hot_managers: list[HiSparseHotManager] = []
        device_group_ids: list[int] = []
        for group_id, (group, manager) in enumerate(zip(groups, managers)):
            if isinstance(manager, HiSparseDeviceManager):
                device_managers.append(manager)
                device_group_ids.append(group_id)
                assert not group.host_resident
            if isinstance(manager, HiSparseHotManager):
                hot_managers.append(manager)
                assert not group.host_resident
            if isinstance(manager, (HiSparseHotManager, HiSparseDeviceManager)):
                manager.coordinator = self
        self.device_managers = tuple(device_managers)
        self.hot_managers = tuple(hot_managers)
        self.host_manager: HiSparseHostManager | None = None
        self.host_group_id: int | None = None
        self.provider_block_pool: ProviderHostBlockPool | None = None
        self.retry_next_step = False
        self.max_transfers_per_step = 0
        for group_id, manager in enumerate(managers):
            if isinstance(manager, HiSparseHostManager):
                if self.host_manager is not None:
                    raise ValueError("Only one HiSparse host group is supported.")
                num_host_blocks = kv_cache_config.hisparse_host_num_blocks
                if num_host_blocks is None:
                    raise ValueError("HiSparse host group needs host capacity.")
                self.host_group_id = group_id
                self.host_manager = manager
                manager.coordinator = self
                if provider is None:
                    manager.bind_host_pool(num_host_blocks)
                else:
                    manager.bind_host_pool(
                        num_host_blocks,
                        partial(ProviderHostBlockPool, provider=provider),
                    )
                    assert isinstance(manager.block_pool, ProviderHostBlockPool)
                    self.provider_block_pool = manager.block_pool
        self.read_from_host_watermark = 0
        if self.device_managers:
            assert self.host_manager is not None
            assert self.host_group_id is not None
            if self.host_group_id > min(device_group_ids):
                raise ValueError("HiSparse host group must precede device groups.")
            device_block_sizes = {
                manager.block_size for manager in self.device_managers
            }
            if len(device_block_sizes) != 1:
                raise ValueError(
                    "HiSparse device cache groups must use one block size."
                )
            device_block_size = device_block_sizes.pop()
            if self.host_manager.block_size != device_block_size:
                raise ValueError("HiSparse host and device block sizes must match.")
            self.max_transfers_per_step = max_model_len // device_block_size
            # Requests start reading from host once the shared pool runs this
            # low, so admissions find evictable pages rather than pinned ones.
            hot_cost = sum(manager.blocks_per_request for manager in hot_managers)
            self.read_from_host_watermark = max(
                hot_cost, kv_cache_config.num_blocks // 10
            )

        # Host copies handed to the worker, by destination block id, until it
        # reports having run them.
        self._retained_cow_copies: dict[int, tuple[KVCacheBlock, KVCacheBlock]] = {}
        # request -> prefix length an external load is still filling in.
        self._pending_import_tokens: dict[str, int] = {}
        # request -> full-sequence host pages of an admitted import. A waiting
        # import holds host pages and is never preempted, so the pages it has
        # yet to allocate stay reserved against later admissions.
        self._import_pages: dict[str, int] = {}
        self._import_reservations: dict[str, int] = {}
        self._num_reserved_import_pages = 0
        # Provider-backed pages held for later chunks, outside the live block table.
        self._reserved_host_blocks: dict[str, list[KVCacheBlock]] = {}
        # The import the admission gate last sized, kept for its allocation.
        self._sized_import: tuple[str, int] | None = None
        # Requests whose device pages were all non-null when last scanned.
        # Pages only become null at admission or import (before the first
        # scan) and when the pool evicts a released page (_unmap_evicted_page).
        self._on_device_requests: set[str] = set()
        self.transfers_to_send: list[HiSparsePageTransfer] = []
        self.pending_transfers: dict[int, _PendingTransfer] = {}
        self.request_states: dict[str, _HiSparseRequestState] = {}
        self.next_transfer_id = 0
        # Published host block hash -> GPU copies of that page, readable until
        # the pool evicts them. Lets a host prefix hit come back on device.
        self.gpu_copies: dict[BlockHashWithGroupId, tuple[KVCacheBlock, ...]] = {}
        self._gpu_copy_by_block: dict[int, BlockHashWithGroupId] = {}
        # Released GPU block id -> (request, page) pairs still reading it.
        self._gpu_copy_readers: dict[int, tuple[tuple[str, int], ...]] = {}
        self._eviction_watcher = self._on_block_evicted

    @property
    def gpu_pool(self) -> BlockPool:
        return self.device_managers[0].block_pool

    def _num_device_pages(self, request_id: str) -> int:
        return min(
            len(manager.req_to_blocks.get(request_id, ()))
            for manager in self.device_managers
        )

    def _get_request_state(self, request_id: str) -> _HiSparseRequestState:
        state = self.request_states.get(request_id)
        if state is None:
            state = _HiSparseRequestState()
            self.request_states[request_id] = state
        return state

    def record_host_prefix_hit(self, request_id: str, num_host_pages: int) -> None:
        """Account for a prefix hit on host pages the request now references."""
        self._on_device_requests.discard(request_id)
        if not self.device_managers or self.host_manager is None:
            return
        host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
        num_host_pages = min(num_host_pages, len(host_blocks))
        if num_host_pages == 0:
            return
        state = self._get_request_state(request_id)
        state.host_synced_pages.update(range(num_host_pages))
        state.num_host_synced_prefix_pages = max(
            num_host_pages, state.num_host_synced_prefix_pages
        )
        # Reviving pins copies out of the free pool, so it must wait until the
        # allocation admission counted on has run (see update_residency).
        state.pages_to_revive = max(state.pages_to_revive, num_host_pages)
        state.gpu_copies_recorded_up_to = max(
            state.gpu_copies_recorded_up_to, num_host_pages
        )

    def take_host_cow_copies(self) -> tuple[KVCacheBlockCopy, ...]:
        """Drain host copy-on-write work, retaining both endpoints.

        The worker runs the copies in the step that carries them, so the
        endpoints are freed when that step's output comes back.
        """
        if self.host_manager is None:
            return ()
        pairs = self.host_manager.take_host_cow_copies()
        for source_block, cow_block in pairs:
            if self.is_read_only(cow_block.block_id):
                raise RuntimeError("Cannot copy into a read-only host page")
            self._retained_cow_copies[cow_block.block_id] = (source_block, cow_block)
        return tuple(
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
            )
            for source_block, cow_block in pairs
        )

    def free_completed_host_cow_copies(self, dst_block_ids: Iterable[int]) -> None:
        """Free the endpoints of host copies the worker reports having run."""
        blocks: list[KVCacheBlock] = []
        for dst_block_id in dst_block_ids:
            pair = self._retained_cow_copies.pop(dst_block_id, None)
            if pair is not None:
                blocks.extend(pair)
        if not blocks:
            return
        assert self.host_manager is not None
        self.host_manager.block_pool.free_blocks(reversed(blocks))

    def get_host_block_pool(self) -> BlockPool | None:
        manager = self.host_manager
        return manager.block_pool if manager is not None else None

    # ------------------------------------------------------------------
    # GPU copies of published host pages
    # ------------------------------------------------------------------

    def _revive_gpu_copies(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        host_blocks: Sequence[KVCacheBlock],
    ) -> None:
        """Point null prefix pages at readable GPU copies of their contents.

        Runs after the hit length is fully reconciled, so copy hits and misses
        can be scattered per page without affecting the prefix hit.
        """
        if not self.gpu_copies:
            return
        gpu_copies: dict[int, tuple[KVCacheBlock, ...]] = {}
        for page_idx, host_block in enumerate(host_blocks):
            if host_block.is_null or host_block.block_hash is None:
                continue
            blocks = self.gpu_copies.get(host_block.block_hash)
            if blocks is not None:
                gpu_copies[page_idx] = blocks
        if not gpu_copies:
            return
        page_indices = list(gpu_copies)
        revived: list[KVCacheBlock] = []
        for manager, column in zip(self.device_managers, zip(*gpu_copies.values())):
            for page_idx, block in manager.revive_device_pages(
                request_id, page_indices, column
            ):
                revived.append(block)
                state.pinned_host_synced_pages.add(page_idx)
                if page_idx < state.synced_pages:
                    state.stale_pages.add(page_idx)
        self.gpu_pool.touch(revived)

    def _revive_pending_gpu_copies(
        self, request_id: str, state: _HiSparseRequestState
    ) -> None:
        if state.pages_to_revive:
            assert self.host_manager is not None
            host_blocks = self.host_manager.req_to_blocks.get(request_id, ())
            self._revive_gpu_copies(
                request_id, state, host_blocks[: state.pages_to_revive]
            )
            state.pages_to_revive = 0

    def _record_gpu_copies(self, request_id: str, num_computed_tokens: int) -> None:
        """Index the GPU copies of just-published host pages for later hits."""
        if not self.device_managers:
            return
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if not host_blocks:
            return
        state = self._get_request_state(request_id)
        num_host_pages = min(
            num_computed_tokens // self.host_manager.block_size, len(host_blocks)
        )
        if state.gpu_copies_recorded_up_to >= num_host_pages:
            return
        num_pages = min(num_host_pages, self._num_device_pages(request_id))
        pages = [
            page_idx
            for page_idx in range(state.gpu_copies_recorded_up_to, num_pages)
            if page_idx not in state.in_flight_transfers
        ]
        columns = [
            manager.get_residency_pages(request_id, pages)
            for manager in self.device_managers
        ]
        for page_idx, blocks in zip(pages, zip(*columns)):
            self._store_gpu_copy(host_blocks[page_idx], blocks)
        state.gpu_copies_recorded_up_to = max(
            state.gpu_copies_recorded_up_to, num_host_pages
        )

    def _record_gpu_copy(
        self, request_id: str, page_idx: int, host_block: KVCacheBlock
    ) -> None:
        if page_idx >= self._num_device_pages(request_id):
            return
        blocks = tuple(
            manager.get_residency_pages(request_id, (page_idx,))[0]
            for manager in self.device_managers
        )
        self._store_gpu_copy(host_block, blocks)

    def _store_gpu_copy(
        self, host_block: KVCacheBlock, blocks: tuple[KVCacheBlock, ...]
    ) -> None:
        if (
            host_block.is_null
            or host_block.block_hash is None
            or any(block.is_null for block in blocks)
        ):
            return
        self._drop_gpu_copy(host_block.block_hash)
        self.gpu_copies[host_block.block_hash] = blocks
        for block in blocks:
            self._gpu_copy_by_block[block.block_id] = host_block.block_hash

    def _drop_gpu_copy(self, host_hash: BlockHashWithGroupId) -> None:
        blocks = self.gpu_copies.pop(host_hash, None)
        if blocks is None:
            return
        for block in blocks:
            self._gpu_copy_by_block.pop(block.block_id, None)

    # ------------------------------------------------------------------
    # Residency: pinning, releasing and evicting pages
    # ------------------------------------------------------------------

    def _can_read_from_host(self, request_id: str) -> bool:
        """Whether device pages may be dropped under the request."""
        return bool(self.hot_managers) and all(
            manager.has_hot_buffer(request_id) for manager in self.hot_managers
        )

    def _fills_admission_window(self, request_id: str) -> bool:
        """Whether the request holds the device pages admission reserved.

        Admission caps a request's device pages at the in-flight window,
        assuming older pages move to host; keeping them pinned past it lets a
        chunked prefill outgrow the pool it was admitted into.
        """
        return any(
            len(manager.req_to_blocks.get(request_id, ()))
            >= manager.max_admission_blocks_per_request
            for manager in self.device_managers
        )

    def _iter_releasable_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
    ) -> Iterator[tuple[int, tuple[KVCacheBlock, ...]]]:
        """Select complete, host-synced pages outside the active tail."""
        num_releasable = self._num_device_pages(request_id) - ACTIVE_TAIL_PAGES
        pages = [
            page_idx
            for page_idx in page_indices
            if page_idx < num_releasable
            and page_idx not in state.in_flight_transfers
            and page_idx in state.host_synced_pages
        ]
        if not pages:
            return
        columns = [
            manager.get_residency_pages(request_id, pages)
            for manager in self.device_managers
        ]
        null_slots = {
            slot
            for column in columns
            for slot, block in enumerate(column)
            if block.is_null
        }
        for slot, blocks in enumerate(zip(*columns)):
            if slot not in null_slots:
                yield pages[slot], blocks

    def _release_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
    ) -> None:
        """Release the pages' device blocks to the pool, in the given order."""
        readers = self._gpu_copy_readers
        released_pages: list[int] = []
        released: list[KVCacheBlock] = []
        for page_idx, blocks in self._iter_releasable_pages(
            request_id, state, page_indices
        ):
            single = ((request_id, page_idx),)
            for block in blocks:
                current = readers.get(block.block_id)
                readers[block.block_id] = (
                    single if current is None else current + single
                )
            released_pages.append(page_idx)
            released.extend(blocks)
        if released:
            state.pinned_host_synced_pages.difference_update(released_pages)
            state.released_pages.update(released_pages)
            self.gpu_pool.unpin_blocks(released, self._eviction_watcher)

    def _release_host_synced_pages(
        self, request_id: str, state: _HiSparseRequestState
    ) -> None:
        # Tail first, so a prefix loses its tail pages before its head.
        if not state.pinned_host_synced_pages:
            return
        self._release_pages(
            request_id, state, sorted(state.pinned_host_synced_pages, reverse=True)
        )

    def _on_block_evicted(self, block: KVCacheBlock) -> None:
        host_hash = self._gpu_copy_by_block.get(block.block_id)
        if host_hash is not None:
            self._drop_gpu_copy(host_hash)
        for request_id, page_idx in self._gpu_copy_readers.pop(block.block_id, ()):
            self._unmap_evicted_page(request_id, page_idx)

    def _discard_gpu_copy_reader(self, block_id: int, reader: tuple[str, int]) -> None:
        readers = self._gpu_copy_readers.get(block_id)
        if readers is None or reader not in readers:
            return
        remaining = tuple(r for r in readers if r != reader)
        if remaining:
            self._gpu_copy_readers[block_id] = remaining
        else:
            del self._gpu_copy_readers[block_id]

    def _unmap_evicted_page(self, request_id: str, page_idx: int) -> None:
        self._on_device_requests.discard(request_id)
        state = self.request_states.get(request_id)
        if state is None:
            return
        for manager in self.device_managers:
            block = manager.drop_device_page(request_id, page_idx)
            if block is None:
                continue
            self._discard_gpu_copy_reader(block.block_id, (request_id, page_idx))
        state.released_pages.discard(page_idx)
        if page_idx < state.synced_pages:
            state.stale_pages.add(page_idx)
        for hot_manager in self.hot_managers:
            hot_manager.request_hot_buffer(request_id)

    def get_num_releasable_blocks(self, request_id: str) -> int:
        """Host-synced device blocks a hot-first allocation can release immediately."""
        state = self.request_states.get(request_id)
        if state is None:
            return 0
        return sum(
            block.ref_cnt == 1
            for _, blocks in self._iter_releasable_pages(
                request_id, state, state.pinned_host_synced_pages
            )
            for block in blocks
        )

    def is_read_only(self, block_id: int) -> bool:
        pool = self.provider_block_pool
        return pool is not None and pool.is_read_only(block_id)

    def get_host_copy_ranges(
        self, request_id: str, start_token: int, end_token: int
    ) -> tuple[tuple[int, int], ...]:
        """Return the writable runs of an adopted host load, in token units.

        Called by the selected connector after allocation. The caller supplies
        the host group's own start, excluding local hits, and the adopted end.
        """
        host = self.host_manager
        assert host is not None
        blocks = host.req_to_blocks[request_id]
        size = host.block_size
        if not 0 <= start_token <= end_token <= len(blocks) * size:
            raise ValueError("Host load outside the allocated block table")
        ranges = []
        start = start_token
        for page in range(start_token // size, cdiv(end_token, size)):
            if self.is_read_only(blocks[page].block_id):
                if start < page * size:
                    ranges.append((start, page * size))
                start = (page + 1) * size
        if start < end_token:
            ranges.append((start, end_token))
        return tuple(ranges)

    def reserve_block_capacity(
        self,
        request: Request,
        needs_reclaim: bool,
        full_tokens: int,
        source: "KVConnectorBase_V1 | None" = None,
    ) -> Callable[[bool], None] | None:
        request_id = request.request_id
        host = self.host_manager
        pool = self.provider_block_pool
        assert host is not None and pool is not None
        demand, host.step_demand = host.step_demand, None
        if demand is None or demand[0] != request_id:
            raise RuntimeError("Missing HiSparse host demand for this allocation")
        if self.retry_next_step:
            return None
        _, hits, current, covered, imported = demand
        reserve = current + max(0, cdiv(full_tokens, host.block_size) - covered)
        reserved_blocks = self._reserved_host_blocks.get(request_id, [])
        views: dict[int, HostPageRef] = {}
        import_pages = 0
        if (
            imported
            and isinstance(source, HostPageSource)
            and isinstance(pool.provider, HostViewProvider)
            and not reserved_blocks
            and not host.req_to_blocks.get(request_id)
        ):
            # The last token of a full hit and any bounded replay must be
            # writable. A partial page always uses a private destination.
            safe_end = min(imported - self._prefix_replay, request.num_tokens - 1)
            start, end = len(hits), safe_end // host.block_size
            import_pages = cdiv(imported, host.block_size) - start
            if start < end and import_pages <= current:
                refs = source.get_host_page_refs(request, start, end)
                for page, ref in refs.items():
                    if (
                        type(page) is not int
                        or not start <= page < end
                        or not isinstance(ref, HostPageRef)
                    ):
                        raise ValueError("Invalid host page in the adopted prefix")
                    views[page - start] = ref
        mapped = pool.reserve_blocks(
            reserved_blocks=reserved_blocks,
            new_computed_blocks=hits,
            num_blocks_to_reserve=reserve,
            num_blocks_to_allocate=current,
            import_pages=import_pages,
            views=views,
        )
        if isinstance(mapped, HostPoolFailure):
            self.retry_next_step = mapped is HostPoolFailure.RETRY
            return None

        def finish(allocated: bool) -> None:
            if not allocated:
                pool.abort_allocation(mapped)
                return
            try:
                if views:
                    pool.check_import(
                        host.req_to_blocks[request_id][len(hits) :], views, mapped
                    )
                extra = reserve - current - len(reserved_blocks)
                if extra > 0:
                    reserved_blocks.extend(pool.get_new_blocks(extra))
                if reserved_blocks:
                    self._reserved_host_blocks[request_id] = reserved_blocks
                else:
                    self._reserved_host_blocks.pop(request_id, None)
                self._get_request_state(request_id).owner = request
            except BaseException:
                pool.abort_allocation(mapped)
                raise

        try:
            if needs_reclaim:
                self._preallocate_hot(request_id)
            return finish
        except BaseException:
            pool.abort_allocation(mapped)
            raise

    def _cancel_host_reservation(self, request_id: str) -> None:
        if blocks := self._reserved_host_blocks.pop(request_id, None):
            assert self.provider_block_pool is not None
            self.provider_block_pool.free_blocks(blocks)

    def try_preallocate_hot(
        self, request_id: str, shortfall: int, available: int
    ) -> bool:
        if not self._can_reclaim(request_id, shortfall, available):
            return False
        self._preallocate_hot(request_id)
        return True

    def _preallocate_hot(self, request_id: str) -> None:
        for manager in self.hot_managers:
            manager.preallocate(request_id)
        self.update_residency(request_id)

    def _can_reclaim(self, request_id: str, shortfall: int, available: int) -> bool:
        if not self.device_managers:
            return False
        upfront = 0
        for manager in self.hot_managers:
            missing = manager.get_num_required_blocks(request_id)
            upfront += missing
            # A running request's ordinary estimate counts its hot buffer only
            # after it has been requested. Charge any additional hot groups here.
            if request_id not in manager.hot_buffer_requests:
                shortfall += missing
        return (
            0 < upfront <= available
            and self.get_num_releasable_blocks(request_id) >= shortfall
        )

    def update_residency(self, request_id: str) -> None:
        """Per-step residency policy for a scheduled request.

        A request that can read from host releases every host-synced sealed page to
        the pool. One that cannot keeps its pages pinned until the shared pool
        runs low, or until it holds the device pages admission reserved for
        it, then asks for a hot buffer. Pages remain pinned until that buffer is
        allocated on a subsequent scheduling pass.
        """
        if not self.device_managers:
            return
        state = self._get_request_state(request_id)
        self._revive_pending_gpu_copies(request_id, state)
        if not self._can_read_from_host(request_id):
            if (
                self.gpu_pool.get_num_free_blocks() >= self.read_from_host_watermark
                and not self._fills_admission_window(request_id)
            ):
                return
            for manager in self.hot_managers:
                manager.request_hot_buffer(request_id)
            return
        self._release_host_synced_pages(request_id, state)

    # ------------------------------------------------------------------
    # Host publication and page transfers
    # ------------------------------------------------------------------

    def advance_scheduled(self, requests: Iterable[tuple[str, int]]) -> None:
        """Run the per-step residency work for each scheduled request.

        `requests` pairs a request id with the number of tokens computed
        once the step completes. Multi-module MTP may still rewrite the last
        `num_reprefillable_tokens`, so they are not written back yet.
        """
        # Admission is over even when this step scheduled no requests.
        self.retry_next_step = False
        if not self.device_managers:
            return
        for request_id, num_tokens in requests:
            self.plan_write_backs(
                request_id, max(0, num_tokens - self.num_reprefillable_tokens)
            )
            self.update_residency(request_id)

    def plan_write_backs(self, request_id: str, num_computed_tokens: int) -> None:
        """Eagerly write back every sealed page that has no host copy yet."""
        if not self.device_managers:
            return
        assert self.host_manager is not None
        host_block_size = self.host_manager.block_size
        num_pages = num_computed_tokens // host_block_size
        importing_pages = cdiv(
            self._pending_import_tokens.get(request_id, 0), host_block_size
        )
        state = self._get_request_state(request_id)
        budget = max(self.max_transfers_per_step - len(self.transfers_to_send), 0)
        first_page = max(state.num_host_synced_prefix_pages, importing_pages)
        if budget > 0 and first_page < num_pages:
            self._plan_page_transfers(
                request_id,
                (
                    page_idx
                    for page_idx in range(first_page, num_pages)
                    if page_idx not in state.host_synced_pages
                ),
                budget,
            )

    def get_host_publication(
        self,
        request: Request,
        *,
        published_tokens: int,
        completed_tokens: int,
        include_private_tail: bool = False,
    ) -> HostPublication:
        """Plan an incremental save after target and delayed draft writes drain.

        The connector supplies an acknowledged, page-aligned cursor and the
        exclusive end confirmed by the worker for this request incarnation.
        The cursor includes any already published imported pages. Re-querying
        before sealing is idempotent. This does not pin blocks.
        """
        host = self.host_manager
        assert host is not None
        size = host.block_size
        if published_tokens < 0 or published_tokens % size or completed_tokens < 0:
            raise ValueError("Invalid host publication boundary")
        empty = HostPublication(published_tokens, published_tokens, ())
        rid = request.request_id
        state = self.request_states.get(rid)
        if (
            state is None
            or (state.owner is not None and state.owner is not request)
            or rid in self._pending_import_tokens
            or request.status
            in (RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR)
        ):
            return empty
        # num_computed_tokens alone can include speculative / in-flight rows.
        end = min(completed_tokens, request.num_tokens, request.num_computed_tokens)
        if end <= published_tokens:
            return empty
        blocks = host.req_to_blocks[rid]
        first = published_tokens // size
        last = min(state.num_host_synced_prefix_pages, end // size)
        if last < first:
            return empty
        pages = blocks[first:last]
        if any(b.is_null or self.is_read_only(b.block_id) for b in pages):
            raise ValueError("Host publication includes an unowned page")
        tail = None
        if (
            include_private_tail
            and end == request.num_prompt_tokens
            and last == end // size
            and end % size
        ):
            block = blocks[last]
            if not block.is_null and not self.is_read_only(block.block_id):
                tail = (block.block_id, end % size)
        ids = tuple(b.block_id for b in pages)
        pool = self.provider_block_pool
        if pool is None or not ids:
            return HostPublication(published_tokens, last * size, ids, tail)
        if state.publication_admission is None:
            state.publication_admission = object()
        return HostPublication(
            published_tokens,
            last * size,
            ids,
            tail,
            pool.mapping_generations(ids),
            state.publication_admission,
        )

    def seal_host_publication(
        self,
        request: Request,
        publication: HostPublication,
        refs: Mapping[int, HostPageRef],
    ) -> None:
        """Permanently revoke local writes to this snapshot's full pages.

        Call on the scheduler thread while holding the request's pages, after
        all writes drain and before advertising these versions. Supply one
        reference per absolute page index, excluding the private tail. Storage
        must protect the bytes and enforce worker write protection independently
        of the local mapping's lifetime. Never unseal on a lost publish reply.
        """
        pool = self.provider_block_pool
        host = self.host_manager
        if pool is None or host is None:
            raise ValueError("Sealing requires a host pool provider")
        first = publication.start_token // host.block_size
        ids = publication.block_ids
        pages = range(first, first + len(ids))
        if (
            not ids
            or refs.keys() != set(pages)
            or any(type(p) is not int for p in refs)
            or not all(isinstance(ref, HostPageRef) for ref in refs.values())
        ):
            raise ValueError("Expected one reference per full host page")
        current = self.get_host_publication(
            request,
            published_tokens=publication.start_token,
            completed_tokens=publication.end_token,
        )
        state = self.request_states.get(request.request_id)
        if (
            state is None
            or state.owner is not request
            or current._admission is not publication._admission
            or current.block_ids != ids
            or current.end_token != publication.end_token
            or current.generations != publication.generations
            or any(p in state.in_flight_transfers for p in pages)
            or any(i in self._retained_cow_copies for i in ids)
        ):
            raise ValueError("Stale or unfinished host publication")
        pool.seal_blocks({i: refs[p] for p, i in zip(pages, ids)})

    def publish_when_host_synced(
        self,
        request: Request,
        num_computed_tokens: int,
        retention_interval: int | None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        """Publish host hashes of the pages that are already host-synced."""
        manager = self.host_manager
        if manager is None:
            return
        # A lookahead hash arrives only once the tokens after its page are known.
        num_computed_tokens = min(
            num_computed_tokens,
            len(request.block_hashes) * manager.block_pool.hash_block_size,
        )
        request_id = request.request_id
        self._get_request_state(request_id).pending_publication = _PendingPublication(
            request=request,
            num_computed_tokens=num_computed_tokens,
            num_pages=num_computed_tokens // manager.block_size,
            retention_interval=retention_interval,
            replay_boundaries=replay_boundaries,
        )
        self._publish_if_host_synced(request_id)

    def _publish_if_host_synced(self, request_id: str) -> None:
        """Publish the host-synced prefix of the pending publication.

        Host writes trail a long prefill by about a chunk, so waiting for the
        whole computed prefix would publish nothing until the prefill ends, and
        a prefill preempted before then would recompute from the start.
        """
        state = self.request_states.get(request_id)
        if state is None:
            return
        publication = state.pending_publication
        if publication is None:
            return
        if publication.request.status == RequestStatus.FINISHED_ERROR:
            state.pending_publication = None
            return
        assert self.host_manager is not None
        num_tokens = min(
            publication.num_computed_tokens,
            state.num_host_synced_prefix_pages * self.host_manager.block_size,
        )
        self.host_manager.publish_blocks(
            publication.request,
            num_tokens,
            retention_interval=publication.retention_interval,
            replay_boundaries=publication.replay_boundaries,
        )
        self._record_gpu_copies(request_id, num_tokens)
        if state.num_host_synced_prefix_pages >= publication.num_pages:
            state.pending_publication = None

    def commit_import_reservation(self, request_id: str, num_held_pages: int) -> None:
        """Commit the full-sequence host-page reservation sized at admission."""
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._import_pages[request_id] = self._sized_import[1]
        self._sized_import = None
        self.update_import_reservation(request_id, num_held_pages)

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        """Note a prefix an external load is populating in host pages."""
        self._on_device_requests.discard(request_id)
        self._pending_import_tokens[request_id] = num_tokens
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._import_pages[request_id] = self._sized_import[1]
        self._sized_import = None

    def record_sync_host_import(self, request_id: str, num_tokens: int) -> None:
        """Mark synchronously imported host pages as host-synced immediately."""
        self._on_device_requests.discard(request_id)
        if not self.device_managers or self.host_manager is None:
            return
        if num_tokens % self.host_manager.block_size != 0:
            raise ValueError(
                "Synchronous HiSparse host import must be page-aligned: "
                f"num_tokens={num_tokens}, block_size={self.host_manager.block_size}"
            )
        num_pages = num_tokens // self.host_manager.block_size
        if num_pages == 0:
            return
        state = self._get_request_state(request_id)
        state.host_synced_pages.update(range(num_pages))
        state.num_host_synced_prefix_pages = max(
            num_pages, state.num_host_synced_prefix_pages
        )
        # Synchronously imported host pages have no GPU copies to index.
        state.gpu_copies_recorded_up_to = max(
            state.gpu_copies_recorded_up_to, num_pages
        )

    def clear_sized_import(self, request_id: str) -> None:
        """Discard any pending admission size recorded for `request_id`."""
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._sized_import = None

    def size_import(self, request_id: str, num_pages: int) -> None:
        """Note the full-sequence host pages of an import being admitted.

        The admission gate runs in the same `allocate_slots` call as the
        allocation; if a subsequent group fails GPU admission, the next
        `apply_admission_cap=True` retry overwrites or clears it and `free()`
        discards it on abort/finish.
        """
        self._sized_import = (request_id, num_pages)

    @property
    def reserved_import_pages(self) -> int:
        """Host pages admitted imports still need for their sequence."""
        return self._num_reserved_import_pages

    def update_import_reservation(self, request_id: str, num_held_pages: int) -> None:
        pages = self._import_pages.get(request_id)
        if pages is None:
            return
        self._set_import_reservation(request_id, max(pages - num_held_pages, 0))
        if num_held_pages >= pages:
            del self._import_pages[request_id]

    def _set_import_reservation(self, request_id: str, num_pages: int) -> None:
        self._num_reserved_import_pages += num_pages - self._import_reservations.pop(
            request_id, 0
        )
        if num_pages > 0:
            self._import_reservations[request_id] = num_pages

    def finish_host_import(
        self, request_id: str, *, failed: bool, restore: bool = True
    ) -> None:
        """Publish externally populated host pages after connector completion.

        Without `restore`, the import was cancelled: its host prefix is still
        published, but nothing is restored to the GPU.
        """
        num_computed_tokens = self._pending_import_tokens.pop(request_id, None)
        if failed and num_computed_tokens is not None:
            self._cancel_host_reservation(request_id)
        if num_computed_tokens is None or failed or not self.device_managers:
            return
        block_size = self.device_managers[0].block_size
        num_pages = num_computed_tokens // block_size
        state = self._get_request_state(request_id)
        state.host_synced_pages = set(range(num_pages))
        state.num_host_synced_prefix_pages = num_pages
        if not restore:
            # Skip these pages when indexing GPU copies: their landing blocks
            # were never filled.
            state.gpu_copies_recorded_up_to = max(
                state.gpu_copies_recorded_up_to, num_pages
            )
        elif num_computed_tokens:
            # A local prefix hit's surviving GPU copies cost no copy, so revive
            # them before promoting the rest.
            self._revive_pending_gpu_copies(request_id, state)
            tail_page = (num_computed_tokens - 1) // block_size
            pages = (tail_page, *self._promote_imported_pages(request_id, tail_page))
            self._plan_page_transfers(
                request_id, pages, budget=len(pages), is_restore=True
            )
        self._publish_if_host_synced(request_id)

    def _promote_imported_pages(self, request_id: str, num_pages: int) -> list[int]:
        """Back an import's first `num_pages` host pages with new GPU pages.

        Imports land in the host tier. While the GPU pool has room above the
        read-from-host watermark, the imported pages are restored into device
        pages too, so decode reads them like a locally computed prefix. They are
        host-synced GPU copies of host pages: the residency policy releases them.

        Promotion takes only blocks that hold no cached prefix: a host prefix
        hit also needs its prefix-cached indexer blocks, and a promoted page
        costs one block per device group.
        """
        assert self.host_manager is not None
        num_managers = len(self.device_managers)
        host_blocks = self.host_manager.req_to_blocks[request_id]
        num_pages = min(num_pages, len(host_blocks), self._num_device_pages(request_id))
        state = self._get_request_state(request_id)
        candidates = [
            page_idx
            for page_idx in range(num_pages)
            if not host_blocks[page_idx].is_null
            and not self.is_read_only(host_blocks[page_idx].block_id)
            and page_idx not in state.in_flight_transfers
        ]
        columns = [
            manager.get_residency_pages(request_id, candidates)
            for manager in self.device_managers
        ]
        pages = [
            page_idx
            for page_idx, blocks in zip(candidates, zip(*columns))
            if all(block.is_null for block in blocks)
        ]
        spare = min(
            self.gpu_pool.get_num_free_blocks() - self.read_from_host_watermark,
            self.gpu_pool.get_num_uncached_free_blocks(len(pages) * num_managers),
        )
        pages = pages[: max(spare, 0) // num_managers]
        if not pages:
            return []
        blocks = self.gpu_pool.get_new_blocks(len(pages) * num_managers)
        for slot, manager in enumerate(self.device_managers):
            revived = manager.revive_device_pages(
                request_id, pages, blocks[slot::num_managers]
            )
            assert len(revived) == len(pages), f"Cannot promote pages of {request_id}"
        state.stale_pages.update(
            page_idx for page_idx in pages if page_idx < state.synced_pages
        )
        return pages

    def _plan_page_transfers(
        self,
        request_id: str,
        page_indices: Iterable[int],
        budget: int,
        *,
        is_restore: bool = False,
    ) -> None:
        """Plan up to `budget` transfers for the pages, in the given order."""
        assert self.host_manager is not None
        host_blocks = self.host_manager.req_to_blocks.get(request_id)
        if host_blocks is None:
            return
        state = self._get_request_state(request_id)
        num_pages = min(len(host_blocks), self._num_device_pages(request_id))
        candidates = (
            page_idx
            for page_idx in page_indices
            if page_idx < num_pages
            and page_idx not in state.in_flight_transfers
            and not host_blocks[page_idx].is_null
            and not self.is_read_only(host_blocks[page_idx].block_id)
        )
        deferred_free_host_blocks: list[KVCacheBlock] = []
        deferred_free_blocks: list[KVCacheBlock] = []
        while budget > 0 and (pages := list(itertools.islice(candidates, budget))):
            columns = [
                manager.get_residency_pages(request_id, pages)
                for manager in self.device_managers
            ]
            for page_idx, blocks in zip(pages, zip(*columns)):
                if any(block.is_null for block in blocks):
                    continue
                host_block = host_blocks[page_idx]
                budget -= 1
                deferred_free_host_blocks.append(host_block)
                deferred_free_blocks.extend(blocks)
                transfer_id = self.next_transfer_id
                self.next_transfer_id += 1
                plan = HiSparsePageTransfer(
                    transfer_id=transfer_id,
                    host_block_id=host_block.block_id,
                    device_block_ids=tuple(block.block_id for block in blocks),
                    is_restore=is_restore,
                )
                self.pending_transfers[transfer_id] = _PendingTransfer(
                    transfer_id=transfer_id,
                    page=(request_id, page_idx),
                    request_state=state,
                    host_block=host_block,
                    device_blocks=blocks,
                    is_restore=is_restore,
                )
                state.in_flight_transfers[page_idx] = transfer_id
                self.transfers_to_send.append(plan)
        if deferred_free_blocks:
            self.host_manager.block_pool.touch(deferred_free_host_blocks)
            self.gpu_pool.touch(deferred_free_blocks)

    # ------------------------------------------------------------------
    # Worker-facing views
    # ------------------------------------------------------------------

    def build_row_mirrors(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> tuple[HiSparseRowMirror, ...]:
        """Map scheduled rows to scheduler-owned device and host blocks."""
        if not self.device_managers or self.host_manager is None:
            return ()
        block_size = self.device_managers[0].block_size
        mirrors: list[HiSparseRowMirror] = []
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            host_blocks = self.host_manager.req_to_blocks.get(request_id)
            if host_blocks is None or any(
                request_id not in manager.req_to_blocks
                for manager in self.device_managers
            ):
                continue
            token_position = num_computed_tokens
            end_position = token_position + num_scheduled_tokens
            while token_position < end_position:
                page_idx, row_offset = divmod(token_position, block_size)
                num_rows = min(block_size - row_offset, end_position - token_position)
                # A page without a GPU copy has no mirror source, and a page
                # without a host block has no destination. Skip just that page:
                # its neighbours in the window are still mirrorable, and a
                # window only ever moves forward, so dropping them here would
                # leave their host rows permanently stale.
                source_starts = []
                for manager in self.device_managers:
                    block = manager.get_device_page(request_id, page_idx)
                    if block is None:
                        break
                    source_starts.append(block.block_id * block_size + row_offset)
                if len(source_starts) != len(self.device_managers):
                    token_position += num_rows
                    continue
                if page_idx >= len(host_blocks):
                    token_position += num_rows
                    continue
                host_block = host_blocks[page_idx]
                if host_block.is_null or self.is_read_only(host_block.block_id):
                    token_position += num_rows
                    continue
                mirrors.append(
                    HiSparseRowMirror(
                        source_starts=tuple(source_starts),
                        destination_start=(
                            host_block.block_id * block_size + row_offset
                        ),
                        num_rows=num_rows,
                    )
                )
                token_position += num_rows
        return tuple(mirrors)

    def all_context_pages_on_device(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> bool:
        """Return whether every scheduled request can read only device KV."""
        if not self.device_managers:
            return False
        first = self.device_managers[0]
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            num_pages = cdiv(
                num_computed_tokens + num_scheduled_tokens, first.block_size
            )
            if len(first.req_to_blocks.get(request_id, ())) < num_pages:
                return False
            if request_id in self._on_device_requests:
                continue
            if any(
                block.is_null
                for manager in self.device_managers
                for block in manager.get_residency_row(request_id)
            ):
                return False
            self._on_device_requests.add(request_id)
        return True

    def take_residency_updates(
        self, request_ids: Iterable[str]
    ) -> dict[str, HiSparseResidencyUpdate]:
        """Device block ids the worker lacks for the scheduled requests:
        stale pages plus pages appended since the last update.

        Requests that are not scheduled keep their changes until they are:
        only a scheduled request's residency is read.
        """
        updates: dict[str, HiSparseResidencyUpdate] = {}
        if not self.device_managers:
            return updates
        first = self.device_managers[0]
        for request_id in request_ids:
            state = self._get_request_state(request_id)
            num_pages = len(first.req_to_blocks.get(request_id, ()))
            start = state.synced_pages
            if not state.stale_pages and start >= num_pages:
                continue
            stale_pages = sorted(state.stale_pages)
            block_ids: list[list[int]] = []
            for manager in self.device_managers:
                null_block_id = manager.block_pool.null_block.block_id
                group_block_ids = [
                    null_block_id if block is None else block.block_id
                    for block in (
                        manager.get_device_page(request_id, page_idx)
                        for page_idx in stale_pages
                    )
                ]
                group_block_ids.extend(
                    block.block_id
                    for block in manager.get_residency_row(request_id, start)
                )
                block_ids.append(group_block_ids)
            updates[request_id] = HiSparseResidencyUpdate(
                pages=[*stale_pages, *range(start, num_pages)],
                block_ids=tuple(block_ids),
            )
            state.stale_pages.clear()
            state.synced_pages = num_pages
        return updates

    def build_transfer_command(self) -> HiSparseTransferCommand | None:
        """Package residency decisions for the worker connector."""
        if not self.device_managers:
            return None
        command = HiSparseTransferCommand(page_transfers=self.transfers_to_send)
        self.transfers_to_send = []
        return command

    def has_pending_block_frees(self) -> bool:
        """Whether an in-flight transfer will free GPU or host blocks on completion."""
        if (
            self.provider_block_pool is not None
            and self.provider_block_pool.has_pending_block_frees()
        ):
            return True
        return any(
            pending.host_block.ref_cnt == 1
            or (
                pending.page[0] in self.request_states
                and self._can_read_from_host(pending.page[0])
            )
            for pending in self.pending_transfers.values()
        )

    def has_pending_work(self) -> bool:
        return bool(
            self.transfers_to_send
            or self.pending_transfers
            or self._retained_cow_copies
            or (
                self.provider_block_pool is not None
                and self.provider_block_pool.has_pending_work()
            )
        )

    def update_transfers(
        self,
        enqueued_counts: Mapping[int, int],
        completed_counts: Mapping[int, int],
    ) -> None:
        for transfer_id, count in enqueued_counts.items():
            pending = self.pending_transfers.get(transfer_id)
            if pending is not None and pending.expected_worker_completions == 0:
                pending.expected_worker_completions = count
        for transfer_id, count in completed_counts.items():
            pending = self.pending_transfers.get(transfer_id)
            if pending is not None:
                pending.worker_completions += count

        self._apply_enqueued_transfers()
        self._complete_transfers()

    def _apply_enqueued_transfers(self) -> None:
        """Free the GPU leases once every worker has completed the transfer."""
        freed: list[KVCacheBlock] = []
        for pending in self.pending_transfers.values():
            if (
                pending.enqueue_applied
                or not pending.expected_worker_completions
                or pending.worker_completions < pending.expected_worker_completions
            ):
                continue
            freed.extend(pending.device_blocks)
            pending.enqueue_applied = True
        if freed:
            # Device blocks are never hashed, so each one freed is prepended:
            # reversing keeps the queue order of freeing them one at a time.
            self.gpu_pool.free_blocks(reversed(freed))

    def _complete_transfers(self) -> None:
        completed = [
            pending
            for pending in self.pending_transfers.values()
            if pending.enqueue_applied
            and pending.expected_worker_completions
            and pending.worker_completions >= pending.expected_worker_completions
        ]
        completed_request_ids: dict[str, None] = {}
        host_synced_runs: list[tuple[str, list[int]]] = []
        for pending in completed:
            self.pending_transfers.pop(pending.transfer_id, None)
            request_id, page_idx = pending.page
            pending.request_state.in_flight_transfers.pop(page_idx, None)
            # Let publication drop the last references in reverse page order.
            assert self.host_manager is not None
            self.host_manager.block_pool.free_blocks([pending.host_block])
            if self.request_states.get(request_id) is pending.request_state:
                if not pending.is_restore:
                    pending.request_state.host_synced_pages.add(page_idx)
                completed_request_ids[request_id] = None
                if page_idx in pending.request_state.host_synced_pages:
                    pending.request_state.pinned_host_synced_pages.add(page_idx)
                    if host_synced_runs and host_synced_runs[-1][0] == request_id:
                        host_synced_runs[-1][1].append(page_idx)
                    else:
                        host_synced_runs.append((request_id, [page_idx]))
                    if pending.is_restore:
                        self._record_gpu_copy(request_id, page_idx, pending.host_block)
            elif pending.request_state.pending_publication is not None:
                if not pending.is_restore:
                    pending.request_state.host_synced_pages.add(page_idx)
                self._publish_finished_prefix(pending.request_state)
        for request_id, pages in host_synced_runs:
            if self._can_read_from_host(request_id):
                self._release_pages(request_id, self.request_states[request_id], pages)
        for request_id in completed_request_ids:
            state = self.request_states[request_id]
            while state.num_host_synced_prefix_pages in state.host_synced_pages:
                state.num_host_synced_prefix_pages += 1
            self._publish_if_host_synced(request_id)

    def cancel_sync_failed_publications(self, failed_request_ids: set[str]) -> None:
        """Cancel pending or deferred host publications for failed sync loads."""
        if not failed_request_ids:
            return
        seen_states: set[int] = set()
        candidates: list[_HiSparseRequestState] = []
        for request_id in failed_request_ids:
            if (state := self.request_states.get(request_id)) is not None:
                seen_states.add(id(state))
                candidates.append(state)
        for pending in self.pending_transfers.values():
            req_id = pending.page[0]
            state = pending.request_state
            if req_id in failed_request_ids and id(state) not in seen_states:
                seen_states.add(id(state))
                candidates.append(state)
        for state in candidates:
            publication = state.pending_publication
            if publication is None:
                continue
            if publication.deferred_free_host_blocks is not None:
                assert self.host_manager is not None
                self.host_manager.block_pool.free_blocks(
                    reversed(publication.deferred_free_host_blocks)
                )
                publication.deferred_free_host_blocks = None
            state.pending_publication = None

    def _publish_finished_prefix(self, state: _HiSparseRequestState) -> None:
        publication = state.pending_publication
        if publication is None or state.in_flight_transfers:
            return
        blocks = publication.deferred_free_host_blocks
        if blocks is None:
            return
        assert self.host_manager is not None
        if publication.request.status == RequestStatus.FINISHED_ERROR:
            self.host_manager.block_pool.free_blocks(reversed(blocks))
            publication.deferred_free_host_blocks = None
            state.pending_publication = None
            return
        while state.num_host_synced_prefix_pages in state.host_synced_pages:
            state.num_host_synced_prefix_pages += 1
        # The host group uses full-attention retention. Only sealed pages with
        # completed copies can outlive the request, including on cancellation.
        self.host_manager.block_pool.cache_full_blocks(
            request=publication.request,
            blocks=blocks,
            num_cached_blocks=publication.num_cached_blocks,
            num_full_blocks=min(
                state.num_host_synced_prefix_pages, publication.num_pages
            ),
            block_size=self.host_manager.block_size,
            kv_cache_group_id=self.host_manager.kv_cache_group_id,
        )
        self.host_manager.block_pool.free_blocks(reversed(blocks))
        state.pending_publication = None

    def free(self, request_id: str) -> None:
        """Detach the request; its host-synced pages stay readable GPU copies."""
        self._on_device_requests.discard(request_id)
        self._cancel_host_reservation(request_id)
        self._pending_import_tokens.pop(request_id, None)
        self._import_pages.pop(request_id, None)
        self._set_import_reservation(request_id, 0)
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._sized_import = None
        state = self.request_states.pop(request_id, None)
        if state is None:
            return
        publication = state.pending_publication
        if (
            publication is not None
            and publication.request.is_finished()
            and publication.request.status != RequestStatus.FINISHED_ERROR
            and state.in_flight_transfers
        ):
            assert self.host_manager is not None
            publication.deferred_free_host_blocks = self.host_manager.req_to_blocks[
                request_id
            ][: publication.num_pages]
            publication.num_cached_blocks = self.host_manager.num_cached_block.get(
                request_id, 0
            )
            # Completed pages need leases too: another allocation may evict
            # them before the remaining copies finish and the prefix publishes.
            self.host_manager.block_pool.touch(publication.deferred_free_host_blocks)
        else:
            # Preemption can cancel a scheduled forward after its write-backs were
            # planned, so its copies do not prove that the KV was computed.
            state.pending_publication = None
        rows = [
            manager.get_residency_row(request_id) for manager in self.device_managers
        ]
        released: list[KVCacheBlock] = []
        deprioritized: list[KVCacheBlock] = []
        dropped: list[list[int]] = [[] for _ in rows]
        # Tail pages first, each page's blocks across groups adjacent.
        for page_idx in reversed(range(max(map(len, rows), default=0))):
            for row, row_dropped in zip(rows, dropped):
                if page_idx >= len(row) or row[page_idx].is_null:
                    continue
                block = row[page_idx]
                if page_idx in state.released_pages:
                    self._discard_gpu_copy_reader(
                        block.block_id, (request_id, page_idx)
                    )
                elif (
                    page_idx in state.host_synced_pages
                    and page_idx not in state.in_flight_transfers
                ):
                    released.append(block)
                else:
                    continue
                deprioritized.append(block)
                row_dropped.append(page_idx)
        if released:
            self.gpu_pool.unpin_blocks(released, self._eviction_watcher)
        if deprioritized:
            self.gpu_pool.deprioritize_blocks(
                block
                for block in deprioritized
                if block.block_id not in self._gpu_copy_readers
            )
        for manager, row_dropped in zip(self.device_managers, dropped):
            manager.drop_device_pages(request_id, row_dropped)


def get_hisparse_coordinator(
    kv_cache_manager: "KVCacheManager",
    *,
    num_reprefillable_tokens: int | None = None,
    provider: SchedulerHostPoolProvider | None = None,
) -> HiSparseCoordinator:
    """Return the coordinator shared by a KV cache manager's HiSparse groups.

    Built on first call and memoised on the HiSparse managers it binds itself
    to. Must run before the first request is admitted.
    """
    managers = tuple(kv_cache_manager.coordinator.single_type_managers)
    for manager in managers:
        coordinator = getattr(manager, "coordinator", None)
        if coordinator is not None:
            assert isinstance(coordinator, HiSparseCoordinator)
            if provider is not None:
                raise ValueError(
                    "Host pool provider must be configured before admission"
                )
            assert num_reprefillable_tokens in (
                None,
                coordinator.num_reprefillable_tokens,
            )
            return coordinator
    coordinator = HiSparseCoordinator(
        kv_cache_manager.kv_cache_config,
        managers,
        kv_cache_manager.max_model_len,
        num_reprefillable_tokens=num_reprefillable_tokens or 0,
        provider=provider,
    )
    if coordinator.host_manager is None:
        raise ValueError("No HiSparse cache group is configured.")
    if coordinator.provider_block_pool is None:
        kv_cache_manager.reclaim_blocks = coordinator.try_preallocate_hot
    else:
        # Check device capacity now, but reclaim only after the provider grants.
        kv_cache_manager.reclaim_blocks = coordinator._can_reclaim
        kv_cache_manager.reserve_block_capacity = coordinator.reserve_block_capacity
    return coordinator
