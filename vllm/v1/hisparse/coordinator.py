# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    KVCacheBlockCopy,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.hisparse.types import (
    ACTIVE_TAIL_PAGES,
    HiSparsePageTransfer,
    HiSparseResidencyUpdate,
    HiSparseRowMirror,
    HiSparseTransferCommand,
)
from vllm.v1.kv_cache_interface import (
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_LEADER_CLASS,
    HiSparseResidencyClass,
    KVCacheConfig,
    hisparse_residency_class,
)
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager

logger = init_logger(__name__)

# The pool reuses unpinned blocks oldest first, so pages are always released
# in this order: follower pages become evictable before leader pages.
_RELEASE_ORDER = (HISPARSE_FOLLOWER_CLASS, HISPARSE_LEADER_CLASS)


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
class _ClassPages:
    """Pin state of one request's pages for one residency class."""

    pinned_host_synced_pages: set[int] = field(default_factory=set)
    released_pages: set[int] = field(default_factory=set)
    # Pages whose blocks every group of the class has lost to the pool.
    evicted_pages: set[int] = field(default_factory=set)
    # The worker holds this class's residency for every page below
    # synced_pages, except the stale pages changed since it was sent.
    synced_pages: int = 0
    stale_pages: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _HiSparseRequestState:
    """Residency bookkeeping for one request.

    A device page moves through three states: not yet host-synced (only the GPU
    copy exists), host-synced (``host_synced_pages``: its host copy is complete)
    and released (``released_pages``: host-synced, and its allocation reference
    was released so the pool may evict it). Host-synced pages still holding
    their reference are in ``pinned_host_synced_pages``. The host copy is shared
    by every residency class, while pinning is tracked per class in
    ``classes`` so follower pages can be released before leader pages.

    ``level`` is how far the request has been demoted under memory pressure;
    it only grows. 1 keeps every host-synced page pinned, 2 releases the
    follower class, 3 releases both classes.
    """

    host_synced_pages: set[int] = field(default_factory=set)
    num_host_synced_prefix_pages: int = 0
    in_flight_transfers: dict[int, int] = field(default_factory=dict)
    pending_publication: _PendingPublication | None = None
    gpu_copies_recorded_up_to: int = 0
    classes: dict[HiSparseResidencyClass, _ClassPages] = field(
        default_factory=lambda: {HISPARSE_LEADER_CLASS: _ClassPages()}
    )
    # Prefix pages whose GPU copies are revived after the admitting allocation.
    pages_to_revive: int = 0
    level: int = 1
    logged_level: int = 0

    def class_pages(self, name: HiSparseResidencyClass) -> _ClassPages:
        pages = self.classes.get(name)
        if pages is None:
            pages = self.classes[name] = _ClassPages()
        return pages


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
        import_step_tokens: int = 0,
        leader_watermark_ratio: float = 0.5,
    ) -> None:
        # Spec decode step tokens an import needs beyond its sequence.
        self.import_step_tokens = import_step_tokens
        self.num_reprefillable_tokens = num_reprefillable_tokens
        groups = kv_cache_config.kv_cache_groups

        device_managers: list[HiSparseDeviceManager] = []
        hot_managers: list[HiSparseHotManager] = []
        device_group_ids: list[int] = []
        # Resident and hot groups by the index-sharing role of their layers.
        # The legacy layout has leaders only.
        self.device_managers_by_class: dict[
            HiSparseResidencyClass, list[HiSparseDeviceManager]
        ] = {HISPARSE_LEADER_CLASS: [], HISPARSE_FOLLOWER_CLASS: []}
        self.hot_managers_by_class: dict[
            HiSparseResidencyClass, list[HiSparseHotManager]
        ] = {HISPARSE_LEADER_CLASS: [], HISPARSE_FOLLOWER_CLASS: []}
        self._manager_classes: dict[int, HiSparseResidencyClass] = {}
        for group_id, (group, manager) in enumerate(zip(groups, managers)):
            if isinstance(manager, (HiSparseDeviceManager, HiSparseHotManager)):
                assert not group.host_resident
                residency_class = hisparse_residency_class(group)
                if isinstance(manager, HiSparseDeviceManager):
                    device_managers.append(manager)
                    device_group_ids.append(group_id)
                    self.device_managers_by_class[residency_class].append(manager)
                    self._manager_classes[id(manager)] = residency_class
                else:
                    hot_managers.append(manager)
                    self.hot_managers_by_class[residency_class].append(manager)
                manager.coordinator = self
        self.device_managers = tuple(device_managers)
        self.hot_managers = tuple(hot_managers)
        self.follower_resident_managers = tuple(
            self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS]
        )
        self.host_manager: HiSparseHostManager | None = None
        self.host_group_id: int | None = None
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
                manager.bind_host_pool(num_host_blocks)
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
            # Leader pages are released only once the pool runs this low after
            # the followers' pages have been released. A chunked prefill
            # allocates a whole chunk before it can release anything, so the
            # floor keeps one chunk allocatable while leaders stay on device.
            chunk_pages = max(
                manager.max_admission_blocks_per_request for manager in device_managers
            )
            chunk_need = (
                chunk_pages * (len(device_managers) + 1)
                if chunk_pages * device_managers[0].block_size < max_model_len
                else 0
            )
            self.leader_watermark = max(
                hot_cost,
                int(self.read_from_host_watermark * leader_watermark_ratio),
                min(chunk_need, self.read_from_host_watermark),
            )
            # Once leaders are released too, they are released on demand and
            # only until the pool holds this many free blocks: a chunked
            # prefill allocates a whole chunk before it can release anything,
            # so the reserve keeps the next chunk allocatable while every
            # leader page the pool has not needed yet stays resident.
            self.leader_reserve = max(chunk_need, self.read_from_host_watermark)
            self.has_followers = bool(
                self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS]
            )
            if self.leader_watermark == self.read_from_host_watermark:
                # The hot regions alone cost as much as the pool's 10% margin:
                # levels 2 and 3 then start in the same step, and followers
                # still go first only because they are unpinned first.
                logger.info(
                    "HiSparse leader watermark equals the transition watermark "
                    "(%d blocks): the hot regions cost %d blocks; follower-first "
                    "demotion relies on unpin order alone in this pool.",
                    self.leader_watermark,
                    hot_cost,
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
        # The import the admission gate last sized, kept for its allocation.
        self._sized_import: tuple[str, int] | None = None
        # Requests whose device pages of a class were all non-null when last
        # scanned. Pages only become null at admission or import (before the
        # first scan) and when the pool evicts a released page
        # (_unmap_evicted_page).
        self._on_device_requests: dict[HiSparseResidencyClass, set[str]] = {
            HISPARSE_LEADER_CLASS: set(),
            HISPARSE_FOLLOWER_CLASS: set(),
        }
        self.transfers_to_send: list[HiSparsePageTransfer] = []
        self.pending_transfers: dict[int, _PendingTransfer] = {}
        self.request_states: dict[str, _HiSparseRequestState] = {}
        self.next_transfer_id = 0
        # Published host block hash -> per class, GPU copies of that page that
        # stay readable until the pool evicts them. Lets a host prefix hit come
        # back on device.
        self.gpu_copies: dict[
            BlockHashWithGroupId,
            dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]],
        ] = {}
        self._gpu_copy_by_block: dict[int, BlockHashWithGroupId] = {}
        # Released GPU block id -> (request, page, manager) triples still
        # reading it.
        self._gpu_copy_readers: dict[
            int, tuple[tuple[str, int, HiSparseDeviceManager], ...]
        ] = {}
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
            # Every class the layout has, so bookkeeping never has to test
            # for a missing entry.
            state = _HiSparseRequestState(
                classes={
                    residency_class: _ClassPages()
                    for residency_class, managers in (
                        self.device_managers_by_class.items()
                    )
                    if managers
                }
            )
            self.request_states[request_id] = state
        return state

    def record_host_prefix_hit(self, request_id: str, num_host_pages: int) -> None:
        """Account for a prefix hit on host pages the request now references."""
        for resident in self._on_device_requests.values():
            resident.discard(request_id)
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
        # The host prefix is read from host for every class, as with a full
        # demotion; revived copies stay readable until the pool reuses them.
        state.level = 3

    def take_host_cow_copies(self) -> tuple[KVCacheBlockCopy, ...]:
        """Drain host copy-on-write work, retaining both endpoints.

        The worker runs the copies in the step that carries them, so the
        endpoints are freed when that step's output comes back.
        """
        if self.host_manager is None:
            return ()
        pairs = self.host_manager.take_host_cow_copies()
        for source_block, cow_block in pairs:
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
        can be scattered per page and per class without affecting the prefix
        hit.
        """
        if not self.gpu_copies:
            return
        copies: dict[int, dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]]] = {}
        for host_idx, host_block in enumerate(host_blocks):
            if host_block.is_null or host_block.block_hash is None:
                continue
            class_gpu_copies = self.gpu_copies.get(host_block.block_hash)
            if class_gpu_copies is not None:
                copies[host_idx] = class_gpu_copies
        if not copies:
            return
        revived: list[KVCacheBlock] = []
        for residency_class, managers in self.device_managers_by_class.items():
            if not managers:
                continue
            present = [h for h in copies if residency_class in copies[h]]
            if not present:
                continue
            pages = state.class_pages(residency_class)
            for i, manager in enumerate(managers):
                column = [copies[h][residency_class][i] for h in present]
                for host_idx, block in manager.revive_device_pages(
                    request_id, present, column
                ):
                    revived.append(block)
                    if i == 0:
                        pages.pinned_host_synced_pages.add(host_idx)
                        pages.evicted_pages.discard(host_idx)
                        if host_idx < pages.synced_pages:
                            pages.stale_pages.add(host_idx)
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

    def _class_copies(
        self, request_id: str, pages: Sequence[int], slot: int
    ) -> dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]]:
        """The resident blocks of ``pages[slot]`` per class whose groups all
        still hold the page."""
        copies: dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]] = {}
        for residency_class, managers in self.device_managers_by_class.items():
            if not managers:
                continue
            blocks = tuple(
                manager.get_residency_pages(request_id, pages)[slot]
                for manager in managers
            )
            if not any(block.is_null for block in blocks):
                copies[residency_class] = blocks
        return copies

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
            host_idx
            for host_idx in range(state.gpu_copies_recorded_up_to, num_pages)
            if host_idx not in state.in_flight_transfers
        ]
        for slot, host_idx in enumerate(pages):
            self._store_gpu_copy(
                host_blocks[host_idx], self._class_copies(request_id, pages, slot)
            )
        state.gpu_copies_recorded_up_to = max(
            state.gpu_copies_recorded_up_to, num_host_pages
        )

    def _record_gpu_copy(
        self, request_id: str, page_idx: int, host_block: KVCacheBlock
    ) -> None:
        if page_idx >= self._num_device_pages(request_id):
            return
        self._store_gpu_copy(host_block, self._class_copies(request_id, (page_idx,), 0))

    def _store_gpu_copy(
        self,
        host_block: KVCacheBlock,
        copies: dict[HiSparseResidencyClass, tuple[KVCacheBlock, ...]],
    ) -> None:
        if host_block.is_null or host_block.block_hash is None or not copies:
            return
        self._drop_gpu_copy(host_block.block_hash)
        self.gpu_copies[host_block.block_hash] = copies
        for class_blocks in copies.values():
            for block in class_blocks:
                self._gpu_copy_by_block[block.block_id] = host_block.block_hash

    def _drop_gpu_copy(self, host_hash: BlockHashWithGroupId) -> None:
        copies = self.gpu_copies.pop(host_hash, None)
        if copies is None:
            return
        for blocks in copies.values():
            for block in blocks:
                self._gpu_copy_by_block.pop(block.block_id, None)

    # ------------------------------------------------------------------
    # Residency: pinning, releasing and evicting pages
    # ------------------------------------------------------------------

    def _can_read_from_host(
        self, request_id: str, residency_class: HiSparseResidencyClass
    ) -> bool:
        """Whether a class's device pages may be dropped under the request."""
        managers = self.hot_managers_by_class[residency_class]
        return bool(managers) and all(
            manager.has_hot_buffer(request_id) for manager in managers
        )

    def _require_hot(self, request_id: str, residency_class: HiSparseResidencyClass):
        for manager in self.hot_managers_by_class[residency_class]:
            manager.request_hot_buffer(request_id)

    def _release_readable_classes(
        self, request_id: str, state: _HiSparseRequestState
    ) -> None:
        """Release the clean pages of every class that already reads host.

        With a follower class, leader pages are released only on demand (see
        ``_release_leaders_on_demand``), whatever hot region they hold.
        """
        classes = _RELEASE_ORDER if not self.has_followers else _RELEASE_ORDER[:1]
        for residency_class in classes:
            if self._can_read_from_host(request_id, residency_class):
                self._release_host_synced_pages(request_id, state, residency_class)

    def _release_leaders_on_demand(self) -> None:
        """Release leader pages of demoted requests until the pool holds the
        leader reserve.

        Released blocks join the free queue behind the follower blocks released
        earlier, so the pool still takes followers first; a leader page leaves
        the GPU only when the pool has used up every follower page it could.
        Follower pages still on device and pinned count as free: the current
        prefill chunk's and the copies in flight, they release their blocks
        within a step or two, and a leader released ahead of them would sit
        in the queue first. The request may then sit out a step until its
        copies complete. Runs every step, so a request that cannot be
        scheduled for lack of blocks still gets its leaders released.
        """
        assert self.gpu_pool is not None
        if not self.has_followers:
            return
        follower_blocks = len(self.device_managers_by_class[HISPARSE_FOLLOWER_CLASS])
        leader_blocks = len(self.device_managers_by_class[HISPARSE_LEADER_CLASS])
        for request_id, state in self.request_states.items():
            if state.level < 3:
                continue
            if not self._can_read_from_host(request_id, HISPARSE_LEADER_CLASS):
                continue
            pages = state.class_pages(HISPARSE_LEADER_CLASS)
            soon_free = self._resident_pinned_pages(
                request_id, state, HISPARSE_FOLLOWER_CLASS
            )
            free = self.gpu_pool.get_num_free_blocks() + soon_free * follower_blocks
            # Tail first, like every other release.
            for page_idx in sorted(pages.pinned_host_synced_pages, reverse=True):
                if free >= self.leader_reserve:
                    break
                if self._release_page(
                    request_id, state, page_idx, HISPARSE_LEADER_CLASS
                ):
                    free += leader_blocks

    def _fills_admission_window(
        self, request_id: str, residency_class: HiSparseResidencyClass
    ) -> bool:
        """Whether the request holds the device pages admission reserved.

        Admission caps a request's device pages at the in-flight window,
        assuming older pages move to host; keeping them pinned past it lets a
        chunked prefill outgrow the pool it was admitted into.
        """
        return any(
            len(manager.req_to_blocks.get(request_id, ()))
            >= manager.max_admission_blocks_per_request
            for manager in self.device_managers_by_class[residency_class]
        )

    def _iter_releasable_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
        residency_class: HiSparseResidencyClass,
    ) -> Iterator[tuple[int, tuple[tuple[HiSparseDeviceManager, KVCacheBlock], ...]]]:
        """Select complete, host-synced pages of a class outside the active tail."""
        managers = self.device_managers_by_class[residency_class]
        num_releasable = self._num_device_pages(request_id) - ACTIVE_TAIL_PAGES
        pages = [
            page_idx
            for page_idx in page_indices
            if page_idx < num_releasable
            and page_idx not in state.in_flight_transfers
            and page_idx in state.host_synced_pages
        ]
        if not pages or not managers:
            return
        columns = [
            manager.get_residency_pages(request_id, pages) for manager in managers
        ]
        null_slots = {
            slot
            for column in columns
            for slot, block in enumerate(column)
            if block.is_null
        }
        for slot, blocks in enumerate(zip(*columns)):
            if slot not in null_slots:
                yield pages[slot], tuple(zip(managers, blocks))

    def _release_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_indices: Iterable[int],
        residency_class: HiSparseResidencyClass,
    ) -> int:
        """Release the pages' device blocks of a class to the pool, in the
        given order; returns how many pages were released."""
        readers = self._gpu_copy_readers
        released_pages: list[int] = []
        released: list[KVCacheBlock] = []
        for page_idx, manager_blocks in self._iter_releasable_pages(
            request_id, state, page_indices, residency_class
        ):
            for manager, block in manager_blocks:
                single = ((request_id, page_idx, manager),)
                current = readers.get(block.block_id)
                readers[block.block_id] = (
                    single if current is None else current + single
                )
                released.append(block)
            released_pages.append(page_idx)
        if released:
            pages = state.class_pages(residency_class)
            pages.pinned_host_synced_pages.difference_update(released_pages)
            pages.released_pages.update(released_pages)
            self.gpu_pool.unpin_blocks(released, self._eviction_watcher)
        return len(released_pages)

    def _release_page(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        page_idx: int,
        residency_class: HiSparseResidencyClass,
    ) -> bool:
        return self._release_pages(request_id, state, (page_idx,), residency_class) == 1

    def _release_host_synced_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        residency_class: HiSparseResidencyClass,
    ) -> None:
        # Tail first, so a prefix loses its tail pages before its head.
        pinned = state.class_pages(residency_class).pinned_host_synced_pages
        if pinned:
            self._release_pages(
                request_id, state, sorted(pinned, reverse=True), residency_class
            )

    def _resident_pinned_pages(
        self,
        request_id: str,
        state: _HiSparseRequestState,
        residency_class: HiSparseResidencyClass,
    ) -> int:
        """Pages of a class still held on the GPU and not released yet. The
        active tail is left out: it stays on device."""
        managers = self.device_managers_by_class[residency_class]
        if not managers:
            return 0
        pages = state.class_pages(residency_class)
        num_pages = len(managers[0].req_to_blocks.get(request_id, ()))
        return max(
            num_pages
            - ACTIVE_TAIL_PAGES
            - len(pages.released_pages)
            - len(pages.evicted_pages),
            0,
        )

    def _on_block_evicted(self, block: KVCacheBlock) -> None:
        host_hash = self._gpu_copy_by_block.get(block.block_id)
        if host_hash is not None:
            self._drop_gpu_copy(host_hash)
        for request_id, page_idx, manager in self._gpu_copy_readers.pop(
            block.block_id, ()
        ):
            self._unmap_evicted_page(request_id, page_idx, manager)

    def _discard_gpu_copy_reader(
        self,
        block_id: int,
        reader: tuple[str, int, HiSparseDeviceManager],
    ) -> None:
        readers = self._gpu_copy_readers.get(block_id)
        if readers is None or reader not in readers:
            return
        remaining = tuple(r for r in readers if r != reader)
        if remaining:
            self._gpu_copy_readers[block_id] = remaining
        else:
            del self._gpu_copy_readers[block_id]

    def _unmap_evicted_page(
        self,
        request_id: str,
        page_idx: int,
        manager: HiSparseDeviceManager,
    ) -> None:
        """Stop reading a page of ``manager``'s class from the GPU."""
        residency_class = self._manager_classes[id(manager)]
        self._on_device_requests[residency_class].discard(request_id)
        state = self.request_states.get(request_id)
        if state is None:
            return
        block = manager.drop_device_page(request_id, page_idx)
        if block is not None:
            self._discard_gpu_copy_reader(
                block.block_id, (request_id, page_idx, manager)
            )
        pages = state.class_pages(residency_class)
        if all(
            other.get_device_page(request_id, page_idx) is None
            for other in self.device_managers_by_class[residency_class]
        ):
            pages.released_pages.discard(page_idx)
            pages.evicted_pages.add(page_idx)
        if page_idx < pages.synced_pages:
            pages.stale_pages.add(page_idx)
        self._require_hot(request_id, residency_class)

    def get_num_releasable_blocks(self, request_id: str) -> int:
        """Host-synced device blocks a hot-first allocation can release immediately."""
        state = self.request_states.get(request_id)
        if state is None:
            return 0
        return sum(
            block.ref_cnt == 1
            for residency_class, pages in state.classes.items()
            for _, blocks in self._iter_releasable_pages(
                request_id, state, pages.pinned_host_synced_pages, residency_class
            )
            for _, block in blocks
        )

    def try_preallocate_hot(
        self, request_id: str, shortfall: int, available: int
    ) -> bool:
        """Fund this allocation only if the hot buffer fits and releasing covers
        the shortfall."""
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
        if not upfront or upfront > available:
            return False
        if self.get_num_releasable_blocks(request_id) < shortfall:
            return False
        for manager in self.hot_managers:
            manager.preallocate(request_id)
        self.update_residency(request_id)
        # The residency update releases follower pages only; the leader pages
        # it counted as reclaimable are released here, tail first, until the
        # allocation that follows fits.
        self._release_leaders_for_allocation(
            request_id, shortfall + available - upfront
        )
        return True

    def _release_leaders_for_allocation(
        self, request_id: str, target_free: int
    ) -> None:
        """Unpin a request's leader pages until the pool holds
        ``target_free`` blocks, tail first."""
        if not self.has_followers:
            return
        state = self.request_states.get(request_id)
        if state is None or not self._can_read_from_host(
            request_id, HISPARSE_LEADER_CLASS
        ):
            return
        pages = state.class_pages(HISPARSE_LEADER_CLASS)
        leader_blocks = len(self.device_managers_by_class[HISPARSE_LEADER_CLASS])
        free = self.gpu_pool.get_num_free_blocks()
        for page_idx in sorted(pages.pinned_host_synced_pages, reverse=True):
            if free >= target_free:
                break
            if self._release_page(request_id, state, page_idx, HISPARSE_LEADER_CLASS):
                free += leader_blocks

    def update_residency(self, request_id: str) -> None:
        """Per-step residency policy for a scheduled request.

        A request demoted past a class releases that class's host-synced sealed
        pages to the pool as soon as it can read them from host. Followers go
        first once the shared pool runs low or the request outgrows the
        window admission reserved for them; leaders follow when the pool runs
        lower still. Pages remain pinned until the hot buffer a class needs is
        allocated on a subsequent scheduling pass. A model without followers
        skips the middle level.
        """
        if not self.device_managers:
            return
        state = self._get_request_state(request_id)
        self._revive_pending_gpu_copies(request_id, state)
        assert self.gpu_pool is not None
        free_blocks = self.gpu_pool.get_num_free_blocks()
        if state.level == 1:
            # The pool still has room: keep every page pinned unless the
            # request holds more pages than admission reserved for it. A hot
            # region another path asked for still releases its class.
            window_class = (
                HISPARSE_FOLLOWER_CLASS if self.has_followers else HISPARSE_LEADER_CLASS
            )
            if (
                free_blocks >= self.read_from_host_watermark
                and not self._fills_admission_window(request_id, window_class)
            ):
                self._release_readable_classes(request_id, state)
                self._log_residency(state, request_id, free_blocks)
                return
            state.level = 2 if self.has_followers else 3
        if state.level == 2:
            if not self._can_read_from_host(request_id, HISPARSE_FOLLOWER_CLASS):
                self._require_hot(request_id, HISPARSE_FOLLOWER_CLASS)
                return
            self._release_host_synced_pages(request_id, state, HISPARSE_FOLLOWER_CLASS)
            # Leaders may hold pages past the admission window: that is the
            # memory this level trades for latency, bounded by the pool.
            if free_blocks >= self.leader_watermark:
                self._log_residency(state, request_id, free_blocks)
                return
            state.level = 3
        if not self._can_read_from_host(request_id, HISPARSE_LEADER_CLASS):
            self._require_hot(request_id, HISPARSE_LEADER_CLASS)
            return
        if not self.has_followers:
            self._release_host_synced_pages(request_id, state, HISPARSE_LEADER_CLASS)
        self._release_host_synced_pages(request_id, state, HISPARSE_FOLLOWER_CLASS)
        self._log_residency(state, request_id, free_blocks)

    def _log_eviction(self, request_id: str, state: _HiSparseRequestState) -> None:
        """Report, once a request leaves, how many of its pages the pool took
        back per residency class. One line per request; not on the hot path."""
        total = len(state.host_synced_pages)
        parts = []
        for residency_class in (HISPARSE_LEADER_CLASS, HISPARSE_FOLLOWER_CLASS):
            if not self.device_managers_by_class[residency_class]:
                continue
            evicted = len(state.class_pages(residency_class).evicted_pages)
            share = 100 * evicted / total if total else 0.0
            parts.append(f"{residency_class} {evicted}/{total} ({share:.0f}%)")
        logger.info(
            "HiSparse request %s: %d pages, evicted %s, level %d",
            request_id,
            total,
            ", ".join(parts),
            state.level,
        )

    def _log_residency(
        self, state: _HiSparseRequestState, request_id: str, free_blocks: int
    ) -> None:
        """Report a request's level and per-class page pin state when its
        level changes.

        Pinned pages hold their block; released pages are clean and unpinned
        but stay readable until the pool reuses them.
        """
        if state.level == state.logged_level:
            return
        state.logged_level = state.level
        classes = " ".join(
            f"{name} {len(pages.pinned_host_synced_pages)}"
            f"p/{len(pages.released_pages)}r/{len(pages.evicted_pages)}x"
            for name, pages in state.classes.items()
        )
        logger.info(
            "HiSparse residency of %s: level %d, %d pages (%s), pool free %d",
            request_id,
            state.level,
            len(state.host_synced_pages),
            classes,
            free_blocks,
        )

    # ------------------------------------------------------------------
    # Host publication and page transfers
    # ------------------------------------------------------------------

    def advance_scheduled(self, requests: Iterable[tuple[str, int]]) -> None:
        """Run the per-step residency work for each scheduled request.

        `requests` pairs a request id with the number of tokens computed
        once the step completes. Multi-module MTP may still rewrite the last
        `num_reprefillable_tokens`, so they are not written back yet.
        """
        if not self.device_managers:
            return
        self._release_leaders_on_demand()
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

    def record_pending_host_import(self, request_id: str, num_tokens: int) -> None:
        """Note a prefix an external load is populating in host pages."""
        for resident in self._on_device_requests.values():
            resident.discard(request_id)
        self._pending_import_tokens[request_id] = num_tokens
        if self._sized_import is not None and self._sized_import[0] == request_id:
            self._import_pages[request_id] = self._sized_import[1]
        self._sized_import = None

    def size_import(self, request_id: str, num_pages: int) -> None:
        """Note the full-sequence host pages of an import being admitted.

        The admission gate runs in the same `allocate_slots` call as the
        allocation, so the next `record_pending_host_import` is this
        request's if it is admitted; a size left by a rejected admission is
        discarded.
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
        # Imported pages are host-only for every class, as with a full
        # demotion.
        state.level = 3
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
        for class_pages in state.classes.values():
            class_pages.stale_pages.update(
                page_idx for page_idx in pages if page_idx < class_pages.synced_pages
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
                if host_block.is_null:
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

    def all_pages_on_device_by_class(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> dict[HiSparseResidencyClass, bool]:
        """Whether every scheduled request reads only device KV, per class. A
        class whose leader layers are fully on device can take the device-only
        attention path even while followers read from host."""
        result = {residency_class: True for residency_class in self._on_device_requests}
        if not self.device_managers:
            return {residency_class: False for residency_class in result}
        for request_id, num_computed_tokens, num_scheduled_tokens in requests:
            for residency_class, managers in self.device_managers_by_class.items():
                if not managers:
                    continue
                first = managers[0]
                num_pages = cdiv(
                    num_computed_tokens + num_scheduled_tokens, first.block_size
                )
                if len(first.req_to_blocks.get(request_id, ())) < num_pages:
                    result[residency_class] = False
                    continue
                resident = self._on_device_requests[residency_class]
                if request_id in resident:
                    continue
                if any(
                    block.is_null
                    for manager in managers
                    for block in manager.get_residency_row(request_id)
                ):
                    result[residency_class] = False
                    continue
                resident.add(request_id)
        return result

    def all_context_pages_on_device(
        self,
        requests: Iterable[tuple[str, int, int]],
    ) -> bool:
        """Return whether every scheduled request can read only resident KV
        in every class."""
        return all(self.all_pages_on_device_by_class(requests).values())

    def take_residency_updates(
        self, request_ids: Iterable[str]
    ) -> dict[str, HiSparseResidencyUpdate]:
        """Device block ids the worker lacks for the scheduled requests:
        stale pages plus pages appended since the last update, per class.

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
            appended = range(
                min(pages.synced_pages for pages in state.classes.values()), num_pages
            )
            stale = set().union(
                *(pages.stale_pages for pages in state.classes.values())
            )
            if not stale and appended.start >= num_pages:
                continue
            pages = sorted(stale | set(appended))
            block_ids: list[list[int]] = []
            for manager in self.device_managers:
                null_block_id = manager.block_pool.null_block.block_id
                block_ids.append(
                    [
                        null_block_id
                        if (block := manager.get_device_page(request_id, p)) is None
                        else block.block_id
                        for p in pages
                    ]
                )
            updates[request_id] = HiSparseResidencyUpdate(
                pages=pages,
                block_ids=tuple(block_ids),
            )
            for class_pages in state.classes.values():
                class_pages.stale_pages.clear()
                class_pages.synced_pages = num_pages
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
        return any(
            pending.host_block.ref_cnt == 1
            or (
                pending.page[0] in self.request_states
                and any(
                    self._can_read_from_host(pending.page[0], residency_class)
                    for residency_class in self.hot_managers_by_class
                )
            )
            for pending in self.pending_transfers.values()
        )

    def has_pending_work(self) -> bool:
        return bool(
            self.transfers_to_send
            or self.pending_transfers
            or self._retained_cow_copies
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
            if self.request_states.get(request_id) is pending.request_state:
                if not pending.is_restore:
                    pending.request_state.host_synced_pages.add(page_idx)
                completed_request_ids[request_id] = None
                if page_idx in pending.request_state.host_synced_pages:
                    for class_pages in pending.request_state.classes.values():
                        class_pages.pinned_host_synced_pages.add(page_idx)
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
            assert self.host_manager is not None
            self.host_manager.block_pool.free_blocks([pending.host_block])
        for request_id, pages in host_synced_runs:
            state = self.request_states[request_id]
            for residency_class in _RELEASE_ORDER:
                if residency_class == HISPARSE_LEADER_CLASS and self.has_followers:
                    # Released only as the pool needs them.
                    continue
                if self._can_read_from_host(request_id, residency_class):
                    self._release_pages(request_id, state, pages, residency_class)
        for request_id in completed_request_ids:
            state = self.request_states[request_id]
            while state.num_host_synced_prefix_pages in state.host_synced_pages:
                state.num_host_synced_prefix_pages += 1
            self._publish_if_host_synced(request_id)

    def _publish_finished_prefix(self, state: _HiSparseRequestState) -> None:
        publication = state.pending_publication
        if publication is None or state.in_flight_transfers:
            return
        blocks = publication.deferred_free_host_blocks
        if blocks is None:
            return
        assert self.host_manager is not None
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
        for requests in self._on_device_requests.values():
            requests.discard(request_id)
        self._pending_import_tokens.pop(request_id, None)
        self._import_pages.pop(request_id, None)
        self._set_import_reservation(request_id, 0)
        state = self.request_states.pop(request_id, None)
        if state is None:
            return
        self._log_eviction(request_id, state)
        publication = state.pending_publication
        if (
            publication is not None
            and publication.request.is_finished()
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
            for manager, row, row_dropped in zip(self.device_managers, rows, dropped):
                if page_idx >= len(row) or row[page_idx].is_null:
                    continue
                block = row[page_idx]
                pages = state.class_pages(self._manager_classes[id(manager)])
                if page_idx in pages.released_pages:
                    self._discard_gpu_copy_reader(
                        block.block_id, (request_id, page_idx, manager)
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
    import_step_tokens: int | None = None,
    num_reprefillable_tokens: int | None = None,
    leader_watermark_ratio: float = 0.5,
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
            assert import_step_tokens in (None, coordinator.import_step_tokens)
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
        import_step_tokens=import_step_tokens or 0,
        leader_watermark_ratio=leader_watermark_ratio,
    )
    if coordinator.host_manager is None:
        raise ValueError("No HiSparse cache group is configured.")
    kv_cache_manager.reclaim_blocks = coordinator.try_preallocate_hot
    return coordinator
