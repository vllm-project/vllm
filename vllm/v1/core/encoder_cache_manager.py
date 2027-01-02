# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from collections.abc import Callable, Collection, Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_events import (
    AllECCleared,
    ECCacheEvent,
    ECRemoved,
    ECStored,
)
from vllm.distributed.kv_events import MEDIUM_GPU
from vllm.logger import init_logger
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.config import SchedulerConfig

logger = init_logger(__name__)


@dataclass(eq=False)
class _EncoderLoadReservation:
    request: Request
    inputs: dict[str, int]
    remaining: set[str]
    active: bool = True


class EncoderCacheManager:
    """Manages caching of encoder outputs for multimodal models in vLLM V1.

    The EncoderCacheManager handles the lifecycle of multimodal encoder outputs
    (such as vision embeddings from images) during request processing. It
    provides memory-aware caching to avoid recomputing encoder outputs when the
    same multimodal inputs appear in different stages of request processing.

    This manager is particularly important for:
    - Vision-language models (e.g., LLaVA) where image encoder outputs are
      cached
    - Any multimodal model where encoder computation is expensive and
      cacheable

    The cache operates at the granularity of individual multimodal input items
    within requests, allowing for fine-grained memory management and enabling
    chunked processing of multimodal inputs.

    Cache is enabled to share embeddings of same multimodal data
    item (identified by their hash value) between different requests,
    and eviction takes place at allocation time when there's no free
    space for new embeddings.
    Oldest cached embeddings with no request referenced will be first evicted.

    NOTE: The EncoderCacheManager operates on the level of multimodal embeddings
    instead of encoder tokens (i.e. all tokens that represent the multimodal data
    in the input sequence). This means all break/text tokens in-between multimodal
    embeddings are not considered with respect to the cache size and the number
    of free slots.

    Args:
        cache_size: Limit the size of the cache, measured by the number of
                    encoder embeddings from the input sequence.

    Attributes:
        cache_size: Total cache capacity in encoder embeddings.
        num_free_slots: Current available cache capacity in encoder embeddings.
        num_freeable_slots: Capacity that can be immediately reclaimed by
            evicting entries with zero references (in encoder embeddings).
        cached: Mapping from mm_hash to a set of request IDs that currently
            reference the cached entry. If the set is empty, the entry exists
            but is not referenced by any request and is eligible for
            reclamation.
        num_embeds_by_hash: Mapping from mm_hash to the number of encoder
            embeddings stored for that cache entry.
        freeable: List of tuples (mm_hash, num_encoder_embeds) representing entries
            whose no current running request is needed and that can be freed to
            make space when needed.
        freed: List of mm_hash strings that were actually evicted since the
            last call to get_freed_mm_hashes(). This list is cleared on return.
        events: Encoder cache events collected since the last call to
            take_events(). Empty unless EC cache events are enabled.

    """

    @classmethod
    def create_manager(
        cls, *, cache_size: int, vllm_config: "VllmConfig"
    ) -> "EncoderCacheManager":
        # Custom managers may only accept `cache_size`, so the event flag is set
        # after construction instead of being passed to the constructor.
        manager = cls(cache_size=cache_size)
        ec_events_config = vllm_config.ec_events_config
        manager.enable_events = (
            ec_events_config is not None and ec_events_config.enable_ec_cache_events
        )
        return manager

    def __init__(self, cache_size: int, enable_events: bool = False):
        self.cache_size = cache_size
        self.num_free_slots = cache_size
        self.num_freeable_slots = cache_size
        self.enable_events = enable_events

        # mm_hash of mm_data => ids of requests that reference the mm_data
        self.cached: dict[str, set[str]] = {}
        # mm_hash of mm_data => number of cached encoder embeddings
        self.num_embeds_by_hash: dict[str, int] = {}
        self._pending: set[str] = set()
        self._load_holds: dict[str, int] = {}
        self._load_requests: dict[str, list[_EncoderLoadReservation]] = {}
        # request_id => set of input_ids cached for that request
        self.request_cached_ids: dict[str, set[int]] = {}
        # request_id => mm_hash => number of that request's cached input_ids
        # with the mm_hash
        self.request_hash_refs: dict[str, dict[str, int]] = {}

        # mm_hash of mm_data => num_encoder_embeds of the mm_data
        self.freeable: OrderedDict[str, int] = OrderedDict()
        self.freed: list[str] = []
        self.events: list[ECCacheEvent] = []

    def _record_event(self, event: ECCacheEvent) -> None:
        if self.enable_events:
            self.events.append(event)

    def _has_other_references(self, request: Request, mm_hash: str) -> bool:
        return bool(self._load_holds.get(mm_hash)) or any(
            req_id != request.request_id for req_id in self.cached[mm_hash]
        )

    def try_rollback_allocations(
        self, request: Request, input_ids: list[int], *, invalidate: bool = True
    ) -> bool:
        """Undo unexecuted allocations if no other request depends on them."""
        cancelled = dict.fromkeys(request.mm_features[i].identifier for i in input_ids)
        if any(self._has_other_references(request, mm_hash) for mm_hash in cancelled):
            return False

        for input_id in list(self.get_cached_input_ids(request)):
            if request.mm_features[input_id].identifier in cancelled:
                self.free_encoder_input(request, input_id)
        for mm_hash in cancelled:
            self.num_free_slots += self.freeable.pop(mm_hash)
            del self.cached[mm_hash]
            del self.num_embeds_by_hash[mm_hash]
            self._pending.discard(mm_hash)
            # Also invalidate any connector state created by the allocation.
            if invalidate and mm_hash not in self.freed:
                self.freed.append(mm_hash)

        self._discard_events(ECStored, cancelled.keys())
        return True

    def rollback_pending_loads(
        self, request: Request, cancel_pending_load: Callable[[str], bool]
    ) -> None:
        """Cancel this step's connector loads that have no surviving references."""
        cancelled = []
        for input_id in self.get_cached_input_ids(request):
            mm_hash = request.mm_features[input_id].identifier
            if not self._has_other_references(request, mm_hash) and cancel_pending_load(
                mm_hash
            ):
                cancelled.append(input_id)
        if cancelled:
            rolled_back = self.try_rollback_allocations(
                request, cancelled, invalidate=False
            )
            assert rolled_back

    def _discard_events(
        self, event_type: type[ECStored] | type[ECRemoved], hashes: Collection[str]
    ) -> None:
        if self.enable_events:
            self.events = [
                event
                for event in self.events
                if not (
                    isinstance(event, event_type)
                    and event.medium == MEDIUM_GPU
                    and len(event.mm_hashes) == 1
                    and event.mm_hashes[0] in hashes
                )
            ]

    def take_events(self) -> list[ECCacheEvent]:
        """Take the encoder cache events collected since the last call.

        Returns:
            A list of encoder cache events.

        """
        events = self.events
        self.events = []
        return events

    def reset(self) -> None:
        """Reset the encoder cache to its initial state.

        This clears all cached encoder outputs and resets capacity tracking.
        Called when model weights are updated to invalidate stale embeddings.
        """
        self.cached.clear()
        self.num_embeds_by_hash.clear()
        self._pending.clear()
        self._load_holds.clear()
        self._load_requests.clear()
        self.request_cached_ids.clear()
        self.request_hash_refs.clear()
        self.freeable.clear()
        self.freed.clear()
        self.events.clear()
        self.num_free_slots = self.cache_size
        self.num_freeable_slots = self.cache_size
        self._record_event(AllECCleared())

    def check_and_update_cache(self, request: Request, input_id: int) -> bool:
        """Check if encoder output for a specific multimodal input is cached.

        If the encoder output is cached, update `cached` to add the request id
        to the set of request ids that reference the cached encoder output.
        If the encoder output was previously not referenced by any request,
        update `freeable` and `num_freeable_slots` accordingly.

        Args:
            request: The request containing the multimodal input
            input_id: Index of the multimodal input within the request

        Returns:
            True if the encoder output for this input is already cached

        """
        mm_hash = request.mm_features[input_id].identifier
        # Not cached at all
        if mm_hash not in self.cached or mm_hash in self._pending:
            return False

        # Cached but currently not referenced by any request
        if not self.cached[mm_hash] and mm_hash not in self._load_holds:
            num_encoder_embeds = self.freeable.pop(mm_hash)
            self.num_freeable_slots -= num_encoder_embeds

        self.cached[mm_hash].add(request.request_id)
        self._add_cached_input_id(request.request_id, input_id, mm_hash)
        return True

    def get_cached_num_encoder_embeds(
        self, request: Request, input_id: int, *, include_pending: bool = False
    ) -> int | None:
        """Return a cached input's count, optionally including pending reservations."""
        mm_hash = request.mm_features[input_id].identifier
        if not include_pending and mm_hash in self._pending:
            return None
        return self.num_embeds_by_hash.get(mm_hash)

    def can_allocate(
        self,
        request: Request,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
        *,
        pending_evictions: list[tuple[str, int]] | None = None,
    ) -> bool:
        """Check if there's sufficient cache space for a multimodal input.
        If there is, return True and update EncoderCacheManager state.

        If there is not enough free space in `num_free_slots` but there is
        enough reclaimable space in `num_freeable_slots`, entries will be
        evicted from `freeable` until enough space is available, and then
        this method returns True.
        Older entries are evicted first.

        Returns False only if the requested number of tokens exceeds both
        the free and reclaimable capacities combined.

        Args:
            request: The request containing the multimodal input.
            input_id: Index of the multimodal input within the request.
            encoder_compute_budget: Number of encoder embeddings allowed to be
                computed when this method is invoked.
            num_embeds_to_schedule: Number of encoder embeddings already scheduled to be
                allocated with cache space when this method is invoked.
            pending_evictions: If provided by `plan_evictions`, stage evictions
                without reporting them to the runner.

        Returns:
            True if there's enough capacity to hold the encoder output for this
            input (possibly after reclaiming `freeable` entries); otherwise
            False.

        Note: This method does not allocate physical memory for the encoder
        output but only the state of EncoderCacheManager.

        """
        if request.mm_features[input_id].identifier in self._pending:
            return False
        num_embeds = request.get_num_encoder_embeds(input_id)

        # Not enough compute budget
        if num_embeds > encoder_compute_budget:
            return False

        num_embeds += num_embeds_to_schedule

        # Enough free slots
        if num_embeds <= self.num_free_slots:
            return True

        # Not enough reclaimable slots
        if num_embeds > self.num_freeable_slots:
            return False

        while num_embeds > self.num_free_slots:
            mm_hash = next(iter(self.freeable))
            num_free_embeds = self._evict(mm_hash, report=pending_evictions is None)
            if pending_evictions is not None:
                pending_evictions.append((mm_hash, num_free_embeds))
        return True

    def _evict(self, mm_hash: str, *, report: bool) -> int:
        num_embeds = self.freeable.pop(mm_hash)
        del self.cached[mm_hash]
        del self.num_embeds_by_hash[mm_hash]
        self._pending.discard(mm_hash)
        self.num_free_slots += num_embeds
        if report:
            self.freed.append(mm_hash)
            self._record_event(ECRemoved([mm_hash], MEDIUM_GPU))
        return num_embeds

    def evict_unreferenced(self, mm_hashes: Iterable[str]) -> None:
        for mm_hash in mm_hashes:
            if mm_hash in self.freeable:
                self._evict(mm_hash, report=True)

    @contextmanager
    def plan_evictions(self) -> Generator[list[tuple[str, int]]]:
        """Temporarily hide eviction candidates during encoder input planning."""
        evictions: list[tuple[str, int]] = []
        try:
            yield evictions
        finally:
            # Put the speculative victims back at the head in FIFO order.
            for mm_hash, num_embeds in reversed(evictions):
                self._restore_evicted_entry(mm_hash, num_embeds)

    def _restore_evicted_entry(self, mm_hash: str, num_embeds: int) -> None:
        self.freeable[mm_hash] = num_embeds
        self.freeable.move_to_end(mm_hash, last=False)
        self.cached[mm_hash] = set()
        self.num_embeds_by_hash[mm_hash] = num_embeds
        self.num_free_slots -= num_embeds

    def commit_evictions(self, evictions: list[tuple[str, int]]) -> None:
        """Evict the planned entries when the encoder allocations are committed."""
        for mm_hash, _ in evictions:
            self._evict(mm_hash, report=True)

    def restore_unused_evictions(self, evictions: dict[str, int]) -> None:
        """Restore victims of rolled-back allocations if the final batch has room."""
        if not evictions:
            return
        restored: set[str] = set()
        for mm_hash in reversed(self.freed):
            num_embeds = evictions.get(mm_hash)
            if (
                num_embeds is not None
                and mm_hash not in self.cached
                and num_embeds <= self.num_free_slots
            ):
                self._restore_evicted_entry(mm_hash, num_embeds)
                restored.add(mm_hash)
        if restored:
            self.freed = [mm_hash for mm_hash in self.freed if mm_hash not in restored]
            self._discard_events(ECRemoved, restored)

    def allocate(self, request: Request, input_id: int) -> None:
        """Allocate cache space for a multimodal input's encoder output.

        This reserves cache space for storing the encoder output of the
        specified multimodal input. The actual encoder output storage happens in
        the model runner; this method updates the manager's bookkeeping.

        Note:
            This method assumes can_allocate() returned True for the same input.

        """
        self.reserve(request, input_id)
        self.cache_output(request, input_id)

    def reserve_loads(
        self, request: Request, input_ids: list[int]
    ) -> dict[str, Callable[[bool], None]] | None:
        """Pin selected load targets until every sibling transfer has settled.

        Return one completion callback per identifier. A callback receives True
        only after the worker's GPU output is ready; False permits local fallback.
        Request cancellation releases user references, but not in-flight I/O holds.
        """
        inputs = {request.mm_features[i].identifier: i for i in input_ids}
        if not inputs:
            return {}
        sizes = {key: request.get_num_encoder_embeds(i) for key, i in inputs.items()}
        if any(
            key in self.num_embeds_by_hash and self.num_embeds_by_hash[key] != size
            for key, size in sizes.items()
        ):
            return None
        required = sum(size for key, size in sizes.items() if key not in self.cached)
        if required + sum(self.freeable.get(key, 0) for key in inputs) > (
            self.num_freeable_slots
        ):
            return None
        for key in inputs:
            if key in self.freeable:
                self.num_freeable_slots -= self.freeable.pop(key)
            self._load_holds[key] = self._load_holds.get(key, 0) + 1
        for key, i in inputs.items():
            if key not in self.cached:
                available = self.can_allocate(request, i, sizes[key], 0)
                assert available
                self.cached[key] = set()
                self.num_embeds_by_hash[key] = sizes[key]
                self.num_free_slots -= sizes[key]
                self.num_freeable_slots -= sizes[key]
                self._pending.add(key)
        reservation = _EncoderLoadReservation(request, inputs, set(inputs))
        self._load_requests.setdefault(request.request_id, []).append(reservation)
        return {key: partial(self._complete_load, reservation, key) for key in inputs}

    def _complete_load(
        self, reservation: _EncoderLoadReservation, key: str, success: bool
    ) -> None:
        request = reservation.request
        reservations = self._load_requests.get(request.request_id, [])
        if reservation not in reservations:
            return
        reservation.remaining.remove(key)
        if success:
            if key in self._pending:
                self._pending.remove(key)
                self._record_event(ECStored([key], MEDIUM_GPU))
            if reservation.active and not request.is_finished():
                self.check_and_update_cache(request, reservation.inputs[key])
        if reservation.remaining:
            return
        reservations.remove(reservation)
        if not reservations:
            del self._load_requests[request.request_id]
        for key in reservation.inputs:
            self._load_holds[key] -= 1
            if self._load_holds[key]:
                continue
            del self._load_holds[key]
            if self.cached[key]:
                continue
            size = self.num_embeds_by_hash[key]
            self.num_freeable_slots += size
            if key in self._pending:
                self._pending.remove(key)
                del self.cached[key]
                del self.num_embeds_by_hash[key]
                self.num_free_slots += size
            else:
                self.freeable[key] = size

    def reserve(self, request: Request, input_id: int) -> None:
        """Reserve capacity and a reference without exposing a cache hit or event.

        The caller must pass `can_allocate` first and retain its reference until
        `cache_output` or `try_rollback_allocations` completes the reservation.
        """
        mm_hash = request.mm_features[input_id].identifier
        assert mm_hash not in self._pending
        request_id = request.request_id
        if mm_hash not in self.cached:
            self.cached[mm_hash] = set()

        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        cached_num_encoder_embeds = self.num_embeds_by_hash.setdefault(
            mm_hash, num_encoder_embeds
        )
        # _try_schedule_encoder_inputs rejects local-hit and same-step
        # identifier/count mismatches before allocation.
        assert cached_num_encoder_embeds == num_encoder_embeds

        # NOTE: Encoder cache should always have enough space for encoder inputs
        # that are scheduled since eviction takes place at can_allocate().
        assert self.num_free_slots >= num_encoder_embeds
        assert self.num_freeable_slots >= num_encoder_embeds

        self.cached[mm_hash].add(request_id)
        self._add_cached_input_id(request_id, input_id, mm_hash)
        self.num_free_slots -= num_encoder_embeds
        self.num_freeable_slots -= num_encoder_embeds
        self._pending.add(mm_hash)

    def cache_output(self, request: Request, input_id: int) -> None:
        """Make a reserved output reusable and record its Stored event once."""
        mm_hash = request.mm_features[input_id].identifier
        if mm_hash not in self._pending:
            return
        assert input_id in self.get_cached_input_ids(request)
        self._pending.remove(mm_hash)
        self._record_event(ECStored([mm_hash], MEDIUM_GPU))

    def _add_cached_input_id(
        self, request_id: str, input_id: int, mm_hash: str
    ) -> None:
        cached_ids = self.request_cached_ids.setdefault(request_id, set())
        if input_id in cached_ids:
            return
        cached_ids.add(input_id)
        hash_refs = self.request_hash_refs.setdefault(request_id, {})
        hash_refs[mm_hash] = hash_refs.get(mm_hash, 0) + 1

    def get_cached_input_ids(self, request: Request) -> set[int]:
        """Get all cached multimodal input IDs for a request."""
        return self.request_cached_ids.get(request.request_id, set())

    def free_encoder_input(self, request: Request, input_id: int) -> None:
        """Free the request's reference to the encoder input (`mm_data`).

        When the reference set for the corresponding `mm_hash` becomes empty,
        the entry is appended to `freeable` and `num_freeable_slots` is
        increased by the number of encoder embeddings for that input.

        The entry is NOT physically freed until capacity is needed (e.g., by
        `can_allocate`).
        """
        req_id = request.request_id
        mm_hash = request.mm_features[input_id].identifier
        # Always clean up request_cached_ids, even if the mm_hash was
        # already evicted from cache (e.g. by can_allocate).
        cached_ids = self.request_cached_ids.get(req_id)
        if cached_ids is not None and input_id in cached_ids:
            cached_ids.remove(input_id)
            hash_refs = self.request_hash_refs[req_id]
            hash_refs[mm_hash] -= 1
            if not hash_refs[mm_hash]:
                del hash_refs[mm_hash]
            if not cached_ids:
                del self.request_cached_ids[req_id]
                del self.request_hash_refs[req_id]
        # The mm_hash not in cache or the req_id set is empty
        if not self.cached.get(mm_hash, None):
            return
        # `cached` counts referencing requests, not positions, so one request
        # that repeats an item (an image carried across conversation turns) has
        # a single reference covering every occurrence. Hold it until the last
        # occurrence is freed: dropping it at the first makes the entry
        # evictable while the request still needs it, and the encoder then
        # recomputes an item it already has.
        if mm_hash in self.request_hash_refs.get(req_id, ()):
            return
        self.cached[mm_hash].discard(req_id)
        if not self.cached[mm_hash] and mm_hash not in self._load_holds:
            num_encoder_embeds = self.num_embeds_by_hash[mm_hash]
            self.freeable[mm_hash] = num_encoder_embeds
            self.num_freeable_slots += num_encoder_embeds

    def free(self, request: Request) -> None:
        """Free all encoder input cache reference held by *request*.

        For each cached input ID, `free_encoder_input` is invoked.
        The data stays in memory until eviction is triggered by a future
        attempt allocation called by 'can_allocate'.

        Typically called when a request is finished, cancelled, or aborted.
        """
        for reservation in self._load_requests.get(request.request_id, ()):
            reservation.active = False
        for input_id in list(self.get_cached_input_ids(request)):
            self.free_encoder_input(request, input_id)

    def get_freed_mm_hashes(self) -> list[str]:
        """Get and clear the list of recently freed encoder cache entries.

        Returns:
            List of mm_hash strings that were actually evicted since the last
            call to be used by the scheduler to notify workers about which
            encoder outputs can be removed from their caches. The internal
            list is cleared after this call.

        """
        # An entry evicted early in the scheduling pass can be allocated again
        # later in the same pass. Keep its worker-side tensor in that case.
        freed = [mm_hash for mm_hash in self.freed if mm_hash not in self.cached]
        if self.enable_events and len(freed) != len(self.freed):
            retained = {(mm_hash,) for mm_hash in self.freed if mm_hash in self.cached}
            self.events = [
                event
                for event in self.events
                if not (
                    isinstance(event, ECRemoved)
                    and event.medium == MEDIUM_GPU
                    and tuple(event.mm_hashes) in retained
                )
            ]
        self.freed = []
        return freed


class SingleUseEncoderCacheManager(EncoderCacheManager):
    """An `EncoderCacheManager` that retains no unreferenced entry.

    For models whose requests never read an encoder output after the step
    that schedules it. An entry is evicted as soon as no request references
    it, instead of staying in `freeable` until `can_allocate` needs its
    slots, so the manager and the worker hold only the entries of the inputs
    scheduled since the last scheduler output. `freeable` stays empty, so
    `can_allocate` never evicts.
    """

    def free_encoder_input(self, request: Request, input_id: int) -> None:
        super().free_encoder_input(request, input_id)
        mm_hash = request.mm_features[input_id].identifier
        if mm_hash in self.freeable:
            # The last reference is gone: evict the entry and report it.
            self._evict(mm_hash, report=True)

    def try_rollback_allocations(
        self, request: Request, input_ids: list[int], *, invalidate: bool = True
    ) -> bool:
        # A release evicts at once, so no allocation stays to roll back. The
        # callers, preemption and encoder connector loads, never run for the
        # models that use this manager.
        raise NotImplementedError(
            "SingleUseEncoderCacheManager does not roll back allocations"
        )

    def get_freed_mm_hashes(self) -> list[str]:
        # No entry outlives its last reference, so an identifier that is
        # allocated again is encoded again. Report every eviction: the worker
        # drops the old tensor before it encodes the new one.
        freed, self.freed = self.freed, []
        return freed


def compute_mm_encoder_budget(
    scheduler_config: "SchedulerConfig",
    mm_max_toks_per_item: Mapping[str, int],
) -> tuple[int, int]:
    """Compute the encoder cache budget based on the model and scheduler
    configurations for a multimodal model.

    Args:
        scheduler_config: Scheduler configuration.
        mm_max_toks_per_item: The maximum number of tokens per item for each
            non-text modality.

    Returns:
        - Compute budget for encoder execution, measured in number of tokens
            from the input sequence.
        - Space budget for encoder cache size, measured in number of tokens
            from the input sequence.

    """
    if not mm_max_toks_per_item:
        logger.warning(
            "All non-text modalities supported by the model have been "
            "explicitly disabled via limit_mm_per_prompt. Encoder cache will "
            "not be initialized."
        )
        return 0, 0

    max_tokens_per_mm_item = max(mm_max_toks_per_item.values())

    if (
        scheduler_config.disable_chunked_mm_input
        and max_tokens_per_mm_item > scheduler_config.max_num_batched_tokens
    ):
        raise ValueError(
            "Chunked MM input disabled but max_tokens_per_mm_item "
            f"({max_tokens_per_mm_item}) is larger than max_num_batched_tokens"
            f" ({scheduler_config.max_num_batched_tokens}). Please increase "
            "max_num_batched_tokens."
        )

    encoder_compute_budget = max(
        scheduler_config.max_num_encoder_input_tokens, max_tokens_per_mm_item
    )
    # None when a config was built without `__post_init__` resolution.
    requested_cache_size = (
        scheduler_config.encoder_cache_size or scheduler_config.max_num_batched_tokens
    )
    encoder_cache_size = max(requested_cache_size, max_tokens_per_mm_item)
    if encoder_cache_size > requested_cache_size:
        logger.warning(
            "Raising encoder_cache_size from %d to %d tokens so one %s item fits.",
            requested_cache_size,
            encoder_cache_size,
            max(mm_max_toks_per_item, key=lambda m: mm_max_toks_per_item[m]),
        )

    return encoder_compute_budget, encoder_cache_size


# NOTE (NickLucche): Temporary implementation for encoder-decoder models that only
# use the manager for scheduling purposes. Encoder-decoder models will eventually
# utilize the cache and this class will fold into EncoderCacheManager, as
# differences with MM models shrink.
class EncoderDecoderCacheManager(EncoderCacheManager):
    def __init__(self, cache_size: int, enable_events: bool = False):
        self.cache_size = cache_size
        self.num_free_slots = cache_size
        self.enable_events = enable_events
        self.events: list[ECCacheEvent] = []
        self.freeable: OrderedDict[str, int] = OrderedDict()
        self.allocated: list[str] = []
        self.to_free: list[str] = []

    def reset(self) -> None:
        """Reset the encoder cache to its initial state."""
        self.num_free_slots = self.cache_size
        self.allocated.clear()
        self.to_free.clear()

    def check_and_update_cache(self, request: Request, input_id: int) -> bool:
        return False

    def can_allocate(
        self,
        request: Request,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
        *,
        pending_evictions: list[tuple[str, int]] | None = None,
    ) -> bool:
        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        # Not enough compute budget
        if num_encoder_embeds > encoder_compute_budget:
            return False

        num_encoder_embeds += num_embeds_to_schedule
        # Enough free slots
        return num_encoder_embeds <= self.num_free_slots

    def allocate(self, request: Request, input_id: int) -> None:
        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        self.num_free_slots -= num_encoder_embeds

        mm_hash = request.mm_features[input_id].identifier
        self.allocated.append(mm_hash)

    def free(self, request: Request) -> None:
        for input_id in range(len(request.mm_features)):
            self.free_encoder_input(request, input_id)

    def get_cached_input_ids(self, request: Request) -> set[int]:
        return set(range(len(request.mm_features)))

    def get_freed_mm_hashes(self) -> list[str]:
        # As encoder cache is not used for enc-dec models, we can free the entries here
        # The actual free happens in the runner, *before* the model is executed.
        # Therefore, `freeable` acts as a buffer to free the entries only after the
        # model is executed, mimicking the state transition of `EncoderCacheManager`.
        to_free = self.to_free
        self.to_free = self.allocated
        self.allocated = []
        return to_free

    def free_encoder_input(self, request: Request, input_id: int) -> None:
        num_encoder_embeds = request.get_num_encoder_embeds(input_id)
        self.num_free_slots += num_encoder_embeds
