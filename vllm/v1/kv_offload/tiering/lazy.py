# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Manager-side state of lazy_store and lazy_load, for a small primary tier.

Owned by a TieringOffloadingManager and called under its lock: by the
scheduler hooks, and by the connector worker's pipeline thread (see
`offloading/lazy_pipeline.py`), which is why the scheduler and the worker must
share a process.
"""

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from vllm.v1.kv_offload.base import (
    LoadStoreSpec,
    LookupResult,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.manager import (
        RequestState,
        TieringOffloadingManager,
    )


class LazyStoreSpec(LoadStoreSpec):
    """A GPU->primary store whose primary chunks are taken when the copy runs."""

    def __init__(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        trigger: StoreTrigger,
        drain: bool,
    ):
        self.keys = tuple(keys)
        self.req_context = req_context
        self.trigger = trigger
        self.drain = drain


class LazyLoadSpec(LoadStoreSpec):
    """A load whose secondary-tier chunks the worker fetches in waves.

    chunk_ids[i] is the pinned primary chunk of keys[i], or -1 if the worker
    fetches it from secondary tier tier_idx[i].
    """

    def __init__(
        self,
        keys: Sequence[OffloadKey],
        chunk_ids: Sequence[int],
        tier_idx: Sequence[int],
        req_context: ReqContext,
    ):
        self.keys = tuple(keys)
        self.chunk_ids = list(chunk_ids)
        self.tier_idx = list(tier_idx)
        self.req_context = req_context


# The pipeline thread of the connector worker calls into this.
ACTIVE_STAGING: "LazyStaging | None" = None


class LazyStaging:
    def __init__(self, manager: "TieringOffloadingManager", store: bool, load: bool):
        self.store = store
        self.load = load
        self._m = manager
        # Keys of lazy stores not yet published, and the key tuples of their jobs.
        self._inflight: set[OffloadKey] = set()
        self._parents: set[tuple[OffloadKey, ...]] = set()
        # Keys being fetched, the pinned chunk of each fetched key, and failures.
        self._want: set[OffloadKey] = set()
        self._ready: dict[OffloadKey, int] = {}
        self._failed: set[OffloadKey] = set()
        # Per request, the keys its lazy load fetches and unpins itself.
        self._fetched: dict[str, set[OffloadKey]] = {}
        global ACTIVE_STAGING
        ACTIVE_STAGING = self

    @property
    def lock(self):
        return self._m.lock

    # -- scheduler side --

    def prepare_store(
        self, keys: Collection[OffloadKey], ctx: ReqContext, trigger, drain: bool
    ) -> PrepareStoreOutput:
        """Offer the keys without taking primary chunks: the worker does that."""
        primary = self._m.primary_tier
        new = [
            k
            for k in dict.fromkeys(keys)
            if k not in self._inflight and primary.lookup(k, ctx) is LookupResult.MISS
        ]
        if new:
            self._inflight.update(new)
            self._parents.add(tuple(new))
        spec = (
            LazyStoreSpec(new, ctx, trigger, drain)
            if new
            else primary._get_load_store_spec([], [])
        )
        return PrepareStoreOutput(keys_to_store=new, store_spec=spec, evicted_keys=[])

    def end_store(self, keys: Collection[OffloadKey]) -> bool:
        """Whether this ends a lazy store job, whose chunks were published piece
        by piece (complete_sub)."""
        parent = tuple(keys)
        if parent not in self._parents:
            return False
        self._parents.discard(parent)
        self._inflight.difference_update(parent)
        return True

    def commit(
        self, state: "RequestState", to_promote: list[tuple[int, OffloadKey]]
    ) -> None:
        """Record the plan's secondary-only keys for the worker to fetch."""
        tiers = self._m.secondary_tiers
        for tier_idx, key in to_promote:
            state.lazy_hits[key] = tier_idx
            state.plan_sources[key] = tiers[tier_idx].cache_hit_source

    def prepare_load(
        self, state: "RequestState", keys: Collection[OffloadKey], ctx: ReqContext
    ) -> LazyLoadSpec | None:
        """The load spec when some of `keys` are to be fetched, else None."""
        primary = self._m.primary_tier
        keys = list(keys)
        wanted = set(keys)
        fetch = {
            k: t
            for k, t in state.lazy_hits.items()
            if k in wanted and primary.lookup(k, ctx) is not LookupResult.HIT
        }
        if not fetch:
            return None
        have = [k for k in keys if k not in fetch]
        chunk_of = (
            dict(zip(have, primary.prepare_load(have, ctx).chunk_ids.tolist()))
            if have
            else {}
        )
        self._fetched[ctx.req_id] = set(fetch)
        return LazyLoadSpec(
            keys,
            [chunk_of.get(k, -1) for k in keys],
            [fetch.get(k, -1) for k in keys],
            ctx,
        )

    def unfetched(self, req_id: str, keys: Collection[OffloadKey]) -> list[OffloadKey]:
        """The keys of a finished load that the worker did not unpin itself."""
        fetched = self._fetched.pop(req_id, ())
        return [k for k in keys if k not in fetched]

    def on_fetched(
        self,
        succeeded: Collection[OffloadKey],
        failed: Collection[OffloadKey],
        ctx: ReqContext,
    ) -> None:
        """A promotion finished: pin what the worker fetched, note what failed."""
        for key in succeeded:
            if key in self._want:
                self._want.discard(key)
                self._ready[key] = self._pin(key, ctx)
        for key in failed:
            if key in self._want:
                self._want.discard(key)
                self._failed.add(key)

    def _pin(self, key: OffloadKey, ctx: ReqContext) -> int:
        spec = self._m.primary_tier.prepare_read([key], ctx)
        assert isinstance(spec, CPULoadStoreSpec)
        return int(spec.chunk_ids[0])

    # -- the connector worker's pipeline thread --

    def allocate(
        self, spec: LazyStoreSpec, keys: Sequence[OffloadKey]
    ) -> PrepareStoreOutput | None:
        """Take primary chunks for the leading keys that fit; None if none do."""
        return self._m.primary_tier._prepare_store(
            list(keys),
            spec.req_context,
            allow_partial=True,
            record_stored=True,
            drain=spec.drain,
        )

    def drop(self, keys: Sequence[OffloadKey]) -> None:
        """Give up storing `keys`; the request may offer them again."""
        self._inflight.difference_update(keys)

    def complete_sub(
        self,
        spec: LazyStoreSpec,
        keys: Sequence[OffloadKey],
        success: bool,
        fatal: bool = False,
    ) -> None:
        """The copy of some of the spec's keys finished."""
        self._inflight.difference_update(keys)
        if fatal:
            # A late write may still reach the chunks: hold them.
            self._m.primary_tier.quarantine_store(keys)
        else:
            self._m._publish_and_cascade(keys, spec.req_context, spec.trigger, success)

    def start(self, key: OffloadKey, tier_idx: int, ctx: ReqContext) -> str:
        """Start fetching `key` into a primary chunk.

        Returns "ready" (resident and pinned), "started", "wait" (being fetched
        elsewhere) or "full" (no primary chunk).
        """
        if key in self._want or key in self._m._inflight_promotion_keys:
            return "wait"
        hit = self._m.primary_tier.lookup(key, ctx)
        if hit is LookupResult.HIT:
            self._ready[key] = self._pin(key, ctx)
            return "ready"
        if hit is LookupResult.HIT_PENDING:
            return "wait"
        if not self._m._start_fetch(tier_idx, key, ctx):
            return "full"
        self._want.add(key)
        return "started"

    def take(self, key: OffloadKey) -> tuple[str, int]:
        """A started fetch: ("ready", chunk id), ("failed", -1) or ("pending", -1)."""
        if key in self._failed:
            self._failed.discard(key)
            return "failed", -1
        chunk_id = self._ready.pop(key, None)
        return ("ready", chunk_id) if chunk_id is not None else ("pending", -1)

    def release(self, keys: Sequence[OffloadKey], ctx: ReqContext) -> None:
        """Unpin chunks the worker is done with."""
        self._m.primary_tier.complete_load(list(keys), ctx)
