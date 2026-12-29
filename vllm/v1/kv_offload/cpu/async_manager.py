# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial

from typing_extensions import override

from vllm.v1.kv_offload.base import (
    CommittedHits,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.hints import parse_cpu_actions
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import ManagerProcessClient
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource

# RETRY takes no slot, so the scheduler could otherwise look up its whole queue in
# one step. Those answers would also be old by the time the requests start. The
# limit is in keys, so many short prompts can still start together.
_MAX_NEW_KEYS_PER_STEP = 4096
# A request recomputes its prompt after this many failed commits in a row.
_MAX_COMMIT_ATTEMPTS = 8


@dataclass
class _RequestLookups:
    """A waiting request may ask about different slices of the same keys."""

    results: dict[OffloadKey, LookupResult] = field(default_factory=dict)
    # Keys that the child was asked about.
    pending: set[OffloadKey] = field(default_factory=set)
    # Keys whose latest answer was not returned yet, so they need no refresh.
    fresh: set[OffloadKey] = field(default_factory=set)
    num_committed_keys: int = 0
    attempts_left: int = _MAX_COMMIT_ATTEMPTS

    @property
    def skip_load(self) -> bool:
        return self.attempts_left == 0

    def complete(
        self, keys: list[OffloadKey], call: Future[Sequence[LookupResult]]
    ) -> None:
        self.pending.difference_update(keys)
        if call.exception() is None:
            self.results.update(zip(keys, call.result()))
            self.fresh.update(keys)


@dataclass
class _Commit:
    """One request's commit in the child, which holds its pins."""

    keys: tuple[OffloadKey, ...]
    hits: Future[CommittedHits | None]
    # Answered after `hits`.
    load_spec: Future[CPULoadStoreSpec | None]
    # Whether the caller was told that it can load.
    is_offered: bool = False
    # An invalidation may have overtaken this answer before admission.
    needs_recheck: bool = False
    rechecking: bool = False


class AsyncCPUOffloadingManager(OffloadingManager):
    """A CPUOffloadingManager in a child process, called without waiting for it.

    Until the first reply for a key, lookup() returns RETRY for that key.
    While a commit is pending, commit_hits() returns hits that are not readable
    yet. Polling at step boundaries normally takes in the answers. A full queue
    can also make progress during a submission.

    The scheduler may not ask for a waiting request on every step. Its answers are
    kept until it starts, or others that need none would always go first. Its pins
    are kept until it was offered the hits and then does not ask on a step.

    Stores are not supported.
    """

    def __init__(self, client: ManagerProcessClient):
        self._client = client
        self._lookups: defaultdict[str, _RequestLookups] = defaultdict(_RequestLookups)
        # A request's first lookup can span several calls in one step.
        self._new_lookup_req_ids: set[str] = set()
        # Keys that requests looked up in their first step, since the last
        # on_schedule_end().
        self._num_new_keys = 0
        self._commits: dict[str, _Commit] = {}
        # Requests that committed since the last on_schedule_end().
        self._committing_req_ids: set[str] = set()
        # Answers to on_step_end() that were not returned yet, oldest first.
        self._step_results: deque[Future[StepResult]] = deque()
        # Whether the child was sent a call that may change what the hook does or
        # reports. An idle engine sends nothing, so it can stop stepping. A CPU
        # manager reads only the live plans at a schedule end, so a skipped one
        # loses nothing.
        self._needs_schedule_end = False
        self._needs_step_end = False

    def _mark_changed(self) -> None:
        self._needs_schedule_end = self._needs_step_end = True

    def _check_invalidation(self, req_context: ReqContext, *, finished: bool) -> None:
        if not self._commits or req_context.kv_hints is None:
            return
        actions = parse_cpu_actions(req_context.kv_hints, req_context.session_id)
        invalidates = (
            actions.invalidate_request if finished else bool(actions.invalidations)
        )
        if invalidates:
            # Only the child knows the affected keys. Recheck on the next
            # commit, keeping the pins and slots for loads already admitted
            # (those go straight to prepare_load).
            for req_id, commit in self._commits.items():
                if commit.rechecking:
                    # A stream of invalidations could keep overtaking the recheck.
                    self._lookups[req_id].attempts_left = 0
                commit.needs_recheck = True

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        # A request ID can be reused before the previous finish reaches us.
        self._pop_load_plan(req_context.req_id)
        self._client.submit(OffloadingManager.on_new_request, req_context)
        self._check_invalidation(req_context, finished=False)
        self._mark_changed()
        # A CPU manager uses the default policy for every request.
        return RequestOffloadingContext()

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        if not keys:
            return []
        req_id = req_context.req_id
        hit, retry = LookupResult.HIT, LookupResult.RETRY
        first_lookup = req_id not in self._lookups
        if first_lookup and self._num_new_keys >= _MAX_NEW_KEYS_PER_STEP:
            return [retry] * len(keys)
        lookup = self._lookups[req_id]
        if lookup.skip_load:
            return [LookupResult.MISS] * len(keys)

        results = [lookup.results.get(key, retry) for key in keys]
        # Without a commit, a hit can be evicted while waiting for GPU blocks.
        current = hit if req_id in self._commits else None
        refresh = lookup.fresh.isdisjoint(keys)
        lookup.fresh.difference_update(keys)
        query = [
            key
            for key, result in zip(keys, results)
            if key not in lookup.pending
            and (result is retry or (refresh and result is not current))
        ]
        if not query:
            return results

        lookup.pending.update(query)
        call = self._client.try_submit(
            OffloadingManager.lookup, query, req_context, record_sync=False
        )
        if call is None:
            if first_lookup:
                del self._lookups[req_id]
            else:
                lookup.pending.difference_update(query)
            return results
        if first_lookup:
            self._new_lookup_req_ids.add(req_id)
        if req_id in self._new_lookup_req_ids:
            self._num_new_keys += len(query)
        # Binding the request state keeps late replies out of a reset cache.
        call.add_done_callback(partial(lookup.complete, query))
        return results

    def _pop_load_plan(self, req_id: str) -> _Commit | None:
        self._new_lookup_req_ids.discard(req_id)
        self._committing_req_ids.discard(req_id)
        self._lookups.pop(req_id, None)
        return self._commits.pop(req_id, None)

    @override
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        req_id = req_context.req_id
        self._committing_req_ids.add(req_id)
        commit = self._commits.get(req_id)
        if not keys:
            if commit is not None:
                del self._commits[req_id]
                self._submit_commit((), (), req_context)
            return None
        lookup = self._lookups[req_id]
        if lookup.skip_load:
            return None
        keys = tuple(keys)
        hits: CommittedHits | None = CommittedHits(
            dict.fromkeys(keys, CacheHitSource.HOST), readable=False
        )
        if commit is not None and commit.keys == keys and not commit.needs_recheck:
            if not commit.load_spec.done():
                return hits
            hits = commit.hits.result()
            if hits is None:
                # Ordered replies mean no older lookup can restore these hits.
                for key in keys:
                    lookup.results.pop(key, None)
                lookup.attempts_left -= 1
                del self._commits[req_id]
                return None
            lookup.attempts_left = _MAX_COMMIT_ATTEMPTS
            if hits.readable:
                commit.is_offered = True
                commit.rechecking = False
                return hits
        if len(keys) < lookup.num_committed_keys:
            # A local prefix that keeps growing back could replace every commit.
            # One that only shrinks adds keys, so it stops by itself.
            lookup.attempts_left -= 1
        lookup.num_committed_keys = len(keys)
        self._commits[req_id] = _Commit(
            keys,
            self._submit_commit(keys, positions, req_context),
            self._client.submit(CPUOffloadingManager.get_load_spec, keys),
            rechecking=commit is not None and commit.needs_recheck,
        )
        return hits

    def _submit_commit(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> Future[CommittedHits | None]:
        self._mark_changed()
        return self._client.submit(
            OffloadingManager.commit_hits, keys, positions, req_context
        )

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        # The child runs this before the on_schedule_end() that drops the commit,
        # so the chunks stay pinned.
        self._client.submit(
            OffloadingManager.prepare_load, keys, positions, req_context
        )
        self._mark_changed()
        commit = self._pop_load_plan(req_context.req_id)
        assert commit is not None
        load_spec = commit.load_spec.result(timeout=0)
        assert load_spec is not None, "prepare_load() needs a readable commit"
        indices = {key: index for index, key in enumerate(commit.keys)}
        return load_spec.select_chunks([indices[key] for key in keys])

    @override
    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        raise NotImplementedError(
            "Stores are not supported in a child process; set access_mode to 'read'"
        )

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._pop_load_plan(req_context.req_id)
        self._client.submit(OffloadingManager.on_request_finished, req_context)
        self._check_invalidation(req_context, finished=True)
        self._mark_changed()

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        live = context.live_plan_req_ids
        for req_id, commit in list(self._commits.items()):
            if self._lookups[req_id].skip_load or (
                commit.is_offered
                and req_id not in self._committing_req_ids
                and req_id not in live
            ):
                del self._commits[req_id]
                self._needs_schedule_end = True
        self._committing_req_ids.clear()
        self._num_new_keys = 0
        self._new_lookup_req_ids.clear()
        for req_id in self._lookups.keys() & live:
            if req_id not in self._commits:
                # The request started without a load.
                del self._lookups[req_id]
        if self._needs_schedule_end:
            self._needs_schedule_end = False
            self._needs_step_end = True
            self._client.submit(
                OffloadingManager.on_schedule_end,
                context._replace(live_plan_req_ids=set(self._commits)),
            )
        self._client.poll()
        return self._is_pending()

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        if context.transfers or self._needs_step_end:
            self._needs_step_end = False
            self._step_results.append(
                self._client.submit(OffloadingManager.on_step_end, context)
            )
        self._client.poll()
        events: list[OffloadingEvent] = []
        stats: OffloadingStats | None = None
        while self._step_results and self._step_results[0].done():
            result = self._step_results.popleft().result()
            events.extend(result.events)
            if stats is None:
                stats = result.stats
            elif result.stats is not None:
                stats.aggregate(result.stats)
        return StepResult(self._is_pending(), events, stats)

    def _is_pending(self) -> bool:
        # Every call that changes the manager is followed by an on_step_end(), and
        # a CPU manager has no pending work of its own.
        return self._needs_step_end or bool(self._step_results)

    @override
    def reset_cache(self) -> None:
        self._new_lookup_req_ids.clear()
        self._lookups.clear()
        self._committing_req_ids.clear()
        self._commits.clear()
        self._client.submit(OffloadingManager.reset_cache)
        self._mark_changed()

    @override
    def shutdown(self) -> None:
        self._client.shutdown()
