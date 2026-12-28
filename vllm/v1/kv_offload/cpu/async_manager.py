# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import weakref
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Sequence, Set
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from typing import Concatenate, ParamSpec, TypeVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CommittedHits,
    CompletedTransfer,
    ConfigInfoMapping,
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
    StoreRetry,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.hints import parse_cpu_actions
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.manager_process import (
    ManagerProcessClient,
    ManagerProcessLostError,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")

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


@dataclass
class _StoreRequest:
    """Chunks of one request that the child was asked to reserve slots for."""

    positions: dict[OffloadKey, int]
    req_context: ReqContext
    answer: Future[PrepareStoreOutput | None]
    # AsyncCPUOffloadingManager._num_changes when it was sent.
    num_changes: int
    # Chunks of earlier requests. A drain can offer them again while others wait.
    decided: set[OffloadKey]


class AsyncCPUOffloadingManager(OffloadingManager):
    """A CPUOffloadingManager in a child process, called without waiting for it.

    Until the first reply for a key, lookup() returns RETRY for that key.
    While a commit is pending, commit_hits() returns hits that are not readable
    yet. prepare_store() returns the undecided keys as keys to retry. Polling at
    step boundaries normally takes in the answers. A full queue can also make
    progress during a submission.

    The scheduler may not ask for a waiting request on every step. Its answers are
    kept until it starts, or others that need none would always go first. Its pins
    are kept until it was offered the hits and then does not ask on a step.

    Only StoreTrigger.ON_COMPUTE stores are accepted: the other triggers offer a
    chunk once, so they cannot wait for an answer.

    When the child is lost, the engine keeps serving without a CPU cache. Transfers
    that were already given their slots finish as usual: the workers own the memory,
    and nothing is left that could reuse a slot. An error that the manager raises
    ends the engine, as it does in process.
    """

    def __init__(self, client: ManagerProcessClient):
        self._client = client
        try:
            self._config_info = client.wait(
                client.submit(OffloadingManager.config_info)
            )
        except BaseException:
            # The spec cannot shut down a manager it never received.
            client.shutdown()
            raise
        # An engine that fails to start may never shut its scheduler down.
        self._finalizer = weakref.finalize(self, client.shutdown)
        self._is_lost = False
        self._lookups: defaultdict[str, _RequestLookups] = defaultdict(_RequestLookups)
        # A request's first lookup can span several calls in one step.
        self._new_lookup_req_ids: set[str] = set()
        # Keys that requests looked up in their first step, since the last
        # on_schedule_end().
        self._num_new_keys = 0
        self._commits: dict[str, _Commit] = {}
        # Requests that committed since the last on_schedule_end().
        self._committing_req_ids: set[str] = set()
        # By req_id. The slots stay reserved until the request offers the chunks
        # again, pauses, is preempted or finishes.
        self._store_requests: dict[str, _StoreRequest] = {}
        # Store requests that nothing will claim, until their answer arrives.
        self._abandoned_store_requests: list[_StoreRequest] = []
        # How many calls were sent to the child that can make room in the cache.
        self._num_changes = 0
        # Answers to on_step_end() that were not returned yet, oldest first.
        self._step_results: deque[Future[StepResult]] = deque()
        # How many of them were asked for before the last cache reset.
        self._num_results_before_reset = 0
        # Whether the child was sent a call that may change what the hook does or
        # reports. An idle engine sends nothing, so it can stop stepping. A CPU
        # manager reads only the live plans at a schedule end, so a skipped one
        # loses nothing.
        self._needs_schedule_end = False
        self._needs_step_end = False

    @property
    @override
    def is_available(self) -> bool:
        return not self._is_lost

    def _submit(
        self,
        method: Callable[Concatenate[CPUOffloadingManager, _P], _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_R] | None:
        if self._is_lost:
            return None
        try:
            return self._client.submit(method, *args, **kwargs)
        except ManagerProcessLostError:
            self._mark_lost()
            return None

    def _try_submit(
        self,
        method: Callable[Concatenate[CPUOffloadingManager, _P], _R],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_R] | None:
        if self._is_lost:
            return None
        try:
            return self._client.try_submit(method, *args, **kwargs)
        except ManagerProcessLostError:
            self._mark_lost()
            return None

    def _mark_changed(self) -> None:
        self._needs_schedule_end = self._needs_step_end = True
        self._num_changes += 1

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
        self._submit(OffloadingManager.on_new_request, req_context)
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
        if self._is_lost:
            return [LookupResult.MISS] * len(keys)
        req_id = req_context.req_id
        hit, retry = LookupResult.HIT, LookupResult.RETRY
        # Only a request that is not running looks up, so its blocks are gone. It would
        # wait forever for the chunks it was to store itself.
        self._abandon_store(req_id)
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
        call = self._try_submit(
            OffloadingManager.lookup, query, req_context, record_sync=False
        )
        if call is None:
            if first_lookup:
                self._lookups.pop(req_id, None)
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
        if self._is_lost:
            return None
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
        answer = self._submit_commit(keys, positions, req_context)
        load_spec = self._submit(CPUOffloadingManager.get_load_spec, keys)
        if answer is None or load_spec is None:
            return None
        self._commits[req_id] = _Commit(
            keys,
            answer,
            load_spec,
            rechecking=commit is not None and commit.needs_recheck,
        )
        return hits

    def _submit_commit(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> Future[CommittedHits | None] | None:
        self._mark_changed()
        return self._submit(OffloadingManager.commit_hits, keys, positions, req_context)

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        # The child runs this before the on_schedule_end() that drops the commit,
        # so the chunks stay pinned.
        self._submit(OffloadingManager.prepare_load, keys, positions, req_context)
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
        if self._is_lost:
            # The child can be lost partway through a batch of store offers.
            # Skip the rest without reporting a refusal or asking for retries.
            return PrepareStoreOutput([], CPULoadStoreSpec([]), [])
        if trigger is not StoreTrigger.ON_COMPUTE:
            return None
        req_id = req_context.req_id
        request = self._store_requests.get(req_id)
        decided = request.decided if request else set()
        offered = {
            key: pos
            for key, pos in zip(keys, positions, strict=True)
            if key not in decided
        }
        if request is None:
            self._request_store(offered, req_context, drain, decided)
            return self._retry_all(offered, StoreRetry.PENDING)
        if not request.answer.done():
            return self._retry_all(offered, StoreRetry.PENDING)
        output = request.answer.result()
        if output is None or (output.keys_to_retry and not output.keys_to_store):
            if not drain or request.num_changes != self._num_changes:
                self._request_store(offered, req_context, drain, decided)
                if drain:
                    # Count the refusal even though a retry is in flight.
                    return self._retry_all(offered, StoreRetry.RECHECKING)
            return (
                None
                if output is None
                else self._retry_all(offered, StoreRetry.NO_SPACE)
            )

        del self._store_requests[req_id]
        assert isinstance(output.store_spec, CPULoadStoreSpec)
        # The offer can have grown since, or have lost chunks whose source blocks
        # were reused. Each group is retried from its first undecided key on.
        answered = request.positions.keys() - set(output.keys_to_retry)
        group_cuts: dict[int, int] = {}
        for key in offered.keys() - answered:
            group_idx = get_offload_group_idx(key)
            position = offered[key]
            group_cuts[group_idx] = min(position, group_cuts.get(group_idx, position))
        to_retry = {
            key: position
            for key, position in offered.items()
            if position >= group_cuts.get(get_offload_group_idx(key), position + 1)
        }
        claimed = [
            index
            for index, key in enumerate(output.keys_to_store)
            if key in offered and key not in to_retry
        ]
        keys_to_store = [output.keys_to_store[index] for index in claimed]
        self._release_slots(request, set(output.keys_to_store) - set(keys_to_store))
        if to_retry:
            decided.update(offered.keys() - to_retry.keys())
            self._request_store(to_retry, req_context, drain, decided)
        return PrepareStoreOutput(
            keys_to_store,
            output.store_spec.select_chunks(claimed),
            output.evicted_keys,
            list(to_retry),
            retry_reason=StoreRetry.PENDING if to_retry else StoreRetry.NO_SPACE,
        )

    @staticmethod
    def _retry_all(
        keys: Collection[OffloadKey], reason: StoreRetry
    ) -> PrepareStoreOutput:
        return PrepareStoreOutput([], CPULoadStoreSpec([]), [], list(keys), reason)

    def _request_store(
        self,
        positions: dict[OffloadKey, int],
        req_context: ReqContext,
        drain: bool,
        decided: set[OffloadKey],
    ) -> None:
        self._store_requests.pop(req_context.req_id, None)
        # A full queue skips the offer; the connector repeats it on the next step.
        answer = self._try_submit(
            OffloadingManager.prepare_store,
            list(positions),
            list(positions.values()),
            req_context,
            trigger=StoreTrigger.ON_COMPUTE,
            drain=drain,
        )
        if answer is not None:
            self._needs_step_end = True
            self._store_requests[req_context.req_id] = _StoreRequest(
                positions, req_context, answer, self._num_changes, decided
            )

    def _abandon_store(self, req_id: str) -> None:
        request = self._store_requests.pop(req_id, None)
        if request is not None:
            self._abandoned_store_requests.append(request)

    def _release_slots(self, request: _StoreRequest, keys: Set[OffloadKey]) -> None:
        """Give back reserved slots that no worker was told to write."""
        if keys:
            transfer = CompletedTransfer(
                keys=list(keys),
                positions=[request.positions[key] for key in keys],
                req_context=request.req_context,
                trigger=StoreTrigger.ON_COMPUTE,
                success=False,
            )
            self._submit_step_end(StepEndContext([transfer]))

    def _submit_step_end(self, context: StepEndContext) -> None:
        self._needs_step_end = False
        if context.transfers:
            self._num_changes += 1
        answer = self._submit(OffloadingManager.on_step_end, context)
        if answer is not None:
            self._step_results.append(answer)

    def _mark_lost(self) -> None:
        # A submission can fail earlier calls before the next poll. Stop
        # consuming their results immediately, even within this schedule.
        logger.exception(
            "CPU KV offloading is off until the engine restarts, because its "
            "manager process was lost"
        )
        self._is_lost = True
        # The commits stay for the loads that were accepted but not sent yet.
        self._new_lookup_req_ids.clear()
        self._lookups.clear()
        self._store_requests.clear()
        self._abandoned_store_requests.clear()
        self._step_results.clear()

    def _poll(self) -> None:
        """Take in the answers that arrived, or that the child is lost."""
        if self._is_lost:
            return
        try:
            self._client.poll()
        except ManagerProcessLostError:
            self._mark_lost()
            return
        waiting: list[_StoreRequest] = []
        for request in self._abandoned_store_requests:
            if not request.answer.done():
                waiting.append(request)
            elif (output := request.answer.result()) is not None:
                self._release_slots(request, set(output.keys_to_store))
                if self._is_lost:
                    return
        self._abandoned_store_requests = waiting

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._pop_load_plan(req_context.req_id)
        self._abandon_store(req_context.req_id)
        self._submit(OffloadingManager.on_request_finished, req_context)
        self._check_invalidation(req_context, finished=True)
        self._mark_changed()

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        if self._is_lost:
            return False
        live = context.live_plan_req_ids
        for req_id in chain(context.preempted_req_ids, context.paused_req_ids):
            if req_id not in live:
                # It may never look up again, and others wait for its chunks.
                self._abandon_store(req_id)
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
            self._num_changes += 1
            self._submit(
                OffloadingManager.on_schedule_end,
                context._replace(live_plan_req_ids=set(self._commits)),
            )
        self._poll()
        return self._is_pending()

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        if self._is_lost:
            return StepResult()
        if context.transfers or self._needs_step_end:
            self._submit_step_end(context)
        self._poll()
        events: list[OffloadingEvent] = []
        stats: OffloadingStats | None = None
        while self._step_results and self._step_results[0].done():
            result = self._step_results.popleft().result()
            if self._num_results_before_reset:
                # The engine has already published that the cache is empty.
                self._num_results_before_reset -= 1
            else:
                events.extend(result.events)
            if stats is None:
                stats = result.stats
            elif result.stats is not None:
                stats.aggregate(result.stats)
        return StepResult(self._is_pending(), events, stats)

    def _is_pending(self) -> bool:
        # Every call that changes the manager is followed by an on_step_end(), and
        # a CPU manager has no pending work of its own.
        return not self._is_lost and (self._needs_step_end or bool(self._step_results))

    @override
    def reset_cache(self) -> None:
        self._new_lookup_req_ids.clear()
        self._lookups.clear()
        self._committing_req_ids.clear()
        self._commits.clear()
        # The child drops the reserved slots with the rest of its cache.
        self._store_requests.clear()
        self._abandoned_store_requests.clear()
        self._num_results_before_reset = len(self._step_results)
        self._submit(OffloadingManager.reset_cache)
        self._mark_changed()

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        return self._config_info

    @override
    def shutdown(self) -> None:
        self._finalizer()
