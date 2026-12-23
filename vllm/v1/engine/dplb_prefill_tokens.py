# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in prefill-token routing for internal DP clients."""

from collections import defaultdict
from collections.abc import Sequence
from contextlib import AbstractContextManager
from itertools import islice
from typing import Any

from vllm.config import VllmConfig
from vllm.renderers import BaseRenderer
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
from vllm.v1.engine.admission_control import AdmissionCounterBuffer
from vllm.v1.engine.core_client import DPLBAsyncMPClient
from vllm.v1.executor import Executor
from vllm.v1.pool.late_interaction import get_late_interaction_engine_index

Counts = list[int | float]


def _score(
    waiting: int | float, kv: float, tokens: float, requests: float
) -> tuple[float, float]:
    pressure = 6.0 * max(0.0, kv - 0.5) if waiting else 0.0
    return tokens * (1 + pressure), requests + waiting * pressure


class SharedPrefillTokenState:
    """One locked dispatch ledger for API servers spawned on the same host.

    Selection and reservation are atomic. When all senders share the ledger,
    dispatched minus admitted exactly conserves in-transit requests and prompt
    tokens across snapshot replacements. It assumes successful sends reach
    admission and the scheduler's counters have not been reset.
    """

    CONFIG_KEY = "mp_dplb_prefill_tokens"

    def __init__(
        self,
        counters: AdmissionCounterBuffer,
        lock: AbstractContextManager[Any],
        capacity: int,
    ) -> None:
        self.counters = counters
        self.lock = lock
        self.capacity = capacity
        self.cursor = 2 * capacity

    @classmethod
    def create(cls, mp_context: Any, num_engines: int) -> "SharedPrefillTokenState":
        # One token counter and one request counter per rank, then the tie cursor.
        return cls(
            mp_context.RawArray("q", 2 * num_engines + 1),
            mp_context.Lock(),
            num_engines,
        )

    @classmethod
    def for_servers(cls, mp_context: Any, args: Any) -> "SharedPrefillTokenState":
        capacity = args.data_parallel_size
        if getattr(args, "enable_elastic_ep", False):
            capacity = args.elastic_ep_max_dp_size or capacity
        return cls.create(mp_context, capacity)

    def check_capacity(self, size: int) -> None:
        if size > self.capacity:
            raise ValueError(
                f"DP size {size} exceeds shared prefill capacity {self.capacity}"
            )

    def reset_removed(self, size: int) -> None:
        """A re-added rank starts with fresh scheduler admission counters."""
        with self.lock:
            for i in range(size, self.capacity):
                self.counters[i] = self.counters[self.capacity + i] = 0

    def reserve(self, counts: Sequence[Counts], tokens: int, rank: int | None) -> int:
        n = len(counts)
        self.check_capacity(n)
        if rank is not None and not 0 <= rank < n:
            raise IndexError(f"Invalid DP rank {rank}")
        counters = self.counters
        with self.lock:
            if rank is None:
                start = counters[self.cursor] % n
                best = (float("inf"), float("inf"))
                for i in range(n):
                    idx = (start + i) % n
                    waiting, running, kv, backlog, admitted, admitted_tokens = counts[
                        idx
                    ]
                    # A snapshot can include work from outside this SHM group.
                    reqs = self.capacity + idx
                    counters[idx] = max(counters[idx], int(admitted_tokens))
                    counters[reqs] = max(counters[reqs], int(admitted))
                    score = _score(
                        waiting,
                        kv,
                        backlog + counters[idx] - admitted_tokens,
                        waiting + running + counters[reqs] - admitted,
                    )
                    if score < best:
                        rank, best = idx, score
                assert rank is not None
                counters[self.cursor] = (rank + 1) % n
            counters[rank] += tokens
            counters[self.capacity + rank] += 1
            return rank

    def rollback(self, rank: int, tokens: int) -> None:
        with self.lock:
            self.counters[rank] -= tokens
            self.counters[self.capacity + rank] -= 1


class PrefillTokenDPLB:
    """Estimate unreflected load locally when no shared ledger is available.

    Across hosts or independent frontends, clients cannot see one another's
    reservations. Rotating the scan start breaks ties only. Deterministic argmin
    can send every client to the same uniquely least-loaded rank.
    """

    def __init__(self, client_count: int) -> None:
        self.client_count = client_count
        self.inflight: dict[bytes, dict[str, int]] = defaultdict(dict)
        # Track which requests were sent after the latest coordinator snapshot.
        self.pending: dict[bytes, tuple[Counts, set[str]]] = {}

    def score(self, engine: bytes, row: Counts) -> tuple[float, float]:
        waiting, running, kv, backlog, _, _ = row
        inflight = self.inflight[engine]
        pending = self.pending.get(engine)
        recent = len(pending[1]) if pending and pending[0] is row else 0
        # A rebound snapshot may reflect only other API servers' requests.
        reflected = int(waiting + running) // self.client_count
        missing = max(recent, len(inflight) - reflected)
        backlog += sum(islice(reversed(inflight.values()), missing))
        waiting += recent
        requests = max(self.client_count * len(inflight), waiting + running)
        return _score(waiting, kv, backlog, requests)

    def reserve(self, engine: bytes, row: Counts, request_id: str, tokens: int) -> None:
        self.inflight[engine][request_id] = tokens
        pending = self.pending.get(engine)
        if pending is None or pending[0] is not row:
            self.pending[engine] = (row, {request_id})
        else:
            pending[1].add(request_id)

    def release(self, engine: bytes, request_id: str) -> None:
        if (pending := self.pending.get(engine)) is not None:
            self.inflight[engine].pop(request_id, None)
            pending[1].discard(request_id)


class PrefillTokenAsyncMPClient(DPLBAsyncMPClient):
    """Route prefill-heavy traffic by remaining prompt work, then request load."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        executor_class: type[Executor],
        collect_stats: bool,
        client_addresses: dict[str, Any] | None = None,
        client_count: int = 1,
        client_index: int = 0,
        renderer: BaseRenderer | None = None,
    ):
        self.shared: SharedPrefillTokenState | None = (
            client_addresses.pop(SharedPrefillTokenState.CONFIG_KEY, None)
            if client_addresses
            else None
        )
        if self.shared:
            self.shared.check_capacity(vllm_config.parallel_config.data_parallel_size)
        self.local = PrefillTokenDPLB(client_count)
        super().__init__(
            vllm_config,
            executor_class,
            collect_stats,
            client_addresses,
            client_count,
            client_index,
            renderer,
        )
        self._extend_new_rows()

    def _extend_new_rows(self) -> None:
        # Initial and elastic scale-up placeholders come from DPAsyncMPClient.
        for row in reversed(self.lb_engines):
            if len(row) != 3:
                break
            row.extend((0, 0, 0))

    @staticmethod
    def _prompt_tokens(request: EngineCoreRequest) -> int:
        return length_from_prompt_token_ids_or_embeds(
            request.prompt_token_ids, request.prompt_embeds
        )

    def get_core_engine_for_request(self, request: EngineCoreRequest) -> bytes:
        req_id = request.request_id
        if req_id in self.reqs_in_flight:
            return super().get_core_engine_for_request(request)

        counts = self.lb_engines
        # During scale-up, the ready engines can precede the stats task's
        # resize, and an old snapshot can still contain fewer rows.
        n = len(self.core_engines)
        if len(counts) < n:
            counts.extend([0, 0, 0.0] for _ in range(n - len(counts)))
        if len(counts[-1]) == 3:
            self._extend_new_rows()
        rank = request.data_parallel_rank
        if rank is None:
            rank = get_late_interaction_engine_index(request.pooling_params, n)
        tokens = self._prompt_tokens(request)
        if self.shared:
            rank = self.shared.reserve(counts, tokens, rank)
        else:
            if rank is None:
                rank = min(
                    ((self.eng_start_index + i) % n for i in range(n)),
                    key=lambda i: self.local.score(self.core_engines[i], counts[i]),
                )
                self.eng_start_index = (self.eng_start_index + 1) % n
            self.local.reserve(self.core_engines[rank], counts[rank], req_id, tokens)

        engine = self.core_engines[rank]
        if request.resumable:
            self.streaming_reqs.add(req_id)
        else:
            self.streaming_reqs.discard(req_id)
        self.reqs_in_flight[req_id] = engine
        self.engine_inflight[engine] += 1
        return engine

    async def add_request_async(self, request: EngineCoreRequest) -> None:
        req_id = request.request_id
        routed = req_id in self.reqs_in_flight
        streaming = req_id in self.streaming_reqs
        engines = self.core_engines
        try:
            await super().add_request_async(request)
        except BaseException:
            if streaming:
                self.streaming_reqs.add(req_id)
            else:
                self.streaming_reqs.discard(req_id)
            # A continuation reuses its session's reservation.
            if (
                not routed
                and (engine := self.reqs_in_flight.pop(req_id, None)) is not None
            ):
                self.engine_inflight[engine] -= 1
                if self.shared:
                    self.shared.rollback(
                        engines.index(engine), self._prompt_tokens(request)
                    )
                else:
                    self.local.release(engine, req_id)
            raise

    @staticmethod
    async def process_engine_outputs(
        self: DPLBAsyncMPClient, outputs: EngineCoreOutputs
    ):
        assert isinstance(self, PrefillTokenAsyncMPClient)
        if not self.shared and outputs.finished_requests:
            for req_id in outputs.finished_requests:
                if (engine := self.reqs_in_flight.get(req_id)) is not None:
                    self.local.release(engine, req_id)
        await DPLBAsyncMPClient.process_engine_outputs(self, outputs)

    async def prepare_elastic_ep(self, new_data_parallel_size: int) -> None:
        if self.shared:
            self.shared.check_capacity(new_data_parallel_size)
        await super().prepare_elastic_ep(new_data_parallel_size)

    async def _commit_scale_down_elastic_ep(self, new_data_parallel_size: int) -> None:
        removed = self.core_engines[new_data_parallel_size:]
        await super()._commit_scale_down_elastic_ep(new_data_parallel_size)
        if self.shared:
            self.shared.reset_removed(new_data_parallel_size)
        for engine in removed:
            self.local.inflight.pop(engine, None)
            self.local.pending.pop(engine, None)
