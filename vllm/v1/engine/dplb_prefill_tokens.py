# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill-token-aware load balancing helper for `DPLBAsyncMPClient`."""

import math
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from itertools import islice
from typing import Any, Protocol, cast

from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreRequest

# Boltzmann soft-argmin parameters used when multiple API servers cannot share
# local SHM state (e.g. multi-host front-ends) so concurrent servers spread
# across similarly loaded ranks instead of all herding onto one rank between
# coordinator snapshots.
_SOFTMAX_TEMP_RATIO = 0.20
_MAX_STEP_TEMP_FLOOR = 8192
_MAX_EXP_ARG = 50.0

# Minimum engine capacity for the shared-memory counter table (~1.5 KiB for 64
# engines) so Elastic EP scale-up stays within the shared buffer.
_MIN_SHM_ENGINE_CAPACITY = 64

# If an engine reports completely idle (waiting == running == uncomputed == 0)
# and no local API server has dispatched to it for at least this duration, any
# leftover (dispatched - admitted) difference (e.g. from a crashed worker or
# rejected request) is healed back to the engine's authoritative admitted count.
_DEFAULT_IDLE_HEAL_MS = 2_000


class SharedCounterBuffer(Protocol):
    def __getitem__(self, index: int) -> int: ...

    def __setitem__(self, index: int, value: int) -> None: ...


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class SharedPrefillTokenState:
    """Same-host shared-memory dispatch counters for co-located API servers.

    Layout of the backing `int64` `RawArray` of length `3 * capacity + 1`:
      - `[0 .. capacity - 1]`: monotonic dispatched prompt tokens per engine
      - `[capacity .. 2 * capacity - 1]`: monotonic dispatched requests per engine
      - `[2 * capacity .. 3 * capacity - 1]`: last dispatch timestamp (ms)
      - `[3 * capacity]`: global tie-break round-robin scan cursor

    Combined with each engine's authoritative `(uncomputed, admitted_reqs,
    admitted_prompt_tokens)` snapshot from `DPCoordinator`, every co-located
    API server computes the exact remaining prefill load in O(DP) time under a
    sub-microsecond cross-process lock:

        exact_tokens[i] = (
            uncomputed_snap[i] + max(0, dispatched_toks[i] - admitted_toks[i])
        )
        exact_reqs[i] = (
            waiting[i] + running[i] + max(0, dispatched_reqs[i] - admitted_reqs[i])
        )

    This eliminates both thundering-herd collisions and Boltzmann random
    sampling collisions on equal-length bursts (e.g. C1) while preserving exact
    in-flight accounting across heterogeneous prefill streams (C2/C3) and
    decode-only tie-breaking.
    """

    CONFIG_KEY = "mp_dplb_prefill_tokens"

    def __init__(
        self,
        counters: SharedCounterBuffer,
        lock: AbstractContextManager[Any],
        capacity: int,
    ) -> None:
        self.counters = counters
        self.lock = lock
        self.capacity = capacity
        self.reqs_offset = capacity
        self.ts_offset = 2 * capacity
        self.cursor_index = 3 * capacity

    @classmethod
    def create(cls, mp_context: Any, max_engines: int) -> tuple[Any, Any, int]:
        """Allocate a picklable `(RawArray, Lock, capacity)` payload in the
        parent process for passing to spawned API server workers."""
        capacity = max(max_engines, _MIN_SHM_ENGINE_CAPACITY)
        counters = mp_context.RawArray("q", 3 * capacity + 1)
        lock = mp_context.Lock()
        return counters, lock, capacity

    @classmethod
    def from_client_addresses(
        cls, client_addresses: dict[str, Any] | None
    ) -> "SharedPrefillTokenState | None":
        if client_addresses is None or cls.CONFIG_KEY not in client_addresses:
            return None
        counters, lock, capacity = client_addresses.pop(cls.CONFIG_KEY)
        return cls(
            cast(SharedCounterBuffer, counters),
            cast(AbstractContextManager[Any], lock),
            int(capacity),
        )


class PrefillTokenDPLB:
    """Balances internal DP routing by remaining uncomputed prompt tokens.

    Intended for prefill-only / disaggregated P-nodes. Ranks engines by
    `(tok_score, req_score)` so requests with heterogeneous prompt lengths
    spread prefill compute evenly across DP ranks.

    With multiple co-located API servers (`client_count > 1` and shared memory
    attached via `SharedPrefillTokenState`), selection runs deterministic
    exact-conservation `argmin` across all local API servers under a tiny
    cross-process lock—eliminating both thundering-herd and random-collision
    imbalance across equal-length and heterogeneous workloads.

    When multiple API servers cannot share local SHM (e.g. multi-host
    front-ends), selection falls back to Boltzmann soft-argmin sampling (scaled
    by the mean token load and floored by one prefill step, up to 8192 tokens)
    so concurrent servers spread across similarly loaded ranks. Single-client
    deployments (`client_count == 1`) and exact token ties (including idle or
    decode-only states) use deterministic `(tok_score, req_score)` argmin.
    """

    def __init__(
        self,
        client_count: int,
        max_num_batched_tokens: int = 2048,
        rng: random.Random | None = None,
        shared_state: SharedPrefillTokenState | None = None,
        clock_ms: Callable[[], int] = _monotonic_ms,
        idle_heal_ms: int = _DEFAULT_IDLE_HEAL_MS,
    ) -> None:
        self.client_count = client_count
        self._step_temp_floor = float(
            min(max(1, max_num_batched_tokens), _MAX_STEP_TEMP_FLOOR)
        )
        self._rng = rng if rng is not None else random.Random()
        self._shared = shared_state
        self._clock_ms = clock_ms
        self._idle_heal_ms = idle_heal_ms
        # Tracks the request_id just reserved in SHM by `select_engine_index`
        # so the immediately following `on_request_dispatched` does not
        # double-count it, while explicitly pinned requests (which bypass
        # `select_engine_index`) still get accounted in SHM.
        self._last_shm_selected_req_id: str | None = None
        self._inflight_tokens: dict[bytes, dict[str, int]] = defaultdict(dict)
        # Tracks per-engine optimistic increments on the current snapshot list
        # entry so in-transit compensation does not double-count them.
        self._optimistic_entries: dict[bytes, tuple[list[int | float], set[str]]] = {}

    @staticmethod
    def _prompt_tokens(request: EngineCoreRequest) -> int:
        if request.prompt_token_ids is None and request.prompt_embeds is None:
            return 0
        return length_from_prompt_token_ids_or_embeds(
            request.prompt_token_ids, request.prompt_embeds
        )

    def _can_use_shm(self, current_counts: Sequence[list[int | float]]) -> bool:
        return (
            self._shared is not None
            and 0 < len(current_counts) <= self._shared.capacity
            and len(current_counts[0]) >= 6
        )

    def _select_engine_index_shm(
        self,
        current_counts: Sequence[list[int | float]],
        request: EngineCoreRequest,
    ) -> int:
        assert self._shared is not None
        shared = self._shared
        counters = shared.counters
        reqs_off = shared.reqs_offset
        ts_off = shared.ts_offset
        num_engines = len(current_counts)
        prompt_tokens = self._prompt_tokens(request)
        now_ms = self._clock_ms()

        with shared.lock:
            start_idx = counters[shared.cursor_index] % num_engines
            min_score = (float(sys.maxsize), float(sys.maxsize))
            eng_index = start_idx

            for i in range(num_engines):
                idx = (start_idx + i) % num_engines
                entry = current_counts[idx]
                waiting = int(entry[0])
                running = int(entry[1])
                kv_cache_usage = float(entry[2])
                uncomputed = int(entry[3])
                admitted_reqs = int(entry[4])
                admitted_toks = int(entry[5])

                disp_toks = counters[idx]
                disp_reqs = counters[reqs_off + idx]

                # Catch up if an external non-SHM client sent work to this rank.
                if admitted_toks > disp_toks:
                    disp_toks = admitted_toks
                    counters[idx] = admitted_toks
                if admitted_reqs > disp_reqs:
                    disp_reqs = admitted_reqs
                    counters[reqs_off + idx] = admitted_reqs

                # Self-heal any leaked counter (e.g. crashed API worker or
                # pre-admission rejection) once the rank has drained idle.
                if (
                    waiting == 0
                    and running == 0
                    and uncomputed == 0
                    and (disp_toks > admitted_toks or disp_reqs > admitted_reqs)
                    and (now_ms - counters[ts_off + idx]) >= self._idle_heal_ms
                ):
                    disp_toks = admitted_toks
                    disp_reqs = admitted_reqs
                    counters[idx] = admitted_toks
                    counters[reqs_off + idx] = admitted_reqs

                in_transit_toks = disp_toks - admitted_toks
                in_transit_reqs = disp_reqs - admitted_reqs
                tok_score = float(uncomputed + in_transit_toks)
                req_score = float(waiting + running + in_transit_reqs)

                if waiting:
                    kv_excess = max(0.0, kv_cache_usage - 0.5)
                    if kv_excess > 0.0:
                        req_score += waiting * 6.0 * kv_excess
                        if tok_score > 0.0:
                            tok_score += tok_score * 6.0 * kv_excess

                score = (tok_score, req_score)
                if score < min_score:
                    min_score = score
                    eng_index = idx

            counters[eng_index] += prompt_tokens
            counters[reqs_off + eng_index] += 1
            counters[ts_off + eng_index] = now_ms
            counters[shared.cursor_index] = (eng_index + 1) % num_engines

        self._last_shm_selected_req_id = request.request_id
        return eng_index

    def _token_score(
        self,
        entry: list[int | float],
        engine: bytes,
        inflight: int,
    ) -> float:
        waiting, running, kv_cache_usage, uncomputed = entry[:4]
        if inflight and (eng_toks := self._inflight_tokens.get(engine)):
            opt_rec = self._optimistic_entries.get(engine)
            opt_ids = (
                opt_rec[1] if opt_rec is not None and opt_rec[0] is entry else None
            )
            if opt_ids:
                snap_total = max(0, int(waiting + running) - len(opt_ids))
                non_opt_inflight = inflight - sum(
                    1 for rid in opt_ids if rid in eng_toks
                )
            else:
                snap_total = int(waiting + running)
                non_opt_inflight = inflight
            # Scale global snapshot counts by `client_count` so other API
            # servers' requests do not mask this client's unreflected ones.
            missing = max(0, non_opt_inflight - snap_total // self.client_count)
            if missing > 0:
                uncomputed += sum(
                    islice(
                        (
                            toks
                            for rid, toks in reversed(eng_toks.items())
                            if opt_ids is None or rid not in opt_ids
                        ),
                        missing,
                    )
                )
        tok_score = float(uncomputed)
        if waiting and tok_score > 0:
            tok_score += tok_score * 6.0 * max(0.0, kv_cache_usage - 0.5)
        return tok_score

    def select_engine_index(
        self,
        current_counts: Sequence[list[int | float]],
        core_engines: Sequence[bytes],
        engine_inflight: Counter[bytes],
        eng_start_index: int,
        request: EngineCoreRequest,
    ) -> int:
        if self._can_use_shm(current_counts):
            return self._select_engine_index_shm(current_counts, request)

        num_engines = len(current_counts)
        tok_scores: list[float] = []
        min_score = (float(sys.maxsize), float(sys.maxsize))
        min_tok = float(sys.maxsize)
        max_tok = 0.0
        tok_sum = 0.0
        eng_index = 0
        for i in range(num_engines):
            idx = (eng_start_index + i) % num_engines
            entry = current_counts[idx]
            waiting, running, kv_cache_usage = entry[0], entry[1], entry[2]
            eng = core_engines[idx]
            inflight = engine_inflight[eng]
            req_score: float = max(self.client_count * inflight, waiting + running)
            if waiting:
                req_score += waiting * 6.0 * max(0.0, kv_cache_usage - 0.5)
            tok_score = self._token_score(entry, eng, inflight)
            if self.client_count > 1:
                tok_scores.append(tok_score)
                tok_sum += tok_score
                if tok_score < min_tok:
                    min_tok = tok_score
                if tok_score > max_tok:
                    max_tok = tok_score
            score = (tok_score, req_score)
            if score < min_score:
                min_score = score
                eng_index = idx

        if self.client_count > 1 and max_tok > min_tok:
            temp = max(
                self._step_temp_floor,
                _SOFTMAX_TEMP_RATIO * (tok_sum / num_engines),
            )
            weights = [
                math.exp(-min(_MAX_EXP_ARG, (t - min_tok) / temp)) for t in tok_scores
            ]
            threshold = self._rng.random() * sum(weights)
            acc = 0.0
            for i, weight in enumerate(weights):
                acc += weight
                if acc >= threshold:
                    eng_index = (eng_start_index + i) % num_engines
                    break

        prompt_tokens = self._prompt_tokens(request)
        chosen_entry = current_counts[eng_index]
        chosen_entry[0] += 1
        chosen_entry[3] += prompt_tokens
        chosen_eng = core_engines[eng_index]
        opt_rec = self._optimistic_entries.get(chosen_eng)
        if opt_rec is not None and opt_rec[0] is chosen_entry:
            opt_rec[1].add(request.request_id)
        else:
            self._optimistic_entries[chosen_eng] = (chosen_entry, {request.request_id})
        return eng_index

    def on_request_dispatched(
        self,
        engine: bytes,
        request: EngineCoreRequest,
        eng_index: int | None = None,
    ) -> None:
        prompt_tokens = self._prompt_tokens(request)
        if self._shared is not None:
            if self._last_shm_selected_req_id == request.request_id:
                self._last_shm_selected_req_id = None
            elif eng_index is not None and 0 <= eng_index < self._shared.capacity:
                # Account explicitly pinned / late-interaction requests in SHM
                # so `dispatched` stays conserved with engine `admitted`.
                shared = self._shared
                now_ms = self._clock_ms()
                with shared.lock:
                    shared.counters[eng_index] += prompt_tokens
                    shared.counters[shared.reqs_offset + eng_index] += 1
                    shared.counters[shared.ts_offset + eng_index] = now_ms
        self._inflight_tokens[engine][request.request_id] = prompt_tokens

    def on_request_dispatch_failed(
        self,
        engine: bytes,
        request: EngineCoreRequest,
        eng_index: int | None = None,
    ) -> None:
        """Roll back accounting when `_send_input` fails before reaching core."""
        if self._last_shm_selected_req_id == request.request_id:
            self._last_shm_selected_req_id = None
        if (
            self._shared is not None
            and eng_index is not None
            and 0 <= eng_index < self._shared.capacity
        ):
            prompt_tokens = self._prompt_tokens(request)
            shared = self._shared
            with shared.lock:
                shared.counters[eng_index] = max(
                    0, shared.counters[eng_index] - prompt_tokens
                )
                shared.counters[shared.reqs_offset + eng_index] = max(
                    0, shared.counters[shared.reqs_offset + eng_index] - 1
                )
        self.on_request_finished(engine, request.request_id)

    def on_request_finished(self, engine: bytes, request_id: str) -> None:
        if eng_toks := self._inflight_tokens.get(engine):
            eng_toks.pop(request_id, None)

    def on_engines_removed(self, engines: Iterable[bytes]) -> None:
        for engine in engines:
            self._inflight_tokens.pop(engine, None)
            self._optimistic_entries.pop(engine, None)
