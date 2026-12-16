# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill-token-aware load balancing helper for `DPLBAsyncMPClient`."""

import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from itertools import islice
from typing import Any

from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.admission_control import AdmissionCounterBuffer

# Reset leaked (dispatched - admitted) counters once a rank has been idle with
# no local dispatches for this duration (covers worker crashes or post-send
# rejections before scheduler admission).
_DEFAULT_IDLE_HEAL_MS = 2_000


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class SharedPrefillTokenState:
    """Same-host shared-memory dispatch counters for co-located API servers.

    Layout of the `int64` `RawArray` (`3 * capacity + 1`):
    dispatched tokens `[0..cap)`, dispatched reqs `[cap..2*cap)`,
    last dispatch timestamp ms `[2*cap..3*cap)`, scan cursor `[3*cap]`.
    In-transit load is `max(0, dispatched - admitted)`.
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
        self.reqs_offset = capacity
        self.ts_offset = 2 * capacity
        self.cursor_index = 3 * capacity

    @classmethod
    def create(cls, mp_context: Any, num_engines: int) -> tuple[Any, Any, int]:
        counters = mp_context.RawArray("q", 3 * num_engines + 1)
        lock = mp_context.Lock()
        return counters, lock, num_engines

    @classmethod
    def from_client_addresses(
        cls, client_addresses: dict[str, Any] | None
    ) -> "SharedPrefillTokenState | None":
        if client_addresses is None or cls.CONFIG_KEY not in client_addresses:
            return None
        counters, lock, capacity = client_addresses.pop(cls.CONFIG_KEY)
        return cls(counters, lock, capacity)


class PrefillTokenDPLB:
    """Balances internal DP routing by remaining uncomputed prompt tokens.

    Intended for prefill-only / disaggregated P-nodes; on mixed or decode-heavy
    deployments, lexicographic `(tok_score, req_score)` ranking prefers ranks
    with zero pending prefill ahead of ranks with any prompt in flight.
    With `SharedPrefillTokenState`, selection and reservation run under the
    same cross-process lock so co-located API servers see each other's
    dispatches between coordinator snapshots.
    """

    def __init__(
        self,
        client_count: int,
        shared_state: SharedPrefillTokenState | None = None,
    ) -> None:
        self.client_count = client_count
        self._shared = shared_state
        # Avoids double-counting the request reserved under the SHM lock when
        # `on_request_dispatched` runs immediately afterwards, while still
        # accounting for explicitly pinned requests that bypass selection.
        self._last_shm_selected_req_id: str | None = None
        self._inflight_tokens: dict[bytes, dict[str, int]] = defaultdict(dict)
        # Per-engine optimistic increments on the current snapshot list entry.
        self._optimistic_entries: dict[bytes, tuple[list[int | float], set[str]]] = {}

    @staticmethod
    def _prompt_tokens(request: EngineCoreRequest) -> int:
        return length_from_prompt_token_ids_or_embeds(
            request.prompt_token_ids, request.prompt_embeds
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
        now_ms = _monotonic_ms()

        with shared.lock:
            start_idx = counters[shared.cursor_index] % num_engines
            min_score = (float(sys.maxsize), float(sys.maxsize))
            eng_index = start_idx

            for i in range(num_engines):
                idx = (start_idx + i) % num_engines
                waiting, running, kv_usage, uncomputed, adm_reqs, adm_toks = (
                    current_counts[idx]
                )
                waiting_i, running_i = int(waiting), int(running)
                uncomputed_i = int(uncomputed)
                adm_reqs_i, adm_toks_i = int(adm_reqs), int(adm_toks)
                disp_toks = counters[idx]
                disp_reqs = counters[reqs_off + idx]

                # Catch up if an external non-SHM client sent work to this rank.
                if adm_toks_i > disp_toks:
                    disp_toks = counters[idx] = adm_toks_i
                if adm_reqs_i > disp_reqs:
                    disp_reqs = counters[reqs_off + idx] = adm_reqs_i

                if (
                    waiting_i == 0
                    and running_i == 0
                    and uncomputed_i == 0
                    and (disp_toks > adm_toks_i or disp_reqs > adm_reqs_i)
                    and (now_ms - counters[ts_off + idx]) >= _DEFAULT_IDLE_HEAL_MS
                ):
                    disp_toks = counters[idx] = adm_toks_i
                    disp_reqs = counters[reqs_off + idx] = adm_reqs_i

                tok_score = float(uncomputed_i + disp_toks - adm_toks_i)
                req_score = float(waiting_i + running_i + disp_reqs - adm_reqs_i)
                if waiting_i:
                    kv_excess = max(0.0, float(kv_usage) - 0.5)
                    if kv_excess > 0.0:
                        req_score += waiting_i * 6.0 * kv_excess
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
        if self._shared is not None:
            return self._select_engine_index_shm(current_counts, request)

        num_engines = len(current_counts)
        min_score = (float(sys.maxsize), float(sys.maxsize))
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
            score = (self._token_score(entry, eng, inflight), req_score)
            if score < min_score:
                min_score = score
                eng_index = idx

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
            elif eng_index is not None:
                shared = self._shared
                now_ms = _monotonic_ms()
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
        prompt_tokens = self._prompt_tokens(request)
        optimistic = self._optimistic_entries.get(engine)
        if optimistic is not None and request.request_id in optimistic[1]:
            entry, ids = optimistic
            ids.remove(request.request_id)
            entry[0] -= 1
            entry[3] -= prompt_tokens
        if self._last_shm_selected_req_id == request.request_id:
            self._last_shm_selected_req_id = None
        if self._shared is not None and eng_index is not None:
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
