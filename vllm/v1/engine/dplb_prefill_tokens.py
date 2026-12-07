# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill-token-aware load balancing helper for `DPLBAsyncMPClient`."""

import math
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from itertools import islice

from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.v1.engine import EngineCoreRequest

# Boltzmann soft-argmin parameters used only with multiple API servers
# (`client_count > 1`) so concurrent servers spread across similarly loaded
# ranks instead of all herding onto the same least-loaded rank between
# coordinator snapshots.
_SOFTMAX_TEMP_RATIO = 0.20
_MAX_STEP_TEMP_FLOOR = 8192
_MAX_EXP_ARG = 50.0


class PrefillTokenDPLB:
    """Balances internal DP routing by remaining uncomputed prompt tokens.

    Intended for prefill-only / disaggregated P-nodes. Ranks engines by
    `(tok_score, req_score)` so requests with heterogeneous prompt lengths
    spread prefill compute evenly across DP ranks.

    With multiple API servers (`client_count > 1`), optimistic updates are
    local to each client process and `tok_score` rarely ties under backlog.
    When token loads differ across engines, selection uses Boltzmann
    soft-argmin sampling (scaled by the mean token load and floored by one
    prefill step, up to 8192 tokens) so concurrent servers spread across
    similarly loaded ranks instead of herding onto a single rank. Single-client
    deployments (`client_count == 1`) and exact token ties (including idle or
    decode-only states) use deterministic `(tok_score, req_score)` argmin.
    """

    def __init__(
        self,
        client_count: int,
        max_num_batched_tokens: int = 2048,
        rng: random.Random | None = None,
    ) -> None:
        self.client_count = client_count
        self._step_temp_floor = float(
            min(max(1, max_num_batched_tokens), _MAX_STEP_TEMP_FLOOR)
        )
        self._rng = rng if rng is not None else random.Random()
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

    def _token_score(
        self,
        entry: list[int | float],
        engine: bytes,
        inflight: int,
    ) -> float:
        waiting, running, kv_cache_usage, uncomputed = entry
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

    def on_request_dispatched(self, engine: bytes, request: EngineCoreRequest) -> None:
        self._inflight_tokens[engine][request.request_id] = self._prompt_tokens(request)

    def on_request_finished(self, engine: bytes, request_id: str) -> None:
        if eng_toks := self._inflight_tokens.get(engine):
            eng_toks.pop(request_id, None)

    def on_engines_removed(self, engines: Iterable[bytes]) -> None:
        for engine in engines:
            self._inflight_tokens.pop(engine, None)
            self._optimistic_entries.pop(engine, None)
