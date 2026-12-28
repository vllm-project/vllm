# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in admission ordering for requests with independent latency hints."""

from itertools import islice
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

_MAX_BYPASSES = 6
_WEIGHTS = {"slow": 0.0, "normal": 0.5, "fast": 0.75, "ultra_fast": 1.0}


def _weight(request: Request, key: str) -> float:
    params = request.sampling_params
    if params is not None and isinstance(params.extra_args, dict):
        value = params.extra_args.get(key)
        if isinstance(value, str) and len(value) <= len("ultra_fast"):
            return _WEIGHTS.get(value, 0.5)
    return 0.5


class LatencyTierScheduler(Scheduler):
    """Use one bounded promotion per step for colocated FCFS serving."""

    def __new__(cls, *args, **kwargs):
        config = kwargs["vllm_config"] if "vllm_config" in kwargs else args[0]
        if config.diffusion_config is not None:
            raise ValueError("Latency tiers require autoregressive generation.")
        if cls is LatencyTierScheduler and config.scheduler_config.async_scheduling:
            cls = LatencyTierAsyncScheduler
        return super().__new__(cls)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._ranked_step = -1
        self._bypasses: WeakKeyDictionary[Request, int] = WeakKeyDictionary()

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        queue = super()._next_waiting_queue(take_async_kv)
        if (
            self._ranked_step != self.current_step
            and self.policy == SchedulingPolicy.FCFS
            and self.connector is None
            and self.ec_connector is None
            and not self.cache_aware_window
            and self.prefill_hold is None
            and self.scheduler_config.prefill_schedule_interval == 1
            and queue is self.waiting
            and len(queue) > 1
        ):
            self._ranked_step = self.current_step
            self._promote_waiter(queue)
        return queue

    def _promote_waiter(self, queue: RequestQueue) -> None:
        candidates = []
        for req in islice(queue, _MAX_BYPASSES + 1):
            if (
                req.status != RequestStatus.WAITING
                or req.num_computed_tokens
                or req.num_preemptions
                or req.resumable
                or req.lora_request is not None
                or req.mm_features
                or req.sampling_params is None
                or self._bypasses.get(req, 0) >= _MAX_BYPASSES
            ):
                break
            candidates.append(req)

        if len(candidates) < 2:
            return
        weights = [
            (_weight(r, "ttft_tier"), _weight(r, "tpot_tier")) for r in candidates
        ]
        if all(pair == (0.5, 0.5) for pair in weights):
            return

        # A sensitive decode makes prompt work more expensive relative to
        # holding a slot for a long generation. Neither length is a prediction.
        pressure = 0.0
        count = 0
        for req in self.running:
            if req.num_computed_tokens >= req.num_prompt_tokens:
                pressure += max(0.0, 2 * _weight(req, "tpot_tier") - 1)
                count += 1
        pressure = pressure / count if count else 0.5
        prompt = max(r.num_prompt_tokens for r in candidates)
        output = max(r.max_tokens for r in candidates)
        if not prompt or not output:
            return

        def score(i: int) -> float:
            req = candidates[i]
            # An unsplittable prompt can block the whole waiting queue.
            # Estimate one token per running decode before promoting it.
            if (
                not self.scheduler_config.enable_chunked_prefill
                and req.num_prompt_tokens + count > self.max_num_scheduled_tokens
            ):
                return float("-inf")
            first, stream = weights[i]
            return (
                first
                + 0.25 * stream
                - pressure * req.num_prompt_tokens / prompt
                - (1 - pressure) * req.max_tokens / output
            )

        winner = max(range(len(candidates)), key=score)
        if winner == 0:
            return
        # Count even an unsuccessful admission attempt. Repeated KV misses
        # and cancellations cannot renew a waiter's bypass allowance.
        skipped = [queue.pop_request() for _ in range(winner)]
        selected = queue.pop_request()
        for req in reversed(skipped):
            self._bypasses[req] = self._bypasses.get(req, 0) + 1
            queue.prepend_request(req)
        queue.prepend_request(selected)


class LatencyTierAsyncScheduler(LatencyTierScheduler, AsyncScheduler): ...
