# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in admission ordering for requests with independent latency hints."""

from itertools import islice
from weakref import WeakKeyDictionary

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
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
        self._promotion_budget = 0
        self._bypasses: WeakKeyDictionary[Request, int] = WeakKeyDictionary()

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self._promotion_budget = 0
        if (
            len(self.waiting) > 1
            and self.policy == SchedulingPolicy.FCFS
            and self.connector is None
            and self.ec_connector is None
            and not self.cache_aware_window
            and self.prefill_hold is None
            and self.scheduler_config.prefill_schedule_interval == 1
            and self.pp_microbatch_cap is None
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
        ):
            self._promotion_budget = self._prefill_budget()
        return super().schedule(throttle_prefills)

    def _prefill_budget(self) -> int:
        spec = self.vllm_config.speculative_config
        if self.scheduler_config.enable_chunked_prefill and spec is None:
            # The native waiting loop already has room for one token.
            return 1

        # Snapshot work before the running loop clears each draft list.
        running = sum(
            max(
                1,
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens,
            )
            for r in self.running
        )
        slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        inputs = self.scheduler_config.max_num_batched_tokens - slots * (
            len(self.running) + 1
        )
        remaining = min(self.max_num_scheduled_tokens, inputs) - running
        # A one-token cache miss can be padded even with chunked prefill.
        if self.dynamic_sd_lookup is None and remaining <= self.num_spec_tokens:
            return 0
        return remaining

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        queue = super()._next_waiting_queue(take_async_kv)
        if self._promotion_budget > 0 and queue is self.waiting:
            self._promote_waiter(queue)
            self._promotion_budget = 0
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
            if (
                not self.scheduler_config.enable_chunked_prefill
                and req.num_tokens > self._promotion_budget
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
