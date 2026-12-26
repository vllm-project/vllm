# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import islice

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus

# ponytail: probe only the queue head; raise if deeper requests should be ranked.
_WINDOW = 256


class RemainingPrefillAsyncScheduler(AsyncScheduler):
    """Order unstarted waiting requests by GPU-uncached prefill work."""

    def __init__(self, vllm_config, *args, **kwargs) -> None:
        # Validate before the base class allocates the KV cache manager etc.
        sc = vllm_config.scheduler_config
        if SchedulingPolicy(sc.policy) != SchedulingPolicy.FCFS or (
            vllm_config.cache_config.enable_prefix_caching
            and sc.cache_aware_admission_window
        ):
            raise ValueError(
                "Remaining-prefill ordering requires FCFS and "
                "cache_aware_admission_window=0"
            )
        if sc.max_num_inflight_kv_loads or sc.max_async_kv_loads_per_step:
            # _next_waiting_queue compares queue heads by arrival_time, which
            # this ordering would violate.
            raise ValueError(
                "Remaining-prefill ordering does not support async KV loads"
            )
        super().__init__(vllm_config, *args, **kwargs)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # Reordering probes the prefix cache per request, so skip steps that
        # cannot admit anything and bound the probed window.
        hold = self.prefill_hold
        if (
            len(self.waiting) > 1
            and self._pause_state != PauseState.PAUSED_ALL
            and not (hold.hold if hold is not None else throttle_prefills)
            and len(self.running) + self.num_waiting_for_streaming_input
            < self.max_num_active_reqs
        ):
            self._reorder_waiting()
        return super().schedule(throttle_prefills=throttle_prefills)

    def _reorder_waiting(self) -> None:
        waiting = list(islice(self.waiting, _WINDOW))
        slots = [
            i
            for i, request in enumerate(waiting)
            if request.status == RequestStatus.WAITING
            and not request.num_computed_tokens
        ]
        if len(slots) > 1:
            get_cached = self.kv_cache_manager.get_num_cached_tokens
            remaining = {
                i: max(1, waiting[i].num_tokens - get_cached(waiting[i])) for i in slots
            }
            order = sorted(
                slots, key=lambda i: (remaining[i], waiting[i].arrival_time, i)
            )
            if order != slots:
                reordered = list(waiting)
                for slot, source in zip(slots, order):
                    reordered[slot] = waiting[source]
                self.waiting.remove_requests(waiting)
                for request in reversed(reordered):
                    self.waiting.prepend_request(request)
