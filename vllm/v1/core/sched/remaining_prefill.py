# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus


class RemainingPrefillAsyncScheduler(AsyncScheduler):
    """Order unstarted waiting requests by GPU-uncached prefill work."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (
            self.policy != SchedulingPolicy.FCFS
            or self.scheduler_config.cache_aware_admission_window
        ):
            raise ValueError(
                "Remaining-prefill ordering requires FCFS and "
                "cache_aware_admission_window=0"
            )

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        waiting = list(self.waiting)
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
        return super().schedule(throttle_prefills=throttle_prefills)
