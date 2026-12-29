# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class SlotAwarePrefillScheduler(AsyncScheduler):
    """Defer slot-limited prefill admission until terminal results are applied.

    Use on a dedicated prefill producer when active slots repeatedly split
    the waiting queue. Waiting can cost overlap if token or KV budgets bind first.
    """

    def should_schedule(self) -> bool:
        if not super().should_schedule():
            return False

        free = self.max_num_active_reqs - len(self.running)
        if not self.running or not 0 < free < len(self.waiting):
            return True

        kv = self.vllm_config.kv_transfer_config
        if (
            kv is None
            or not kv.is_kv_producer
            or kv.is_kv_consumer
            or self.use_pp
            or self.parallel_config.data_parallel_size != 1
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
        ):
            return True

        # Let EngineCore apply the pending result before committing a partial batch.
        return not all(self._needs_no_more_steps(req) for req in self.running)
