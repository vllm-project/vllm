# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Mapping

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (  # noqa: E501
    StoreJobSink,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.boundary import (  # noqa: E501
    build_aligned_boundary_store_jobs,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import StoreTrigger


class OnHandoffStoreHandler(StoreTriggerHandler):
    """Stores the state blocks that the KV cache manager hands off
    (StoreTrigger.ON_HANDOFF).

    The hand-off arrives when a recurrent state block is about to be reused.
    Its source is short-lived, so every store mode stores it at the same step.
    """

    trigger = StoreTrigger.ON_HANDOFF

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        # The aligned boundary and CoW sources come from the scheduler output.
        return None

    @override
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        block_state = scheduler_output.kv_connector_block_state
        handoffs = block_state.boundary_state_offloads if block_state else None
        if not handoffs:
            return
        build_aligned_boundary_store_jobs(
            self._config, self._events_tracker, handoffs, req_states, sink
        )
