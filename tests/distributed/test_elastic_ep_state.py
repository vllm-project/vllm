# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.config import ParallelConfig, VllmConfig
from vllm.distributed.elastic_ep.elastic_state import (
    ElasticEPScalingState,
    ScaleUpExistingEngineState,
)
from vllm.distributed.elastic_ep.external_elastic_ep import (
    ExternalElasticEPScaleCoordinator,
)
from vllm.v1.engine import ReconfigureDistributedRequest


def _scale_coordinator(**parallel_kwargs):
    config = VllmConfig(parallel_config=ParallelConfig(**parallel_kwargs))
    return ExternalElasticEPScaleCoordinator(
        MagicMock(client_index=0, vllm_config=config)
    )


@pytest.mark.parametrize(
    ("target", "reason"), [(1, "sparse"), (3, "Restore at least 4")]
)
def test_incomplete_topology_rejected_before_bootstrap(target, reason):
    coordinator = _scale_coordinator(data_parallel_size=4, data_parallel_rank=1)
    coordinator.client.live_dp_ranks = [1, 3]
    with pytest.raises(ValueError, match=reason):
        asyncio.run(coordinator.prepare(target))
    assert coordinator.active_epoch is None
    coordinator.client.call_utility_async.assert_not_called()


def _commit_state_after_fault():
    from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel

    parallel_config = ParallelConfig(data_parallel_rank=3, data_parallel_size=4)
    engine = SimpleNamespace(
        engine_index=3,
        vllm_config=VllmConfig(parallel_config=parallel_config),
        output_queue=Queue(),
        dp_store=MagicMock(),
        model_executor=SimpleNamespace(failure_callback=None),
    )
    engine.dp_store.compare_set.return_value = b"ready"
    sentinel = engine.ft_sentinel = EngineCoreSentinel(engine, parallel_config)
    sentinel._recover_and_vote = MagicMock()
    sentinel._dead_dp_ranks = {2}

    state = object.__new__(ElasticEPScalingState)
    state.engine_core_ref = lambda: engine
    state.vllm_config = engine.vllm_config
    state.old_dp_group = object()
    state.state = ScaleUpExistingEngineState.COMMIT_SCALE_UP
    state.commit_requested = True
    state.reconfig_request = ReconfigureDistributedRequest(
        new_data_parallel_size=4,
        new_data_parallel_rank=3,
        new_data_parallel_rank_local=0,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29860,
        new_data_parallel_master_port_list=[],
        coord_store_port=29861,
    )
    state._commit_new_dp_group = MagicMock()
    state._collective_rpc = MagicMock()
    state._send_reconfigure_finished = MagicMock()
    return state, sentinel


@pytest.mark.parametrize("commit_fails", [False, True])
def test_scale_up_rebases_fault_state_only_after_successful_commit(commit_fails):
    from vllm.v1.fault_tolerance.utils import FaultToleranceRequest

    state, sentinel = _commit_state_after_fault()
    if commit_fails:
        state._collective_rpc.side_effect = RuntimeError("worker commit failed")
        with pytest.raises(RuntimeError, match="worker commit failed"):
            state._progress_existing_engine()
        assert sentinel._dead_dp_ranks == {2}
        assert sentinel.engine.output_queue.empty()
        return

    assert state._progress_existing_engine()
    request = FaultToleranceRequest(
        "scale_down", {"removed_dp_ranks": [2]}, request_id="shrink-2"
    )
    sentinel.scale_down(request)

    # A replacement may reuse a previously dead rank. Only this cycle's
    # failure belongs in the worker recovery request.
    assert request.params["dead_dp_ranks"] == [2]
    _, output = sentinel.engine.output_queue.get_nowait()
    assert output.engine_index == 3
    assert output.utility_output.result.result == {
        "id": 3,
        "status": "healthy",
    }
