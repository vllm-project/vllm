# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.v1.core.utils import (
    create_requests,
    mock_kv,
)
from tests.v1.core.utils import (
    create_scheduler as create_core_scheduler,
)
from vllm.config.kv_transfer import KVCacheAccess, KVTransferConfig
from vllm.config.vllm import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_mock_connector,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)


def _make_step_output(
    scheduler_output: SchedulerOutput,
    token_id: int = 0,
    kv_connector_output: KVConnectorOutput | None = None,
) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[token_id] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=kv_connector_output,
    )


@pytest.mark.parametrize(
    "completion_order", ["recv_then_send", "send_then_recv", "same_step"]
)
def test_dual_send_and_aborted_recv_waits_for_both_before_freeing(completion_order):
    """A finished request holding both an aborted async KV receive and a pending
    async KV send must keep its blocks and transfer-polling flag alive until
    BOTH completions arrive, regardless of order."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy="recompute"))
    block_size = scheduler.block_size
    request = create_request(num_tokens=3 * block_size)
    scheduler.add_request(request)

    connector = create_mock_connector()
    connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    connector.get_num_new_matched_tokens.return_value = (2 * block_size, True)
    connector.request_finished.return_value = (True, None)
    connector.take_events.return_value = ()
    scheduler.connector = connector

    block_pool = scheduler.kv_cache_manager.block_pool
    free_before = block_pool.get_num_free_blocks()

    sched_out = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert block_pool.get_num_free_blocks() < free_before
    free_while_loading = block_pool.get_num_free_blocks()

    # Abort while async receive is in flight AND connector reports a pending send.
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    assert request.request_id in scheduler.requests
    assert request.request_id in scheduler._aborted_kv_loads
    assert request.request_id in scheduler._pending_kv_sends
    assert request.request_id in scheduler._kv_transfer_req_ids
    assert block_pool.get_num_free_blocks() == free_while_loading

    req_id = request.request_id
    if completion_order == "recv_then_send":
        out1 = create_model_runner_output([], finished_recving={req_id})
        scheduler.update_from_output(sched_out, out1)
        # Send still pending: blocks and polling state must stay alive.
        assert req_id in scheduler.requests
        assert req_id not in scheduler._aborted_kv_loads
        assert req_id in scheduler._pending_kv_sends
        assert req_id in scheduler._kv_transfer_req_ids
        assert block_pool.get_num_free_blocks() == free_while_loading

        sched_out2 = scheduler.schedule()
        assert sched_out2.has_pending_kv_transfers
        out2 = create_model_runner_output([], finished_sending={req_id})
        scheduler.update_from_output(sched_out2, out2)
    elif completion_order == "send_then_recv":
        out1 = create_model_runner_output([], finished_sending={req_id})
        scheduler.update_from_output(sched_out, out1)
        # Aborted receive still in flight: blocks and polling state must stay alive.
        assert req_id in scheduler.requests
        assert req_id in scheduler._aborted_kv_loads
        assert req_id not in scheduler._pending_kv_sends
        assert req_id in scheduler._kv_transfer_req_ids
        assert block_pool.get_num_free_blocks() == free_while_loading

        sched_out2 = scheduler.schedule()
        assert sched_out2.has_pending_kv_transfers
        out2 = create_model_runner_output([], finished_recving={req_id})
        scheduler.update_from_output(sched_out2, out2)
    else:
        out = create_model_runner_output(
            [], finished_recving={req_id}, finished_sending={req_id}
        )
        scheduler.update_from_output(sched_out, out)
        scheduler.schedule()

    assert req_id not in scheduler.requests
    assert not scheduler._aborted_kv_loads
    assert not scheduler._pending_kv_sends
    assert not scheduler._kv_transfer_req_ids
    assert block_pool.get_num_free_blocks() == free_before
    assert_scheduler_empty(scheduler)


def test_unexpected_and_duplicate_kv_transfer_completions_do_not_crash():
    """Duplicate, unknown, or out-of-phase send/recv notifications must not
    raise AssertionError or prematurely release blocks."""
    scheduler = create_scheduler(create_vllm_config())
    block_size = scheduler.block_size
    request = create_request(num_tokens=2 * block_size, max_tokens=2)
    scheduler.add_request(request)

    connector = create_mock_connector()
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.request_finished.return_value = (True, None)
    connector.take_events.return_value = ()
    scheduler.connector = connector

    block_pool = scheduler.kv_cache_manager.block_pool
    free_before = block_pool.get_num_free_blocks()

    sched_out = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING

    # Spurious send/recv notifications for a still-running request and an unknown ID.
    spurious_out = _make_step_output(
        sched_out,
        token_id=1,
        kv_connector_output=KVConnectorOutput(
            finished_sending={request.request_id, "unknown-send"},
            finished_recving={request.request_id, "unknown-recv"},
        ),
    )
    scheduler.update_from_output(sched_out, spurious_out)
    assert request.request_id in scheduler.requests
    assert request.status == RequestStatus.RUNNING

    # Finish request with a pending send, then deliver a spurious recv first.
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    assert request.request_id in scheduler._pending_kv_sends
    assert request.request_id not in scheduler._aborted_kv_loads
    free_while_sending = block_pool.get_num_free_blocks()
    assert free_while_sending < free_before

    sched_out2 = scheduler.schedule()
    scheduler.update_from_output(
        sched_out2,
        create_model_runner_output([], finished_recving={request.request_id}),
    )
    # Must still keep blocks pinned while send is pending.
    assert request.request_id in scheduler.requests
    assert request.request_id in scheduler._pending_kv_sends
    assert block_pool.get_num_free_blocks() == free_while_sending

    # Complete the send, then deliver a duplicate send notification.
    sched_out3 = scheduler.schedule()
    scheduler.update_from_output(
        sched_out3,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    assert block_pool.get_num_free_blocks() == free_before
    assert_scheduler_empty(scheduler)

    sched_out4 = scheduler.schedule()
    scheduler.update_from_output(
        sched_out4,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("cancel_result", [True, False, "unspecced_mock"])
def test_cancel_unsubmitted_load_hook_on_abort(cancel_result):
    """When a connector confirms an aborted async load was never submitted to
    workers, blocks are freed immediately; False and unspecced mocks keep the
    existing delayed-free behavior."""
    scheduler = create_scheduler(create_vllm_config())
    block_size = scheduler.block_size
    request = create_request(num_tokens=3 * block_size)
    scheduler.add_request(request)

    connector = create_mock_connector()
    connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    connector.get_num_new_matched_tokens.return_value = (2 * block_size, True)
    connector.request_finished.return_value = (False, None)
    connector.take_events.return_value = ()
    if cancel_result != "unspecced_mock":
        connector.cancel_unsubmitted_load.return_value = cancel_result
    scheduler.connector = connector

    block_pool = scheduler.kv_cache_manager.block_pool
    free_before = block_pool.get_num_free_blocks()

    sched_out = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert block_pool.get_num_free_blocks() < free_before

    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    connector.cancel_unsubmitted_load.assert_called_once_with(request.request_id)

    if cancel_result is True:
        assert request.request_id not in scheduler.requests
        assert not scheduler._aborted_kv_loads
        assert not scheduler._kv_transfer_req_ids
        assert block_pool.get_num_free_blocks() == free_before
        scheduler.schedule()
        assert_scheduler_empty(scheduler)
    else:
        assert request.request_id in scheduler.requests
        assert request.request_id in scheduler._aborted_kv_loads
        assert block_pool.get_num_free_blocks() < free_before
        scheduler.update_from_output(
            sched_out,
            create_model_runner_output([], finished_recving={request.request_id}),
        )
        assert block_pool.get_num_free_blocks() == free_before
        scheduler.schedule()
        assert_scheduler_empty(scheduler)


def test_multi_connector_forwards_cancel_unsubmitted_load():
    """MultiConnector forwards cancel_unsubmitted_load to the child chosen for
    the request, and KVConnectorBase_V1 defaults to False."""
    assert KVConnectorBase_V1.cancel_unsubmitted_load(Mock(), "req-0") is False

    c0 = Mock()
    c1 = Mock()
    c1.cancel_unsubmitted_load.return_value = True

    multi = object.__new__(MultiConnector)
    multi._connectors = [c0, c1]
    multi._requests_to_connector = {"req-1": 1}

    assert multi.cancel_unsubmitted_load("req-unknown") is False
    assert multi.cancel_unsubmitted_load("req-1") is True
    c0.cancel_unsubmitted_load.assert_not_called()
    c1.cancel_unsubmitted_load.assert_called_once_with("req-1")


@pytest.mark.parametrize("on_demand", [False, True], ids=["cached", "on_demand"])
def test_failed_load_retry_does_not_self_deadlock_on_own_reservation(on_demand):
    """A 0-block failed async KV load under kv_load_failure_policy=recompute
    retains its reservation to keep other new async loads from overcommitting,
    but must exclude its own reservation when retrying an async load so it
    cannot self-deadlock when free_blocks < 2 * full_sequence_blocks."""
    scheduler = create_core_scheduler(
        num_blocks=16, use_kv_connector=mock_kv(matched_tokens=96, is_async=True)
    )
    scheduler.recompute_kv_load_failures = True
    if on_demand:
        scheduler._reserve_parked = (  # type: ignore[method-assign]
            scheduler._inflight_prefills.add
        )
        scheduler._unreserve_parked = (  # type: ignore[method-assign]
            lambda _: None
        )

    failed, other = create_requests(2, num_tokens=160, req_ids=["failed", "other"])
    scheduler.add_request(failed)
    out1 = scheduler.schedule()
    assert failed.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Simulate total load failure under recompute policy.
    ids = {failed.request_id}
    scheduler.update_from_output(
        out1, create_model_runner_output([], finished_recving=ids, failed_recving=ids)
    )

    # First retry waits on deferred lookup (0 blocks held, 10-block reservation kept).
    lookups = {"failed": (None, False), "other": (96, True)}
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = (  # type: ignore[method-assign]
        lambda r, _: lookups[r.request_id]
    )
    scheduler.schedule()
    assert failed.status == RequestStatus.WAITING
    assert failed.num_computed_tokens == 0

    # Another request still sees failed's reservation and cannot overcommit.
    scheduler.add_request(other)
    scheduler.schedule()
    assert other.status == RequestStatus.WAITING

    # When failed itself retries an async load on a 15-free-block pool (< 2 * 10),
    # it excludes its own reservation and is admitted instead of self-deadlocking.
    lookups["failed"] = (96, True)
    scheduler.schedule()
    assert failed.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert other.status == RequestStatus.WAITING


def test_defer_prefills_demotes_zero_block_failed_load_out_of_kv_holding_waiting():
    """Under defer_prefills (throttle_prefills=True with a running decode), a
    0-block failed KV load promoted at the head of kv_holding_waiting must be
    demoted to waiting instead of head-of-line stalling decode-ready KV holders
    behind it."""
    block_size = 16
    scheduler = create_core_scheduler(
        num_blocks=64,
        block_size=block_size,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=True),
    )
    scheduler.recompute_kv_load_failures = True

    # Start a running decode request so defer_prefills activates when throttled.
    decode_req, failed_req, ready_req = create_requests(
        3, num_tokens=32, max_tokens=8, req_ids=["decode", "failed", "ready"]
    )
    lookups: dict[str, tuple[int | None, bool]] = {
        "decode": (0, False),
        "failed": (16, True),
        "ready": (32, True),
    }
    assert scheduler.connector is not None
    scheduler.connector.get_num_new_matched_tokens = (  # type: ignore[method-assign]
        lambda r, _: lookups[r.request_id]
    )

    scheduler.add_request(decode_req)
    out0 = scheduler.schedule()
    scheduler.update_from_output(out0, _make_step_output(out0, token_id=1))
    assert decode_req in scheduler.running
    assert not decode_req.is_prefill_chunk

    # Queue failed_req ahead of ready_req; both enter kv_holding_waiting via async load.
    scheduler.add_request(failed_req)
    scheduler.add_request(ready_req)
    out1 = scheduler.schedule()
    assert failed_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert ready_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # failed_req fails completely (0 blocks); ready_req succeeds with 100% hit.
    scheduler.update_from_output(
        out1,
        _make_step_output(
            out1,
            token_id=2,
            kv_connector_output=KVConnectorOutput(
                finished_recving={failed_req.request_id, ready_req.request_id},
                failed_recving={failed_req.request_id},
            ),
        ),
    )
    # On retry, failed_req falls back to local recompute (0 external tokens).
    lookups["failed"] = (0, False)

    # Throttled step: failed_req must be demoted to waiting and ready_req must
    # immediately be admitted to running instead of being head-of-line blocked.
    out2 = scheduler.schedule(throttle_prefills=True)
    assert ready_req in scheduler.running
    assert ready_req.request_id in out2.num_scheduled_tokens
    assert failed_req not in scheduler.running
    assert failed_req in scheduler.waiting
    assert failed_req not in scheduler.kv_holding_waiting


def test_producer_swa_remove_skipped_blocks_defers_free_until_send_finishes():
    """When connector.request_finished returns delay_free=True on an SWA model,
    _connector_finished must still null out-of-window slots in the block table
    handed to the connector, but must NOT return those physical blocks to
    block_pool until finished_sending arrives (preventing async STORE UAF)."""
    block_size = 16
    sliding_window = 16
    num_prompt_tokens = 100  # 5 full out-of-window blocks once settled

    scheduler = create_core_scheduler(
        block_size=block_size,
        num_blocks=64,
        async_scheduling=False,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
        kv_role="kv_both",
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
            sliding_window=sliding_window,
        ),
    )
    assert scheduler.connector is not None
    handed_block_ids: list[list[int]] = []

    def request_finished(request, block_ids):
        handed_block_ids.append(list(block_ids))
        return True, None

    scheduler.connector.request_finished = request_finished  # type: ignore[method-assign]

    request = create_requests(
        num_requests=1, num_tokens=num_prompt_tokens, block_size=block_size
    )[0]
    block_pool = scheduler.kv_cache_manager.block_pool
    free_before = block_pool.get_num_free_blocks()

    scheduler.add_request(request)
    out0 = scheduler.schedule()
    scheduler.update_from_output(out0, _make_step_output(out0, token_id=1))
    assert request.num_in_flight_tokens == 0
    free_after_prefill = block_pool.get_num_free_blocks()
    assert free_after_prefill < free_before

    # Abort right after prefill settles while connector delays free for async STORE.
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)

    # Connector saw nulled out-of-window slots, yet ZERO physical blocks were
    # returned to block_pool while delay_free=True is active.
    assert len(handed_block_ids) == 1
    assert handed_block_ids[0].count(0) == 5
    assert block_pool.get_num_free_blocks() == free_after_prefill
    assert len(scheduler._delayed_skipped_blocks[request.request_id]) == 5

    # Once finished_sending arrives, both remaining and skipped blocks are freed.
    out1 = scheduler.schedule()
    scheduler.update_from_output(
        out1,
        create_model_runner_output([], finished_sending={request.request_id}),
    )
    assert block_pool.get_num_free_blocks() == free_before
    assert not scheduler._delayed_skipped_blocks
    assert_scheduler_empty(scheduler)


def test_aborted_async_load_skips_remove_skipped_blocks_in_connector_finished():
    """An aborted request with an in-flight async KV load must not have its SWA
    blocks detached or freed by _connector_finished before finished_recving."""
    block_size = 16
    sliding_window = 16
    num_prompt_tokens = 100

    scheduler = create_core_scheduler(
        block_size=block_size,
        num_blocks=64,
        async_scheduling=False,
        use_kv_connector=mock_kv(matched_tokens=96, is_async=True),
        kv_role="kv_both",
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
            sliding_window=sliding_window,
        ),
    )
    request = create_requests(
        num_requests=1, num_tokens=num_prompt_tokens, block_size=block_size
    )[0]
    block_pool = scheduler.kv_cache_manager.block_pool
    free_before = block_pool.get_num_free_blocks()

    scheduler.add_request(request)
    out0 = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    free_while_loading = block_pool.get_num_free_blocks()
    assert free_while_loading < free_before

    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    # No blocks may be returned to block_pool while the async load writes them.
    assert block_pool.get_num_free_blocks() == free_while_loading
    assert not scheduler._delayed_skipped_blocks

    scheduler.update_from_output(
        out0,
        create_model_runner_output([], finished_recving={request.request_id}),
    )
    assert block_pool.get_num_free_blocks() == free_before
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_post_init_kv_transfer_config_runs_before_resolve_extensible_kv_cache(
    monkeypatch,
):
    """VllmConfig must populate kv_transfer_config from kv_offloading_* before
    _resolve_extensible_kv_cache inspects kv_transfer_config.kv_cache_access()."""
    import vllm.platforms as platforms_mod

    monkeypatch.setattr(
        platforms_mod,
        "current_platform",
        SimpleNamespace(
            device_type="cuda",
            is_cuda_alike=lambda: True,
            is_rocm=lambda: False,
            is_xpu=lambda: False,
        ),
    )
    monkeypatch.setattr(
        KVTransferConfig,
        "kv_cache_access",
        lambda self: (
            KVCacheAccess.LEGACY_IPC
            if self.kv_connector == "LMCacheMPConnector"
            else KVCacheAccess.IN_PROCESS
        ),
    )
    monkeypatch.setattr(
        KVTransferConfig,
        "uses_custom_mem_pool",
        lambda self: False,
    )

    config = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_offloading_size=4.0,
            kv_offloading_backend="lmcache",
            _extensible_kv_cache_resolved=False,
            enable_extensible_kv_cache=None,
            kv_cache_memory_bytes=None,
            num_gpu_blocks_override=None,
        ),
        parallel_config=SimpleNamespace(enable_elastic_ep=False),
        kv_transfer_config=None,
    )

    # Simulate the exact call order in VllmConfig.__post_init__:
    # _post_init_kv_transfer_config() precedes _resolve_extensible_kv_cache().
    VllmConfig._post_init_kv_transfer_config(config)
    VllmConfig._resolve_extensible_kv_cache(config)

    assert config.kv_transfer_config is not None
    assert config.kv_transfer_config.kv_connector == "LMCacheMPConnector"
    assert config.cache_config.enable_extensible_kv_cache is False

    # Verify via source inspection that VllmConfig.__post_init__ calls
    # _post_init_kv_transfer_config before _resolve_extensible_kv_cache.
    import inspect

    post_init_src = inspect.getsource(VllmConfig.__post_init__)
    pos_kv_transfer = post_init_src.index("self._post_init_kv_transfer_config()")
    pos_extensible = post_init_src.index("self._resolve_extensible_kv_cache()")
    assert pos_kv_transfer < pos_extensible
