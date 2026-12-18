# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import json
import threading
import weakref
from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.config import EPLBConfig, ParallelConfig, VllmConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    resolve_expert_load_stats_mode,
)
from vllm.config.utils import hash_config_cached
from vllm.distributed import expert_load as expert_load_module
from vllm.distributed.expert_load import (
    ExpertLoadLayer,
    ExpertLoadState,
    _record_expert_load,
    finish_expert_load_iteration,
    owned_token_span,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.model_executor.layers.fused_moe.expert_map_manager import ExpertMapManager
from vllm.platforms import current_platform
from vllm.v1.worker.expert_load_stats import (
    _EXPORT_EXECUTOR,
    ExpertLoadReporter,
    ExpertLoadStats,
    ExpertLoadStatsGroup,
    ExpertLoadStatsMetadata,
    ExpertLoadStatsSettings,
    _advance_trace_window,
    _balancedness_range,
    _can_flush_trace_window_locally,
    _coalesce_trace_drop_details,
    _copy_trace_rows,
    _destination_rank_counts,
    _ExpertLoadReportPlan,
    _filter_unowned_shared_counts,
    _make_report_plan,
    _PendingSummary,
    _reduce_to_ep_leader,
    _requires_sample,
    _resolve_static_slot_owners,
    _resolved_static_physical_to_global,
    _static_slot_ownership,
    _SummaryJobOwner,
    _trace_drop_details,
    _trace_flush_steps,
    _trace_history_row,
    _trace_window_steps,
    _validate_eplb_trace_layout,
)
from vllm.v1.worker.gpu.eplb_utils import EPLBController, finish_eplb_step


def _make_shared_trace_stats(
    config: ExpertLoadStatsConfig,
    layers: list[int],
    num_experts: int,
    ranks: dict[str, int],
    device: torch.device,
    model_role: str = "target",
    **kwargs: Any,
) -> ExpertLoadStats:
    owner = ExpertLoadState(
        device,
        history_size=config.window_size + 1,
        trace_window_size=config.window_size,
    )
    model_state = owner.add_model(len(layers), num_experts)
    assert model_state.history_buffer is not None
    return ExpertLoadStats(
        config,
        layers,
        num_experts,
        ranks,
        device,
        expert_counts=[num_experts] * len(layers),
        shared_load_buffer=model_state.current,
        shared_trace_history=model_state.history_buffer,
        load_state=owner,
        model_role=model_role,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"log_interval": 0},
        {"window_size": 0},
        {"scope": "global"},
        {"trace": True},
        {"layers": [1]},
    ],
)
def test_reject_invalid_stats_config(kwargs):
    with pytest.raises(ValueError):
        ExpertLoadStatsConfig(**kwargs)


def test_stats_mode_preserves_omitted_and_explicit_semantics():
    assert resolve_expert_load_stats_mode(None, False) == "disabled"
    assert resolve_expert_load_stats_mode(None, True) == "legacy"
    assert resolve_expert_load_stats_mode(ExpertLoadStatsConfig(), True) == "disabled"
    assert (
        resolve_expert_load_stats_mode(
            ExpertLoadStatsConfig(trace_output_dir="unused"), True
        )
        == "disabled"
    )
    assert (
        resolve_expert_load_stats_mode(ExpertLoadStatsConfig(enabled=True), True)
        == "explicit"
    )


@pytest.mark.parametrize(
    "pcp_size,dcp_size,rank_assignments,expected",
    [
        (2, 1, [[[0], [1]], [[2], [3]]], [1, 1, 1, 1]),
        (1, 2, [[[0], [1]], [[0], [1]]], [2, 2, 0, 0]),
        (2, 2, [[[0], [1]], [[2], [3]], [[0], [1]], [[2], [3]]], [2, 2, 2, 2]),
    ],
)
@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_context_parallel_counts_each_router_execution(
    pcp_size, dcp_size, rank_assignments, expected
):
    counts_by_rank = []
    for assignments in rank_assignments:
        counts = torch.zeros(4, dtype=torch.int64, device="cuda")
        valid_tokens = torch.tensor(len(assignments), dtype=torch.int32, device="cuda")
        layer = ExpertLoadLayer(counts, valid_tokens, 0, 0, 1, False)
        for (expert,) in assignments:
            layer.record(torch.tensor([[expert]], dtype=torch.int32, device="cuda"))
        counts_by_rank.append(counts)

    torch.testing.assert_close(
        torch.stack(counts_by_rank).sum(dim=0),
        torch.tensor(expected, dtype=torch.int64, device="cuda"),
    )
    assert len(rank_assignments) == pcp_size * dcp_size


def test_dense_legacy_mode_skips_registration_vote(monkeypatch):
    config = VllmConfig()
    monkeypatch.setattr(
        ExpertLoadStats,
        "agree_optional_registration_attempt",
        Mock(side_effect=AssertionError("unexpected registration vote")),
    )
    assert (
        ExpertLoadStats.create_optional(
            config,
            None,
            torch.device("cpu"),
            attempted=False,
            model_role="target",
        )
        is None
    )


@pytest.mark.parametrize(
    "dp_size,ep_size,expected",
    [(1, 1, True), (1, 4, False), (2, 1, False)],
)
def test_local_trace_flush_requires_single_rank_ep_and_dp(dp_size, ep_size, expected):
    tracker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=dp_size)
        ),
        ep_group=SimpleNamespace(world_size=ep_size),
    )
    assert _can_flush_trace_window_locally([tracker]) is expected


def test_expert_load_state_owns_pass_and_history_lifecycle():
    owner = ExpertLoadState(torch.device("cpu"), history_size=3, policy_window_size=2)
    first = owner.add_model(num_layers=2, active_width=3, capacity=4)
    second = owner.add_model(num_layers=1, active_width=2)
    first.current.fill_(5)
    second.current.fill_(7)

    assert (
        owner.commit_step(policy_record=False, trace_record=True, clear_current=True)
        == 0
    )
    assert first.history_buffer is not None and second.history_buffer is not None
    torch.testing.assert_close(
        first.history_buffer[0], torch.full((2, 3), 5, dtype=torch.int32)
    )
    torch.testing.assert_close(
        second.history_buffer[0], torch.full((1, 2), 7, dtype=torch.int32)
    )
    assert owner.policy_eligibility is not None
    assert owner.policy_eligibility.tolist() == [False, False, False]
    assert owner.history_step == 1
    assert not first.current.any()
    assert not second.current.any()

    first.current.fill_(11)
    assert (
        owner.commit_step(policy_record=False, trace_record=False, clear_current=True)
        is None
    )
    assert owner.history_step == 1
    assert not first.current.any()

    owner.reset()
    assert owner.history_step == 0
    assert not first.storage.any()
    assert not second.storage.any()
    assert owner.policy_eligibility is not None
    assert not owner.policy_eligibility.any()


def test_expert_load_state_preserves_policy_history_when_resizing():
    owner = ExpertLoadState(torch.device("cpu"), history_size=3, policy_window_size=3)
    model = owner.add_model(1, active_width=3, capacity=4, separate_history=True)
    model.current.copy_(torch.tensor([[1, 2, 3]], dtype=torch.int32))
    owner.commit_step(policy_record=True, trace_record=False, clear_current=True)
    model.current.copy_(torch.tensor([[4, 5, 6]], dtype=torch.int32))
    owner.commit_step(policy_record=True, trace_record=False, clear_current=True)

    owner.set_active_width(model, 2, preserve_history=True)
    owner.reset(preserve_policy_history=True)

    assert owner.history_step == 2
    assert list(owner._policy_rows) == [0, 1]
    assert model.history_buffer is not None
    torch.testing.assert_close(
        model.history_buffer,
        torch.tensor([[[1, 2]], [[4, 5]], [[0, 0]]], dtype=torch.int32),
    )
    assert not model.current_buffer.any()


def test_shared_eplb_report_filters_non_observer_tp_rows():
    snapshot = torch.ones((3, 2, 4), dtype=torch.int64)
    shared_counts = [torch.ones(4), torch.ones(4)]

    _filter_unowned_shared_counts(snapshot, shared_counts, [True, False])

    torch.testing.assert_close(snapshot[:, 0], torch.ones((3, 4), dtype=torch.int64))
    torch.testing.assert_close(snapshot[:, 1], torch.zeros((3, 4), dtype=torch.int64))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("legacy", [False, True])
def test_fault_tolerance_reporting_remains_eligible(legacy, monkeypatch, caplog_vllm):
    parallel = ParallelConfig(
        enable_fault_tolerance=True,
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(log_balancedness=legacy),
    )
    config = VllmConfig(
        expert_load_stats_config=(
            None if legacy else ExpertLoadStatsConfig(enabled=True, log_interval=1)
        ),
        parallel_config=parallel,
    )
    controller = EPLBController(
        parallel,
        torch.device("cpu"),
        config.expert_load_stats_config,
    )
    if legacy:
        assert controller.compatibility_reporting
        assert controller.reporting_config is not None
        assert controller.reporting_config.enabled
        assert controller.reporting_config.log_interval == 1
        assert not controller.stats_enabled
        controller.state = SimpleNamespace(expert_rearrangement_step=0)
    else:
        assert not controller.compatibility_reporting
        assert ExpertLoadStats.validate(config) is None
    assert controller.reporting_config is not None
    stats = ExpertLoadStats(
        controller.reporting_config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cuda"),
        compatibility_mode=legacy,
    )
    stats.active = True
    monkeypatch.setattr(
        stats.reporter,
        "_stage_rank_summary",
        lambda counts, step, *_args, **_kwargs: stats.reporter.log_balancedness(
            step, counts.cpu().numpy()
        ),
    )
    runner = SimpleNamespace(
        eplb=controller,
        expert_load_stats=ExpertLoadStatsGroup([stats]),
    )
    runner.expert_load_stats.begin_step(1, report_step=controller.compatibility_step)
    stats.counts.fill_(1)
    finish_eplb_step(runner)
    expected_step = 0 if legacy else 1
    assert (
        f"Expert balancedness [target:unknown] step={expected_step} "
        in caplog_vllm.text
    )
    stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_compatibility_and_explicit_modes_share_stats_reporting(
    caplog_vllm, monkeypatch
):
    monkeypatch.setattr(
        "vllm.v1.worker.expert_load_stats._reduce_to_ep_leader",
        lambda *_args, **_kwargs: True,
    )
    parallel = ParallelConfig(
        enable_fault_tolerance=True,
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(log_balancedness=True, log_balancedness_interval=1),
    )
    compatibility = EPLBController(parallel, torch.device("cpu"))
    explicit = EPLBController(
        parallel,
        torch.device("cpu"),
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
    )
    assert compatibility.compatibility_reporting
    assert not explicit.compatibility_reporting
    assert compatibility.reporting_config == explicit.reporting_config

    for controller, expected_step in ((compatibility, 0), (explicit, 1)):
        controller.state = SimpleNamespace(expert_rearrangement_step=expected_step)
        stats = ExpertLoadStats(
            controller.reporting_config,
            [0, 1],
            4,
            {"dp_rank": 0},
            torch.device("cuda"),
            expert_counts=[4, 4],
            slot_owners=[np.array([0, 0, 1, 1])] * 2,
            ep_group_size=2,
            compatibility_mode=controller.compatibility_reporting,
        )
        stats.ep_group = SimpleNamespace(
            world_size=2, rank_in_group=0, device_group=object()
        )
        stats.active = True
        stats.counts.copy_(
            torch.tensor([[10, 20, 30, 10], [0, 10, 20, 30]], device="cuda")
        )

        def stage_rank_summary(
            counts, step, *_args, reporter=stats.reporter, **_kwargs
        ):
            reporter.log_balancedness(step, counts.cpu().numpy())

        stats.reporter._stage_rank_summary = stage_rank_summary
        runner = SimpleNamespace(
            eplb=controller, expert_load_stats=ExpertLoadStatsGroup([stats])
        )
        runner.expert_load_stats.begin_step(
            1, report_step=controller.compatibility_step
        )
        finish_eplb_step(runner)
        stats.close()

    lines = [
        record.getMessage()
        for record in caplog_vllm.records
        if record.getMessage().startswith("Expert balancedness")
    ]
    assert lines == [
        (
            "Expert balancedness [target:unknown] step=0 "
            "min/mean/max=0.6000/0.7375/0.8750"
        ),
        (
            "Expert balancedness [target:unknown] step=1 "
            "min/mean/max=0.6000/0.7375/0.8750"
        ),
    ]


@pytest.mark.parametrize("suppressed", [False, True])
def test_sentinel_retry_resets_stats_without_resetting_report_clock(
    suppressed, monkeypatch
):
    from vllm.v1.worker import expert_load_stats as stats_module
    from vllm.v1.worker.gpu.eplb_utils import finish_eplb_step
    from vllm.v1.worker.sentinel.eplb_redistribute import reset_eplb_async_state

    owner = ExpertLoadState(torch.device("cpu"), history_size=2, trace_window_size=2)
    load_state = owner.add_model(1, 2)
    stats = ExpertLoadStats(
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
        shared_load_buffer=load_state.current,
        shared_trace_history=load_state.history_buffer,
        load_state=owner,
    )
    stats.iteration = 11
    stats.counts.fill_(3)
    assert load_state.history_buffer is not None
    load_state.history_buffer.fill_(5)
    controller = EPLBController(ParallelConfig(), torch.device("cpu"))
    controller.set_suppressed(suppressed)
    tracker_group = ExpertLoadStatsGroup([stats])
    tracker_group.active = True

    runner = SimpleNamespace(
        eplb_state=None,
        eplb=controller,
        expert_load_stats=tracker_group,
        eep_eplb_suppressed=suppressed,
    )
    reset_eplb_async_state(runner.eplb_state, model_runner=runner)

    assert stats.iteration == 11
    assert tracker_group.report_groups[0].first_trace_step == 12
    assert not stats.counts.any()
    assert not load_state.history_buffer.any()
    assert stats.active == (not suppressed)
    if suppressed:
        reduce = Mock(side_effect=AssertionError("suppressed stats must not reduce"))
        monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)
        finish_eplb_step(runner)
        reduce.assert_not_called()
    else:
        stats.report_snapshot[0].fill_(1)
        plan = _make_report_plan(12, stats.config, trace_slot_available=True)
        assert plan is not None
        staged = Mock()
        stats.reporter._stage_rank_summary = staged
        stats._queue_report(12, plan, [], [0], {})
        assert staged.call_args.args[1] == 12
    stats.close()


@pytest.mark.parametrize(
    "timeout", [None, timedelta(seconds=5)], ids=["no-timeout", "finite-timeout"]
)
@pytest.mark.parametrize("suppressed", [False, True])
def test_sentinel_retry_agrees_on_group_trace_resume_iteration(timeout, suppressed):
    from vllm.v1.worker.sentinel.gpu_worker_sentinel import (
        _synchronize_expert_load_stats_iterations,
    )

    ep_group = SimpleNamespace(ranks=[10, 11], world_size=2, rank_in_group=0)
    stats = SimpleNamespace(
        iterations=[8, 8],
        iteration_for_tracker=lambda _index: 8,
        trackers=[
            SimpleNamespace(iteration=7, ep_group=ep_group),
            SimpleNamespace(iteration=8, ep_group=ep_group),
        ],
    )

    class RecoveryStore:
        def __init__(self):
            self.values = {"ft_stats_clock_4_10_11_1": b"9"}
            self.calls = []

        def set(self, key, value):
            self.calls.append(("set", key, value))
            self.values[key] = value

        def wait(self, keys, wait_timeout="unset", /):
            self.calls.append(("wait", keys, wait_timeout))
            assert keys == ["ft_stats_clock_4_10_11_0", "ft_stats_clock_4_10_11_1"]

        def get(self, key):
            self.calls.append(("get", key))
            return self.values[key]

    store = RecoveryStore()
    resume_iterations = _synchronize_expert_load_stats_iterations(
        SimpleNamespace(expert_load_stats=stats, eep_eplb_suppressed=suppressed),
        store,
        "4",
        set(),
        timeout,
    )

    if suppressed:
        assert resume_iterations is None
        assert store.calls == []
    else:
        assert resume_iterations == [9, 9]
        expected_wait_timeout = "unset" if timeout is None else timeout
        assert store.calls[1] == (
            "wait",
            ["ft_stats_clock_4_10_11_0", "ft_stats_clock_4_10_11_1"],
            expected_wait_timeout,
        )


def test_summary_job_owner_drain_is_runner_scoped():
    pending_owner = _SummaryJobOwner()
    other_owner = _SummaryJobOwner()
    pending = Future()
    pending_owner.add(pending)

    assert not pending_owner.wait_for_pending(monotonic())
    assert other_owner.wait_for_pending(monotonic())

    pending.set_result(None)
    assert pending_owner.wait_for_pending(monotonic() + 1)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("finish_at,expected_steps", [(9, (9,)), (10, (9, 10))])
def test_trace_window_after_retry_starts_at_resume_boundary(
    finish_at, expected_steps, monkeypatch, tmp_path
):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=10, window_size=4, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"ep_rank": 0}, torch.device("cuda")
    )
    stats.active = True
    stats.ep_group = SimpleNamespace(
        world_size=2, rank_in_group=0, device_group=object()
    )
    stats.reporter.slot_owners = [np.array([0, 1])]
    tracker_group = ExpertLoadStatsGroup([stats])
    stats.iteration = 8
    tracker_group.reset_trace_window([8])
    assert tracker_group.report_groups[0].first_trace_step == 9
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", lambda *_args: True)
    reports = []

    def capture(step, plan, *_args, **_kwargs):
        reports.append((step, plan.trace_steps, stats.report_snapshot.clone()))

    monkeypatch.setattr(stats, "_queue_report", capture)
    for step in range(9, finish_at + 1):
        tracker_group.begin_step(1)
        stats.counts.zero_()
        stats.counts[0, step - 9] = 8
        tracker_group.finish_step()

    if finish_at == 9:
        tracker_group.flush_trace_window()

    assert len(reports) == 1
    report_step, trace_steps, snapshot = reports[0]
    assert report_step == finish_at
    assert trace_steps == expected_steps
    if finish_at == 10:
        latest_rank_counts = _destination_rank_counts(
            snapshot[0].cpu().numpy(), stats.reporter.slot_owners, 2
        )
        assert _balancedness_range(latest_rank_counts) == (0.5, 0.5, 0.5)
        assert snapshot[1, 0].tolist() == [8, 0]
        assert snapshot[2, 0].tolist() == [0, 8]
    tracker_group.close()


def test_export_daemon_releases_completed_job_references():
    from vllm.v1.worker import expert_load_stats as stats_module

    released = threading.Event()

    class ExportOwner:
        def __init__(self):
            self.model = torch.nn.Module()

        def write(self):
            pass

        def __del__(self):
            released.set()

    owner = ExportOwner()
    owner_ref = weakref.ref(owner)
    model_ref = weakref.ref(owner.model)
    assert stats_module._reserve_export_work()
    future = _EXPORT_EXECUTOR.submit(owner.write)
    future.result(timeout=5)
    del future, owner
    assert released.wait(timeout=5)
    gc.collect()

    assert owner_ref() is None
    assert model_ref() is None
    assert _EXPORT_EXECUTOR.thread is not None
    assert _EXPORT_EXECUTOR.thread.is_alive()


def test_summary_daemon_releases_completed_job_references():
    from vllm.v1.worker import expert_load_stats as stats_module

    released = threading.Event()

    class SummaryOwner:
        def __init__(self):
            self.model = torch.nn.Module()

        def write(self):
            pass

        def __del__(self):
            released.set()

    owner = SummaryOwner()
    owner_ref = weakref.ref(owner)
    model_ref = weakref.ref(owner.model)
    assert stats_module._reserve_summary_work()
    future = stats_module._SUMMARY_EXECUTOR.submit(owner.write)
    future.result(timeout=5)
    del future, owner
    assert released.wait(timeout=5)
    gc.collect()

    assert owner_ref() is None
    assert model_ref() is None
    assert stats_module._SUMMARY_EXECUTOR.thread is not None
    assert stats_module._SUMMARY_EXECUTOR.thread.is_alive()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_summary_staging_orders_d2h_copy_after_producer_stream():
    from vllm.v1.worker.gpu.async_utils import stream

    reporter = ExpertLoadReporter()
    group = SimpleNamespace(world_size=1)
    rank_counts = torch.empty((1, 2), device="cuda", dtype=torch.int64)
    producer = torch.Stream(torch.device("cuda"))
    default = torch.accelerator.current_stream(torch.device("cuda"))
    with stream(producer, default):
        rank_counts[0, 0] = 3
        rank_counts[0, 1] = 1
        reporter._stage_rank_summary(
            rank_counts,
            1,
            group,
            [SimpleNamespace(role="target", name="test", start=0, end=1)],
            already_reduced=False,
        )

    slot = reporter._summary_slots[0]
    assert slot.future is not None
    slot.future.result(timeout=30)
    torch.testing.assert_close(slot.host, torch.tensor([[3, 1]]))


def test_policy_history_survives_trace_only_steps_until_replaced():
    owner = ExpertLoadState(
        torch.device("cpu"),
        history_size=4,
        policy_window_size=2,
        trace_window_size=2,
    )
    model_state = owner.add_model(num_layers=1, active_width=1)
    assert owner.policy_eligibility is not None
    assert model_state.history_buffer is not None

    for _step, value, policy_record in (
        (1, 1, True),
        (2, 2, False),
        (3, 3, False),
        (4, 4, True),
    ):
        owner.advance_step()
        model_state.current.fill_(value)
        owner.commit_step(
            policy_record=policy_record,
            trace_record=True,
            clear_current=True,
        )

    policy_rows = owner.policy_eligibility.nonzero().flatten().tolist()
    assert len(policy_rows) == 2
    assert sorted(model_state.history_buffer[policy_rows, 0, 0].tolist()) == [1, 4]

    owner.advance_step()
    model_state.current.fill_(5)
    owner.commit_step(policy_record=True, trace_record=True, clear_current=True)
    policy_rows = owner.policy_eligibility.nonzero().flatten().tolist()
    assert len(policy_rows) == 2
    assert sorted(model_state.history_buffer[policy_rows, 0, 0].tolist()) == [4, 5]


def test_zero_token_step_keeps_zero_trace_out_of_policy_window():
    device = torch.device("cpu")
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(window_size=2),
    )
    stats_config = ExpertLoadStatsConfig(
        enabled=True, window_size=2, trace_output_dir="unused"
    )
    owner = ExpertLoadState(
        device, history_size=4, policy_window_size=2, trace_window_size=2
    )
    model_state = owner.add_model(num_layers=1, active_width=1)
    controller = EPLBController(parallel_config, device, stats_config)
    controller.prepare_load(owner)
    assert controller.state is not None
    controller.state.expert_rearrangement_step_interval = 2

    for value in (5, 7):
        model_state.current.fill_(value)
        owner.commit_step(policy_record=True, trace_record=False, clear_current=False)

    model_state.current.zero_()
    assert controller._should_record_policy_sample(
        skip_eplb=False, skip_policy_recording=False
    )
    assert not controller._should_record_policy_sample(
        skip_eplb=False, skip_policy_recording=True
    )
    row = owner.commit_step(policy_record=False, trace_record=True, clear_current=False)

    assert row == 2
    assert controller.state.expert_load_state.policy_eligibility is not None
    policy_rows = (
        controller.state.expert_load_state.policy_eligibility.nonzero()
        .flatten()
        .tolist()
    )
    assert policy_rows == [0, 1]
    assert model_state.history_buffer is not None
    assert not model_state.history_buffer[row].any()


def test_suppressed_controller_clears_pass_once_and_honors_skip():
    class ClearTrackingExpertLoadState(ExpertLoadState):
        def __init__(self):
            self.clear_count = 0
            super().__init__(torch.device("cpu"), history_size=2)

        def clear_current(self) -> None:
            self.clear_count += 1
            super().clear_current()

    owner = ClearTrackingExpertLoadState()
    model_state = owner.add_model(num_layers=1, active_width=2)
    controller = EPLBController(ParallelConfig(), torch.device("cpu"))
    controller.prepare_load(owner)
    controller.set_suppressed(True)
    model_state.current.fill_(3)

    history_step = controller.prepare_load_step(
        is_dummy=False,
        is_profile=False,
        skip_eplb=False,
        skip_counter_clear=True,
    )

    assert history_step is None
    assert owner.history_step == 0
    assert model_state.current.tolist() == [[3, 3]]

    controller.prepare_load_step(is_dummy=False, is_profile=False, skip_eplb=False)
    controller.prepare_load_step(is_dummy=False, is_profile=False, skip_eplb=False)

    assert owner.clear_count == 1
    assert not model_state.current.any()


def test_compatibility_mode_is_resolved_from_omitted_config():
    parallel_config = ParallelConfig(
        enable_fault_tolerance=True,
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(log_balancedness=True),
    )
    controller = EPLBController(parallel_config, torch.device("cpu"))

    assert controller.compatibility_reporting
    assert not controller.stats_enabled
    assert controller.reporting_config is not None
    assert controller.reporting_config.enabled

    explicitly_disabled = EPLBController(
        ParallelConfig(
            enable_fault_tolerance=True,
            enable_expert_parallel=True,
            enable_eplb=True,
            tensor_parallel_size=1,
            data_parallel_size=2,
            distributed_executor_backend="mp",
            eplb_config=EPLBConfig(log_balancedness=True),
        ),
        torch.device("cpu"),
        ExpertLoadStatsConfig(enabled=False),
    )
    assert not explicitly_disabled.compatibility_reporting
    assert not explicitly_disabled.stats_enabled


def test_owner_factories_use_resolved_trace_settings():
    stats_config = ExpertLoadStatsConfig(
        enabled=True, window_size=4, trace_output_dir="unused"
    )
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(rebalance=True, window_size=3),
    )
    vllm_config = VllmConfig(
        expert_load_stats_config=stats_config, parallel_config=parallel_config
    )
    settings = ExpertLoadStatsSettings.resolve(parallel_config, stats_config)

    load_state = ExpertLoadStats.create_state_owner(
        vllm_config, torch.device("cpu"), settings=settings
    )
    metadata = ExpertLoadStats.create_metadata_owner(vllm_config, settings=settings)

    assert load_state is not None
    assert load_state.policy_window_size == 3
    assert load_state.trace_window_size == stats_config.window_size
    assert load_state.history_size == 3 + stats_config.window_size
    assert metadata is not None
    assert metadata.snapshot_capacity == 3


def test_compatibility_reporting_does_not_commit_outside_policy_window():
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            rebalance=True,
            window_size=2,
            step_interval=10,
            log_balancedness=True,
            log_balancedness_interval=1,
        ),
    )
    owner = ExpertLoadState(torch.device("cpu"), history_size=2, policy_window_size=2)
    model_state = owner.add_model(num_layers=1, active_width=2)
    controller = EPLBController(parallel_config, torch.device("cpu"))
    controller.prepare_load(owner)
    assert controller.state is not None
    controller.state.expert_rearrangement_step_interval = 10
    controller.state.should_record_tensor = torch.tensor(False)
    controller.stats_recording = True
    controller.state._update_layer_should_record(stats_record=True)

    assert controller.state.should_record_tensor.item()
    assert not controller.state._should_record_current_step()
    assert not controller._should_record_policy_sample(
        skip_eplb=False, skip_policy_recording=False
    )
    row = owner.commit_step(
        policy_record=False, trace_record=False, clear_current=False
    )

    assert row is None
    assert not controller.state.expert_load_state._policy_claims
    history = model_state.history_buffer
    assert history is not None
    assert not history.any()


def test_compatibility_report_cadence_uses_eplb_step():
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            log_balancedness=True,
            log_balancedness_interval=3,
            rebalance=False,
        ),
    )
    owner = ExpertLoadState(torch.device("cpu"), history_size=1, policy_window_size=1)
    controller = EPLBController(parallel_config, torch.device("cpu"))
    controller.prepare_load(owner)
    assert controller.state is not None
    assert controller.reporting_config is not None
    tracker = ExpertLoadStats(
        controller.reporting_config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
        compatibility_mode=True,
    )
    tracker.active = True

    controller.state.expert_rearrangement_step = 0
    tracker.begin_step(1, report_step=controller.compatibility_step)
    assert tracker.recording_enabled
    assert tracker.report_step == 0
    tracker.discard_step()

    controller.state.expert_rearrangement_step = 1
    tracker.begin_step(1, report_step=controller.compatibility_step)
    assert not tracker.recording_enabled
    assert tracker.report_step == 1
    tracker.discard_step()

    controller.state.expert_rearrangement_step = 3
    tracker.begin_step(1, report_step=controller.compatibility_step)
    assert tracker.recording_enabled
    assert tracker.report_step == 3
    tracker.discard_step()


def test_policy_lead_in_keeps_policy_and_reporting_cadence_separate():
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            log_balancedness=True,
            log_balancedness_interval=3,
            step_interval=10,
            window_size=2,
        ),
    )
    owner = ExpertLoadState(torch.device("cpu"), history_size=2, policy_window_size=2)
    controller = EPLBController(parallel_config, torch.device("cpu"))
    controller.prepare_load(owner)
    assert controller.state is not None
    assert controller.reporting_config is not None
    controller.state.expert_rearrangement_step = 8
    controller.state.expert_rearrangement_step_interval = 10
    tracker = ExpertLoadStats(
        controller.reporting_config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
        compatibility_mode=True,
    )
    tracker.active = True
    tracker.begin_step(1, report_step=controller.compatibility_step)

    assert controller.state._should_record_current_step()
    assert not tracker.recording_enabled
    tracker.discard_step()


def test_stats_tracker_accepts_preincrement_eplb_report_step():
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            log_balancedness=True,
            log_balancedness_interval=3,
            rebalance=False,
        ),
    )
    load_state = ExpertLoadState(torch.device("cpu"), history_size=1)
    model_state = load_state.add_model(1, 2)
    controller = EPLBController(parallel_config, torch.device("cpu"))
    controller.prepare_load(load_state)
    assert controller.reporting_config is not None
    stats = ExpertLoadStats(
        controller.reporting_config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
        shared_counts=[model_state.current[0]],
        shared_load_buffer=model_state.current,
        load_state=load_state,
        eplb_shared_load_buffer=True,
        compatibility_mode=True,
    )
    stats.active = True
    controller.state = SimpleNamespace(expert_rearrangement_step=0)
    stats.begin_step(1, report_step=controller.compatibility_step)
    assert stats.report_step == 0
    stats.discard_step()

    controller.state.expert_rearrangement_step = 3
    stats.begin_step(1, report_step=controller.compatibility_step)
    assert stats.report_step == 3
    stats.discard_step()


def test_singleton_static_owner_map_needs_no_collective(monkeypatch):
    ep_group = SimpleNamespace(world_size=1, rank_in_group=0, device_group=object())
    manager = ExpertMapManager(
        max_num_batched_tokens=8,
        top_k=1,
        global_num_experts=4,
        num_redundant_experts=0,
        num_expert_group=1,
        moe_parallel_config=FusedMoEParallelConfig(
            tp_size=1,
            pcp_size=1,
            dp_size=1,
            ep_size=1,
            tp_rank=0,
            pcp_rank=0,
            dp_rank=0,
            ep_rank=0,
            sp_size=1,
            use_ep=True,
            all2all_backend="deepep_low_latency",
            enable_eplb=False,
        ),
        placement_strategy="linear",
        enable_eplb=False,
    )
    all_reduce = Mock(side_effect=AssertionError("singleton EP must not reduce"))
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    owners = _resolve_static_slot_owners(manager, 4, ep_group, torch.device("cpu"))

    assert manager.expert_map is None
    np.testing.assert_array_equal(owners, np.zeros(4, dtype=np.int64))
    all_reduce.assert_not_called()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_singleton_static_placement_reports_summary_and_trace(
    monkeypatch, tmp_path, caplog_vllm
):
    ep_group = SimpleNamespace(world_size=1, rank_in_group=0, device_group=object())
    reduce = Mock(side_effect=AssertionError("singleton EP must not reduce"))
    monkeypatch.setattr(torch.distributed, "reduce", reduce)
    owners = _resolve_static_slot_owners(
        ExpertMapManager(
            max_num_batched_tokens=8,
            top_k=1,
            global_num_experts=2,
            num_redundant_experts=0,
            num_expert_group=1,
            moe_parallel_config=FusedMoEParallelConfig(
                tp_size=1,
                pcp_size=1,
                dp_size=1,
                ep_size=1,
                tp_rank=0,
                pcp_rank=0,
                dp_rank=0,
                ep_rank=0,
                sp_size=1,
                use_ep=True,
                all2all_backend="deepep_low_latency",
                enable_eplb=False,
            ),
            placement_strategy="linear",
            enable_eplb=False,
        ),
        2,
        ep_group,
        torch.device("cuda"),
    )
    assert owners.tolist() == [0, 0]
    stats = _make_shared_trace_stats(
        ExpertLoadStatsConfig(
            enabled=True, log_interval=1, window_size=2, trace_output_dir=str(tmp_path)
        ),
        [0, 1],
        2,
        {"ep_rank": 0},
        torch.device("cuda"),
        slot_owners=[owners, owners],
        ep_group_size=1,
    )
    stats.ep_group = ep_group
    stats.active = True
    stats.begin_step(1)
    stats.counts[0, 0] = 1
    stats.finish_step()
    stats.close(wait_timeout=30)

    assert (
        "Expert balancedness [target:unknown] step=1 "
        "min/mean/max=0.0000/0.5000/1.0000" in caplog_vllm.text
    )
    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    maps = [
        record
        for record in records
        if record["event"] == "vllm.expert_load.physical_to_logical_map"
    ]
    assert [(record["layer"], record["physical_slot_owners"]) for record in maps] == [
        (0, [0, 0]),
        (1, [0, 0]),
    ]
    assert all(record["physical_to_logical_map"] == [0, 1] for record in maps)
    trace = [
        record for record in records if record["event"] == "vllm.expert_load.iteration"
    ]
    assert [
        (record["layer"], record["physical_slot"], record["count"]) for record in trace
    ] == [(0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 1, 0)]
    summaries = [record for record in records if record["event"] == "vllm.expert_load"]
    assert [record["counts"] for record in summaries] == [[1, 0], [0, 0]]
    assert [record["max_mean_ratio"] for record in summaries] == [2.0, 0.0]
    reduce.assert_not_called()


@pytest.mark.parametrize("skip_eplb", [False, True])
def test_dummy_eplb_step_clears_load_pass_once(monkeypatch, skip_eplb):
    from vllm.distributed.eplb import eplb_state as eplb_state_module
    from vllm.v1.worker.gpu.eplb_utils import finish_eplb_step_no_forward

    monkeypatch.setattr(
        eplb_state_module,
        "get_ep_group",
        lambda: SimpleNamespace(device_group=object()),
    )
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(rebalance=False, window_size=2),
    )
    load_state = ExpertLoadState(torch.device("cpu"), 1, policy_window_size=1)
    model_state = load_state.add_model(1, 2)
    controller = EPLBController(parallel_config, torch.device("cpu"))
    controller.prepare_load(load_state)
    controller._has_registered_models = True
    assert controller.state is not None
    runner = SimpleNamespace(eplb=controller, expert_load_stats=None)
    clear_current = Mock(wraps=load_state.clear_current)
    load_state.clear_current = clear_current

    finish_eplb_step(runner, is_dummy=True, skip_eplb=skip_eplb)

    assert clear_current.call_count == 1
    assert not model_state.current.any()

    model_state.current.fill_(7)
    clear_current.reset_mock()
    finish_eplb_step_no_forward(runner)
    clear_current.assert_not_called()
    torch.testing.assert_close(
        model_state.current, torch.full_like(model_state.current, 7)
    )


@pytest.mark.parametrize("explicit", [False, True])
def test_no_forward_skips_only_compatibility_reports(explicit):
    from vllm.v1.worker.gpu.eplb_utils import finish_eplb_step_no_forward

    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=1,
        data_parallel_size=2,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(log_balancedness=True, log_balancedness_interval=1),
    )
    stats_config = (
        ExpertLoadStatsConfig(enabled=True, log_interval=1) if explicit else None
    )
    controller = EPLBController(parallel_config, torch.device("cpu"), stats_config)
    controller.state = SimpleNamespace(expert_rearrangement_step=0)
    stats = Mock()
    runner = SimpleNamespace(eplb=controller, expert_load_stats=stats)

    finish_eplb_step_no_forward(runner)
    finish_eplb_step_no_forward(runner)

    if explicit:
        assert stats.finish_step.call_count == 2
        stats.discard_step.assert_not_called()
    else:
        assert stats.discard_step.call_count == 2
        stats.finish_step.assert_not_called()

    stats.reset_mock()
    finish_eplb_step(runner, is_dummy=True, stats_scheduler_step=True)
    stats.finish_step.assert_called_once()
    stats.discard_step.assert_not_called()


@pytest.mark.parametrize(
    "args,expected",
    [
        ((8, 0, 0, 1, False, None, None), (0, 8, 0)),
        ((8, 0, 1, 1, False, None, None), (0, 0, 0)),
        ((4, 1, 1, 2, False, [3, 8], None), (0, 4, 4)),
        ((12, 1, 0, 1, True, [4, 8], [4, 8]), (4, 12, 0)),
        ((14, 1, 0, 2, True, [5, 7], [3, 3, 4, 4]), (6, 13, 0)),
        ((14, 1, 1, 2, True, [5, 7], [3, 3, 4, 4]), (0, 0, 0)),
    ],
)
def test_owned_rows_do_not_duplicate_tp_or_other_dp_tokens(args, expected):
    assert owned_token_span(*args) == expected


def test_unknown_dispatch_shape_fails_closed():
    with pytest.raises(ValueError, match="dispatch metadata"):
        owned_token_span(13, 1, 0, 2, True, [5, 7], [3, 3, 4, 4])


@pytest.mark.parametrize(
    "dp_rank,pcp_rank,expected",
    [
        (0, 0, (0, 2, 0)),
        (0, 1, (2, 4, 0)),
        (1, 0, (4, 5, 0)),
        (1, 1, (5, 6, 0)),
    ],
)
def test_gathered_dp_pcp_rows_use_the_source_chunk(dp_rank, pcp_rank, expected):
    assert (
        owned_token_span(
            6,
            dp_rank,
            0,
            1,
            True,
            [2, 1],
            [2, 2, 1, 1],
            pcp_rank=pcp_rank,
            pcp_size=2,
        )
        == expected
    )


@pytest.mark.parametrize(
    "dp_rank,pcp_rank,expected",
    [
        (0, 0, (0, 4, 0)),
        (0, 1, (4, 8, 0)),
        (1, 0, (8, 10, 0)),
        (1, 1, (10, 12, 0)),
    ],
)
def test_gathered_dp_pcp_sp_rows_use_source_group(dp_rank, pcp_rank, expected):
    assert (
        owned_token_span(
            12,
            dp_rank,
            0,
            2,
            True,
            [3, 1],
            [2, 2, 2, 2, 1, 1, 1, 1],
            pcp_rank=pcp_rank,
            pcp_size=2,
        )
        == expected
    )


def test_owned_rows_include_parent_ubatch_offset():
    assert owned_token_span(4, 0, 1, 2, False, None, None, ubatch_token_offset=4) == (
        0,
        4,
        8,
    )


def test_uneven_dp_ownership_keeps_small_source_owned_counts():
    routing_rows = np.array([[0, 3], [1, 3], [2, 4], [0, 4], [4, 4]])
    dp_sizes = [2, 3]
    local_sizes = [1, 1, 2, 1]
    counts_by_dp = []
    for dp_rank in range(2):
        start, end, _ = owned_token_span(
            len(routing_rows), dp_rank, 0, 1, True, dp_sizes, local_sizes
        )
        counts_by_dp.append(
            np.bincount(routing_rows[start:end].reshape(-1), minlength=5)
        )
    reduced_counts = np.sum(counts_by_dp, axis=0)
    np.testing.assert_array_equal(reduced_counts, [2, 1, 1, 2, 4])
    assert reduced_counts.min() == 1


def test_uneven_dp_ownership_reports_destination_rank_balancedness():
    routing_rows = np.array(
        [
            [[0, 3], [1, 3], [2, 4], [0, 4], [4, 4]],
            [[0, 1], [3, 4], [3, 3], [3, 4], [1, 2]],
        ]
    )
    dp_sizes = [2, 3]
    local_sizes = [1, 1, 2, 1]
    source_counts = []
    for dp_rank in range(len(dp_sizes)):
        start, end, _ = owned_token_span(
            routing_rows.shape[1], dp_rank, 0, 1, True, dp_sizes, local_sizes
        )
        source_counts.append(
            np.stack(
                [
                    np.bincount(rows[start:end].reshape(-1), minlength=5)
                    for rows in routing_rows
                ]
            )
        )

    np.testing.assert_array_equal(
        source_counts,
        [
            [[1, 1, 0, 2, 0], [1, 1, 0, 1, 1]],
            [[1, 0, 1, 0, 4], [0, 1, 1, 3, 1]],
        ],
    )
    physical_counts = np.sum(source_counts, axis=0)
    owners = [np.array([2, 0, 2, 1, 0]) for _ in routing_rows]
    rank_counts = _destination_rank_counts(physical_counts, owners, 3)
    np.testing.assert_array_equal(rank_counts, [[5, 2, 3], [4, 4, 2]])
    np.testing.assert_allclose(_balancedness_range(rank_counts), (2 / 3, 3 / 4, 5 / 6))


def test_allgather_round_robin_fallback_resolves_uneven_physical_owners():
    managers = [
        ExpertMapManager(
            max_num_batched_tokens=8,
            top_k=2,
            global_num_experts=7,
            num_redundant_experts=0,
            num_expert_group=2,
            moe_parallel_config=FusedMoEParallelConfig(
                tp_size=1,
                pcp_size=1,
                dp_size=2,
                ep_size=2,
                tp_rank=0,
                pcp_rank=0,
                dp_rank=0,
                ep_rank=rank,
                sp_size=1,
                use_ep=True,
                all2all_backend="allgather_reducescatter",
                enable_eplb=False,
            ),
            placement_strategy="round_robin",
            enable_eplb=False,
        )
        for rank in range(2)
    ]

    assert all(manager.placement_strategy == "linear" for manager in managers)
    assert all(manager.routing_tables is None for manager in managers)
    physical_to_global = _resolved_static_physical_to_global(managers[0])
    ownership = sum(
        (
            _static_slot_ownership(
                manager.expert_map,
                physical_to_global,
                rank,
                torch.device("cpu"),
            )
            for rank, manager in enumerate(managers)
        ),
        start=torch.zeros((2, 7), dtype=torch.int32),
    )

    torch.testing.assert_close(ownership[0], torch.ones(7, dtype=torch.int32))
    torch.testing.assert_close(
        ownership[1] - 1,
        torch.tensor([0, 0, 0, 0, 1, 1, 1], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "backend",
    [
        "flashinfer_nvlink_one_sided",
        "flashinfer_nvlink_two_sided",
        "flashinfer_all2allv",
    ],
)
def test_expert_load_stats_supports_flashinfer_nvlink_backends(monkeypatch, backend):
    from vllm.v1.worker import expert_load_stats as stats_module

    monkeypatch.setattr(
        stats_module, "get_ep_group", lambda: SimpleNamespace(world_size=2)
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            enable_elastic_ep=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=True,
            all2all_backend=backend,
        ),
        lora_config=None,
        ec_transfer_config=None,
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        speculative_config=None,
    )

    assert ExpertLoadStats.validate(config) is None


@pytest.mark.parametrize("compatibility", [False, True])
def test_eplb_moe_runner_registers_one_shared_load_row(monkeypatch, compatibility):
    from vllm.distributed.eplb.eplb_state import EplbLayerState
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.model_executor.layers.fused_moe.router.base_router import BaseRouter
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.v1.worker import expert_load_stats as stats_module

    class TestRouter(BaseRouter):
        @property
        def routing_method_type(self) -> RoutingMethodType:
            return RoutingMethodType.Default

        def _compute_routing(
            self,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            indices_type: torch.dtype | None,
            *,
            input_ids: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            raise NotImplementedError

    owner = ExpertLoadState(torch.device("cpu"), history_size=0)
    model_state = owner.add_model(1, 4)
    layer_state = EplbLayerState(
        expert_load_view=model_state.current[0],
        moe_layer_idx=0,
        expert_load_state=model_state,
    )
    router = TestRouter(top_k=2, global_num_experts=4, eplb_state=layer_state)
    runner = MoERunner.__new__(MoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = SimpleNamespace(
        dp_size=1,
        is_sequence_parallel=False,
        sp_size=1,
        pcp_rank=0,
        pcp_size=1,
        num_logical_experts=4,
        num_experts=4,
    )
    runner.router = router
    runner.routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(is_monolithic=False, supports_internal_mk=True),
        expert_map_manager=None,
    )
    runner.layer_name = "model.layers.0.moe"
    model = torch.nn.ModuleList([runner])

    ep_group = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        device_group=object(),
        cpu_group=object(),
    )
    monkeypatch.setattr(stats_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(
        stats_module, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        stats_module, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, group: output.__setitem__(0, value),
    )
    stats_config = ExpertLoadStatsConfig(enabled=True, log_interval=1)
    parallel = SimpleNamespace(
        enable_expert_parallel=True,
        enable_eplb=True,
        enable_elastic_ep=False,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        is_moe_model=True,
        data_parallel_rank=0,
        all2all_backend="passthrough",
        eplb_config=SimpleNamespace(
            window_size=1,
            log_balancedness=compatibility,
            log_balancedness_interval=1,
        ),
    )
    config = SimpleNamespace(
        expert_load_stats_config=None if compatibility else stats_config,
        parallel_config=parallel,
        model_config=SimpleNamespace(
            model="moe-runner-test",
            get_num_experts=lambda: 4,
            compile_factors=lambda: {},
        ),
        speculative_config=None,
        lora_config=None,
    )
    metadata = ExpertLoadStatsMetadata(snapshot_capacity=0)
    metadata.register_model(hash_config_cached(config.model_config), None, 1, 4, 1, 4)

    registration_signature = ExpertLoadStats._optional_registration_signature(model)
    assert len(registration_signature[1]) == 1
    assert ExpertLoadStats.agree_registration_layout(model, "target")
    stats = ExpertLoadStats.create(
        config,
        model,
        torch.device("cpu"),
        load_state_owner=owner,
        map_metadata_owner=metadata,
        _registration_layout_agreed=True,
    )

    assert stats is not None
    assert stats.reporter.layers == [0]
    assert stats.counts.shape == (1, 4)
    assert stats.shared_counts[0] is layer_state.expert_load_view
    stats.close()


def test_aiter_eplb_state_registers_summary_at_singleton_ep(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    device = torch.device("cpu")
    owner = ExpertLoadState(device, history_size=2, policy_window_size=2)
    model_state = owner.add_model(1, 2)
    layer_state = SimpleNamespace(
        expert_load_view=model_state.current[0],
        moe_layer_idx=0,
        expert_load_state=model_state,
    )

    class AiterExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id = 0

        def get_expert_load_stats_state(self):
            return layer_state

    model = torch.nn.Module()
    model.experts = AiterExperts()
    ep_group = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        device_group=object(),
        cpu_group=object(),
    )
    reduce = Mock(side_effect=AssertionError("singleton EP must aggregate locally"))
    monkeypatch.setattr(torch.distributed, "reduce", reduce)
    assert _reduce_to_ep_leader(torch.ones(1), ep_group)
    reduce.assert_not_called()
    monkeypatch.setattr(stats_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, group: output.__setitem__(0, value),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        stats_module, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        stats_module, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    config = SimpleNamespace(
        expert_load_stats_config=ExpertLoadStatsConfig(enabled=True, log_interval=1),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=True,
            enable_elastic_ep=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            is_moe_model=True,
            data_parallel_rank=0,
            all2all_backend="passthrough",
            eplb_config=SimpleNamespace(window_size=2),
        ),
        model_config=SimpleNamespace(
            model="aiter-test",
            get_num_experts=lambda: 4,
            compile_factors=lambda: {},
        ),
        lora_config=None,
    )
    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=0)
    map_metadata.register_model(
        hash_config_cached(config.model_config), None, 1, 2, 1, 2
    )
    stats = ExpertLoadStats.create(
        config,
        model,
        device,
        load_state_owner=owner,
        map_metadata_owner=map_metadata,
    )
    assert stats.shared_counts == [layer_state.expert_load_view]
    assert stats.reporter.slot_owners[0].tolist() == [0, 0]
    assert stats.ep_group.world_size == 1

    old_group = ExpertLoadStatsGroup([stats])
    old_group.active = True
    new_stats = ExpertLoadStats._create(
        config,
        model,
        device,
        load_state_owner=owner,
        map_metadata_owner=map_metadata,
        _registration_layout_agreed=True,
    )
    assert new_stats is not None
    new_group = ExpertLoadStatsGroup([new_stats])
    new_group.warmup = Mock()
    runner = SimpleNamespace(
        expert_load_stats=old_group,
        _deferred_expert_load_stats_registration=False,
    )

    def register_stats():
        runner.expert_load_stats = new_group

    runner._register_expert_load_stats = register_stats
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    GPUModelRunner.reinitialize_expert_load_stats_after_topology_change(runner)
    assert stats.closed
    assert new_group.warmup.called
    assert new_group.active

    new_stats.report_snapshot[0].copy_(torch.tensor([[2, 3]]))
    summary = Mock()
    new_stats.reporter._stage_rank_summary = summary
    plan = _make_report_plan(
        1, config.expert_load_stats_config, trace_slot_available=True
    )
    assert plan is not None
    new_stats.pending_report = SimpleNamespace(
        step_end=1,
        plan=plan,
        trace_generations=[],
        summary_generations=[0],
        maps={},
    )
    new_group.flush_pending_reports()
    torch.testing.assert_close(summary.call_args.args[0], torch.tensor([[5]]))
    assert summary.call_args.args[2].world_size == 1
    assert new_stats.pending_report is None
    new_stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_aiter_eplb_state_registers_trace_history(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    device = torch.device("cuda")
    owner = ExpertLoadState(
        device, history_size=4, policy_window_size=2, trace_window_size=2
    )
    model_state = owner.add_model(1, 2)
    layer_state = SimpleNamespace(
        expert_load_view=model_state.current[0],
        moe_layer_idx=0,
        expert_load_state=model_state,
    )

    class AiterExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id = 0

        def get_expert_load_stats_state(self):
            return layer_state

    model = torch.nn.Module()
    model.experts = AiterExperts()
    ep_group = SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        device_group=object(),
        cpu_group=object(),
    )
    monkeypatch.setattr(stats_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, group: output.__setitem__(0, value),
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        stats_module, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        stats_module, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    config = SimpleNamespace(
        expert_load_stats_config=ExpertLoadStatsConfig(
            enabled=True, window_size=2, trace_output_dir=str(tmp_path)
        ),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_eplb=True,
            enable_elastic_ep=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            is_moe_model=True,
            data_parallel_rank=0,
            all2all_backend="deepep_low_latency",
            eplb_config=SimpleNamespace(window_size=2),
        ),
        model_config=SimpleNamespace(
            model="aiter-test",
            get_num_experts=lambda: 4,
            compile_factors=lambda: {},
        ),
        lora_config=None,
    )
    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    map_metadata.register_model(
        hash_config_cached(config.model_config), [[0, 1]], 1, 2, 1, 2
    )
    stats = ExpertLoadStats.create(
        config,
        model,
        device,
        load_state_owner=owner,
        map_metadata_owner=map_metadata,
    )
    assert stats.shared_trace_history is model_state.history_buffer
    assert stats.trace_history is model_state.history_buffer
    assert stats.reporter.slot_owners[0].tolist() == [0, 0]
    stats.close(wait=False)


def test_disabled_stats_do_not_construct_tracker(monkeypatch):
    config = VllmConfig(expert_load_stats_config=ExpertLoadStatsConfig())
    monkeypatch.setattr(ExpertLoadStats, "__init__", Mock(side_effect=AssertionError))
    assert ExpertLoadStats.create(config, None, None) is None


def test_reporter_keeps_iteration_layers_separate_and_resets_summary(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True, trace_output_dir=str(tmp_path), log_interval=2
    )
    reporter = ExpertLoadReporter(
        config,
        [3, 7],
        3,
        {"dp_rank": 2, "tp_rank": 0},
        slot_owners=[np.array([0, 1, 0]), np.array([1, 0, 1])],
        backend="test-backend",
        ep_group_size=2,
    )
    generations = [[0, 0]]
    summary_generations = [0, 0]
    maps = {(0, 0): (0, 1, 2), (1, 0): (2, 1, 0)}
    first = np.array([[1, 2, 0], [0, 1, 2]], dtype=np.int64)
    second = np.array([[0, 2, 1], [3, 0, 0]], dtype=np.int64)
    records = reporter.consume(
        first, first[None], [1], 1, 0, False, generations, summary_generations, maps
    )
    records += reporter.consume(
        second,
        second[None],
        [2],
        2,
        1,
        True,
        generations,
        summary_generations,
        maps,
        dropped_summary_intervals=2,
    )
    summaries = [r for r in records if r["event"] == "vllm.expert_load"]
    assert [r["counts"] for r in summaries] == [[0, 2, 1], [3, 0, 0]]
    assert summaries[0]["max_mean_ratio"] == 2.0
    assert summaries[0]["dropped_trace_iterations"] == 1
    assert summaries[0]["dropped_summary_intervals"] == 2
    assert summaries[0]["map_generation"] == 0
    assert all("export_errors" not in record for record in records)
    map_record = next(
        i
        for i, record in enumerate(records)
        if record["event"] == "vllm.expert_load.physical_to_logical_map"
    )
    assert records[map_record]["physical_slot_owners"] == [0, 1, 0]
    trace_records = [
        record for record in records if record["event"] == "vllm.expert_load.iteration"
    ]
    first_count = records.index(trace_records[0])
    assert map_record < first_count
    assert [
        (r["iteration"], r["layer"], r["physical_slot"], r["count"])
        for r in trace_records
    ] == [
        (1, 3, 0, 1),
        (1, 3, 1, 2),
        (1, 3, 2, 0),
        (1, 7, 0, 0),
        (1, 7, 1, 1),
        (1, 7, 2, 2),
        (2, 3, 0, 0),
        (2, 3, 1, 2),
        (2, 3, 2, 1),
        (2, 7, 0, 3),
        (2, 7, 1, 0),
        (2, 7, 2, 0),
    ]
    assert trace_records[0]["destination_ep_rank"] == 0
    assert trace_records[0]["placement_owner"] == {"kind": "ep_rank", "rank": 0}
    assert trace_records[0]["sample_window"] == {"step_begin": 1, "step_end": 1}
    assert trace_records[0]["backend"] == "test-backend"
    assert trace_records[0]["ep_group_size"] == 2
    assert trace_records[2]["zero_load"] is True
    reporter.write(records)
    assert reporter.last_written_map_generation == {0: 0, 1: 0}
    assert reporter.path is not None
    assert [
        json.loads(line) for line in reporter.path.read_text().splitlines()
    ] == records
    empty = np.zeros_like(first)
    next_records = reporter.consume(
        empty, empty[None][:0], [], 3, 0, True, [], summary_generations, maps
    )
    assert next_records[0]["step_begin"] == 3
    assert next_records[0]["counts"] == [0, 0, 0]
    assert next_records[0]["max_mean_ratio"] == 0
    assert next_records[0]["dropped_trace_iterations"] == 0


def test_trace_drop_details_identify_layer_generation_and_window():
    assert _trace_drop_details(
        [3, 7],
        [4, 5],
        [[0, 1], [0, 2]],
        "writer_backpressure",
    ) == [
        {
            "layer": 3,
            "map_generation": 0,
            "sample_window": {"step_begin": 4, "step_end": 5},
            "dropped_iterations": 2,
            "reason": "writer_backpressure",
        },
        {
            "layer": 7,
            "map_generation": 1,
            "sample_window": {"step_begin": 4, "step_end": 4},
            "dropped_iterations": 1,
            "reason": "writer_backpressure",
        },
        {
            "layer": 7,
            "map_generation": 2,
            "sample_window": {"step_begin": 5, "step_end": 5},
            "dropped_iterations": 1,
            "reason": "writer_backpressure",
        },
    ]


def test_pending_trace_drop_details_bound_generations_and_preserve_counts():
    pending: list[dict[str, Any]] = []
    for step in range(10_000):
        generation = step % 7
        _coalesce_trace_drop_details(
            pending,
            [
                {
                    "layer": 7,
                    "map_generation": generation,
                    "sample_window": {"step_begin": step + 1, "step_end": step + 1},
                    "dropped_iterations": 1,
                    "reason": "writer_backpressure",
                }
            ],
        )

    assert len(pending) == 3
    assert sum(detail["dropped_iterations"] for detail in pending) == 10_000
    assert [detail["map_generation"] for detail in pending[:2]] == [0, 1]
    overflow = pending[2]
    assert overflow["map_generation"] is None
    assert overflow["map_generation_range"] == {"start": 2, "end": 6}
    assert overflow["dropped_iterations"] == 7_142
    assert overflow["sample_window"] == {"step_begin": 3, "step_end": 10_000}


def test_requeued_trace_drop_range_merges_without_mutating_input():
    incoming = [
        {
            "layer": 7,
            "map_generation": 0,
            "sample_window": {"step_begin": 1, "step_end": 2},
            "dropped_iterations": 2,
            "reason": "writer_backpressure",
        },
        {
            "layer": 7,
            "map_generation": 1,
            "sample_window": {"step_begin": 3, "step_end": 4},
            "dropped_iterations": 2,
            "reason": "writer_backpressure",
        },
        {
            "layer": 7,
            "map_generation": None,
            "map_generation_range": {"start": 2, "end": 4},
            "sample_window": {"step_begin": 5, "step_end": 8},
            "dropped_iterations": 4,
            "reason": "writer_backpressure",
        },
    ]
    original = json.loads(json.dumps(incoming))
    pending: list[dict[str, Any]] = []

    _coalesce_trace_drop_details(pending, incoming)
    _coalesce_trace_drop_details(
        pending,
        [
            {
                "layer": 7,
                "map_generation": 5,
                "sample_window": {"step_begin": 9, "step_end": 10},
                "dropped_iterations": 2,
                "reason": "writer_backpressure",
            }
        ],
    )

    assert len(pending) == 3
    assert [detail["map_generation"] for detail in pending[:2]] == [0, 1]
    assert pending[2] == {
        "layer": 7,
        "map_generation": None,
        "map_generation_range": {"start": 2, "end": 5},
        "sample_window": {"step_begin": 5, "step_end": 10},
        "dropped_iterations": 6,
        "reason": "writer_backpressure",
    }
    assert [detail["dropped_iterations"] for detail in pending[:2]] == [2, 2]
    assert [detail["sample_window"] for detail in pending[:2]] == [
        {"step_begin": 1, "step_end": 2},
        {"step_begin": 3, "step_end": 4},
    ]
    assert sum(detail["dropped_iterations"] for detail in pending) == 10
    assert incoming == original


def test_reporter_emits_drop_detail_when_map_snapshot_is_unavailable(tmp_path):
    reporter = ExpertLoadReporter(
        ExpertLoadStatsConfig(enabled=True, trace_output_dir=str(tmp_path)),
        [3],
        2,
        {"dp_rank": 0},
    )
    counts = np.array([[1, 0]], dtype=np.int64)
    records = reporter.consume(counts, counts[None], [9], 9, 0, False, [[2]], [], {})

    dropped = [r for r in records if r["event"] == "vllm.expert_load.trace_dropped"]
    assert dropped == [
        {
            "event": "vllm.expert_load.trace_dropped",
            "model_role": "target",
            "expert_identity": "physical",
            "dp_rank": 0,
            "layer": 3,
            "map_generation": 2,
            "sample_window": {"step_begin": 9, "step_end": 9},
            "dropped_iterations": 1,
            "reason": "map_snapshot_unavailable",
        }
    ]
    assert not any(r["event"] == "vllm.expert_load.iteration" for r in records)


def test_evicted_map_generations_drop_trace_rows_but_keep_summary(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=5, window_size=5, trace_output_dir=str(tmp_path)
    )
    metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    metadata.register_model("model", torch.tensor([[0, 1, 2]]), 1, 3, 1, 3)
    for generation in range(1, 5):
        mapping = torch.tensor([[(slot + generation) % 3 for slot in range(3)]])
        metadata.publish_placement("model", None, mapping)

    model = metadata.get_model("model")
    assert model is not None and model.map_snapshots is not None
    maps = {
        (0, generation): mapping
        for generation, mapping in model.map_snapshots[0].items()
    }
    trace_generations = [[generation] for generation in range(5)]
    traces = np.arange(15, dtype=np.int64).reshape(5, 1, 3)
    summary = np.array([[7, 8, 9]], dtype=np.int64)
    reporter = ExpertLoadReporter(
        config,
        [0],
        3,
        {"dp_rank": 0},
        slot_owners=[np.zeros(3, dtype=np.int64)],
    )

    records = reporter.consume(
        summary,
        traces,
        list(range(1, 6)),
        5,
        0,
        True,
        trace_generations,
        [4],
        maps,
    )
    reporter.write(records)

    dropped = [
        record
        for record in records
        if record["event"] == "vllm.expert_load.trace_dropped"
    ]
    assert [
        (record["map_generation"], record["dropped_iterations"]) for record in dropped
    ] == [(0, 1), (1, 1)]
    map_generations = {
        record["map_generation"]
        for record in records
        if record["event"] == "vllm.expert_load.physical_to_logical_map"
    }
    count_rows = [
        record for record in records if record["event"] == "vllm.expert_load.iteration"
    ]
    assert count_rows
    assert all(record["map_generation"] in map_generations for record in count_rows)
    summary_record = next(
        record for record in records if record["event"] == "vllm.expert_load"
    )
    assert summary_record["counts"] == [7, 8, 9]
    assert summary_record["map_generation"] == 4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_writer_backpressure_exports_drops_by_generation_and_window(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=2,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    stats = _make_shared_trace_stats(
        config,
        [3],
        2,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
    )
    stats.current = None
    plan = _make_report_plan(2, config, trace_slot_available=False)
    assert plan is not None

    stats._queue_report(
        2,
        plan,
        [[0], [1]],
        [1],
        {(0, 1): (1, 0)},
    )
    stats.close()

    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    dropped = [r for r in records if r["event"] == "vllm.expert_load.trace_dropped"]
    assert [
        (r["map_generation"], r["sample_window"], r["dropped_iterations"])
        for r in dropped
    ] == [
        (0, {"step_begin": 1, "step_end": 1}, 1),
        (1, {"step_begin": 2, "step_end": 2}, 1),
    ]
    assert all(r["reason"] == "writer_backpressure" for r in dropped)
    assert not any(r["event"] == "vllm.expert_load.iteration" for r in records)


def test_slow_writer_slot_cannot_be_reused():
    stats: Any = object.__new__(ExpertLoadStats)
    stats.current = None
    pending: list[Future[None]] = [Future(), Future()]
    stats.slots = [SimpleNamespace(future=f, iterations=[9]) for f in pending]
    stats._acquire()
    assert stats.current is None
    pending[1].set_result(None)
    stats._acquire()
    assert stats.current is stats.slots[1]
    assert stats.current.iterations == []
    assert stats.slots[0].iterations == [9]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_summary_only_reporting_does_not_use_export_writer(monkeypatch, caplog_vllm):
    stats = ExpertLoadStats(
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cuda"),
    )
    stats.active = True
    write = Mock(side_effect=AssertionError("summary-only mode must not export"))
    monkeypatch.setattr(stats.reporter, "write", write)
    assert stats.slots == []

    for _ in range(4):
        stats.begin_step(1)
        stats.counts.fill_(1)
        stats.finish_step()
    for slot in stats.reporter._summary_slots:
        if slot.future is not None:
            slot.future.result(timeout=30)
    stats.close()

    assert (
        "Expert balancedness [target:unknown] step=4 "
        "min/mean/max=1.0000/1.0000/1.0000" in caplog_vllm.text
    )
    write.assert_not_called()


def test_summary_only_tracker_skips_trace_scratch():
    stats = ExpertLoadStats(
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
    )

    assert stats.report_snapshot.shape == (1, 1, 2)
    assert stats.pending_summary is None
    stats.close()


def test_group_close_can_leave_shared_summary_drain_to_runner():
    trackers = [
        ExpertLoadStats(
            ExpertLoadStatsConfig(enabled=True, log_interval=1),
            [index],
            2,
            {"dp_rank": 0},
            torch.device("cpu"),
        )
        for index in range(2)
    ]
    waits = [Mock() for _ in trackers]
    for tracker, wait in zip(trackers, waits):
        tracker.reporter.wait_for_summaries = wait

    ExpertLoadStatsGroup(trackers).close(wait_timeout=0, wait_for_summaries=False)

    for wait in waits:
        wait.assert_not_called()


def test_trace_requires_shared_expert_load_history_owner(tmp_path):
    with pytest.raises(ValueError, match="ExpertLoadState history owner"):
        ExpertLoadStats(
            ExpertLoadStatsConfig(
                enabled=True, trace_output_dir=str(tmp_path), window_size=2
            ),
            [0],
            2,
            {"dp_rank": 0},
            torch.device("cpu"),
        )


def test_nonleader_trace_tracker_skips_export_slots(tmp_path):
    stats = _make_shared_trace_stats(
        ExpertLoadStatsConfig(
            enabled=True, window_size=2, trace_output_dir=str(tmp_path)
        ),
        [0],
        2,
        {"ep_rank": 1},
        torch.device("cpu"),
        is_ep_leader=False,
    )

    assert stats.report_snapshot.shape == (3, 1, 2)
    assert stats.slots == []
    assert stats.current is None
    assert stats.copy_stream is None
    stats.close()


def test_trace_collective_storage_matches_tracker_grouping(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True, window_size=2, trace_output_dir=str(tmp_path)
    )
    target = _make_shared_trace_stats(
        config,
        [0],
        2,
        {"ep_rank": 0},
        torch.device("cpu"),
        is_ep_leader=False,
    )
    draft = _make_shared_trace_stats(
        config,
        [0],
        2,
        {"ep_rank": 0},
        torch.device("cpu"),
        model_role="draft",
        is_ep_leader=False,
    )

    grouped = ExpertLoadStatsGroup([target, draft])
    report_group = grouped.report_groups[0]
    assert report_group.trackers == [target, draft]
    assert report_group.payload is not None
    assert report_group.collective_payload is not None
    assert report_group.payload.data_ptr() == report_group.collective_payload.data_ptr()
    assert report_group.summary_payload is None
    assert report_group.collective_payload.numel() == report_group.payload.numel()
    assert [view.numel() for view in report_group.payload_slices] == [
        target.report_snapshot.numel(),
        draft.report_snapshot.numel(),
    ]
    assert all(
        tracker.report_snapshot.data_ptr() == role_payload.data_ptr()
        for tracker, role_payload in zip([target, draft], report_group.payload_slices)
    )

    single = _make_shared_trace_stats(
        config,
        [0],
        2,
        {"ep_rank": 0},
        torch.device("cpu"),
        is_ep_leader=False,
    )
    single_group = ExpertLoadStatsGroup([single])
    single_report_group = single_group.report_groups[0]
    assert single_report_group.payload is not None
    assert (
        single_report_group.payload_slices[0].numel() == single.report_snapshot.numel()
    )
    assert single_report_group.payload.data_ptr() == single.report_snapshot.data_ptr()

    grouped.close(wait_timeout=0)
    single_group.close(wait_timeout=0)


def test_report_group_keeps_target_and_draft_token_counts_separate():
    config = ExpertLoadStatsConfig(enabled=True, log_interval=1)
    target = ExpertLoadStats(config, [0], 2, {"dp_rank": 0}, torch.device("cpu"))
    draft = ExpertLoadStats(
        config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cpu"),
        model_role="draft",
    )
    group = ExpertLoadStatsGroup([target, draft])
    group.active = True

    group.begin_step(5)
    group.set_valid_tokens(7)
    draft.set_valid_tokens(3)

    assert target.num_valid_tokens.item() == 7
    assert draft.num_valid_tokens.item() == 3
    group.discard_step()
    group.close()


def test_single_trace_report_uses_group_reduction(tmp_path, monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    stats = _make_shared_trace_stats(
        ExpertLoadStatsConfig(
            enabled=True,
            log_interval=1,
            window_size=2,
            trace_output_dir=str(tmp_path),
        ),
        [0],
        3,
        {"ep_rank": 0},
        torch.device("cpu"),
        is_ep_leader=False,
    )
    stats.ep_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[0, 1],
        device_group=object(),
    )
    stats.reporter.slot_owners = [np.asarray([1, 0, 1])]
    group = ExpertLoadStatsGroup([stats])
    report_group = group.report_groups[0]
    stats.report_snapshot[0].copy_(torch.tensor([[1, 2, 3]]))
    remote_counts = torch.zeros_like(report_group.collective_payload)
    remote_counts[:3] = torch.tensor([5, 7, 11])

    def add_remote_counts(payload, ep_group):
        assert ep_group is stats.ep_group
        assert payload.numel() == report_group.collective_payload.numel()
        payload.add_(remote_counts)
        return True

    reduce = Mock(side_effect=add_remote_counts)
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)
    summaries = []

    def capture_summary(counts, *_args, **_kwargs):
        assert _kwargs["already_reduced"]
        summaries.append(counts.clone())

    stats.reporter._stage_rank_summary = capture_summary

    stats.pending_report = stats_module._PendingReport(
        step_end=1,
        plan=_ExpertLoadReportPlan(True, (), False),
        trace_generations=[],
        summary_generations=[0],
        maps={},
    )
    group.flush_pending_reports()

    reduce.assert_called_once()
    assert summaries[0].tolist() == [[9, 20]]
    group.close(wait_timeout=0)


def test_trace_group_reduces_physical_counts_before_destination_aggregation(
    tmp_path, monkeypatch
):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=1,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    target = _make_shared_trace_stats(
        config,
        [0],
        3,
        {"ep_rank": 0},
        torch.device("cpu"),
        is_ep_leader=False,
    )
    draft = _make_shared_trace_stats(
        config,
        [0],
        2,
        {"ep_rank": 0},
        torch.device("cpu"),
        model_role="draft",
        is_ep_leader=False,
    )
    ep_group = SimpleNamespace(
        world_size=2,
        rank_in_group=0,
        ranks=[0, 1],
        device_group=object(),
    )
    target.ep_group = draft.ep_group = ep_group
    target.reporter.slot_owners = [np.asarray([1, 0, 1])]
    draft.reporter.slot_owners = [np.asarray([1, 0])]

    group = ExpertLoadStatsGroup([target, draft])
    report_group = group.report_groups[0]
    assert report_group.payload is not None
    target.report_snapshot[0].copy_(torch.tensor([[1, 2, 3]]))
    target.report_snapshot[1].copy_(torch.tensor([[50, 60, 70]]))
    draft.report_snapshot[0].copy_(torch.tensor([[6, 8]]))
    draft.report_snapshot[1].copy_(torch.tensor([[80, 90]]))

    remote_counts = torch.zeros_like(report_group.payload)
    remote_target = remote_counts[: target.report_snapshot.numel()].view_as(
        target.report_snapshot
    )
    remote_draft = remote_counts[target.report_snapshot.numel() :].view_as(
        draft.report_snapshot
    )
    remote_target[0].copy_(torch.tensor([[5, 7, 11]]))
    remote_target[1].copy_(torch.tensor([[500, 600, 700]]))
    remote_draft[0].copy_(torch.tensor([[2, 3]]))
    remote_draft[1].copy_(torch.tensor([[800, 900]]))

    def add_remote_counts(payload, ep_group):
        assert ep_group is target.ep_group
        assert payload.numel() == report_group.payload.numel()
        payload.add_(remote_counts)
        return True

    reduce = Mock(side_effect=add_remote_counts)
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)
    summaries = {"target": [], "draft": []}

    def capture_summary(role):
        def capture(counts, *_args, **_kwargs):
            assert _kwargs["already_reduced"]
            summaries[role].append(counts.clone())

        return capture

    for tracker in (target, draft):
        tracker.reporter._stage_rank_summary = capture_summary(tracker.model_role)
        tracker.pending_report = stats_module._PendingReport(
            step_end=1,
            plan=_ExpertLoadReportPlan(True, (1,), False),
            trace_generations=[[0]],
            summary_generations=[0],
            maps={},
        )

    group.flush_pending_reports()

    reduce.assert_called_once()
    assert report_group.collective_payload.numel() == report_group.payload.numel()
    assert [view.shape for view in report_group.payload_slices] == [
        target.report_shape,
        draft.report_shape,
    ]
    torch.testing.assert_close(target.report_snapshot[0], torch.tensor([[6, 9, 14]]))
    torch.testing.assert_close(
        target.report_snapshot[1], torch.tensor([[550, 660, 770]])
    )
    torch.testing.assert_close(draft.report_snapshot[0], torch.tensor([[8, 11]]))
    torch.testing.assert_close(draft.report_snapshot[1], torch.tensor([[880, 990]]))
    assert summaries["target"][0].tolist() == [[9, 20]]
    assert summaries["draft"][0].tolist() == [[11, 8]]
    group.close(wait_timeout=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_full_export_budget_preserves_coalesced_summary_drop_accounting(
    monkeypatch, tmp_path
):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=1,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.pending_summary.fill_(5)
    stats.pending_summary_metadata = _PendingSummary(
        step_end=1,
        dropped=7,
        dropped_summary_intervals=2,
        generations=[],
        maps={},
        dropped_trace_details=[
            {
                "layer": 0,
                "map_generation": 7,
                "sample_window": {"step_begin": 0, "step_end": 0},
                "dropped_iterations": 3,
                "reason": "writer_backpressure",
            }
        ],
    )
    stats.report_snapshot[0].fill_(9)
    plan = _make_report_plan(2, config, trace_slot_available=False)
    assert plan is not None
    original_reserve = stats_module._reserve_export_work
    rejected_first = False

    def reserve_after_rejection():
        nonlocal rejected_first
        if not rejected_first:
            rejected_first = True
            return False
        return original_reserve()

    with stats_module._EXPORT_WORK_LOCK:
        in_flight_before = stats_module._EXPORT_WORK_IN_FLIGHT
    monkeypatch.setattr(stats_module, "_reserve_export_work", reserve_after_rejection)
    written_records = []
    monkeypatch.setattr(
        stats.reporter,
        "write",
        lambda records: written_records.extend(records),
    )

    stats._queue_report(2, plan, [[0], [1]], [0], {(0, 0): (0, 1)})

    assert stats.pending_summary_metadata is not None
    assert stats.pending_summary_metadata.step_end == 2
    torch.testing.assert_close(
        stats.pending_summary, torch.full((1, 2), 9, device="cuda")
    )
    assert stats.pending_summary_metadata.dropped == 7
    assert stats.pending_summary_metadata.dropped_summary_intervals == 3
    details = stats.pending_summary_metadata.dropped_trace_details
    assert sum(item["dropped_iterations"] for item in details) == 5
    assert any(
        item["map_generation"] == 7 and item["dropped_iterations"] == 3
        for item in details
    )
    assert any(
        item["map_generation"] is None
        and item.get("map_generation_range") == {"start": 1, "end": 1}
        and item["dropped_iterations"] == 1
        for item in details
    )

    stats.close()

    with stats_module._EXPORT_WORK_LOCK:
        assert in_flight_before == stats_module._EXPORT_WORK_IN_FLIGHT

    summaries = [
        record for record in written_records if record["event"] == "vllm.expert_load"
    ]
    assert len(summaries) == 1
    assert summaries[0]["dropped_summary_intervals"] == 3
    exported_details = [
        record
        for record in written_records
        if record["event"] == "vllm.expert_load.trace_dropped"
        and record["reason"] == "writer_backpressure"
    ]
    assert sum(item["dropped_iterations"] for item in exported_details) == 5
    assert len(exported_details) == len(details)
    assert [item["dropped_iterations"] for item in exported_details].count(3) == 1
    assert [item["dropped_iterations"] for item in exported_details].count(1) == 2


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_periodic_trace_reports_recover_after_export_rejection(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=1, window_size=2, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.active = True
    original_reserve = stats_module._reserve_export_work
    rejected_first = False

    def reserve_after_rejection():
        nonlocal rejected_first
        if not rejected_first:
            rejected_first = True
            return False
        return original_reserve()

    monkeypatch.setattr(stats_module, "_reserve_export_work", reserve_after_rejection)
    written_records = []
    monkeypatch.setattr(
        stats.reporter,
        "write",
        lambda records: written_records.extend(records),
    )

    try:
        for step in range(1, 4):
            stats.begin_step(1)
            stats.counts.fill_(step)
            stats.finish_step()
            if step == 1:
                assert stats.pending_summary_metadata is not None
                assert stats.pending_summary_metadata.step_end == 1
            elif step == 2:
                assert stats.pending_summary_metadata is None

        for slot in stats.slots:
            if slot.future is not None:
                slot.future.result(timeout=30)

        summaries = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load"
        ]
        assert [record["step_end"] for record in summaries] == [2, 3]
        assert [record["dropped_trace_iterations"] for record in summaries] == [0, 0]
        assert stats.pending_summary_metadata is None
        iteration_rows = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load.iteration"
        ]
        rows_by_window = {}
        for record in iteration_rows:
            window = (
                record["sample_window"]["step_begin"],
                record["sample_window"]["step_end"],
            )
            rows_by_window.setdefault(window, set()).add(record["iteration"])
        assert rows_by_window == {(1, 2): {1, 2}, (2, 3): {2, 3}}
    finally:
        stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_rejected_trace_step_counts_as_dropped_after_it_expires(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=2, window_size=3, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.active = True
    original_reserve = stats_module._reserve_export_work
    rejected_first = False

    def reserve_after_rejection():
        nonlocal rejected_first
        if not rejected_first:
            rejected_first = True
            return False
        return original_reserve()

    monkeypatch.setattr(stats_module, "_reserve_export_work", reserve_after_rejection)
    written_records = []
    monkeypatch.setattr(
        stats.reporter,
        "write",
        lambda records: written_records.extend(records),
    )

    try:
        for step in range(1, 5):
            stats.begin_step(1)
            stats.counts.fill_(step)
            stats.finish_step()

        for slot in stats.slots:
            if slot.future is not None:
                slot.future.result(timeout=30)

        summaries = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load"
        ]
        assert [record["step_end"] for record in summaries] == [4]
        assert summaries[0]["dropped_trace_iterations"] == 1
        iteration_rows = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load.iteration"
        ]
        assert {record["iteration"] for record in iteration_rows} == {2, 3, 4}
    finally:
        stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_resize_trace_flush_keeps_pending_summary_and_merges_maps(
    monkeypatch, tmp_path
):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=1, window_size=2, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.pending_summary.copy_(torch.tensor([[5, 6]], device="cuda"))
    stats.pending_summary_metadata = _PendingSummary(
        step_end=1,
        dropped=0,
        dropped_summary_intervals=0,
        generations=[0],
        maps={(0, 0): (0, 1)},
        dropped_trace_details=[],
    )
    payload = torch.zeros((3, 1, 2), dtype=torch.int64, device="cuda")
    payload[1].fill_(4)
    payload[2].fill_(7)
    written_records = []
    monkeypatch.setattr(
        stats.reporter,
        "write",
        lambda records: written_records.extend(records),
    )

    try:
        stats._queue_report(
            3,
            _ExpertLoadReportPlan(False, (2, 3), False),
            [[1], [1]],
            [1],
            {(0, 1): (1, 0)},
            payload=payload,
        )
        for slot in stats.slots:
            if slot.future is not None:
                slot.future.result(timeout=30)

        summaries = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load"
        ]
        assert len(summaries) == 1
        assert summaries[0]["step_end"] == 1
        assert summaries[0]["counts"] == [5, 6]
        iteration_rows = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load.iteration"
        ]
        assert {record["iteration"] for record in iteration_rows} == {2, 3}
        map_records = [
            record
            for record in written_records
            if record["event"] == "vllm.expert_load.physical_to_logical_map"
        ]
        assert {record["map_generation"] for record in map_records} == {0, 1}
        assert stats.pending_summary_metadata is None
    finally:
        stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_resize_trace_flush_reacquires_completed_export_slot(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=3, window_size=4, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.iteration = 7
    assert stats.trace_history is not None
    stats.trace_history[0].fill_(7)
    stats.trace_step_to_row = {7: 0}
    stats.trace_step_generations = {7: [0]}
    completed = Future()
    completed.set_result(None)
    stats.slots[0].future = completed
    stats.current = None
    stats_group = ExpertLoadStatsGroup([stats])

    stats_group.flush_trace_window()
    stats_group.close()
    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    assert {
        record["iteration"]
        for record in records
        if record["event"] == "vllm.expert_load.iteration"
    } == {7}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_resize_close_reacquires_completed_slot_without_trace_flush(
    monkeypatch, tmp_path
):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=3, window_size=2, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.iteration = 3
    stats.pending_summary.fill_(5)
    stats.pending_summary_metadata = _PendingSummary(
        step_end=3,
        dropped=0,
        dropped_summary_intervals=0,
        generations=[0],
        maps={(0, 0): (0, 1)},
        dropped_trace_details=[],
    )
    completed = Future()
    completed.set_result(None)
    stats.slots[0].future = completed
    stats.current = None
    flushed = []
    monkeypatch.setattr(stats, "_flush", lambda slot: flushed.append(slot) or True)

    stats.close(wait=False)

    assert len(flushed) == 1
    assert flushed[0].step_end == 3
    torch.testing.assert_close(
        flushed[0].device[0], torch.full((1, 2), 5, device="cuda")
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_resize_final_trace_drop_is_counted_in_pending_summary(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=3, window_size=2, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.iteration = 2
    stats.pending_summary.fill_(5)
    stats.pending_summary_metadata = _PendingSummary(
        step_end=1,
        dropped=0,
        dropped_summary_intervals=0,
        generations=[0],
        maps={(0, 0): (0, 1)},
        dropped_trace_details=[],
    )
    assert stats.trace_history is not None
    stats.trace_history[0].fill_(4)
    stats.trace_step_to_row = {2: 0}
    stats.trace_step_generations = {2: [0]}
    stats.pending_trace_steps = {2}
    monkeypatch.setattr(stats_module, "_reserve_export_work", lambda: False)
    stats_group = ExpertLoadStatsGroup([stats])

    stats_group.flush_trace_window()

    assert stats.pending_summary_metadata is not None
    assert stats.pending_summary_metadata.dropped == 1
    assert stats.pending_trace_steps == set()
    stats._finalize_pending_trace_steps()
    assert stats.pending_summary_metadata.dropped == 1

    completed = Future()
    completed.set_result(None)
    stats.current = None
    stats.slots[0].future = completed
    flushed = []
    monkeypatch.setattr(stats, "_flush", lambda slot: flushed.append(slot) or True)
    stats.close(wait=False)

    assert len(flushed) == 1
    assert flushed[0].dropped == 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_resize_close_remains_nonblocking_when_export_slots_are_busy(
    monkeypatch, tmp_path
):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=3, window_size=2, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.pending_summary_metadata = _PendingSummary(
        step_end=3,
        dropped=0,
        dropped_summary_intervals=0,
        generations=[0],
        maps={},
        dropped_trace_details=[],
    )
    stats.slots[0].future = Future()
    stats.slots[1].future = Future()
    stats.current = None
    flushed = []
    monkeypatch.setattr(stats, "_flush", lambda slot: flushed.append(slot) or True)

    stats.close(wait=False)

    assert not flushed
    assert stats.pending_summary_metadata is None


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_topology_close_does_not_wait_for_blocked_writer(monkeypatch, tmp_path):
    stats = _make_shared_trace_stats(
        ExpertLoadStatsConfig(
            enabled=True, log_interval=1, trace_output_dir=str(tmp_path)
        ),
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cuda"),
    )
    stats.active = True
    writer_started = threading.Event()
    release_writer = threading.Event()
    close_finished = threading.Event()
    original_write = stats.reporter.write

    def slow_write(records):
        writer_started.set()
        assert release_writer.wait(timeout=30)
        original_write(records)

    monkeypatch.setattr(stats.reporter, "write", slow_write)
    stats.begin_step(1)
    stats.counts.fill_(1)
    stats.finish_step()
    assert writer_started.wait(timeout=30)

    def close_for_topology_change():
        stats.close(wait=False)
        close_finished.set()

    close_thread = threading.Thread(target=close_for_topology_change)
    close_thread.start()
    try:
        assert close_finished.wait(timeout=5)
    finally:
        release_writer.set()
        close_thread.join(timeout=30)
    assert not close_thread.is_alive()
    for slot in stats.slots:
        if slot.future is not None:
            slot.future.result(timeout=30)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_writer_work_is_bounded_across_tracker_generations(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    writer_started = threading.Event()
    release_writer = threading.Event()
    stats_by_generation = []

    def blocked_write(records):
        writer_started.set()
        assert release_writer.wait(timeout=30)

    try:
        for generation in range(stats_module._EXPORT_WORK_LIMIT + 3):
            stats = _make_shared_trace_stats(
                ExpertLoadStatsConfig(
                    enabled=True,
                    log_interval=1,
                    trace_output_dir=str(tmp_path / str(generation)),
                ),
                [generation],
                2,
                {"dp_rank": 0},
                torch.device("cuda"),
            )
            stats.active = True
            monkeypatch.setattr(stats.reporter, "write", blocked_write)
            stats_by_generation.append(stats)
            stats.begin_step(1)
            stats.counts.fill_(1)
            stats.finish_step()
            if generation == 0:
                assert writer_started.wait(timeout=5)
            stats.close(wait=False)

        accepted_futures = [
            slot.future
            for stats in stats_by_generation
            for slot in stats.slots
            if slot.future is not None
        ]
        assert len(accepted_futures) == stats_module._EXPORT_WORK_LIMIT
        writer_threads = [
            thread for thread in threading.enumerate() if thread.name == "expert-load"
        ]
        assert len(writer_threads) == 1
        assert writer_threads[0].daemon
    finally:
        release_writer.set()
        futures = [
            slot.future
            for stats in stats_by_generation
            for slot in stats.slots
            if slot.future is not None
        ]
        for future in futures:
            future.result(timeout=30)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_trace_flush_does_not_wait_for_blocked_writer(
    monkeypatch, tmp_path, caplog_vllm
):
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=3, window_size=4, trace_output_dir=str(tmp_path)
    )
    stats = _make_shared_trace_stats(
        config, [0], 2, {"dp_rank": 0}, torch.device("cuda")
    )
    stats.active = True
    stats_group = ExpertLoadStatsGroup([stats])
    writer_started = threading.Event()
    release_writer = threading.Event()
    flush_finished = threading.Event()
    original_write = stats.reporter.write
    write_count = 0

    def slow_write(records):
        nonlocal write_count
        write_count += 1
        if write_count == 1:
            writer_started.set()
            assert release_writer.wait(timeout=30)
        original_write(records)

    monkeypatch.setattr(stats.reporter, "write", slow_write)
    for step in range(1, 8):
        stats_group.begin_step(1)
        stats.counts.fill_(step)
        stats_group.finish_step()
        if step == 3:
            assert writer_started.wait(timeout=30)
            for slot in stats.reporter._summary_slots:
                if slot.future is not None:
                    slot.future.result(timeout=30)
        if step == 6:
            for slot in stats.reporter._summary_slots:
                if slot.future is not None:
                    slot.future.result(timeout=30)
    assert stats.current is None
    assert all(
        slot.future is not None and not slot.future.done() for slot in stats.slots
    )

    def flush_for_topology_change():
        stats_group.flush_trace_window()
        flush_finished.set()

    flush_thread = threading.Thread(target=flush_for_topology_change)
    flush_thread.start()
    try:
        assert flush_finished.wait(timeout=5)
        assert "Expert balancedness [target:unknown] step=3 " in caplog_vllm.text
        assert "Expert balancedness [target:unknown] step=6 " in caplog_vllm.text
        assert all(
            slot.future is not None and not slot.future.done() for slot in stats.slots
        )
    finally:
        release_writer.set()
        flush_thread.join(timeout=30)
        stats_group.close()
    assert not flush_thread.is_alive()


@pytest.mark.parametrize("operation", ["mkdir", "open"])
def test_writer_errors_disable_file_export_without_failing_serving(
    tmp_path, monkeypatch, caplog_vllm, operation
):
    reporter = ExpertLoadReporter(
        ExpertLoadStatsConfig(enabled=True, trace_output_dir=str(tmp_path)),
        [2],
        64,
        {"dp_rank": 0},
    )
    counts = np.ones((1, 64), dtype=np.int64)
    maps = {(0, 0): tuple(range(64))}
    records = reporter.consume(counts, counts[None][:0], [], 1, 0, True, [], [0], maps)
    failed_write = Mock(side_effect=OSError("disk full"))
    monkeypatch.setattr(Path, operation, failed_write)
    reporter.write(records)
    reporter.write(records)
    failed_write.assert_called_once()
    assert reporter.export_errors == 1
    assert caplog_vllm.text.count("JSONL export disabled") == 1
    assert "Expert balancedness" not in caplog_vllm.text
    next_records = reporter.consume(
        counts, counts[None][:0], [], 2, 0, True, [], [0], maps
    )
    next_summary = next(r for r in next_records if r["event"] == "vllm.expert_load")
    assert next_summary["assignments"] == 64
    assert "export_errors" not in next_summary
    assert "export errors" not in caplog_vllm.text


def test_summary_logging_is_bounded_and_keeps_vectors_in_jsonl(tmp_path, caplog_vllm):
    reporter = ExpertLoadReporter(
        ExpertLoadStatsConfig(enabled=True, trace_output_dir=str(tmp_path)),
        list(range(4)),
        64,
        {"dp_rank": 0},
        model_name="Qwen/Qwen3-8B",
    )
    counts = np.ones((4, 64), dtype=np.int64)
    maps = {(i, 0): tuple(range(64)) for i in range(4)}
    records = reporter.consume(
        counts, counts[None][:0], [], 1, 0, True, [], [0] * 4, maps
    )
    reporter.write(records)
    reporter.log_balancedness(1, np.ones((4, 2), dtype=np.int64))
    assert len(caplog_vllm.records) == 1
    assert caplog_vllm.text.strip().endswith(
        "Expert balancedness [target:Qwen/Qwen3-8B] step=1 "
        "min/mean/max=1.0000/1.0000/1.0000"
    )
    assert "assignments" not in caplog_vllm.text
    assert reporter.path is not None
    summaries = [
        json.loads(line)
        for line in reporter.path.read_text().splitlines()
        if json.loads(line)["event"] == "vllm.expert_load"
    ]
    assert len(summaries) == 4
    assert all(record["counts"] == [1] * 64 for record in summaries)


def test_activation_discards_warmup_counts_and_report_snapshot(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    stats: Any = object.__new__(ExpertLoadStats)
    stats.config = ExpertLoadStatsConfig(enabled=True)
    stats.counts = torch.ones((1, 64), dtype=torch.int64)
    stats.report_snapshot = torch.zeros((1, 1, 64), dtype=torch.int64)
    stats.num_valid_tokens = torch.tensor(4)
    stats.trace_history = None
    stats.shared_load_buffer = None
    stats.load_state = None
    finish = Mock()
    monkeypatch.setattr(stats_module, "finish_expert_load_iteration", {(1,): finish})
    stats.warmup()
    assert [call.kwargs["WRITE_SUMMARY"] for call in finish.call_args_list] == [
        False,
        True,
    ]
    assert not stats.counts.any() and not stats.report_snapshot.any()
    assert stats.num_valid_tokens.item() == 0


def test_summary_only_skips_steps_without_a_report():
    config = ExpertLoadStatsConfig(enabled=True, log_interval=100)
    assert not _requires_sample(1, config, recording_enabled=False)
    assert _requires_sample(1, config, recording_enabled=True)
    assert _requires_sample(100, config, recording_enabled=False)


def test_trace_sampling_stays_within_each_report_lookback():
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=1000,
        window_size=100,
        trace_output_dir="unused",
    )

    assert not _requires_sample(1, config, recording_enabled=False)
    assert not _requires_sample(900, config, recording_enabled=False)
    assert _requires_sample(901, config, recording_enabled=False)
    assert _requires_sample(1000, config, recording_enabled=False)
    assert not _requires_sample(1001, config, recording_enabled=False)
    assert _requires_sample(1901, config, recording_enabled=False)


def test_trace_report_windows_overlap_and_clip_to_first_step():
    assert _trace_window_steps(3, 4) == [1, 2, 3]
    assert _trace_window_steps(6, 4) == [3, 4, 5, 6]


def test_partial_trace_flush_uses_the_next_report_sampling_schedule():
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=1000,
        window_size=100,
        trace_output_dir="unused",
    )

    assert _trace_flush_steps(100, config) == ()
    assert _trace_flush_steps(950, config) == tuple(range(901, 951))
    assert _trace_flush_steps(1000, config) == ()
    assert _trace_flush_steps(1050, config) == ()
    assert _trace_flush_steps(1950, config) == tuple(range(1901, 1951))

    overlapping = ExpertLoadStatsConfig(
        enabled=True, log_interval=4, window_size=6, trace_output_dir="unused"
    )
    assert _trace_flush_steps(4, overlapping) == ()
    assert _trace_flush_steps(5, overlapping) == (5,)
    assert _trace_flush_steps(7, overlapping) == (5, 6, 7)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_eplb_counters_and_trace_history_are_reused():
    config = ExpertLoadStatsConfig(
        enabled=True, trace_output_dir="unused", window_size=4
    )
    owner = ExpertLoadState(torch.device("cuda"), history_size=8, trace_window_size=4)
    model_state = owner.add_model(2, 8)
    assert model_state.history_buffer is not None
    stats = ExpertLoadStats(
        config,
        [0, 1],
        8,
        {"ep_rank": 0},
        torch.device("cuda"),
        shared_load_buffer=model_state.current_buffer,
        shared_trace_history=model_state.history_buffer,
        load_state=owner,
    )

    assert stats.counts.data_ptr() == model_state.current_buffer.data_ptr()
    assert stats.trace_history is model_state.history_buffer
    stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_warmup_copies_active_width_trace_history_into_capacity_buffer(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=4,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    owner = ExpertLoadState(torch.device("cuda"), history_size=2, trace_window_size=2)
    model_state = owner.add_model(1, 2, capacity=4)
    assert model_state.history_buffer is not None
    model_state.history_buffer.copy_(
        torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.int32, device="cuda")
    )
    stats = ExpertLoadStats(
        config,
        [0],
        4,
        {"ep_rank": 0},
        torch.device("cuda"),
        shared_load_buffer=model_state.current_buffer,
        shared_trace_history=model_state.history_buffer,
        load_state=owner,
    )

    stats.warmup()
    torch.accelerator.synchronize()

    torch.testing.assert_close(
        stats.slots[0].device[1, :, :2],
        torch.tensor([[1, 2]], dtype=torch.int64, device="cuda"),
    )
    stats.close()


def test_trace_copy_handles_multi_step_wrapped_windows():
    history = torch.arange(24, dtype=torch.int32).view(3, 1, 8)
    trace = torch.empty((4, 1, 8), dtype=torch.int64)

    _copy_trace_rows(trace, history, [2, 0])
    torch.testing.assert_close(
        trace[1:3], torch.stack((history[2], history[0])).to(torch.int64)
    )

    _copy_trace_rows(trace, history, [1, 2, 0])
    torch.testing.assert_close(
        trace[1:], torch.stack((history[1], history[2], history[0])).to(torch.int64)
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("eplb_shares_owner", [False, True])
def test_owner_backed_trace_finishes_without_a_standalone_destination(
    tmp_path, eplb_shares_owner
):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=100,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    owner = ExpertLoadState(torch.device("cuda"), history_size=2, trace_window_size=2)
    model_state = owner.add_model(num_layers=1, active_width=2)
    stats = ExpertLoadStats(
        config,
        [0],
        2,
        {"ep_rank": 0},
        torch.device("cuda"),
        shared_load_buffer=model_state.current,
        shared_trace_history=model_state.history_buffer,
        load_state=owner,
        eplb_shared_load_buffer=eplb_shares_owner,
    )
    stats.warmup()
    stats.recording_enabled = True
    history_step = (
        owner.commit_step(policy_record=False, trace_record=True, clear_current=False)
        if eplb_shares_owner
        else None
    )

    stats.end(history_step=history_step)
    torch.accelerator.synchronize()
    stats.close()

    assert stats.trace_step_to_row == {1: 0}


def test_trace_rows_keep_fixed_offsets_when_a_local_step_is_missing():
    history = torch.tensor([[[1, 2]], [[3, 4]], [[5, 6]]])
    destination = torch.zeros((5, 1, 2), dtype=torch.int64)

    _copy_trace_rows(destination, history, [1, None, 0])

    torch.testing.assert_close(
        destination,
        torch.tensor([[[0, 0]], [[3, 4]], [[0, 0]], [[1, 2]], [[0, 0]]]),
    )


def test_elastic_trace_uses_active_width_with_spare_pass_capacity():
    load_buffer = torch.zeros((2, 8), dtype=torch.int32)
    history = torch.arange(24, dtype=torch.int32).view(2, 2, 6)

    _validate_eplb_trace_layout(load_buffer, 6, history)

    report = torch.zeros((3, 2, 8), dtype=torch.int32)
    _copy_trace_rows(report, history, [1, 0])
    torch.testing.assert_close(report[1, :, :6], history[1])
    torch.testing.assert_close(report[2, :, :6], history[0])
    assert not report[:, :, 6:].any()
    with pytest.raises(ValueError, match="does not match the active load width"):
        _validate_eplb_trace_layout(load_buffer, 6, history[:, :, :5])


def test_draft_trace_prefers_its_own_history_row():
    target = ExpertLoadState(torch.device("cpu"), 4, policy_window_size=4)
    target.add_model(1, 1)
    for _ in range(4):
        target_row = target.commit_step(
            policy_record=True, trace_record=False, clear_current=True
        )

    draft = ExpertLoadState(torch.device("cpu"), 2, trace_window_size=2)
    draft.add_model(1, 1)
    draft_row = draft.commit_step(
        policy_record=False, trace_record=True, clear_current=True
    )

    assert target_row == 3 and draft_row == 0
    assert _trace_history_row(2, target_row, draft_row) == 0
    assert _trace_history_row(2, target_row, None) == 1


def test_destination_rank_loads_follow_resolved_noncontiguous_owners():
    physical_counts = np.array([[1, 2, 3, 4, 5], [3, 0, 2, 1, 0]])
    owners = [np.array([2, 0, 2, 1, 0]), np.array([1, 0, 2, 1])]
    rank_counts = _destination_rank_counts(physical_counts, owners, 3)
    np.testing.assert_array_equal(rank_counts, [[7, 4, 4], [0, 4, 2]])
    np.testing.assert_allclose(
        _balancedness_range(rank_counts),
        (0.5, (5 / 7 + 0.5) / 2, 5 / 7),
    )


def test_ep_reduction_sums_source_owned_small_counts(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    payload = torch.tensor([[[1]], [[0]]], dtype=torch.int64)
    remote_source_counts = torch.tensor([[[0]], [[1]]], dtype=torch.int64)

    def reduce(value, *, group_dst, group):
        assert group_dst == 0
        value.add_(remote_source_counts)

    monkeypatch.setattr(stats_module.torch.distributed, "reduce", reduce)
    ep_group = SimpleNamespace(
        world_size=2, rank_in_group=0, ranks=[0, 1], device_group=object()
    )
    assert _reduce_to_ep_leader(payload, ep_group)
    torch.testing.assert_close(payload, torch.tensor([[[1]], [[1]]]))


@pytest.mark.parametrize("defer_report", [False, True])
def test_reports_reduce_once_per_distinct_ep_group(monkeypatch, defer_report):
    from vllm.v1.worker import expert_load_stats as stats_module

    report = SimpleNamespace(
        step_end=4, plan=None, trace_generations=[], summary_generations=[], maps={}
    )
    target_group = SimpleNamespace(device_group=object(), world_size=3)
    draft_group = SimpleNamespace(device_group=object(), world_size=3)

    def make_tracker(ep_group, model_role, name, snapshot, slot_owners):
        reporter = ExpertLoadReporter(
            layers=list(range(snapshot.shape[1])),
            num_experts=snapshot.shape[2],
            slot_owners=[np.asarray(owners) for owners in slot_owners],
            model_role=model_role,
            model_name=name,
        )
        reporter._stage_rank_summary = Mock()
        return SimpleNamespace(
            config=ExpertLoadStatsConfig(enabled=True),
            report_snapshot=snapshot,
            _report_snapshot=snapshot,
            pending_report=report,
            ep_group=ep_group,
            device=torch.device("cpu"),
            model_role=model_role,
            reporter=reporter,
            finish_step=Mock(),
            _queue_report=Mock(),
        )

    trackers = [
        make_tracker(
            target_group,
            "target",
            "target-a",
            torch.tensor([[[1, 2]], [[6, 7]]]),
            [[0, 1]],
        ),
        make_tracker(
            target_group,
            "target",
            "target-b",
            torch.tensor([[[3, 4, 5], [8, 9, 10]], [[0, 1, 2], [3, 4, 5]]]),
            [[0, 1, 2], [0, 1, 2]],
        ),
        make_tracker(
            draft_group,
            "draft",
            "draft-a",
            torch.tensor([[[11, 12]], [[13, 14]]]),
            [[0, 1]],
        ),
        make_tracker(
            draft_group,
            "draft",
            "draft-b",
            torch.tensor([[[21, 22]], [[23, 24]]]),
            [[0, 1]],
        ),
    ]
    group = ExpertLoadStatsGroup(trackers)
    reduce = Mock(return_value=True)
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)

    group.finish_step(defer_report=defer_report)
    if defer_report:
        assert reduce.call_count == 0
        group.flush_pending_reports()

    assert reduce.call_count == 2
    torch.testing.assert_close(
        reduce.call_args_list[0].args[0],
        torch.tensor([1, 2, 0, 3, 4, 5, 8, 9, 10]),
    )
    torch.testing.assert_close(
        reduce.call_args_list[1].args[0], torch.tensor([11, 12, 0, 21, 22, 0])
    )
    assert all(
        tracker.reporter._stage_rank_summary.call_args.kwargs["already_reduced"]
        for tracker in trackers
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_topology_flush_exports_trace_without_latest_summary(tmp_path, monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=4,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    stats = _make_shared_trace_stats(
        config,
        [12],
        4,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
    )
    dummy_stats = _make_shared_trace_stats(
        config,
        [13],
        4,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
        model_role="draft",
    )
    stats.active = True
    dummy_stats.active = True
    group = ExpertLoadStatsGroup([stats, dummy_stats])
    reduce = Mock(return_value=True)
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)
    for step in range(1, 4):
        group.begin_step(1)
        dummy_stats.num_valid_tokens.zero_()
        dummy_stats.step_dummy = True
        if stats.recording_enabled:
            stats.counts.copy_(
                torch.tensor([[0, 3, 0, 0]], dtype=torch.int64, device="cuda")
            )
        group.finish_step()
        if step == 1:
            group.flush_trace_window()
            assert reduce.call_count == 0
    assert (
        stats.trace_step_generations == dummy_stats.trace_step_generations == {3: [0]}
    )
    assert stats.trace_step_to_row == {3: 0}
    assert dummy_stats.trace_step_to_row == {}

    group.flush_trace_window()
    assert reduce.call_count == 1
    group.close()

    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    trace_rows = [record for record in records if "iteration" in record]
    assert [
        (
            record["iteration"],
            record["physical_slot"],
            record["count"],
            record["sample_window"],
        )
        for record in trace_rows
    ] == [
        (3, 0, 0, {"step_begin": 3, "step_end": 3}),
        (3, 1, 3, {"step_begin": 3, "step_end": 3}),
        (3, 2, 0, {"step_begin": 3, "step_end": 3}),
        (3, 3, 0, {"step_begin": 3, "step_end": 3}),
    ]
    assert not any(record["event"] == "vllm.expert_load" for record in records)
    assert dummy_stats.reporter.path is not None
    dummy_records = [
        json.loads(line) for line in dummy_stats.reporter.path.read_text().splitlines()
    ]
    dummy_trace_rows = [record for record in dummy_records if "iteration" in record]
    assert [
        (record["iteration"], record["count"], record["sample_window"])
        for record in dummy_trace_rows
    ] == [
        (3, 0, {"step_begin": 3, "step_end": 3}),
        (3, 0, {"step_begin": 3, "step_end": 3}),
        (3, 0, {"step_begin": 3, "step_end": 3}),
        (3, 0, {"step_begin": 3, "step_end": 3}),
    ]
    assert not any(record["event"] == "vllm.expert_load" for record in dummy_records)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_flush_after_report_skips_collective_until_next_trace_lookback(
    tmp_path, monkeypatch
):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=4,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    stats = _make_shared_trace_stats(
        config,
        [12],
        4,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
    )
    stats.active = True
    group = ExpertLoadStatsGroup([stats])
    reduce = Mock(return_value=True)
    monkeypatch.setattr(stats_module, "_reduce_to_ep_leader", reduce)

    for _step in range(1, 6):
        group.begin_step(1)
        if stats.recording_enabled:
            stats.counts.copy_(
                torch.tensor([[1, 2, 0, 0]], dtype=torch.int64, device="cuda")
            )
        group.finish_step()

    assert reduce.call_count == 1
    group.flush_trace_window()
    assert reduce.call_count == 1
    group.close()

    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    iterations = [record["iteration"] for record in records if "iteration" in record]
    assert iterations == [3] * 4 + [4] * 4


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_shutdown_flush_skips_cross_dp_trace_group(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=4,
        window_size=1,
        trace_output_dir=str(tmp_path),
    )
    stats = _make_shared_trace_stats(
        config,
        [12],
        4,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
    )
    stats.vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=2)
    )
    stats.active = True
    for _step in range(1, 5):
        stats.begin_step(1)
        if stats.recording_enabled:
            stats.counts.copy_(
                torch.tensor([[1, 2, 0, 0]], dtype=torch.int64, device="cuda")
            )
        stats.finish_step()
    group = ExpertLoadStatsGroup([stats])

    group.flush_trace_window(local_only=True)
    group.close()

    assert stats.trace_step_to_row == {4: 0}
    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    assert [record["iteration"] for record in records if "iteration" in record] == [
        4,
        4,
        4,
        4,
    ]


def test_writer_backpressure_drops_trace_detail_but_keeps_summary_plan():
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=10, window_size=4, trace_output_dir="unused"
    )
    plan = _make_report_plan(10, config, trace_slot_available=False)
    assert plan is not None
    assert plan.report_summary
    assert plan.trace_steps == (7, 8, 9, 10)
    assert plan.drop_trace


def test_overlapping_backpressure_counts_only_irrecoverable_trace_rows():
    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=2, window_size=3, trace_output_dir="unused"
    )
    pending_steps: set[int] = set()
    missed = _make_report_plan(2, config, trace_slot_available=False)
    assert missed is not None
    assert _advance_trace_window(pending_steps, missed) == 0
    assert pending_steps == {1, 2}

    recovered = _make_report_plan(4, config, trace_slot_available=True)
    assert recovered is not None
    assert _advance_trace_window(pending_steps, recovered) == 1
    assert pending_steps == set()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_grouped_trace_flush_counts_each_dropped_step_once(monkeypatch, tmp_path):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=2, window_size=3, trace_output_dir=str(tmp_path)
    )
    trackers = [
        _make_shared_trace_stats(
            config,
            [index],
            2,
            {"dp_rank": 0, "tp_rank": 0},
            torch.device("cuda"),
            model_role=role,
        )
        for index, role in enumerate(("target", "draft"))
    ]
    group = ExpertLoadStatsGroup(trackers)
    records_by_tracker = {tracker: [] for tracker in trackers}
    for tracker in trackers:
        tracker.active = True
        monkeypatch.setattr(
            tracker.reporter,
            "write",
            lambda records, tracker=tracker: records_by_tracker[tracker].extend(
                records
            ),
        )

    original_reserve = stats_module._reserve_export_work
    reserve_attempts = 0

    def reserve_after_two_reports():
        nonlocal reserve_attempts
        reserve_attempts += 1
        return reserve_attempts > 4 and original_reserve()

    monkeypatch.setattr(stats_module, "_reserve_export_work", reserve_after_two_reports)

    try:
        for step in range(1, 6):
            group.begin_step(1)
            for tracker in trackers:
                tracker.counts.fill_(step)
            group.finish_step()

        group.flush_trace_window()
    finally:
        group.close()

    for records in records_by_tracker.values():
        summaries = [
            record for record in records if record["event"] == "vllm.expert_load"
        ]
        assert len(summaries) == 1
        assert summaries[0]["step_end"] == 4
        assert summaries[0]["dropped_trace_iterations"] == 4
        iterations = [
            record["iteration"]
            for record in records
            if record["event"] == "vllm.expert_load.iteration"
        ]
        assert iterations == [5, 5]


def test_trace_window_copy_restores_chronological_order():
    history = torch.tensor(
        [[[10, 11]], [[20, 21]], [[30, 31]], [[40, 41]]],
        dtype=torch.int64,
    )
    output = torch.empty((5, 1, 2), dtype=torch.int64)
    _copy_trace_rows(output, history, [2, 3, 0, 1])
    torch.testing.assert_close(
        output[1:], torch.tensor([[[30, 31]], [[40, 41]], [[10, 11]], [[20, 21]]])
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_gpu_finish_promotes_shared_int32_counts_without_clearing_them():
    counts = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    summary = torch.tensor([10, 20], dtype=torch.int64, device="cuda")
    finish_expert_load_iteration[(1,)](
        counts,
        summary,
        2,
        256,
        CLEAR_COUNTS=False,
        WRITE_SUMMARY=True,
    )
    torch.testing.assert_close(summary.cpu(), torch.tensor([3, 4]))
    torch.testing.assert_close(counts.cpu(), torch.tensor([3, 4], dtype=torch.int32))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("num_valid", [0, 1, 4, 5])
@pytest.mark.parametrize("span", [(0, 5, 0), (1, 4, 0), (0, 3, 3), (0, 0, 0)])
@pytest.mark.parametrize("num_experts", [3, 32, 64, 96, 256])
def test_gpu_histogram_masks_padding_invalid_and_unowned_tokens(
    num_valid, span, num_experts
):
    from vllm.triton_utils import triton

    ids = torch.tensor(
        [[0, 1], [1, -1], [num_experts - 1, 2**32], [1, 0], [2, 2]], device="cuda"
    )
    counts = torch.zeros(num_experts, dtype=torch.int32, device="cuda")
    valid = torch.tensor(num_valid, dtype=torch.int32, device="cuda")
    start, end, offset = span
    _record_expert_load[(1,)](
        ids,
        counts,
        valid,
        None,
        5,
        2,
        2,
        1,
        start,
        end,
        offset,
        num_experts,
        triton.next_power_of_2(num_experts),
        HAS_MAP=False,
        BLOCK_SIZE=256,
    )
    expected = torch.zeros(num_experts, dtype=torch.int32)
    for token, row in enumerate(ids.cpu().tolist()):
        if start <= token < end and token - start + offset < num_valid:
            for expert in row:
                if 0 <= expert < num_experts:
                    expected[expert] += 1
    torch.testing.assert_close(counts.cpu(), expected)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_gpu_histogram_maps_logical_ids_to_physical_slots():
    from vllm.triton_utils import triton

    ids = torch.tensor([[0, 1], [2, 1]], device="cuda", dtype=torch.int32)
    global_to_physical = torch.tensor([2, 0, 1], device="cuda", dtype=torch.int32)
    counts = torch.zeros(3, dtype=torch.int64, device="cuda")
    valid = torch.tensor(2, dtype=torch.int32, device="cuda")
    _record_expert_load[(1,)](
        ids,
        counts,
        valid,
        global_to_physical,
        2,
        2,
        2,
        1,
        0,
        2,
        0,
        3,
        triton.next_power_of_2(3),
        HAS_MAP=True,
        NUM_LOGICAL_EXPERTS=3,
        BLOCK_SIZE=256,
    )
    torch.testing.assert_close(counts.cpu(), torch.tensor([2, 1, 1]))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_eager_expert_load_record_skips_ineligible_kernel_launch(monkeypatch):
    class RecordingKernel:
        def __getitem__(self, _grid):
            def launch(_ids, counts, *_args, **_kwargs):
                counts.add_(1)

            return launch

    counts = torch.zeros(4, dtype=torch.int32, device="cuda")
    valid = torch.ones((), dtype=torch.int32, device="cuda")
    layer = ExpertLoadLayer(counts, valid, 0, 0, 1, False)
    layer.recording_enabled = False
    monkeypatch.setattr(expert_load_module, "_record_expert_load", RecordingKernel())
    ids = torch.zeros((1, 1), dtype=torch.int32, device="cuda")

    layer.record(ids)
    torch.testing.assert_close(counts, torch.zeros_like(counts))

    layer.recording_enabled = True
    layer.record(ids)
    torch.testing.assert_close(
        counts, torch.tensor([1, 1, 1, 1], dtype=torch.int32, device="cuda")
    )


def test_expert_load_counter_warmup_uses_routed_ids(monkeypatch):
    class RecordingKernel:
        def __init__(self):
            self.calls = []

        def __getitem__(self, _grid):
            def launch(ids, *_args, **kwargs):
                self.calls.append((ids, kwargs["record_enabled"]))

            return launch

    kernel = RecordingKernel()
    monkeypatch.setattr(expert_load_module, "_record_expert_load", kernel)
    counts = torch.zeros(8, dtype=torch.int64)
    valid_tokens = torch.zeros((), dtype=torch.int32)
    enabled = torch.tensor(False)
    layer = ExpertLoadLayer(
        counts,
        valid_tokens,
        0,
        0,
        1,
        False,
        record_enabled=enabled,
        recording_enabled=False,
    )
    ids = torch.zeros((4, 7), dtype=torch.int32)[:, :5]

    layer.record(ids)
    assert not kernel.calls
    layer.warmup()

    assert len(kernel.calls) == 1
    warmup_ids, record_enabled = kernel.calls[0]
    assert warmup_ids is ids
    assert warmup_ids.shape == (4, 5)
    assert warmup_ids.stride() == (7, 1)
    assert record_enabled is enabled
    assert not record_enabled.item()
    assert layer.warmup_sample is None
    layer.record(ids)
    assert len(kernel.calls) == 1


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_gpu_graph_replay_reads_live_valid_count_and_exports(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        trace_output_dir=str(tmp_path),
        log_interval=2,
        window_size=2,
    )
    stats = _make_shared_trace_stats(
        config,
        [4],
        64,
        {"dp_rank": 0, "tp_rank": 0},
        torch.device("cuda"),
    )
    ids = torch.tensor([[0, 1], [1, 2], [2, 2], [0, 0]], device="cuda")

    layer = ExpertLoadLayer(stats.counts[0], stats.num_valid_tokens, 0, 0, 1, False)
    layer.recording_enabled = False
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer.record(ids)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        layer.record(ids)
    # Capture and warmup had num_valid=0 and must not contribute.
    for valid in (1, 3, 2, 4):
        stats.begin(valid)
        graph.replay()
        stats.end()
    stats.close()
    assert stats.reporter.path is not None
    records = [
        json.loads(line) for line in stats.reporter.path.read_text().splitlines()
    ]
    traces = [r for r in records if "iteration" in r]
    expected = [
        [1, 1, 0] + [0] * 61,
        [1, 2, 3] + [0] * 61,
        [1, 2, 1] + [0] * 61,
        [3, 2, 3] + [0] * 61,
    ]
    assert len(traces) == len(expected) * 64
    assert [
        [
            next(
                row["count"]
                for row in traces
                if row["iteration"] == step and row["physical_slot"] == slot
            )
            for slot in range(64)
        ]
        for step in range(1, len(expected) + 1)
    ] == expected
    summary = [r for r in records if r["event"] == "vllm.expert_load"]
    assert [r["counts"] for r in summary] == [
        [1, 2, 3] + [0] * 61,
        [3, 2, 3] + [0] * 61,
    ]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("record_eplb", [False, True])
def test_gpu_eplb_fusion_preserves_mapping_and_sampling(record_eplb):
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        eplb_map_to_physical_and_record,
    )

    ids = torch.tensor([[0, 1], [2, 1], [-1, 99]], device="cuda", dtype=torch.int32)
    num_experts = 64
    mapping = (
        torch.arange(num_experts, device="cuda", dtype=torch.int32)
        .repeat(2, 1)
        .T.contiguous()
    )
    mapping[:3] = torch.tensor([[2, 3], [0, 0], [1, 1]], device="cuda")
    original_mapping = mapping.clone()
    replicas = torch.ones(num_experts, device="cuda", dtype=torch.int32)
    replicas[0] = 2
    valid = torch.tensor(2, device="cuda", dtype=torch.int32)
    flag = torch.tensor(record_eplb, device="cuda")
    physical = torch.zeros(num_experts, device="cuda", dtype=torch.int32)
    expected_load = torch.zeros_like(physical)
    expected_flag = torch.tensor(True, device="cuda")
    expected = eplb_map_to_physical_and_record(
        ids, expected_load, mapping, replicas, expected_flag, valid
    )
    actual = eplb_map_to_physical_and_record(
        ids, physical, mapping, replicas, flag, valid
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        physical, expected_load if record_eplb else torch.zeros_like(expected_load)
    )
    torch.testing.assert_close(mapping, original_mapping)
