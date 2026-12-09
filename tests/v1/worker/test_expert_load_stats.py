# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import json
import threading
import weakref
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.config import EPLBConfig, ParallelConfig, VllmConfig
from vllm.config.expert_load import (
    ExpertLoadStatsConfig,
    explicit_stats_ep_size_error,
    resolve_expert_load_stats_mode,
)
from vllm.distributed import expert_load as expert_load_module
from vllm.distributed.expert_load import (
    ExpertLoadLayer,
    ExpertLoadState,
    _record_expert_load,
    copy_expert_load_trace_window,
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
    _advance_trace_window,
    _balancedness_range,
    _can_flush_trace_window_locally,
    _coalesce_trace_drop_details,
    _copy_trace_rows,
    _destination_rank_counts,
    _ExpertLoadReportPlan,
    _make_report_plan,
    _reduce_to_ep_leader,
    _requires_sample,
    _resolved_static_physical_to_global,
    _static_slot_ownership,
    _trace_drop_details,
    _trace_flush_steps,
    _trace_history_row,
    _trace_history_rows,
    _trace_rows_for_steps,
    _trace_window_steps,
    _validate_eplb_trace_layout,
)
from vllm.v1.worker.gpu.eplb_utils import EPLBController


def _make_shared_trace_stats(
    config: ExpertLoadStatsConfig,
    layers: list[int],
    num_experts: int,
    ranks: dict[str, int],
    device: torch.device,
    model_role: str = "target",
) -> ExpertLoadStats:
    owner = ExpertLoadState(
        device,
        history_size=config.window_size + 1,
        trace_window_size=config.window_size,
    )
    model_state = owner.add_model(len(layers), num_experts)
    return ExpertLoadStats(
        config,
        layers,
        num_experts,
        ranks,
        device,
        expert_counts=[num_experts] * len(layers),
        shared_load_buffer=model_state.current,
        shared_trace_history=model_state.history,
        load_state=owner,
        model_role=model_role,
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


@pytest.mark.parametrize(
    "ep_size,expected",
    [(1, "Expert-load stats require EP size greater than one; got 1."), (2, None)],
)
def test_explicit_stats_require_multi_rank_ep_after_resize(ep_size, expected):
    assert (
        explicit_stats_ep_size_error(ExpertLoadStatsConfig(enabled=True), ep_size)
        == expected
    )


def test_dense_legacy_mode_skips_registration_vote(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_expert_parallel=False)
    )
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
            enabled=True,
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
    assert first.history is not None and second.history is not None
    torch.testing.assert_close(
        first.history[0], torch.full((2, 3), 5, dtype=torch.int32)
    )
    torch.testing.assert_close(
        second.history[0], torch.full((1, 2), 7, dtype=torch.int32)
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
    assert not owner.policy_eligibility.any()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("optional", [False, True])
def test_fault_tolerance_reporting_exits_before_registration(legacy, optional):
    parallel = ParallelConfig(
        enable_fault_tolerance=True,
        enable_expert_parallel=True,
        eplb_config=EPLBConfig(log_balancedness=legacy),
    )
    config = VllmConfig(
        expert_load_stats_config=(
            None if legacy else ExpertLoadStatsConfig(enabled=True)
        ),
        parallel_config=parallel,
    )
    model = torch.nn.Module()

    if not legacy:
        with pytest.raises(ValueError, match="not supported with fault tolerance"):
            if optional:
                ExpertLoadStats.create_optional(
                    config,
                    model,
                    torch.device("cpu"),
                    attempted=True,
                    enabled=True,
                    model_role="target",
                )
            else:
                ExpertLoadStats.create(config, model, torch.device("cpu"))
    elif optional:
        assert (
            ExpertLoadStats.create_optional(
                config,
                model,
                torch.device("cpu"),
                attempted=True,
                enabled=True,
                model_role="target",
            )
            is None
        )
    else:
        assert ExpertLoadStats.create(config, model, torch.device("cpu")) is None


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


def test_policy_history_survives_trace_only_steps_until_replaced():
    owner = ExpertLoadState(
        torch.device("cpu"),
        history_size=4,
        policy_window_size=2,
        trace_window_size=2,
    )
    model_state = owner.add_model(num_layers=1, active_width=1)
    assert owner.policy_eligibility is not None
    assert model_state.history is not None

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
    assert sorted(model_state.history[policy_rows, 0, 0].tolist()) == [1, 4]

    owner.advance_step()
    model_state.current.fill_(5)
    owner.commit_step(policy_record=True, trace_record=True, clear_current=True)
    policy_rows = owner.policy_eligibility.nonzero().flatten().tolist()
    assert len(policy_rows) == 2
    assert sorted(model_state.history[policy_rows, 0, 0].tolist()) == [4, 5]


def test_zero_token_step_keeps_zero_trace_out_of_policy_window():
    device = torch.device("cpu")
    parallel_config = ParallelConfig(
        enable_expert_parallel=True,
        enable_eplb=True,
        tensor_parallel_size=2,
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
        controller.state.commit_load_step(policy_record=True, stats_trace=False)

    model_state.current.zero_()
    assert controller._should_record_policy_sample(
        skip_eplb=False, skip_policy_recording=False
    )
    assert not controller._should_record_policy_sample(
        skip_eplb=False, skip_policy_recording=True
    )
    row = controller.state.commit_load_step(policy_record=False, stats_trace=True)

    assert row == 2
    assert controller.state.expert_load_state.policy_eligibility is not None
    policy_rows = (
        controller.state.expert_load_state.policy_eligibility.nonzero()
        .flatten()
        .tolist()
    )
    assert policy_rows == [0, 1]
    assert model_state.history is not None
    assert not model_state.history[row].any()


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


def test_legacy_ft_mode_keeps_policy_recording_enabled():
    parallel_config = ParallelConfig(
        enable_fault_tolerance=True,
        eplb_config=EPLBConfig(log_balancedness=True),
    )
    controller = EPLBController(parallel_config, torch.device("cpu"))

    assert controller.legacy_policy_recording
    assert not controller.legacy_stats
    assert not controller.stats_enabled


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

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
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


def test_disabled_stats_do_not_construct_tracker(monkeypatch):
    config = SimpleNamespace(expert_load_stats_config=ExpertLoadStatsConfig())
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
    assert reporter.written_maps == {(0, 0), (1, 0)}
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_writer_backpressure_exports_drops_by_generation_and_window(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=2,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    stats = ExpertLoadStats(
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


def test_writer_backpressure_accounts_coalesced_summary_intervals(
    monkeypatch, caplog_vllm
):
    stats = ExpertLoadStats(
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cuda"),
    )
    stats.active = True
    writer_started = threading.Event()
    release_writer = threading.Event()
    original_write = stats.reporter.write
    first_write = True

    def slow_write(records, destination_rank_counts=None):
        nonlocal first_write
        if first_write:
            first_write = False
            writer_started.set()
            assert release_writer.wait(timeout=30)
        original_write(records, destination_rank_counts)

    monkeypatch.setattr(stats.reporter, "write", slow_write)
    try:
        for step in range(1, 5):
            stats.begin_step(1)
            stats.counts.fill_(1)
            stats.finish_step()
            if step == 1:
                assert writer_started.wait(timeout=30)
    finally:
        release_writer.set()
        stats.close()

    assert (
        "Expert balancedness [target:unknown] step=4 "
        "min/mean/max=1.0000/1.0000/1.0000" in caplog_vllm.text
    )
    assert "1 coalesced summary intervals" in caplog_vllm.text


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_full_export_budget_preserves_coalesced_summary_drop_accounting(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    config = ExpertLoadStatsConfig(
        enabled=True, log_interval=1, window_size=2, trace_output_dir="unused"
    )
    stats = ExpertLoadStats(
        config,
        [0],
        2,
        {"dp_rank": 0},
        torch.device("cuda"),
    )
    stats.pending_summary.fill_(5)
    stats.pending_summary_step = 1
    stats.pending_summary_dropped = 7
    stats.pending_summary_intervals = 2
    stats.pending_summary_dropped_details = [
        {
            "layer": 0,
            "map_generation": 7,
            "sample_window": {"step_begin": 0, "step_end": 0},
            "dropped_iterations": 3,
            "reason": "writer_backpressure",
        }
    ]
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
        lambda records, destination_rank_counts=None: written_records.extend(records),
    )

    stats._queue_report(2, plan, [[0], [1]], [0], {(0, 0): (0, 1)})

    assert stats.pending_summary_step == 2
    torch.testing.assert_close(
        stats.pending_summary, torch.full((1, 2), 9, device="cuda")
    )
    assert stats.pending_summary_dropped == 7
    assert stats.pending_summary_intervals == 3
    details = stats.pending_summary_dropped_details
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
    stats = ExpertLoadStats(config, [0], 2, {"dp_rank": 0}, torch.device("cuda"))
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
        lambda records, destination_rank_counts=None: written_records.extend(records),
    )

    try:
        for step in range(1, 4):
            stats.begin_step(1)
            stats.counts.fill_(step)
            stats.finish_step()
            if step == 1:
                assert stats.pending_summary_step == 1
            elif step == 2:
                assert stats.pending_summary_step is None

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
        assert stats.pending_summary_step is None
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
    stats = ExpertLoadStats(config, [0], 2, {"dp_rank": 0}, torch.device("cuda"))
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
        lambda records, destination_rank_counts=None: written_records.extend(records),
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
    stats = ExpertLoadStats(config, [0], 2, {"dp_rank": 0}, torch.device("cuda"))
    stats.pending_summary.copy_(torch.tensor([[5, 6]], device="cuda"))
    stats.pending_summary_step = 1
    stats.pending_summary_generations = [0]
    stats.pending_summary_maps = {(0, 0): (0, 1)}
    payload = torch.zeros((3, 1, 2), dtype=torch.int64, device="cuda")
    payload[1].fill_(4)
    payload[2].fill_(7)
    written_records = []
    monkeypatch.setattr(
        stats.reporter,
        "write",
        lambda records, destination_rank_counts=None: written_records.extend(records),
    )

    try:
        stats._queue_report(
            3,
            _ExpertLoadReportPlan(False, (2, 3), False),
            [[1], [1]],
            [1],
            {(0, 1): (1, 0)},
            payload=payload,
            already_reduced=True,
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
        assert stats.pending_summary_step is None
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
def test_topology_close_does_not_wait_for_blocked_writer(monkeypatch):
    stats = ExpertLoadStats(
        ExpertLoadStatsConfig(enabled=True, log_interval=1),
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

    def slow_write(records, destination_rank_counts=None):
        writer_started.set()
        assert release_writer.wait(timeout=30)
        original_write(records, destination_rank_counts)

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
def test_writer_work_is_bounded_across_tracker_generations(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    writer_started = threading.Event()
    release_writer = threading.Event()
    stats_by_generation = []

    def blocked_write(records, destination_rank_counts=None):
        writer_started.set()
        assert release_writer.wait(timeout=30)

    try:
        for generation in range(stats_module._EXPORT_WORK_LIMIT + 3):
            stats = ExpertLoadStats(
                ExpertLoadStatsConfig(enabled=True, log_interval=1),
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
def test_trace_flush_does_not_wait_for_blocked_writer(monkeypatch, tmp_path):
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

    def slow_write(records, destination_rank_counts=None):
        nonlocal write_count
        write_count += 1
        if write_count == 1:
            writer_started.set()
            assert release_writer.wait(timeout=30)
        original_write(records, destination_rank_counts)

    monkeypatch.setattr(stats.reporter, "write", slow_write)
    for step in range(1, 8):
        stats_group.begin_step(1)
        stats.counts.fill_(step)
        stats_group.finish_step()
        if step == 3:
            assert writer_started.wait(timeout=30)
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
    assert "Expert balancedness [target:unknown] step=1" in caplog_vllm.text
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
    reporter.write(records, np.ones((4, 2), dtype=np.int64))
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


@pytest.mark.parametrize(
    "active,num_tokens,record",
    [
        (False, 3, False),
        (True, 0, False),
        (True, 3, True),
    ],
)
def test_record_context_excludes_inactive_and_zero_token_calls(
    active, num_tokens, record
):
    stats: Any = object.__new__(ExpertLoadStats)
    stats.active = active
    stats.recording_enabled = False
    stats.record_enabled = torch.tensor(False)
    stats.record_layers = []
    stats.shared_load_buffer = None
    stats.begin, stats.end = Mock(), Mock()
    execute = Mock(return_value="output")
    with stats.record(num_tokens):
        assert execute() == "output"
    assert stats.begin.call_count == stats.end.call_count == int(record)


def test_failed_forward_disarms_recording():
    stats: Any = object.__new__(ExpertLoadStats)
    stats.active = True
    stats.recording_enabled = False
    stats.record_enabled = torch.tensor(False)
    stats.record_layers = []
    stats.begin, stats.end = Mock(), Mock()
    stats.num_valid_tokens = torch.tensor(3)
    stats.counts = torch.ones((2, 3))
    with pytest.raises(RuntimeError, match="failed"), stats.record(3):
        raise RuntimeError("failed")
    assert stats.num_valid_tokens.item() == 0
    assert torch.count_nonzero(stats.counts) == 0
    stats.end.assert_not_called()


def test_activation_discards_warmup_counts_and_summary(monkeypatch):
    from vllm.v1.worker import expert_load_stats as stats_module

    stats: Any = object.__new__(ExpertLoadStats)
    stats.config = ExpertLoadStatsConfig(enabled=True)
    stats.counts = torch.ones((1, 64), dtype=torch.int64)
    stats.summary = torch.full_like(stats.counts, 9)
    stats.num_valid_tokens = torch.tensor(4)
    stats.trace_history = None
    stats.shared_load_buffer = None
    stats.load_state = None
    finish = Mock()
    monkeypatch.setattr(stats_module, "finish_expert_load_iteration", {(1,): finish})
    stats.warmup()
    assert [call.kwargs["LATEST"] for call in finish.call_args_list] == [False, True]
    assert not stats.counts.any() and not stats.summary.any()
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
    counts = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    history = torch.zeros((8, 2, 8), dtype=torch.int32, device="cuda")
    stats = ExpertLoadStats(
        config,
        [0, 1],
        8,
        {"ep_rank": 0},
        torch.device("cuda"),
        shared_load_buffer=counts,
        shared_trace_history=history,
    )

    assert stats.counts.data_ptr() == counts.data_ptr()
    assert stats.trace_history is history
    stats.close()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_warmup_copies_active_width_trace_history_into_capacity_buffer(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        log_interval=4,
        window_size=2,
        trace_output_dir=str(tmp_path),
    )
    history = torch.tensor([[[1, 2]], [[3, 4]]], dtype=torch.int32, device="cuda")
    stats = ExpertLoadStats(
        config,
        [0],
        4,
        {"ep_rank": 0},
        torch.device("cuda"),
        shared_trace_history=history,
    )

    stats.warmup()
    torch.accelerator.synchronize()

    torch.testing.assert_close(
        stats.slots[0].device[1],
        torch.tensor([[1, 2, 0, 0]], dtype=torch.int64, device="cuda"),
    )
    stats.close()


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
        shared_trace_history=model_state.history,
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


def test_shared_eplb_history_rows_follow_its_ring_index():
    assert _trace_history_rows(3, 10, [8, 9, 10], 8) == [1, 2, 3]
    assert _trace_history_rows(0, 10, [8, 9, 10], 8) == [6, 7, 0]
    assert _trace_rows_for_steps({7: 4, 8: 5, 10: 6}, [7, 8, 9, 10]) == [
        4,
        5,
        None,
        6,
    ]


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
        step_end=4,
        plan=None,
        trace_generations=[],
        summary_generations=[],
        maps={},
    )
    target_group = SimpleNamespace(device_group=object())
    draft_group = SimpleNamespace(device_group=object())
    trackers = [
        SimpleNamespace(
            report_snapshot=torch.tensor([[[1, 2]], [[6, 7]]]),
            pending_report=report,
            ep_group=target_group,
            device=torch.device("cpu"),
            finish_step=Mock(),
            _queue_report=Mock(),
        ),
        SimpleNamespace(
            report_snapshot=torch.tensor(
                [[[3, 4, 5], [8, 9, 10]], [[0, 1, 2], [3, 4, 5]]]
            ),
            pending_report=report,
            ep_group=target_group,
            device=torch.device("cpu"),
            finish_step=Mock(),
            _queue_report=Mock(),
        ),
        SimpleNamespace(
            report_snapshot=torch.tensor([[[11, 12]], [[13, 14]]]),
            pending_report=report,
            ep_group=draft_group,
            device=torch.device("cpu"),
            finish_step=Mock(),
            _queue_report=Mock(),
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
        reduce.call_args.args[0],
        trackers[2].report_snapshot,
    )
    torch.testing.assert_close(
        reduce.call_args_list[0].args[0],
        torch.tensor(
            [
                [[1, 2, 0], [3, 4, 5], [8, 9, 10]],
                [[6, 7, 0], [0, 1, 2], [3, 4, 5]],
            ]
        ),
    )
    assert all(
        tracker._queue_report.call_args.kwargs["already_reduced"]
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
        stats.begin_step(1)
        dummy_stats.begin_step(0, is_dummy=True)
        if stats.recording_enabled:
            stats.counts.copy_(
                torch.tensor([[0, 3, 0, 0]], dtype=torch.int64, device="cuda")
            )
        stats.finish_step()
        dummy_stats.finish_step()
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
        stats.begin_step(1)
        if stats.recording_enabled:
            stats.counts.copy_(
                torch.tensor([[1, 2, 0, 0]], dtype=torch.int64, device="cuda")
            )
        stats.finish_step()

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
def test_gpu_trace_window_copy_restores_chronological_order():

    history = torch.tensor(
        [[[10, 11]], [[20, 21]], [[30, 31]], [[40, 41]]],
        dtype=torch.int64,
        device="cuda",
    )
    output = torch.empty((4, 1, 2), dtype=torch.int64, device="cuda")
    copy_expert_load_trace_window[(1,)](history, output, 4, 2, 2, 4, 256)
    torch.testing.assert_close(
        output.cpu(), torch.tensor([[[30, 31]], [[40, 41]], [[10, 11]], [[20, 21]]])
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_gpu_finish_promotes_shared_int32_counts_without_clearing_them():
    counts = torch.tensor([3, 4], dtype=torch.int32, device="cuda")
    summary = torch.tensor([10, 20], dtype=torch.int64, device="cuda")
    trace = torch.zeros_like(summary)
    finish_expert_load_iteration[(1,)](
        counts,
        summary,
        trace,
        2,
        True,
        256,
        LATEST=True,
        CLEAR_COUNTS=False,
    )
    torch.testing.assert_close(summary.cpu(), torch.tensor([3, 4]))
    torch.testing.assert_close(trace.cpu(), torch.tensor([3, 4]))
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_gpu_graph_replay_reads_live_valid_count_and_exports(tmp_path):
    config = ExpertLoadStatsConfig(
        enabled=True,
        trace_output_dir=str(tmp_path),
        log_interval=2,
        window_size=2,
    )
    stats = ExpertLoadStats(
        config, [4], 64, {"dp_rank": 0, "tp_rank": 0}, torch.device("cuda")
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
    reference = torch.zeros_like(physical)
    logical = torch.zeros(num_experts, device="cuda", dtype=torch.int64)
    layer = ExpertLoadLayer(logical, valid, 0, 0, 1, False)
    expected = eplb_map_to_physical_and_record(
        ids, reference, mapping, replicas, flag, valid
    )
    actual = eplb_map_to_physical_and_record(
        ids, physical, mapping, replicas, flag, valid, layer
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(physical, reference)
    torch.testing.assert_close(logical.cpu(), torch.tensor([2, 1, 1] + [0] * 61))
    torch.testing.assert_close(mapping, original_mapping)
