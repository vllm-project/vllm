# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc
import weakref
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.config.parallel as parallel_config_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.config.expert_load import ExpertLoadStatsConfig
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb.eplb_state import (
    EplbLayerState,
    EplbModelState,
    EplbState,
    _eplb_policy_load_window,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import (
    AbstractEplbPolicy,
    EplbStats,
    PhasedEplbStats,
)
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    TransferMetadata,
)
from vllm.distributed.expert_load import ExpertLoadState
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.expert_load_stats import ExpertLoadStatsMetadata
from vllm.v1.worker.gpu.eplb_utils import EPLBController, draft_model_supports_eplb


@pytest.mark.parametrize(
    (
        "method",
        "model_type",
        "is_rocm",
        "has_moe",
        "draft_enable_eplb",
        "expected",
    ),
    [
        ("dspark", "deepseek_v4", False, True, True, True),
        ("dspark", "deepseek_v41", False, True, True, True),
        ("dspark", "deepseek_v41", True, True, True, True),
        ("dspark", "deepseek_v41", False, False, True, False),
        ("dspark", "deepseek_v41", False, True, False, False),
        ("eagle3", "deepseek_v41", False, True, False, False),
        ("eagle3", "deepseek_v41", False, True, True, True),
        # A standalone draft model is built without EPLB.
        ("draft_model", "deepseek_v41", False, True, True, False),
    ],
)
def test_draft_model_supports_eplb(
    monkeypatch, method, model_type, is_rocm, has_moe, draft_enable_eplb, expected
):
    speculative_config = fake_speculative_config(
        method=method,
        draft_enable_eplb=draft_enable_eplb,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type=model_type), is_moe=has_moe
        ),
    )
    monkeypatch.setattr(current_platform, "is_rocm", lambda: is_rocm)

    assert (
        draft_model_supports_eplb(
            speculative_config,
            object() if has_moe else None,
        )
        is expected
    )


def _make_model_state(
    phy2log: torch.Tensor,
    log2phy: torch.Tensor,
    logcnt: torch.Tensor,
    phy2log_storage: torch.Tensor | None = None,
    model: Any | None = None,
    map_metadata_owner: ExpertLoadStatsMetadata | None = None,
    model_key: str = "map-test",
    ep_size: int = 1,
) -> EplbModelState:
    """Build a real EplbModelState for map-only tests."""
    load_owner = ExpertLoadState(phy2log.device, 1)
    load_state = load_owner.add_model(
        phy2log.shape[0],
        phy2log.shape[1],
        phy2log_storage.shape[1] if phy2log_storage is not None else None,
    )
    map_commit_callback = None
    if map_metadata_owner is not None:
        map_metadata_owner.register_model(
            model_key,
            phy2log,
            ep_size,
            phy2log.shape[1] // ep_size,
            phy2log.shape[0],
            phy2log.shape[1],
        )

        def map_commit_callback(layer, mapping):
            map_metadata_owner.publish_placement(model_key, layer, mapping)

    return EplbModelState(
        physical_to_logical_map=phy2log,
        physical_to_logical_map_buffer=phy2log
        if phy2log_storage is None
        else phy2log_storage,
        logical_to_physical_map=log2phy,
        logical_replica_count=logcnt,
        expert_load_state=load_state,
        map_commit_callback=map_commit_callback,
        last_expert_load=logcnt,
        model_name="map-test",
        model=model or torch.nn.Module(),
        expert_buffer=[],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=MagicMock(),
    )


def test_shared_load_storage_preserves_active_width_allocation_size():
    num_layers, num_physical_experts, window_size = 3, 7, 11
    owner = ExpertLoadState(
        torch.device("cpu"), window_size, trace_window_size=window_size
    )
    model_state = owner.add_model(num_layers, num_physical_experts)
    storage = model_state.storage
    history_storage = model_state.history_storage
    load_pass = model_state.current_buffer
    load_window = model_state.history_buffer
    assert load_window is not None
    assert history_storage is not None

    assert storage is not None
    assert storage.dtype == torch.int32
    assert storage.numel() == (num_layers * num_physical_experts * (window_size + 1))
    assert history_storage.numel() == window_size * num_layers * num_physical_experts
    assert load_pass.shape == (num_layers, num_physical_experts)
    assert load_window.shape == (window_size, num_layers, num_physical_experts)
    assert load_pass.untyped_storage().data_ptr() == storage.data_ptr()
    assert load_window.untyped_storage().data_ptr() == storage.data_ptr()


def test_shared_history_covers_policy_and_trace_windows():
    no_trace_metadata = ExpertLoadStatsMetadata(snapshot_capacity=0)
    trace_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    no_trace_state = EplbState(
        ParallelConfig(), torch.device("cpu"), stats_metadata_owner=no_trace_metadata
    )
    state = EplbState(
        ParallelConfig(),
        torch.device("cpu"),
        trace_window_size=6,
        stats_metadata_owner=trace_metadata,
    )

    assert no_trace_state.expert_load_state.policy_eligibility is None
    assert no_trace_state.stats_metadata_owner is no_trace_metadata
    assert no_trace_state.stats_metadata_owner.snapshot_capacity == 0
    assert state.expert_load_state.history_size == state.expert_load_window_size + 6
    assert state.stats_metadata_owner.snapshot_capacity == 3
    assert state.expert_load_state.policy_eligibility is not None
    assert state.expert_load_state.policy_eligibility.numel() == (
        state.expert_load_state.history_size
    )


def test_eplb_policy_window_excludes_stats_only_samples():
    history = torch.tensor([[[1, 0]], [[2, 3]], [[4, 0]]], dtype=torch.int32)
    policy_eligibility = torch.tensor([True, False, True])

    torch.testing.assert_close(
        _eplb_policy_load_window(history, policy_eligibility),
        torch.tensor([[[1, 0]], [[0, 0]], [[4, 0]]], dtype=torch.int32),
    )


def test_elastic_eplb_history_uses_active_width_storage():
    num_layers, num_physical_experts, capacity, window_size = 3, 7, 31, 11
    owner = ExpertLoadState(
        torch.device("cpu"), window_size, trace_window_size=window_size
    )
    model_state = owner.add_model(num_layers, num_physical_experts, capacity)
    storage = model_state.storage
    history_storage = model_state.history_storage
    load_pass = model_state.current_buffer
    load_window = model_state.history_buffer
    assert load_window is not None
    assert history_storage is not None

    assert storage is not None
    assert load_pass.shape == (num_layers, capacity)
    assert load_window.shape == (window_size, num_layers, num_physical_experts)
    assert storage.numel() == num_layers * capacity
    assert history_storage.numel() == window_size * num_layers * num_physical_experts
    assert load_pass.untyped_storage().data_ptr() == storage.data_ptr()
    assert load_window.untyped_storage().data_ptr() == history_storage.data_ptr()
    assert history_storage.untyped_storage().data_ptr() != storage.data_ptr()


def test_elastic_eplb_releases_full_capacity_history_after_shrink(monkeypatch):
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        enable_elastic_ep=True,
        elastic_ep_max_dp_size=1,
        eplb_config=EPLBConfig(
            window_size=2,
            step_interval=8,
            use_async=False,
            communicator="torch_gloo",
        ),
    )
    stats_config = ExpertLoadStatsConfig(
        enabled=True, window_size=2, trace_output_dir="unused"
    )
    owner = ExpertLoadState(
        torch.device("cpu"), 4, policy_window_size=2, trace_window_size=2
    )
    controller, model_config = _make_registered_test_controller(
        monkeypatch, parallel_config, stats_config, owner
    )
    assert controller.state is not None
    model_state = controller.state.model_states[hash_config_cached(model_config)]
    load_state = model_state.expert_load_state
    assert load_state is not None
    assert load_state.history_storage is not None
    history_storage_ref = weakref.ref(load_state.history_storage)
    pass_storage = load_state.storage
    assert pass_storage.numel() == 4
    assert load_state.history_storage.data_ptr() != pass_storage.data_ptr()

    controller.state.reconfigure_physical_expert_slots(model_config, 2)
    gc.collect()

    assert history_storage_ref() is None
    assert load_state.storage is pass_storage
    assert load_state.history_buffer is not None
    assert load_state.history_buffer.shape == (4, 1, 2)
    assert load_state.history_buffer.data_ptr() != pass_storage.data_ptr()


def test_no_forward_trace_step_skips_counter_clear(monkeypatch):
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=2,
            step_interval=8,
            use_async=False,
            communicator="torch_gloo",
        ),
    )
    stats_config = ExpertLoadStatsConfig(
        enabled=True, log_interval=10, window_size=2, trace_output_dir="unused"
    )

    class ClearTrackingExpertLoadState(ExpertLoadState):
        def __init__(self):
            self.clear_count = 0
            super().__init__(
                torch.device("cpu"),
                4,
                policy_window_size=2,
                trace_window_size=2,
            )

        def clear_current(self) -> None:
            self.clear_count += 1
            super().clear_current()

    owner = ClearTrackingExpertLoadState()
    controller, model_config = _make_registered_test_controller(
        monkeypatch, parallel_config, stats_config, owner
    )
    assert controller.state is not None
    model_state = controller.state.model_states[hash_config_cached(model_config)]
    load_state = model_state.expert_load_state
    assert load_state is not None
    controller.set_stats_owner(True)
    controller.set_stats_recording(True)

    controller.prepare_load_step(
        is_dummy=False,
        is_profile=False,
        skip_eplb=False,
        skip_policy_recording=True,
        skip_counter_clear=True,
    )
    controller.finish_load_step()

    assert owner.clear_count == 0
    assert owner.history_step == 1
    assert load_state.history_buffer is not None
    assert not load_state.history_buffer[0].any()
    assert owner.policy_eligibility is not None
    assert not owner.policy_eligibility[0]


def test_elastic_eplb_reconfigure_preserves_policy_history(monkeypatch):
    num_layers, old_size, new_size, capacity = 2, 4, 6, 8
    policy_window_size, trace_window_size = 3, 2
    history_size = policy_window_size + trace_window_size
    owner = ExpertLoadState(
        torch.device("cpu"),
        history_size,
        policy_window_size=policy_window_size,
        trace_window_size=trace_window_size,
    )
    load_state = owner.add_model(num_layers, old_size, capacity)
    storage = load_state.storage
    load_pass_buffer = load_state.current_buffer
    load_window_buffer = load_state.history_buffer
    assert load_window_buffer is not None
    assert storage is not None
    for value in (1, 2, 3):
        owner.advance_step()
        load_state.current.fill_(value)
        owner.commit_step(policy_record=True, trace_record=False, clear_current=True)
    for value in (8, 9):
        owner.advance_step()
        load_state.current.fill_(value)
        owner.commit_step(policy_record=False, trace_record=True, clear_current=True)

    physical_to_logical_storage = torch.full(
        (num_layers, capacity), -1, dtype=torch.long
    )
    physical_to_logical_storage[:, :old_size] = torch.tensor(
        [[0, 1, 2, 3], [3, 2, 1, 0]]
    )
    model_state = _make_model_state(
        phy2log=physical_to_logical_storage[:, :old_size],
        phy2log_storage=physical_to_logical_storage,
        log2phy=torch.full((num_layers, 4, 2), -1, dtype=torch.long),
        logcnt=torch.zeros(num_layers, 4, dtype=torch.long),
        model=_EplbTestModel(old_size, 0),
    )
    model_state.expert_load_state = load_state
    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    model_config = _EplbTestModelConfig("elastic")
    model_key = hash_config_cached(model_config)
    map_metadata.register_model(
        model_key,
        [[0, 1, 2, 3], [3, 2, 1, 0]],
        ep_size=2,
        local_slots=2,
        num_layers=num_layers,
        num_physical_experts=old_size,
    )
    map_metadata_model = map_metadata.get_model(model_key)
    assert map_metadata_model is not None
    map_metadata_model.map_generations[:] = [2, 3]

    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        enable_elastic_ep=True,
        eplb_config=EPLBConfig(
            window_size=policy_window_size,
            step_interval=8,
            use_async=False,
            communicator="torch_gloo",
        ),
    )
    model_state.model.num_physical_experts = old_size
    state = EplbState(
        parallel_config,
        torch.device("cpu"),
        trace_window_size=trace_window_size,
        expert_load_state=owner,
        stats_metadata_owner=map_metadata,
    )
    state.expert_load_state.history_step = 2
    assert state.expert_load_state.history_size == history_size
    assert state.expert_load_state.policy_eligibility is not None
    state.model_states[hash_config_cached(model_config)] = model_state
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: _EplbTestGroup())

    state.reconfigure_physical_expert_slots(model_config, new_size)
    map_metadata_model = map_metadata.get_model(model_key)
    assert map_metadata_model is not None

    assert model_state.expert_load_state.current.shape == (num_layers, new_size)
    assert model_state.expert_load_state.history_buffer is not None
    assert model_state.expert_load_state.history_buffer.shape == (
        history_size,
        num_layers,
        new_size,
    )
    assert (
        model_state.expert_load_state.current.untyped_storage().data_ptr()
        == storage.data_ptr()
    )
    assert (
        model_state.expert_load_state.history_buffer.untyped_storage().data_ptr()
        == model_state.expert_load_state.history_storage.data_ptr()
    )
    assert not load_pass_buffer.any()
    assert not load_window_buffer.any()
    assert not model_state.expert_load_state.current.any()
    expected_history = torch.zeros(
        (history_size, num_layers, new_size), dtype=torch.int32
    )
    for row, value in enumerate((1, 2, 3)):
        expected_history[row, :, :old_size].fill_(value)
    torch.testing.assert_close(
        model_state.expert_load_state.history_buffer, expected_history
    )
    assert map_metadata_model.physical_slot_owners == (0, 0, 0, 1, 1, 1)
    assert map_metadata_model.map_generations == [0, 0]
    assert map_metadata_model.map_snapshots == [
        {0: (0, 1, 2, 3, -1, -1)},
        {0: (3, 2, 1, 0, -1, -1)},
    ]
    assert state.expert_load_state.history_step == 2
    assert state.expert_load_state.policy_eligibility.tolist() == [
        True,
        True,
        True,
        False,
        False,
    ]


def test_commit_eplb_maps_shape_change():
    """When the number of physical experts changes, resize the active map within its
    preallocated storage.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    # Build current state tensors
    storage = torch.full((num_layers, num_physical + 2), -1, dtype=torch.long)
    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    model_state = _make_model_state(
        phy2log=storage[:, :num_physical],
        phy2log_storage=storage,
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
        map_metadata_owner=map_metadata,
    )

    # The new map has two more physical experts. These new physical experts will
    # automatically map to the first two logical experts
    new_phy2log_larger = (
        (torch.arange(num_physical + 2, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
    )
    model_state._commit_eplb_maps(new_phy2log_larger)

    # Check that the number of physical experts has been updated and that the values
    # match
    assert model_state.physical_to_logical_map.shape[1] == num_physical + 2
    assert model_state.physical_to_logical_map.data_ptr() == storage.data_ptr()
    assert torch.equal(model_state.physical_to_logical_map, new_phy2log_larger)
    metadata = map_metadata.get_model("map-test")
    assert metadata is not None
    assert metadata.map_generations == [1, 1]
    assert metadata.map_snapshots is not None
    assert metadata.map_snapshots[0][0] == tuple([-1] * num_physical)
    assert metadata.map_snapshots[0][1] == tuple(new_phy2log_larger[0].tolist())


def test_commit_eplb_maps_for_layer_logical_padding():
    """Test that logical_to_physical_map is padded with -1 to fill the
    pre-allocated slots when the new map has fewer replicas than the max.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
        map_metadata_owner=map_metadata,
    )

    new_phy2log = (
        (torch.arange(num_physical, dtype=torch.long) % num_logical)
        .unsqueeze(0)
        .expand(num_layers, -1)
        .contiguous()
    )
    layer = 0
    model_state._commit_eplb_maps_for_layer(new_phy2log[layer], layer)

    assert torch.all(model_state.logical_to_physical_map[layer, :, 2] == -1)
    metadata = map_metadata.get_model("map-test")
    assert metadata is not None
    assert metadata.map_generations == [1, 0]
    assert metadata.map_snapshots is not None
    assert metadata.map_snapshots[0][1] == tuple(new_phy2log[layer].tolist())


def test_map_snapshots_keep_current_and_two_old_generations():
    num_layers, num_logical, num_physical = 1, 4, 6
    map_metadata = ExpertLoadStatsMetadata(snapshot_capacity=3)
    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full((num_layers, num_logical, 2), -1, dtype=torch.long),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
        map_metadata_owner=map_metadata,
    )

    for generation in range(1, 5):
        new_map = (torch.arange(num_physical, dtype=torch.long) + generation) % (
            num_logical
        )
        model_state._commit_eplb_maps_for_layer(new_map, 0)

    metadata = map_metadata.get_model("map-test")
    assert metadata is not None
    assert metadata.map_generations == [4]
    assert metadata.map_snapshots == [
        {
            2: tuple(((torch.arange(num_physical) + 2) % num_logical).tolist()),
            3: tuple(((torch.arange(num_physical) + 3) % num_logical).tolist()),
            4: tuple(((torch.arange(num_physical) + 4) % num_logical).tolist()),
        }
    ]


def test_commit_eplb_maps_for_layer_shape_assert():
    """Test that a mismatched number of physical experts triggers an assertion error."""
    num_layers, num_logical, num_physical = 2, 4, 6

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full((num_layers, num_logical, 2), -1, dtype=torch.long),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )
    bad_phy2log = torch.zeros(num_layers, num_physical + 1, dtype=torch.long)
    with pytest.raises(AssertionError):
        model_state._commit_eplb_maps_for_layer(bad_phy2log, layer=0)


def test_commit_eplb_maps():
    """Test that all values are copied correctly into model_state."""
    num_layers, num_logical, num_physical, max_replicas = 2, 3, 4, 2

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    model_state._commit_eplb_maps(new_phy2log)

    assert torch.equal(model_state.physical_to_logical_map, new_phy2log)
    assert torch.equal(model_state.logical_to_physical_map, new_log2phy)
    assert torch.equal(model_state.logical_replica_count, new_logcnt)


def test_commit_eplb_maps_for_layer():
    """Test that only the target layer is updated"""
    num_layers, num_logical, max_replicas = 2, 3, 2

    original_phy2log = torch.tensor([[9, 9, 9, 9], [8, 8, 8, 8]], dtype=torch.long)
    model_state = _make_model_state(
        phy2log=original_phy2log.clone(),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
    )

    new_phy2log = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=torch.long)
    new_log2phy = torch.tensor(
        [[[0, 3], [1, -1], [2, -1]], [[2, -1], [0, 3], [1, -1]]], dtype=torch.long
    )
    new_logcnt = torch.tensor([[2, 1, 1], [1, 2, 1]], dtype=torch.long)

    model_state._commit_eplb_maps_for_layer(new_phy2log[0], layer=0)

    # Layer 0 updated
    assert torch.equal(model_state.physical_to_logical_map[0], new_phy2log[0])
    assert torch.equal(model_state.logical_to_physical_map[0], new_log2phy[0])
    assert torch.equal(model_state.logical_replica_count[0], new_logcnt[0])

    # Layer 1 untouched
    assert torch.equal(model_state.physical_to_logical_map[1], original_phy2log[1])


def _make_eplb_state() -> EplbState:
    parallel_config = MagicMock()
    parallel_config.enable_eplb = True
    parallel_config.eplb_config = MagicMock(
        use_async=False,
        window_size=4,
        step_interval=8,
        num_redundant_experts=0,
        policy="default",
        communicator="torch_gloo",
    )
    parallel_config.enable_elastic_ep = False
    parallel_config.num_ubatches = 1
    return EplbState(parallel_config, torch.device("cpu"))


class _EplbTestModel:
    def __init__(self, num_experts: int, num_redundant: int):
        self.num_routed_experts = num_experts
        self.num_logical_experts = num_experts
        self.num_redundant_experts = num_redundant
        self.num_physical_experts = num_experts + num_redundant
        self.num_local_physical_experts = self.num_physical_experts // 2
        self.num_expert_groups = num_experts
        self.num_moe_layers = 1
        self.num_shared_experts = 0
        self.moe_layers = ()
        self.expert_weights = [[torch.zeros(self.num_local_physical_experts, 1)]]

    def set_eplb_state(
        self,
        expert_load_view: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
    ) -> None:
        pass

    def update_physical_experts_metadata(
        self, num_physical_experts: int, num_local_physical_experts: int
    ) -> None:
        pass


class _EplbTestModelConfig:
    def __init__(self, name: str):
        self.model = name

    def compile_factors(self) -> dict[str, object]:
        return {"model": self.model}


_EPLB_TEST_MODEL_CONFIGS = (
    _EplbTestModelConfig("target"),
    _EplbTestModelConfig("draft"),
)


class _TopologyEncodingPolicy(AbstractEplbPolicy):
    calls: list[tuple[int, int]] = []

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls.append((stats.num_replicas, stats.num_groups))
        assert old_global_expert_indices is not None
        return old_global_expert_indices


class _EplbTestGroup:
    def __init__(self):
        self.device_group = self
        self.world_size = 2

    @property
    def rank_in_group(self) -> int:
        return self.rank()

    def rank(self) -> int:
        return 1

    def size(self) -> int:
        return 2


class _EplbTestEvent:
    def ensure_unrecorded(self) -> None:
        pass

    def record(self, stream: torch.Stream | None = None) -> None:
        pass


def _make_registered_test_controller(
    monkeypatch,
    parallel_config: ParallelConfig,
    stats_config: ExpertLoadStatsConfig,
    owner: ExpertLoadState,
) -> tuple[EPLBController, _EplbTestModelConfig]:
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    controller = EPLBController(parallel_config, torch.device("cpu"), stats_config)
    controller.prepare_load(owner)
    model_config = _EplbTestModelConfig("test")
    assert controller.maybe_register_model(_EplbTestModel(4, 0), model_config)
    assert controller.has_registered_model(model_config)
    assert not controller.has_registered_model(_EPLB_TEST_MODEL_CONFIGS[1])
    return controller, model_config


@pytest.mark.parametrize("use_async", [False, True])
def test_rearrange_handles_heterogeneous_model_topologies(monkeypatch, use_async):
    """Rearrangement keeps each model's physical expert and group counts."""
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4,
            step_interval=8,
            use_async=use_async,
            communicator="torch_gloo",
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    monkeypatch.setattr(
        eplb_state_module,
        "rearrange_expert_weights_inplace",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    model_configs = _EPLB_TEST_MODEL_CONFIGS
    models = (
        _EplbTestModel(num_experts=4, num_redundant=2),
        _EplbTestModel(num_experts=6, num_redundant=2),
    )
    for model, model_config in zip(models, model_configs):
        state.add_model(model, model_config)
    _TopologyEncodingPolicy.calls.clear()
    state.policy = _TopologyEncodingPolicy()

    state.rearrange()

    target_state = state.model_states[hash_config_cached(model_configs[0])]
    draft_state = state.model_states[hash_config_cached(model_configs[1])]
    if use_async:
        assert target_state.eplb_stats is not None
        assert (
            target_state.eplb_stats.num_replicas,
            target_state.eplb_stats.num_groups,
        ) == (6, 4)
        assert draft_state.eplb_stats is not None
        assert (
            draft_state.eplb_stats.num_replicas,
            draft_state.eplb_stats.num_groups,
        ) == (8, 6)
        assert target_state.rebalanced and draft_state.rebalanced
    else:
        assert _TopologyEncodingPolicy.calls == [(6, 4), (8, 6)]


def test_allreduce_list_reduces_single_tensor_in_place(monkeypatch):
    state = _make_eplb_state()
    ep_group = SimpleNamespace(device_group=object())
    all_reduce = MagicMock()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: ep_group)
    monkeypatch.setattr(eplb_state_module, "all_reduce", all_reduce)
    tensor = torch.ones(2, 4, dtype=torch.int32)

    result = state._allreduce_list([tensor])

    assert result[0] is tensor
    all_reduce.assert_called_once_with(tensor, group=ep_group.device_group)


def _allreduce_heterogeneous_loads_worker(rank: int, init_method: str) -> None:
    world_size = 2
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        state = EplbState.__new__(EplbState)
        ep_group = SimpleNamespace(device_group=dist.group.WORLD)
        draft_local_load = torch.tensor(
            [[1, 1, 1, 1] if rank == 0 else [0, 0, 0, 99]], dtype=torch.int32
        )
        target_local_load = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1] if rank == 0 else [0, 0, 0, 0, 0, 99],
                [99, 1, 1, 1, 1, 1] if rank == 0 else [1, 0, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        with patch.object(eplb_state_module, "get_ep_group", return_value=ep_group):
            draft_load, target_load = state._allreduce_list(
                [draft_local_load, target_local_load]
            )

        expected_draft_load = torch.tensor([[1, 1, 1, 100]], dtype=torch.int32)
        expected_target_load = torch.tensor(
            [[1, 1, 1, 1, 1, 100], [100, 1, 1, 1, 1, 1]],
            dtype=torch.int32,
        )
        assert torch.equal(draft_load, expected_draft_load)
        assert torch.equal(target_load, expected_target_load)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_allreduce_heterogeneous_loads_across_two_ranks(tmp_path):
    """Reduce draft/target load tensors with different expert topologies."""
    init_method = f"file://{tmp_path / 'eplb_gloo_init'}"
    mp.spawn(
        _allreduce_heterogeneous_loads_worker,
        args=(init_method,),
        nprocs=2,
        join=True,
    )


def test_async_rearrangement_interval_starts_after_last_layer_commit(dist_init):
    """An async cycle longer than step_interval must not start the next
    rearrangement in the step its last layer commits.
    """
    num_layers, num_experts, interval, steps_per_layer = 3, 4, 4, 2
    device = torch.device(current_platform.device_type)
    phy2log = torch.arange(num_experts).repeat(num_layers, 1)
    model_state = _make_model_state(
        phy2log=phy2log.to(device),
        log2phy=phy2log.unsqueeze(-1).to(device),
        logcnt=torch.ones(num_layers, num_experts, dtype=torch.long, device=device),
    )
    model_state.model.num_moe_layers = num_layers
    model_state.model.num_logical_experts = num_experts
    model_state.model.num_physical_experts = num_experts
    model_state.model.num_expert_groups = 1
    model_state.model.expert_weights = [[] for _ in range(num_layers)]
    model_state.rebalanced = False
    model_state.pending_result = None
    state = EplbState(ParallelConfig(), device)
    state.is_async = True
    state.expert_load_window_size = interval
    state.expert_load_state.history_size = interval
    state.expert_load_state.policy_window_size = interval
    state.expert_load_state.policy_eligibility = torch.ones(interval, dtype=torch.bool)
    model_state.expert_load_state = state.expert_load_state.add_model(
        num_layers, num_experts
    )
    assert model_state.expert_load_state.history_buffer is not None
    model_state.expert_load_state.history_buffer.fill_(0)
    state.expert_rearrangement_step_interval = interval
    state.expert_rearrangement_step = interval - 1
    state.model_states = {"m": model_state}

    unchanged = TransferMetadata(
        is_unchanged=np.ones(num_experts, dtype=bool),
        is_received_locally=np.zeros(num_experts, dtype=bool),
        recv_primary_mask=np.zeros(num_experts, dtype=bool),
        recv_count=0,
        recv_expert_ids=np.full(num_experts, -1),
        recv_dst_rows=np.full(num_experts, -1),
    )
    rearrange_steps = []
    next_layer = 0
    last_commit_step = num_layers * steps_per_layer
    for step in range(last_commit_step + interval + 1):
        # Play the async worker: publish one layer every steps_per_layer steps.
        if model_state.rebalanced and step % steps_per_layer == 0:
            if next_layer == 0:
                state.rearrange_event.wait()
            model_state.pending_result = AsyncEplbLayerResult(
                layer_idx=next_layer,
                new_physical_to_logical_map=phy2log[next_layer],
                transfer_metadata=unchanged,
                consumed_event=CpuGpuEvent(),
            )
            next_layer = (next_layer + 1) % num_layers
        state.step()
        if step == last_commit_step:
            assert model_state.num_committed_layers == num_layers
        if model_state.rebalanced and state.expert_rearrangement_step == 0:
            rearrange_steps.append(step)

    assert rearrange_steps == [0, last_commit_step + interval]


def _overrun_warning_worker(rank: int, world_size: int, port: int):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    ep_group = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="eplb_overrun_warning_test",
    )
    # A rank that skips the collective fails the test instead of hanging it.
    ep_group.cpu_timeout = timedelta(seconds=30)

    interval = 4
    model_state = MagicMock()
    model_state.model_name = "m"
    model_state.model.num_moe_layers = 3
    model_state.rebalanced = True
    model_state.pending_result = None
    model_state.num_committed_layers = 1
    # Rank 0 has published layer 1; rank 1 is still transferring it.
    model_state.worker_progress = 3 - rank
    state = EplbState(ParallelConfig(), torch.device("cpu"))
    state.is_async = True
    state.expert_rearrangement_step_interval = interval
    state.expert_rearrangement_step = interval - 1
    state.model_states = {"m": model_state}

    with (
        patch.object(eplb_state_module, "get_ep_group", return_value=ep_group),
        patch.object(eplb_state_module.logger, "warning") as warning,
    ):
        state.step()

    if rank == 0:
        warning.assert_called_once()
        message = warning.call_args.args[0] % warning.call_args.args[1:]
        assert message.endswith("slowest EP ranks [1]: transferring layer 1")
    else:
        warning.assert_not_called()
    dist.destroy_process_group()


def test_async_rearrangement_overrun_warning_names_slowest_rank():
    """When an async cycle overruns step_interval, every EP rank must enter
    the progress all-reduce, and only rank 0 logs the rank that is behind.
    """
    mp.spawn(_overrun_warning_worker, args=(2, get_open_port()), nprocs=2, join=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_commit_eplb_maps_for_layer_does_not_sync_host():
    """Async EPLB commits a layer from the main thread every step, so the commit
    must not synchronize the host with the GPU."""
    num_layers, num_logical, max_replicas = 2, 3, 2
    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, 4, dtype=torch.long, device="cuda"),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas),
            -1,
            dtype=torch.long,
            device="cuda",
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long, device="cuda"),
    )
    new_phy2log = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    prev_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        model_state._commit_eplb_maps_for_layer(new_phy2log, layer=0)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


def test_rank_load_imbalance_is_per_layer():
    """Hot spots on different ranks in different layers must not cancel out."""
    # 2 layers, 4 experts, 2 ranks; rank 0 holds experts 0-1, rank 1 holds 2-3.
    identity = torch.arange(4).repeat(2, 1)
    loads = torch.tensor([[3, 3, 1, 1], [1, 1, 3, 3]])
    # Layer-summed rank loads are 8 and 8; each layer alone is 6 vs 2.
    assert eplb_state_module._rank_load_imbalance(loads, identity, 2) == 1.5
    balanced = torch.tensor([[0, 2, 1, 3], [0, 2, 1, 3]])
    assert eplb_state_module._rank_load_imbalance(loads, balanced, 2) == 1.0


def test_rank_load_imbalance_weights_layers_by_load_and_splits_replicas():
    # Layer 0 carries 10x the load of layer 1, so it dominates the metric:
    # sum of per-layer max (30 + 2) / sum of per-layer mean (20 + 2).
    identity = torch.arange(4).repeat(2, 1)
    loads = torch.tensor([[15, 15, 5, 5], [1, 1, 1, 1]])
    assert eplb_state_module._rank_load_imbalance(loads, identity, 2) == pytest.approx(
        32 / 22
    )
    # Expert 0 replicated on both ranks: its load is split over the replicas.
    replicated = torch.tensor([[0, 1, 0, 2, 3, 0]])
    loads = torch.tensor([[12, 1, 1, 1]])
    assert eplb_state_module._rank_load_imbalance(
        loads, replicated, 2
    ) == pytest.approx(9 / 7.5)
    # No load at all counts as balanced.
    assert eplb_state_module._rank_load_imbalance(torch.zeros(2, 4), identity, 2) == 1.0


def test_rank_load_imbalance_sums_per_layer_busiest_rank():
    """The policy metric sums each layer's busiest-rank load."""
    gen = torch.Generator().manual_seed(0)
    num_layers, num_experts, ep_size = 3, 16, 4
    loads = torch.randint(0, 100, (num_layers, num_experts), generator=gen)
    mapping = torch.stack(
        [torch.randperm(num_experts, generator=gen) for _ in range(num_layers)]
    )
    per_rank = torch.gather(loads, 1, mapping).reshape(num_layers, ep_size, -1)
    rank_loads = per_rank.sum(-1).float()
    expected = rank_loads.max(dim=1).values.sum() / rank_loads.mean(dim=1).sum()
    assert eplb_state_module._rank_load_imbalance(
        loads, mapping, ep_size
    ) == pytest.approx(expected.item())


class _SwapMiddleExpertsPolicy(AbstractEplbPolicy):
    """Moves experts 1 and 2 across the two ranks in every layer."""

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert old_global_expert_indices is not None
        return old_global_expert_indices[:, [0, 2, 1, 3]]


class _SelfGatedSwapPolicy(_SwapMiddleExpertsPolicy):
    gates_itself = True


class _PhaseRecordingPolicy(AbstractEplbPolicy):
    """Keeps the placement and records the stats it was planned from."""

    needs_prefill_load = True
    gates_itself = True

    def __init__(self):
        self.stats: list[EplbStats] = []

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.stats.append(stats)
        assert old_global_expert_indices is not None
        return old_global_expert_indices


def _two_layer_rocm_state(monkeypatch, policy: AbstractEplbPolicy):
    """A synchronous EPLB state on ROCm over two ranks with one two-layer,
    four-expert model; returns the state, its model state and the mocked
    weight rearrangement."""
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4, step_interval=8, use_async=False, communicator="torch_gloo"
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    state = EplbState(parallel_config, torch.device("cpu"))
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    rearrange_weights = MagicMock()
    monkeypatch.setattr(
        eplb_state_module, "rearrange_expert_weights_inplace", rearrange_weights
    )
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    monkeypatch.setattr(eplb_state_module.current_platform, "is_rocm", lambda: True)

    model = _EplbTestModel(num_experts=4, num_redundant=0)
    model.num_moe_layers = 2
    model.expert_weights = [
        [torch.zeros(model.num_local_physical_experts, 1)] for _ in range(2)
    ]
    model_config = _EplbTestModelConfig("target")
    state.add_model(model, model_config)
    state.policy = policy
    model_state = state.model_states[hash_config_cached(model_config)]
    return state, model_state, rearrange_weights


@pytest.mark.parametrize(
    ("policy_cls", "layer_loads", "expect_rearrange"),
    [
        # Each layer is 3:1 between the ranks, but the hot rank alternates, so
        # the layer-summed rank loads are equal. The swap balances every layer.
        (_SwapMiddleExpertsPolicy, [[3, 3, 1, 1], [1, 1, 3, 3]], True),
        # Already balanced in every layer: the swap gains nothing.
        (_SwapMiddleExpertsPolicy, [[3, 1, 3, 1], [1, 3, 1, 3]], False),
        # A policy that gates itself decides alone.
        (_SelfGatedSwapPolicy, [[3, 1, 3, 1], [1, 3, 1, 3]], True),
    ],
)
def test_rocm_rearrange_gate_uses_per_layer_imbalance(
    monkeypatch, policy_cls, layer_loads, expect_rearrange
):
    state, model_state, rearrange_weights = _two_layer_rocm_state(
        monkeypatch, policy_cls()
    )
    assert model_state.expert_load_state.history_buffer is not None
    model_state.expert_load_state.history_buffer[0] = torch.tensor(layer_loads)

    state.rearrange()

    assert rearrange_weights.called == expect_rearrange


def test_rearrange_hands_prefill_load_apart(monkeypatch):
    """The load of steps that scheduled prefill reaches the policy apart from
    the total, through the window that `step` records; an unchanged placement
    moves no weights."""
    policy = _PhaseRecordingPolicy()
    state, model_state, rearrange_weights = _two_layer_rocm_state(monkeypatch, policy)
    prefill_load = torch.tensor([[5, 0, 0, 1], [0, 2, 0, 0]], dtype=torch.int32)
    decode_load = torch.tensor([[0, 1, 3, 0], [1, 0, 0, 4]], dtype=torch.int32)
    # The window opens two steps before the rearrangement at step 8.
    for has_prefill, load in ((True, prefill_load), (False, decode_load)):
        model_state.expert_load_state.current.copy_(load)
        state.set_step_kind(has_prefill)
        state.step()

    (stats,) = policy.stats
    assert isinstance(stats, PhasedEplbStats)
    torch.testing.assert_close(
        stats.global_expert_load_window, (prefill_load + decode_load).long()
    )
    torch.testing.assert_close(stats.prefill_expert_load_window, prefill_load.long())
    assert not rearrange_weights.called


class _PlannedEplbTestModel(_EplbTestModel):
    """Two MoE layers whose weights were loaded in a per-layer placement."""

    def __init__(self, initial: torch.Tensor | None):
        super().__init__(num_experts=4, num_redundant=2)
        self.num_moe_layers = 2
        self.expert_weights = [
            [torch.zeros(self.num_local_physical_experts, 1)] for _ in range(2)
        ]
        self.moe_layers = [
            SimpleNamespace(eplb_state=EplbLayerState()) for _ in range(2)
        ]
        self._initial = initial

    def initial_physical_to_logical_map(self) -> torch.Tensor | None:
        return self._initial


def _add_planned_model(
    monkeypatch,
    initial: torch.Tensor | None,
    rebalance: bool = True,
    initial_placement: str | None = None,
    trace_window_size: int = 0,
) -> tuple[EplbState, EplbModelState]:
    monkeypatch.setattr(
        parallel_config_module.current_platform, "supports_eplb", lambda: True
    )
    parallel_config = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            window_size=4,
            step_interval=8,
            use_async=False,
            communicator="torch_gloo",
            rebalance=rebalance,
            initial_placement=initial_placement,
        ),
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_tp_group", lambda: group)
    created: list[int] = []

    def create(*args, **kwargs):
        created.append(1)
        return SimpleNamespace(owned_expert_buffer=None)

    monkeypatch.setattr(eplb_state_module, "create_eplb_communicator", create)
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    state = EplbState(
        parallel_config,
        torch.device("cpu"),
        trace_window_size=trace_window_size,
        stats_metadata_owner=ExpertLoadStatsMetadata(
            snapshot_capacity=3 if trace_window_size else 0
        ),
    )
    model_config = _EplbTestModelConfig("planned")
    state.add_model(_PlannedEplbTestModel(initial), model_config)
    model_state = state.model_states[hash_config_cached(model_config)]
    assert (model_state.communicator is not None) == rebalance == bool(created)
    return state, model_state


def test_add_model_uses_model_initial_placement(monkeypatch):
    # 6 slots over 2 ranks; layer 0 replicates expert 3, layer 1 expert 0 twice.
    initial = torch.tensor([[3, 0, 1, 2, 3, 1], [0, 2, 0, 1, 3, 0]])
    state, model_state = _add_planned_model(monkeypatch, initial, trace_window_size=2)

    assert torch.equal(model_state.physical_to_logical_map, initial)
    assert torch.equal(
        model_state.logical_replica_count, torch.tensor([[1, 2, 1, 2], [3, 1, 1, 1]])
    )
    # [layers, logical, num_redundant + 1] with -1 past each expert's replicas
    assert model_state.logical_to_physical_map.shape == (2, 4, 3)
    assert model_state.logical_to_physical_map[0, 3].tolist() == [0, 4, -1]
    assert model_state.logical_to_physical_map[1, 0].tolist() == [0, 2, 5]
    metadata = state.stats_metadata_owner.get_model(
        hash_config_cached(_EplbTestModelConfig("planned"))
    )
    assert metadata is not None
    assert metadata.map_snapshots == [{0: tuple(row.tolist())} for row in initial]


def test_add_model_without_initial_placement_keeps_default(monkeypatch):
    _, model_state = _add_planned_model(monkeypatch, None)
    assert model_state.physical_to_logical_map.tolist() == [[0, 1, 2, 3, 0, 1]] * 2


@pytest.mark.parametrize(
    "initial",
    [
        torch.tensor([[0, 1, 2, 3, 0, 1]]),  # one layer short
        torch.tensor([[0, 1, 2, 2, 0, 1], [0, 1, 2, 3, 0, 1]]),  # expert 3 missing
        torch.tensor([[0, 1, 2, 4, 0, 1], [0, 1, 2, 3, 0, 1]]),  # expert 4 unknown
    ],
)
def test_add_model_rejects_a_bad_initial_placement(monkeypatch, initial):
    with pytest.raises(ValueError, match="initial_physical_to_logical_map"):
        _add_planned_model(monkeypatch, initial)


def test_initial_placement_needs_a_model_that_loads_it(monkeypatch):
    """A model that does not load its weights in the given placement would
    compute with the wrong experts."""
    with pytest.raises(ValueError, match="does not load its experts"):
        _add_planned_model(monkeypatch, None, initial_placement="plan.npz")


def test_initial_placement_needs_eplb():
    with pytest.raises(ValueError, match="EPLB is not enabled"):
        ParallelConfig(eplb_config=EPLBConfig(initial_placement="plan.npz"))


def test_static_placement_never_records_or_moves(monkeypatch):
    """rebalance=False: no communicator or transfer buffer, no load recorded,
    no rearrangement however many steps run."""
    initial = torch.tensor([[3, 0, 1, 2, 3, 1], [0, 2, 0, 1, 3, 0]])
    state, model_state = _add_planned_model(monkeypatch, initial, rebalance=False)
    assert model_state.expert_buffer == []
    assert not state.is_async
    # only rearrangement reads the load window: one step is kept
    assert model_state.expert_load_state.history_buffer is not None
    assert model_state.expert_load_state.history_buffer.shape[0] == 1
    rearranged = []
    monkeypatch.setattr(state, "rearrange", lambda **kw: rearranged.append(kw))
    state.step(is_profile=True)
    for _ in range(3 * state.expert_rearrangement_step_interval):
        state.step()
    assert rearranged == []
    assert state.should_record_tensor is not None
    assert not bool(state.should_record_tensor)
    assert torch.equal(model_state.physical_to_logical_map, initial)


def test_initial_placement_file_rows(tmp_path):
    from vllm.distributed.eplb import initial_placement

    path = str(tmp_path / "plan.npz")
    p2l = np.array([[3, 0, 1, 2, 3, 1], [0, 2, 0, 1, 3, 0]])
    np.savez(path, phys2log=p2l, layer_ids=np.array([5, 7]), world_size=2)
    no_world = str(tmp_path / "no_world.npz")
    np.savez(no_world, phys2log=p2l, layer_ids=np.array([5, 7]))
    with pytest.raises(ValueError, match="no 'world_size'"):
        initial_placement.load(no_world)
    plan = initial_placement.load(path)
    assert plan.row(7, 4, 6, 2).tolist() == [0, 2, 0, 1, 3, 0]
    assert plan.num_redundant_experts(4, 2) == 2
    with pytest.raises(ValueError, match="EP size 2"):
        plan.row(5, 4, 6, 4)
    with pytest.raises(ValueError, match="set num_redundant_experts to 2"):
        plan.row(5, 4, 8, 2)
    with pytest.raises(ValueError, match="missing"):
        plan.row(6, 4, 6, 2)
    with pytest.raises(ValueError, match="ids outside"):
        plan.row(5, 3, 6, 2)
    assert initial_placement.resolve("plan.npz", (str(tmp_path),)) == path
    assert initial_placement.resolve("other.npz", (str(tmp_path),)) == "other.npz"


def test_initial_placement_prefers_the_given_file(tmp_path, monkeypatch):
    """A plan file the user points at wins over a shipped plan of that name."""
    from vllm.distributed.eplb import initial_placement

    shipped = tmp_path / "shipped"
    shipped.mkdir()
    np.savez(shipped / "plan.npz", phys2log=np.zeros((1, 2)), layer_ids=[0])
    monkeypatch.chdir(tmp_path)
    np.savez(tmp_path / "plan.npz", phys2log=np.zeros((1, 2)), layer_ids=[0])
    assert initial_placement.resolve("plan.npz", (str(shipped),)) == "plan.npz"
