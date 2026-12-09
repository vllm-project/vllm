# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import vllm.config.parallel as parallel_config_module
import vllm.distributed.eplb.eplb_state as eplb_state_module
from tests.kernels.moe.utils import make_eplb_vllm_config, make_moe_layer
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ParallelConfig
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import AbstractEplbPolicy, EplbStats
from vllm.distributed.eplb.rebalance_execute import (
    AsyncEplbLayerResult,
    TransferMetadata,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    SupportsMultiModal,
    get_mixture_of_experts_model,
)
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu.eplb_utils import (
    EPLBController,
    _disable_unregistered_eplb_layers,
    draft_model_supports_eplb,
)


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
        ("dspark", "deepseek_v41", True, True, True, False),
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
) -> EplbModelState:
    """Build a real EplbModelState for map-only tests."""
    loads = torch.zeros_like(phy2log)
    return EplbModelState(
        physical_to_logical_map=phy2log,
        physical_to_logical_map_buffer=phy2log
        if phy2log_storage is None
        else phy2log_storage,
        logical_to_physical_map=log2phy,
        logical_replica_count=logcnt,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=loads.unsqueeze(0),
        last_expert_load=logcnt,
        model_name="map-test",
        model=torch.nn.Module(),
        expert_buffer=[],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=MagicMock(),
    )


def test_commit_eplb_maps_shape_change():
    """When the number of physical experts changes, resize the active map within its
    preallocated storage.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    # Build current state tensors
    storage = torch.full((num_layers, num_physical + 2), -1, dtype=torch.long)
    model_state = _make_model_state(
        phy2log=storage[:, :num_physical],
        phy2log_storage=storage,
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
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


def test_commit_eplb_maps_for_layer_logical_padding():
    """Test that logical_to_physical_map is padded with -1 to fill the
    pre-allocated slots when the new map has fewer replicas than the max.
    """
    num_layers, num_logical, num_physical = 2, 4, 6
    max_replicas = 3

    model_state = _make_model_state(
        phy2log=torch.zeros(num_layers, num_physical, dtype=torch.long),
        log2phy=torch.full(
            (num_layers, num_logical, max_replicas), -1, dtype=torch.long
        ),
        logcnt=torch.zeros(num_layers, num_logical, dtype=torch.long),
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

    def rank(self) -> int:
        return 1

    def size(self) -> int:
        return 2


class _EplbTestEvent:
    def record(self, stream: torch.Stream | None = None) -> None:
        pass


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
    model_state.expert_load_pass = torch.zeros(
        num_layers, num_experts, dtype=torch.int32, device=device
    )
    model_state.expert_load_window = torch.zeros(
        interval, num_layers, num_experts, dtype=torch.int32, device=device
    )

    state = EplbState(ParallelConfig(), device)
    state.is_async = True
    state.expert_load_window_size = interval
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


def test_rank_load_imbalance_matches_logged_balancedness():
    """The gate metric is the inverse of the balancedness EPLB logs."""
    gen = torch.Generator().manual_seed(0)
    num_layers, num_experts, ep_size = 3, 16, 4
    loads = torch.randint(0, 100, (num_layers, num_experts), generator=gen)
    mapping = torch.stack(
        [torch.randperm(num_experts, generator=gen) for _ in range(num_layers)]
    )
    per_rank = torch.gather(loads, 1, mapping).reshape(num_layers, ep_size, -1)
    avg_tokens, max_tokens = eplb_state_module._compute_eplb_load_stats(
        per_rank.sum(-1).float()
    )
    assert eplb_state_module._rank_load_imbalance(
        loads, mapping, ep_size
    ) == pytest.approx((max_tokens / avg_tokens).item())


class _SwapMiddleExpertsPolicy(AbstractEplbPolicy):
    """Moves experts 1 and 2 across the two ranks in every layer."""

    def rebalance_experts(
        self,
        stats: EplbStats,
        old_global_expert_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert old_global_expert_indices is not None
        return old_global_expert_indices[:, [0, 2, 1, 3]]


@pytest.mark.parametrize(
    ("layer_loads", "expect_rearrange"),
    [
        # Each layer is 3:1 between the ranks, but the hot rank alternates, so
        # the layer-summed rank loads are equal. The swap balances every layer.
        ([[3, 3, 1, 1], [1, 1, 3, 3]], True),
        # Already balanced in every layer: the swap gains nothing.
        ([[3, 1, 3, 1], [1, 3, 1, 3]], False),
    ],
)
def test_rocm_rearrange_gate_uses_per_layer_imbalance(
    monkeypatch, layer_loads, expect_rearrange
):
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
    state.policy = _SwapMiddleExpertsPolicy()
    model_state = state.model_states[hash_config_cached(model_config)]
    model_state.expert_load_window[0] = torch.tensor(layer_loads)

    state.rearrange()

    assert rearrange_weights.called == expect_rearrange


def _moe_stack(
    vllm_config, num_experts=(4, 4), prefix="model", **kwargs
) -> torch.nn.ModuleList:
    """MoE layers in a module that does not implement `MixtureOfExperts`."""
    return torch.nn.ModuleList(
        make_moe_layer(
            vllm_config,
            num_experts=count,
            prefix=f"{prefix}.layers.{idx}.mlp.experts",
            **kwargs,
        )
        for idx, count in enumerate(num_experts)
    )


@override_parallel_groups(SingleRankGroup())
def test_model_without_moe_interface_is_registered_from_its_layers():
    """A model that neither implements `MixtureOfExperts` nor forwards the
    EPLB settings still exposes its layers to EPLB, with the redundant experts
    of the config, and `set_eplb_state` reaches every layer."""
    model = _moe_stack(make_eplb_vllm_config(num_redundant_experts=4))

    moe_model = get_mixture_of_experts_model(model)

    assert moe_model is not None
    # EplbState and elastic EP must update the same object.
    assert get_mixture_of_experts_model(model) is moe_model
    assert moe_model.num_moe_layers == 2
    assert moe_model.num_logical_experts == 4
    assert moe_model.num_routed_experts == 4
    assert moe_model.num_redundant_experts == 4
    assert moe_model.num_physical_experts == 8
    assert moe_model.num_local_physical_experts == 8
    assert moe_model.num_expert_groups == 1
    assert moe_model.num_shared_experts == 0

    expert_load = torch.zeros(2, 8, dtype=torch.int32)
    logical_to_physical = torch.zeros(2, 4, 2, dtype=torch.long)
    replica_count = torch.ones(2, 4, dtype=torch.long)
    moe_model.set_eplb_state(expert_load, logical_to_physical, replica_count)

    assert len(moe_model.expert_weights) == 2
    for idx, layer in enumerate(model):
        assert all(w.shape[0] == 8 for w in moe_model.expert_weights[idx])
        layer_state = layer.eplb_state
        assert layer_state.expert_load_view.data_ptr() == expert_load[idx].data_ptr()
        assert layer_state.logical_to_physical_map.shape == (4, 2)
        assert layer_state.logical_replica_count.shape == (4,)


@override_parallel_groups(SingleRankGroup())
def test_layers_with_different_expert_counts_run_without_eplb(caplog_vllm):
    """EPLB keeps one map shape and one transfer buffer for all layers, so
    layers that disagree on expert counts run without EPLB, with a warning."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    model = _moe_stack(vllm_config, (4, 8))
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    assert get_mixture_of_experts_model(model) is None
    assert not controller.maybe_register_model(model, vllm_config.model_config)
    assert "differ in expert counts or expert weight shapes" in caplog_vllm.text
    assert all(layer.eplb_state is None for layer in model)


@override_parallel_groups(SingleRankGroup())
def test_partly_eplb_model_runs_without_eplb(caplog_vllm):
    """A model whose MoE layers only partly support EPLB runs without it: the
    EP weight filter and elastic EP treat all MoE layers alike."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    model = torch.nn.ModuleList(
        make_moe_layer(
            vllm_config, prefix=f"model.layers.{idx}.mlp.experts", enable_eplb=enabled
        )
        for idx, enabled in enumerate((True, False))
    )
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    assert get_mixture_of_experts_model(model) is None
    assert not controller.maybe_register_model(model, vllm_config.model_config)
    assert "only some of its MoE layers support it" in caplog_vllm.text
    assert all(layer.eplb_state is None for layer in model)


@override_parallel_groups(SingleRankGroup())
def test_moe_layers_without_eplb_state_disable_eplb_with_a_warning(caplog_vllm):
    """Layers that opt out of EPLB leave nothing to register; that must be
    visible in the log, not silent."""
    vllm_config = make_eplb_vllm_config()
    model = _moe_stack(vllm_config, enable_eplb=False)
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    assert get_mixture_of_experts_model(model) is None
    assert not controller.maybe_register_model(model, vllm_config.model_config)
    assert "2 MoE layer(s) were built without it" in caplog_vllm.text
    assert "running it without EPLB" in caplog_vllm.text


@override_parallel_groups(SingleRankGroup())
def test_moe_layers_without_eplb_state_fail_startup_with_elastic_ep():
    """Elastic EP resizes expert slots through EPLB, so serving a model whose
    layers have no EPLB state must fail at startup, not at scale-up."""
    vllm_config = make_eplb_vllm_config()
    model = _moe_stack(vllm_config, enable_eplb=False)
    vllm_config.parallel_config.enable_elastic_ep = True
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    with pytest.raises(ValueError, match="elastic EP requires EPLB"):
        controller.maybe_register_model(model, vllm_config.model_config)


@override_parallel_groups(SingleRankGroup())
def test_unregistered_eplb_layers_run_without_eplb():
    """A draft built from the EPLB config but not registered has no load view
    or expert map, and its router would refuse to route. Its layers must drop
    their EPLB state, while registered layers keep theirs."""
    draft = _moe_stack(make_eplb_vllm_config(num_redundant_experts=4))
    target = _moe_stack(make_eplb_vllm_config(num_redundant_experts=4))
    moe_model = get_mixture_of_experts_model(target)
    assert moe_model is not None
    moe_model.set_eplb_state(
        torch.zeros(2, 8, dtype=torch.int32),
        torch.zeros(2, 4, 2, dtype=torch.long),
        torch.ones(2, 4, dtype=torch.long),
    )

    _disable_unregistered_eplb_layers(draft)
    _disable_unregistered_eplb_layers(target)

    assert all(layer.eplb_state is None for layer in draft)
    assert all(layer.eplb_state is not None for layer in target)
    # The draft is no longer an EPLB model; the target still is.
    assert all(layer.router.eplb_state is None for layer in draft)
    assert get_mixture_of_experts_model(target) is moe_model


@override_parallel_groups(SingleRankGroup())
def test_draft_loaded_with_dummy_weights_runs_without_eplb(monkeypatch):
    """A draft loaded with dummy weights (an elastic EP scale-up worker) is
    not registered with EPLB, even when its method supports draft EPLB. Its
    layers were built with EPLB, so they must drop their EPLB state once the
    target has registered, or their routers would look up expert maps nobody
    set."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    eplb_config = vllm_config.parallel_config.eplb_config
    eplb_config.use_async = False
    eplb_config.communicator = "torch_gloo"
    draft = _moe_stack(vllm_config, (4,), prefix="draft")
    target = _moe_stack(vllm_config)
    speculative_config = fake_speculative_config(
        method="eagle3",
        draft_enable_eplb=True,
        draft_model_config=_EPLB_TEST_MOE_DRAFT_CONFIG,
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", SingleRankGroup)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))
    controller.prepare_load()
    # Only `.model` of the speculator is read on this path.
    speculator = SimpleNamespace(model=draft)

    assert not controller.maybe_register_speculator(
        speculator, speculative_config, load_dummy_weights=True
    )
    assert controller.maybe_register_model(target, _EPLB_TEST_MODEL_CONFIGS[0])

    assert all(layer.eplb_state is None for layer in draft)
    assert all(layer.eplb_state is not None for layer in target)


@override_parallel_groups(SingleRankGroup())
def test_generic_registration_starts_from_the_placement_used_at_load(monkeypatch):
    """Redundant slots are filled at load, before the model registers, from
    the placement the layers assume. `EplbState.add_model` must hand every
    layer of a model without `MixtureOfExperts` that same placement, or the
    router would send tokens to slots loaded from another expert."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    eplb_config = vllm_config.parallel_config.eplb_config
    eplb_config.use_async = False
    eplb_config.communicator = "torch_gloo"
    model = _moe_stack(vllm_config)
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", SingleRankGroup)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))
    controller.prepare_load()

    assert controller.maybe_register_model(model, _EPLB_TEST_MODEL_CONFIGS[0])

    # The loader fills slot `p` from expert `p % 4`.
    for layer in model:
        assert layer.eplb_state.expert_load_view is not None
        assert layer.eplb_state.logical_replica_count.tolist() == [2] * 4
        replicas = layer.eplb_state.logical_to_physical_map.tolist()
        assert [[slot for slot in row if slot >= 0] for row in replicas] == [
            [expert, expert + 4] for expert in range(4)
        ]


class _EplbTestMoEModelConfig(_EplbTestModelConfig):
    is_moe = True


# Module-level, as `hash_config_cached` keys on the identity of the config.
_EPLB_TEST_MOE_DRAFT_CONFIG = _EplbTestMoEModelConfig("moe-draft")


@override_parallel_groups(SingleRankGroup())
def test_draft_and_target_without_moe_interface_register_separately(monkeypatch):
    """A MoE draft of a method that supports draft EPLB registers through its
    layers next to its target. Each model keeps its own load view, and
    disabling unregistered layers once the target has registered must leave
    the registered draft alone."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    eplb_config = vllm_config.parallel_config.eplb_config
    eplb_config.use_async = False
    eplb_config.communicator = "torch_gloo"
    draft = _moe_stack(vllm_config, (4,), prefix="draft")
    target = _moe_stack(vllm_config)
    target_model_config, _ = _EPLB_TEST_MODEL_CONFIGS
    speculative_config = fake_speculative_config(
        method="eagle3",
        draft_enable_eplb=True,
        draft_model_config=_EPLB_TEST_MOE_DRAFT_CONFIG,
    )
    monkeypatch.setattr(eplb_state_module, "CpuGpuEvent", _EplbTestEvent)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", SingleRankGroup)
    monkeypatch.setattr(
        eplb_state_module,
        "create_eplb_communicator",
        lambda *args, **kwargs: SimpleNamespace(owned_expert_buffer=None),
    )
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))
    controller.prepare_load()
    speculator_states: list[EplbState] = []
    # Only `.model` and `.set_eplb_state` of the speculator are used here.
    speculator = SimpleNamespace(model=draft, set_eplb_state=speculator_states.append)

    assert controller.maybe_register_speculator(
        speculator, speculative_config, load_dummy_weights=False
    )
    assert controller.maybe_register_model(target, target_model_config)

    state = controller.state
    assert state is not None
    assert speculator_states == [state]
    for model, model_config in (
        (draft, _EPLB_TEST_MOE_DRAFT_CONFIG),
        (target, target_model_config),
    ):
        model_state = state.model_states[hash_config_cached(model_config)]
        # Fault-tolerance reload and elastic EP look the model up again.
        assert model_state.model is get_mixture_of_experts_model(model)
        assert model_state.model.num_moe_layers == len(model)
        load_buffer = model_state.expert_load_pass_buffer
        for idx, layer in enumerate(model):
            layer_state = layer.eplb_state
            assert layer_state is not None
            assert (
                layer_state.expert_load_view.data_ptr() == load_buffer[idx].data_ptr()
            )


@override_parallel_groups(SingleRankGroup())
def test_layers_with_different_expert_counts_fail_startup_with_elastic_ep():
    """Elastic EP resizes the expert slots of every MoE layer through EPLB, so
    a model that EPLB declines for its layout (all its layers built with EPLB)
    must fail at startup too, not at scale-up."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    model = _moe_stack(vllm_config, (4, 8))
    vllm_config.parallel_config.enable_elastic_ep = True
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    with pytest.raises(
        ValueError,
        match="EPLB does not support ModuleList: its MoE layers differ in expert",
    ):
        controller.maybe_register_model(model, vllm_config.model_config)


@override_parallel_groups(SingleRankGroup())
def test_moe_interface_over_layers_without_eplb_is_not_registered(caplog_vllm):
    """A model can implement `MixtureOfExperts` over MoE layers built without
    EPLB. Rearranging would move their weights without remapping their
    routers, so the model runs without EPLB, with a warning."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=0)

    class InterfaceModel(torch.nn.Module, MixtureOfExperts):
        def __init__(self):
            super().__init__()
            self.layers = _moe_stack(vllm_config, enable_eplb=False)
            self.moe_layers = list(self.layers)
            self.num_moe_layers = len(self.moe_layers)

    model = InterfaceModel()
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    assert not controller.maybe_register_model(model, vllm_config.model_config)
    assert "EPLB does not support InterfaceModel" in caplog_vllm.text


class _TextModelWithoutMoEInterface(torch.nn.Module):
    def __init__(self, layers: torch.nn.ModuleList):
        super().__init__()
        self.layers = layers

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids


class _MultiModalModelWithoutMoEInterface(torch.nn.Module, SupportsMultiModal):
    def __init__(self, text_model: torch.nn.Module):
        super().__init__()
        self.text_model = text_model


@pytest.mark.parametrize("has_language_model", [True, False])
@override_parallel_groups(SingleRankGroup())
def test_multimodal_model_without_moe_interface_is_registered_from_its_layers(
    has_language_model: bool,
):
    """A multimodal model is an EPLB model through its language model only if
    that implements `MixtureOfExperts`. Otherwise, also when it exposes no
    language model, EPLB must still find its MoE layers."""
    layers = _moe_stack(make_eplb_vllm_config(num_redundant_experts=4))
    model = _MultiModalModelWithoutMoEInterface(
        _TextModelWithoutMoEInterface(layers) if has_language_model else layers
    )

    moe_model = get_mixture_of_experts_model(model)

    assert moe_model is not None
    assert list(moe_model.moe_layers) == list(layers)
    assert moe_model.num_physical_experts == 8


class _TextModelWithMoEInterface(_TextModelWithoutMoEInterface, MixtureOfExperts):
    def __init__(self, layers: torch.nn.ModuleList):
        super().__init__(layers)
        self.moe_layers = list(layers)
        self.num_moe_layers = len(layers)


@pytest.mark.parametrize("own_interface", [True, False])
@override_parallel_groups(SingleRankGroup())
def test_elastic_ep_rejects_drafts_with_their_own_moe_interface(own_interface: bool):
    """Elastic EP never resizes a draft. A draft whose language model
    implements `MixtureOfExperts` is rejected; other MoE drafts are not
    registered and run without EPLB."""
    vllm_config = make_eplb_vllm_config(num_redundant_experts=4)
    vllm_config.parallel_config.enable_elastic_ep = True
    layers = _moe_stack(vllm_config, (4,), prefix="draft")
    text_model = (
        _TextModelWithMoEInterface if own_interface else _TextModelWithoutMoEInterface
    )(layers)
    speculator = SimpleNamespace(model=_MultiModalModelWithoutMoEInterface(text_model))
    speculative_config = fake_speculative_config(
        method="eagle3",
        draft_enable_eplb=True,
        draft_model_config=_EPLB_TEST_MOE_DRAFT_CONFIG,
    )
    controller = EPLBController(vllm_config.parallel_config, torch.device("cpu"))

    if own_interface:
        with pytest.raises(AssertionError, match="Elastic EP is not supported"):
            controller.maybe_register_speculator(
                speculator, speculative_config, load_dummy_weights=False
            )
    else:
        assert not controller.maybe_register_speculator(
            speculator, speculative_config, load_dummy_weights=False
        )
