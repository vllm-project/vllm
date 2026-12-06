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
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.worker.gpu.eplb_utils import draft_model_supports_eplb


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


@pytest.mark.parametrize("k_slots", [1, 2])
def test_pclb_initial_layout_all_fused_callers(monkeypatch, k_slots: int) -> None:
    """Verify fused RoutedExperts, MuseSpark, and Ergo follow PCLB layout."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.eplb.pclb.layout import pclb_initial_physical_to_logical_map
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.models.ergo.nvidia import moe as ergo_moe_mod
    from vllm.models.muse_spark.common.moe import MuseSparkConsolidatedRoutedExperts

    ep_size, num_logical = 4, 8
    num_redundant = ep_size * k_slots
    num_physical = num_logical + num_redundant
    expected_p2l = pclb_initial_physical_to_logical_map(
        num_logical, num_redundant, ep_size=ep_size
    )
    assert expected_p2l != list(
        EplbState.build_initial_global_physical_to_logical_map(
            num_logical, num_redundant, "periodic"
        )
    )

    fake_vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=ep_size,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            enable_eplb=True,
            enable_elastic_ep=False,
            use_sequence_parallel_moe=False,
            eplb_config=SimpleNamespace(
                mode="pclb", num_redundant_experts=num_redundant
            ),
        ),
        quant_config=None,
    )

    with set_current_vllm_config(fake_vllm_cfg):  # type: ignore[arg-type]
        # 1. RoutedExperts.load_weights fused-3D path
        re_calls: list[tuple[int, int]] = []

        def _re_loader(*, param, loaded_weight, expert_id, return_success, **kw):
            re_calls.append((expert_id, int(loaded_weight.item())))
            return True

        re_mod = RoutedExperts.__new__(RoutedExperts)
        object.__setattr__(re_mod, "layer_name", "experts")
        object.__setattr__(re_mod, "ckpt_gate_proj_name", "gate_proj")
        object.__setattr__(re_mod, "ckpt_down_proj_name", "down_proj")
        object.__setattr__(re_mod, "ckpt_up_proj_name", "up_proj")
        object.__setattr__(re_mod, "is_fused_checkpoint_transposed", False)
        object.__setattr__(re_mod, "shared_expert_online_loader", None)
        object.__setattr__(
            re_mod,
            "expert_map_manager",
            SimpleNamespace(num_fused_shared_experts=0),
        )
        object.__setattr__(re_mod, "quant_method", None)
        object.__setattr__(re_mod, "_parameters", {})
        object.__setattr__(re_mod, "_buffers", {})
        object.__setattr__(re_mod, "_modules", {})
        object.__setattr__(
            re_mod,
            "moe_config",
            SimpleNamespace(
                num_experts=num_physical,
                num_logical_experts=num_logical,
                is_act_and_mul=True,
                moe_parallel_config=SimpleNamespace(ep_size=ep_size),
            ),
        )
        object.__setattr__(
            re_mod, "w2_weight", SimpleNamespace(weight_loader=_re_loader)
        )
        w2_fused = torch.arange(num_logical, dtype=torch.float32).view(
            num_logical, 1, 1
        )
        list(re_mod.load_weights([("down_proj", w2_fused)]))
        assert [logical for _, logical in sorted(re_calls)] == expected_p2l

        # 2. MuseSparkConsolidatedRoutedExperts._physical_slots
        ms_mod = MuseSparkConsolidatedRoutedExperts.__new__(
            MuseSparkConsolidatedRoutedExperts
        )
        object.__setattr__(
            ms_mod,
            "moe_config",
            SimpleNamespace(
                num_experts=num_physical,
                num_logical_experts=num_logical,
                moe_parallel_config=SimpleNamespace(ep_size=ep_size),
            ),
        )
        slots = ms_mod._physical_slots()
        reconstructed = [-1] * num_physical
        for logical, phys_list in enumerate(slots):
            for phys in phys_list:
                reconstructed[phys] = logical
        assert reconstructed == expected_p2l

    # 3. ErgoMoE initial norm-scale logical mapping (on ep_rank=2)
    ep_rank = 2
    local_num, expert_map, _ = determine_expert_map(ep_size, ep_rank, num_physical)
    fake_routed = torch.nn.Module()
    fake_routed.local_num_experts = local_num
    fake_routed.expert_map = expert_map
    fake_routed.moe_config = SimpleNamespace(
        moe_parallel_config=SimpleNamespace(tp_size=1, dp_size=1, ep_size=ep_size)
    )
    monkeypatch.setattr(ergo_moe_mod, "GateLinear", lambda *a, **kw: torch.nn.Module())
    monkeypatch.setattr(
        ergo_moe_mod,
        "FusedMoEFactory",
        lambda *a, **kw: SimpleNamespace(routed_experts=fake_routed),
    )
    monkeypatch.setattr(
        ergo_moe_mod, "ColumnParallelLinear", lambda *a, **kw: torch.nn.Module()
    )
    monkeypatch.setattr(
        ergo_moe_mod, "RowParallelLinear", lambda *a, **kw: torch.nn.Module()
    )
    monkeypatch.setattr(ergo_moe_mod, "non_expert_linear_quant_config", lambda qc: qc)
    monkeypatch.setattr(
        ergo_moe_mod, "ReLUSquaredActivation", lambda *a, **kw: torch.nn.Module()
    )
    ergo_cfg = SimpleNamespace(
        hidden_size=4,
        num_experts=num_logical,
        moe_intermediate_size=8,
        shared_intermediate_size=8,
        moe_expert_output_rms_norm=True,
        rms_norm_eps=1e-6,
        num_experts_per_tok=2,
        moe_routed_scaling_factor=1.0,
    )
    ergo_moe = ergo_moe_mod.ErgoMoE(
        vllm_config=fake_vllm_cfg,  # type: ignore[arg-type]
        config=ergo_cfg,  # type: ignore[arg-type]
        prefix="model.layers.0.mlp",
    )
    assert isinstance(ergo_moe, ergo_moe_mod.ErgoMoE)
    norm_scale = fake_routed.expert_output_norm_scale
    ckpt_scale = torch.arange(num_logical, dtype=torch.float32)[:, None].expand(-1, 4)
    norm_scale.weight_loader(norm_scale, ckpt_scale)
    rank_start = ep_rank * (num_logical // ep_size + k_slots)
    expected_local_logical = expected_p2l[rank_start : rank_start + local_num]
    assert torch.equal(
        norm_scale[:, 0].to(torch.int64), torch.tensor(expected_local_logical)
    )


def test_pclb_check_layers_rejects_nvfp4_megamoe() -> None:
    """_check_layers accepts MXFP4 MegaMoE and rejects NVFP4 MegaMoE."""
    from vllm.distributed.eplb.pclb.runtime import _check_layers
    from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
        MEGA_MOE_MXFP4,
        MEGA_MOE_NVFP4,
        DeepGemmMegaMoEExperts,
    )

    mxfp4 = DeepGemmMegaMoEExperts.__new__(DeepGemmMegaMoEExperts)
    object.__setattr__(mxfp4, "prefix", "layer0.experts")
    object.__setattr__(mxfp4, "top_k", 8)
    object.__setattr__(mxfp4, "weight_format", MEGA_MOE_MXFP4)
    assert _check_layers([mxfp4]) == 8

    nvfp4 = DeepGemmMegaMoEExperts.__new__(DeepGemmMegaMoEExperts)
    object.__setattr__(nvfp4, "prefix", "layer0.experts")
    object.__setattr__(nvfp4, "top_k", 8)
    object.__setattr__(nvfp4, "weight_format", MEGA_MOE_NVFP4)
    with pytest.raises(ValueError, match="NVFP4"):
        _check_layers([nvfp4])


def test_pclb_migrate_expert_weights_mxfp4_and_nvfp4_cpu(monkeypatch) -> None:
    """Test collect_storage_aliases & migrate_expert_weights on MXFP4 & NVFP4."""
    import torch.distributed._symmetric_memory as symm_mem

    from vllm.distributed.eplb.pclb import peer_memory as pm

    ep_size, eh, k_slots = 4, 4, 2
    routed_slots = eh + k_slots
    device = torch.device("cpu")

    def _fake_empty(numel: int, *, dtype: torch.dtype, device: torch.device):
        return torch.empty(numel, dtype=dtype, device=device)

    def _fake_rendezvous(buf: torch.Tensor, group: object):
        base = buf.data_ptr()
        return SimpleNamespace(
            buffer_ptrs=[base + r * 4096 for r in range(ep_size)],
            _buf=buf,
        )

    monkeypatch.setattr(symm_mem, "empty", _fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", _fake_rendezvous)
    monkeypatch.setattr(pm, "_check_nvlink_domain", lambda group, idx: None)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda out, obj, group=None: out.__setitem__(slice(None), [obj] * len(out)),
    )
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    fake_group = SimpleNamespace(
        world_size=ep_size, rank_in_group=1, cpu_group=None, device_group=None
    )

    # 1. MXFP4 MegaMoE layout: 4 slot-major tensors + cached views/aliases.
    class _FakeMxfp4Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13_weight = torch.nn.Parameter(
                torch.randint(0, 255, (routed_slots, 16, 8), dtype=torch.uint8),
                requires_grad=False,
            )
            self.w13_weight_scale = torch.nn.Parameter(
                torch.randint(0, 255, (routed_slots, 16, 2), dtype=torch.uint8),
                requires_grad=False,
            )
            self.w2_weight = torch.nn.Parameter(
                torch.randint(0, 255, (routed_slots, 8, 8), dtype=torch.uint8),
                requires_grad=False,
            )
            self.w2_weight_scale = torch.nn.Parameter(
                torch.randint(0, 255, (routed_slots, 8, 2), dtype=torch.uint8),
                requires_grad=False,
            )
            # Simulate alias views held on the layer (e.g. reshaped kernel views).
            self.cached_views = [
                self.w13_weight.view(routed_slots, -1),
                self.w2_weight.view(routed_slots, -1),
            ]

    layer = _FakeMxfp4Layer()
    weights = [
        [
            layer.w13_weight.view(routed_slots, -1),
            layer.w13_weight_scale.view(routed_slots, -1),
            layer.w2_weight.view(routed_slots, -1),
            layer.w2_weight_scale.view(routed_slots, -1),
        ]
    ]
    orig_data = [w.clone() for w in weights[0]]
    orig_ptrs = [w.data_ptr() for w in weights[0]]
    aliases = pm.collect_storage_aliases(weights, [layer])
    # Each weight has at least its underlying nn.Parameter as an alias.
    assert all(len(a) >= 1 for a in aliases[0])
    assert len(aliases[0][0]) == 2  # w13_weight param + cached_views[0]
    assert len(aliases[0][2]) == 2  # w2_weight param + cached_views[1]

    peer_w = pm.migrate_expert_weights(
        weights,
        aliases,
        routed_slots=routed_slots,
        experts_per_rank=eh,
        group=fake_group,  # type: ignore[arg-type]
        device=device,
        num_table_rows=2,
    )
    assert peer_w.mirror_ptrs.shape == (2, ep_size, 4)
    assert peer_w.dst_ptrs.shape == (2, k_slots, 4)
    assert peer_w.slot_nbytes.tolist() == [128, 32, 64, 16]
    # Data preserved bit-identically and parameters/views rebound to the new slab.
    for w, orig, old_ptr in zip(weights[0], orig_data, orig_ptrs):
        assert torch.equal(w, orig)
        assert w.data_ptr() != old_ptr
    assert layer.w13_weight.data_ptr() == weights[0][0].data_ptr()
    assert layer.cached_views[0].data_ptr() == weights[0][0].data_ptr()
    assert layer.w2_weight.data_ptr() == weights[0][2].data_ptr()
    assert layer.cached_views[1].data_ptr() == weights[0][2].data_ptr()

    # 2. NVFP4 MegaMoE layout: (2, e) w13_weight_scale_2 partially aliases row views.
    class _FakeNvfp4Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w13_weight_scale_2 = torch.nn.Parameter(
                torch.ones((2, routed_slots), dtype=torch.float32),
                requires_grad=False,
            )

    nv_layer = _FakeNvfp4Layer()
    row0, row1 = nv_layer.w13_weight_scale_2.unbind(0)
    nv_weights = [[row0.view(routed_slots, 1), row1.view(routed_slots, 1)]]
    nv_aliases = pm.collect_storage_aliases(nv_weights, [nv_layer])
    with pytest.raises(ValueError, match="partially aliases expert weight storage"):
        pm.migrate_expert_weights(
            nv_weights,
            nv_aliases,
            routed_slots=routed_slots,
            experts_per_rank=eh,
            group=fake_group,  # type: ignore[arg-type]
            device=device,
        )


def test_pclb_poll_stats_logs_counters_and_dp_timeouts(caplog) -> None:
    """Verify non-blocking PCLB stats polling logs counters and DP timeouts."""
    import logging

    from vllm.distributed.eplb.pclb.runtime import PclbRuntime

    rt = PclbRuntime.__new__(PclbRuntime)
    rt._tp = False
    rt._rank = 0
    rt._dp_timeout_us = 500_000
    rt._stats_event = SimpleNamespace(query=lambda: True)
    rt._stats_host = torch.tensor([20, 12, 8, 40, 32, 2, 0, 0], dtype=torch.int32)
    rt._stats_pending = True
    rt._prefill_steps = 1
    rt._logged_dp_timeouts = 0
    rt._last_timeout_warn_time = 0.0
    rt._log_balancedness = False
    rt._logged_plans = 0
    rt._last_stats_log_time = 0.0

    with caplog.at_level(logging.INFO):
        rt.poll_stats()

    assert not rt._stats_pending
    assert rt._logged_plans == 20
    assert rt._logged_dp_timeouts == 2
    assert any(
        "PCLB stats:" in r.message and "swapped=8" in r.message for r in caplog.records
    )
    assert any("DP peer-sync timeout" in r.message for r in caplog.records)
