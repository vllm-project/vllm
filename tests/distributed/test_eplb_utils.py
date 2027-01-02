# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
import time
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
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    parallel_state,
)
from vllm.distributed.eplb import async_worker
from vllm.distributed.eplb.eplb_state import (
    EplbLayerState,
    EplbModelState,
    EplbState,
)
from vllm.distributed.eplb.policy import (
    AbstractEplbPolicy,
    EplbStats,
    PhasedEplbStats,
)
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.worker.gpu.eplb_utils import draft_model_supports_eplb
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.sentinel.eplb_redistribute import reset_eplb_async_state
from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel

from .eplb_utils import (
    ASYNC_JOB_TIMEOUT_S,
    ExpertModel,
    assert_placements_match_applied,
    async_layers_pending,
    finish_async_cycle,
    make_async_eplb_state,
    make_eplb_state,
    moe_model_config,
    start_async_rearrangement,
    step_until,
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
            (num_layers, num_logical, max_replicas), 9, dtype=torch.long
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


def test_rearrange_handles_heterogeneous_model_topologies(monkeypatch):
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
            use_async=False,
            communicator="torch_gloo",
        ),
    )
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


def _overrun_warning_worker(rank: int, world_size: int, port: int):
    vllm_config = VllmConfig()
    vllm_config.parallel_config.tensor_parallel_size = world_size
    vllm_config.parallel_config.enable_eplb = True
    # A rank that skips the collective fails the test instead of hanging it.
    vllm_config.parallel_config.cpu_distributed_timeout_seconds = 30
    with (
        set_current_vllm_config(vllm_config),
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        init_distributed_environment(
            world_size, rank, f"tcp://127.0.0.1:{port}", 0, backend="gloo"
        )
        # Both ranks share one device, which NCCL rejects.
        for name in ("_EP", "_EPLB"):
            group = GroupCoordinator(
                group_ranks=[list(range(world_size))],
                local_rank=0,
                torch_distributed_backend="gloo",
                use_device_communicator=False,
                group_name=f"overrun{name}",
            )
            monkeypatch.setattr(parallel_state, name, group)
        # Gloo cannot reduce the load statistics on XPU. The test does not need them.
        monkeypatch.setattr(eplb_state_module, "all_reduce", lambda tensor, group: None)
        device = torch.device(current_platform.device_type, 0)
        run = make_async_eplb_state(monkeypatch, device)
        state = run.state
        if rank == 1:
            run.gated.add((0, 1))
        start_async_rearrangement(state)
        step_until(state, lambda: run.applied)
        # Wait until only rank 1 is still in layer 1.
        deadline = time.monotonic() + ASYNC_JOB_TIMEOUT_S
        while state.async_runner.busy_ranks()[2] != [1]:
            assert time.monotonic() < deadline
        state.expert_rearrangement_step_interval = state.expert_rearrangement_step + 1
        with patch.object(eplb_state_module.logger, "warning") as warning:
            state.step()
        run.gate.set()
        state.expert_rearrangement_step_interval = 1000
        finish_async_cycle(state)
        state.stop_async_loop()

    if rank == 0:
        warning.assert_called_once()
        message = warning.call_args.args[0] % warning.call_args.args[1:]
        assert message.endswith("slowest EP ranks [1]: transferring layer 1")
    else:
        warning.assert_not_called()
    cleanup_dist_env_and_memory()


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
    model_state.expert_load_window[0] = torch.tensor(layer_loads)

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
        model_state.expert_load_pass.copy_(load)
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
    is_draft: bool = False,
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
    group = _EplbTestGroup()
    monkeypatch.setattr(eplb_state_module, "get_ep_group", lambda: group)
    monkeypatch.setattr(eplb_state_module, "get_eplb_group", lambda: group)
    created: list[int] = []

    def create(*args, **kwargs):
        created.append(1)
        return SimpleNamespace(owned_expert_buffer=None)

    monkeypatch.setattr(eplb_state_module, "create_eplb_communicator", create)
    monkeypatch.setattr(eplb_state_module, "PIN_MEMORY", False)
    state = EplbState(parallel_config, torch.device("cpu"))
    model_config = _EplbTestModelConfig("planned")
    state.add_model(_PlannedEplbTestModel(initial), model_config, is_draft=is_draft)
    model_state = state.model_states[hash_config_cached(model_config)]
    assert (model_state.communicator is not None) == rebalance == bool(created)
    return state, model_state


def test_add_model_uses_model_initial_placement(monkeypatch):
    # 6 slots over 2 ranks; layer 0 replicates expert 3, layer 1 expert 0 twice.
    initial = torch.tensor([[3, 0, 1, 2, 3, 1], [0, 2, 0, 1, 3, 0]])
    _, model_state = _add_planned_model(monkeypatch, initial)

    assert torch.equal(model_state.physical_to_logical_map, initial)
    assert torch.equal(
        model_state.logical_replica_count, torch.tensor([[1, 2, 1, 2], [3, 1, 1, 1]])
    )
    # [layers, logical, num_redundant + 1] with -1 past each expert's replicas
    assert model_state.logical_to_physical_map.shape == (2, 4, 3)
    assert model_state.logical_to_physical_map[0, 3].tolist() == [0, 4, -1]
    assert model_state.logical_to_physical_map[1, 0].tolist() == [0, 2, 5]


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


def test_draft_keeps_default_placement_under_initial_placement(monkeypatch):
    """The target's plan does not apply to a draft model, which loads its
    experts in the default placement."""
    _, model_state = _add_planned_model(
        monkeypatch, None, initial_placement="plan.npz", is_draft=True
    )
    assert model_state.physical_to_logical_map.tolist() == [[0, 1, 2, 3, 0, 1]] * 2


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
    assert model_state.expert_load_window.shape[0] == 1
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


@pytest.fixture
def eplb_group(request):
    vllm_config = VllmConfig()
    vllm_config.parallel_config.enable_eplb = True
    with set_current_vllm_config(vllm_config):
        request.getfixturevalue("dist_init")  # creates the EPLB group too
        yield


@pytest.fixture
def async_eplb(eplb_group, monkeypatch):
    run = make_async_eplb_state(
        monkeypatch, torch.device(current_platform.device_type), num_models=2
    )
    yield run
    run.state.stop_async_loop()


def test_async_rearrange_handles_heterogeneous_model_topologies(
    eplb_group, monkeypatch
):
    """Each model is planned with its own expert and group counts."""
    device = torch.device(current_platform.device_type)
    topologies = [(6, 4), (8, 6)]
    models = [
        ExpertModel([[torch.zeros(physical, 1, device=device)]], logical, physical)
        for physical, logical in topologies
    ]
    plans = []
    rebalance_experts = EplbPolicyProcess.rebalance_experts

    def recorded_rebalance_experts(process, stats, placement):
        plans.append((stats.num_replicas, stats.num_groups))
        return rebalance_experts(process, stats, placement)

    monkeypatch.setattr(
        EplbPolicyProcess, "rebalance_experts", recorded_rebalance_experts
    )
    state = make_eplb_state(models, device)
    start_async_rearrangement(state)
    finish_async_cycle(state)
    state.stop_async_loop()
    assert plans == topologies


def test_async_rearrangement_interval_starts_after_last_layer_commit(async_eplb):
    """An async cycle longer than step_interval must not start the next
    rearrangement in the step its last layer commits.
    """
    state = async_eplb.state
    start_async_rearrangement(state)
    # Shorter than the cycle, which applies one of its four layers per step.
    state.expert_rearrangement_step_interval = 2
    finish_async_cycle(state)
    assert state.expert_rearrangement_step == 0

    state.step()
    assert not async_layers_pending(state)
    state.step()
    assert async_layers_pending(state)
    state.expert_rearrangement_step_interval = 1000
    finish_async_cycle(state)


@pytest.mark.parametrize("running_job_fails", [False, True])
def test_reset_drops_the_running_and_the_queued_job(
    async_eplb, monkeypatch, running_job_fails
):
    """A reset does not wait for a job that is blocked on a failed peer.

    It does not cancel the queued job either, because a peer may wait for it. The
    running job is never applied, and its late error is ignored. The queued job
    does not plan or transfer. Neither joins a collective of the new group.
    """
    run = async_eplb
    if running_job_fails:
        run.fail_transfer.add((0, 0))
    run.gated.add((0, 0))
    start_async_rearrangement(run.state)
    assert run.at_gate.wait(ASYNC_JOB_TIMEOUT_S)
    reset_eplb_async_state(run.state)
    start_async_rearrangement(run.state)
    reset_eplb_async_state(run.state)
    assert not async_layers_pending(run.state)
    rebuilt = dist.new_group([0], backend="gloo")
    monkeypatch.setattr(async_worker.get_eplb_group(), "cpu_group", rebuilt)
    all_reduce = MagicMock(wraps=async_worker.cpu_all_reduce_)
    monkeypatch.setattr(async_worker, "cpu_all_reduce_", all_reduce)

    start_async_rearrangement(run.state)
    run.gate.set()
    finish_async_cycle(run.state)
    cycle = [(m, layer) for m in range(2) for layer in range(2)]
    assert run.applied == cycle
    assert run.transfers == [(0, 0)] + cycle
    assert run.num_plans == 3
    # One vote before each transfer, and one after each apply.
    assert all_reduce.call_count == 2 * len(cycle)
    assert_placements_match_applied(run)


@pytest.mark.parametrize(
    "fails,num_applied",
    [
        ("transfer", 1),
        ("apply", 0),
        ("apply", 2),
        ("apply", 3),
        # The event after an apply. Queued device errors surface here too.
        ("event", 2),
        # The event of the first job, before any apply.
        ("event", -1),
    ],
)
def test_failure_stops_the_cycle_until_a_reset(
    async_eplb, monkeypatch, fails, num_applied
):
    """A rank whose apply failed still submits the next job, because its peers do.
    The vote before that job fails, so no rank transfers its layer.
    """
    run = async_eplb
    runner = run.state.async_runner
    cycle = [(m, layer) for m in range(2) for layer in range(2)]
    with monkeypatch.context() as m:
        if fails == "event":
            failing = MagicMock()
            failing.record.side_effect = RuntimeError("injected event failure")
            events = [torch.Event() for _ in range(num_applied + 1)] + [failing]
            m.setattr(torch, "Event", MagicMock(side_effect=events))
        else:
            getattr(run, f"fail_{fails}").add(cycle[num_applied])
        with pytest.raises(RuntimeError, match=r"EP ranks \[0\] failed") as exc_info:
            start_async_rearrangement(run.state)
            finish_async_cycle(run.state)
    failure = exc_info.value.__cause__
    error = failure.__cause__
    assert f"injected {fails} failure" in str(error)
    apply_failed = fails != "transfer" and num_applied >= 0
    assert runner.apply_error is (error if apply_failed else None)
    assert run.transfers == cycle[: num_applied + 1]
    # Only some ranks run the step after a failed forward, so it must raise
    # before any collective. A drain on a failed runner must raise too.
    all_reduce = MagicMock(wraps=eplb_state_module.all_reduce)
    monkeypatch.setattr(eplb_state_module, "all_reduce", all_reduce)
    for resume in (lambda: run.state.step(log_stats=True), run.state.drain_async):
        with pytest.raises(RuntimeError, match=r"EP ranks \[0\] failed") as exc_info:
            resume()
        assert exc_info.value.__cause__ is failure
    all_reduce.assert_not_called()

    if not apply_failed:
        reset_eplb_async_state(run.state)
        start_async_rearrangement(run.state)
        finish_async_cycle(run.state)
        assert_placements_match_applied(run)


def test_reset_keeps_a_failed_policy_process_failing(async_eplb):
    """Nothing restarts a failed policy process, so EPLB cannot plan. The next
    rearrangement after a reset must raise, not look healthy.
    """
    state = async_eplb.state
    state.policy_process._process.kill()
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"EP ranks \[0\] failed") as exc_info:
            start_async_rearrangement(state)
            finish_async_cycle(state)
        assert isinstance(exc_info.value.__cause__.__cause__, EplbPolicyProcessError)
        reset_eplb_async_state(state)


def test_fault_tolerance_retry_fails_after_a_failed_apply(async_eplb):
    """After a failed apply, the ranks' placements may differ, and nothing restores
    them. Every retry must fail, or the outputs would be wrong.
    """
    run = async_eplb
    config = VllmConfig(
        model_config=moe_model_config(0),
        parallel_config=ParallelConfig(all2all_backend="nixl_ep"),
    )
    worker = Worker(config, 0, 0, "", is_driver_worker=True)
    worker.model_runner = GPUModelRunner(config, run.state.device)
    worker.model_runner.eplb_state = run.state
    sentinel = WorkerSentinel(worker)
    store = dist.TCPStore("127.0.0.1", 0, is_master=True)
    request = FaultToleranceRequest(
        "retry",
        {
            "dp_master_ip": "127.0.0.1",
            "recovery_store_port": store.port,
            "recovery_round": 0,
            "dp_group_rank": 0,
            "dp_group_size": 1,
        },
    )
    sentinel.retry(request)

    run.fail_apply.add((0, 0))
    with pytest.raises(RuntimeError, match=r"EP ranks \[0\] failed"):
        start_async_rearrangement(run.state)
        finish_async_cycle(run.state)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="restart") as exc_info:
            sentinel.retry(request)
        assert "injected apply failure" in str(exc_info.value.__cause__)


def test_probe_fails_when_its_eplb_step_fails_to_apply(async_eplb, monkeypatch):
    """The `/health_generate` probe runs a dummy batch, which can apply a layer. If
    that apply fails, the probe must fail. The forward needs a loaded model, so
    this dummy batch runs only its EPLB step.
    """
    run = async_eplb
    config = VllmConfig(model_config=moe_model_config(0))
    worker = Worker(config, 0, 0, "", is_driver_worker=True)
    worker.model_runner = GPUModelRunner(config, run.state.device)
    worker.model_runner.eplb_state = run.state
    worker.model_runner.decode_query_len = 1  # Set by load_model().
    monkeypatch.setattr(
        worker.model_runner,
        "_dummy_run",
        lambda *args, **kwargs: run.state.step(is_dummy=True),
    )
    run.fail_apply.add((0, 0))
    start_async_rearrangement(run.state)
    deadline = time.monotonic() + ASYNC_JOB_TIMEOUT_S
    while (error := worker.probe_forward()) is None:
        assert run.state.async_runner.apply_error is None, "a failed apply passed"
        assert time.monotonic() < deadline, "async EPLB job hung"
    assert "failed to apply a layer" in error


@pytest.mark.parametrize("in_flight", [False, True])
def test_shutdown_stops_the_worker_and_reaps_the_policy_process(async_eplb, in_flight):
    """Stopping async EPLB drops the cycle and ends the thread and the process."""
    state = async_eplb.state
    runner, process = state.async_runner, state.policy_process
    # A job stuck on a dead peer must not block interpreter exit.
    assert runner._executor.thread.daemon
    if in_flight:
        state.rearrange(use_last_expert_load=True)
        assert runner._state.job.exception(ASYNC_JOB_TIMEOUT_S) is None
    state.stop_async_loop(timeout=5)
    state.stop_async_loop(timeout=5)
    assert not runner._executor.thread.is_alive()
    assert process._process.poll() is not None
    assert state.async_runner is None
    assert state.policy_process is None
    assert not runner.layers_pending


def test_drain_waits_for_the_submitted_job_and_applies_nothing(async_eplb):
    """A drain waits for the submitted job. It transfers no other layer and applies
    nothing, because a full rearrangement follows.
    """
    run = async_eplb
    run.gated.add((0, 0))
    start_async_rearrangement(run.state)
    assert run.at_gate.wait(ASYNC_JOB_TIMEOUT_S)

    threading.Timer(0.1, run.gate.set).start()
    run.state.drain_async()
    assert run.gate.is_set()
    assert not async_layers_pending(run.state)
    assert run.transfers == [(0, 0)]
    assert run.applied == []
    assert_placements_match_applied(run)
