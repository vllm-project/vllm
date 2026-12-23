# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import os
import socket
import sys
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from unittest.mock import MagicMock

import pytest
import torch
from transformers import LlamaConfig

import vllm.config.parallel as parallel_config_module
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.eplb.async_worker import (
    _transfer_cycle,
    run_rebalance_experts,
    transfer_run_periodically,
)
from vllm.distributed.eplb.eplb_communicator import TorchDistGlooStagedEplbCommunicator
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
    EplbStats,
    compute_logical_maps,
)
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent
from vllm.distributed.eplb.policy import CovarianceEplbPolicy, DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.distributed.eplb.rebalance_execute import AsyncEplbLayerResult, transfer_layer
from vllm.distributed.parallel_state import get_ep_group, get_eplb_group
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform, PlatformEnum
from vllm.v1.worker.sentinel.eplb_redistribute import reset_eplb_async_state


class _Platform(Platform):
    _enum = PlatformEnum.OOT

    @classmethod
    def supports_eplb(cls):
        return True

    @classmethod
    def check_and_update_eplb_config(cls, parallel_config):
        config = parallel_config.eplb_config
        if config.policy is None:
            config.policy = "custom"
        if config.policy != "custom" or config.communicator not in (
            None,
            "custom_comm",
        ):
            raise ValueError("unsupported custom EPLB configuration")
        config.communicator = "custom_comm"


@pytest.mark.parametrize(
    "policy, communicator", [(None, None), ("custom", None), ("custom", "custom_comm")]
)
def test_platform_can_validate_out_of_tree_names(monkeypatch, policy, communicator):
    monkeypatch.setattr(parallel_config_module, "current_platform", _Platform())
    config = ParallelConfig(
        enable_eplb=True,
        enable_expert_parallel=True,
        tensor_parallel_size=2,
        distributed_executor_backend="uni",
        eplb_config=EPLBConfig(policy=policy, communicator=communicator),
    )
    assert config.eplb_config.policy == "custom"
    assert config.eplb_config.communicator == "custom_comm"


@pytest.mark.parametrize("field_name", ["policy", "communicator"])
def test_builtin_platform_rejects_unknown_names(field_name):
    config = ParallelConfig(eplb_config=EPLBConfig(**{field_name: "unknown"}))
    with pytest.raises(ValueError, match=f"Unknown EPLB {field_name}"):
        Platform.check_and_update_eplb_config(config)


def test_platform_can_reject_eplb_even_on_cuda(monkeypatch):
    class UnsupportedCuda(Platform):
        _enum = PlatformEnum.CUDA

        @classmethod
        def supports_eplb(cls):
            return False

    monkeypatch.setattr(parallel_config_module, "current_platform", UnsupportedCuda())
    with pytest.raises(ValueError, match="not supported on this platform"):
        ParallelConfig(
            enable_eplb=True,
            tensor_parallel_size=2,
            distributed_executor_backend="uni",
        )


def test_xpu_preserves_eplb_and_xccl_auto_selection():
    class XpuPlatform(Platform):
        _enum = PlatformEnum.XPU

    config = ParallelConfig()
    assert XpuPlatform.supports_eplb()
    XpuPlatform.check_and_update_eplb_config(config)
    assert config.eplb_config.communicator == "torch_xccl"
    assert config.eplb_config.policy == "default"


@pytest.mark.parametrize(
    "communicator, use_async",
    [
        ("torch_gloo", True),
        ("torch_xccl", True),
        ("nixl", True),
        ("torch_nccl", False),
        ("pynccl", False),
    ],
)
def test_explicit_builtin_communicator_is_preserved(communicator, use_async):
    config = ParallelConfig(
        eplb_config=EPLBConfig(communicator=communicator, use_async=use_async)
    )
    Platform.check_and_update_eplb_config(config)
    assert config.eplb_config.communicator == communicator


@pytest.mark.parametrize("communicator", ["torch_nccl", "pynccl"])
def test_async_nccl_restrictions_remain(communicator):
    config = ParallelConfig(eplb_config=EPLBConfig(communicator=communicator))
    with pytest.raises(ValueError, match="incompatible with async EPLB"):
        Platform.check_and_update_eplb_config(config)


def test_llm_rejects_async_nccl_communicator(vllm_runner, monkeypatch, tmp_path):
    """Reject an invalid async communicator before loading model weights."""

    class BuiltinPlatform(Platform):
        _enum = PlatformEnum.CUDA

    monkeypatch.setattr(parallel_config_module, "current_platform", BuiltinPlatform())
    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    ).save_pretrained(tmp_path)
    eplb_config = EPLBConfig(communicator="torch_nccl")
    with pytest.raises(ValueError, match="incompatible with async EPLB"):
        vllm_runner(
            str(tmp_path),
            max_model_len=32,
            skip_tokenizer_init=True,
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            enable_eplb=True,
            distributed_executor_backend="uni",
            eplb_config=eplb_config,
        )


@pytest.mark.parametrize("interval", [0, -1])
def test_balancedness_interval_must_be_positive(interval):
    with pytest.raises(ValueError, match="log_balancedness_interval"):
        EPLBConfig(log_balancedness_interval=interval)


@pytest.fixture
def cpu_group(tmp_path):
    config = VllmConfig()
    config.parallel_config.enable_eplb = True
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{tmp_path}/store",
            backend="gloo",
        )
        initialize_model_parallel(backend="gloo")
        try:
            yield get_ep_group().cpu_group
        finally:
            cleanup_dist_env_and_memory()


class _ExpertModel(torch.nn.Module):
    """Small real expert weight owner for control-plane and transfer checks."""

    def __init__(self, num_local):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(4 * num_local).reshape(num_local, 2, 2).float(), False
        )
        self.expert_weights = [[self.weight]]
        self.num_expert_groups = 1


class _ModelState(EplbModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_commit = False
        self.committed_layers = []
        self.committed_maps = []

    def _commit_eplb_maps_for_layer(self, target, layer):
        super()._commit_eplb_maps_for_layer(target, layer)
        assert self.pending_result is not None
        assert not self.pending_result.consumed_event._recorded.is_set()
        if self.fail_commit:
            raise RuntimeError("device commit failed")
        self.committed_layers.append(layer)
        self.committed_maps.append(self.physical_to_logical_map.clone())

    def _commit_eplb_maps(self, new_physical_to_logical_map):
        super()._commit_eplb_maps(new_physical_to_logical_map)
        self.committed_layers.extend(range(self.model.num_moe_layers))
        self.committed_maps.append(self.physical_to_logical_map.clone())


class _State(EplbState):
    model_state_cls = _ModelState

    def __init__(self, policy=None, device="cpu"):
        self.selected_policy = policy or DefaultEplbPolicy()
        super().__init__(ParallelConfig(), torch.device(device))

    def create_policy(self):
        return self.selected_policy


def _make_model_state(cpu_group, mapping, window_size=4):
    model = _ExpertModel(mapping.size(1) // cpu_group.size())
    model.num_moe_layers = len(mapping)
    for _ in range(1, len(mapping)):
        model.expert_weights.append([model.weight.detach().clone()])
    model.num_logical_experts = int(mapping.max()) + 1
    model.num_physical_experts = mapping.size(1)
    logical, replicas = compute_logical_maps(mapping, model.num_logical_experts)
    loads = torch.zeros_like(mapping)
    return _State.model_state_cls(
        physical_to_logical_map=mapping,
        physical_to_logical_map_buffer=mapping,
        logical_to_physical_map=logical,
        logical_replica_count=replicas,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=loads.new_zeros(window_size, *mapping.shape),
        last_expert_load=torch.ones_like(replicas),
        model_name="expert-test",
        model=model,
        expert_buffer=[torch.empty_like(model.weight)],
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=TorchDistGlooStagedEplbCommunicator(cpu_group),
    )


@pytest.fixture
def model_state(cpu_group):
    return _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))


@pytest.mark.parametrize("use_async", [False, True])
def test_policy_receives_extended_stats_without_losing_inputs(model_state, use_async):
    """Custom inputs survive direct calls and async subprocess planning."""
    worker_pid = os.getpid()

    @dataclass
    class Stats(EplbStats):
        metadata: tuple[int, ...] = ()

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            assert (os.getpid() != worker_pid) is use_async
            assert isinstance(stats, Stats)
            assert stats.metadata == (3, 7)
            assert stats.global_expert_load_window.device.type == "cpu"
            torch.testing.assert_close(stats.global_expert_load_window, loads)
            return super().rebalance_experts(stats, old_global_expert_indices)

    loads = torch.tensor([[13, 3, 4, 3]])
    current = torch.tensor([[0, 1, 2, 3, 0, 1]])
    device = "cpu"
    if use_async and (current_platform.is_cuda_alike() or current_platform.is_xpu()):
        device = current_platform.device_type
    published_stats = Stats(loads.to(device), 6, 1, 1, 2, metadata=(3, 7))
    state = _State(Policy())
    if use_async:
        model_state.eplb_stats = published_stats
        with closing(EplbPolicyProcess(state.policy)) as state.policy_process:
            result = run_rebalance_experts(model_state, state, current, None)
    else:
        result = state.policy.rebalance_experts(published_stats, current)
    default_state = EplbState(ParallelConfig(), torch.device("cpu"))
    assert isinstance(default_state.policy, DefaultEplbPolicy)
    expected = default_state.policy.rebalance_experts(published_stats, current)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fail_commit", [False, True])
def test_async_commit_updates_maps_before_buffer_acknowledgement(
    model_state, fail_commit
):
    model_state.fail_commit = fail_commit
    target = torch.tensor([[1, 0, 3, 2]])
    original = model_state.model.weight.detach().clone()
    metadata = transfer_layer(
        old_layer_indices=model_state.physical_to_logical_map[0],
        new_layer_indices=target[0],
        expert_weights=model_state.model.expert_weights[0],
        expert_weights_buffer=model_state.expert_buffer,
        communicator=model_state.communicator,
        ep_group=get_ep_group().device_group,
        stream=None,
        is_profile=False,
    )
    result = AsyncEplbLayerResult(0, target[0], metadata, CpuGpuEvent())
    model_state.pending_result = result
    model_state.rebalanced = True
    if fail_commit:
        with pytest.raises(RuntimeError, match="commit failed"):
            model_state._move_to_workspace(0)
    else:
        model_state._move_to_workspace(0)
    torch.testing.assert_close(model_state.model.weight, original[[1, 0, 3, 2]])
    torch.testing.assert_close(model_state.physical_to_logical_map, target)
    if fail_commit:
        assert model_state.committed_layers == []
        assert model_state.pending_result is result
        assert not result.consumed_event._recorded.is_set()
    else:
        assert model_state.committed_layers == [0]
        torch.testing.assert_close(model_state.committed_maps[0], target)
        assert model_state.pending_result is None
        assert result.consumed_event._recorded.is_set()


@pytest.fixture
def covariance_policy():
    return CovarianceEplbPolicy()


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def covariance_state(cpu_group, monkeypatch, request, covariance_policy):
    # CPU has no device event implementation. Keep the real host handoff.
    monkeypatch.setattr(torch, "Event", MagicMock())
    state = _State(covariance_policy)
    state.is_async = request.param
    state.expert_load_window_size = 4
    state.expert_rearrangement_step_interval = 2
    if state.is_async:
        state.policy_process = EplbPolicyProcess(state.policy)
        state.async_worker = threading.Thread(
            target=transfer_run_periodically, args=(state, None)
        )
        state.async_worker.start()
    try:
        yield state
    finally:
        state.stop_async_loop()


def test_covariance_preserves_fallback_window(covariance_state, cpu_group, model_state):
    state = covariance_state
    # The extra replica sends this model through the aggregate-load fallback.
    fallback = _make_model_state(cpu_group, torch.tensor([[0, 1, 2, 0]]))
    state.model_states["draft"] = fallback
    if not state.is_async:
        state.model_states["target"] = model_state
    for hits in range(1, 6 if state.is_async else 5):
        fallback.expert_load_pass.fill_(hits)
        state.step()
        if state.is_async and hits == 2:
            _wait_for(lambda: fallback.pending_result is not None)

    expected = [5, 2, 3, 4] if state.is_async else [1, 2, 3, 4]
    assert fallback.expert_load_window[:, 0, 0].tolist() == expected
    total = sum(expected)
    assert fallback.last_expert_load.tolist() == [[2 * total, total, total]]


class _RotateExperts(CovarianceEplbPolicy):
    """Force a non-self-inverse move on one rank, leaving other layers alone."""

    def rebalance_experts(self, stats, old_global_expert_indices=None):
        target = old_global_expert_indices.clone()
        target[0, :3] = target[0, :3].roll(1)
        return target


@pytest.mark.parametrize(
    "covariance_policy", [CovarianceEplbPolicy(), _RotateExperts()]
)
def test_covariance_sliding_window_follows_swaps(covariance_state, cpu_group):
    state = covariance_state
    initial = torch.tensor([[2, 0, 3, 1], [3, 1, 0, 2]])
    ms = _make_model_state(cpu_group, initial.clone())
    state.model_states["target"] = ms
    history = torch.zeros_like(ms.expert_load_window)
    cursor = 0

    @torch.inference_mode()
    def record(step, dummy=False):
        nonlocal cursor
        # Keep the reference in logical order, independent of the live ring.
        hits = torch.arange(8).reshape(2, 4) + 10 * step
        ms.expert_load_pass.copy_(hits.gather(1, ms.physical_to_logical_map))
        history[cursor] = 0 if dummy else hits
        cursor = (cursor + 1) % len(history)
        state.step(is_dummy=dummy)
        assert state.expert_load_window_step == cursor
        expected = history.gather(2, ms.physical_to_logical_map.expand_as(history))
        assert torch.equal(ms.expert_load_window, expected)

    for cycle in range(3):
        # A dummy step must overwrite a real slot after the ring has wrapped.
        record(4 * cycle + 1, dummy=cycle == 2)
        record(4 * cycle + 2)
        snapshot = history.sum(0)
        if state.is_async:
            for layer in range(2):
                _wait_for(lambda: ms.pending_result is not None)
                record(4 * cycle + 3 + layer)
        if isinstance(state.policy, _RotateExperts):
            initial[0, :3] = initial[0, :3].roll(1)
        assert torch.equal(ms.physical_to_logical_map, initial)
        assert torch.equal(ms.last_expert_load, snapshot)
        assert state.expert_rearrangement_step == 0


@pytest.mark.parametrize(
    "layers, commits, restart, rotate",
    [
        pytest.param([3, 5], {1: (0, 3), 2: (1, 5)}, 8, False, id="noop"),
        pytest.param([5], {1: (0, 2), 10: (0, 5)}, 10, True, id="late-rotation"),
    ],
)
def test_packed_commit_preserves_sliding_window_and_cadence(
    cpu_group, monkeypatch, layers, commits, restart, rotate
):
    # One buffer holds two three-cycles. Gate publication to model a late batch.
    release = threading.Semaphore(0)

    class LocalPacked(TorchDistGlooStagedEplbCommunicator):
        supports_packed = True

        def __init__(self, buffer):
            super().__init__(cpu_group)
            self.buffer = buffer

        def execute_packed(self, plan, expert_weights):
            assert release.acquire(timeout=30)
            for layer, src, peer, row in plan.sends:
                assert peer == 0
                self.buffer[row].copy_(expert_weights[layer][0][src])

    class Policy(CovarianceEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            new = old_global_expert_indices.clone()
            if rotate:
                moved = [0, 1, 2, 4]
                new[moved, :3] = new[moved, :3].roll(1, dims=1)
            return new

    def publish(ms):
        release.release()
        _wait_for(lambda: ms.pending_result is not None)

    monkeypatch.setattr(torch, "Event", torch.cpu.Event)
    state = _State(Policy())
    state.is_async = True
    state.expert_load_window_size = 13
    state.expert_rearrangement_step_interval = 2
    initial = torch.tensor([2, 0, 3, 1, 5, 4])
    for i, count in enumerate(layers):
        ms = _make_model_state(
            cpu_group, initial.repeat(count, 1), state.expert_load_window_size
        )
        ms.communicator = LocalPacked(ms.expert_buffer[0])
        state.model_states[str(i)] = ms

    history = []
    state.async_worker = threading.Thread(
        target=transfer_run_periodically, args=(state, None)
    )
    state.async_worker.start()
    try:
        # The first plan starts at step 0. The next one samples two steps
        # after the serial deadline or the final commit, whichever comes last.
        for step in range(-1, restart + 3):
            if step in commits:
                index, end = commits[step]
                ms = state.model_states[str(index)]
                publish(ms)
                assert ms.pending_result.layer_idx == end - 1
            hits = torch.arange(30).reshape(5, 6) + 100 * (step + 2)
            history.append(hits)
            for ms in state.model_states.values():
                ms.expert_load_pass.copy_(hits.gather(1, ms.physical_to_logical_map))
            state.step()
            if 0 <= step <= restart:
                assert state.expert_rearrangement_step == step % restart

        window = state.expert_load_window_size
        assert state.expert_load_window_step == len(history) % window
        expected = torch.stack(history[-window:]).sum(0)
        for ms in state.model_states.values():
            publish(ms)
            target = initial.repeat(ms.model.num_moe_layers, 1)
            if rotate:
                target[[0, 1, 2, 4], :3] = torch.tensor([3, 2, 0])
            assert torch.equal(ms.physical_to_logical_map, target)
            assert torch.equal(ms.logical_to_physical_map[:, :, 0], target.argsort(1))
            assert torch.equal(ms.last_expert_load, expected[: ms.model.num_moe_layers])
            ms._move_to_workspace(ep_rank=0)
    finally:
        release.release()
        state.stop_async_loop()


@pytest.mark.parametrize(
    "interval, layout, covariance_policy",
    [
        (4, [0, 1, 2, 3], CovarianceEplbPolicy()),
        (5, [0, 1, 2, 3], CovarianceEplbPolicy()),
        (2, [0, 1, 2, 0], _RotateExperts()),
        (2, [0, 1, -1, 3], _RotateExperts()),
    ],
)
def test_covariance_clears_history_after_last_commit(
    covariance_state, cpu_group, model_state, interval, layout
):
    state = covariance_state
    state.expert_rearrangement_step_interval = interval
    target = _make_model_state(cpu_group, torch.tensor([layout]))
    draft = model_state
    state.model_states = {"target": target, "draft": draft}
    for _ in range(interval):
        for ms in state.model_states.values():
            ms.expert_load_pass.fill_(5)
        state.step()
    if state.is_async:
        _wait_for(lambda: target.pending_result is not None)
        target._move_to_workspace(ep_rank=0)
        assert target.expert_load_window.any()
        _wait_for(lambda: draft.pending_result is not None)
        target.expert_load_pass.fill_(9)
        state.step()
    assert not target.expert_load_window.any()
    sliding = interval < state.expert_load_window_size
    assert draft.expert_load_window.sum() == (40 if sliding else 0)
    assert state.expert_rearrangement_step == 0


@pytest.mark.parametrize(
    "covariance_state, action",
    [
        (True, "step"),
        (True, "drain"),
        (False, "restore"),
        (False, "resize"),
        (False, "reset"),
    ],
    indirect=["covariance_state"],
)
def test_covariance_invalidates_history(covariance_state, model_state, action):
    state = covariance_state
    config = ParallelConfig()
    state.model_states[hash_config_cached(config)] = model_state
    model_state.expert_load_pass.fill_(7)
    state.step()
    assert model_state.expert_load_window[0].eq(7).all()
    if state.is_async:
        state.rearrange(use_last_expert_load=True)
        assert not model_state.expert_load_window.any()
        _wait_for(lambda: model_state.pending_result is not None)
    model_state.expert_load_pass.fill_(9)
    if action == "step":
        state.step()
    elif action == "drain":
        state.drain_async()
    elif action == "restore":
        state.update_mapping(config, torch.tensor([[1, 0, 3, 2]]))
    elif action == "resize":
        model_state.reset_window_snapshot()
        state.reconfigure_physical_expert_slots(config, 3)
        assert model_state.window_snapshot.shape == (4, 1, 3)
    else:
        reset_eplb_async_state(state)
    assert not model_state.rebalanced
    assert not model_state.expert_load_pass.any()
    assert not model_state.expert_load_window.any()
    assert model_state.window_layers is None


def test_sync_commit_updates_maps_before_device_work(model_state):
    target = torch.tensor([[1, 0, 3, 2]])
    model_state._commit_eplb_maps(target)
    assert model_state.committed_layers == [0]
    torch.testing.assert_close(model_state.committed_maps[0], target)
    torch.testing.assert_close(
        model_state.logical_to_physical_map[0, :, 0], torch.tensor([1, 0, 3, 2])
    )


class _GatedPolicy(DefaultEplbPolicy):
    def __init__(self, endpoint, fail):
        self.endpoint = endpoint
        self.fail = fail

    def rebalance_experts(self, stats, old_global_expert_indices=None):
        if self.endpoint is not None:
            with socket.create_connection(self.endpoint, timeout=20) as connection:
                connection.sendall(b"r")
                assert connection.recv(1) == b"g"
        if self.fail:
            raise ValueError("test planner failed")
        return super().rebalance_experts(stats, old_global_expert_indices)


def _run_coordinated_stop(rank, store, reason, entered_collective, reports):
    torch.set_num_threads(1)
    parallel = ParallelConfig(cpu_distributed_timeout_seconds=10)
    config = VllmConfig(parallel_config=parallel)
    # Create the real control-plane groups without requiring accelerator transfers.
    parallel.enable_eplb = True
    parallel.tensor_parallel_size = 2
    with set_current_vllm_config(config), socket.socket() as listener:
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"file://{store}",
            backend="gloo",
            timeout=timedelta(seconds=30),
        )
        initialize_model_parallel(tensor_model_parallel_size=2, backend="gloo")
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(20)
        policy = _GatedPolicy(
            listener.getsockname() if rank == 1 else None,
            fail=rank == 1 and reason == "planner_error",
        )
        state = _State(policy)
        state.is_async = True
        mapping = torch.arange(4).repeat(2).reshape(1, 8)
        model = _make_model_state(get_eplb_group().cpu_group, mapping)
        model.rebalanced = True
        model.eplb_stats = EplbStats(torch.tensor([[13, 3, 4, 3]]), 8, 1, 1, 2)
        state.model_states["test"] = model
        if reason == "reset":
            draft = _make_model_state(get_eplb_group().cpu_group, mapping)
            draft.rebalanced = True
            draft.eplb_stats = model.eplb_stats
            state.model_states["draft"] = draft
        original_mapping = model.physical_to_logical_map.clone()
        weights = model.model.weight.detach().clone()
        completed = threading.Event()
        errors = []

        def transfer():
            try:
                _transfer_cycle(
                    state, None, False, state.ft_reset_epoch, get_eplb_group().cpu_group
                )
            except Exception as error:
                errors.append(error)
            finally:
                completed.set()

        try:
            with closing(EplbPolicyProcess(policy)) as state.policy_process:
                torch.distributed.barrier(group=get_eplb_group().cpu_group)
                worker = threading.Thread(target=transfer, daemon=True)
                worker.start()
                if rank == 0:
                    deadline = time.monotonic() + 20
                    while not entered_collective.is_set():
                        frame = sys._current_frames().get(worker.ident)
                        while frame is not None:
                            if frame.f_code.co_name == "all_reduce":
                                entered_collective.set()
                                break
                            frame = frame.f_back
                        if entered_collective.is_set():
                            break
                        assert not completed.wait(0.001)
                        assert time.monotonic() < deadline
                else:
                    with listener.accept()[0] as connection:
                        assert connection.recv(1) == b"r"
                        assert entered_collective.wait(20)
                        if reason == "reset":
                            state.ft_reset_epoch += 1
                            for cancelled_model in state.model_states.values():
                                cancelled_model.rebalanced = False
                            connection.sendall(b"g")
                        elif reason == "shutdown":
                            state.async_worker_stop.set()
                            state.policy_process.close()
                        else:
                            connection.sendall(b"g")
                assert completed.wait(20)
                worker.join(timeout=1)
                assert not worker.is_alive()
                torch.testing.assert_close(
                    model.physical_to_logical_map, original_mapping
                )
                torch.testing.assert_close(model.model.weight, weights)
                assert model.pending_result is None
                assert model.num_committed_layers == 0
                if reason == "planner_error":
                    assert len(errors) == 1, errors
                    assert isinstance(errors[0], EplbPolicyProcessError), errors
                    assert model.rebalanced
                    state.async_worker_fatal_error = errors[0]
                    state.expert_rearrangement_step_interval = 3000
                    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
                        state.step(is_dummy=True)
                else:
                    assert not errors, errors
                    assert not model.rebalanced
                    assert all(
                        not cancelled_model.rebalanced
                        for cancelled_model in state.model_states.values()
                    )
                reports.put(rank)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("reason", ["reset", "planner_error", "shutdown"])
def test_async_policy_cancellation_is_coordinated_across_ranks(
    tmp_path, monkeypatch, reason
):
    """A slow or failed planner still joins a peer already waiting in Gloo."""
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    context = multiprocessing.get_context("spawn")
    entered_collective = context.Event()
    reports = context.Queue()
    workers = [
        context.Process(
            target=_run_coordinated_stop,
            args=(rank, str(tmp_path / "store"), reason, entered_collective, reports),
        )
        for rank in range(2)
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=60)
            assert worker.exitcode == 0
        assert sorted(reports.get(timeout=5) for _ in workers) == [0, 1]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)


@pytest.mark.parametrize("in_flight", [False, True])
def test_shutdown_cancels_inflight_and_idle_rebalance(cpu_group, in_flight):
    """Stopping an in-process worker cancels further transfers and reaps the child."""
    state = _State()
    state.is_async = True
    model = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    state.model_states["test"] = model
    process = EplbPolicyProcess(state.policy)
    state.policy_process = process
    worker = threading.Thread(target=transfer_run_periodically, args=(state, None))
    state.async_worker = worker
    worker.start()
    try:
        if in_flight:
            state.rearrange(use_last_expert_load=True)
            deadline = time.monotonic() + 10
            while model.pending_result is None:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        state.stop_async_loop(timeout=5)
        state.stop_async_loop(timeout=5)
        assert not worker.is_alive()
        assert process._process.poll() is not None
        assert state.async_worker is None
        assert state.policy_process is None
        assert not model.rebalanced
        assert model.pending_result is None
    finally:
        state.async_worker_stop.set()
        process.close()
        worker.join(timeout=5)


def test_ft_reset_skips_subsequent_model_planning_and_retired_group(
    cpu_group, monkeypatch
):
    """An epoch bump on model 1 skips model 2 IPC and retired Gloo collectives."""
    calls: list[int] = []

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            calls.append(int(stats.global_expert_load_window.sum().item()))
            return super().rebalance_experts(stats, old_global_expert_indices)

    state = _State(Policy())
    state.is_async = True
    draft = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    target = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    draft.rebalanced = True
    target.rebalanced = True
    draft.eplb_stats = EplbStats(torch.tensor([[5, 1, 1, 1]]), 4, 1, 1, 1)
    target.eplb_stats = EplbStats(torch.tensor([[9, 2, 2, 2]]), 4, 1, 1, 1)
    state.model_states["draft"] = draft
    state.model_states["target"] = target

    original_transfer = draft.communicator.execute

    def reset_mid_transfer():
        original_transfer()
        state.ft_reset_epoch += 1
        draft.rebalanced = False
        target.rebalanced = False
        monkeypatch.setattr(get_eplb_group(), "cpu_group", object())

    draft.communicator.execute = reset_mid_transfer
    _transfer_cycle(
        state, None, False, state.ft_reset_epoch, get_eplb_group().cpu_group
    )
    assert calls == [8]
    assert draft.pending_result is None
    assert target.pending_result is None


def _wait_for(condition) -> None:
    """Turn a hang of the async worker into a failure."""
    deadline = time.monotonic() + 60
    while not condition():
        assert time.monotonic() < deadline, "the async worker did not get there"
        time.sleep(0.005)


@pytest.fixture
def ft_async_eplb(cpu_group, request):
    """Start single-rank async EPLB under fault tolerance on real expert
    weights. Every step() starts a rearrangement unless one is in progress.
    """
    fail = getattr(request, "param", False)

    class Policy(DefaultEplbPolicy):
        """Plans a placement that moves every expert, or fails."""

        def rebalance_experts(self, stats, old_global_expert_indices=None):
            if fail:
                raise ValueError("injected policy failure")
            return old_global_expert_indices.flip(-1)

    state = _State(Policy(), current_platform.device_type)
    if state.device_index is None:
        pytest.skip("async EPLB needs a CUDA or XPU device")
    state.parallel_config.enable_fault_tolerance = True
    state.is_async = True
    model_state = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    state.model_states["test"] = model_state
    state.expert_load_window_size = len(model_state.expert_load_window)
    state.expert_rearrangement_step_interval = 1
    state.start_async_loop()
    yield state, model_state
    state.stop_async_loop()


def _fail_next_transfer(model_state, before_failing=lambda: None):
    """Make the worker's next expert transfer raise the returned error."""
    failure = RuntimeError("injected transfer failure")
    communicator = model_state.communicator
    execute = communicator.execute

    def fail():
        communicator.execute = execute
        before_failing()
        raise failure

    communicator.execute = fail
    return failure


def _complete_rearrangement(state, model_state):
    """Start a rearrangement and apply it to the expert weights."""
    weights = model_state.model.weight.detach().clone()
    placement = model_state.physical_to_logical_map.clone()
    state.step()
    _wait_for(lambda: model_state.pending_result is not None)
    state.step()
    torch.testing.assert_close(model_state.physical_to_logical_map, placement.flip(-1))
    assert torch.equal(model_state.model.weight, weights.flip(0))


def test_fault_tolerance_recovers_async_eplb_after_worker_failure(ft_async_eplb):
    """Under fault tolerance a worker failure must reach step(), or EPLB stalls
    silently with every rank waiting for the failed layer. The worker thread
    survives, so after the FT reset the next rearrangement runs to completion.
    """
    state, model_state = ft_async_eplb
    failure = _fail_next_transfer(model_state)
    state.step()
    _wait_for(lambda: state.async_worker_recoverable_error is not None)
    with pytest.raises(RuntimeError) as exc_info:
        state.step()
    assert exc_info.value.__cause__ is failure

    reset_eplb_async_state(state)
    assert state.async_worker_recoverable_error is None
    _complete_rearrangement(state, model_state)


def test_fault_tolerance_reset_drops_the_late_error_of_a_running_async_eplb_cycle(
    ft_async_eplb,
):
    """FT recovery does not wait for a transfer cycle blocked on a failed peer.
    The cycle ends after the reset with an error, which must not fault the
    recovered engine at its next rearrangement.
    """
    state, model_state = ft_async_eplb
    blocked, release = threading.Event(), threading.Event()

    def block():
        blocked.set()
        release.wait()

    _fail_next_transfer(model_state, block)
    state.step()
    try:
        assert blocked.wait(60)
        reset_eplb_async_state(state)
    finally:
        release.set()

    _complete_rearrangement(state, model_state)
    assert state.async_worker_recoverable_error is None


@pytest.mark.parametrize("wait_fails", [False, True], ids=["queued", "wait-fails"])
def test_async_eplb_keeps_original_rearrangement_epoch(
    cpu_group, monkeypatch, caplog, wait_fails
):
    """A reset invalidates a queued signal and suppresses its late wait error."""
    waiting, release = threading.Event(), threading.Event()
    plans = []

    class FailingDeviceEvent(torch.Event):
        def wait(self, stream=None):
            super().wait(stream)
            if not waiting.is_set():
                waiting.set()
                assert release.wait(10)
                raise RuntimeError("injected device wait failure")

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            plans.append(stats)
            return old_global_expert_indices.flip(-1)

    if wait_fails:
        monkeypatch.setattr(torch, "Event", FailingDeviceEvent)
    state = _State(Policy())
    state.parallel_config.enable_fault_tolerance = True
    state.is_async = True
    model = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    state.model_states["test"] = model
    state.expert_load_window_size = len(model.expert_load_window)
    state.expert_rearrangement_step_interval = 1
    worker = threading.Thread(target=transfer_run_periodically, args=(state, None))
    try:
        state.step()
        if wait_fails:
            worker.start()
            assert waiting.wait(10)
        reset_eplb_async_state(state)
        if wait_fails:
            release.set()
            expected_log = "continuing under fault tolerance"
        else:
            worker.start()
            expected_log = "coordinated stop"
        _wait_for(lambda: expected_log in caplog.text)
        _complete_rearrangement(state, model)
        assert len(plans) == 1
    finally:
        release.set()
        state.async_worker_stop.set()
        if worker.ident is not None:
            worker.join(timeout=10)
            assert not worker.is_alive()


@pytest.mark.parametrize("ft_async_eplb", [True], indirect=True, ids=["policy_fails"])
def test_fault_tolerance_reset_keeps_the_error_that_ended_the_async_eplb_worker(
    ft_async_eplb,
):
    """A policy process failure ends the worker thread even under fault
    tolerance, and nothing restarts it. Every FT reset must keep the error, so
    step() raises it at the next rearrangement instead of reporting a healthy
    EPLB with no worker.
    """
    state, _ = ft_async_eplb
    state.step()
    _wait_for(lambda: state.async_worker_fatal_error is not None)
    for _ in range(2):
        reset_eplb_async_state(state)
        state.step()
        with pytest.raises(RuntimeError) as exc_info:
            state.step()
        assert isinstance(exc_info.value.__cause__, EplbPolicyProcessError)
