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

import pytest
import torch
from transformers import LlamaConfig

import vllm.config.parallel as parallel_config_module
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig
from vllm.distributed import (
    cleanup_dist_env_and_memory,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.distributed.eplb.async_worker import _plan, transfer_layer_to_buffer
from vllm.distributed.eplb.eplb_communicator import TorchDistGlooStagedEplbCommunicator
from vllm.distributed.eplb.eplb_state import (
    EplbModelState,
    EplbState,
    EplbStats,
    compute_logical_maps,
)
from vllm.distributed.eplb.policy import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.distributed.eplb.rebalance_execute import transfer_layer
from vllm.distributed.parallel_state import get_ep_group, get_eplb_group
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform, PlatformEnum
from vllm.v1.fault_tolerance.utils import FaultToleranceRequest
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.sentinel.eplb_redistribute import reset_eplb_async_state
from vllm.v1.worker.sentinel.gpu_worker_sentinel import WorkerSentinel

from .eplb_utils import moe_model_config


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

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.arange(16).reshape(4, 2, 2).float(), False
        )
        self.expert_weights = [[self.weight]]
        self.num_moe_layers = 1
        self.num_logical_experts = 4
        self.num_physical_experts = 4
        self.num_expert_groups = 1


class _ModelState(EplbModelState):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fail_commit = False
        self.committed_layers = []
        self.committed_maps = []

    def _commit_eplb_maps_for_layer(self, target, layer):
        super()._commit_eplb_maps_for_layer(target, layer)
        if self.fail_commit:
            raise RuntimeError("device commit failed")
        self.committed_layers.append(layer)
        self.committed_maps.append(self.physical_to_logical_map.clone())

    def _commit_eplb_maps(self, target):
        super()._commit_eplb_maps(target)
        self.committed_layers.extend(range(self.model.num_moe_layers))
        self.committed_maps.append(self.physical_to_logical_map.clone())


class _State(EplbState):
    model_state_cls = _ModelState

    def __init__(self, policy=None, device="cpu"):
        self.selected_policy = policy or DefaultEplbPolicy()
        super().__init__(ParallelConfig(), torch.device(device))

    def create_policy(self):
        return self.selected_policy


def _make_model_state(cpu_group, mapping):
    model = _ExpertModel()
    logical, replicas = compute_logical_maps(mapping, 4)
    loads = torch.zeros(1, 4, dtype=torch.int64)
    return _State.model_state_cls(
        physical_to_logical_map=mapping,
        physical_to_logical_map_buffer=mapping,
        logical_to_physical_map=logical,
        logical_replica_count=replicas,
        expert_load_pass=loads,
        expert_load_pass_buffer=loads,
        expert_load_window=torch.zeros(4, 1, 4, dtype=torch.int64),
        last_expert_load=torch.ones(1, 4, dtype=torch.int64),
        model_name="expert-test",
        model=model,
        expert_buffer=[torch.empty_like(model.weight)],
        device_index=None,
        communicator=TorchDistGlooStagedEplbCommunicator(cpu_group),
    )


@pytest.fixture
def model_state(cpu_group):
    return _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))


@pytest.mark.parametrize("use_async", [False, True])
def test_policy_receives_extended_stats_without_losing_inputs(use_async):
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
        with closing(EplbPolicyProcess(state.policy)) as state.policy_process:
            plan = _plan(None, state.policy_process, published_stats, current, False, 4)
            result = plan.new_physical_to_logical_map
    else:
        result = state.policy.rebalance_experts(published_stats, current)
    default_state = EplbState(ParallelConfig(), torch.device("cpu"))
    assert isinstance(default_state.policy, DefaultEplbPolicy)
    expected = default_state.policy.rebalance_experts(published_stats, current)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fail_commit", [False, True])
def test_async_commit_updates_weights_and_maps(model_state, fail_commit):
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
    if fail_commit:
        with pytest.raises(RuntimeError, match="commit failed"):
            model_state._move_to_workspace(0, target[0], metadata)
    else:
        model_state._move_to_workspace(0, target[0], metadata)
    torch.testing.assert_close(model_state.model.weight, original[[1, 0, 3, 2]])
    torch.testing.assert_close(model_state.physical_to_logical_map, target)
    if fail_commit:
        assert model_state.committed_layers == []
    else:
        assert model_state.committed_layers == [0]
        torch.testing.assert_close(model_state.committed_maps[0], target)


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
        original_mapping = model.physical_to_logical_map.clone()
        weights = model.model.weight.detach().clone()
        completed = threading.Event()
        stop = threading.Event()
        results = []
        errors = []

        def transfer():
            try:
                result = transfer_layer_to_buffer(
                    None,
                    plan=None,
                    policy=state.policy_process,
                    eplb_stats=EplbStats(torch.tensor([[13, 3, 4, 3]]), 8, 1, 1, 2),
                    physical_to_logical_map=model.physical_to_logical_map,
                    migration_batching=False,
                    layer_idx=0,
                    expert_weights=model.model.expert_weights,
                    expert_buffer=model.expert_buffer,
                    communicator=model.communicator,
                    ep_group=get_eplb_group().device_group,
                    ep_cpu_group=get_eplb_group().cpu_group,
                    stop=stop,
                    main_stream_done=torch.Event(),
                    error=None,
                )
                results.append(result)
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
                        if reason == "shutdown":
                            state.policy_process.close()
                        else:
                            if reason == "reset":
                                stop.set()
                            connection.sendall(b"g")
                assert completed.wait(20)
                worker.join(timeout=1)
                assert not worker.is_alive()
                torch.testing.assert_close(
                    model.physical_to_logical_map, original_mapping
                )
                torch.testing.assert_close(model.model.weight, weights)
                if reason in ("slow", "reset"):
                    assert not errors, errors
                    # A reset on one rank stops the transfer on every rank.
                    assert (results[0] is None) == (reason == "reset"), results
                elif rank == 1:
                    assert len(errors) == 1, errors
                    assert isinstance(errors[0], EplbPolicyProcessError), errors
                else:
                    assert len(errors) == 1, errors
                    assert "failed on another rank" in str(errors[0])
                reports.put(rank)
        finally:
            cleanup_dist_env_and_memory()


@pytest.mark.parametrize("reason", ["slow", "planner_error", "shutdown", "reset"])
def test_async_policy_cancellation_is_coordinated_across_ranks(
    tmp_path, monkeypatch, reason
):
    """A slow, failed or reset planner still joins a peer already waiting in
    Gloo."""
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
def test_shutdown_stops_the_worker_and_reaps_the_policy_process(cpu_group, in_flight):
    """Stopping async EPLB drops the cycle, ends the thread and reaps the child."""
    state = _State(device=current_platform.device_type)
    if state.device_index is None:
        pytest.skip("async EPLB needs a CUDA or XPU device")
    state.is_async = True
    model = _make_model_state(cpu_group, torch.arange(4).reshape(1, 4))
    state.model_states["test"] = model
    state.start_async_loop()
    runner, process = state.async_runner, state.policy_process
    # A job stuck on a dead peer must not block interpreter exit.
    assert runner._executor.thread.daemon
    if in_flight:
        state.rearrange(use_last_expert_load=True)
        _wait_for(runner._state.job.done)
    state.stop_async_loop(timeout=5)
    state.stop_async_loop(timeout=5)
    assert not runner._executor.thread.is_alive()
    assert process._process.poll() is not None
    assert state.async_runner is None
    assert state.policy_process is None
    assert not runner.cycle_running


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
    _wait_for(state.async_runner._state.job.done)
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
    _wait_for(state.async_runner._state.job.done)
    with pytest.raises(RuntimeError) as exc_info:
        state.step()
    assert exc_info.value.__cause__ is failure
    # Elastic EP must not drain a cycle on a failed runner either.
    for resume in (state.step, state.drain_async):
        with pytest.raises(RuntimeError) as again:
            resume()
        assert again.value.__cause__ is failure

    reset_eplb_async_state(state)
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


@pytest.mark.parametrize("ft_async_eplb", [True], indirect=True, ids=["policy_fails"])
def test_fault_tolerance_reset_keeps_a_failed_policy_process_failing(
    ft_async_eplb,
):
    """Nothing restarts a failed policy process, even under fault tolerance.
    After the FT reset, step() raises at the next rearrangement instead of
    reporting a healthy EPLB that can no longer plan.
    """
    state, _ = ft_async_eplb
    state.step()
    _wait_for(state.async_runner._state.job.done)
    reset_eplb_async_state(state)
    state.step()
    _wait_for(state.async_runner._state.job.done)
    with pytest.raises(RuntimeError) as exc_info:
        state.step()
    assert isinstance(exc_info.value.__cause__, EplbPolicyProcessError)


def test_fault_tolerance_retry_fails_after_a_failed_apply(ft_async_eplb):
    """A layer that failed to apply can leave the ranks with different
    placements. Nothing restores them, so every retry fails instead of serving
    wrong outputs.
    """
    state, model_state = ft_async_eplb
    config = VllmConfig(
        model_config=moe_model_config(0),
        parallel_config=ParallelConfig(all2all_backend="nixl_ep"),
    )
    worker = Worker(config, 0, 0, "", is_driver_worker=True)
    worker.model_runner = GPUModelRunner(config, state.device)
    worker.model_runner.eplb_state = state
    sentinel = WorkerSentinel(worker)
    store = torch.distributed.TCPStore("127.0.0.1", 0, is_master=True)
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

    model_state.fail_commit = True
    state.step()
    _wait_for(state.async_runner._state.job.done)
    state.step()
    with pytest.raises(RuntimeError):
        state.step()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="restart") as exc_info:
            sentinel.retry(request)
        assert "device commit failed" in str(exc_info.value.__cause__)
