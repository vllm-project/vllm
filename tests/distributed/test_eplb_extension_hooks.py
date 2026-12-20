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
    EplbState,
    EplbStats,
)
from vllm.distributed.eplb.policy import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.distributed.parallel_state import get_eplb_group
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform, PlatformEnum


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
    if use_async:
        with closing(EplbPolicyProcess(Policy())) as policy_process:
            plan = _plan(None, policy_process, published_stats, current, False, 4)
            result = plan.new_physical_to_logical_map
    else:
        result = Policy().rebalance_experts(published_stats, current)
    default_state = EplbState(ParallelConfig(), torch.device("cpu"))
    assert isinstance(default_state.policy, DefaultEplbPolicy)
    expected = default_state.policy.rebalance_experts(published_stats, current)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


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
        mapping = torch.arange(4).repeat(2).reshape(1, 8)
        weight = torch.arange(16).reshape(4, 2, 2).float()
        original_mapping, original_weight = mapping.clone(), weight.clone()
        group = get_eplb_group()
        completed = threading.Event()
        stop = threading.Event()
        results = []
        errors = []

        def transfer():
            try:
                result = transfer_layer_to_buffer(
                    None,
                    plan=None,
                    policy=policy_process,
                    eplb_stats=EplbStats(torch.tensor([[13, 3, 4, 3]]), 8, 1, 1, 2),
                    physical_to_logical_map=mapping,
                    migration_batching=False,
                    layer_idx=0,
                    model_name="model0",
                    expert_weights=[[weight]],
                    expert_buffer=[torch.empty_like(weight)],
                    communicator=TorchDistGlooStagedEplbCommunicator(group.cpu_group),
                    ep_group=group.device_group,
                    ep_cpu_group=group.cpu_group,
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
            with closing(EplbPolicyProcess(policy)) as policy_process:
                torch.distributed.barrier(group=group.cpu_group)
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
                        # As in EplbState.stop_async_loop(), stop first.
                        if reason in ("reset", "shutdown"):
                            stop.set()
                        if reason == "shutdown":
                            policy_process.close()
                        else:
                            connection.sendall(b"g")
                assert completed.wait(20)
                worker.join(timeout=1)
                assert not worker.is_alive()
                torch.testing.assert_close(mapping, original_mapping)
                torch.testing.assert_close(weight, original_weight)
                if reason != "planner_error":
                    assert not errors, errors
                    # A stop on one rank stops the transfer on every rank.
                    assert (results[0] is None) == (reason != "slow"), results
                elif rank == 1:
                    assert len(errors) == 1, errors
                    assert isinstance(errors[0].__cause__, EplbPolicyProcessError)
                else:
                    assert len(errors) == 1, errors
                    assert "EP ranks [1] failed" in str(errors[0])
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
