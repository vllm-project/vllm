# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import signal
import socket
import struct
import sys
import threading
import time
from contextlib import closing, suppress
from multiprocessing import get_context

import numpy as np
import psutil
import pytest
import torch

from vllm.distributed.eplb.eplb_state import (
    _compute_eplb_load_stats,  # pyright: ignore[reportPrivateUsage]
    compute_logical_maps,
)
from vllm.distributed.eplb.policy import EplbStats, Lpt2dEplbPolicy, PhasedEplbStats
from vllm.distributed.eplb.policy.default import DefaultEplbPolicy
from vllm.distributed.eplb.policy_process import (
    EplbPolicyProcess,
    EplbPolicyProcessError,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "layers, experts, replicas, groups, nodes, ranks",
    [(2, 12, 16, 4, 2, 8), (4, 128, 132, 1, 1, 2), (58, 256, 288, 1, 2, 8)],
)
def test_policy_process_preserves_exact_placements(
    layers, experts, replicas, groups, nodes, ranks
):
    """IPC preserves placement and local-slot retention across planning cycles."""
    generator = torch.Generator().manual_seed(17)
    policy = DefaultEplbPolicy()
    old_map = None
    with closing(EplbPolicyProcess(policy)) as process:
        for load in (
            torch.zeros(layers, experts),
            torch.ones(layers, experts),
            torch.randint(0, 1000, (layers, experts), generator=generator),
        ):
            stats = EplbStats(load, replicas, groups, nodes, ranks)
            expected = policy.rebalance_experts(stats, old_map)
            actual = process.rebalance_experts(stats, old_map)
            assert torch.equal(actual, expected)
            assert actual.device.type == "cpu"
            old_map = actual


class _CountingPolicy(DefaultEplbPolicy):
    def __init__(self):
        self.calls = 0

    def rebalance_experts(self, stats, old_global_expert_indices=None):
        self.calls += 1
        return torch.tensor([os.getpid(), self.calls, torch.get_num_threads()])


class _LockedPolicy(_CountingPolicy):
    def __init__(self, calls=7):
        self.calls = calls
        self.lock = threading.Lock()

    def __getstate__(self):
        return self.calls

    def __setstate__(self, calls):
        self.calls = calls
        self.lock = threading.Lock()

    def rebalance_experts(self, stats, old_global_expert_indices=None):
        with self.lock:
            return super().rebalance_experts(stats, old_global_expert_indices)


def test_policy_process_recreates_private_resources_and_preserves_state():
    """A custom policy recreates its lock without losing its initial CPU state."""
    policy = _LockedPolicy()
    stats = EplbStats(torch.ones(1, 4), 4, 1, 1, 1)
    with closing(EplbPolicyProcess(policy)) as process:
        first = process.rebalance_experts(stats).tolist()
        second = process.rebalance_experts(stats).tolist()
        assert first == [second[0], 8, 1]
        assert second == [first[0], 9, 1]
        assert first[0] != os.getpid()
    assert policy.calls == 7
    assert not psutil.pid_exists(first[0])


def test_policy_process_does_not_initialize_accelerators_or_distributed(monkeypatch):
    """CPU planning must not create an inference device context or process group."""
    from vllm.platforms.interface import Platform, PlatformEnum

    class FakeAcceleratorPlatform(Platform):
        _enum = PlatformEnum.CUDA

    monkeypatch.setattr(
        sys.modules[__name__], "current_platform", FakeAcceleratorPlatform()
    )

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            import vllm.platforms as platforms

            return torch.tensor(
                [
                    torch.cuda.is_initialized(),
                    torch.xpu.is_initialized(),
                    torch.distributed.is_initialized(),
                    not platforms.current_platform.is_cpu(),
                    os.environ.get("VLLM_TARGET_DEVICE") != "cpu",
                ]
            )

    with closing(EplbPolicyProcess(Policy())) as process:
        result = process.rebalance_experts(EplbStats(torch.ones(1, 4), 4, 1, 1, 1))
    assert not result.any()


def test_policy_process_ignores_shadowing_cwd_package(tmp_path, monkeypatch):
    """Launching from a directory with another vllm/ tree keeps parent's sys.path."""
    shadow_pkg = tmp_path / "vllm"
    shadow_pkg.mkdir()
    (shadow_pkg / "__init__.py").write_text(
        'raise RuntimeError("shadowed vllm imported from cwd")\n',
        encoding="utf-8",
    )
    clean_sys_path = [
        p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(tmp_path)
    ]
    monkeypatch.setattr(sys, "path", clean_sys_path)
    monkeypatch.chdir(tmp_path)

    with closing(EplbPolicyProcess(DefaultEplbPolicy())) as process:
        result = process.rebalance_experts(EplbStats(torch.ones(1, 4), 4, 1, 1, 1))
    assert result.shape == (1, 4)


def test_policy_process_ignores_sigint():
    """Terminal Ctrl+C is handled by the parent without killing the planner first."""
    stats = EplbStats(torch.ones(1, 4), 4, 1, 1, 1)
    with closing(EplbPolicyProcess(_CountingPolicy())) as process:
        first = process.rebalance_experts(stats).tolist()
        os.kill(first[0], signal.SIGINT)
        time.sleep(0.05)
        second = process.rebalance_experts(stats).tolist()
        assert second == [first[0], 2, 1]


def test_policy_process_explains_incompatible_policy_before_starting_child():
    policy = _CountingPolicy()
    policy.lock = threading.Lock()  # type: ignore[attr-defined]
    children = {child.pid for child in psutil.Process().children()}
    with pytest.raises(TypeError, match="__getstate__/__setstate__ or __reduce__"):
        EplbPolicyProcess(policy)
    assert {child.pid for child in psutil.Process().children()} == children


def test_policy_process_timeout_includes_blocked_request_send():
    """A stopped child cannot leave a large snapshot blocked in send forever."""
    with closing(EplbPolicyProcess(_CountingPolicy())) as process:
        stats = EplbStats(torch.ones(1, 4), 4, 1, 1, 1)
        pid = process.rebalance_experts(stats)[0].item()
        process._timeout = 0.2
        os.kill(pid, signal.SIGSTOP)
        finished = threading.Event()
        errors = []

        def request():
            try:
                process.rebalance_experts(
                    EplbStats(torch.ones(1, 1024 * 1024), 4, 1, 1, 1)
                )
            except EplbPolicyProcessError as error:
                errors.append(error)
            finally:
                finished.set()

        worker = threading.Thread(target=request, daemon=True)
        worker.start()
        try:
            assert finished.wait(15), "request remained blocked past its IPC budget"
            assert len(errors) == 1 and "timed out" in str(errors[0])
        finally:
            if psutil.pid_exists(pid):
                os.kill(pid, signal.SIGCONT)
            worker.join(timeout=15)
        assert not worker.is_alive()
        assert not psutil.pid_exists(pid)


def test_policy_process_timeout_includes_partial_response():
    """Read readiness does not imply that the entire response has arrived."""
    from vllm.distributed.eplb.policy_process import _receive

    reader, writer = socket.socketpair()
    with reader, writer:
        writer.sendall(struct.pack("!Q", 1024) + b"partial")
        with pytest.raises(TimeoutError):
            _receive(reader, time.monotonic() + 0.1)


class _OwnerDeathPolicy(DefaultEplbPolicy):
    def __init__(self, endpoint):
        self.endpoint = endpoint

    def rebalance_experts(self, stats, old_global_expert_indices=None):
        with socket.create_connection(self.endpoint, timeout=20) as connection:
            connection.sendall(struct.pack("!Q", os.getpid()))
            threading.Event().wait()


def _plan_until_owner_exits(endpoint):
    with closing(EplbPolicyProcess(_OwnerDeathPolicy(endpoint))) as process:
        process.rebalance_experts(EplbStats(torch.ones(1, 4), 4, 1, 1, 1))


def test_policy_process_exits_if_owner_is_killed_during_planning():
    """A forced executor shutdown must not leave an orphaned, blocked policy."""
    child = None
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(30)
        owner = get_context("spawn").Process(
            target=_plan_until_owner_exits, args=(listener.getsockname(),), daemon=True
        )
        owner.start()
        try:
            with listener.accept()[0] as connection:
                connection.settimeout(10)
                payload = bytearray()
                while len(payload) < 8:
                    chunk = connection.recv(8 - len(payload))
                    assert chunk, "planner closed before publishing its PID"
                    payload.extend(chunk)
                child = psutil.Process(struct.unpack("!Q", payload)[0])
                owner.kill()
                owner.join(timeout=5)
                assert owner.exitcode is not None
                try:
                    child.wait(timeout=5)
                except psutil.TimeoutExpired:
                    assert child.status() == psutil.STATUS_ZOMBIE
        finally:
            if owner.is_alive():
                owner.kill()
                owner.join(timeout=5)
            if child is not None:
                with suppress(psutil.NoSuchProcess):
                    if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                        child.kill()
                        child.wait(timeout=5)


def _plan_from_daemon(connection):
    try:
        with closing(EplbPolicyProcess(_CountingPolicy())) as process:
            stats = EplbStats(torch.ones(1, 4), 4, 1, 1, 1)
            first = process.rebalance_experts(stats).tolist()
            second = process.rebalance_experts(stats).tolist()
        connection.send((os.getpid(), first, second, psutil.pid_exists(first[0])))
    finally:
        connection.close()


def test_policy_process_runs_persistently_inside_daemon_worker():
    """A daemon executor can reuse and reap its independently launched planner."""
    context = get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=_plan_from_daemon, args=(child,), daemon=True)
    worker.start()
    child.close()
    try:
        assert parent.poll(60), "daemon worker did not return a policy result"
        worker_pid, first, second, child_alive = parent.recv()
        worker.join(timeout=10)
        assert worker.exitcode == 0
        assert first == [second[0], 1, 1]
        assert second == [first[0], 2, 1]
        assert first[0] != worker_pid
        assert not child_alive
    finally:
        parent.close()
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=10)


def test_policy_process_reports_policy_exception():
    """A failed policy is reported instead of leaving IPC waiting forever."""
    with (
        closing(EplbPolicyProcess(DefaultEplbPolicy())) as process,
        pytest.raises(RuntimeError, match="AssertionError"),
    ):
        process.rebalance_experts(EplbStats(torch.ones(1, 4), 3, 1, 1, 1))


@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_policy_process_reports_unresponsive_child(failure):
    """Child death and a stuck policy both terminate the planning request."""

    class Policy(DefaultEplbPolicy):
        def rebalance_experts(self, stats, old_global_expert_indices=None):
            if failure == "exit":
                os._exit(7)
            threading.Event().wait()

    message = "disconnected" if failure == "exit" else "timed out"
    with closing(EplbPolicyProcess(Policy())) as process:
        process._timeout = 0.2
        with pytest.raises(EplbPolicyProcessError, match=message):
            process.rebalance_experts(EplbStats(torch.ones(1, 4), 4, 1, 1, 1))


def test_eplb_load_stats_reduce_across_ranks():
    num_tokens_per_rank = torch.tensor(
        [
            [100, 0, 0, 0],
            [100, 0, 0, 0],
        ],
        dtype=torch.float32,
    )

    avg_tokens, max_tokens = _compute_eplb_load_stats(num_tokens_per_rank)

    assert avg_tokens.item() == 50
    assert max_tokens.item() == 200
    assert (avg_tokens / max_tokens).item() == 0.25


def test_basic_rebalance():
    """Test basic rebalancing functionality."""
    # Example from https://github.com/deepseek-ai/eplb
    weight = torch.tensor(
        [
            [90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86],
            [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27],
        ]
    )

    num_layers = weight.shape[0]
    num_replicas = 16
    num_groups = 4
    num_nodes = 2
    num_gpus = 8

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    log2phy, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify output shapes
    assert phy2log.shape == (
        2,
        16,
    ), f"Expected `phy2log` shape (2, 16), got {phy2log.shape}"
    assert log2phy.shape[0] == 2, (
        f"Expected `log2phy` first dimension 2, got {log2phy.shape[0]}"
    )
    assert log2phy.shape[1] == 12, (
        f"Expected `log2phy` second dimension 12, got {log2phy.shape[1]}"
    )
    assert logcnt.shape == (
        2,
        12,
    ), f"Expected `logcnt` shape (2, 12), got {logcnt.shape}"

    # Verify physical to logical expert mapping range is correct
    assert torch.all(phy2log >= 0) and torch.all(phy2log < 12), (
        "Physical to logical mapping should be in range [0, 12)"
    )

    # Verify expert count reasonableness
    assert torch.all(logcnt >= 1), "Each logical expert should have at least 1 replica"
    assert torch.sum(logcnt, dim=1).sum() == num_replicas * num_layers, (
        f"Total replicas should be {num_replicas * num_layers}"
    )

    # Verify expected output
    expected_phy2log = torch.tensor(
        [
            [5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1],
            [7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1],
        ]
    )
    assert torch.all(phy2log == expected_phy2log)

    expected_logcnt = torch.tensor(
        [[1, 2, 1, 1, 2, 2, 1, 1, 1, 1, 2, 1], [1, 2, 1, 1, 1, 2, 2, 1, 2, 1, 1, 1]]
    )
    assert torch.all(logcnt == expected_logcnt)


def test_single_gpu_case():
    """Test single GPU case."""
    weight = torch.tensor([[10, 20, 30, 40]])
    num_replicas = 4
    num_groups = 1
    num_nodes = 1
    num_gpus = 1

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    log2phy, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify shapes
    assert phy2log.shape == (1, 4)
    assert log2phy.shape[0] == 1
    assert log2phy.shape[1] == 4
    assert logcnt.shape == (1, 4)

    # Verify all logical experts are mapped
    assert set(phy2log[0].tolist()) == {0, 1, 2, 3}


def test_equal_weights():
    """Test case with equal weights."""
    weight = torch.tensor([[50, 50, 50, 50, 50, 50, 50, 50]])
    num_replicas = 8
    num_groups = 2
    num_nodes = 2
    num_gpus = 4

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify shapes
    assert phy2log.shape == (1, 8)
    assert logcnt.shape == (1, 8)

    # With equal weights, each expert should have exactly one replica
    assert torch.all(logcnt == 1), (
        "With equal weights and no replication, "
        "each expert should have exactly 1 replica"
    )


def test_extreme_weight_imbalance():
    """Test extreme weight imbalance case."""
    weight = torch.tensor([[1000, 1, 1, 1, 1, 1, 1, 1]])
    num_replicas = 12
    num_groups = 2
    num_nodes = 2
    num_gpus = 4

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify shapes
    assert phy2log.shape == (1, 12)
    assert logcnt.shape == (1, 8)

    # Expert with highest weight (index 0) should have more replicas
    assert logcnt[0, 0] > logcnt[0, 1], (
        "Expert with highest weight should have more replicas"
    )


def test_multiple_layers():
    """Test multiple layers case."""
    weight = torch.tensor(
        [
            [10, 20, 30, 40, 50, 60],  # First layer
            [60, 50, 40, 30, 20, 10],  # Second layer (opposite weight pattern)
            [25, 25, 25, 25, 25, 25],  # Third layer (equal weights)
        ]
    )
    num_replicas = 8
    num_groups = 2
    num_nodes = 2
    num_gpus = 4

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify shapes
    assert phy2log.shape == (3, 8)
    assert logcnt.shape == (3, 6)

    # Verify expert allocation is reasonable for each layer
    for layer in range(3):
        assert torch.all(phy2log[layer] >= 0) and torch.all(phy2log[layer] < 6), (
            f"Layer {layer} physical to logical mappingshould be in range [0, 6)"
        )
        assert torch.sum(logcnt[layer]) == num_replicas, (
            f"Layer {layer} total replicas should be {num_replicas}"
        )


def test_parameter_validation():
    """Test parameter validation."""
    weight = torch.tensor([[10, 20, 30, 40]])

    # Test non-divisible case - this should handle normally without throwing
    # errors because the function will fall back to global load balancing
    # strategy
    phy2log = DefaultEplbPolicy().rebalance_experts(EplbStats(weight, 8, 3, 2, 4))
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])
    assert phy2log.shape == (1, 8)
    assert logcnt.shape == (1, 4)

    # Test cases that will actually cause errors:
    # num_physical_experts not divisible by num_gpus
    with pytest.raises(AssertionError):
        DefaultEplbPolicy().rebalance_experts(
            EplbStats(weight, 7, 2, 2, 4)
        )  # 7 not divisible by 4


def test_small_scale_hierarchical():
    """Test small-scale hierarchical load balancing."""
    weight = torch.tensor(
        [
            [100, 50, 200, 75, 150, 25, 300, 80],  # 8 experts
        ]
    )
    num_replicas = 12
    num_groups = 4  # 4 groups, 2 experts each
    num_nodes = 2  # 2 nodes
    num_gpus = 4  # 4 GPUs

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Verify basic constraints
    assert phy2log.shape == (1, 12)
    assert logcnt.shape == (1, 8)
    assert torch.sum(logcnt) == num_replicas
    assert torch.all(logcnt >= 1)

    # Expert with highest weight should have more replicas
    max_weight_expert = torch.argmax(weight[0])
    assert logcnt[0, max_weight_expert] >= 2, (
        "Highest weight expert should have multiple replicas"
    )


def test_global_load_balance_fallback():
    """Test global load balancing fallback case."""
    # When num_groups % num_nodes != 0, should fall back to global load
    # balancing
    weight = torch.tensor([[10, 20, 30, 40, 50, 60]])
    num_replicas = 8
    num_groups = 3  # Cannot be divided evenly by num_nodes=2
    num_nodes = 2
    num_gpus = 4

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Should work normally, just using global load balancing strategy
    assert phy2log.shape == (1, 8)
    assert logcnt.shape == (1, 6)
    assert torch.sum(logcnt) == num_replicas


@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
def test_device_compatibility(device):
    """Test device compatibility."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    if device == "xpu" and not current_platform.is_xpu():
        pytest.skip("XPU not available")

    weight = torch.tensor([[10, 20, 30, 40]], device=device)
    num_replicas = 6
    num_groups = 2
    num_nodes = 1
    num_gpus = 2

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    _, logcnt = compute_logical_maps(phy2log, weight.shape[-1])

    # Function will convert to CPU internally, but should handle different
    # device inputs normally
    assert phy2log.shape == (1, 6)
    assert logcnt.shape == (1, 4)


def test_additional_cases():
    """Test more edge cases and different parameter combinations."""
    # Test case 1: Large-scale distributed setup
    weight1 = torch.tensor(
        [[50, 100, 75, 120, 90, 60, 80, 110, 40, 70, 95, 85, 65, 55, 45, 35]]
    )
    phy2log1 = DefaultEplbPolicy().rebalance_experts(EplbStats(weight1, 24, 8, 4, 8))
    _, logcnt1 = compute_logical_maps(phy2log1, weight1.shape[-1])

    assert phy2log1.shape == (1, 24)
    assert logcnt1.shape == (1, 16)
    assert torch.sum(logcnt1) == 24

    # Test case 2: Different weight distributions
    weight2 = torch.tensor(
        [
            [200, 150, 100, 50, 25, 12],  # Decreasing weights
            [12, 25, 50, 100, 150, 200],  # Increasing weights
        ]
    )
    phy2log2 = DefaultEplbPolicy().rebalance_experts(EplbStats(weight2, 10, 3, 1, 2))
    _, logcnt2 = compute_logical_maps(phy2log2, weight2.shape[-1])

    assert phy2log2.shape == (2, 10)
    assert logcnt2.shape == (2, 6)

    # Verify high-weight experts have more replicas
    for layer in range(2):
        max_weight_idx = torch.argmax(weight2[layer])
        assert logcnt2[layer, max_weight_idx] >= 2


def test_compute_logical_maps_with_negative_indices():
    """Test that compute_logical_maps correctly handles physical slots containing
    -1 (unused slots).
    """
    # 2 layers, 6 physical slots, 4 logical experts.
    # Slots 2 and 5 are unused (-1).
    phy2log = torch.tensor(
        [
            [0, 1, -1, 2, 3, -1],
            [3, -1, 2, 1, 0, -1],
        ]
    )
    num_layers = 2
    num_logical_experts = 4

    log2phy, logcnt = compute_logical_maps(phy2log, num_logical_experts)

    assert logcnt.shape == (num_layers, num_logical_experts)
    assert log2phy.shape == (num_layers, num_logical_experts, 1)

    expected_logcnt = torch.ones(num_layers, num_logical_experts, dtype=phy2log.dtype)
    assert torch.all(logcnt == expected_logcnt), (
        f"Expected that all replica counts == 1, got {logcnt}"
    )

    assert torch.all(log2phy >= 0), (
        "log2phy should only contain valid physical indices, not -1"
    )

    assert log2phy[0, 0, 0] == 0
    assert log2phy[0, 1, 0] == 1
    assert log2phy[0, 2, 0] == 3
    assert log2phy[0, 3, 0] == 4


if __name__ == "__main__":
    weight = torch.tensor(
        [
            [90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86],
            [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27],
        ]
    )

    num_replicas = 16
    num_groups = 4
    num_nodes = 2
    num_gpus = 8

    phy2log = DefaultEplbPolicy().rebalance_experts(
        EplbStats(weight, num_replicas, num_groups, num_nodes, num_gpus)
    )
    print(phy2log)

    test_basic_rebalance()


def _make_phy_replicas_idx_from_phy2log(phy2log: np.ndarray) -> np.ndarray:
    """Create replicas indices mapping from phy2log."""
    pr = np.zeros_like(phy2log, dtype=np.int64)
    for layer in range(phy2log.shape[0]):
        seen: dict[int, int] = {}
        row = phy2log[layer].tolist()
        for i, expert in enumerate(row):
            r = seen.get(expert, 0)
            pr[layer, i] = r
            seen[expert] = r + 1
    return pr


def _validate_intragpu_rearrangement(
    old_global_expert_indices: np.ndarray,
    new_phy2log: np.ndarray,
    new_phy_replicas_idx: np.ndarray,
    post_phy2log: np.ndarray,
    post_phy_replicas_idx: np.ndarray,
    num_ranks: int,
    slots_per_gpu: int,
):
    # Per-GPU checks
    for gpu_idx in range(num_ranks):
        start = gpu_idx * slots_per_gpu
        end = start + slots_per_gpu
        old_seg = old_global_expert_indices[0, start:end]
        new_seg = new_phy2log[0, start:end]
        new_rnk = new_phy_replicas_idx[0, start:end]
        post_seg = post_phy2log[0, start:end]
        post_rnk = post_phy_replicas_idx[0, start:end]

        # Pairwise equality for (expert, rank) pairs to ensure nothing is lost
        def sorted_pairs(seg, rnk):
            pairs = list(zip(seg.tolist(), rnk.tolist()))
            pairs.sort()
            return pairs

        assert sorted_pairs(post_seg, post_rnk) == sorted_pairs(new_seg, new_rnk), (
            f"Per-GPU pairs of (expert,rank) must match new mapping for GPU {gpu_idx}"
        )

        # For experts that remain on the same GPU, the old slot is preserved
        # for at least one occurrence; rank at that slot must be valid for that expert
        old_list = old_seg.tolist()
        new_list = new_seg.tolist()
        post_list = post_seg.tolist()
        remained = set(old_list) & set(new_list)
        new_ranks_for_expert: dict[int, list[int]] = {}
        for v, r in zip(new_list, new_rnk.tolist()):
            new_ranks_for_expert.setdefault(v, []).append(r)
        for expert in remained:
            old_pos = old_list.index(expert)
            assert post_list[old_pos] == expert, (
                f"Expert {expert} on GPU {gpu_idx} should stay at old slot {old_pos}"
            )
            # Rank at preserved slot must be one of the ranks
            # the expert has in new mapping
            assert post_rnk.tolist()[old_pos] in new_ranks_for_expert[expert], (
                f"Rank for expert {expert} at preserved slot on GPU {gpu_idx} "
                "must come from new mapping"
            )


@pytest.mark.parametrize(
    "num_ranks, slots_per_gpu, old_phy2log, new_phy2log",
    [
        pytest.param(
            # Setup: 2 GPUs, 4 slots each, 1 layer
            # Old mapping: GPU0 -> [0,1,2,3], GPU1 -> [4,5,6,7]
            # New mapping shuffles within GPU0 and brings 4,5 into GPU0.
            # GPU0 new -> [1,5,0,4]; GPU1 new -> [6,2,7,3]
            2,
            4,
            np.array([[0, 1, 2, 3, 4, 5, 6, 7]]),
            np.array([[1, 5, 0, 4, 6, 2, 7, 3]]),
            id="simple",
        ),
        pytest.param(
            # Setup: 2 GPUs, 5 slots each (total 10 physical experts), 1 layer
            # Old mapping:
            #   GPU0 -> [0, 1, 0, 2, 3]  (expert 0 duplicated)
            #   GPU1 -> [4, 5, 6, 1, 2]
            # New mapping reorders within GPUs and moves some experts across GPUs,
            # while still including duplicates:
            #   GPU0 new -> [0, 5, 4, 0, 1]  (expert 0 duplicated, 4/5 incoming)
            #   GPU1 new -> [6, 2, 3, 2, 1]  (expert 2 duplicated)
            2,
            5,
            np.array([[0, 1, 0, 2, 3, 4, 5, 6, 1, 2]]),
            np.array([[0, 5, 4, 0, 1, 6, 2, 3, 2, 1]]),
            id="duplicates",
        ),
        pytest.param(
            # Setup: 3 GPUs, 4 slots each (total 12 physical experts), 1 layer
            # Old mapping:
            #   GPU0 -> [0, 1, 2, 3]
            #   GPU1 -> [0, 1, 2, 3]
            #   GPU2 -> [0, 1, 2, 3]
            # New mapping decides to use one expert on 2 GPUs and shuffles
            # experts on the third GPU,
            #   GPU0 new -> [0, 0, 0, 0]
            #   GPU1 new -> [0, 0, 0, 0]
            #   GPU2 new -> [1, 2, 3, 0]
            3,
            4,
            np.array([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]]),
            np.array([[0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 0]]),
            id="skewed_expert",
        ),
    ],
)
def test_preserve_intragpu_slots(
    num_ranks: int,
    slots_per_gpu: int,
    old_phy2log: torch.Tensor,
    new_phy2log: torch.Tensor,
):
    """Experts that stay on a GPU keep their old slots; incoming not lost."""
    phy_replicas_idx = _make_phy_replicas_idx_from_phy2log(new_phy2log)

    post_phy2log = DefaultEplbPolicy.preserve_intragpu_slots(
        new_phy2log, num_ranks, old_phy2log
    )
    post_phy_replicas_idx = _make_phy_replicas_idx_from_phy2log(post_phy2log)

    # Shapes preserved
    assert post_phy2log.shape == new_phy2log.shape
    assert post_phy_replicas_idx.shape == phy_replicas_idx.shape

    _validate_intragpu_rearrangement(
        old_phy2log,
        new_phy2log,
        phy_replicas_idx,
        post_phy2log,
        post_phy_replicas_idx,
        num_ranks,
        slots_per_gpu,
    )


def _gpu_loads(load: torch.Tensor, phy2log: torch.Tensor, num_gpus: int):
    """[layers, gpus] load of each GPU, a replicated expert's load split evenly."""
    logcnt = torch.stack([torch.bincount(r, minlength=load.shape[1]) for r in phy2log])
    per_slot = load.gather(1, phy2log) / logcnt.gather(1, phy2log)
    return per_slot.reshape(phy2log.shape[0], num_gpus, -1).sum(-1)


def _imbalance(load, phy2log, num_gpus):
    per_gpu = _gpu_loads(load.double(), phy2log, num_gpus)
    return per_gpu.max(1).values / per_gpu.mean(1)


def _check_placement(phy2log, num_experts, num_gpus):
    spg = phy2log.shape[1] // num_gpus
    for row in phy2log:
        assert set(row.tolist()) == set(range(num_experts))
        for g in range(num_gpus):
            assert len(set(row[g * spg : (g + 1) * spg].tolist())) == spg


def _replicas_changing_gpu(old, new, num_gpus):
    spg = old.shape[1] // num_gpus
    moved = []
    for a, b in zip(old, new):
        n = int(max(a.max(), b.max())) + 1
        moved.append(
            sum(
                int(
                    (
                        torch.bincount(b[g * spg : (g + 1) * spg], minlength=n)
                        - torch.bincount(a[g * spg : (g + 1) * spg], minlength=n)
                    )
                    .clamp(min=0)
                    .sum()
                )
                for g in range(num_gpus)
            )
        )
    return moved


def _phased_loads(num_layers=3, num_experts=64, seed=0):
    """Decode and prefill-carrying steps that favor different hot experts."""
    g = torch.Generator().manual_seed(seed)
    decode = (torch.rand(num_layers, num_experts, generator=g) ** 4) * 1000
    prefill = (torch.rand(num_layers, num_experts, generator=g) ** 4) * 1000
    return (decode + prefill).round(), prefill.round()


def test_lpt_2d_plans_both_step_kinds_from_scratch():
    """Without a current placement, the plan balances the decode and the
    prefill load each, not just their sum."""
    num_gpus, num_replicas = 8, 72
    total, prefill = _phased_loads()
    phy2log = Lpt2dEplbPolicy().rebalance_experts(
        PhasedEplbStats(total, num_replicas, 1, 1, num_gpus, prefill)
    )
    assert phy2log.shape == (3, num_replicas)
    _check_placement(phy2log, 64, num_gpus)
    assert (_imbalance(total - prefill, phy2log, num_gpus) < 1.05).all()
    assert (_imbalance(prefill, phy2log, num_gpus) < 1.05).all()


def test_lpt_2d_moves_few_replicas_near_balance():
    """A placement planned on slightly different load is tuned in place: at most
    `max_moved_replicas_per_layer` replicas change GPU per layer, and the
    result is no worse than the current placement."""
    num_gpus, num_replicas = 8, 72
    policy = Lpt2dEplbPolicy()
    total, prefill = _phased_loads()
    old = policy.rebalance_experts(
        PhasedEplbStats(total, num_replicas, 1, 1, num_gpus, prefill)
    )
    drifted, drifted_prefill = _phased_loads(seed=1)
    total2 = 0.8 * total + 0.2 * drifted
    prefill2 = 0.8 * prefill + 0.2 * drifted_prefill
    new = policy.rebalance_experts(
        PhasedEplbStats(total2, num_replicas, 1, 1, num_gpus, prefill2), old
    )
    _check_placement(new, 64, num_gpus)
    assert max(_replicas_changing_gpu(old, new, num_gpus)) <= (
        policy.max_moved_replicas_per_layer
    )
    for load in (total2 - prefill2, prefill2):
        assert (
            _imbalance(load, new, num_gpus) <= _imbalance(load, old, num_gpus) + 1e-9
        ).all()


def test_lpt_2d_keeps_a_placement_without_material_gain():
    num_gpus, num_replicas = 8, 72
    policy = Lpt2dEplbPolicy()
    total, prefill = _phased_loads()
    stats = PhasedEplbStats(total, num_replicas, 1, 1, num_gpus, prefill)
    old = policy.rebalance_experts(stats)
    assert torch.equal(policy.rebalance_experts(stats, old), old)


def test_lpt_2d_replans_a_far_from_balanced_layer():
    """The checkpoint order on skewed load is re-planned from scratch, beyond
    the incremental move budget; plain EplbStats count as decode load."""
    num_gpus, num_replicas, num_experts = 8, 72, 64
    total, _ = _phased_loads()
    old = (torch.arange(num_replicas) % num_experts).repeat(3, 1)
    policy = Lpt2dEplbPolicy()
    new = policy.rebalance_experts(EplbStats(total, num_replicas, 1, 1, num_gpus), old)
    _check_placement(new, num_experts, num_gpus)
    assert max(_replicas_changing_gpu(old, new, num_gpus)) > (
        policy.max_moved_replicas_per_layer
    )
    assert (_imbalance(total, new, num_gpus) < 1.05).all()


def test_lpt_2d_replans_when_decode_and_prefill_peak_on_different_gpus():
    """Decode load only on GPUs 0-3 and prefill load only on GPUs 4-7 of the
    checkpoint order: every GPU's larger load and summed load are equal, yet
    each step kind is 2x imbalanced, so the layer is re-planned from scratch
    and the new placement is kept."""
    num_gpus, num_replicas, num_experts = 8, 72, 64
    old = (torch.arange(num_replicas) % num_experts).repeat(3, 1)
    # Experts 8-35 sit only on GPUs 0-3 and experts 36-63 only on GPUs 4-7; the
    # GPU 0 / GPU 7 expert carries the load of a full 9-slot GPU.
    decode = torch.zeros(3, num_experts)
    decode[:, 8:36] = 1000
    decode[:, 8] = 9000
    prefill = torch.zeros(3, num_experts)
    prefill[:, 36:] = 1000
    prefill[:, 63] = 9000
    policy = Lpt2dEplbPolicy()
    new = policy.rebalance_experts(
        PhasedEplbStats(decode + prefill, num_replicas, 1, 1, num_gpus, prefill), old
    )
    _check_placement(new, num_experts, num_gpus)
    for load in (decode, prefill):
        assert (_imbalance(load, old, num_gpus) == 2).all()
        assert (_imbalance(load, new, num_gpus) < 1.2).all()


def test_lpt_2d_relocates_when_all_underfilled_gpus_hold_expert():
    """When every underfilled GPU already holds the next expert, _plan_layer
    must relocate an expert from a full GPU instead of overflowing GPU -1."""
    num_gpus, num_replicas, num_experts = 4, 16, 8
    total = torch.tensor([[15.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0]])
    prefill = torch.tensor([[14.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
    phy2log = Lpt2dEplbPolicy().rebalance_experts(
        PhasedEplbStats(total, num_replicas, 1, 1, num_gpus, prefill)
    )
    assert phy2log.shape == (1, num_replicas)
    _check_placement(phy2log, num_experts, num_gpus)


@pytest.mark.parametrize(
    "num_gpus, num_experts, num_replicas",
    [(4, 8, 16), (6, 10, 24), (8, 16, 32)],
)
def test_lpt_2d_placement_invariants_under_skewed_workloads(
    num_gpus: int, num_experts: int, num_replicas: int
):
    """Skewed 1D and 2D loads always yield valid placements with exact GPU slot
    counts and no duplicate experts on any GPU."""
    g = torch.Generator().manual_seed(0)
    num_layers = 250
    decode = (
        torch.empty(num_layers, num_experts).exponential_(generator=g).pow(3).round()
        + 1
    )
    prefill = (
        torch.empty(num_layers, num_experts).exponential_(generator=g).pow(3).round()
    )
    policy = Lpt2dEplbPolicy()
    for stats in (
        PhasedEplbStats(decode + prefill, num_replicas, 1, 1, num_gpus, prefill),
        EplbStats(decode, num_replicas, 1, 1, num_gpus),
    ):
        phy2log = policy.rebalance_experts(stats)
        assert phy2log.shape == (num_layers, num_replicas)
        _check_placement(phy2log, num_experts, num_gpus)


def test_lpt_2d_vectorized_helpers_match_scalar_reference(monkeypatch):
    """Verify vectorized _plan_layer, _match_gpus, _best_swap, _best_retarget,
    and _improve_layer match the scalar reference bit-for-bit across 1D/2D/3D
    objectives, relocation triggers, ties, and duplicate-expert placements."""
    import numpy as np

    from vllm.distributed.eplb.policy import lpt_2d

    def ref_plan_layer(V: np.ndarray, num_slots: int, num_gpus: int) -> np.ndarray:
        num_experts = V.shape[1]
        peak = V.max(0)
        nrep = np.ones(num_experts, dtype=np.int64)
        for _ in range(num_slots - num_experts):
            share = np.where(nrep < num_gpus, peak / nrep, -1.0)
            nrep[int(np.argmax(share))] += 1
        slots_per_gpu = num_slots // num_gpus
        order = sorted(
            (-peak[e] / nrep[e], e) for e in range(num_experts) for _ in range(nrep[e])
        )
        load = np.zeros((num_gpus, V.shape[0]))
        held: list[set[int]] = [set() for _ in range(num_gpus)]
        for _, e in order:
            w = V[:, e] / nrep[e]
            best, best_key = -1, None
            for g in range(num_gpus):
                if len(held[g]) < slots_per_gpu and e not in held[g]:
                    key = ((load[g] + w).max(), (load[g] + w).sum())
                    if best_key is None or key < best_key:
                        best, best_key = g, key
            if best != -1:
                held[best].add(e)
                load[best] += w
            else:
                lpt_2d._relocate_for(e, w, V, nrep, held, load, slots_per_gpu)
        return np.array([e for h in held for e in sorted(h)], dtype=np.int64)

    def ref_match_gpus(
        row: np.ndarray, old_row: np.ndarray, num_gpus: int
    ) -> np.ndarray:
        spg = len(row) // num_gpus
        n = int(max(row.max(), old_row.max())) + 1
        new_c = np.stack(
            [
                np.bincount(row[g * spg : (g + 1) * spg], minlength=n)
                for g in range(num_gpus)
            ]
        )
        old_c = np.stack(
            [
                np.bincount(old_row[g * spg : (g + 1) * spg], minlength=n)
                for g in range(num_gpus)
            ]
        )
        overlap = np.minimum(new_c[:, None, :], old_c[None, :, :]).sum(2)
        out = np.empty_like(row)
        free_new, free_old = set(range(num_gpus)), set(range(num_gpus))
        for flat in np.argsort(-overlap, axis=None, kind="stable"):
            a, b = divmod(int(flat), num_gpus)
            if a in free_new and b in free_old:
                out[b * spg : (b + 1) * spg] = row[a * spg : (a + 1) * spg]
                free_new.discard(a)
                free_old.discard(b)
        return out

    def ref_best_swap(V, row, loads, gpu, num_gpus):
        p = lpt_2d._SMOOTH_MAX_POWER
        nrep = np.bincount(row, minlength=V.shape[1])
        cost = loads.max(1)
        h = int(np.argmax(cost))
        a_slots = np.flatnonzero(gpu == h)
        b_slots = np.flatnonzero(gpu != h)
        w_a = (V[:, row[a_slots]] / nrep[row[a_slots]]).T
        w_b = (V[:, row[b_slots]] / nrep[row[b_slots]]).T
        g_b = gpu[b_slots]
        new_h = np.maximum.reduce(
            [loads[h, k] - w_a[:, k, None] + w_b[None, :, k] for k in range(V.shape[0])]
        )
        new_g = np.maximum.reduce(
            [
                loads[g_b, k][None] - w_b[None, :, k] + w_a[:, k, None]
                for k in range(V.shape[0])
            ]
        )
        delta = new_h**p + new_g**p - cost[h] ** p - (cost[g_b] ** p)[None]
        on_gpu = np.zeros((num_gpus, V.shape[1]), dtype=bool)
        on_gpu[gpu, row] = True
        e_a, e_b = row[a_slots][:, None], row[b_slots][None]
        invalid = (e_a == e_b) | on_gpu[h][e_b] | on_gpu[g_b[None], e_a]
        delta = np.where(invalid, np.inf, delta)
        i, j = np.unravel_index(int(np.argmin(delta)), delta.shape)
        return float(delta[i, j]), (int(a_slots[i]), int(b_slots[j]))

    def ref_best_retarget(V, row, loads, gpu, num_gpus):
        p = lpt_2d._SMOOTH_MAX_POWER
        num_experts = V.shape[1]
        nrep = np.bincount(row, minlength=num_experts)
        slots = np.flatnonzero(nrep[row] >= 2)
        share = (V / np.maximum(nrep, 1)).max(0)
        hot = np.argsort(-share)[: lpt_2d._RETARGET_HOT_EXPERTS]
        hot = hot[nrep[hot] < num_gpus]
        if len(slots) == 0 or len(hot) == 0:
            return np.inf, None
        on_gpu = np.zeros((num_experts, num_gpus))
        np.add.at(on_gpu, (row, gpu), 1.0)
        s = np.repeat(slots, len(hot))
        y = np.tile(hot, len(slots))
        x, r = row[s], gpu[s]
        ok = (y != x) & (on_gpu[y, r] == 0)
        s, y, x, r = s[ok], y[ok], x[ok], r[ok]
        if len(s) == 0:
            return np.inf, None
        vx, vy = V[:, x].T, V[:, y].T
        nx, ny = nrep[x][:, None], nrep[y][:, None]
        new = (
            loads[None]
            + on_gpu[x][:, :, None] * (vx / (nx - 1) - vx / nx)[:, None]
            + on_gpu[y][:, :, None] * (vy / (ny + 1) - vy / ny)[:, None]
        )
        idx = np.arange(len(s))
        new[idx, r] += vy / (ny + 1) - vx / (nx - 1)
        delta = (new.max(2) ** p).sum(1) - (loads.max(1) ** p).sum()
        best = int(np.argmin(delta))
        return float(delta[best]), (int(s[best]), int(y[best]))

    def ref_improve_layer(V, row, num_gpus, budget, eps=1e-4):
        row = row.copy()
        gpu = np.arange(len(row)) // (len(row) // num_gpus)
        moved = 0
        while moved < budget:
            loads = lpt_2d._gpu_loads(V, row, num_gpus)
            total = float((loads.max(1) ** lpt_2d._SMOOTH_MAX_POWER).sum())
            swap = (
                ref_best_swap(V, row, loads, gpu, num_gpus)
                if budget - moved >= 2
                else None
            )
            retarget = ref_best_retarget(V, row, loads, gpu, num_gpus)
            options = [(retarget[0], "retarget", retarget[1])]
            if swap is not None:
                options.append((swap[0] / 2, "swap", swap[1]))
            gain, kind, op = min(options, key=lambda t: t[0])
            if op is None or not gain < -eps * total:
                break
            if kind == "swap":
                a, b = op
                row[a], row[b] = row[b], row[a]
                moved += 2
            else:
                slot, expert = op
                row[slot] = expert
                moved += 1
        return row

    rng = np.random.default_rng(123)
    # 1D/2D/3D objectives, G=1, no redundancy, full replication, exact ties.
    cases = [
        (1, 16, 24, 4),
        (2, 8, 16, 4),
        (2, 64, 80, 16),
        (3, 24, 32, 8),
        (2, 16, 16, 4),  # no redundant slots
        (2, 4, 16, 4),  # full replication (num_slots == num_gpus * num_experts)
        (2, 8, 8, 1),  # single GPU
    ]
    for num_obj, num_experts, num_slots, num_gpus in cases:
        for trial in range(4):
            raw = rng.zipf(1.4, size=(num_obj, num_experts)).astype(np.float64)
            if trial == 0:
                # Force exact equal weights to stress tie-breaking on (cmax, csum).
                raw[:, : num_experts // 2] = 1.0
            V = raw / raw.sum(axis=1, keepdims=True)
            row_ref = ref_plan_layer(V, num_slots, num_gpus)
            row_got = lpt_2d._plan_layer(V, num_slots, num_gpus)
            assert np.array_equal(row_got, row_ref)

            # Binary old_row matching parity.
            perm = rng.permutation(num_gpus)
            spg = num_slots // num_gpus
            old_row = np.concatenate([row_ref[g * spg : (g + 1) * spg] for g in perm])
            assert np.array_equal(
                lpt_2d._match_gpus(row_got, old_row, num_gpus),
                ref_match_gpus(row_ref, old_row, num_gpus),
            )

            # Drifted load parity for _best_swap, _best_retarget, and _improve_layer.
            raw2 = raw * rng.uniform(0.5, 2.0, size=raw.shape)
            V2 = raw2 / raw2.sum(axis=1, keepdims=True)
            gpu = np.arange(num_slots) // spg
            loads = lpt_2d._gpu_loads(V2, row_ref, num_gpus)

            if num_gpus > 1:
                sd_ref, sop_ref = ref_best_swap(V2, row_ref, loads, gpu, num_gpus)
                sd_got, sop_got = lpt_2d._best_swap(V2, row_ref, loads, gpu, num_gpus)
                assert sop_got == sop_ref
                assert sd_got == sd_ref

            rd_ref, rop_ref = ref_best_retarget(V2, row_ref, loads, gpu, num_gpus)
            rd_got, rop_got = lpt_2d._best_retarget(V2, row_ref, loads, gpu, num_gpus)
            assert rop_got == rop_ref
            assert rd_got == rd_ref

            if num_gpus > 1:
                imp_ref = ref_improve_layer(V2, row_ref, num_gpus, budget=8)
                imp_got = lpt_2d._improve_layer(V2, row_ref, num_gpus, budget=8)
                assert np.array_equal(imp_got, imp_ref)

    # Non-binary _match_gpus fallback where dot product would pick the wrong GPU:
    # GPU 0 of old_row holds [0, 0, 0] (multiset overlap with [0, 1, 2] is 1,
    # whereas dot product is 3); GPU 1 of old_row holds [1, 2, 3] (overlap 2).
    row_bin = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    old_dup = np.array([0, 0, 0, 1, 2, 3], dtype=np.int64)
    assert np.array_equal(
        lpt_2d._match_gpus(row_bin, old_dup, 2),
        ref_match_gpus(row_bin, old_dup, 2),
    )
    # Negative expert indices must be rejected (matching legacy bincount ValueError).
    with pytest.raises(ValueError, match="non-negative"):
        lpt_2d._match_gpus(row_bin, np.array([-1, 0, 1, 2, 3, 4], dtype=np.int64), 2)

    # Explicit relocation case with spy confirming _relocate_for actually executes
    # and subsequent placements after state sync match the scalar reference.
    total_reloc = np.array([15.0, 4.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0])
    prefill_reloc = np.array([14.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    decode_reloc = total_reloc - prefill_reloc
    V_reloc = np.stack(
        [decode_reloc / decode_reloc.sum(), prefill_reloc / prefill_reloc.sum()]
    )

    relocate_calls = 0
    orig_relocate = lpt_2d._relocate_for

    def spy_relocate(*args, **kwargs):
        nonlocal relocate_calls
        relocate_calls += 1
        return orig_relocate(*args, **kwargs)

    monkeypatch.setattr(lpt_2d, "_relocate_for", spy_relocate)
    reloc_ref = ref_plan_layer(V_reloc, 16, 4)
    ref_calls = relocate_calls
    relocate_calls = 0
    reloc_got = lpt_2d._plan_layer(V_reloc, 16, 4)
    got_calls = relocate_calls

    assert ref_calls >= 1
    assert got_calls == ref_calls
    assert np.array_equal(reloc_got, reloc_ref)
