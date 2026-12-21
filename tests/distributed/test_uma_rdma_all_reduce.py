# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for UmaRdmaCommunicator discovery, gates, and fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.uma_rdma_all_reduce import (
    UmaRdmaCommunicator,
    _discover_gid_index,
    _discover_hcas,
    _pick_high_freq_cpu,
)


def _make_fake_ib(tmp_path: Path, hcas: dict[str, str]) -> Path:
    ib_root = tmp_path / "infiniband"
    for name, state in hcas.items():
        port_dir = ib_root / name / "ports" / "1"
        port_dir.mkdir(parents=True)
        (port_dir / "state").write_text(state)
    return ib_root


def test_discover_hcas_filters_active_and_honors_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ib_root = _make_fake_ib(
        tmp_path,
        {
            "mlx5_0": "4: ACTIVE\n",
            "mlx5_1": "1: DOWN\n",
            "mlx5_2": "4: ACTIVE\n",
        },
    )
    monkeypatch.delenv("NCCL_IB_HCA", raising=False)
    assert _discover_hcas(ib_root) == ["mlx5_0", "mlx5_2"]

    monkeypatch.setenv("NCCL_IB_HCA", "=mlx5_2:1,mlx5_0:1")
    assert _discover_hcas(ib_root) == ["mlx5_2", "mlx5_0"]

    # Negative exclusion lists fall back to active-port discovery.
    monkeypatch.setenv("NCCL_IB_HCA", "^mlx5_1")
    assert _discover_hcas(ib_root) == ["mlx5_0", "mlx5_2"]


def test_discover_gid_index_rocev2_ipv4_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ib_root = tmp_path / "infiniband"
    gid_dir = ib_root / "roce0" / "ports" / "1" / "gids"
    type_dir = ib_root / "roce0" / "ports" / "1" / "gid_attrs" / "types"
    gid_dir.mkdir(parents=True)
    type_dir.mkdir(parents=True)

    gids = {
        "0": ("fe80:0000:0000:0000:0000:0000:0000:0001\n", "IB/RoCE v1\n"),
        "1": ("fe80:0000:0000:0000:0000:0000:0000:0001\n", "RoCE v2\n"),
        "2": ("0000:0000:0000:0000:0000:ffff:0a64:9402\n", "IB/RoCE v1\n"),
        "3": ("0000:0000:0000:0000:0000:ffff:0a64:9402\n", "RoCE v2\n"),
    }
    for idx, (gid_val, gid_type) in gids.items():
        (gid_dir / idx).write_text(gid_val)
        (type_dir / idx).write_text(gid_type)

    monkeypatch.delenv("NCCL_IB_GID_INDEX", raising=False)
    (gid_dir / "README").write_text("non-numeric\n")
    assert _discover_gid_index("roce0", ib_root) == 3

    monkeypatch.setenv("NCCL_IB_GID_INDEX", "5")
    assert _discover_gid_index("roce0", ib_root) == 5


def test_pick_high_freq_cpu_distinct_slots(tmp_path: Path) -> None:
    cpu_root = tmp_path / "cpu"
    freqs = {0: 2000000, 1: 2000000, 2: 3900000, 3: 3900000}
    for core, freq in freqs.items():
        d = cpu_root / f"cpu{core}" / "cpufreq"
        d.mkdir(parents=True)
        (d / "cpuinfo_max_freq").write_text(f"{freq}\n")

    assert _pick_high_freq_cpu(0, cpu_root) == 3
    assert _pick_high_freq_cpu(1, cpu_root) == 2
    assert _pick_high_freq_cpu(2, cpu_root) == 1


def test_disabled_for_non_two_world_size_or_same_host() -> None:
    group = MagicMock()
    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=4),
    ):
        comm = UmaRdmaCommunicator(group=group, device="cpu")
        assert comm.disabled

    def fake_same_host(out_list: list[str], local_host: str, group=None) -> None:
        out_list[0] = local_host
        out_list[1] = local_host

    with (
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_world_size", return_value=2),
        patch("torch.distributed.all_gather_object", side_effect=fake_same_host),
    ):
        comm = UmaRdmaCommunicator(group=group, device="cpu")
        assert comm.disabled


def test_disabled_by_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    group = MagicMock()
    monkeypatch.setenv("VLLM_ALLREDUCE_USE_UMA_RDMA", "0")
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()
    try:
        with (
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.get_world_size", return_value=2),
        ):
            comm = UmaRdmaCommunicator(group=group, device="cpu")
            assert comm.disabled
    finally:
        if hasattr(envs.__getattr__, "cache_clear"):
            envs.__getattr__.cache_clear()


def test_should_collective_gates() -> None:
    comm = object.__new__(UmaRdmaCommunicator)
    comm.disabled = False
    comm.max_size = 1024
    comm._handle = 0

    # CPU tensors must always be rejected.
    cpu_t = torch.zeros(32, dtype=torch.bfloat16)
    assert not comm.should_all_reduce(cpu_t)
    assert not comm.should_all_gather(cpu_t)
    assert not comm.should_reduce_scatter(cpu_t)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        ok_bf16 = torch.zeros((4, 32), dtype=torch.bfloat16, device=dev)
        assert comm.should_all_reduce(ok_bf16)
        assert comm.should_all_gather(ok_bf16)
        assert comm.should_reduce_scatter(ok_bf16)

        # Oversized tensors fall back cleanly.
        too_big = torch.zeros(1024, dtype=torch.bfloat16, device=dev)
        assert not comm.should_all_reduce(too_big)
        assert not comm.should_all_gather(too_big)

        # Non-16-byte-multiple rejected for AR/RS, allowed for byte-generic AG.
        unaligned_sz = torch.zeros(3, dtype=torch.bfloat16, device=dev)
        assert not comm.should_all_reduce(unaligned_sz)
        assert comm.should_all_gather(unaligned_sz)

        # Integer tensors rejected for AR/RS, allowed for AG (e.g. topk_ids).
        int_t = torch.zeros((4, 8), dtype=torch.int32, device=dev)
        assert not comm.should_all_reduce(int_t)
        assert comm.should_all_gather(int_t)
        assert not comm.should_reduce_scatter(int_t)

        # Odd dim-0 rejected for RS.
        odd_rs = torch.zeros((3, 16), dtype=torch.bfloat16, device=dev)
        assert not comm.should_reduce_scatter(odd_rs)

        # 0-dim scalar tensors rejected for dim-0 AG/RS.
        scalar = torch.tensor(1.0, dtype=torch.bfloat16, device=dev)
        assert not comm.should_all_gather(scalar)
        assert not comm.should_reduce_scatter(scalar)

    # Disabled communicator rejects everything.
    comm.disabled = True
    assert not comm.should_all_reduce(cpu_t)
    assert not comm.should_all_gather(cpu_t)
    assert not comm.should_reduce_scatter(cpu_t)


def test_reduce_scatter_dim0_stages_misaligned_output() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda:0")
    comm = object.__new__(UmaRdmaCommunicator)
    comm.disabled = False
    comm.max_size = 4096
    comm._handle = 1234

    inp = torch.arange(32, dtype=torch.bfloat16, device=dev).reshape(4, 8)
    backing = torch.zeros(17, dtype=torch.bfloat16, device=dev)
    misaligned_out = backing[1:].view(2, 8)
    assert misaligned_out.data_ptr() % 16 != 0

    seen_ptrs: list[int] = []

    def fake_rs(handle: int, src: torch.Tensor, dst: torch.Tensor) -> None:
        assert handle == 1234
        seen_ptrs.append(dst.data_ptr())
        dst.copy_(src[:2] + src[2:])

    try:
        with patch(
            "vllm.distributed.device_communicators.uma_rdma_all_reduce"
            ".ops.uma_rdma_reduce_scatter",
            side_effect=fake_rs,
        ):
            res = comm.reduce_scatter_dim0(inp, out=misaligned_out)
    finally:
        comm._handle = 0

    assert res is misaligned_out
    assert seen_ptrs and seen_ptrs[0] % 16 == 0
    torch.testing.assert_close(misaligned_out, inp[:2] + inp[2:])


def test_cuda_communicator_uninitialized_default() -> None:
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )

    comm = object.__new__(CudaCommunicator)
    assert comm.uma_rdma_comm is None
