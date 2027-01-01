# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.distributed.device_communicators import (
    all_reduce_utils,
    cuda_communicator,
)
from vllm.distributed.device_communicators import roce_oneshot_all_reduce as roce_ar
from vllm.distributed.parallel_state import GroupCoordinator


def _fake_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    *,
    is_cuda: bool = True,
    contiguous: bool = True,
):
    elem_size = torch.tensor([], dtype=dtype).element_size()
    numel = 1
    for d in shape:
        numel *= d
    return SimpleNamespace(
        is_cuda=is_cuda,
        is_contiguous=lambda: contiguous,
        dim=lambda: len(shape),
        size=lambda idx=None: shape if idx is None else shape[idx],
        shape=shape,
        dtype=dtype,
        numel=lambda: numel,
        element_size=lambda: elem_size,
        is_floating_point=lambda: dtype.is_floating_point,
    )


def _active_comm(
    *,
    world_size: int = 2,
    max_bytes: int = 4 * 1024 * 1024,
    max_gather_bytes: int | None = None,
    runtime: object | None = None,
) -> roce_ar.RoceOneshotCommunicator:
    comm = roce_ar.RoceOneshotCommunicator.__new__(roce_ar.RoceOneshotCommunicator)
    comm.disabled = False
    comm.group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = world_size
    comm.rank = 0
    comm.max_bytes = max_bytes
    comm.max_gather_bytes = max_bytes if max_gather_bytes is None else max_gather_bytes
    comm.runtime = runtime if runtime is not None else Mock(poisoned=lambda: False)
    comm._roce_mod = None
    comm._peer_hosts = tuple(f"node{i}" for i in range(world_size))
    comm._plan = None
    comm._ar_requires_plan = False
    comm._ag_requires_plan = False
    return comm


def _patch_init_env(
    monkeypatch,
    *,
    world_size: int = 2,
    rank: int = 0,
    is_cuda: bool = True,
    elastic_ep: bool = False,
    cap: tuple[int, int] | None = (12, 1),
    is_integrated: bool = True,
    hosts: list[str] | None = None,
    ibverbs_ok: bool = True,
    hcas: tuple[str, ...] = ("rocep1s0f0",),
    roce_mod: object | None = None,
):
    monkeypatch.setattr(dist, "get_world_size", lambda _g: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda _g: rank)
    monkeypatch.setattr(roce_ar.current_platform, "is_cuda", lambda: is_cuda)
    if cap is None:
        monkeypatch.setattr(
            roce_ar.current_platform, "get_device_capability", lambda _i=0: None
        )
    else:
        cap_obj = SimpleNamespace(to_int=lambda: cap[0] * 10 + cap[1])
        monkeypatch.setattr(
            roce_ar.current_platform, "get_device_capability", lambda _i=0: cap_obj
        )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _i=0: SimpleNamespace(is_integrated=is_integrated),
    )
    cfg = SimpleNamespace(parallel_config=SimpleNamespace(enable_elastic_ep=elastic_ep))
    monkeypatch.setattr(roce_ar, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(roce_ar, "_all_ranks_true", lambda _g, ok: bool(ok))

    host_list = hosts if hosts is not None else [f"gx10-{i}" for i in range(world_size)]

    def fake_all_gather_object(out, _local, group=None):
        for i, h in enumerate(host_list):
            out[i] = h

    monkeypatch.setattr(dist, "all_gather_object", fake_all_gather_object)
    monkeypatch.setattr(roce_ar, "probe_libibverbs", lambda: ibverbs_ok)
    monkeypatch.setattr(roce_ar, "discover_active_hcas", lambda: hcas)
    monkeypatch.setattr(roce_ar, "_import_flashinfer_roce", lambda: roce_mod)


def test_env_defaults_and_parsing(monkeypatch):
    monkeypatch.delenv("VLLM_ALLREDUCE_USE_ROCE_ONESHOT", raising=False)
    monkeypatch.delenv("VLLM_ROCE_ALLREDUCE_MAX_BYTES", raising=False)
    monkeypatch.delenv("VLLM_ROCE_ALLGATHER_MAX_BYTES", raising=False)
    assert envs.VLLM_ALLREDUCE_USE_ROCE_ONESHOT is False
    assert envs.VLLM_ROCE_ALLREDUCE_MAX_BYTES is None
    assert envs.VLLM_ROCE_ALLGATHER_MAX_BYTES is None

    monkeypatch.setenv("VLLM_ALLREDUCE_USE_ROCE_ONESHOT", "1")
    monkeypatch.setenv("VLLM_ROCE_ALLREDUCE_MAX_BYTES", "524288")
    monkeypatch.setenv("VLLM_ROCE_ALLGATHER_MAX_BYTES", "1048576")
    assert envs.VLLM_ALLREDUCE_USE_ROCE_ONESHOT is True
    assert envs.VLLM_ROCE_ALLREDUCE_MAX_BYTES == 524288
    assert envs.VLLM_ROCE_ALLGATHER_MAX_BYTES == 1048576


@pytest.mark.parametrize(
    ("world_size", "expected"),
    [
        (1, 0),
        (2, 4 * 1024 * 1024),
        (3, 2 * 1024 * 1024),
        (4, 1 * 1024 * 1024),
        (6, 512 * 1024),
        (8, 384 * 1024),
        (16, 256 * 1024),
    ],
)
def test_default_cutoffs_by_world_size(world_size, expected):
    assert all_reduce_utils.default_roce_oneshot_max_bytes(world_size) == expected
    assert roce_ar.resolve_roce_max_bytes(world_size, None) == expected


def test_resolve_roce_max_bytes_override_and_alignment():
    assert roce_ar.resolve_roce_max_bytes(2, 0) == 0
    assert roce_ar.resolve_roce_max_bytes(2, 15) == 0
    assert roce_ar.resolve_roce_max_bytes(2, 16) == 16
    assert roce_ar.resolve_roce_max_bytes(2, 100) == 96
    with pytest.raises(ValueError, match="non-negative"):
        roce_ar.resolve_roce_max_bytes(2, -1)


def test_probe_libibverbs_missing_and_present(monkeypatch):
    def raise_oserror(_name):
        raise OSError("libibverbs.so.1: cannot open shared object file")

    monkeypatch.setattr(roce_ar.ctypes, "CDLL", raise_oserror)
    assert roce_ar.probe_libibverbs() is False

    monkeypatch.setattr(roce_ar.ctypes, "CDLL", lambda _name: SimpleNamespace())
    assert roce_ar.probe_libibverbs() is False

    fake_lib = SimpleNamespace(
        ibv_get_device_list=object(),
        ibv_free_device_list=object(),
    )
    monkeypatch.setattr(roce_ar.ctypes, "CDLL", lambda _name: fake_lib)
    assert roce_ar.probe_libibverbs() is True


def test_discover_active_hcas_sysfs_and_env(monkeypatch, tmp_path):
    monkeypatch.delenv("B12X_ROCE_HCA", raising=False)
    monkeypatch.delenv("NCCL_IB_HCA", raising=False)
    monkeypatch.delenv("B12X_ROCE_GID_INDEX", raising=False)
    monkeypatch.delenv("NCCL_IB_GID_INDEX", raising=False)

    # Active HCA with populated GID 3
    hca_ok = tmp_path / "rocep1s0f0" / "ports" / "1"
    (hca_ok / "gids").mkdir(parents=True)
    (hca_ok / "state").write_text("4: ACTIVE\n")
    (hca_ok / "gids" / "3").write_text("0000:0000:0000:0000:0000:ffff:c0a8:0101\n")

    # Down HCA
    hca_down = tmp_path / "rocep2s0f0" / "ports" / "1"
    (hca_down / "gids").mkdir(parents=True)
    (hca_down / "state").write_text("1: DOWN\n")
    (hca_down / "gids" / "3").write_text("0000:0000:0000:0000:0000:ffff:c0a8:0102\n")

    # Active HCA with zero GID
    hca_zero = tmp_path / "rocep3s0f0" / "ports" / "1"
    (hca_zero / "gids").mkdir(parents=True)
    (hca_zero / "state").write_text("4: ACTIVE\n")
    (hca_zero / "gids" / "3").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")

    assert roce_ar.discover_active_hcas(gid_index=3, sysfs_root=tmp_path) == (
        "rocep1s0f0",
    )

    monkeypatch.setenv("NCCL_IB_HCA", "=mlx5_0:1,mlx5_1:1")
    assert roce_ar.discover_active_hcas(sysfs_root=tmp_path) == ("mlx5_0", "mlx5_1")


@pytest.mark.parametrize(
    "overrides",
    [
        {"is_cuda": False},
        {"elastic_ep": True},
        {"world_size": 1},
        {"world_size": 17},
        {"cap": (9, 0)},
        {"cap": (10, 0)},
        {"cap": (12, 0), "is_integrated": False},
        {"hosts": ["same-node", "same-node"]},
        {"ibverbs_ok": False},
        {"hcas": ()},
        {"roce_mod": None},
    ],
)
def test_init_fallback_matrix(monkeypatch, overrides):
    _patch_init_env(monkeypatch, **overrides)
    comm = roce_ar.RoceOneshotCommunicator(group=object(), device="cuda:0")
    assert comm.disabled is True
    assert comm.runtime is None


def test_init_happy_path_and_runtime_error_fallback(monkeypatch):
    fake_runtime = Mock(poisoned=lambda: False)
    fake_runtime.all_reduce = lambda inp: inp
    fake_runtime.all_gather = lambda inp, dim=-1: inp
    factory = Mock(return_value=fake_runtime)
    roce_mod = SimpleNamespace(
        API_VERSION=1,
        is_supported=lambda _dev: True,
        AllReduce=SimpleNamespace(from_exchange_group=factory),
    )
    _patch_init_env(monkeypatch, world_size=3, roce_mod=roce_mod)
    comm = roce_ar.RoceOneshotCommunicator(group=object(), device="cuda:0")
    assert comm.disabled is False
    assert comm.runtime is fake_runtime
    assert comm.max_bytes == 2 * 1024 * 1024
    factory.assert_called_once()

    # Runtime init failure falls back cleanly to disabled.
    roce_mod_fail = SimpleNamespace(
        API_VERSION=1,
        is_supported=lambda _dev: True,
        AllReduce=SimpleNamespace(
            from_exchange_group=Mock(side_effect=RuntimeError("QP failed"))
        ),
    )
    _patch_init_env(monkeypatch, world_size=2, roce_mod=roce_mod_fail)
    comm_fail = roce_ar.RoceOneshotCommunicator(group=object(), device="cuda:0")
    assert comm_fail.disabled is True


@pytest.mark.parametrize(
    ("shape", "dtype", "is_cuda", "contiguous", "expected"),
    [
        ((8, 128), torch.bfloat16, True, True, True),
        ((8, 128), torch.float16, True, True, True),
        ((8, 128), torch.float32, True, True, True),
        ((8, 128), torch.int32, True, True, False),
        ((8, 128), torch.bfloat16, False, True, False),
        ((8, 128), torch.bfloat16, True, False, False),
        ((0, 128), torch.bfloat16, True, True, False),
        ((3,), torch.bfloat16, True, True, False),  # 6 bytes, not 16B aligned
        ((1024, 4096), torch.bfloat16, True, True, False),  # 8 MiB > 4 MiB
    ],
)
def test_should_all_reduce_gates(shape, dtype, is_cuda, contiguous, expected):
    comm = _active_comm(world_size=2, max_bytes=4 * 1024 * 1024)
    inp = _fake_tensor(shape, dtype=dtype, is_cuda=is_cuda, contiguous=contiguous)
    assert comm.should_all_reduce(inp) is expected


def test_should_all_gather_and_poisoned_fallback():
    comm = _active_comm(world_size=2, max_bytes=4096, max_gather_bytes=4096)
    assert comm.should_all_gather(_fake_tensor((4, 32), torch.bfloat16), dim=0) is True
    assert comm.should_all_gather(_fake_tensor((4, 32), torch.int32), dim=-1) is True
    assert (
        comm.should_all_gather(_fake_tensor((2, 4, 32), torch.bfloat16), dim=1) is False
    )
    assert (
        comm.should_all_gather(_fake_tensor((64, 64), torch.bfloat16), dim=0) is False
    )

    comm.runtime = Mock(poisoned=lambda: True)
    assert comm.should_all_reduce(_fake_tensor((4, 32), torch.bfloat16)) is False
    assert comm.should_all_gather(_fake_tensor((4, 32), torch.bfloat16), dim=0) is False


def test_should_reduce_scatter_requires_shard_only_runtime():
    # FlashInfer b12x.comm.roce without reduce_scatter falls back to NCCL.
    runtime_no_rs = SimpleNamespace(poisoned=lambda: False)
    comm_no_rs = _active_comm(world_size=2, max_bytes=4096, runtime=runtime_no_rs)
    assert (
        comm_no_rs.should_reduce_scatter(_fake_tensor((4, 32), torch.bfloat16), dim=0)
        is False
    )

    # Runtime with shard-only reduce_scatter is eligible for divisible tensors.
    runtime_rs = SimpleNamespace(
        poisoned=lambda: False,
        reduce_scatter=lambda t: t,
    )
    comm_rs = _active_comm(world_size=2, max_bytes=4096, runtime=runtime_rs)
    assert (
        comm_rs.should_reduce_scatter(_fake_tensor((4, 32), torch.bfloat16), dim=0)
        is True
    )
    assert (
        comm_rs.should_reduce_scatter(_fake_tensor((3, 32), torch.bfloat16), dim=0)
        is False
    )
    assert (
        comm_rs.should_reduce_scatter(
            _fake_tensor((4, 32), torch.bfloat16), dim=0, sizes=[2, 4]
        )
        is False
    )


def test_cuda_communicator_flag_off_is_noop(monkeypatch):
    monkeypatch.delenv("VLLM_ALLREDUCE_USE_ROCE_ONESHOT", raising=False)
    assert envs.VLLM_ALLREDUCE_USE_ROCE_ONESHOT is False

    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.pynccl_comm = Mock(world_size=2, disabled=False)
    expected = object()
    communicator.pynccl_comm.all_reduce.return_value = expected
    communicator.qr_comm = None
    communicator.fi_pcie_ipc_ar_comm = None
    communicator.fi_ar_comm = None
    communicator.use_aiter_allreduce = False
    communicator.aiter_ar_comm = None
    communicator.ca_comm = None
    communicator.roce_oneshot_comm = None
    communicator.symm_mem_comm = None
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    assert communicator.all_reduce(_fake_tensor((4, 32))) is expected


def test_cuda_communicator_dispatches_roce_and_preserves_batch_invariance(
    monkeypatch,
):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.world_size = 2
    communicator.pynccl_comm = Mock(world_size=2, disabled=False)
    communicator.qr_comm = None
    communicator.fi_pcie_ipc_ar_comm = None
    communicator.fi_ar_comm = None
    communicator.use_aiter_allreduce = False
    communicator.aiter_ar_comm = None
    communicator.ca_comm = None
    communicator.symm_mem_comm = None
    communicator._all_gather_via_symm_mem = False

    roce_comm = Mock(disabled=False)
    ar_out = object()
    ag_out = object()
    rs_out = object()
    roce_comm.should_all_reduce.return_value = True
    roce_comm.all_reduce.return_value = ar_out
    roce_comm.should_all_gather.return_value = True
    roce_comm.all_gather.return_value = ag_out
    roce_comm.should_reduce_scatter.return_value = True
    roce_comm.reduce_scatter.return_value = rs_out
    communicator.roce_oneshot_comm = roce_comm
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_ag_rs", lambda *_: False
    )

    inp = _fake_tensor((4, 32), torch.bfloat16)
    assert communicator.all_reduce(inp) is ar_out
    assert communicator.all_gather(inp, dim=0) is ag_out
    assert communicator.reduce_scatter(inp, dim=0) is rs_out
    communicator.pynccl_comm.all_reduce.assert_not_called()

    # Above cutoff falls back cleanly to PyNCCL.
    roce_comm.should_all_reduce.return_value = False
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "0")
    nccl_out = object()
    communicator.pynccl_comm.all_reduce.return_value = nccl_out
    assert communicator.all_reduce(inp) is nccl_out


def test_capture_and_destroy_lifecycle(monkeypatch):
    events: list[str] = []

    @contextmanager
    def fake_capture():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    runtime = SimpleNamespace(
        capture=fake_capture,
        close=lambda: events.append("close"),
    )
    comm = _active_comm(runtime=runtime)
    with pytest.raises(RuntimeError, match="boom"), comm.capture():
        raise RuntimeError("boom")
    comm.destroy()
    assert comm.disabled is True
    assert comm.runtime is None
    assert events == ["enter", "exit", "close"]

    # GroupCoordinator.destroy releases communicator before process groups.
    coord = GroupCoordinator.__new__(GroupCoordinator)
    coord.device_communicator = SimpleNamespace(
        destroy=lambda: events.append("coord_destroy")
    )
    coord.device_group = object()
    coord.cpu_group = object()
    coord.mq_broadcaster = None
    monkeypatch.setattr(
        dist, "destroy_process_group", lambda _g: events.append("pg_destroy")
    )
    coord.destroy()
    assert events[-3:] == ["coord_destroy", "pg_destroy", "pg_destroy"]
