# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed import parallel_state
from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators import custom_all_reduce as custom_ar
from vllm.distributed.device_communicators import (
    flashinfer_pcie_ipc_all_reduce as pcie_ipc,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.platforms.interface import DeviceCapability


def _uninitialized_comm() -> pcie_ipc.FlashInferPcieIpcAllReduce:
    comm = pcie_ipc.FlashInferPcieIpcAllReduce.__new__(
        pcie_ipc.FlashInferPcieIpcAllReduce
    )
    comm.disabled = False
    comm.force = False
    comm.group = object()
    comm.tune_group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = 4
    comm.rank = 0
    comm.workspace = None
    comm.hidden_dim = 0
    comm.dtype = None
    comm.max_size = None
    return comm


def test_setup_uses_exact_graph_capacity(monkeypatch, tmp_path):
    workspace = Mock()
    factory = Mock(return_value=workspace)
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=factory),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())

    comm = _uninitialized_comm()
    cache = tmp_path / "tp4.json"
    comm.setup(
        hidden_dim=4096,
        dtype=torch.bfloat16,
        capture_sizes=[32, 8, 16, 32],
        tune_cache=cache,
    )

    factory.assert_called_once_with(
        group=comm.group,
        max_numel=32 * 4096,
        dtype=torch.bfloat16,
        tune_batches=(8, 16, 32),
        tune_cache=str(cache),
    )
    workspace.tune.assert_called_once_with(
        [4096], dtype=torch.bfloat16, tune_group=comm.tune_group
    )
    workspace.prepare.assert_called_once_with(
        [(8, 4096), (16, 4096), (32, 4096)], dtype=torch.bfloat16
    )
    assert workspace.rebind_stream.call_count == 2


@pytest.mark.parametrize(
    ("shape", "dtype", "contiguous", "expected"),
    [
        ((16, 4096), torch.bfloat16, True, True),
        ((16, 2048), torch.bfloat16, True, False),
        ((16, 4096), torch.float16, True, False),
        ((16, 4096), torch.bfloat16, False, False),
    ],
)
def test_should_use_only_prepared_hidden_shape(shape, dtype, contiguous, expected):
    comm = _uninitialized_comm()
    comm.hidden_dim = 4096
    comm.dtype = torch.bfloat16
    comm.workspace = Mock()
    comm.workspace.supports.return_value = True
    inp = SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: contiguous,
        dim=lambda: len(shape),
        shape=shape,
        dtype=dtype,
    )

    assert comm.should_use(inp) is expected


def test_capture_rebinds_workspace_even_on_error(monkeypatch):
    comm = _uninitialized_comm()
    comm.workspace = Mock()
    synchronize = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)

    with pytest.raises(RuntimeError, match="capture failed"), comm.capture():
        raise RuntimeError("capture failed")

    assert synchronize.call_count == 2
    assert comm.workspace.rebind_stream.call_count == 2


def test_cuda_dispatch_prefers_pcie_ipc_before_existing_flashinfer(monkeypatch):
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.pynccl_comm = Mock(world_size=4)
    communicator.qr_comm = None
    communicator.fi_pcie_ipc_ar_comm = Mock()
    communicator.fi_pcie_ipc_ar_comm.should_use.return_value = True
    expected = object()
    communicator.fi_pcie_ipc_ar_comm.all_reduce.return_value = expected
    communicator.fi_ar_comm = Mock()
    communicator.aiter_ar_comm = None
    communicator.ca_comm = None
    communicator.symm_mem_comm = None
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    assert communicator.all_reduce(object()) is expected
    communicator.fi_ar_comm.should_use_fi_ar.assert_not_called()


def test_group_destroy_releases_communicator_before_process_groups(monkeypatch):
    events = []
    coordinator = GroupCoordinator.__new__(GroupCoordinator)
    coordinator.device_communicator = SimpleNamespace(
        destroy=lambda: events.append("communicator")
    )
    coordinator.device_group = object()
    coordinator.cpu_group = object()
    coordinator.mq_broadcaster = None
    monkeypatch.setattr(
        torch.distributed,
        "destroy_process_group",
        lambda _group: events.append("process_group"),
    )

    coordinator.destroy()

    assert events == ["communicator", "process_group", "process_group"]


@pytest.mark.parametrize(
    ("hidden_dim", "capture_sizes", "batches", "declines"),
    [
        pytest.param(4096, [1, 2, 4, 8], (1, 2), False, id="cut-at-limit"),
        pytest.param(16384, [1, 2], None, True, id="no-capture-size-fits"),
        pytest.param(4095, [1, 2], None, True, id="unaligned-hidden"),
    ],
)
def test_auto_mode_setup_respects_size_limit(
    monkeypatch, tmp_path, hidden_dim, capture_sizes, batches, declines
):
    """Auto mode prepares only the capture sizes under its 16 KiB limit, and
    declines at info level, without allocating, when none can be prepared."""
    factory = Mock()
    monkeypatch.setattr(
        pcie_ipc,
        "flashinfer_comm",
        SimpleNamespace(PcieIpcAllReduceWorkspace=factory),
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
    info = Mock()
    monkeypatch.setattr(pcie_ipc.logger, "info_once", info)
    comm = _uninitialized_comm()
    comm.max_size = 16 * 1024

    comm.setup(
        hidden_dim=hidden_dim,
        dtype=torch.bfloat16,
        capture_sizes=capture_sizes,
        tune_cache=tmp_path / "tp4.json",
    )

    assert comm.disabled is declines
    if declines:
        factory.assert_not_called()
        assert "falling back" in info.call_args.args[0]
    else:
        assert factory.call_args.kwargs["tune_batches"] == batches
        assert factory.call_args.kwargs["max_numel"] == batches[-1] * hidden_dim


class _ThreadedGroup:
    """In-process stand-in for a ``world_size``-rank group: one thread per rank.

    ``all_reduce`` is a real MIN collective across the threads, so the ranks pair
    up in whatever order the code issues collectives.
    """

    def __init__(self, world_size: int):
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=10)
        self.values = [0] * world_size
        self.local = threading.local()

    def rank(self, group=None) -> int:
        return self.local.rank

    def all_reduce(self, tensor, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        self.values[self.rank()] = int(tensor.item())
        self.barrier.wait()
        tensor.fill_(min(self.values))
        self.barrier.wait()

    def run(self, fn):
        results: list = [None] * self.world_size

        def target(rank):
            self.local.rank = rank
            try:
                results[rank] = fn()
            except Exception as e:
                results[rank] = e

        threads = [
            threading.Thread(target=target, args=(r,)) for r in range(self.world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results


def _construct_on_all_ranks(
    monkeypatch,
    *,
    force: bool,
    world_size: int = 4,
    no_p2p_ranks: tuple[int, ...] = (),
    no_kernel_ranks: tuple[int, ...] = (),
    nvlink: bool = False,
    capability: tuple[int, int] = (12, 0),
    skip_p2p_check: bool = False,
    functional_p2p: bool = True,
) -> list:
    """Construct the backend on every rank of a single-node TP group.

    Only the hardware and install probes are faked: ranks in ``no_p2p_ranks``
    cannot reach any peer, ranks in ``no_kernel_ranks`` cannot load the
    FlashInfer kernels, and ``nvlink`` is the NVML verdict for the group's GPUs.
    Without ``functional_p2p`` the driver reports P2P that the write/readback
    test then fails. Returns the constructed backend, or the raised exception,
    per rank.
    """
    group = _ThreadedGroup(world_size)
    monkeypatch.setattr(pcie_ipc, "_pcie_ipc_available", True)
    monkeypatch.setattr(pcie_ipc.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        pcie_ipc.current_platform,
        "get_device_capability",
        lambda: DeviceCapability(*capability),
    )
    monkeypatch.setattr(pcie_ipc.dist, "get_world_size", lambda g: world_size)
    monkeypatch.setattr(pcie_ipc.dist, "get_rank", group.rank)
    monkeypatch.setattr(pcie_ipc.dist, "all_reduce", group.all_reduce)
    monkeypatch.setattr(
        pcie_ipc, "in_the_same_node_as", lambda *a, **k: [True] * world_size
    )
    monkeypatch.setenv("VLLM_SKIP_P2P_CHECK", str(int(skip_p2p_check)))
    monkeypatch.setattr(
        custom_ar.current_platform,
        "logical_device_id_to_visible_device_id",
        lambda i: i,
    )
    monkeypatch.setattr(
        torch.cuda, "can_device_access_peer", lambda src, tgt: src not in no_p2p_ranks
    )
    monkeypatch.setattr(
        custom_ar,
        "gpu_p2p_access_check",
        lambda src, tgt: functional_p2p and src not in no_p2p_ranks,
    )
    monkeypatch.setattr(pcie_ipc, "_is_fully_connected", lambda *a: nvlink)
    monkeypatch.setattr(
        pcie_ipc,
        "_pcie_ipc_kernels_load",
        lambda: group.rank() not in no_kernel_ranks,
    )
    return group.run(
        lambda: pcie_ipc.FlashInferPcieIpcAllReduce(
            group=object(), tune_group=object(), device="cuda:0", force=force
        )
    )


@pytest.mark.parametrize(
    ("setup", "enabled"),
    [
        pytest.param({}, True, id="tp4-full-p2p-pcie-sm120"),
        pytest.param({"no_p2p_ranks": (1,)}, False, id="ranks-disagree-on-p2p"),
        pytest.param({"nvlink": True}, False, id="nvlink"),
        pytest.param({"custom_ar": False}, False, id="custom-ar-disabled"),
        pytest.param({"capability": (8, 9)}, False, id="unlisted-capability"),
        pytest.param({"no_kernel_ranks": (2,)}, False, id="kernels-unavailable"),
        pytest.param(
            {"skip_p2p_check": True, "functional_p2p": False},
            False,
            id="driver-p2p-fails-functional-check",
        ),
        pytest.param({"skip_p2p_check": True}, True, id="functional-check-passes"),
    ],
)
def test_auto_mode_enables_only_on_measured_full_p2p_pcie(monkeypatch, setup, enabled):
    """Auto mode never raises or warns, and every rank reaches the same verdict."""
    setup = dict(setup)
    monkeypatch.setattr(parallel_state, "_ENABLE_CUSTOM_ALL_REDUCE", True)
    parallel_state.set_custom_all_reduce(setup.pop("custom_ar", True))
    warn = Mock()
    monkeypatch.setattr(pcie_ipc.logger, "warning_once", warn)

    comms = _construct_on_all_ranks(monkeypatch, force=False, **setup)

    assert [not c.disabled for c in comms] == [enabled] * len(comms)
    warn.assert_not_called()


def test_force_enables_outside_auto_scope_without_size_limit(monkeypatch):
    comms = _construct_on_all_ranks(
        monkeypatch,
        force=True,
        nvlink=True,
        capability=(8, 9),
        no_kernel_ranks=(0,),
    )

    assert all(not c.disabled and c.max_size is None for c in comms)


def test_force_with_skip_p2p_check_trusts_driver(monkeypatch):
    comms = _construct_on_all_ranks(
        monkeypatch, force=True, skip_p2p_check=True, functional_p2p=False
    )

    assert all(not c.disabled for c in comms)


def test_force_without_peer_access_raises_on_every_rank(monkeypatch):
    """A forced backend must fail clearly at init rather than later in the IPC
    workspace, and on every rank so none is left waiting in a collective."""
    comms = _construct_on_all_ranks(monkeypatch, force=True, no_p2p_ranks=(1,))

    for c in comms:
        assert isinstance(c, ValueError)
        assert "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 requires" in str(c)
