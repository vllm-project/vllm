# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accelerator-free tests for the `torch_dist` weight-transfer backend.

Real transfers are covered by `test_nccl_weight_transfer_from_multiple_sources`.
"""

import atexit
import multiprocessing as mp
import threading
from unittest.mock import MagicMock

import pytest
import torch

import vllm.distributed.weight_transfer.nccl_common as nccl_common
import vllm.distributed.weight_transfer.torch_dist_engine as torch_dist_engine
import vllm.distributed.weight_transfer.torch_dist_transport as torch_dist_transport
from vllm.distributed.weight_transfer.factory import (
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.torch_dist_transport import TorchDistTransport
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


@pytest.fixture
def not_cuda_alike(monkeypatch: pytest.MonkeyPatch):
    """Make the current platform look like an accelerator without NCCL."""
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)


def _make_transport(process_group=None) -> TorchDistTransport:
    """A communicator over a stand-in group, with its atexit hook unregistered."""
    comm = TorchDistTransport(
        process_group if process_group is not None else MagicMock(),
        torch.device("cpu"),
        rank=0,
    )
    atexit.unregister(comm.destroy)
    return comm


@pytest.fixture
def fake_create(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Record the `TorchDistTransport.create` arguments instead of joining."""
    seen: dict[str, object] = {}

    def create(master_address, master_port, rank, world_size):
        seen.update(
            master_address=master_address,
            master_port=master_port,
            rank=rank,
            world_size=world_size,
        )
        return MagicMock()

    monkeypatch.setattr(TorchDistTransport, "create", create)
    return seen


class TestBackend:
    def test_factories_resolve_torch_dist(self):
        assert (
            WeightTransferEngineFactory._resolve_engine("torch_dist")
            is torch_dist_engine.TorchDistWeightTransferEngine
        )
        assert (
            WeightTransferTrainerFactory._resolve_engine("torch_dist")
            is torch_dist_engine.TorchDistTrainerWeightTransferEngine
        )

    def test_trainer_joins_over_the_transport(self, fake_create):
        torch_dist_engine.trainer_init(
            {"master_address": "127.0.0.1", "master_port": 12345, "world_size": 3},
            rank=1,
        )
        assert fake_create == {
            "master_address": "127.0.0.1",
            "master_port": 12345,
            "rank": 1,
            "world_size": 3,
        }

    def test_rejects_unique_id_rendezvous(self):
        # An ncclUniqueId is only meaningful to NCCL.
        with pytest.raises(ValueError, match="nccl_unique_id_b64"):
            torch_dist_engine.TorchDistWeightTransferInitInfo(
                nccl_unique_id_b64="AA==", rank_offset=1, world_size=2
            )

    def test_nccl_points_to_torch_dist_off_cuda(self, not_cuda_alike):
        with pytest.raises(RuntimeError, match="torch_dist"):
            nccl_common._require_usable_communicator(MagicMock(disabled=True))


class TestBroadcast:
    def test_addresses_the_sender_within_the_group(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        calls: list[tuple[str, int | None]] = []
        entered: list[object] = []

        class FakeStream:
            def __enter__(self):
                entered.append(self)

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(
            torch_dist_transport.dist,
            "broadcast",
            lambda tensor, group_src, group: calls.append(("broadcast", group_src)),
        )
        monkeypatch.setattr(
            torch_dist_transport.dist,
            "barrier",
            lambda group: calls.append(("barrier", None)),
        )

        comm = _make_transport()
        comm.broadcast(torch.zeros(4), src=0)
        stream = FakeStream()
        comm.broadcast(torch.zeros(4), src=0, stream=stream)

        # `group_src`, not `src`: the trainer is rank 0 of the transfer group but
        # has no rank in the workers' global group. And one barrier per tensor,
        # which oneCCL needs to stay coupled to the far end.
        assert calls == [("broadcast", 0), ("barrier", None)] * 2
        # A caller that names a stream gets the collective ordered against it, and
        # one that does not is left on the current stream rather than given some
        # other one.
        assert entered == [stream]

    def test_refuses_after_destroy(self):
        comm = _make_transport()
        comm.destroy()
        comm._reaper.join(timeout=10)
        with pytest.raises(RuntimeError, match="destroyed"):
            comm.broadcast(torch.zeros(4), src=0)


class TestDestroy:
    def test_leaves_the_group_off_the_caller(self):
        aborted_on: list[str] = []
        shutdowns: list[None] = []
        released = threading.Event()

        class Group:
            def abort(self):
                aborted_on.append(threading.current_thread().name)

            def shutdown(self):
                shutdowns.append(None)

            def __del__(self):
                released.set()

        comm = _make_transport(Group())
        comm.destroy()
        # Idempotent: a trainer may close explicitly and still hit the atexit hook.
        comm.destroy()
        assert comm._reaper is not None
        assert comm._reaper.daemon
        comm._reaper.join(timeout=10)

        # Freeing the group can block on the peer, so it happens on the reaper,
        # which also drops the last reference. `abort()`, never `shutdown()`:
        # shutdown waits for the peer (or dies if it is gone) on oneCCL.
        assert aborted_on == ["weight-transfer-pg-reaper"]
        assert not shutdowns
        assert released.is_set()
        assert comm.disabled
        assert comm.process_group is None


def _broadcast_between_processes(rank: int, port: int, results) -> None:
    torch.accelerator.set_device_index(rank)
    comm = TorchDistTransport.create("127.0.0.1", port, rank, world_size=2)
    tensor = torch.full((1 << 20,), 7.0 if rank == 0 else 0.0, device=comm.device)
    comm.broadcast(tensor, src=0)
    torch.accelerator.synchronize()
    results[rank] = bool((tensor == 7.0).all())
    comm.destroy()


@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="needs 2 accelerators")
def test_broadcast_reaches_the_other_process():
    """A real transfer over the platform's backend (`xccl` on XPU)."""
    ctx = mp.get_context("spawn")
    port = get_open_port()
    with ctx.Manager() as manager:
        results = manager.dict()
        procs = [
            ctx.Process(target=_broadcast_between_processes, args=(r, port, results))
            for r in range(2)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
        hung = [p for p in procs if p.is_alive()]
        for p in hung:
            p.kill()
        assert not hung, "broadcast did not finish within 120 s"
        assert dict(results) == {0: True, 1: True}
