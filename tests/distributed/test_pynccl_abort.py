# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyNcclCommunicator.abort: bounded, and usable after a peer dies mid-collective."""

import multiprocessing as mp
import os
import signal
import threading
import time

import pytest
import torch

from vllm.distributed.device_communicators.pynccl import (
    NCCL_ABORT_WEDGED_EXIT_CODE,
    PyNcclCommunicator,
)


class _WedgedNccl:
    """ncclCommAbort that never returns, like an abort stuck on a dead peer."""

    def __init__(self):
        self.called = threading.Event()

    def ncclCommAbort(self, comm):
        self.called.set()
        threading.Event().wait()


def _fake_comm(nccl) -> PyNcclCommunicator:
    comm = PyNcclCommunicator.__new__(PyNcclCommunicator)
    comm.available, comm.disabled = True, False
    comm.nccl, comm.comm = nccl, None
    comm.device = torch.device("cuda", 0)
    comm._stream_comms = {}
    return comm


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="needs 1 GPU")
def test_abort_timeout_returns_false():
    nccl = _WedgedNccl()
    comm = _fake_comm(nccl)
    t0 = time.monotonic()
    assert comm.abort(timeout=0.5, exit_on_timeout=False) is False
    assert 0.4 < time.monotonic() - t0 < 5
    assert nccl.called.is_set() and comm.disabled
    assert comm.abort(timeout=0.5) is True  # already aborted: no-op


def _wedged_child():
    _fake_comm(_WedgedNccl()).abort(timeout=0.5)
    os._exit(0)  # not reached


@pytest.mark.skipif(torch.cuda.device_count() < 1, reason="needs 1 GPU")
def test_abort_timeout_exits_process():
    p = mp.get_context("spawn").Process(target=_wedged_child)
    p.start()
    p.join(60)
    assert p.exitcode == NCCL_ABORT_WEDGED_EXIT_CODE


def _rank(rank, world, out_q, cmd_q, numel):
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

    torch.cuda.set_device(rank)
    while True:
        cmd, uid = cmd_q.get()
        if cmd == "exit":
            os._exit(0)
        if cmd == "uid":
            out_q.put(("uid", bytes(NCCLLibrary().ncclGetUniqueId().internal)))
            continue
        comm = PyNcclCommunicator.from_unique_id_bytes(uid, rank, world, rank)
        t = torch.ones(numel, device="cuda")
        if cmd == "die":
            # Dies once the comm is up: the survivor's collective never completes.
            os.kill(os.getpid(), signal.SIGKILL)
        if cmd == "survive":
            comm.all_reduce(t)
            end = torch.cuda.Event()
            end.record()
            time.sleep(3)
            hung = not end.query()
            err = comm.get_async_error()
            t0 = time.monotonic()
            ok = comm.abort(timeout=30, exit_on_timeout=False)
            dt = time.monotonic() - t0
            torch.cuda.synchronize()
            out_q.put(("survive", hung, err, ok, dt))
        if cmd == "check":
            x = torch.full((1024,), float(rank + 1), device="cuda")
            out = comm.all_reduce(x)
            torch.cuda.synchronize()
            out_q.put(("check", rank, out[0].item()))
            comm.abort(timeout=30)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs 2 GPUs")
def test_abort_after_peer_death_then_reinit():
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    cmd0, cmd1 = ctx.Queue(), ctx.Queue()
    numel = 64 << 20

    def uid():
        cmd0.put(("uid", None))
        return out_q.get(timeout=120)[1]

    r0 = ctx.Process(target=_rank, args=(0, 2, out_q, cmd0, numel))
    r1 = ctx.Process(target=_rank, args=(1, 2, out_q, cmd1, numel))
    r0.start()
    r1.start()
    uid1 = uid()
    cmd0.put(("survive", uid1))
    cmd1.put(("die", uid1))
    r1.join(120)
    assert r1.exitcode == -signal.SIGKILL
    _, hung, err, ok, dt = out_q.get(timeout=180)
    assert hung, "the all_reduce completed although its peer died"
    assert err is not None
    assert ok and dt < 30

    # Re-init in the surviving process with a replacement peer.
    uid2 = uid()
    r1b = ctx.Process(target=_rank, args=(1, 2, out_q, cmd1, numel))
    r1b.start()
    cmd0.put(("check", uid2))
    cmd1.put(("check", uid2))
    got = sorted(out_q.get(timeout=180) for _ in range(2))
    assert [g[2] for g in got] == [3.0, 3.0]
    for q in (cmd0, cmd1):
        q.put(("exit", None))
    for p in (r0, r1b):
        p.join(60)
        assert p.exitcode == 0


@pytest.mark.parametrize("engine", ["nccl", "nccl_trainer", "sparse", "sparse_trainer"])
def test_engine_abort_drops_group(engine):
    from vllm.distributed.weight_transfer import nccl_engine, sparse_nccl_engine

    cls = {
        "nccl": nccl_engine.NCCLWeightTransferEngine,
        "nccl_trainer": nccl_engine.NCCLTrainerWeightTransferEngine,
        "sparse": sparse_nccl_engine.SparseNCCLWeightTransferEngine,
        "sparse_trainer": sparse_nccl_engine.SparseNCCLTrainerWeightTransferEngine,
    }[engine]
    calls = []

    class Group:
        def abort(self, timeout=None):
            calls.append(timeout)
            return True

    eng = cls.__new__(cls)
    eng.model_update_group = Group()
    assert eng.abort(timeout=1.5) is True
    assert calls == [1.5] and eng.model_update_group is None
    assert eng.abort() is True  # no group: no-op


class _Group:
    """Stands in for the transfer group's PyNcclCommunicator."""

    def __init__(self, fail=False):
        self.aborted = self.destroyed = False
        self.fail = fail
        self.device = torch.device("cpu")

    def abort(self, timeout=None):
        self.aborted = True
        return True

    def destroy(self):
        self.destroyed = True

    def broadcast(self, tensor, src, stream=None):
        if self.fail:
            raise RuntimeError("broadcast failed")


@pytest.mark.parametrize("sparse", [False, True])
def test_reinit_aborts_previous_group(monkeypatch, sparse):
    from vllm.distributed.weight_transfer import nccl_engine, sparse_nccl_engine

    old, new = _Group(), _Group()
    if sparse:
        cls = sparse_nccl_engine.SparseNCCLWeightTransferEngine
        eng = cls.__new__(cls)
        monkeypatch.setattr(eng, "_init_process_group", lambda info: new, raising=False)
    else:
        cls = nccl_engine.NCCLWeightTransferEngine
        eng = cls.__new__(cls)
        eng.parallel_config, eng._last_update_info = None, {}
        monkeypatch.setattr(nccl_engine, "worker_init_process_group", lambda i, p: new)
    eng.model_update_group = old
    info = nccl_engine.NCCLWeightTransferInitInfo(
        master_address="127.0.0.1", master_port=1, rank_offset=1, world_size=2
    )
    eng.init_transfer_engine(info)
    assert old.aborted and not old.destroyed
    assert eng.model_update_group is new and not new.aborted


def test_worker_receive_failure_aborts_group():
    from vllm.distributed.weight_transfer import nccl_engine

    cls = nccl_engine.NCCLWeightTransferEngine
    eng = cls.__new__(cls)
    eng.model_update_group = group = _Group(fail=True)
    eng.rank_offset, eng.packed, eng._plan = 1, False, None
    eng._last_update_info = {}
    eng.model = eng._default_model = type("M", (), {"load_weights": None})()
    eng.device = torch.device("cpu")
    info = nccl_engine.NCCLWeightTransferUpdateInfo(
        names=["w"], dtype_names=["float32"], shapes=[[4]]
    )
    with pytest.raises(RuntimeError, match="broadcast failed"):
        eng.receive_weights(info)
    assert group.aborted and eng.model_update_group is None


def test_sparse_worker_receive_failure_aborts_group():
    from vllm.distributed.weight_transfer import sparse_nccl_engine

    cls = sparse_nccl_engine.SparseNCCLWeightTransferEngine
    eng = cls.__new__(cls)
    eng.model_update_group = group = _Group(fail=True)
    eng._current_stream = lambda device: None
    info = sparse_nccl_engine.SparseNCCLWeightTransferUpdateInfo(
        names=["w"],
        dtype_names=["float32"],
        shapes=[[4]],
        num_updates_list=[2],
        wire_batch_bytes=1 << 20,
    )
    with pytest.raises(RuntimeError, match="broadcast failed"):
        eng.receive_weights(info)
    assert group.aborted and eng.model_update_group is None


class _SyncExecutor:
    """Runs the submitted call at once, so its future is done when checked."""

    def __init__(self, max_workers=None):
        pass

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future

        fut = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except Exception as e:
            fut.set_exception(e)
        return fut

    def shutdown(self, wait=True, cancel_futures=False):
        pass


@pytest.mark.parametrize("started", [False, True])
def test_trainer_send_failure_aborts_only_once_started(monkeypatch, started):
    from vllm.distributed.weight_transfer import nccl_engine

    cls = nccl_engine.NCCLTrainerWeightTransferEngine
    eng = cls.__new__(cls)
    eng.model_update_group = group = _Group()
    monkeypatch.setattr(nccl_engine, "ThreadPoolExecutor", _SyncExecutor)

    class Client:
        def update_weights(self, payload):
            if not started:
                raise ValueError("rejected before any NCCL call")

    def _broadcast(meta, src):
        raise RuntimeError("peer died")

    eng.client, eng._broadcast = Client(), _broadcast
    with pytest.raises(RuntimeError if started else ValueError):
        eng._send_update([], 0, reuse=True)
    # A rejected request leaves the group usable; a failed transfer does not.
    assert group.aborted is started
    assert (eng.model_update_group is None) is started
