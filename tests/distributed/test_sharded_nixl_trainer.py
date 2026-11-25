# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NIXL transport's trainer side: the link between a trainer rank and its
server, and the server as a child process of the rank."""

import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from multiprocessing.connection import Connection

import pytest
import torch

import vllm.distributed.weight_transfer.sharded_nixl_trainer as trainer_mod
from vllm.distributed import nixl_utils
from vllm.distributed.weight_transfer import ParamMeta, WeightSource
from vllm.distributed.weight_transfer.sharded_nixl_engine import (
    NIXLConsumerAPI,
    ShardedNIXLWeightTransferInitInfo,
)
from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
    ShardedNIXLTrainerInitInfo,
    ShardedNIXLTrainerWeightTransferEngine,
    _NIXLTrainerServer,
    _serve_calls,
    _ServerLink,
    _start_server,
)

WAIT_S = 20.0
START_S = 300.0


class _Target:
    """Stands in for a trainer server behind the link."""

    def __init__(self):
        self.waiting = threading.Event()
        self.freed = threading.Event()
        self.error: str | None = None

    def add(self, a, b):
        return a + b

    def wait_freed(self):
        self.waiting.set()
        assert self.freed.wait(WAIT_S)
        if self.error is not None:
            raise RuntimeError(self.error)
        return [3]

    def refuse(self):
        raise ValueError("no such unit")

    def unsendable(self):
        return threading.Lock()

    def set_gather_error(self, message):
        self.error = message
        self.freed.set()


@pytest.fixture
def linked():
    """A link whose server end runs `_serve_calls` on a thread."""
    ours, theirs = socket.socketpair()
    target = _Target()
    served = threading.Thread(
        target=_serve_calls, args=(Connection(theirs.detach()), target), daemon=True
    )
    served.start()
    link = _ServerLink(ours)
    yield link, target, served
    link.close()
    served.join(WAIT_S)


def test_a_second_call_is_answered_while_the_first_waits(linked):
    """A failed sync is reported while the gather loop waits for freed
    units, so the link carries both."""
    link, target, _ = linked
    waiting = link.call("wait_freed")
    assert target.waiting.wait(WAIT_S)
    assert link.call("add", 2, 3).result(WAIT_S) == 5
    assert not waiting.done()
    link.call("set_gather_error", "a worker failed").result(WAIT_S)
    with pytest.raises(RuntimeError, match="failed in wait_freed.*a worker failed"):
        waiting.result(WAIT_S)


def test_a_failed_call_raises_on_the_rank_with_the_servers_words(linked):
    link, _, _ = linked
    with pytest.raises(RuntimeError, match="failed in refuse.*no such unit"):
        link.call("refuse").result(WAIT_S)
    with pytest.raises(RuntimeError, match="failed in unsendable.*not sent"):
        link.call("unsendable").result(WAIT_S)
    assert link.call("add", 1, 1).result(WAIT_S) == 2


def test_closing_the_ranks_end_stops_the_server_and_wakes_its_waits(linked):
    link, target, served = linked
    waiting = link.call("wait_freed")
    assert target.waiting.wait(WAIT_S)
    link.close()
    served.join(WAIT_S)
    assert not served.is_alive()
    assert target.error == "the trainer rank closed its link"
    with pytest.raises(RuntimeError, match="trainer server stopped"):
        waiting.result(WAIT_S)


def test_a_server_that_is_gone_fails_the_waiting_call_and_the_next():
    ours, theirs = socket.socketpair()
    link = _ServerLink(ours)
    try:
        waiting = link.call("wait_freed")
        theirs.close()
        with pytest.raises(RuntimeError, match="trainer server stopped"):
            waiting.result(WAIT_S)
        with pytest.raises(RuntimeError, match="trainer server stopped"):
            link.call("add", 1, 1)
    finally:
        link.close()


def test_a_server_that_cannot_start_says_why_and_exits():
    """The real program in a child process: it gets its end of the socket,
    answers the first call, and its process ends."""
    link = _start_server()
    try:
        with pytest.raises(RuntimeError, match="failed in start.*TypeError"):
            link.call("start", None, {"no_such_setting": 1}).result(START_S)
    finally:
        code = link.close()
    assert code not in (None, 0)


class _Source(WeightSource):
    def __init__(self, pairs):
        self._pairs = list(pairs)

    @cached_property
    def metadata(self):
        return [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in self._pairs]

    def iter_full(self):
        yield from self._pairs


class _NoClient:
    """A rank that is not the sender calls no worker."""


class _PackingServer(_NIXLTrainerServer):
    """The server, plus a call that hands a packed bucket back as bytes: on
    this transport a worker reads it over NIXL, which is not built yet."""

    def packed(self, consumer_id, seq, sync_idx):
        (flat,) = self.bucket(consumer_id, seq, sync_idx)
        return flat.storage_offset(), flat.cpu().numpy().tobytes()


_PACKING_PROGRAM = (
    "from tests.distributed.test_sharded_nixl_trainer import _PackingServer; "
    "from vllm.distributed.weight_transfer.sharded_nixl_trainer import "
    "_run_server; _run_server(_PackingServer)"
)


@pytest.mark.skipif(
    not (nixl_utils.is_nixl_available() and torch.cuda.is_available()),
    reason="needs NIXL and a GPU",
)
def test_a_rank_hands_its_units_to_its_server_which_packs_them(monkeypatch):
    """The real thing: the rank starts its server as a child process, a
    worker's transport registers with it over NIXL, the shared gather loop
    hands six units over CUDA IPC through the link, the server packs each
    into its NIXL-registered arena, and both stop."""
    monkeypatch.setattr(trainer_mod, "_SERVER_PROGRAM", _PACKING_PROGRAM)
    pairs = [
        (f"model.layers.{i}.w", torch.full((1 << 12,), i + 1.0, device="cuda"))
        for i in range(6)
    ]
    engine = ShardedNIXLTrainerWeightTransferEngine(
        client=_NoClient(),
        source=_Source(pairs),
        is_sender=False,
        init_info=ShardedNIXLTrainerInitInfo(
            rank=0, num_consumers=1, buffer_bytes=1 << 14, stall_timeout_s=60.0
        ),
    )
    engine._plan(1, 0)
    assert len(engine._owned_units) == 6
    engine._spawn_server()
    engine._server_names = engine._all_gather_server_names(1, 0)
    link = engine._server
    api = NIXLConsumerAPI()
    try:
        # as vLLM's init call carries it
        payload = json.loads(json.dumps(engine.get_worker_init_payload()))
        info = ShardedNIXLWeightTransferInitInfo(**payload)
        assert api.connect(info, 0) == 1
        buckets = [[(name, ((0, 1 << 12),))] for name, _ in pairs]
        # twice, as after a new plan: each time on a newly pinned arena
        for _ in range(2):
            arena = torch.empty(1 << 15, dtype=torch.uint8, device="cuda")
            api.pin(arena)
            api.register([buckets], None)
            api.unpin(arena)
        with ThreadPoolExecutor(max_workers=1) as rank:
            sync = rank.submit(engine.send_weights)
            for seq, (_, tensor) in enumerate(pairs):
                offset, raw = engine._remote("packed", 0, seq, 0).result(WAIT_S)
                got = torch.frombuffer(bytearray(raw), dtype=torch.float32)
                assert torch.equal(got, tensor.cpu())
                engine._rpc("release", offset)
            sync.result(WAIT_S)
        assert not engine._inflight
    finally:
        api.close()
        engine.shutdown()
    assert link._process.returncode == 0
