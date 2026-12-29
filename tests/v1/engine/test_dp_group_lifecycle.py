# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DP coordinator drains every rank when one starts a drain shutdown, so
that a multi-node DP group does not keep admitting work on unsignalled nodes."""

import contextlib
import queue
import time
from types import SimpleNamespace

import msgspec
import zmq

from vllm.utils.network_utils import make_zmq_socket
from vllm.utils.system_utils import get_mp_context
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.engine.coordinator import DPCoordinatorProc
from vllm.v1.engine.core import DPEngineCoreProc, EngineShutdownState
from vllm.v1.serial_utils import MsgpackEncoder


@contextlib.contextmanager
def coordinator(tmp_path, engine_count: int = 2):
    ctx = get_mp_context()
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=DPCoordinatorProc.run_coordinator,
        kwargs=dict(
            engine_count=engine_count,
            front_publish_address=f"ipc://{tmp_path}/front",
            back_output_address=f"ipc://{tmp_path}/out",
            back_publish_address=f"ipc://{tmp_path}/pub",
            zmq_addr_pipe=send,
        ),
        daemon=True,
    )
    proc.start()
    send.close()
    try:
        assert recv.poll(30)
        _, out_addr, pub_addr = recv.recv()
        zctx = zmq.Context()
        engines = []
        for _ in range(engine_count):
            sub = make_zmq_socket(zctx, pub_addr, zmq.XSUB, bind=False)
            sub.send(b"\x01")
            push = make_zmq_socket(zctx, out_addr, zmq.PUSH, bind=False)
            engines.append((sub, push))
        for sub, _ in engines:
            assert sub.poll(10_000)
            assert sub.recv() == b"READY"
        yield engines
        for sub, push in engines:
            sub.close(linger=0)
            push.close(linger=0)
        zctx.term()
    finally:
        proc.kill()
        proc.join()


def send(push, engine_index: int, **fields) -> None:
    outputs = EngineCoreOutputs(engine_index=engine_index, **fields)
    push.send_multipart(MsgpackEncoder().encode(outputs))


def received(sub, timeout_s: float) -> list[tuple[EngineCoreRequestType, object]]:
    messages = []
    deadline = time.monotonic() + timeout_s
    while (remaining := deadline - time.monotonic()) > 0:
        if not sub.poll(int(remaining * 1000)):
            break
        type_frame, payload = sub.recv_multipart()
        messages.append(
            (EngineCoreRequestType(type_frame), msgspec.msgpack.decode(payload))
        )
    return messages


def of_type(messages, request_type):
    return [payload for t, payload in messages if t == request_type]


def test_drain_shutdown_of_one_engine_drains_all_once(tmp_path):
    with coordinator(tmp_path) as engines:
        send(engines[1][1], 1, dp_shutdown=True)
        # The other engine echoes the shutdown once it starts draining.
        send(engines[0][1], 0, dp_shutdown=True)
        for sub, _ in engines:
            messages = received(sub, timeout_s=1)
            assert of_type(messages, EngineCoreRequestType.DP_SHUTDOWN) == [1]


class _StubScheduler:
    def has_requests(self) -> bool:
        return False

    def get_num_unfinished_requests(self) -> int:
        return 0

    def get_ec_connector(self):
        return None


def _dp_engine(num_clients: int = 2):
    engine = object.__new__(DPEngineCoreProc)
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine._shutdown_deadline = float("inf")
    engine.draining_dp_group = False
    engine.dp_group_drain = True
    engine.has_coordinator = True
    engine.engines_running = False
    engine.batch_queue = None
    engine.scheduler = _StubScheduler()
    engine.vllm_config = SimpleNamespace(shutdown_timeout=30)
    engine.addresses = SimpleNamespace(outputs=[f"out{i}" for i in range(num_clients)])
    engine.output_queue = queue.Queue()
    return engine


def _drain(output_queue) -> list:
    items = []
    while not output_queue.empty():
        items.append(output_queue.get_nowait())
    return items


def test_engine_drains_when_a_peer_starts_a_drain_shutdown():
    """An unsignalled rank drains, tells its front-ends to stop admitting, and
    steps once more with its peers before exiting."""
    engine = _dp_engine(num_clients=2)
    engine._handle_client_request(EngineCoreRequestType.DP_SHUTDOWN, 1)
    assert engine.shutdown_state == EngineShutdownState.REQUESTED

    assert engine._handle_shutdown()
    assert engine.shutdown_state == EngineShutdownState.SHUTTING_DOWN
    assert engine.engines_running and engine.draining_dp_group
    notices = _drain(engine.output_queue)
    assert sorted(client for client, _ in notices) == [-1, 0, 1]
    assert all(outputs.dp_shutdown for _, outputs in notices)
