# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Malformed messages must not kill the DP coordinator.

A frame that fails to decode used to raise out of the coordinator's receive
loop and terminate the process. Engines and front-ends then stall waiting on
the coordinator until the DP RPC timeout expires. The coordinator should log
and drop the message instead.
"""

import multiprocessing as mp

import msgspec.msgpack
import zmq

from vllm.utils.network_utils import get_open_port
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.coordinator import DPCoordinatorProc
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.serial_utils import MsgpackEncoder

STARTUP_TIMEOUT_MS = 120_000
MESSAGE_TIMEOUT_MS = 10_000
BAD_FRAME = b"\xc1not-a-msgpack-map"


def _run_coordinator(engine_count: int, front: str, out: str, back: str) -> None:
    DPCoordinatorProc(engine_count=engine_count).process_input_socket(front, out, back)


def _recv(sock: zmq.Socket, timeout_ms: int = MESSAGE_TIMEOUT_MS) -> bytes:
    assert sock.poll(timeout_ms), "timed out waiting for coordinator message"
    return sock.recv()


def test_dp_coordinator_drops_malformed_messages():
    ctx = mp.get_context("spawn")
    front_addr = f"tcp://127.0.0.1:{get_open_port()}"
    out_addr = f"tcp://127.0.0.1:{get_open_port()}"
    back_addr = f"tcp://127.0.0.1:{get_open_port()}"

    proc = ctx.Process(
        target=_run_coordinator,
        args=(1, front_addr, out_addr, back_addr),
        daemon=True,
    )
    proc.start()

    zctx = zmq.Context()
    # Plays the single DP engine: subscribes for START_DP_WAVE broadcasts and
    # pushes scheduler stats back to the coordinator.
    engine_sub = zctx.socket(zmq.SUB)
    engine_sub.setsockopt(zmq.SUBSCRIBE, b"")
    engine_sub.connect(back_addr)
    engine_push = zctx.socket(zmq.PUSH)
    engine_push.connect(out_addr)
    # Plays a front-end.
    front_sub = zctx.socket(zmq.XSUB)
    front_sub.connect(front_addr)
    front_sub.send(b"\x01")  # subscribe to everything

    encoder = MsgpackEncoder()

    def send_stats(step: int) -> None:
        stats = EngineCoreOutputs(
            engine_index=0,
            scheduler_stats=SchedulerStats(
                num_running_reqs=1,
                kv_cache_usage=0.25,
                step_counter=step,
            ),
        )
        engine_push.send_multipart(encoder.encode(stats))

    expected = [[[0, 1, 0.25]], 0, False]

    try:
        # The coordinator waits for all engines to subscribe before starting.
        assert _recv(engine_sub, STARTUP_TIMEOUT_MS) == b"READY"

        # Garbage from an engine.
        engine_push.send(BAD_FRAME)
        send_stats(step=1)
        assert msgspec.msgpack.decode(_recv(front_sub)) == expected

        # Garbage from a front-end. b"\x01"/b"\x00" would be treated as a
        # subscription message, so use a different first byte.
        front_sub.send(BAD_FRAME)
        send_stats(step=2)
        assert msgspec.msgpack.decode(_recv(front_sub)) == expected

        assert proc.is_alive()
    finally:
        for sock in (engine_push, engine_sub, front_sub):
            sock.close(linger=0)
        zctx.term()
        proc.terminate()
        proc.join()
