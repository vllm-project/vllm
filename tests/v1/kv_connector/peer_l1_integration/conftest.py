# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
import multiprocessing
import secrets
import signal
import socket
from contextlib import ExitStack

import pytest

from tests.v1.kv_connector.unit.peer_l1.utils import bind_control_pair
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index import PlacementIndex


def _serve(pipe, credential):
    def bind(port):
        # The same test also needs a contiguous pair for each of three owners.
        with ExitStack() as stack:
            for offset in range(2, 8):
                sock = stack.enter_context(socket.socket())
                sock.bind(("127.0.0.1", port + offset))
            return PlacementIndex(f"tcp://127.0.0.1:{port}", credential)

    index = bind_control_pair(bind)
    signal.signal(signal.SIGTERM, lambda *_: index.stop())
    try:
        pipe.send(index.endpoint)
        pipe.close()
        index.run()
    finally:
        index.close()


@pytest.fixture(params=("direct", "index"))
def peer_options(request, monkeypatch):
    if request.param == "direct":
        yield {}
        return
    secret = secrets.token_hex(32)
    monkeypatch.setenv("PEER_L1_TEST_SECRET", secret)
    context = multiprocessing.get_context("spawn")
    recv, send = context.Pipe(duplex=False)
    process = context.Process(
        target=_serve, args=(send, hashlib.sha256(secret.encode()).digest())
    )
    process.start()
    send.close()
    try:
        assert recv.poll(180), "Placement index did not start"
        endpoint = recv.recv()
        yield dict(
            index_endpoint=endpoint,
            control_host="127.0.0.1",
            control_port=int(endpoint.rsplit(":", 1)[1]) + 2,
            shared_secret_env="PEER_L1_TEST_SECRET",
        )
    finally:
        recv.close()
        process.terminate()
        process.join(15)
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0
