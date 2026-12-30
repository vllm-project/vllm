# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Headless engine startup with an external frontend."""

import msgspec
import pytest
import zmq
from transformers import GPT2Config

from tests.utils import RemoteOpenAIServer


@pytest.mark.parametrize("explicit", [True, False], ids=["cli", "env"])
def test_headless_handshake_address(tmp_path, explicit):
    """The engine sends HELLO to the CLI address or the DP environment fallback."""
    GPT2Config(n_layer=1, n_head=1, n_embd=8).save_pretrained(tmp_path)

    class HeadlessEngine(RemoteOpenAIServer):
        def _wait_for_server(self, *, url: str, timeout: float):
            # Headless mode registers with its frontend instead of serving HTTP.
            assert frontend.poll(int(timeout * 1000)), "No engine HELLO"

    expected_host = "127.0.0.2" if explicit else "127.0.0.3"
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as frontend:
        port = frontend.bind_to_random_port(f"tcp://{expected_host}")
        args = [
            "--headless",
            "--skip-tokenizer-init",
            "--data-parallel-rpc-port",
            str(port),
        ]
        if explicit:
            args.extend(["--data-parallel-address", expected_host])
        env = {"VLLM_DP_MASTER_IP": "127.0.0.3"}
        with HeadlessEngine(
            str(tmp_path), args, env_dict=env, auto_port=False, max_wait_seconds=90
        ):
            _, hello = frontend.recv_multipart()
            assert msgspec.msgpack.decode(hello)["status"] == "HELLO"
