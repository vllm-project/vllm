# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`/health_generate` against injected failures on a single GPU.

`/health` stays 200 for all of these; `/health_generate` must not.
"""

import time
from pathlib import Path

import pytest

from vllm.platforms import current_platform

from .utils import PROBE_TIMEOUT_S, ready_probe_server

# The fault injection launches CUDA kernels.
pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")

MODEL = "vllm/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def server():
    with ready_probe_server(MODEL, []) as srv:
        yield srv


def test_no_false_positive(server):
    """A healthy engine stays ready when idle and under sustained load."""
    assert server.stays_ready(PROBE_TIMEOUT_S + 3)
    with server.busy() as statuses:
        assert server.stays_ready(PROBE_TIMEOUT_S + 3)
    assert statuses and set(statuses) == {200}


@pytest.mark.parametrize("fault", ["fault_ima_now", "fault_ima_on_next_forward"])
def test_cuda_error_while_idle(fault: str):
    """An async CUDA fault that nothing has synchronized on yet, raised before
    or during the probe's own forward pass, fails that same `/health_generate` call."""
    with ready_probe_server(MODEL, []) as srv:
        assert srv.status() == 200
        srv.rpc(fault, "0")
        assert srv.status("/health") == 200
        assert srv.status() == 503


def test_blocked_generation_times_out_until_server_replacement(tmp_path: Path):
    entered = tmp_path / "forward-entered"
    serve_args = ["--dtype", "half"]
    with ready_probe_server(MODEL, serve_args) as srv:
        assert srv.status() == 200
        srv.rpc("fault_block_next_forward", str(entered))
        srv.generate_in_background(max_tokens=1)

        # Start the probe only after a generation request has entered forward.
        deadline = time.monotonic() + 30
        while not entered.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert entered.exists(), "Generation did not enter the blocked forward pass"

        assert srv.status() == 503
        assert srv.ready_body().get("reason") == "probe_timeout"
        assert srv.status("/health") == 200

    with ready_probe_server(MODEL, serve_args) as replacement:
        assert replacement.status() == 200
        with replacement.server.get_client(timeout=30) as client:
            result = client.completions.create(
                model=MODEL, prompt="Hello", max_tokens=1, temperature=0
            )
        assert result.usage is not None
        assert result.usage.completion_tokens == 1
