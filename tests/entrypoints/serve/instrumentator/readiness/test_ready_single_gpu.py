# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`/health_generate` against injected failures on a single GPU.

`/health` stays 200 for all of these; `/health_generate` must not.
"""

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

from .utils import PROBE_TIMEOUT_S, ready_probe_server

# The fault injection launches CUDA kernels.
pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")

MODEL = "hmellor/tiny-random-LlamaForCausalLM"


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


def test_failed_weight_update_is_not_ready_without_a_pause():
    """A failed transfer must fail readiness even if a caller omitted pause."""
    with RemoteOpenAIServer(
        "vllm/tiny-random-LlamaForCausalLM",
        [
            "--enforce-eager",
            "--max-model-len",
            "128",
            "--gpu-memory-utilization",
            "0.1",
            "--weight-transfer-config",
            '{"backend":"nccl"}',
        ],
        env_dict={"VLLM_SERVER_DEV_MODE": "1"},
    ) as server:
        assert (
            requests.get(server.url_for("health_generate"), timeout=30).status_code
            == 200
        )
        requests.post(
            server.url_for("start_weight_update"), json={}, timeout=30
        ).raise_for_status()
        failed = requests.post(
            server.url_for("update_weights"),
            json={
                "update_info": {
                    "names": ["model.norm.weight"],
                    "dtype_names": ["float32"],
                    "shapes": [[1]],
                }
            },
            timeout=30,
        )
        assert failed.status_code == 500
        info = requests.get(server.url_for("weight_info"), timeout=30)
        info.raise_for_status()
        assert info.json()["state"] == "poisoned"
        readiness = requests.get(server.url_for("health_generate"), timeout=30)
        assert readiness.status_code == 503
        assert readiness.json()["reason"] == "probe_failed"
        assert requests.get(server.url_for("health"), timeout=30).status_code == 200
