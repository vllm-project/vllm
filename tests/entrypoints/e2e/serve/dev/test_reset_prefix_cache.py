# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import requests

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"


def test_reset_prefix_cache_reports_unsupported_external_reset(tmp_path):
    kv_transfer_config = {
        "kv_connector": "ExampleConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"shared_storage_path": str(tmp_path)},
    }
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "128",
        "--enforce-eager",
        "--load-format",
        "dummy",
        "--kv-transfer-config",
        json.dumps(kv_transfer_config),
    ]

    with RemoteOpenAIServer(
        MODEL_NAME,
        args,
        env_dict={"VLLM_SERVER_DEV_MODE": "1", "CUDA_VISIBLE_DEVICES": "0"},
    ) as server:
        response = requests.post(server.url_for("reset_prefix_cache"), timeout=30)
        assert response.status_code == 200
        assert response.json() == {"success": True}

        response = requests.post(
            server.url_for("reset_prefix_cache"),
            params={"reset_external": "true"},
            timeout=30,
        )
        assert response.status_code == 200
        assert response.json() == {"success": False}
