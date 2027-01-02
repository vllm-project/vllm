# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

MODEL_NAME = "vllm/multilingual-e5-small"


@pytest.mark.skip_rust_frontend("has no pooling preprocessing timeout")
def test_pooling_preprocessing_times_out_for_text_input() -> None:
    args = [
        "--runner",
        "pooling",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--max-model-len",
        "512",
    ]
    if current_platform.is_rocm():
        args.extend(("--max-num-seqs", "1"))

    with RemoteOpenAIServer(
        MODEL_NAME, args, env_dict={"VLLM_POOLING_PREPROCESSING_TIMEOUT_S": "1e-9"}
    ) as deadline_server:
        for endpoint in ("pooling", "v1/embeddings"):
            response = requests.post(
                deadline_server.url_for(endpoint),
                json={"model": MODEL_NAME, "input": "Hello"},
                timeout=10,
            )
            assert response.status_code == 500, response.text
            error = response.json()["error"]
            assert "Pooling preprocessing timed out" in error["message"]
