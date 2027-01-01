# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import requests
from transformers import AutoConfig

from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.pooling.classify.protocol import ClassificationResponse

MODEL_NAME = "vllm/Qwen2.5-1.5B-apeach"
DTYPE = "float32"  # Use float32 to avoid NaN issue


def test_non_string_labels(tmp_path):
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.id2label = {0: 0, 1: 1}
    config.save_pretrained(tmp_path)

    args = [
        "--enforce-eager",
        "--max-model-len",
        "512",
        "--dtype",
        DTYPE,
        "--hf-config-path",
        str(tmp_path),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as server:
        response = requests.post(
            server.url_for("classify"),
            json={"model": MODEL_NAME, "input": "This product was excellent"},
        )

    response.raise_for_status()
    output = ClassificationResponse.model_validate(response.json())

    assert output.data[0].label in ["0", "1"]
