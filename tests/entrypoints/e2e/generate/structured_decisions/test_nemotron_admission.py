# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron queue admission counts packed reads across both decision APIs."""

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skipif(
        not current_platform.is_cuda(),
        reason="packed Nemotron reads need CUDA FlashAttention",
    ),
    pytest.mark.skip_rust_frontend("does not support NemotronDecisionStrategy"),
]

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
REVISION = "0fd7092f83574b762c23aef162fe79b1c651b368"


@pytest.fixture(scope="module")
def server():
    args = [
        "--revision",
        REVISION,
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "2",
        "--max-num-queued-reqs",
        "1",
        "--max-logprobs",
        "2",
        "--enforce-eager",
        "--disable-flashinfer-autotune",
    ]
    with RemoteOpenAIServer(MODEL, args) as server:
        yield server


@pytest.mark.parametrize("endpoint", ["systemone", "decisions"])
def test_one_slot_admits_one_packed_read(server, endpoint):
    state = "The light is green."
    questions = [
        ("Is the light on?", ["yes", "no"]),
        ("What color is it?", ["red", "green", "blue"]),
    ]

    def ask(items, layout):
        body = {"model": MODEL, "read_kwargs": {"decision_attention_layout": layout}}
        if endpoint == "systemone":
            body["state"] = state
            body["questions"] = {
                name: {
                    "type": "choice",
                    "instructions": name,
                    "criteria": dict.fromkeys(options),
                }
                for name, options in items
            }
        else:
            body["input"] = state
            body["questions"] = [
                {
                    "type": "choice",
                    "name": name,
                    "instructions": name,
                    "choices": [{"value": value} for value in options],
                }
                for name, options in items
            ]
        return requests.post(server.url_for(f"v1/{endpoint}"), json=body, timeout=120)

    # Only non-final questions need prompt logprobs, capped at two here.
    packed = "state_sees_no_questions"
    for response in (
        ask(questions, "state_sees_own_question"),
        ask(questions[::-1], packed),
    ):
        assert response.status_code == 503, response.text
        assert "cannot accept new requests" in response.json()["error"]["message"]

    response = ask(questions, packed)
    assert response.status_code == 200, response.text
    body = response.json()
    answers = body["answers"]
    names = list(answers) if endpoint == "systemone" else [a["name"] for a in answers]
    assert names == [name for name, _ in questions]
    assert body["usage"]["output_tokens"] == 1
