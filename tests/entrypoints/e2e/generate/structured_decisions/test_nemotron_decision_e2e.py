# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed Nemotron Decision reads through /v1/systemone."""

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
REVISION = "0fd7092f83574b762c23aef162fe79b1c651b368"


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="packed Nemotron reads need CUDA FlashAttention",
)
@pytest.mark.skip_rust_frontend("does not support NemotronDecisionStrategy")
def test_packed_read_candidate_limit():
    """One sampled token per read exposes the checkpoint's 1,024-option limit."""
    max_tokens = 32768
    args = [
        "--revision",
        REVISION,
        "--max-model-len",
        str(max_tokens),
        "--max-num-batched-tokens",
        str(max_tokens),
        "--max-num-seqs",
        "2",
        "--enforce-eager",
        "--disable-flashinfer-autotune",
    ]

    def choice(width):
        return {
            "type": "choice",
            "instructions": "Which number?",
            "criteria": dict.fromkeys(map(str, range(width))),
        }

    # Keep every prompt row below max_logprobs and vary only the last question.
    questions = {f"q{i}": choice(16) for i in range(63)}
    reads = []
    with RemoteOpenAIServer(MODEL, args) as server:
        for width in (16, 17):
            questions["last"] = choice(width)
            response = requests.post(
                server.url_for("v1/systemone"),
                json={
                    "model": MODEL,
                    "state": "The number is 7.",
                    "questions": questions,
                    "read_kwargs": {
                        "decision_attention_layout": "state_sees_no_questions"
                    },
                },
                timeout=120,
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert list(body["answers"]) == list(questions)
            assert list(body["answers"]["last"]["probabilities"]) == list(
                questions["last"]["criteria"]
            )
            assert body["usage"]["input_tokens"] < max_tokens
            reads.append(body["usage"]["output_tokens"])

    assert reads == [1, 2]
