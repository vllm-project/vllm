# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import httpx

from tests.utils import RemoteOpenAIServer


def test_debug_response_logging_preserves_completion_stream():
    model = "facebook/opt-125m"
    with (
        RemoteOpenAIServer(
            model,
            ["--enforce-eager", "--max-model-len", "128", "--max-num-seqs", "2"],
            env_dict={"VLLM_DEBUG_LOG_API_SERVER_RESPONSE": "true"},
        ) as server,
        httpx.stream(
            "POST",
            server.url_for("v1/completions"),
            json={
                "model": model,
                "prompt": "The capital of France is",
                "stream": True,
                "temperature": 0,
                "max_tokens": 2,
                "ignore_eos": True,
            },
            timeout=120,  # The first CPU request can compile Triton kernels.
        ) as response,
    ):
        response.raise_for_status()
        events = [
            line.removeprefix("data: ")
            for line in response.iter_lines()
            if line.startswith("data: ")
        ]
    assert events and events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert chunks and all(chunk.get("choices") for chunk in chunks), chunks
    choices = [chunk["choices"][0] for chunk in chunks]
    assert "".join(choice["text"] for choice in choices)
    assert choices[-1]["finish_reason"] == "length"
