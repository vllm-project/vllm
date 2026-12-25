# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json
import os
from itertools import product

import httpx
import numpy as np
import pybase64 as base64
import pytest

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "TitanML/tiny-mixtral"

# tiny-mixtral config: 8 local experts, top-2 routing, 2 hidden layers.
# Its published sliding window is incompatible with AuxOutput retention.
NUM_LOCAL_EXPERTS = 8
NUM_EXPERTS_PER_TOK = 2
NUM_HIDDEN_LAYERS = 2


def decode_routed_experts(encoded: str | None) -> np.ndarray:
    assert encoded is not None
    routed_experts = np.load(io.BytesIO(base64.b64decode(encoded)))
    assert routed_experts.ndim == 3
    num_tokens, num_layers, topk = routed_experts.shape
    assert num_tokens > 0
    assert num_layers == NUM_HIDDEN_LAYERS
    assert topk == NUM_EXPERTS_PER_TOK
    assert (routed_experts >= 0).all()
    assert (routed_experts < NUM_LOCAL_EXPERTS).all()
    return routed_experts


# Layer 0 is dense (first_k_dense_replace=1); layers 1-3 route 2 of 8 experts.
DENSE_FIRST_MODEL = "vllm/tiny-random-DeepseekV2ForCausalLM"


@pytest.mark.skip_rust_frontend("OpenAI auxiliary object listings are Python-only")
def test_openai_aux_object_windows():
    """Both OpenAI routes preserve windows and deliver final object listings."""
    model = os.getenv("VLLM_TEST_MODEL", "Qwen/Qwen3-0.6B")
    config = {
        "enable_return_hidden_states": True,
        "return_topk_logprobs": 8,
        "object_key_prefix": "openai-window-test",
        "object_store": "tests.distributed.aux_output_connector.utils.DictObjectStore",
    }
    args = [
        "--max-model-len",
        "256",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "64",
        "--gpu-memory-utilization",
        "0.35",
        "--enforce-eager",
        "--enable-prefix-caching",
        "--aux-output-config",
        json.dumps(config),
    ]
    with RemoteOpenAIServer(model, args) as remote, httpx.Client(timeout=120) as client:
        for chat, stream, window in product(
            [False, True], [False, True], [[1, 3], [10, 10], None]
        ):
            endpoint = "v1/chat/completions" if chat else "v1/completions"
            prompt = (
                {"messages": [{"role": "user", "content": "Say hello."}]}
                if chat
                else {"prompt": [100, 200, 300, 400]}
            )
            response = client.post(
                remote.url_for(endpoint),
                json={
                    "model": model,
                    **prompt,
                    "stream": stream,
                    "temperature": 0,
                    "max_tokens": 4,
                    "min_tokens": 4,
                    "ignore_eos": True,
                    "aux_output_range": window,
                },
            )
            assert response.status_code == 200, response.text
            messages = (
                [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                if stream
                else [response.json()]
            )
            choices = [choice for msg in messages for choice in msg["choices"]]
            for choice in choices[:-1]:
                assert choice.get("aux_objects") is None
            final = choices[-1]
            assert final["finish_reason"] == "length"
            objects = final["aux_objects"]
            if window == [1, 3]:
                assert objects
                assert [(start, end) for _, start, end in objects] == [(1, 3)]
                assert all(
                    key.startswith("openai-window-test/") for key, _, _ in objects
                )
            else:
                assert objects == []


def _dense_first_routed_experts(compact_layers: bool) -> np.ndarray:
    aux_output_config = {
        "enable_return_routed_experts": True,
        "compact_layers": compact_layers,
    }
    args = [
        "--max-model-len",
        "256",
        "--enforce-eager",
        "--aux-output-config",
        json.dumps(aux_output_config),
    ]
    with RemoteOpenAIServer(DENSE_FIRST_MODEL, args) as server:
        result = server.get_client().completions.create(
            model=DENSE_FIRST_MODEL, prompt="Hello, world", max_tokens=10, temperature=0
        )
    encoded = result.model_dump()["choices"][0]["routed_experts"]
    return np.load(io.BytesIO(base64.b64decode(encoded)))


# Runs before the module-scoped server fixture so two engines never share the GPU.
def test_compact_layers_return_only_moe_layer_rows():
    """compact_layers returns the full layout's MoE rows and no dense row."""
    full = _dense_first_routed_experts(compact_layers=False)
    compact = _dense_first_routed_experts(compact_layers=True)

    assert full.shape[1:] == (4, 2) and not full[:, 0].any()
    np.testing.assert_array_equal(compact, full[:, 1:])


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        "256",
        "--max-num-seqs",
        "32",
        "--enforce-eager",
        "--enable-return-routed-experts",
        "--hf-overrides",
        '{"sliding_window": null}',
    ]
    with RemoteOpenAIServer(
        MODEL_NAME,
        args,
    ) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_routed_experts(server):
    """Test that /v1/completions returns routed_experts when enabled."""
    async with server.get_async_client() as client:
        result = await client.completions.create(
            model=MODEL_NAME,
            prompt="Hello, world",
            max_tokens=10,
            temperature=0,
            extra_body={"return_token_ids": True},
        )

        choice = result.model_dump()["choices"][0]

        assert choice["token_ids"] is not None
        assert result.usage is not None
        routed_experts = decode_routed_experts(choice["routed_experts"])
        assert len(routed_experts) == (
            result.usage.prompt_tokens + len(choice["token_ids"]) - 1
        )


@pytest.mark.skip_rust_frontend("OpenAI auxiliary windows are Python-only")
@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("window", [[1, 3], None])
def test_openai_aux_window_requires_object_delivery(server, chat, window):
    endpoint = "v1/chat/completions" if chat else "v1/completions"
    prompt = (
        {"messages": [{"role": "user", "content": "Hi"}]}
        if chat
        else {"prompt": [100, 200]}
    )
    response = httpx.post(
        server.url_for(endpoint),
        json={
            "model": MODEL_NAME,
            **prompt,
            "max_tokens": 2,
            "aux_output_range": window,
        },
    )
    assert response.status_code == 400, response.text
    assert "aux_output_range" in response.text
