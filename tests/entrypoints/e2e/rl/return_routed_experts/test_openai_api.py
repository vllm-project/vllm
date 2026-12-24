# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import json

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
