# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools
import io
import json

import numpy as np
import pybase64 as base64
import pytest
import torch

from tests.utils import RemoteOpenAIServer
from vllm.distributed.aux_output_connector.routed_experts_codec import (
    EliasFanoFormat,
    decode_reference,
)
from vllm.platforms import current_platform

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


@functools.cache
def _dense_first_routed_experts(**aux_output_config) -> np.ndarray:
    aux_output_config["enable_return_routed_experts"] = True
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


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Elias-Fano is CUDA-only")
def test_elias_fano_records_decode_to_the_compact_rows():
    """Elias-Fano records hold the sorted expert sets of the compact rows."""
    compact = _dense_first_routed_experts(compact_layers=True)
    records = _dense_first_routed_experts(routed_experts_encoding="elias_fano")

    fmt = EliasFanoFormat.create(num_experts=8, topk=2)
    assert records.dtype == np.uint8 and records.shape[1] == fmt.record_bytes(3)
    ids = decode_reference(torch.from_numpy(records), fmt, num_layers=3)
    np.testing.assert_array_equal(ids.numpy(), np.sort(compact, axis=-1))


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
