# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral Large 5."""

import subprocess
import sys

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd.mtp import (
    MistralLarge5MTP,
    _shard_eagle_inputs,
)
from vllm.models.mistral.mistral_large5.amd.wide_residual import WideResidualConnection
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm")
def test_rocm_entry_points_do_not_import_nvidia():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.models.mistral import mistral_large5 as ml5
from vllm.platforms import current_platform

for name in ml5.__all__:
    assert ".amd." in getattr(ml5, name).__module__, name
for method in (
    "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts",
    "mistral_bf16_mxfp4_mxfp8_routed_experts",
):
    current_platform.verify_quantization(method)
    assert ".amd." in get_quantization_config(method).__module__
assert not any("mistral_large5.nvidia" in name for name in sys.modules)
""",
        ],
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wide_residual_writes_each_stream(dtype):
    connection = WideResidualConnection(num_residuals=3, max_forget=0.1)
    with torch.no_grad():
        connection.read_logit.copy_(torch.tensor([-1.0, 0.0, 1.0]))
        connection.write_logit.copy_(torch.tensor([0.5, 1.0, -0.5]))
        connection.retention_logit.copy_(torch.tensor([2.0, -1.0, 0.0]))
    streams = torch.arange(24, dtype=dtype).reshape(2, 3, 4)
    update = torch.tensor([[2, -3, 4, -5], [6, 7, -8, 9]], dtype=dtype)

    retention = (1 - 0.1 * torch.sigmoid(-connection.retention_logit)).to(dtype)
    write = (2 * torch.sigmoid(connection.write_logit)).to(dtype)
    written = connection.write(streams.flatten(-2), update)
    expected = torch.addcmul(
        streams * retention[None, :, None], update[:, None, :], write[None, :, None]
    )
    torch.testing.assert_close(written, expected.flatten(-2))
    expected_read = torch.einsum(
        "r,brd->bd", torch.sigmoid(connection.read_logit).to(dtype), expected
    )
    torch.testing.assert_close(connection.read(written), expected_read)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("precomputed", [False, True])
def test_mtp_embeddings_are_resolved_before_rank_local_projection(tp_size, precomputed):
    input_ids = torch.tensor([2, 3])
    embeds = torch.arange(16).reshape(2, 8)
    hidden = torch.arange(16, 32).reshape(2, 8)
    events = []

    class RankLocalModel(torch.nn.Module):
        def embed_input_ids(self, ids):
            events.append("embedding collective")
            torch.testing.assert_close(ids, input_ids)
            return embeds

        def forward(self, hidden_states, inputs_embeds):
            events.append("compiled projection")
            # The last rank never reads the embedding, but must still join
            # the vocabulary all-reduce when the caller provides token IDs.
            return _shard_eagle_inputs(
                inputs_embeds, hidden_states, tp_size - 1, tp_size
            )

    draft = MistralLarge5MTP.__new__(MistralLarge5MTP)
    torch.nn.Module.__init__(draft)
    draft.model = RankLocalModel()
    result = draft(input_ids, torch.arange(2), hidden, embeds if precomputed else None)
    expected_events = [] if precomputed else ["embedding collective"]
    assert events == [*expected_events, "compiled projection"]
    torch.testing.assert_close(result, hidden[:, -(16 // tp_size) :])
