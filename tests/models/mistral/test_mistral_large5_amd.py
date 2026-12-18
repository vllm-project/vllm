# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend isolation and wide residual behavior for Mistral Large 5."""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.mistral_large5.amd import fp8_scales
from vllm.models.mistral.mistral_large5.amd.model import map_ml5_weight_name
from vllm.models.mistral.mistral_large5.amd.mtp import (
    MistralLarge5MTP,
    _shard_eagle_inputs,
    map_ml5_mtp_weight_name,
)
from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts import (
    MistralLarge5RocmQuantConfig,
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
method = "mistral_large5"
current_platform.verify_quantization(method)
assert ".amd." in get_quantization_config(method).__module__
assert not any("mistral_large5.nvidia" in name for name in sys.modules)
""",
        ],
        check=True,
        timeout=120,
    )


def test_amd_checkpoint_weight_mapping():
    trunk_weight = "layers.5.attention.indexer.wq_b.qscale_weight"
    draft_weight = "mtp_layers.0.shortcut_moe_pre_norm.weight"
    assert (
        map_ml5_weight_name(trunk_weight, [0, 0, 1, 1, 2, 3])
        == "model.layers.3.self_attn.indexer.wq_b.qscale_weight"
    )
    assert map_ml5_weight_name(draft_weight, [0]) is None
    assert map_ml5_mtp_weight_name(trunk_weight, 52, latent_moe_shortcut=True) is None
    assert (
        map_ml5_mtp_weight_name(draft_weight, 52, latent_moe_shortcut=True)
        == "model.layers.52.mlp.shortcut_norm.weight"
    )


def test_amd_mxfp8_scale_discovery_for_trunk_and_draft(monkeypatch):
    raw = {"quant_method": "mistral_large5", "mxfp8_linears": True}
    hf_config = SimpleNamespace(
        hybrid_layer_pattern="M*",
        layer_types=["linear_attention", "full_attention"],
        quantization_config=raw,
        moe_latent_size=32,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config, model_weights=None, model="preview", revision=None
    )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        load_config=SimpleNamespace(load_format="mistral"),
        quant_config=None,
    )
    names = {
        "layers.0.attention.w_beta.weight",
        "layers.2.routed_expert_up_proj.weight",
        "layers.2.routed_expert_up_proj.qscale_weight",
        "mtp_layers.0.routed_expert_up_proj.weight",
    }
    monkeypatch.setattr(fp8_scales, "_read_tensor_names", lambda *_a: frozenset(names))
    fp8_scales.exclude_ml5_modules_without_fp8_scales(vllm_config)

    trunk = MistralLarge5RocmQuantConfig.from_config(raw)
    assert trunk.is_layer_excluded("model.layers.0.self_attn.w_beta")
    assert not trunk.is_layer_excluded("model.layers.1.mlp.routed_expert_up_proj")
    assert trunk.is_layer_excluded("model.layers.1.self_attn.indexer.wq_b")

    draft = MistralLarge5RocmQuantConfig.from_config(
        {**raw, "quantize_indexer_q_projection": True}
    )
    fp8_scales.exclude_ml5_draft_latent_projections_without_fp8_scales(
        draft, model_config, "mistral"
    )
    assert draft.is_layer_excluded("model.layers.52.mlp.routed_expert_up_proj")
    assert not draft.is_layer_excluded("model.layers.52.self_attn.indexer.wq_b")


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
