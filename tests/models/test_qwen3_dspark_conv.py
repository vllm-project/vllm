# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tests.models.cosmos4_utils import write_dspec_configs, write_dspec_weights
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.models.qwen3_dspark_conv import Qwen3DSparkConvForCausalLM
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.dspark.conv_speculator import DSparkConvSpeculator

LoadedDraft = tuple[Qwen3DSparkConvForCausalLM, dict[str, torch.Tensor], VllmConfig]


@pytest.fixture
def loaded_draft(tmp_path: Path, dist_init: None) -> LoadedDraft:
    target, draft = write_dspec_configs(tmp_path)
    weights = write_dspec_weights(draft)
    config = EngineArgs(
        model=str(target),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        enforce_eager=True,
    ).create_engine_config()
    # Construct the layers independently of the speculative GPU runner.
    config.speculative_config = SpeculativeConfig(
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
        method="dspark",
        model=str(draft),
        num_speculative_tokens=8,
    )
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        model = Qwen3DSparkConvForCausalLM(vllm_config=config)
        model.load_weights(load_file(draft / "model.safetensors").items())
    return model, weights, config


def test_anchor_convolutions_stop_at_request_boundary(
    loaded_draft: LoadedDraft,
) -> None:
    """The first token of request two must never read request one's last token."""
    model, weights, _ = loaded_draft
    layer = model.model.layers[0]
    for name in ("attention_conv", "mlp_conv"):
        conv = getattr(layer, name)
        base = weights[f"layers.0.{name}.base_kernel"]
        x = base.new_zeros(16, base.shape[-1])
        x[3] = x[7] = 1
        delta = x.new_zeros(16, conv.taps, conv.num_groups)
        output = conv.finish(x, delta)
        assert torch.equal(output[4], base[1, 1])
        assert torch.count_nonzero(output[8]) == 0


def test_exported_markov_mlp_conditions_on_state_and_token(
    loaded_draft: LoadedDraft,
) -> None:
    model, weights, _ = loaded_draft
    hidden = weights["norm.weight"].unsqueeze(0)
    embed = model.markov_embed(torch.tensor([17]))
    state = F.linear(hidden, weights["markov_hidden_mlp.state.weight"])
    token = F.linear(
        weights["markov_head.markov_w1.weight"][17:18],
        weights["markov_hidden_mlp.token.weight"],
    )
    expected = F.linear(F.silu(state + token), weights["markov_hidden_mlp.out.weight"])
    assert torch.equal(model.model.markov_hidden_mlp(hidden, embed), expected)


@torch.inference_mode()
def test_dspec_chain_preserves_predecessors_for_confidence(
    loaded_draft: LoadedDraft,
) -> None:
    """The anchor has no bias, but every position has a confidence score."""
    model, weights, config = loaded_draft
    with set_current_vllm_config(config):
        spec = DSparkConvSpeculator(config, torch.device("cpu"))
        spec.model = model
        spec.use_confidence_head = True
        for layer in (
            model.model.markov_head.markov_w2,
            model.model.confidence_head.proj,
        ):
            layer.quant_method.process_weights_after_loading(layer)

        anchors = torch.tensor([7, 9])
        hidden = weights["fc.weight"][:16, :128].contiguous() * 50
        logits = hidden.new_zeros(2, 8, 256)
        logits[:, 0, 17] = 0.0001
        tokens = torch.empty(2, 8, dtype=torch.long)
        scores = spec._sample_markov_chain(
            logits,
            hidden,
            anchors,
            torch.zeros_like(tokens),
            torch.zeros_like(tokens),
            tokens,
        )

    assert torch.equal(tokens[:, 0], torch.tensor([17, 17]))
    prev = torch.cat([anchors[:, None], tokens[:, :-1]], dim=1)
    emb = weights["markov_head.markov_w1.weight"][prev]
    for step in range(1, 8):
        delta = model.model.markov_hidden_mlp(hidden[step::8], emb[:, step])
        bias = F.linear(emb[:, step] + delta, weights["markov_head.markov_w2.weight"])
        assert torch.equal(tokens[:, step], bias.argmax(dim=1))
    inputs = torch.cat([hidden, emb.flatten(0, 1)], dim=1).float()
    expected = F.linear(inputs, weights["confidence_head.proj.weight"]).sigmoid()
    torch.testing.assert_close(scores, expected.view_as(tokens))


@pytest.mark.parametrize(
    ("omitted", "reported"),
    [
        ("markov_hidden_mlp.out.weight", "markov_hidden_mlp.out.weight"),
        ("layers.0.attention_conv.base_kernel", "attention_conv.base_kernel"),
        ("layers.1.self_attn.k_proj.weight", "qkv_proj.weight.k"),
        ("layers.1.mlp.gate_proj.weight", "gate_up_proj.weight.0"),
    ],
)
def test_incomplete_export_rejected(
    loaded_draft: LoadedDraft, omitted: str, reported: str
) -> None:
    model, weights, _ = loaded_draft
    del weights[omitted]
    with pytest.raises(ValueError, match=reported):
        model.load_weights(weights.items())
