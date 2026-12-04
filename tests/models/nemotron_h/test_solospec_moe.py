# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MoE layer of the Nemotron-H draft pass with shared routing against the
stock layer."""

import json

import pytest
import torch
from transformers import NemotronHConfig

from vllm.config import (
    ModelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_h.common.model import NemotronHMoEDecoderLayer
from vllm.models.nemotron_h.common.solospec_draft import _MoEDraftLayer
from vllm.models.nemotron_h.common.solospec_moe import (
    SoloSpecGroupedTopKRouter,
    shared_routing_moe,
)
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.solospec.config import SETTINGS_FILE
from vllm.v1.worker.gpu.spec_decode.solospec.routing import SharedRouting

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

NUM_SPEC = 7
BLOCK_LEN = 1 + NUM_SPEC
# The MoE layer of NVIDIA-Nemotron-3.5-Lightning-30B-A3B.
LIGHTNING_MOE = dict(
    hidden_size=2688,
    n_routed_experts=128,
    num_experts_per_tok=6,
    moe_intermediate_size=1856,
    moe_shared_expert_intermediate_size=3712,
    routed_scaling_factor=2.5,
    hybrid_override_pattern="E",
)


@pytest.fixture
def layer(dist_init, tmp_path) -> tuple[NemotronHMoEDecoderLayer, VllmConfig]:
    """A BF16 MoE decoder layer with random weights, built for a SoloSpec
    adapter with shared routing, and its config."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / SETTINGS_FILE).write_text(
        json.dumps({"mask_token_id": 0, "moe_routing": "shared"})
    )
    NemotronHConfig(**LIGHTNING_MOE).save_pretrained(tmp_path)
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), dtype="bfloat16")
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="solospec",
        num_speculative_tokens=NUM_SPEC,
        speculator_options={"adapter_path": str(adapter)},
    )
    config = vllm_config.model_config.hf_config
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        layer = NemotronHMoEDecoderLayer(
            config,
            layer_idx=0,
            parallel_config=vllm_config.parallel_config,
            prefix="model.layers.0",
        )
    torch.manual_seed(0)
    for parameter in layer.parameters():
        parameter.data.normal_(std=0.02)
    layer.norm.weight.data.fill_(1.0)
    # The score bias of the model's routers: large, spread little.
    layer.mixer.gate.e_score_correction_bias.data.normal_(50.0, 0.1)
    runner = layer.mixer.experts
    runner.routed_experts.quant_method.process_weights_after_loading(
        runner.routed_experts
    )
    runner.process_weights_after_loading()
    return layer, vllm_config


@torch.inference_mode()
def test_draft_moe_layer_equals_the_stock_layer_on_uniform_blocks(
    layer, workspace_init
):
    """The layer gets a router that asks for an expert kernel that takes the
    selected experts. When the rows of each block are equal, shared routing
    selects each row's own experts with its own weights: the draft forward,
    which runs the layer's gate, routed experts, shared expert and latent and
    scale steps itself, then gives the stock layer's output."""
    layer, vllm_config = layer
    runner = layer.mixer.experts
    assert isinstance(runner.router, SoloSpecGroupedTopKRouter)
    assert not runner.routed_experts.quant_method.is_monolithic
    moe = shared_routing_moe(
        layer.mixer, SharedRouting(BLOCK_LEN, torch.device("cuda")), vllm_config
    )
    assert moe is not None and moe.top_k == 6
    draft_layer = _MoEDraftLayer(layer, moe)
    num_blocks = 3
    hidden_states = torch.randn(num_blocks, 1, LIGHTNING_MOE["hidden_size"])
    hidden_states = hidden_states.expand(-1, BLOCK_LEN, -1).reshape(
        num_blocks * BLOCK_LEN, -1
    )
    hidden_states = hidden_states.to("cuda", torch.bfloat16)
    positions = torch.zeros(hidden_states.shape[0], dtype=torch.int64, device="cuda")

    with set_forward_context(None, vllm_config):
        draft, _ = draft_layer(positions, hidden_states.clone(), None)
        stock, _ = layer(hidden_states.clone(), None)

    torch.testing.assert_close(draft, stock, atol=2e-2, rtol=2e-2)
