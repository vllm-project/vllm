# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for DeepSeek-V2/V3 expert weight loading.

Transformers 5 stores DeepSeek-V3 MoE experts as two fused tensors per
layer (``experts.gate_up_proj`` / ``experts.down_proj``). The hand-rolled
DeepSeek loader used to raise ``KeyError`` on those names; the per-expert
checkpoint layout must keep loading exactly as before.
"""

import os
import tempfile

import pytest
import torch
from transformers import DeepseekV3Config
from transformers import DeepseekV3ForCausalLM as HFDeepseekV3

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import cleanup_dist_env_and_memory, initialize_model_parallel
from vllm.distributed.parallel_state import init_distributed_environment
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV3ForCausalLM as VllmDeepseekV3,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="DeepSeek model construction needs CUDA"
)

_PREFIX = "model.layers.0.mlp.experts"
_W13 = f"{_PREFIX}.routed_experts.w13_weight"
_W2 = f"{_PREFIX}.routed_experts.w2_weight"


def _tiny_config() -> DeepseekV3Config:
    return DeepseekV3Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
        vocab_size=128,
        q_lora_rank=64,
        kv_lora_rank=64,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        n_routed_experts=4,
        num_experts_per_tok=1,
        n_group=1,
        topk_group=1,
        n_shared_experts=1,
        first_k_dense_replace=0,
    )


def _hf_weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    hf_model = HFDeepseekV3(_tiny_config()).to(torch.bfloat16)
    return {n: p.detach().clone() for n, p in hf_model.named_parameters()}


def _load(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cfg = _tiny_config()
    model_config = ModelConfig(
        model="deepseek-ai/DeepSeek-V3",
        dtype=torch.bfloat16,
        max_model_len=128,
        enforce_eager=True,
    )
    model_config.hf_config = cfg
    model_config.quantization = None
    model_config.quantization_config = None
    model_config.hf_text_config = cfg
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.parallel_config.enable_expert_parallel = False

    fd, tmp = tempfile.mkstemp()
    os.close(fd)
    try:
        with (
            set_current_vllm_config(vllm_config),
            set_default_torch_dtype(torch.bfloat16),
            torch.device("cuda"),
        ):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{tmp}",
                local_rank=0,
                backend=current_platform.dist_backend,
            )
            initialize_model_parallel(1, 1)
            model = VllmDeepseekV3(vllm_config=vllm_config)
            model.load_weights(weights.items())
            return {n: p.detach().cpu() for n, p in model.named_parameters()}
    finally:
        cleanup_dist_env_and_memory()


def _assert_expert_values(
    params: dict[str, torch.Tensor], weights: dict[str, torch.Tensor]
) -> None:
    gate_up = weights[f"{_PREFIX}.gate_up_proj"]
    down = weights[f"{_PREFIX}.down_proj"]
    half = gate_up.shape[1] // 2
    for expert_id in range(gate_up.shape[0]):
        assert torch.equal(params[_W13][expert_id, :half], gate_up[expert_id, :half])
        assert torch.equal(params[_W13][expert_id, half:], gate_up[expert_id, half:])
        assert torch.equal(params[_W2][expert_id], down[expert_id])


def test_fused_transformers_expert_weights_load() -> None:
    weights = _hf_weights()
    assert f"{_PREFIX}.gate_up_proj" in weights
    params = _load(weights)
    _assert_expert_values(params, weights)


def test_per_expert_expert_weights_still_load() -> None:
    weights = _hf_weights()
    gate_up = weights.pop(f"{_PREFIX}.gate_up_proj")
    down = weights.pop(f"{_PREFIX}.down_proj")
    half = gate_up.shape[1] // 2
    for expert_id in range(gate_up.shape[0]):
        weights[f"{_PREFIX}.{expert_id}.gate_proj.weight"] = gate_up[
            expert_id, :half
        ].contiguous()
        weights[f"{_PREFIX}.{expert_id}.up_proj.weight"] = gate_up[
            expert_id, half:
        ].contiguous()
        weights[f"{_PREFIX}.{expert_id}.down_proj.weight"] = down[
            expert_id
        ].contiguous()
    params = _load(weights)
    fused_view = {
        f"{_PREFIX}.gate_up_proj": gate_up,
        f"{_PREFIX}.down_proj": down,
    }
    _assert_expert_values(params, fused_view)
