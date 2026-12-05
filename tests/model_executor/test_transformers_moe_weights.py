# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import (
    MixtralConfig,
    MixtralForCausalLM,
    PhimoeConfig,
    PhimoeForCausalLM,
)

from tests.utils import multi_process_parallel
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.models.mixtral import (
    MixtralForCausalLM as VllmMixtralForCausalLM,
)
from vllm.model_executor.models.phimoe import (
    PhiMoEForCausalLM as VllmPhiMoEForCausalLM,
)

MODELS = [
    (
        MixtralForCausalLM,
        MixtralConfig,
        VllmMixtralForCausalLM,
        "model.layers.0.block_sparse_moe.gate.weight",
    ),
    (
        PhimoeForCausalLM,
        PhimoeConfig,
        VllmPhiMoEForCausalLM,
        "model.layers.0.block_sparse_moe.gate.weight",
    ),
]


def _load_and_check(hf_cls, config_cls, vllm_cls, router_name, monkeypatch):
    config = config_cls(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_local_experts=2,
        num_experts_per_tok=1,
    )
    torch.manual_seed(0)
    hf_model = hf_cls(config).to(torch.bfloat16)
    weights = {
        name: torch.arange(weight.numel(), dtype=torch.float32)
        .reshape(weight.shape)
        .div(100)
        .to(torch.bfloat16)
        for name, weight in hf_model.named_parameters()
    }

    model_config = ModelConfig(
        model="microsoft/Phi-3.5-MoE-instruct",
        dtype=torch.bfloat16,
        max_model_len=128,
    )
    model_config.hf_config = config
    model_config.hf_text_config = config
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.parallel_config.enable_expert_parallel = False
    loaded_experts = []

    def capture_experts(layer, weights):
        yield from original_load_weights(layer, weights)
        loaded_experts.append((layer.w13_weight.clone(), layer.w2_weight.clone()))

    original_load_weights = RoutedExperts.load_weights
    monkeypatch.setattr(RoutedExperts, "load_weights", capture_experts)
    with set_current_vllm_config(vllm_config):
        model = vllm_cls(vllm_config=vllm_config)
        loaded_params = model.load_weights(weights.items())

    if hf_cls is MixtralForCausalLM:
        assert all("rotary_emb" not in name for name in loaded_params)
    if hf_cls is PhimoeForCausalLM:
        router = weights["model.layers.0.mlp.router.weight"]
    else:
        router = weights["model.layers.0.mlp.gate.weight"]
    module = dict(model.named_modules())
    loaded_router = module[router_name.removesuffix(".weight")].weight
    torch.testing.assert_close(loaded_router, router.to(loaded_router.dtype))
    w13, w2 = loaded_experts[0]
    gate_up = next(
        weight for name, weight in weights.items() if name.endswith(".gate_up_proj")
    )
    down = next(
        weight for name, weight in weights.items() if name.endswith(".down_proj")
    )
    rank = get_tensor_model_parallel_rank()
    shard_size = w13.shape[1] // 2
    start = rank * shard_size
    dtype = w13.dtype
    gate_up = gate_up.to(w13.device)
    down = down.to(w2.device)
    torch.testing.assert_close(
        w13[:, :shard_size], gate_up[:, start : start + shard_size].to(dtype)
    )
    torch.testing.assert_close(
        w13[:, shard_size:],
        gate_up[:, 64 + start : 64 + start + shard_size].to(dtype),
    )
    torch.testing.assert_close(w2, down[:, :, start : start + shard_size].to(dtype))


@pytest.mark.parametrize("model", MODELS, ids=lambda model: model[0].__name__)
def test_load_transformers_in_memory_moe_weights(dist_init, monkeypatch, model):
    _load_and_check(*model, monkeypatch)


def _run_tp2_test(rank, world_size, rendezvous, monkeypatch):
    from vllm.config import VllmConfig
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"file://{rendezvous}",
        local_rank=rank,
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(world_size, 1)
    for model in MODELS:
        _load_and_check(*model, monkeypatch)


@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="Requires 2 GPUs")
def test_load_transformers_in_memory_moe_weights_tp2(monkeypatch):
    multi_process_parallel(monkeypatch, 2, 1, _run_tp2_test)
