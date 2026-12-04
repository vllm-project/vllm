# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling with expert parallel load balancing (EPLB)."""

from types import SimpleNamespace

import pytest
import torch

from tests.utils import multi_gpu_test
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    determine_expert_map,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config
from vllm.models.inkling.nvidia import moe
from vllm.models.inkling.nvidia.model import _TmlForCausalLMBase
from vllm.platforms import current_platform

NUM_GPUS = 8
NUM_EXPERTS = 256


def _moe_layer(
    num_experts: int, num_redundant: int, ep_size: int, ep_rank: int, **params
) -> SimpleNamespace:
    num_physical = num_experts + num_redundant
    _, expert_map, _ = determine_expert_map(ep_size, ep_rank, num_physical)
    routed_experts = SimpleNamespace(
        expert_map_manager=SimpleNamespace(
            global_num_experts=num_physical, expert_map=expert_map
        ),
        moe_config=SimpleNamespace(moe_parallel_config=SimpleNamespace(tp_rank=0)),
        **params,
    )
    layer = SimpleNamespace(
        n_routed_experts=num_experts,
        n_redundant_experts=num_redundant,
        eplb_mode="periodic",
        experts=SimpleNamespace(routed_experts=routed_experts),
    )
    layer._local_expert_pairs = lambda: moe.InklingMoE._local_expert_pairs(layer)
    return layer


# 8 experts and 4 redundant slots on 4 EP ranks: the initial EPLB placement is
# [0, 1, ..., 7, 0, 1, 2, 3], three slots per rank.
@pytest.mark.parametrize(
    ("ep_rank", "expected"),
    [
        (0, [(0, 0), (1, 1), (2, 2)]),
        (2, [(6, 0), (7, 1), (0, 2)]),
        (3, [(1, 0), (2, 1), (3, 2)]),
    ],
)
def test_local_experts_follow_initial_eplb_placement(
    ep_rank: int, expected: list[tuple[int, int]]
) -> None:
    layer = _moe_layer(8, 4, ep_size=4, ep_rank=ep_rank)

    assert layer._local_expert_pairs() == expected


def test_redundant_slots_load_their_experts() -> None:
    w2_weight = torch.nn.Parameter(torch.zeros(3, 2, 2))
    layer = _moe_layer(8, 4, ep_size=4, ep_rank=2, w2_weight=w2_weight)
    checkpoint = torch.arange(32, dtype=torch.float32).reshape(8, 2, 2)

    moe.InklingMoE.load_expert_weight(layer, "experts.w2_weight", checkpoint)
    # Only EP-alignment padding is zeroed, not the redundant slot.
    moe.InklingMoE.finalize_load(layer)

    torch.testing.assert_close(w2_weight.data, checkpoint[[6, 7, 0]])


def test_eplb_skips_experts_left_unquantized() -> None:
    modelopt = ModelOptNvFp4Config.from_config(
        {
            "quantization": {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": None,
                "exclude_modules": ["model.llm.layers.2.mlp.experts"],
            }
        }
    )
    compressed_tensors = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "block",
                        "block_structure": [128, 128],
                        "symmetric": True,
                        "dynamic": False,
                    },
                    "input_activations": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "group",
                        "group_size": 128,
                        "symmetric": True,
                        "dynamic": True,
                    },
                }
            },
            "ignore": ["re:model\\.layers\\.2\\.mlp\\.experts\\..*"],
        }
    )

    for quant_config in (modelopt, compressed_tensors):
        quant_config.apply_vllm_mapper(
            _TmlForCausalLMBase.hf_to_vllm_mapper.get_rename_mapper()
        )
        assert moe._experts_ignored_by_quant(quant_config, "model.layers.2.mlp")
        assert not moe._experts_ignored_by_quant(quant_config, "model.layers.3.mlp")
    assert not moe._experts_ignored_by_quant(None, "model.layers.2.mlp")


def _small_inkling_config(config):
    text_config = getattr(config, "text_config", config)
    text_config.update(
        {
            "num_hidden_layers": 4,
            "dense_mlp_idx": 1,
            "local_layer_ids": [0, 1, 2],
            "hidden_size": 1024,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "swa_num_attention_heads": 8,
            "swa_num_key_value_heads": 8,
            "swa_head_dim": 128,
            "intermediate_size": 256,
            "dense_intermediate_size": 1024,
            "n_routed_experts": NUM_EXPERTS,
            "num_experts_per_tok": 6,
        }
    )
    return config


def _eplb_registration(model) -> tuple[int, int, int, int, bool] | None:
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe_model = get_mixture_of_experts_model(model)
    if moe_model is None:
        return None
    return (
        moe_model.num_moe_layers,
        moe_model.num_logical_experts,
        moe_model.num_redundant_experts,
        moe_model.num_local_physical_experts,
        len(moe_model.moe_layers) == moe_model.num_moe_layers
        and all(layer.eplb_state is not None for layer in moe_model.moe_layers),
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="Inkling-NVFP4 needs SM100-family GPUs.",
)
@multi_gpu_test(num_gpus=NUM_GPUS)
def test_inkling_registers_with_eplb(vllm_runner, enable_pickle):
    """Inkling exposes its MoE layers and redundant slots to EPLB."""
    with vllm_runner(
        "thinkingmachines/Inkling-NVFP4",
        trust_remote_code=True,
        load_format="dummy",
        hf_overrides=_small_inkling_config,
        tensor_parallel_size=NUM_GPUS,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={
            "num_redundant_experts": 2 * NUM_GPUS,
            "use_async": False,
            "communicator": "torch_nccl",
        },
        max_model_len=1024,
        enforce_eager=True,
        language_model_only=True,
    ) as runner:
        registrations = runner.apply_model(_eplb_registration)

    assert all(r == registrations[0] for r in registrations)
    num_moe_layers, *experts = registrations[0]
    assert num_moe_layers > 0
    assert experts == [NUM_EXPERTS, 2 * NUM_GPUS, NUM_EXPERTS // NUM_GPUS + 2, True]
