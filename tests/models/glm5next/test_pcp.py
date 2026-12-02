# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba PCP binds the PCP group as the TP group and rejects PCP * TP."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm.distributed.parallel_state as parallel_state
from vllm.distributed import pcp_as_tp
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.models.config import MambaModelConfig
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.glm5next.common.kda import (
    _fused_qkv_conv1d,
    _Glm5NextMergedColumnParallelLinear,
)
from vllm.models.glm5next.common.model import Glm5NextForCausalLM


def _fake_pcp_group(
    rank: int, world_size: int = 4, reduced: list[torch.Tensor] | None = None
):
    def _all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        if reduced is not None:
            reduced.append(tensor)
        return tensor * 1.0

    return SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        all_reduce=_all_reduce,
    )


@pytest.mark.parametrize("rank", range(4))
def test_pcp_as_tp_merged_projection_preserves_replicated_low_rank_weights(
    dist_init, monkeypatch, rank
):
    monkeypatch.setattr(parallel_state, "_PCP", _fake_pcp_group(rank))
    sizes = [32, 32, 32, 8, 4, 4]
    with pcp_as_tp():
        layer = _Glm5NextMergedColumnParallelLinear(
            8,
            sizes,
            replicated_shard_ids=(4, 5),
            tp_size=4,
            bias=False,
            params_dtype=torch.float32,
        )
    weights = [
        torch.arange(size * 8, dtype=torch.float32).view(size, 8) + 1000 * i
        for i, size in enumerate(sizes)
    ]
    for shard_id, weight in enumerate(weights):
        layer.weight.weight_loader(layer.weight, weight, shard_id)
    expected = torch.cat(
        [
            weight if i >= 4 else weight.chunk(4)[rank]
            for i, weight in enumerate(weights)
        ]
    )
    torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)
    assert layer.quant_method is not None
    layer.quant_method.process_weights_after_loading(layer)
    x = torch.arange(16, dtype=torch.float32).view(2, 8)
    torch.testing.assert_close(layer(x)[0], F.linear(x, expected))


def test_pcp_as_tp_output_projection_reduces_over_pcp_group(dist_init, monkeypatch):
    x = torch.arange(64, dtype=torch.float32).view(2, 32) / 64
    weight = torch.arange(256, dtype=torch.float32).view(8, 32) / 256
    outputs = []
    reduced_calls: list[torch.Tensor] = []
    for rank in range(4):
        group = _fake_pcp_group(rank, reduced=reduced_calls)
        monkeypatch.setattr(parallel_state, "_PCP", group)
        with pcp_as_tp():
            layer = RowParallelLinear(
                32,
                8,
                bias=False,
                reduce_results=True,
                params_dtype=torch.float32,
            )
        assert layer.tp_group is group
        assert parallel_state.get_tp_group().world_size == 1
        layer.weight.weight_loader(layer.weight, weight)
        assert layer.quant_method is not None
        layer.quant_method.process_weights_after_loading(layer)
        outputs.append(layer(x.chunk(4, dim=-1)[rank].contiguous())[0])
    assert len(reduced_calls) == 4
    torch.testing.assert_close(sum(outputs), F.linear(x, weight))


@pytest.mark.parametrize("rank", range(4))
def test_pcp_as_tp_conv_and_sharded_loaders_keep_captured_pcp_rank(
    dist_init, monkeypatch, rank
):
    monkeypatch.setattr(parallel_state, "_PCP", _fake_pcp_group(rank))
    with pcp_as_tp():
        conv = _fused_qkv_conv1d(4, 32, 4, rank, prefix="conv1d")
        dt_bias = torch.nn.Parameter(torch.empty(8, dtype=torch.float32))
        set_weight_attrs(dt_bias, {"weight_loader": sharded_weight_loader(0)})
    assert parallel_state.get_tp_group().world_size == 1
    weights = [
        torch.arange(128, dtype=torch.float32).view(32, 1, 4) + i * 128
        for i in range(3)
    ]
    for shard_id, weight in enumerate(weights):
        conv.weight.weight_loader(conv.weight, weight, shard_id)
    expected = torch.cat([weight.chunk(4)[rank] for weight in weights])
    torch.testing.assert_close(conv.weight, expected, rtol=0, atol=0)

    full_bias = torch.arange(32, dtype=torch.float32)
    dt_bias.weight_loader(dt_bias, full_bias)
    torch.testing.assert_close(dt_bias, full_bias.chunk(4)[rank], rtol=0, atol=0)


def test_mamba_pcp_state_shape_and_tp_rejection():
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=4,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
            max_model_len=4096,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            block_size=256,
            mamba_block_size=None,
        ),
        speculative_config=None,
    )
    _, ssm_shape = Glm5NextForCausalLM.get_mamba_state_shape_from_config(vllm_config)
    assert ssm_shape == (16, 128, 128)

    bad_config = SimpleNamespace(
        model_config=vllm_config.model_config,
        cache_config=vllm_config.cache_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
        ),
    )
    with pytest.raises(NotImplementedError, match="tensor_parallel_size > 1"):
        MambaModelConfig.verify_and_update_config(bad_config)
