# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Mamba parallelism group (`ParallelGroup.MAMBA`) under PCP."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vllm.distributed.parallel_state as parallel_state
from vllm.config import ParallelConfig, ParallelGroup
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.models.config import MambaModelConfig
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.glm5next.common.kda import (
    _fused_qkv_conv1d,
    _Glm5NextMergedColumnParallelLinear,
)
from vllm.models.glm5next.common.model import Glm5NextForCausalLM


def _fake_mamba_tp_group(
    rank: int,
    world_size: int = 4,
    reduced: list[torch.Tensor] | None = None,
):
    def _all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        if reduced is not None:
            reduced.append(tensor)
        return tensor * 1.0

    return SimpleNamespace(
        rank_in_group=rank,
        world_size=world_size,
        unique_name="tp.mamba:0",
        all_reduce=_all_reduce,
    )


@pytest.mark.parametrize("rank", range(4))
def test_mamba_group_merged_projection_preserves_replicated_low_rank_weights(
    dist_init, monkeypatch, rank
):
    group = _fake_mamba_tp_group(rank)
    monkeypatch.setitem(
        parallel_state._TP_BY_PARALLEL_GROUP, ParallelGroup.MAMBA, group
    )
    sizes = [32, 32, 32, 8, 4, 4]
    layer = _Glm5NextMergedColumnParallelLinear(
        8,
        sizes,
        replicated_shard_ids=(4, 5),
        tp_size=4,
        bias=False,
        params_dtype=torch.float32,
        parallel_group=ParallelGroup.MAMBA,
    )
    assert parallel_state.get_tp_group().world_size == 1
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


def test_mamba_group_output_projection_reduces_over_mamba_tp_group(
    dist_init, monkeypatch
):
    x = torch.arange(64, dtype=torch.float32).view(2, 32) / 64
    weight = torch.arange(256, dtype=torch.float32).view(8, 32) / 256
    outputs = []
    reduced_calls: list[torch.Tensor] = []
    for rank in range(4):
        group = _fake_mamba_tp_group(rank, reduced=reduced_calls)
        monkeypatch.setitem(
            parallel_state._TP_BY_PARALLEL_GROUP, ParallelGroup.MAMBA, group
        )
        layer = RowParallelLinear(
            32,
            8,
            bias=False,
            reduce_results=True,
            params_dtype=torch.float32,
            parallel_group=ParallelGroup.MAMBA,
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
def test_mamba_group_conv_and_sharded_loaders_use_mamba_tp_rank(
    dist_init, monkeypatch, rank
):
    group = _fake_mamba_tp_group(rank)
    monkeypatch.setitem(
        parallel_state._TP_BY_PARALLEL_GROUP, ParallelGroup.MAMBA, group
    )
    conv = _fused_qkv_conv1d(
        4, 32, 4, rank, prefix="conv1d", parallel_group=ParallelGroup.MAMBA
    )
    dt_bias = torch.nn.Parameter(torch.empty(8, dtype=torch.float32))
    set_weight_attrs(
        dt_bias, {"weight_loader": sharded_weight_loader(0, ParallelGroup.MAMBA)}
    )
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


@pytest.mark.parametrize(("tp_size", "pcp_size"), [(1, 4), (2, 2)])
def test_mamba_group_defaults_and_state_shape(tp_size: int, pcp_size: int):
    parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        distributed_executor_backend="mp",
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                linear_num_heads=64,
                linear_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
            max_model_len=4096,
            is_hybrid=True,
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=0,
            enable_prefix_caching=True,
            block_size=256,
            mamba_block_size=None,
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        speculative_config=None,
    )
    MambaModelConfig.verify_and_update_config(vllm_config)
    mamba_config = parallel_config.for_group(ParallelGroup.MAMBA)
    assert mamba_config.tensor_parallel_size == 4
    assert mamba_config.prefill_context_parallel_size == 1
    _, ssm_shape = Glm5NextForCausalLM.get_mamba_state_shape_from_config(vllm_config)
    assert ssm_shape == (16, 128, 128)

    # Mutating the group config away from tp * pcp / pcp=1 is rejected.
    parallel_config.tensor_parallel_group_sizes[ParallelGroup.MAMBA] = tp_size
    with pytest.raises(ValueError, match=r"tp\.mamba=4 and pcp\.mamba=1"):
        MambaModelConfig.verify_and_update_config(vllm_config)
