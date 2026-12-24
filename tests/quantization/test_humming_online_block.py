# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Online block-scaled Humming quantization on merged linear layers."""

import json

import pytest
import torch

from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
)
from vllm.model_executor.layers.quantization.humming import HummingConfig
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming

pytestmark = pytest.mark.skipif(
    not (has_humming() and current_platform.is_cuda()),
    reason="requires humming and CUDA",
)

BLOCK_CONFIG = {
    "dtype": "float8e4m3",
    "weight_scale_type": "block",
    "group_size": 128,
    "group_size_n": 128,
}


@pytest.fixture
def online_block_fp8(default_vllm_config, dist_init, monkeypatch):
    monkeypatch.setenv("VLLM_HUMMING_ONLINE_QUANT_CONFIG", json.dumps(BLOCK_CONFIG))


def _merged(sizes):
    layer = MergedColumnParallelLinear(
        512,
        sizes,
        bias=False,
        quant_config=HummingConfig(),
        params_dtype=torch.bfloat16,
        prefix="model.layers.0.mlp.gate_up_proj",
    )
    return layer, list(enumerate(sizes))


def _qkv():
    layer = QKVParallelLinear(
        512,
        64,
        8,
        4,
        bias=False,
        quant_config=HummingConfig(),
        params_dtype=torch.bfloat16,
        prefix="model.layers.0.self_attn.qkv_proj",
    )
    return layer, [("q", 512), ("k", 256), ("v", 256)]


@pytest.mark.parametrize(
    "make", [lambda: _merged([1024, 1024]), _qkv], ids=["merged", "qkv"]
)
def test_merged_layer_loads_block_scales(online_block_fp8, make):
    torch.manual_seed(0)
    with torch.device("cuda"):
        layer, shards = make()
    # A different magnitude per shard: a scale in the wrong row shows up.
    weights = [
        torch.randn(size, 512, device="cuda", dtype=torch.bfloat16) * 4**i
        for i, (_, size) in enumerate(shards)
    ]
    for (shard_id, _), weight in zip(shards, weights):
        layer.weight.weight_loader(layer.weight, weight, shard_id)
    layer.quant_method.process_weights_after_loading(layer)

    x = torch.randn(16, 512, device="cuda", dtype=torch.bfloat16)
    out, _ = layer(x)
    for got, weight in zip(out.split([size for _, size in shards], dim=-1), weights):
        want = x.float() @ weight.float().T
        assert (got.float() - want).norm() < 0.05 * want.norm()


def test_merged_layer_rejects_shards_off_the_block_grid(online_block_fp8):
    # 100 + 128 rows still make two blocks, so nothing else would catch it.
    with pytest.raises(ValueError, match="group_size_n"), torch.device("cuda"):
        _merged([100, 128])
