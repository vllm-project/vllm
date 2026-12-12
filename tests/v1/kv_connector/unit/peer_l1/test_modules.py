# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import validate_options
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.data import TensorGeometry
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    Run,
    cache_geometry,
    expand_geometry,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "options,message",
    [
        ({"unexpected": 1}, "does not support the following options: unexpected"),
    ],
    ids=[
        "options4-does not support the following options: unexpected",
    ],
)
def test_peer_options_reject_invalid_settings(options, message):
    with pytest.raises(ValueError, match=message):
        validate_options(options)


@pytest.mark.parametrize("block_first", [True, False])
def test_group_byte_regions_exclude_overlaid_group_padding(block_first):
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
    )
    page = spec.page_size_bytes
    layer_stride, block_stride = (page, page * 3) if block_first else (page * 8, page)
    tensors = [
        KVCacheTensor(page * 24, ["a", "b"], layer_stride, block_stride),
        KVCacheTensor(page * 24, ["c"], layer_stride, block_stride),
    ]
    cache = KVCacheConfig(
        8,
        tensors,
        [new_kv_cache_group(["a", "b"], spec), new_kv_cache_group(["c"], spec)],
    )
    layout = KVCacheLayout.BLHNC if block_first else KVCacheLayout.LBNHC
    geometry = cache_geometry(cache, layout)
    assert expand_geometry(geometry, layout, 8, page * 24) == (
        (Run(0, 0, 0, block_stride, page), Run(1, 0, layer_stride, block_stride, page)),
        (Run(0, 0, 0, block_stride, page),),
    )
    with pytest.raises(ValueError, match="backing allocation"):
        expand_geometry(geometry, layout, 8, page)
    with pytest.raises(ValueError, match="layer ordinals must be dense and unique"):
        expand_geometry(((geometry[0][0], geometry[0][0]),), layout, 8, page * 24)


def test_advertised_runs_must_cover_the_page():
    tensor = TensorGeometry((0,), 0, 8, 4, ((0, 1), (2, 1)), page_bytes=3)
    with pytest.raises(ValueError, match="runs do not cover the page"):
        expand_geometry(((tensor,),), KVCacheLayout.BLHNC, 2, 8)
