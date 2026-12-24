# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from dataclasses import replace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import KVEventsConfig
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.config import (
    kv_events_endpoint,
    validate_options,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.ranges import (
    RangePlan,
    Run,
    expand_geometry,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.worker import (
    memory_descriptor,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import allocate_kv_cache

pytestmark = pytest.mark.cpu_test


def test_peer_options_reject_invalid_settings():
    with pytest.raises(
        ValueError, match="does not support the following options: unexpected"
    ):
        validate_options({"unexpected": 1})


def test_peer_requires_a_dialable_kv_events_publisher(peer_config):
    config = peer_config.vllm_config
    config.parallel_config.data_parallel_index = 3
    config.kv_events_config = KVEventsConfig(enable_kv_cache_events=True)
    assert kv_events_endpoint(config) == "tcp://127.0.0.1:5560"
    for settings in (
        KVEventsConfig(),
        KVEventsConfig(enable_kv_cache_events=True, publisher="null"),
        KVEventsConfig(enable_kv_cache_events=True, endpoint="tcp://127.0.0.1:5557"),
        KVEventsConfig(enable_kv_cache_events=True, endpoint="tcp://*:0"),
    ):
        config.kv_events_config = settings
        with pytest.raises(ValueError, match="--kv-events-config"):
            kv_events_endpoint(config)


@pytest.mark.parametrize("block_first", [True, False])
def test_group_byte_regions_exclude_overlaid_group_padding(block_first, peer_config):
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
    cache.kv_cache_layout = layout.name
    views = allocate_kv_cache(cache, torch.device("cpu"), layout)
    member = memory_descriptor(peer_config.vllm_config, cache, views)
    geometry = member.geometry
    assert expand_geometry(geometry, layout, 8, page * 24) == (
        (Run(0, 0, 0, block_stride, page), Run(1, 0, layer_stride, block_stride, page)),
        (Run(0, 0, 0, block_stride, page),),
    )
    with pytest.raises(ValueError, match="backing allocation"):
        expand_geometry(geometry, layout, 8, page)
    with pytest.raises(ValueError, match="byte ranges overlap"):
        expand_geometry(((geometry[0][0], geometry[0][0]),), layout, 8, page * 24)
    short = replace(member, geometry=(geometry[0], (((0, block_stride, page - 1),),)))
    with pytest.raises(ValueError, match="logical KV runs differ"):
        RangePlan.pair(short, member)
