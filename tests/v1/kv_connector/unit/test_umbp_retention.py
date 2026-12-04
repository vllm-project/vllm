# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.kv_connector.umbp_test_utils import _kv_cache_config, _SchedulerHandle
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
    BlockIdentityCodec,
    RequestTracker,
    UMBPNamespace,
)
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.scheduler import (
    UMBPStoreConnectorScheduler,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.request import Request


@pytest.mark.parametrize(
    "junction,expected_ids",
    [(0, [7, 8]), (16, [1, 7, 8]), (32, [1, 2, 7, 8]), (48, [2, 3, 7, 8])],
)
def test_store_plans_preserve_shared_prefix_window(junction, expected_ids):
    """A sibling's earlier window must survive a longer parent's store."""
    cache = _kv_cache_config()
    cache.kv_cache_groups[0].manager_config = SlidingWindowManager.config(
        sliding_window=32
    )
    cache.prefix_cache_retention_interval = 0
    config = VllmConfig(
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
        kv_transfer_config=KVTransferConfig(
            kv_connector="UMBPStoreConnector", kv_role="kv_both"
        ),
    )
    handle = _SchedulerHandle({})
    codec = BlockIdentityCodec(UMBPNamespace("shared-window"))
    scheduler = UMBPStoreConnectorScheduler(config, cache, handle, codec)
    request = Request("parent", [42] * 129, SamplingParams(max_tokens=8), None)
    request.block_hashes = [BlockHash(bytes([i])) for i in range(8)]
    request.shared_prefix_boundary = junction
    try:
        plans = scheduler._store_plans(
            request,
            RequestTracker(),
            128,
            block_ids_override=([*range(1, 9)],),
        )
        assert plans.block_ids == expected_ids
        assert plans.keys == [codec.key(bytes([i - 1])) for i in expected_ids]
        if junction:
            handle.hits = dict.fromkeys(plans.keys, True)
            sibling = Request(
                "sibling", [42] * (junction + 1), SamplingParams(max_tokens=8), None
            )
            sibling.block_hashes = request.block_hashes[: junction // 16]
            assert scheduler.get_num_new_matched_tokens(sibling, 0) == (junction, True)
    finally:
        scheduler.close()
