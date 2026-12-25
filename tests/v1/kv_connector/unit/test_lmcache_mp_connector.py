# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builtin LMCache MP ranges under lookahead block hashes."""

from types import SimpleNamespace

import pytest

pytest.importorskip("lmcache")

from lmcache.integration.vllm.lazy_offload_manager import (  # noqa: E402
    LazyOffloadManager,
)

from tests.v1.kv_connector.unit.utils import (  # noqa: E402
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm import SamplingParams  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    get_dcp_decorated_model_name,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request  # noqa: E402

BLOCK_SIZE = 16
TOKENS_PER_CHUNK = 2 * BLOCK_SIZE
NUM_TOKENS = 4 * BLOCK_SIZE


def _tracker(lookahead: int) -> LMCacheMPRequestTracker:
    """A chunk-aligned prompt whose last block waits for a lookahead token."""
    init_none_hash(sha256)
    request = Request(
        "r",
        list(range(NUM_TOKENS)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )
    assert len(request.block_hashes) == 4 - lookahead
    tracker = LMCacheMPRequestTracker(request)
    tracker.append_block_ids((list(range(4)),))
    return tracker


@pytest.mark.parametrize("lookahead", [0, 1])
def test_retrieve_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.num_lmcache_hit_tokens = NUM_TOKENS
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.parametrize("lookahead", [0, 1])
def test_store_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.parametrize("mode", ["block", "snapshot"])
def test_lazy_offload_stores_idle_blocks_before_eviction(mode):
    """LMCache walks the free queue to see which blocks are reused next."""
    config = create_vllm_config(
        kv_connector=None,
        block_size=BLOCK_SIZE,
        disable_hybrid_kv_cache_manager=False,
    )
    config.kv_transfer_config = None
    config.cache_config.prefix_caching_mode = mode
    scheduler = create_scheduler(config, num_blocks=8)
    offload = LazyOffloadManager({}, [BLOCK_SIZE], SimpleNamespace())
    offload.bind_block_pool(scheduler.kv_cache_manager.block_pool)

    def run(request):
        scheduler.add_request(request)
        output = scheduler.schedule()
        block_ids = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        scheduler.update_from_output(output, create_model_runner_output([request]))
        assert request.is_finished()
        return output, block_ids

    request = create_request(1, NUM_TOKENS + 1, max_tokens=1, block_size=BLOCK_SIZE)
    tracker = LMCacheMPRequestTracker(request)
    _, block_ids = run(request)
    tracker.append_block_ids(block_ids)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)
    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )
    assert meta is not None
    offload.add_store_candidate(meta)

    # The more blocks a step takes, the further LMCache looks ahead.
    other = create_request(2, 2 * BLOCK_SIZE, max_tokens=1, block_size=BLOCK_SIZE)
    output, _ = run(other)
    (store,) = offload.on_scheduler_step(output).stores_to_submit
    assert store.op.block_ids == [list(block_ids[0][:4])]


def test_dcp_model_name_uses_the_interleave_vllm_resolves():
    """The name carries the interleave vLLM resolves; its config is restored."""
    groups = [object()]
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=2, cp_kv_cache_interleave_size=1
    )

    def adjust(kv_cache_groups):
        assert kv_cache_groups is groups
        parallel_config.cp_kv_cache_interleave_size = BLOCK_SIZE

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="m"),
        parallel_config=parallel_config,
        adjust_dcp_kv_cache_interleave_size=adjust,
    )

    name = get_dcp_decorated_model_name(
        vllm_config, SimpleNamespace(kv_cache_groups=groups)
    )

    assert name.endswith(f"d2-interleave{BLOCK_SIZE}")
    assert parallel_config.cp_kv_cache_interleave_size == 1
