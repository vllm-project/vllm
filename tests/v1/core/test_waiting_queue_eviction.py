# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import pytest
from pydantic import ValidationError

from tests.v1.core.utils import create_scheduler
from vllm.config.cache import CacheConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    PriorityRequestQueue,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def _make_req(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int = 16,
    max_tokens: int = 1,
    priority: int = 0,
    arrival_time: float = 0.0,
) -> Request:
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    sp = SamplingParams(max_tokens=max_tokens)
    sp.update_from_generation_config({}, 50256)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        sampling_params=sp,
        pooling_params=None,
        block_hasher=hasher,
        priority=priority,
        arrival_time=arrival_time,
    )


def _step_decode(sched, sched_out, token_id: int = 50256) -> None:
    req_ids = list(sched_out.num_scheduled_tokens.keys())
    sched.update_from_output(
        sched_out,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[token_id] for _ in req_ids],
        ),
    )


def _assert_queue_links(pool: BlockPool) -> None:
    q = pool.free_block_queue
    blocks = q.get_all_free_blocks()
    assert len(blocks) == q.num_free_blocks
    for i, blk in enumerate(blocks):
        if i == 0:
            assert blk.prev_free_block is q.fake_free_list_head
        else:
            assert blk.prev_free_block is blocks[i - 1]
        if i == len(blocks) - 1:
            assert blk.next_free_block is q.fake_free_list_tail
        else:
            assert blk.next_free_block is blocks[i + 1]
    if q._cached_head is not None:
        assert q._cached_head in blocks


@pytest.mark.parametrize("window", [0, 4])
def test_waiting_queue_protection_prevents_self_eviction(window: int):
    """Running decode must not evict cached prefix needed by waiting[0]."""
    bs = 16
    # Pool=7 (1 null + 6 usable blocks):
    # - prefix_a (2 blks) warmed first (older in LRU!)
    # - prefix_b (2 blks) warmed second (newer in LRU!)
    # - req_run (2 blks -> needs 3rd blk on decode while max_num_seqs=1 holds
    #   req_wait_a in waiting queue).
    sched = create_scheduler(
        num_blocks=7,
        block_size=bs,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        enable_prefix_caching=True,
    )
    sched.waiting_eviction_protect_window = window

    prefix_a = list(range(100, 132))  # 2 full blocks (32t)
    prefix_b = list(range(200, 232))  # 2 full blocks (32t)

    for rid, pfx in (("warm_a", prefix_a), ("warm_b", prefix_b)):
        r = _make_req(rid, pfx, bs, max_tokens=1)
        sched.add_request(r)
        s = sched.schedule()
        _step_decode(sched, s, token_id=50256)

    req_run = _make_req("req_run", list(range(300, 332)), bs, max_tokens=2)
    sched.add_request(req_run)
    s1 = sched.schedule()
    _step_decode(sched, s1, token_id=9)

    req_wait_a = _make_req("req_wait_a", prefix_a + [42], bs, max_tokens=2)
    sched.add_request(req_wait_a)

    # Step 2: req_run allocates 3rd block (triggers 1 eviction) and finishes.
    s2 = sched.schedule()
    assert "req_run" in s2.num_scheduled_tokens
    _step_decode(sched, s2, token_id=50256)

    # Step 3: req_wait_a is admitted — check whether prefix_a survived.
    s3 = sched.schedule()
    assert "req_wait_a" in s3.num_scheduled_tokens
    if window == 0:
        assert s3.num_scheduled_tokens["req_wait_a"] > 1
    else:
        assert s3.num_scheduled_tokens["req_wait_a"] == 1


def test_waiting_queue_protection_prioritizes_earlier_waiting_request():
    """waiting[0]'s prefix sits further from eviction than waiting[1]'s."""
    bs = 16
    sched = create_scheduler(
        num_blocks=7,
        block_size=bs,
        max_num_seqs=1,
        max_num_batched_tokens=256,
        enable_prefix_caching=True,
    )
    sched.waiting_eviction_protect_window = 4

    prefix_a = list(range(100, 132))  # 2 blks
    prefix_b = list(range(200, 232))  # 2 blks
    for rid, pfx in (("warm_a", prefix_a), ("warm_b", prefix_b)):
        r = _make_req(rid, pfx, bs, max_tokens=1)
        sched.add_request(r)
        _step_decode(sched, sched.schedule(), token_id=50256)

    # Running request takes 2 blocks, then decode forces 2 more blocks (evicts 2).
    req_run = _make_req("req_run", list(range(300, 332)), bs, max_tokens=2)
    sched.add_request(req_run)
    _step_decode(sched, sched.schedule(), token_id=9)

    # Enqueue wait_a FIRST (needs older prefix_a), wait_b SECOND (needs prefix_b).
    sched.add_request(_make_req("wait_a", prefix_a + [42], bs, max_tokens=1))
    sched.add_request(_make_req("wait_b", prefix_b + [42], bs, max_tokens=1))

    # Step 2 allocates 1 block -> evicts from prefix_b (waiting[1]), not prefix_a.
    _step_decode(sched, sched.schedule(), token_id=50256)

    # Step 3 admits wait_a with full 32-token prefix hit (1 new token).
    s3 = sched.schedule()
    assert s3.num_scheduled_tokens["wait_a"] == 1


def test_request_queue_peek_top_n_matches_iteration_without_mutation():
    """peek_top_n returns exact scheduling order for FCFS and Priority queues."""
    rng = random.Random(42)
    fcfs = FCFSRequestQueue()
    pq = PriorityRequestQueue()

    reqs = [
        _make_req(
            f"r{i}",
            [1, 2, 3],
            priority=rng.randint(-5, 5),
            arrival_time=float(i) * 0.1,
        )
        for i in range(60)
    ]
    for r in reqs:
        fcfs.add_request(r)
        pq.add_request(r)

    assert fcfs.peek_top_n(0) == []
    assert pq.peek_top_n(0) == []

    for k in (1, 2, 5, 8, 25, 60, 100):
        assert [r.request_id for r in fcfs.peek_top_n(k)] == [
            r.request_id for r in list(fcfs)[:k]
        ]
        pq_top = pq.peek_top_n(k)
        pq_iter = list(pq)[:k]
        assert [(r.priority, r.arrival_time) for r in pq_top] == [
            (r.priority, r.arrival_time) for r in pq_iter
        ]
        # Underlying heap must remain intact and valid.
        assert len(pq) == 60
        assert pq.peek_request() is pq_top[0]


def test_protect_blocks_ignores_null_pinned_uncached_and_duplicates():
    """protect_blocks only moves unique free cached blocks owned by the pool."""
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=16)
    blks = pool.get_new_blocks(3)
    h0 = make_block_hash_with_group_id(BlockHash((1).to_bytes(8, "big")), 0)
    pool._insert_block_hash(h0, blks[0], num_tokens=16)
    # blks[0]: free cached, blks[1]: free uncached, blks[2]: still pinned (ref_cnt=1)
    pool.free_blocks([blks[0], blks[1]])

    moved = pool.protect_blocks([pool.null_block, blks[0], blks[0], blks[1], blks[2]])
    assert moved == 1
    assert pool.free_block_queue.get_all_free_blocks()[-1] is blks[0]
    _assert_queue_links(pool)

    # Disabled caching is a no-op.
    nocache = BlockPool(num_gpu_blocks=4, enable_caching=False, hash_block_size=16)
    assert nocache.protect_blocks(nocache.blocks) == 0


def test_hisparse_cross_pool_isolation_for_waiting_protection():
    """Waiting-queue protection must never pull host blocks into the GPU pool."""
    from tests.v1.core.test_prefix_caching import (
        _allocate_scheduled,
        _host_manager,
        _publish_hisparse_pages,
        make_hisparse_kv_cache_manager,
    )

    manager = make_hisparse_kv_cache_manager(32, 16, enable_caching=True)
    gpu = manager.block_pool
    host = _host_manager(manager).block_pool

    req = _make_req("original", list(range(64)))
    assert _allocate_scheduled(manager, req, num_new_tokens=64) is not None
    _publish_hisparse_pages(manager)

    manager.free(req)
    waiting = _make_req("waiting", list(range(64)))
    assert manager.get_computed_blocks(waiting)[1] == 48
    manager.protect_waiting_prefix(waiting)

    assert all(
        b.pool is not None and b.pool() is gpu
        for b in gpu.free_block_queue.get_all_free_blocks()
    )
    _assert_queue_links(host)
    _assert_queue_links(gpu)


def test_waiting_queue_protection_config_and_cli_validation():
    """Verify opt-in default=0, bounds validation, and CLI forwarding."""
    default_cfg = CacheConfig()
    assert default_cfg.waiting_queue_eviction_protect_window == 0

    enabled_cfg = CacheConfig(waiting_queue_eviction_protect_window=8)
    assert enabled_cfg.waiting_queue_eviction_protect_window == 8

    with pytest.raises(ValidationError):
        CacheConfig(waiting_queue_eviction_protect_window=-1)

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    args = parser.parse_args(["--waiting-queue-eviction-protect-window", "12"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.waiting_queue_eviction_protect_window == 12
