# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import (
    BlockMetricsState,
    KVCacheMetricsCollector,
)
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request


class TestBlockMetricsState:
    def test_init(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()
            assert state.birth_time_ns == 1000000000
            assert state.last_access_ns == 1000000000
            assert len(state.access_history) == 0

    def test_access_tracking(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()

        with patch("time.monotonic_ns", return_value=2000000000):
            state.record_access()

        assert state.last_access_ns == 2000000000
        assert list(state.access_history) == [2000000000]

    def test_ring_buffer_wraps_at_4(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()

        for i in range(5):
            t = 1000000000 + (i + 1) * 1000000000
            with patch("time.monotonic_ns", return_value=t):
                state.record_access()

        assert len(state.access_history) == 4
        assert list(state.access_history) == [
            3000000000,
            4000000000,
            5000000000,
            6000000000,
        ]

    def test_lifetime(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()
        with patch("time.monotonic_ns", return_value=6500000000):
            assert abs(state.get_lifetime_seconds() - 5.5) < 0.001

    def test_idle_time(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()
        state.last_access_ns = 2000000000
        with patch("time.monotonic_ns", return_value=5200000000):
            assert abs(state.get_idle_time_seconds() - 3.2) < 0.001

    def test_reuse_gaps(self):
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()

        base = 1000000000
        for offset in [0, 1.5, 3.0, 5.5]:
            state.access_history.append(base + int(offset * 1e9))

        gaps = state.get_reuse_gaps_seconds()
        assert len(gaps) == 3
        assert gaps[0] == 1.5 and gaps[1] == 1.5 and gaps[2] == 2.5

    def test_ring_wrap_only_gives_3_gaps(self):
        # 5 accesses in size-4 buffer = 3 gaps
        with patch("time.monotonic_ns", return_value=1000000000):
            state = BlockMetricsState()

        for i in range(5):
            state.access_history.append(1000000000 + i * 1000000000)

        assert len(state.get_reuse_gaps_seconds()) == 3


class TestKVCacheMetricsCollector:
    def test_sample_rate_validation(self):
        with pytest.raises(AssertionError):
            KVCacheMetricsCollector(sample_rate=-0.1)
        with pytest.raises(AssertionError):
            KVCacheMetricsCollector(sample_rate=1.5)
        with pytest.raises(AssertionError):
            KVCacheMetricsCollector(sample_rate=0.0)

    def test_sampling(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)
        assert sum(1 for _ in range(100) if c.should_sample_block()) == 100

        c = KVCacheMetricsCollector(sample_rate=0.5)
        samples = sum(1 for _ in range(1000) if c.should_sample_block())
        assert 400 < samples < 600

    def test_cached(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)

        blocks = [KVCacheBlock(block_id=i) for i in range(5)]
        with patch("time.monotonic_ns", return_value=1000000000):
            for block in blocks:
                c.on_block_cached(block, 0)

        assert len(c.block_metrics) == 5

    def test_access(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)
        block = KVCacheBlock(block_id=0)

        with patch("time.monotonic_ns", return_value=1000000000):
            c.on_block_cached(block, 0)

        for i in range(3):
            t = 1000000000 + (i + 1) * 1000000000
            with patch("time.monotonic_ns", return_value=t):
                c.on_block_accessed(block)

        assert len(c.block_metrics[0].access_history) == 3

    def test_evict_no_accesses(self):
        # lifetime should equal idle if never accessed
        c = KVCacheMetricsCollector(sample_rate=1.0)

        block = KVCacheBlock(block_id=0)
        with patch("time.monotonic_ns", return_value=1000000000):
            c.on_block_cached(block, 0)

        with patch("time.monotonic_ns", return_value=6000000000):
            c.on_block_evicted(block)

        events = c.drain_events()
        assert len(events) == 1
        assert abs(events[0].lifetime_seconds - 5.0) < 0.001
        assert abs(events[0].idle_seconds - 5.0) < 0.001

    def test_evict(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)

        block = KVCacheBlock(block_id=0)
        with patch("time.monotonic_ns", return_value=1000000000):
            c.on_block_cached(block, 0)

        with patch("time.monotonic_ns", return_value=2000000000):
            c.on_block_accessed(block)
        with patch("time.monotonic_ns", return_value=3000000000):
            c.on_block_accessed(block)

        with patch("time.monotonic_ns", return_value=4000000000):
            c.on_block_evicted(block)

        events = c.drain_events()
        assert len(events) == 1
        sample = events[0]
        assert abs(sample.lifetime_seconds - 3.0) < 0.001
        assert abs(sample.idle_seconds - 1.0) < 0.001
        assert sample.reuse_gaps_seconds == (1.0,)
        assert 0 not in c.block_metrics

    def test_reset(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)

        with patch("time.monotonic_ns", return_value=1000000000):
            for i in range(5):
                c.on_block_cached(KVCacheBlock(block_id=i), 0)

        assert len(c.block_metrics) == 5
        c.reset()
        assert len(c.block_metrics) == 0

        with patch("time.monotonic_ns", return_value=2000000000):
            c.on_block_cached(KVCacheBlock(block_id=10), 0)
        assert 10 in c.block_metrics

    def test_huge_time_jump(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)

        block = KVCacheBlock(block_id=0)
        with patch("time.monotonic_ns", return_value=1000000000):
            c.on_block_cached(block, 0)

        with patch("time.monotonic_ns", return_value=9999999999999999):
            c.on_block_evicted(block)

        events = c.drain_events()
        assert len(events) == 1
        assert events[0].lifetime_seconds > 0


def test_kv_cache_metrics_collector_smoke() -> None:
    """Simple smoke test for KVCacheMetricsCollector on CPU."""
    collector = KVCacheMetricsCollector(sample_rate=1.0)
    block = KVCacheBlock(block_id=123)

    # Allocate at t = 1.0s.
    with patch("time.monotonic_ns", return_value=1_000_000_000):
        collector.on_block_cached(block, 0)

    # Access at t = 2.0s and t = 3.0s.
    with patch("time.monotonic_ns", return_value=2_000_000_000):
        collector.on_block_accessed(block)
    with patch("time.monotonic_ns", return_value=3_000_000_000):
        collector.on_block_accessed(block)

    # Evict at t = 4.0s.
    with patch("time.monotonic_ns", return_value=4_000_000_000):
        collector.on_block_evicted(block)

    events = collector.drain_events()
    assert len(events) == 1

    event = events[0]
    # Lifetime: 1.0s → 4.0s.
    assert abs(event.lifetime_seconds - 3.0) < 1e-6
    # Idle: last access at 3.0s, evicted at 4.0s.
    assert abs(event.idle_seconds - 1.0) < 1e-6
    # One reuse gap between the two accesses.
    assert event.reuse_gaps_seconds == (1.0,)


class TestKVCacheKind:
    def test_event_carries_group_kind(self):
        c = KVCacheMetricsCollector(
            sample_rate=1.0, group_kinds=["full_attention", "sliding_window"]
        )
        full, swa, other = (KVCacheBlock(block_id=i) for i in range(3))
        c.on_block_cached(full, 0)
        c.on_block_cached(swa, 1)
        # A group the collector was not told about.
        c.on_block_cached(other, 7)
        for block in (full, swa, other):
            c.on_block_evicted(block)
        assert [e.kv_cache_kind for e in c.drain_events()] == [
            "full_attention",
            "sliding_window",
            "unknown",
        ]

    def test_set_group_kinds_after_construction(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)
        c.set_group_kinds(["mamba"])
        block = KVCacheBlock(block_id=0)
        c.on_block_cached(block, 0)
        c.on_block_evicted(block)
        assert c.drain_events()[0].kv_cache_kind == "mamba"

    def test_second_hash_is_not_a_new_birth(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)
        block = KVCacheBlock(block_id=0)
        with patch("time.monotonic_ns", return_value=1_000_000_000):
            c.on_block_cached(block, 0)
        with patch("time.monotonic_ns", return_value=2_000_000_000):
            c.on_block_cached(block, 0)
        with patch("time.monotonic_ns", return_value=4_000_000_000):
            c.on_block_evicted(block)
        assert abs(c.drain_events()[0].lifetime_seconds - 3.0) < 1e-6

    def test_release_starts_idle_but_is_not_a_reuse(self):
        c = KVCacheMetricsCollector(sample_rate=1.0)
        block = KVCacheBlock(block_id=0)
        with patch("time.monotonic_ns", return_value=1_000_000_000):
            c.on_block_cached(block, 0)
        with patch("time.monotonic_ns", return_value=2_000_000_000):
            c.on_block_accessed(block)
        # Held by a request until t=10.
        with patch("time.monotonic_ns", return_value=10_000_000_000):
            c.on_block_released(block)
        with patch("time.monotonic_ns", return_value=12_000_000_000):
            c.on_block_evicted(block)
        event = c.drain_events()[0]
        assert abs(event.idle_seconds - 2.0) < 1e-6
        assert abs(event.lifetime_seconds - 11.0) < 1e-6
        assert event.reuse_gaps_seconds == ()

    def test_moved_block_keeps_its_state(self):
        c = KVCacheMetricsCollector(sample_rate=1.0, group_kinds=["full_attention"])
        src, dst = KVCacheBlock(block_id=0), KVCacheBlock(block_id=1)
        with patch("time.monotonic_ns", return_value=1_000_000_000):
            c.on_block_cached(src, 0)
        c.on_block_moved(src, dst)
        assert 0 not in c.block_metrics
        with patch("time.monotonic_ns", return_value=3_000_000_000):
            c.on_block_evicted(dst)
        event = c.drain_events()[0]
        assert abs(event.lifetime_seconds - 2.0) < 1e-6
        assert event.kv_cache_kind == "full_attention"


def _make_request(num_tokens: int, block_size: int) -> Request:
    init_none_hash(sha256)
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id="0",
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )


class TestBlockPoolSampling:
    """Only blocks that enter the prefix cache are sampled."""

    block_size = 4

    def _pool(self) -> BlockPool:
        collector = KVCacheMetricsCollector(
            sample_rate=1.0, group_kinds=["full_attention", "sliding_window"]
        )
        return BlockPool(
            num_gpu_blocks=8,
            enable_caching=True,
            hash_block_size=self.block_size,
            metrics_collector=collector,
        )

    def test_allocation_alone_is_not_sampled(self):
        pool = self._pool()
        blocks = pool.get_new_blocks(4)
        assert pool.metrics_collector.block_metrics == {}
        pool.free_blocks(blocks)
        # Reallocating never-hashed blocks emits nothing.
        pool.get_new_blocks(7)
        assert pool.metrics_collector.drain_events() == []

    def test_only_hashed_blocks_are_sampled_with_group_kind(self):
        pool = self._pool()
        collector = pool.metrics_collector
        req = _make_request(4 * self.block_size, self.block_size)
        full_blocks = pool.get_new_blocks(2)
        swa_blocks = pool.get_new_blocks(2)
        pool.cache_full_blocks(
            request=req,
            blocks=full_blocks,
            num_cached_blocks=0,
            num_full_blocks=2,
            block_size=self.block_size,
            kv_cache_group_id=0,
        )
        # The SWA group keeps only its last block reachable.
        pool.cache_full_blocks(
            request=req,
            blocks=swa_blocks,
            num_cached_blocks=0,
            num_full_blocks=2,
            block_size=self.block_size,
            kv_cache_group_id=1,
            block_mask=[False, True],
        )
        assert set(collector.block_metrics) == {
            full_blocks[0].block_id,
            full_blocks[1].block_id,
            swa_blocks[1].block_id,
        }
        pool.free_blocks(full_blocks + swa_blocks)
        # Every free block is reallocated: the 3 hashed ones are evicted.
        pool.get_new_blocks(pool.get_num_free_blocks())
        kinds = sorted(e.kv_cache_kind for e in collector.drain_events())
        assert kinds == ["full_attention", "full_attention", "sliding_window"]
        assert collector.block_metrics == {}

    def test_idle_counts_from_release(self):
        pool = self._pool()
        req = _make_request(self.block_size, self.block_size)
        with patch("time.monotonic_ns", return_value=1_000_000_000):
            blocks = pool.get_new_blocks(1)
            pool.cache_full_blocks(
                request=req,
                blocks=blocks,
                num_cached_blocks=0,
                num_full_blocks=1,
                block_size=self.block_size,
                kv_cache_group_id=0,
            )
        with patch("time.monotonic_ns", return_value=100_000_000_000):
            pool.free_blocks(blocks)
        with patch("time.monotonic_ns", return_value=130_000_000_000):
            pool.evict_blocks({blocks[0].block_id})
        (event,) = pool.metrics_collector.drain_events()
        assert abs(event.idle_seconds - 30.0) < 1e-6
        assert abs(event.lifetime_seconds - 129.0) < 1e-6
        assert event.kv_cache_kind == "full_attention"

    def test_move_block_hashes_carries_sample(self):
        pool = self._pool()
        req = _make_request(self.block_size, self.block_size)
        src, dst = pool.get_new_blocks(2)
        pool.cache_full_blocks(
            request=req,
            blocks=[src],
            num_cached_blocks=0,
            num_full_blocks=1,
            block_size=self.block_size,
            kv_cache_group_id=0,
        )
        pool.move_block_hashes(src, dst)
        assert set(pool.metrics_collector.block_metrics) == {dst.block_id}
