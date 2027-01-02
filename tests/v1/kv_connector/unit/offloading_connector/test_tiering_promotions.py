# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How much of a request's offloaded prefix gets loaded when the promotion it
needs does not fit in the CPU tier.

Runs the real engine scheduler, OffloadingConnector and TieringOffloadingManager
with a small CPU tier and the example secondary tier made to hold every key, so
every lookup is a secondary-tier hit that needs a promotion. A single request is
added and stepped until it is scheduled or for a pre-determined number of steps;
its num_computed_tokens then measures how much offloaded KV actually loaded.

Expected hits: How many tokens we expect to load for different attention patterns;
"""

from collections import Counter
from unittest.mock import patch

import pytest
import torch

from tests.v1.core.utils import full_layer, new_kv_cache_group, sliding_window_layer
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    create_worker_offload_region,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource

BS = 4  # tokens per block, and per offloaded chunk
MAX_STEPS = 40
CAPACITY_CHUNKS = 12


@pytest.fixture(autouse=True)
def _hybrid_kv_cache(monkeypatch):
    # Without a GPU the platform reports no hybrid KV cache support, and
    # VllmConfig rejects the multi-group layouts below.
    monkeypatch.setattr(
        type(current_platform),
        "support_hybrid_kv_cache",
        classmethod(lambda cls: True),
    )


class _HoldsEverything(dict):
    def __contains__(self, key):
        return True


def _groups(layout):
    kw = dict(block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32)
    specs = {
        "full": lambda: [full_layer(AttentionSpec(**kw))],
        "full/full": lambda: [
            full_layer(AttentionSpec(**kw)),
            full_layer(AttentionSpec(**kw)),
        ],
        "full/full8": lambda: [
            full_layer(AttentionSpec(**kw)),
            full_layer(AttentionSpec(**dict(kw, block_size=2 * BS))),
        ],
        "full/swa2": lambda: [
            full_layer(AttentionSpec(**kw)),
            sliding_window_layer(AttentionSpec(**kw), sliding_window=2 * BS),
        ],
        "full/swa3": lambda: [
            full_layer(AttentionSpec(**kw)),
            sliding_window_layer(AttentionSpec(**kw), sliding_window=3 * BS),
        ],
    }[layout]()
    return [new_kv_cache_group([f"layer{i}"], s) for i, s in enumerate(specs)]


def _serve(scheduler, prompt_chunks):
    """Run one prompt and its stores to completion; return its hit tokens."""
    num_tokens = prompt_chunks * BS + 1
    request = create_request(
        num_tokens=num_tokens,
        common_prefix_len=num_tokens,
        block_size=BS,
        max_tokens=1,
    )
    scheduler.add_request(request)
    hit = None
    steps = 0
    while scheduler.has_requests() and steps < MAX_STEPS:
        steps += 1
        output = scheduler.schedule()
        is_scheduled = False
        if output.scheduled_new_reqs:
            assert len(output.scheduled_new_reqs) == 1
            assert output.scheduled_new_reqs[0].req_id == request.request_id
            is_scheduled = True
            hit = output.scheduled_new_reqs[0].num_computed_tokens

        step_requests = [request] if is_scheduled else []

        # There is no worker. Once load_jobs are reported, fake all jobs
        # complete; async loads therefore report finished_recving now.
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        jobs = set(meta.load_jobs) | set(meta.store_jobs)
        finished_recving = {e.req_id for e in meta.load_jobs.values() if not e.sync}

        scheduler.update_from_output(
            output,
            create_model_runner_output(
                step_requests,
                finished_recving=finished_recving or None,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(jobs, 1)
                ),
            ),
        )

    assert request.is_finished(), f"not finished within {MAX_STEPS} steps"
    return hit


def _run(layout, prompt_chunks, expected_hit_tokens, resend=False):
    mixed = layout == "full/full8"
    vllm_config = create_vllm_config(
        block_size=2 * BS if mixed else BS,
        max_num_batched_tokens=4096,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": CAPACITY_CHUNKS
            * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": [{"type": "example"}],
        },
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=1024, kv_cache_tensors=[], kv_cache_groups=_groups(layout)
    )
    # join_only: the scheduler maps a region the worker already created.
    worker_region = create_worker_offload_region(vllm_config, kv_cache_config)
    try:
        scheduler = create_scheduler(
            vllm_config,
            kv_cache_config=kv_cache_config,
            hash_block_size=BS if mixed else None,
        )
        try:
            connector = scheduler.connector
            assert isinstance(connector, OffloadingConnector)
            assert connector.connector_scheduler is not None
            manager = connector.connector_scheduler.manager
            assert isinstance(manager, TieringOffloadingManager)
            secondary = manager.secondary_tiers[0]
            assert isinstance(secondary, ExampleSecondaryTierManager)
            secondary.chunks = _HoldsEverything()
            assert manager.primary_tier._get_num_free_chunks() == CAPACITY_CHUNKS

            if resend:
                secondary.chunks = {}
                assert _serve(scheduler, prompt_chunks) == 0
                assert scheduler.reset_prefix_cache()
            assert _serve(scheduler, prompt_chunks) == expected_hit_tokens
        finally:
            scheduler.shutdown()
    finally:
        worker_region.cleanup()


@pytest.mark.parametrize(
    "layout,prompt_chunks,expected_hit_tokens",
    [
        # Demand fits: the whole prefix loads.
        ("full", 8, 32),
        ("full/full", 4, 16),
        ("full/swa2", 8, 32),
        # Overload is refused whole, then re-planned to the largest boundary
        # whose minimal key set fits the 12-chunk primary tier: one group
        # shrinks to its capacity (48 tokens); multi-group sets to the largest
        # jointly loadable boundary.
        ("full", 13, 48),
        ("full", 16, 48),
        ("full/full", 16, 24),  # 6 + 6 chunks
        ("full/full8", 16, 32),  # 8 + 4 chunks
        ("full/swa2", 16, 40),  # 10 + 2 chunks
        ("full/swa3", 16, 36),  # 9 + 3 chunks
    ],
)
def test_tiering_promotion_shrink(layout, prompt_chunks, expected_hit_tokens):
    _run(layout, prompt_chunks, expected_hit_tokens)


def test_request_without_promotion_space_counts_once():
    """A hit larger than the CPU tier is refused until the connector asks for
    what fits. The exported counter rises once for the request."""
    get_stats = OffloadingConnector.get_kv_connector_stats
    requests = Counter()

    def record_requests(self):
        stats = get_stats(self)
        if stats is not None:
            requests.update(
                stats.data["data"].get(
                    TieringOffloadingMetrics.PROMOTION_FAILED_REQUESTS, {}
                )
            )
        return stats

    with patch.object(OffloadingConnector, "get_kv_connector_stats", record_requests):
        _run("full", 16, CAPACITY_CHUNKS * BS)
    assert requests == {("no_space",): 1}


@pytest.mark.parametrize("prompt_chunks", [16, 24])
def test_resent_prompt_larger_than_the_cpu_tier_loads_what_fits(prompt_chunks):
    """Storing the prompt leaves part of it only on the secondary tier."""
    _run("full", prompt_chunks, CAPACITY_CHUNKS * BS, resend=True)


def test_promotion_that_loses_its_room_is_planned_again():
    """A store in the step that commits a hit takes 8 of the CPU tier's 12 chunks
    before the hit's 8 promotions claim theirs. The hit still loads, once the
    store lands."""
    on_schedule_end = TieringOffloadingManager.on_schedule_end
    writer = ReqContext("writer")
    keys = [make_offload_key(bytes([i]), 0) for i in range(8)]
    positions = [BS * (i + 1) for i in range(8)]
    trigger = StoreTrigger.ON_PREEMPTION

    def store_in_the_first_step(self, context):
        if writer.req_id in self._req_state:
            return on_schedule_end(self, context)
        self.on_new_request(writer)
        output = self.prepare_store(keys, positions, writer, trigger=trigger)
        assert output is not None and output.keys_to_store == keys
        on_schedule_end(self, context)
        self.complete_store(keys, positions, writer, trigger=trigger)
        return True

    with patch.object(
        TieringOffloadingManager, "on_schedule_end", store_in_the_first_step
    ):
        _run("full", 8, 32)


def test_promoted_hit_reports_its_secondary_tier():
    """Chunks promoted while the request waits count as secondary-tier hits."""
    get_hit_sources = OffloadingConnectorScheduler.get_external_cache_hit_sources
    reported = []

    def record_hit_sources(self, *args, **kwargs):
        reported.append(get_hit_sources(self, *args, **kwargs))
        return reported[-1]

    with (
        # The example tier is CPU-backed; give it a source the primary lacks.
        patch.object(
            ExampleSecondaryTierManager, "cache_hit_source", CacheHitSource.DISK
        ),
        patch.object(
            OffloadingConnectorScheduler,
            "get_external_cache_hit_sources",
            record_hit_sources,
        ),
    ):
        _run("full", 8, 32)
    assert reported[-1] == {CacheHitSource.DISK: 32}


def _run_secondary_gating_case(
    *,
    prompt_chunks: int,
    pri_chunks: int,
    sec_chunks: int,
    min_load_tokens: int,
    capacity_chunks: int = 800,
    tier2_chunks: int = 0,
    recompute_ms_per_1k: float = 43.0,
    lookup_ema_s: float = 0.0,
) -> tuple[int, int, int, int]:
    """Run a request via Scheduler + OffloadingConnector + TieringOffloadingManager.

    Returns (hit_tokens, sec_lookup_rpcs, sec_promo_chunks, tier2_promo_chunks).
    """
    bs = 16
    vllm_config = create_vllm_config(
        block_size=bs,
        max_num_batched_tokens=16384,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.scheduler_config.async_scheduling = False
    sec_cfg = [{"type": "example"}] + (
        [{"type": "example"}] if tier2_chunks > 0 else []
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": capacity_chunks
            * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": sec_cfg,
            "secondary_min_load_tokens": min_load_tokens,
            "recompute_ms_per_1k_tokens": recompute_ms_per_1k,
            "h2d_ms_per_1k_tokens": 1.2,
        },
    )
    kw = dict(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["layer0"], full_layer(AttentionSpec(**kw)))
        ],
    )
    worker_region = create_worker_offload_region(vllm_config, kv_cache_config)
    try:
        scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
        try:
            connector = scheduler.connector
            assert isinstance(connector, OffloadingConnector)
            sched = connector.connector_scheduler
            assert sched is not None
            mgr = sched.manager
            assert isinstance(mgr, TieringOffloadingManager)

            num_tokens = prompt_chunks * bs + 1
            seed_req = create_request(
                num_tokens=num_tokens,
                common_prefix_len=num_tokens,
                block_size=bs,
                max_tokens=1,
                request_id="seed-keys",
            )
            scheduler.kv_cache_manager.get_computed_blocks(seed_req)
            orig_mgr_lookup = mgr.lookup
            mgr.lookup = lambda ks, rc, **kwargs: [LookupResult.MISS] * len(ks)
            sched.on_new_request(seed_req)
            sched.get_num_new_matched_tokens(seed_req, 0)
            req_keys = list(
                sched._req_status[seed_req.request_id].group_states[0].offload_keys
            )
            mgr.on_request_finished(
                sched._req_status[seed_req.request_id].make_req_context()
            )
            del sched._req_status[seed_req.request_id]
            mgr.lookup = orig_mgr_lookup

            mgr.reset_cache()
            if pri_chunks > 0:
                seed_ctx = ReqContext(req_id="seed_pri")
                pri_pos = [(i + 1) * bs for i in range(pri_chunks)]
                out = mgr.primary_tier.prepare_store(
                    req_keys[:pri_chunks],
                    pri_pos,
                    seed_ctx,
                    trigger=StoreTrigger.ON_COMPUTE,
                )
                assert out is not None
                mgr.primary_tier.complete_store(
                    out.keys_to_store,
                    pri_pos,
                    seed_ctx,
                    trigger=StoreTrigger.ON_COMPUTE,
                )
                mgr.primary_tier.on_request_finished(seed_ctx)

            sec0 = mgr.secondary_tiers[0]
            assert isinstance(sec0, ExampleSecondaryTierManager)
            sec0.chunks = {
                k: bytes(SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
                for k in req_keys[pri_chunks : pri_chunks + sec_chunks]
            }
            if tier2_chunks > 0:
                sec1 = mgr.secondary_tiers[1]
                assert isinstance(sec1, ExampleSecondaryTierManager)
                start2 = pri_chunks + sec_chunks
                sec1.chunks = {
                    k: bytes(SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
                    for k in req_keys[start2 : start2 + tier2_chunks]
                }

            if lookup_ema_s > 0.0:
                import time as _time

                now = _time.monotonic()
                for idx in range(len(mgr.secondary_tiers)):
                    mgr._tier_lookup_ema_s[idx] = lookup_ema_s
                    mgr._tier_lookup_updated_at[idx] = now
                    mgr._tier_promo_s_per_1k_ema[idx] = 0.010
                    mgr._tier_promo_updated_at[idx] = now

            stats = {"lookup_rpcs": 0, "promo_chunks": 0, "t2_promo_chunks": 0}
            in_locate = [False]
            orig_locate = mgr._locate

            def tracked_locate(*args, **kwargs):
                in_locate[0] = True
                try:
                    return list(orig_locate(*args, **kwargs))
                finally:
                    in_locate[0] = False

            mgr._locate = tracked_locate
            for tidx, tier in enumerate(mgr.secondary_tiers):
                orig_l = tier.lookup
                orig_s = tier.submit_load

                def make_l(fn):
                    def wrapped(ks, rc):
                        if not in_locate[0]:
                            stats["lookup_rpcs"] += 1
                        return fn(ks, rc)

                    return wrapped

                def make_s(fn, ti):
                    def wrapped(job):
                        stats["promo_chunks"] += len(job.requested_keys)
                        if ti == 1:
                            stats["t2_promo_chunks"] += len(job.requested_keys)
                        return fn(job)

                    return wrapped

                tier.lookup = make_l(orig_l)
                tier.submit_load = make_s(orig_s, tidx)

            request = create_request(
                num_tokens=num_tokens,
                common_prefix_len=num_tokens,
                block_size=bs,
                max_tokens=1,
            )
            scheduler.add_request(request)
            hit = None
            steps = 0
            while scheduler.has_requests() and steps < MAX_STEPS:
                steps += 1
                output = scheduler.schedule()
                is_scheduled = False
                if output.scheduled_new_reqs:
                    is_scheduled = True
                    hit = output.scheduled_new_reqs[0].num_computed_tokens
                step_requests = [request] if is_scheduled else []
                meta = output.kv_connector_metadata
                assert isinstance(meta, OffloadingConnectorMetadata)
                jobs = set(meta.load_jobs) | set(meta.store_jobs)
                finished_recving = {
                    e.req_id for e in meta.load_jobs.values() if not e.sync
                }
                scheduler.update_from_output(
                    output,
                    create_model_runner_output(
                        step_requests,
                        finished_recving=finished_recving or None,
                        kv_connector_worker_meta=OffloadingWorkerMetadata(
                            completed_jobs=dict.fromkeys(jobs, 1)
                        ),
                    ),
                )
            assert request.is_finished() and hit is not None
            return (
                hit,
                stats["lookup_rpcs"],
                stats["promo_chunks"],
                stats["t2_promo_chunks"],
            )
        finally:
            scheduler.shutdown()
    finally:
        worker_region.cleanup()


def test_secondary_gating_sample_early_stop_and_primary_subtraction():
    """Post-sample max_hit_tokens stops secondary fill when sampled prefix is below
    crossover, and primary-hit subtraction skips unprofitable secondary tails."""
    # 12K prompt, 0 primary, 1K secondary hit (< 2K crossover): only the
    # initial geometric sample probes secondary (1 RPC); full fill & promo skip.
    hit, rpcs, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750, pri_chunks=0, sec_chunks=64, min_load_tokens=2048
    )
    assert hit == 0
    assert rpcs == 1
    assert promo == 0

    # 12K prompt, 11K primary, 1K secondary (Etelis example with 200ms lookup):
    # primary prefix is resolved in RAM first, so the secondary gate fires
    # before any sample RPC is issued (0 secondary RPCs, 0 promotions).
    hit, rpcs, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=688,
        sec_chunks=62,
        min_load_tokens=2048,
        lookup_ema_s=0.200,
    )
    assert hit == 688 * 16
    assert rpcs == 0
    assert promo == 0

    # Dynamic crossover (min_load_tokens=0, 200ms lookup EMA): still 0 RPCs.
    hit, rpcs, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=688,
        sec_chunks=62,
        min_load_tokens=0,
        lookup_ema_s=0.200,
    )
    assert hit == 688 * 16
    assert rpcs == 0
    assert promo == 0

    # 12K prompt, 4K primary + 1K secondary: tail sampling stops after 1 RPC
    # (11 tail samples) without a full secondary fill or promotion.
    hit, rpcs, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=256,
        sec_chunks=64,
        min_load_tokens=2048,
    )
    assert hit == 256 * 16
    assert rpcs == 1
    assert promo == 0

    # 12K prompt, 4K primary + 8K secondary (worthwhile above crossover):
    # both primary and secondary are combined into a 12K hit.
    hit, _, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=256,
        sec_chunks=494,
        min_load_tokens=2048,
        lookup_ema_s=0.200,
    )
    assert hit == 750 * 16
    assert promo == 494


def test_secondary_gating_preserves_bisection_monotonicity():
    """Secondary promotion crossover stays monotonic under _plan_largest_load
    capacity shrinking and multi-tier splits."""
    # 10K secondary hit, min_load=2560, primary capacity=3072 (fits above min_load):
    # bisection must still find and promote the 3072-token prefix.
    hit, _, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=0,
        sec_chunks=640,
        min_load_tokens=2560,
        capacity_chunks=192,
    )
    assert hit == 192 * 16
    assert promo == 192

    # Same setup with primary capacity=2048 (< min_load=2560): skips promotion.
    hit, _, promo, _ = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=0,
        sec_chunks=640,
        min_load_tokens=2560,
        capacity_chunks=128,
    )
    assert hit == 0
    assert promo == 0

    # Multi-tier: tier 0 holds 4K (>= 3K), tier 1 holds 1K (< 3K).
    # Promotes tier 0's 4K while skipping tier 1's 1K tail.
    hit, _, promo, t2_promo = _run_secondary_gating_case(
        prompt_chunks=750,
        pri_chunks=0,
        sec_chunks=256,
        tier2_chunks=64,
        min_load_tokens=3072,
    )
    assert hit == 256 * 16
    assert promo == 256
    assert t2_promo == 0


def test_secondary_gating_fills_primary_eviction_hole():
    """An eviction hole inside primary (chunk 100 missing from primary, chunks
    101..687 still resident in primary) is filled from secondary so the
    downstream 9.4K primary prefix is unlocked rather than recomputed."""
    bs = 16
    prompt_chunks = 750
    vllm_config = create_vllm_config(
        block_size=bs,
        max_num_batched_tokens=16384,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 800 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": [{"type": "example"}],
            "secondary_min_load_tokens": 2048,
            "recompute_ms_per_1k_tokens": 43.0,
            "h2d_ms_per_1k_tokens": 1.2,
        },
    )
    kw = dict(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32)
    kv_cache_config = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["layer0"], full_layer(AttentionSpec(**kw)))
        ],
    )
    worker_region = create_worker_offload_region(vllm_config, kv_cache_config)
    try:
        scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
        try:
            connector = scheduler.connector
            assert isinstance(connector, OffloadingConnector)
            sched = connector.connector_scheduler
            assert sched is not None
            mgr = sched.manager
            assert isinstance(mgr, TieringOffloadingManager)

            num_tokens = prompt_chunks * bs + 1
            seed_req = create_request(
                num_tokens=num_tokens,
                common_prefix_len=num_tokens,
                block_size=bs,
                max_tokens=1,
                request_id="seed-hole-keys",
            )
            scheduler.kv_cache_manager.get_computed_blocks(seed_req)
            orig_mgr_lookup = mgr.lookup
            mgr.lookup = lambda ks, rc, **kwargs: [LookupResult.MISS] * len(ks)
            sched.on_new_request(seed_req)
            sched.get_num_new_matched_tokens(seed_req, 0)
            req_keys = list(
                sched._req_status[seed_req.request_id].group_states[0].offload_keys
            )
            mgr.on_request_finished(
                sched._req_status[seed_req.request_id].make_req_context()
            )
            del sched._req_status[seed_req.request_id]
            mgr.lookup = orig_mgr_lookup

            # Primary has chunks 0..99 and 101..687 (chunk 100 evicted to secondary).
            mgr.reset_cache()
            pri_indices = [i for i in range(688) if i != 100]
            seed_ctx = ReqContext(req_id="seed_pri_hole")
            pri_keys = [req_keys[i] for i in pri_indices]
            pri_pos = [(i + 1) * bs for i in pri_indices]
            out = mgr.primary_tier.prepare_store(
                pri_keys, pri_pos, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            assert out is not None
            mgr.primary_tier.complete_store(
                out.keys_to_store, pri_pos, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            mgr.primary_tier.on_request_finished(seed_ctx)

            sec0 = mgr.secondary_tiers[0]
            assert isinstance(sec0, ExampleSecondaryTierManager)
            sec0.chunks = {
                req_keys[100]: bytes(SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
            }
            # Seed a slow promotion EMA (125 ms/1K, ~3x slower than 43 ms/1K
            # recompute) so this test exercises the cost-crossover branch: only
            # the missing chunks are charged to promotion cost while the full
            # downstream 9.4K prefix is credited to recompute savings.
            import time as _time

            now = _time.monotonic()
            mgr._tier_lookup_ema_s[0] = 0.0
            mgr._tier_lookup_updated_at[0] = now
            mgr._tier_promo_s_per_1k_ema[0] = 0.125
            mgr._tier_promo_updated_at[0] = now
            promo_chunks = []
            orig_s = sec0.submit_load

            def tracked_s(job):
                promo_chunks.extend(job.requested_keys)
                return orig_s(job)

            sec0.submit_load = tracked_s

            request = create_request(
                num_tokens=num_tokens,
                common_prefix_len=num_tokens,
                block_size=bs,
                max_tokens=1,
            )
            scheduler.add_request(request)
            hit = None
            steps = 0
            while scheduler.has_requests() and steps < MAX_STEPS:
                steps += 1
                output = scheduler.schedule()
                is_scheduled = False
                if output.scheduled_new_reqs:
                    is_scheduled = True
                    hit = output.scheduled_new_reqs[0].num_computed_tokens
                step_requests = [request] if is_scheduled else []
                meta = output.kv_connector_metadata
                assert isinstance(meta, OffloadingConnectorMetadata)
                jobs = set(meta.load_jobs) | set(meta.store_jobs)
                finished_recving = {
                    e.req_id for e in meta.load_jobs.values() if not e.sync
                }
                scheduler.update_from_output(
                    output,
                    create_model_runner_output(
                        step_requests,
                        finished_recving=finished_recving or None,
                        kv_connector_worker_meta=OffloadingWorkerMetadata(
                            completed_jobs=dict.fromkeys(jobs, 1)
                        ),
                    ),
                )
            assert request.is_finished()
            assert hit == 688 * bs
            assert promo_chunks == [req_keys[100]]
        finally:
            scheduler.shutdown()
    finally:
        worker_region.cleanup()


def test_secondary_gating_fills_multitier_gap_and_double_gap():
    """Earlier-tier hits past a gap must not shrink rem and skip the tier
    holding the gap, and skipping a short tail lookup must not block
    committing an earlier gap-filling hit from the same tier."""
    bs = 16
    prompt_chunks = 750

    def run_layout(
        pri_indices: list[int],
        t0_indices: list[int],
        t1_indices: list[int] | None,
        *,
        lookup_ema_s: float = 0.0,
        promo_ema_s: float = 0.010,
        slow_last_tier_only: bool = False,
    ) -> tuple[int, list[int]]:
        n_sec = 2 if t1_indices is not None else 1
        vllm_config = create_vllm_config(
            block_size=bs,
            max_num_batched_tokens=16384,
            disable_hybrid_kv_cache_manager=False,
        )
        vllm_config.scheduler_config.async_scheduling = False
        vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "TieringOffloadingSpec",
                "cpu_bytes_to_use": 800 * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                "secondary_tiers": [{"type": "example"} for _ in range(n_sec)],
                "secondary_min_load_tokens": 2048,
                "recompute_ms_per_1k_tokens": 43.0,
                "h2d_ms_per_1k_tokens": 1.2,
            },
        )
        kw = dict(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32)
        kv_cache_config = KVCacheConfig(
            num_blocks=2048,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["layer0"], full_layer(AttentionSpec(**kw)))
            ],
        )
        worker_region = create_worker_offload_region(vllm_config, kv_cache_config)
        try:
            scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
            try:
                connector = scheduler.connector
                assert isinstance(connector, OffloadingConnector)
                sched = connector.connector_scheduler
                assert sched is not None
                mgr = sched.manager
                assert isinstance(mgr, TieringOffloadingManager)

                num_tokens = prompt_chunks * bs + 1
                seed_req = create_request(
                    num_tokens=num_tokens,
                    common_prefix_len=num_tokens,
                    block_size=bs,
                    max_tokens=1,
                    request_id="seed-gap-keys",
                )
                scheduler.kv_cache_manager.get_computed_blocks(seed_req)
                orig_l = mgr.lookup
                mgr.lookup = lambda ks, rc, **kwargs: [LookupResult.MISS] * len(ks)
                sched.on_new_request(seed_req)
                sched.get_num_new_matched_tokens(seed_req, 0)
                req_keys = list(
                    sched._req_status[seed_req.request_id].group_states[0].offload_keys
                )
                mgr.on_request_finished(
                    sched._req_status[seed_req.request_id].make_req_context()
                )
                del sched._req_status[seed_req.request_id]
                mgr.lookup = orig_l

                mgr.reset_cache()
                if pri_indices:
                    seed_ctx = ReqContext(req_id="seed_pri_gap")
                    pri_keys = [req_keys[i] for i in pri_indices]
                    pri_pos = [(i + 1) * bs for i in pri_indices]
                    out = mgr.primary_tier.prepare_store(
                        pri_keys, pri_pos, seed_ctx, trigger=StoreTrigger.ON_COMPUTE
                    )
                    assert out is not None
                    mgr.primary_tier.complete_store(
                        out.keys_to_store,
                        pri_pos,
                        seed_ctx,
                        trigger=StoreTrigger.ON_COMPUTE,
                    )
                    mgr.primary_tier.on_request_finished(seed_ctx)

                sec0 = mgr.secondary_tiers[0]
                assert isinstance(sec0, ExampleSecondaryTierManager)
                sec0.chunks = {
                    req_keys[i]: bytes(SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
                    for i in t0_indices
                }
                if t1_indices is not None:
                    sec1 = mgr.secondary_tiers[1]
                    assert isinstance(sec1, ExampleSecondaryTierManager)
                    sec1.chunks = {
                        req_keys[i]: bytes(SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT)
                        for i in t1_indices
                    }

                if lookup_ema_s > 0.0 or promo_ema_s != 0.010:
                    import time as _time

                    now = _time.monotonic()
                    targets = (
                        [len(mgr.secondary_tiers) - 1]
                        if slow_last_tier_only
                        else list(range(len(mgr.secondary_tiers)))
                    )
                    for idx in targets:
                        mgr._tier_lookup_ema_s[idx] = lookup_ema_s
                        mgr._tier_lookup_updated_at[idx] = now
                        mgr._tier_promo_s_per_1k_ema[idx] = promo_ema_s
                        mgr._tier_promo_updated_at[idx] = now

                promo_counts = [0] * n_sec
                for ti, tier in enumerate(mgr.secondary_tiers):
                    orig_s = tier.submit_load

                    def make_s(fn, idx):
                        def wrapped(job):
                            promo_counts[idx] += len(job.requested_keys)
                            return fn(job)

                        return wrapped

                    tier.submit_load = make_s(orig_s, ti)

                request = create_request(
                    num_tokens=num_tokens,
                    common_prefix_len=num_tokens,
                    block_size=bs,
                    max_tokens=1,
                )
                scheduler.add_request(request)
                hit = None
                steps = 0
                while scheduler.has_requests() and steps < MAX_STEPS:
                    steps += 1
                    output = scheduler.schedule()
                    is_scheduled = False
                    if output.scheduled_new_reqs:
                        is_scheduled = True
                        hit = output.scheduled_new_reqs[0].num_computed_tokens
                    step_reqs = [request] if is_scheduled else []
                    meta = output.kv_connector_metadata
                    assert isinstance(meta, OffloadingConnectorMetadata)
                    jobs = set(meta.load_jobs) | set(meta.store_jobs)
                    finished_recving = {
                        e.req_id for e in meta.load_jobs.values() if not e.sync
                    }
                    scheduler.update_from_output(
                        output,
                        create_model_runner_output(
                            step_reqs,
                            finished_recving=finished_recving or None,
                            kv_connector_worker_meta=OffloadingWorkerMetadata(
                                completed_jobs=dict.fromkeys(jobs, 1)
                            ),
                        ),
                    )
                assert request.is_finished() and hit is not None
                return hit, promo_counts
            finally:
                scheduler.shutdown()
        finally:
            worker_region.cleanup()

    # Case 1 (Etelis): tier 0 holds 12K except chunk 100, which sits in tier 1.
    # Tier 1 must not be skipped; promoting chunk 100 unlocks all 12K tokens.
    t0_gap100 = [i for i in range(prompt_chunks) if i != 100]
    hit, promos = run_layout([], t0_gap100, [100], lookup_ema_s=0.200)
    assert hit == prompt_chunks * bs
    assert promos == [749, 1]

    # Case 1b: same multi-tier gap when tier 1 also has a slow 125 ms/1K promo
    # EMA (3x slower than recompute). Charging only tier 1's actual load still
    # unlocks all 12K tokens.
    hit, promos = run_layout(
        [],
        t0_gap100,
        [100],
        lookup_ema_s=0.200,
        promo_ema_s=0.125,
        slow_last_tier_only=True,
    )
    assert hit == prompt_chunks * bs
    assert promos == [749, 1]

    # Case 1c: power-of-2 primary eviction hole (chunk 128) at 125 ms/1K promo.
    pri_hole128 = [i for i in range(prompt_chunks) if i != 128]
    hit, promos = run_layout(pri_hole128, [128], None, promo_ema_s=0.125)
    assert hit == prompt_chunks * bs
    assert promos == [1]

    # Case 1d (control): no hole, 0 primary, 12K in slow 125 ms/1K secondary
    # must still be skipped since loading all 12K is slower than recomputing.
    hit, promos = run_layout([], list(range(prompt_chunks)), None, promo_ema_s=0.125)
    assert hit == 0
    assert promos == [0]

    # Case 2 (double gap): primary holds 0..99 and 101..699, tier 0 holds hole
    # chunk 100 plus an 800-token tail (700..749 < 2K). Skipping the tail lookup
    # must not block committing chunk 100 to unlock 11,200 tokens.
    pri_double = [i for i in range(700) if i != 100]
    t0_double = [100] + list(range(700, prompt_chunks))
    hit, promos = run_layout(pri_double, t0_double, None, lookup_ema_s=0.200)
    assert hit == 700 * bs
    assert promos == [1]
