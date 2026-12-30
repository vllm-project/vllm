# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""How much of a request's offloaded prefix gets loaded when the promotion it
needs does not fit in the CPU tier, or takes longer than prefilling.

Runs the real engine scheduler, OffloadingConnector and TieringOffloadingManager
with a small CPU tier and the example secondary tier made to hold every key, so
every lookup is a secondary-tier hit that needs a promotion. A single request is
added and stepped until it is scheduled or for a pre-determined number of steps;
its num_computed_tokens then measures how much offloaded KV actually loaded.

Expected hits: How many tokens we expect to load for different attention patterns;
"""

from collections.abc import Generator
from contextlib import contextmanager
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
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    scheduler as scheduler_module,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.platforms import current_platform
from vllm.v1.core.sched.scheduler import Scheduler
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


@contextmanager
def _tiering_scheduler(
    layout, **extra_config
) -> Generator[tuple[Scheduler, TieringOffloadingManager, ExampleSecondaryTierManager]]:
    """Yield a scheduler whose secondary tier is empty."""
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
            **extra_config,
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
            assert manager.primary_tier._get_num_free_chunks() == CAPACITY_CHUNKS
            yield scheduler, manager, secondary
        finally:
            scheduler.shutdown()
    finally:
        worker_region.cleanup()


def _run(layout, prompt_chunks, expected_hit_tokens, resend=False):
    with _tiering_scheduler(layout) as (scheduler, _, secondary):
        if resend:
            assert _serve(scheduler, prompt_chunks) == 0
            assert scheduler.reset_prefix_cache()
        else:
            secondary.chunks = _HoldsEverything()
        assert _serve(scheduler, prompt_chunks) == expected_hit_tokens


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


@pytest.mark.parametrize("prompt_chunks", [16, 24])
def test_resent_prompt_larger_than_the_cpu_tier_loads_what_fits(prompt_chunks):
    """Storing the prompt leaves part of it only on the secondary tier."""
    _run("full", prompt_chunks, CAPACITY_CHUNKS * BS, resend=True)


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


class _Clock:
    """Virtual time for the connector: a scheduling attempt every second."""

    def __init__(self, monkeypatch, scheduler):
        self.now = 0.0
        self.first_run: float | None = None
        monkeypatch.setattr(scheduler_module.time, "monotonic", lambda: self.now)
        schedule = scheduler.schedule

        def tick():
            self.now += 1.0
            output = schedule()
            if output.scheduled_new_reqs:
                self.first_run = self.now
            return output

        monkeypatch.setattr(scheduler, "schedule", tick)


def _finish_jobs_after(seconds, clock, secondary, monkeypatch):
    get_finished_jobs = secondary.get_finished_jobs
    monkeypatch.setattr(
        secondary,
        "get_finished_jobs",
        lambda: get_finished_jobs() if clock.now > seconds else [],
    )


# Three of the prompt's eight chunks are on the CPU tier, the others only on the
# secondary tier. At four tokens a second, prefilling the 20 tokens of those
# five chunks takes five seconds.
@pytest.mark.parametrize("layout", ["full", "full/swa2"])
@pytest.mark.parametrize(
    "load_seconds,expected_wait,expected_hit_tokens",
    [
        (3, 3, 32),  # the promotion is faster than prefilling
        (30, 5, 12),
        (30, None, 32),  # no bound
    ],
)
def test_wait_for_a_promotion_ends_when_prefilling_would_have(
    layout, load_seconds, expected_wait, expected_hit_tokens, monkeypatch
):
    bounded = expected_wait is not None
    extra_config = {"prefill_tokens_per_s": 4} if bounded else {}
    with _tiering_scheduler(layout, **extra_config) as (scheduler, _, secondary):
        assert _serve(scheduler, 3) == 0
        assert scheduler.reset_prefix_cache()

        clock = _Clock(monkeypatch, scheduler)
        secondary.chunks = _HoldsEverything()
        _finish_jobs_after(load_seconds, clock, secondary, monkeypatch)
        assert _serve(scheduler, 8) == expected_hit_tokens
        # The wait starts at 1, and the load to the GPU takes one more step.
        assert clock.first_run == 2 + (expected_wait if bounded else load_seconds)


def test_wait_for_the_only_window_counts_the_whole_prefill(monkeypatch):
    """The last chunks of both groups are pending, and no other window is stored.
    Without them the request prefills all eight chunks, not only these two."""
    with _tiering_scheduler("full/swa2", prefill_tokens_per_s=4) as (
        scheduler,
        manager,
        secondary,
    ):
        assert _serve(scheduler, 8) == 0
        assert scheduler.reset_prefix_cache()
        other = ReqContext(req_id="other")
        manager.on_new_request(other)
        keys = [make_offload_key(bytes([i]), 0) for i in range(6)]
        positions = [BS * (i + 1) for i in range(6)]
        store = manager.prepare_store(
            keys, positions, other, trigger=StoreTrigger.ON_COMPUTE
        )
        assert store is not None and len(store.evicted_keys) == 4
        manager.complete_store(keys, positions, other, trigger=StoreTrigger.ON_COMPUTE)
        manager.on_request_finished(other)
        manager._process_finished_jobs()  # its stores to the secondary tier

        clock = _Clock(monkeypatch, scheduler)
        secondary.chunks = _HoldsEverything()
        _finish_jobs_after(4, clock, secondary, monkeypatch)
        assert _serve(scheduler, 8) == 32
        assert clock.first_run == 2 + 4


def test_wait_for_a_silent_tier_ends_when_prefilling_would_have(monkeypatch):
    """Any token may be pending while a tier has not answered the lookup."""
    with _tiering_scheduler("full", prefill_tokens_per_s=4) as (
        scheduler,
        _,
        secondary,
    ):
        assert _serve(scheduler, 3) == 0
        assert scheduler.reset_prefix_cache()

        clock = _Clock(monkeypatch, scheduler)
        monkeypatch.setattr(
            secondary,
            "lookup",
            lambda keys, req_context: [LookupResult.RETRY] * len(keys),
        )
        assert _serve(scheduler, 8) == 12
        assert clock.first_run == 2 + 9  # 33 tokens at four a second


def test_request_past_its_wait_bound_loads_only_readable_chunks(monkeypatch):
    """The sliding window must be readable at the shorter boundary too, and an
    attempt that gets no GPU blocks must not start the promotion again."""
    with _tiering_scheduler("full/swa2", prefill_tokens_per_s=4) as (
        scheduler,
        manager,
        secondary,
    ):
        assert _serve(scheduler, 3) == 0
        assert scheduler.reset_prefix_cache()
        request = create_request(
            num_tokens=33, common_prefix_len=33, block_size=BS, max_tokens=1
        )
        # Chunks 3 and 4 are readable for the full-attention group, but another
        # request still writes them for the sliding-window group.
        full, window = (
            [make_offload_key(request.block_hashes[i], group) for i in (3, 4)]
            for group in (0, 1)
        )
        other = ReqContext(req_id="other")
        assert manager.primary_tier.prepare_write([*full, *window], {}, other)
        manager.primary_tier.complete_write(full, {}, other)

        connector = scheduler.connector
        assert isinstance(connector, OffloadingConnector)
        clock = _Clock(monkeypatch, scheduler)
        secondary.chunks = _HoldsEverything()
        connector.on_new_request(request)
        # Prefilling the last five chunks takes five seconds.
        for _ in range(5):
            assert connector.get_num_new_matched_tokens(request, 0) == (None, False)
            assert manager._unallocated_promotion_keys
            clock.now += 1.0
        for _ in range(2):
            assert connector.get_num_new_matched_tokens(request, 0) == (12, True)
            assert not manager._unallocated_promotion_keys
