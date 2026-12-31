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
from vllm.v1.kv_offload.base import ReqContext, StoreTrigger, make_offload_key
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
