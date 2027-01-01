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

from tests.v1.core.utils import (
    chunked_local_layer,
    full_layer,
    new_kv_cache_group,
    sliding_window_layer,
)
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
    NoSpace,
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


class AnswersNextStepTier(ExampleSecondaryTierManager):
    """Resolves a request's first lookup of a key one step later, as the tiers
    that look up in a background thread do."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._asked = set()
        self._answered = set()

    def lookup(self, keys, req_context):
        req_id = req_context.req_id
        self._asked.update((req_id, key) for key in keys)
        return [
            result if (req_id, key) in self._answered else LookupResult.RETRY
            for key, result in zip(keys, super().lookup(keys, req_context))
        ]

    def on_schedule_end(self, context):
        self._answered |= self._asked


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
        "swa4": lambda: [
            sliding_window_layer(AttentionSpec(**kw), sliding_window=4 * BS),
        ],
        "full/swa2": lambda: [
            full_layer(AttentionSpec(**kw)),
            sliding_window_layer(AttentionSpec(**kw), sliding_window=2 * BS),
        ],
        "full/swa3": lambda: [
            full_layer(AttentionSpec(**kw)),
            sliding_window_layer(AttentionSpec(**kw), sliding_window=3 * BS),
        ],
        "full/local4": lambda: [
            full_layer(AttentionSpec(**kw)),
            chunked_local_layer(AttentionSpec(**kw), attention_chunk_size=4 * BS),
        ],
    }[layout]()
    return [new_kv_cache_group([f"layer{i}"], s) for i, s in enumerate(specs)]


def _serve(scheduler, *prompt_chunks):
    """Run a request for each prompt length, all with the same prefix, and their
    stores to completion; return the hit tokens of each."""
    requests = [
        create_request(
            num_tokens=num_chunks * BS + 1,
            common_prefix_len=num_chunks * BS + 1,
            block_size=BS,
            max_tokens=1,
        )
        for num_chunks in prompt_chunks
    ]
    for request in requests:
        scheduler.add_request(request)
    hits = {}
    steps = 0
    while scheduler.has_requests() and steps < MAX_STEPS:
        steps += 1
        output = scheduler.schedule()
        new_hits = {
            new.req_id: new.num_computed_tokens for new in output.scheduled_new_reqs
        }
        hits.update(new_hits)
        step_requests = [r for r in requests if r.request_id in new_hits]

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

    assert all(r.is_finished() for r in requests), f"not finished in {MAX_STEPS} steps"
    return tuple(hits[r.request_id] for r in requests)


def _run(
    layout,
    prompt_chunks,
    *expected_hit_tokens,
    resend=False,
    cpu_chunks=CAPACITY_CHUNKS,
    taken_chunks=0,
    empty_cpu_tier=False,
    retention_interval=0,
    tier=None,
    second_prompt_chunks=None,
):
    """Check the hit tokens and return the commits, each as its number of chunks
    and whether they fit."""
    commit_hits = TieringOffloadingManager.commit_hits
    commits = []

    def record_commit(self, keys, *args):
        committed = commit_hits(self, keys, *args)
        if keys:
            commits.append((len(keys), not isinstance(committed, NoSpace)))
        return committed

    mixed = layout == "full/full8"
    vllm_config = create_vllm_config(
        block_size=2 * BS if mixed else BS,
        max_num_batched_tokens=4096,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.scheduler_config.async_scheduling = False
    vllm_config.cache_config.prefix_cache_retention_interval = retention_interval
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": cpu_chunks * SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
            "secondary_tiers": [tier or {"type": "example"}],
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
            assert manager.primary_tier._get_num_free_chunks() == cpu_chunks

            if resend:
                secondary.chunks = {}
                assert _serve(scheduler, prompt_chunks) == (0,)
                assert scheduler.reset_prefix_cache()
                if empty_cpu_tier:
                    manager.primary_tier.reset_cache()
            if taken_chunks:
                # Another request is storing these chunks.
                assert manager.primary_tier.prepare_store(
                    [make_offload_key(b"%d" % i, 0) for i in range(taken_chunks)],
                    range(taken_chunks),
                    ReqContext("other"),
                    trigger=StoreTrigger.ON_COMPUTE,
                )
            with patch.object(TieringOffloadingManager, "commit_hits", record_commit):
                others = [second_prompt_chunks] if second_prompt_chunks else []
                hits = _serve(scheduler, prompt_chunks, *others)
                assert hits == expected_hit_tokens
            if len(hits) == 1:
                # A load is refused only if it does not fit.
                space = cpu_chunks - taken_chunks
                assert all(fits or n > space for n, fits in commits)
        finally:
            scheduler.shutdown()
    finally:
        worker_region.cleanup()
    return commits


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
        ("full/local4", 16, 48),  # 12 + 0 chunks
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


@pytest.mark.parametrize("layout,hit_tokens", [("full", 48), ("full/swa3", 36)])
def test_hit_is_refused_once_per_plan(layout, hit_tokens):
    """The refusal says how much fits, so the next commit takes it."""
    commits = _run(layout, 16, hit_tokens)
    assert [fits for _, fits in commits[:2]] == [False, True]


@pytest.mark.parametrize(
    "layout,hit_tokens", [("full", 48), ("full/swa2", 40), ("full/swa3", 36)]
)
def test_second_request_waits_for_the_chunks_the_first_promotes(layout, hit_tokens):
    """Two requests with the same prompt arrive together. The first promotes all
    that fits, so cutting chunks off the second one's hit frees no slot."""
    _run(
        layout,
        16,
        hit_tokens,
        64,
        cpu_chunks=24,
        taken_chunks=12,
        second_prompt_chunks=16,
    )


def test_second_request_adds_to_the_chunks_the_first_promotes():
    """The first request promotes 7 + 2 chunks and leaves two slots free. The
    second one shares them, so 8 + 2 chunks fit."""
    commits = _run("full/swa2", 7, 28, 64, cpu_chunks=11, second_prompt_chunks=16)
    assert commits[:3] == [(9, True), (18, False), (10, True)]


def test_window_pinned_by_another_request_needs_no_room():
    """The first request promotes the window of chunks 5 to 8 and leaves two slots
    free. A load of 10 chunks shares two of them, so one retry finds it."""
    commits = _run("swa4", 8, 32, 64, cpu_chunks=6, second_prompt_chunks=16)
    assert commits[:3] == [(4, True), (4, False), (4, True)]


def test_longer_load_can_read_fewer_chunks():
    """Chunked local attention reads no chunk at the end of an attention chunk:
    32 tokens read 8 + 0 chunks, 28 tokens 7 + 3."""
    _run("full/local4", 16, 32, cpu_chunks=8)


def test_chunk_without_room_can_end_past_the_hit():
    """A hit of 12 tokens reads an 8-token chunk that ends at 16. If that one has
    no room, the next walk must still get shorter."""
    _run("full/full8", 16, 8, cpu_chunks=4)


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


@pytest.mark.parametrize("cpu_chunks,taken_chunks", [(12, 0), (16, 0), (24, 12)])
def test_refused_hit_falls_back_to_a_smaller_stored_window(cpu_chunks, taken_chunks):
    """A retention interval of 5 chunks stores the windows that end at chunks 5,
    10, 15 and 16. The CPU tier fits 10 prefix chunks and their window, not 15."""
    _run(
        "full/swa2",
        16,
        10 * BS,
        resend=True,
        cpu_chunks=cpu_chunks,
        taken_chunks=taken_chunks,
        empty_cpu_tier=True,
        retention_interval=5 * BS,
    )


def test_refused_hit_waits_for_lookups_of_smaller_windows():
    """Every window is stored, but the CPU tier still holds the last one, so the
    first walk asks the secondary tier for no other. The next one asks for the
    rest and commits nothing until those lookups converge."""
    _run(
        "full/swa2",
        16,
        14 * BS,
        resend=True,
        cpu_chunks=16,
        retention_interval=None,
        tier={"type": "AnswersNextStepTier", "module_path": __name__},
    )
