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
    get_offload_block_hash,
    get_offload_group_idx,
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


class FixedWindowTier(ExampleSecondaryTierManager):
    """Answers a lookup of a sliding-window chunk in `results` with that result,
    for `max_answers` lookups if set."""

    results: dict[bytes, LookupResult] = {}
    max_answers: int | None = None

    def lookup(self, keys, req_context):
        found = super().lookup(keys, req_context)
        for i, key in enumerate(keys):
            if get_offload_group_idx(key) != 1 or self.max_answers == 0:
                continue
            fixed = self.results.get(get_offload_block_hash(key))
            if fixed is not None:
                found[i] = fixed
                if self.max_answers is not None:
                    self.max_answers -= 1
        return found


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


def _run(
    layout,
    prompt_chunks,
    expected_hit_tokens,
    resend=False,
    *,
    cpu_chunks=CAPACITY_CHUNKS,
    taken_chunks=0,
    empty_cpu_tier=False,
    retention_interval=0,
    tier=None,
):
    commit_hits = TieringOffloadingManager.commit_hits
    refused = []

    def record_refusal(self, keys, *args):
        committed = commit_hits(self, keys, *args)
        if keys and committed is None:
            refused.append(len(keys))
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
                assert _serve(scheduler, prompt_chunks) == 0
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
            with patch.object(TieringOffloadingManager, "commit_hits", record_refusal):
                assert _serve(scheduler, prompt_chunks) == expected_hit_tokens
            # A load is refused only if it does not fit.
            assert not [n for n in refused if n <= cpu_chunks - taken_chunks]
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
    hit's walk asks the secondary tier for no other. The search asks for the rest
    and commits nothing until those lookups converge."""
    _run(
        "full/swa2",
        16,
        14 * BS,
        resend=True,
        cpu_chunks=16,
        retention_interval=None,
        tier={"type": "AnswersNextStepTier", "module_path": __name__},
    )


def _fix_window_lookups(monkeypatch, results, max_answers=None):
    """Make FixedWindowTier answer lookups of these window chunks."""
    num_tokens = 16 * BS + 1
    hashes = create_request(
        num_tokens=num_tokens, common_prefix_len=num_tokens, block_size=BS
    ).block_hashes
    monkeypatch.setattr(
        FixedWindowTier, "results", {hashes[i]: r for i, r in results.items()}
    )
    monkeypatch.setattr(FixedWindowTier, "max_answers", max_answers)


def _run_with_fixed_window_lookups(cpu_chunks, expected_hit_chunks):
    """Every window is stored. The windows of 2 chunks that read chunk i end at
    chunks i + 1 and i + 2."""
    _run(
        "full/swa2",
        16,
        expected_hit_chunks * BS,
        resend=True,
        cpu_chunks=cpu_chunks,
        empty_cpu_tier=True,
        retention_interval=None,
        tier={"type": "FixedWindowTier", "module_path": __name__},
    )


def test_refused_hit_ignores_lookups_of_windows_that_miss_a_chunk(monkeypatch):
    """The lookup of chunk 9 never resolves. Both windows that read it also miss
    chunk 8 or 10, so the search must not wait for it."""
    _fix_window_lookups(
        monkeypatch,
        {8: LookupResult.MISS, 9: LookupResult.RETRY, 10: LookupResult.MISS},
    )
    _run_with_fixed_window_lookups(cpu_chunks=16, expected_hit_chunks=14)


def test_refused_hit_ignores_lookups_that_cannot_enlarge_the_load(monkeypatch):
    """The lookup of chunk 9 never resolves, but a larger boundary commits, so the
    request does not wait for it."""
    _fix_window_lookups(monkeypatch, {9: LookupResult.RETRY})
    _run_with_fixed_window_lookups(cpu_chunks=16, expected_hit_chunks=14)


@pytest.mark.parametrize(
    "open_chunk", [9, 13], ids=["below_a_refused_boundary", "past_a_refused_boundary"]
)
def test_refused_hit_waits_for_a_lookup_that_may_enlarge_the_load(
    monkeypatch, open_chunk
):
    """At most 10 chunks fit. A smaller load would commit while the lookup of chunk
    9 is open, and one of 10 while that of chunk 13 is. The request waits for the
    lookup, promotes nothing meanwhile, and then loads 10."""
    promoted = []
    submit_load = FixedWindowTier.submit_load

    def record_load(self, job):
        promoted.append((len(job.requested_keys), self.max_answers))
        submit_load(self, job)

    monkeypatch.setattr(FixedWindowTier, "submit_load", record_load)
    _fix_window_lookups(monkeypatch, {open_chunk: LookupResult.RETRY}, max_answers=3)
    _run_with_fixed_window_lookups(cpu_chunks=12, expected_hit_chunks=10)
    # One promotion of 12 chunks, with no open answer left.
    assert promoted == [(12, 0)]
