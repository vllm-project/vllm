# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Upstream unit, GPU BlockTables, and AsyncScheduler tests for dynamic Mamba
speculative block sizing & post-verify tail reclamation (issue #75935).

Target location in vllm-project/vllm:
  tests/v1/core/test_mamba_dynamic_spec_reclaim.py
"""

from __future__ import annotations

import pytest
import torch

from tests.v1.core.utils import (
    create_requests,
    create_scheduler,
    new_kv_cache_group,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker.gpu.block_table import BlockTables


def _make_mamba_manager(
    num_gpu_blocks: int = 64,
    num_spec_blocks: int = 2,
    block_size: int = 2048,
    group_id: int = 0,
    enable_prefix_caching: bool = False,
    block_pool: BlockPool | None = None,
) -> tuple[MambaManager, BlockPool]:
    if block_pool is None:
        block_pool = BlockPool(
            num_gpu_blocks=num_gpu_blocks,
            enable_caching=enable_prefix_caching,
            hash_block_size=block_size,
        )
    layer_cfg = MambaManager.layer_config(
        MambaSpec(
            block_size=block_size,
            shapes=((8, 128, 128),),
            dtypes=(torch.float32,),
        ),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=num_spec_blocks,
    )
    mgr = MambaManager(
        new_kv_cache_group([f"layers.{group_id}.linear_attn"], layer_cfg),
        block_pool=block_pool,
        enable_caching=enable_prefix_caching,
        kv_cache_group_id=group_id,
        scheduler_block_size=block_size,
    )
    return mgr, block_pool


def _make_mamba_scheduler(
    schedule: list[tuple[int, int, int]],
    *,
    num_blocks: int = 64,
    k_max: int = 2,
    max_num_seqs: int = 32,
    block_size: int = 16,
    async_scheduling: bool = False,
    use_replayssm: bool = False,
    enable_prefix_caching: bool = False,
    pipeline_parallel_size: int = 1,
    extra_non_spec_mamba_group: bool = False,
) -> Scheduler | AsyncScheduler:
    mamba_cfg = MambaManager.layer_config(
        MambaSpec(
            block_size=block_size,
            shapes=((8, 128, 128),),
            dtypes=(torch.float32,),
        ),
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_blocks=k_max,
    )
    sched = create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=8192,
        num_blocks=num_blocks,
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        num_speculative_tokens=k_max,
        num_speculative_tokens_per_batch_size=schedule,
        async_scheduling=async_scheduling,
        pipeline_parallel_size=pipeline_parallel_size,
        mamba_layer_config=mamba_cfg,
    )
    if use_replayssm or extra_non_spec_mamba_group:
        if use_replayssm:
            sched.vllm_config.cache_config.use_replayssm = True
        kv_cfg = sched.kv_cache_config
        if extra_non_spec_mamba_group:
            # Insert a non-spec Mamba group (max_speculative_blocks=0) BEFORE
            # the speculative Mamba group to verify heterogeneous handling.
            non_spec_cfg = MambaManager.layer_config(
                MambaSpec(
                    block_size=block_size,
                    shapes=((4, 64),),
                    dtypes=(torch.float32,),
                ),
                enable_prefix_caching=False,
                num_speculative_blocks=0,
            )
            groups = [
                kv_cfg.kv_cache_groups[0],
                new_kv_cache_group(["mamba_non_spec"], non_spec_cfg),
                kv_cfg.kv_cache_groups[1],
            ]
            kv_cfg = KVCacheConfig(
                num_blocks=kv_cfg.num_blocks,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
            )
        cls = AsyncScheduler if async_scheduling else Scheduler
        sched = cls(
            vllm_config=sched.vllm_config,
            kv_cache_config=kv_cfg,
            block_size=sched.block_size,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(sched.vllm_config),
        )
    return sched


def _dummy_output(
    sched_out,
    *,
    verified_override: dict[str, int] | None = None,
    accepted_override: dict[str, int] | None = None,
    none_when_no_drafts: bool = False,
) -> ModelRunnerOutput:
    req_ids = list(sched_out.num_scheduled_tokens.keys())
    sampled: list[list[int]] = []
    drafted: list[int] = []
    verified: list[int] = []
    any_draft = False
    for rid in req_ids:
        k_sched = len(sched_out.scheduled_spec_decode_tokens.get(rid, ()))
        if k_sched > 0:
            any_draft = True
        k_ver = (
            verified_override[rid]
            if verified_override and rid in verified_override
            else k_sched
        )
        k_acc = (
            accepted_override[rid]
            if accepted_override and rid in accepted_override
            else k_ver
        )
        sampled.append([101] * (1 + k_acc))
        drafted.append(k_sched)
        verified.append(k_ver)
    use_none = none_when_no_drafts and not any_draft
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        num_drafted_tokens_per_req=None if use_none else drafted,
        num_verified_tokens_per_req=None if use_none else verified,
    )


def _propose_drafts(sched: Scheduler, sched_out, k_propose: int) -> None:
    """Feed real draft token IDs into sync Scheduler like ModelRunner does."""
    req_ids = list(sched_out.num_scheduled_tokens.keys())
    drafts = [[202 + i for i in range(k_propose)] for _ in req_ids]
    sched.update_draft_token_ids(DraftTokenIds(req_ids=req_ids, draft_token_ids=drafts))


def test_mamba_manager_shrink_realloc_grow_and_conservation() -> None:
    """Verify 2->1->0 reclamation, disjoint reuse, and 0->2 growth."""
    total_blocks = 32
    mgr, pool = _make_mamba_manager(num_gpu_blocks=total_blocks, num_spec_blocks=2)
    init_free = pool.get_num_free_blocks()
    assert init_free == total_blocks - 1

    mgr.set_active_speculative_blocks(2)
    mgr.allocate_new_blocks("req_a", 100, 100)
    assert len(mgr.req_to_blocks["req_a"]) == 3
    live_b0 = mgr.req_to_blocks["req_a"][0].block_id

    mgr.set_active_speculative_blocks(1)
    s1 = mgr.reclaim_speculative_blocks("req_a", keep_spec_blocks=1)
    assert len(s1) == 1
    pool.free_blocks(reversed(s1))

    mgr.set_active_speculative_blocks(0)
    s0 = mgr.reclaim_speculative_blocks("req_a", keep_spec_blocks=0)
    assert len(s0) == 1
    pool.free_blocks(reversed(s0))
    assert len(mgr.req_to_blocks["req_a"]) == 1
    assert mgr.req_to_blocks["req_a"][0].block_id == live_b0

    mgr.allocate_new_blocks("req_b", 100, 100)
    ids_a = {b.block_id for b in mgr.req_to_blocks["req_a"]}
    ids_b = {b.block_id for b in mgr.req_to_blocks["req_b"]}
    assert ids_a.isdisjoint(ids_b)

    mgr.set_active_speculative_blocks(2)
    added = mgr.allocate_new_blocks("req_a", 108, 108)
    assert len(added) == 2
    assert mgr.req_to_blocks["req_a"][0].block_id == live_b0
    assert {b.block_id for b in mgr.req_to_blocks["req_a"]}.isdisjoint(ids_b)

    for rid in ("req_a", "req_b"):
        popped = mgr.pop_blocks_for_free(rid)
        pool.free_blocks(reversed(popped))
    assert pool.get_num_free_blocks() == init_free


def test_mamba_manager_prefix_caching_reclaim_is_noop() -> None:
    mgr, pool = _make_mamba_manager(
        num_gpu_blocks=32, num_spec_blocks=2, enable_prefix_caching=True
    )
    init_free = pool.get_num_free_blocks()
    mgr.allocate_new_blocks("req_pc", 100, 100)
    before_len = len(mgr.req_to_blocks["req_pc"])
    assert mgr.reclaim_speculative_blocks("req_pc", keep_spec_blocks=0) == []
    assert len(mgr.req_to_blocks["req_pc"]) == before_len
    pool.free_blocks(reversed(mgr.pop_blocks_for_free("req_pc")))
    assert pool.get_num_free_blocks() == init_free


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_block_tables_same_step_shrink_and_append_no_race_or_overflow() -> None:
    """Regression test for same-step shrink + append on a full max_num_reqs
    multi-group BlockTables (verifies zero write-write race and zero
    FusedStagedWriter capacity overflow)."""
    device = torch.device("cuda:0")
    max_reqs = 16
    # 4 Mamba groups (trailing_null=2) + 2 Attention groups (trailing_null=0)
    bt = BlockTables(
        block_sizes=[16, 16, 16, 16, 16, 16],
        max_num_reqs=max_reqs,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[3, 3, 3, 3, 8, 8],
        trailing_null_blocks=[2, 2, 2, 2, 0, 0],
        device=device,
    )
    idx = torch.arange(max_reqs, dtype=torch.int32, device=device)

    # Step 1: fill all 16 requests across all 6 groups
    for r in range(max_reqs):
        base = 10 + r * 10
        bt.append_block_ids(
            r,
            (
                [base, base + 1, base + 2],
                [base + 3, base + 4, base + 5],
                [base + 6, base + 7, base + 8],
                [base + 9, base + 10, base + 11],
                [500 + r, 550 + r],
                [600 + r, 650 + r],
            ),
            overwrite=True,
        )
    bt.apply_staged_writes()

    # Step 2 (SAME STEP before single apply_staged_writes): shrink all 4 Mamba
    # groups 3->1 AND append 1 new Mamba block + 1 new Attention block per req!
    for r in range(max_reqs):
        for gid in range(4):
            bt.shrink_group_block_ids(r, gid, 1)
        bt.append_block_ids(
            r,
            (
                [1000 + r],
                [2000 + r],
                [3000 + r],
                [4000 + r],
                [5000 + r],
                [6000 + r],
            ),
            overwrite=False,
        )
    bt.apply_staged_writes()

    gathered = bt.gather_block_tables(idx, num_reqs_padded=max_reqs)
    for r in range(max_reqs):
        base = 10 + r * 10
        assert gathered[0][r].tolist() == [base, 1000 + r, 0]
        assert gathered[1][r].tolist() == [base + 3, 2000 + r, 0]
        assert gathered[2][r].tolist() == [base + 6, 3000 + r, 0]
        assert gathered[3][r].tolist() == [base + 9, 4000 + r, 0]
        assert gathered[4][r, :3].tolist() == [500 + r, 550 + r, 5000 + r]
        assert gathered[5][r, :3].tolist() == [600 + r, 650 + r, 6000 + r]

    # Step 3: pure shrink 2->1 (k=0) with ZERO staged writes -> gather zeroes [1..2]
    for r in range(max_reqs):
        for gid in range(4):
            bt.shrink_group_block_ids(r, gid, 1)
    bt.apply_staged_writes()
    gathered_k0 = bt.gather_block_tables(idx, num_reqs_padded=max_reqs)
    for r in range(max_reqs):
        base = 10 + r * 10
        assert gathered_k0[0][r].tolist() == [base, 0, 0]


def test_async_scheduler_defers_tail_reclaim_without_connector_and_blocks_uaf() -> None:
    """AsyncScheduler with defer_block_free=False must fence reclaimed tail
    blocks until in-flight steps finish, blocking premature reallocation."""
    # Pool of 16 blocks (15 usable):
    # Each req uses 1 attn block + (1 + k) Mamba blocks.
    # Wave 1 (2 reqs @ k=2): 2 * 4 = 8 blocks (7 free).
    # Wave 2 (2 reqs @ k=1): 2 * 3 = 6 blocks (1 free).
    # Probe req (needs 3 blocks @ k=1): CANNOT fit while Wave 1's 2 reclaimed
    # tail blocks are fenced; fits ONLY after in-flight step 4 completes!
    sched = _make_mamba_scheduler(
        schedule=[(1, 2, 2), (3, 8, 1)],
        num_blocks=16,
        k_max=2,
        max_num_seqs=8,
        block_size=64,
        async_scheduling=True,
    )
    if (
        not isinstance(sched, AsyncScheduler)
        or sched.vllm_config.max_concurrent_batches <= 1
    ):
        pytest.skip("AsyncScheduler multi-batch pipeline disabled on this platform")
    assert sched.defer_block_free is False
    assert sched._defer_mamba_reclaim is True
    ctrl = sched._mamba_dynamic_spec
    assert ctrl is not None
    pool = sched.kv_cache_manager.block_pool
    init_free = pool.get_num_free_blocks()
    _, mamba_mgr = ctrl.mamba_managers[0]

    # Step 1: prefill Wave 1 (2 reqs @ k=2) -> complete prefill
    reqs1 = create_requests(num_requests=2, num_tokens=8, max_tokens=20)
    for req in reqs1:
        sched.add_request(req)
    out1 = sched.schedule()
    assert sched.sched_step_seq == 1
    sched.update_from_output(out1, _dummy_output(out1))
    assert sched.processed_step_seq == 1

    # Step 2: Wave 1 decodes at k=2 (in flight)
    out2 = sched.schedule()
    assert sched.sched_step_seq == 2
    assert ctrl.active_spec_blocks == 2
    for r in reqs1:
        assert len(out2.scheduled_spec_decode_tokens[r.request_id]) == 2

    # Step 3 (pipelined while step 2 in flight): burst +2 reqs -> k drops 2->1.
    # Wave 1 runs its drain decode step at k=1 in out3!
    reqs2 = create_requests(num_requests=2, num_tokens=8, max_tokens=20)
    for req in reqs2:
        req.request_id = f"burst_{req.request_id}"
        sched.add_request(req)
    out3 = sched.schedule()
    assert sched.sched_step_seq == 3
    assert ctrl.active_spec_blocks == 1
    assert out3.num_spec_tokens_to_schedule == 1
    for r in reqs1:
        assert len(out3.scheduled_spec_decode_tokens[r.request_id]) == 1

    # Complete step 2 (verified k=2 > active_k=1): MUST NOT reclaim yet!
    sched.update_from_output(out2, _dummy_output(out2))
    assert sched.processed_step_seq == 2
    for r in reqs1:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 3

    # Enqueue probe req (needs 3 blocks; only 1 free) and pipeline Step 4
    # while Step 3 is still in flight (Step 4 still sees un-shrunk rows).
    probe_req = create_requests(num_requests=1, num_tokens=8, max_tokens=20)[0]
    probe_req.request_id = "uaf_probe_req"
    sched.add_request(probe_req)
    out4 = sched.schedule()
    assert sched.sched_step_seq == 4
    assert probe_req.request_id not in out4.num_scheduled_tokens

    # Complete Step 3 (drain step, verified k=1 <= active_k=1) while Step 4 is
    # STILL in flight (sched_step_seq=4 > processed_step_seq=3):
    # Tail blocks MUST be fenced with fence_seq=4 and NOT yet in pool!
    free_before_reclaim = pool.get_num_free_blocks()
    sched.update_from_output(out3, _dummy_output(out3))
    assert sched.processed_step_seq == 3
    for r in reqs1:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 2
    assert len(sched.deferred_frees) == 1
    fence_seq, fenced_blks = sched.deferred_frees[0]
    assert fence_seq == 4
    assert len(fenced_blks) == 2
    assert pool.get_num_free_blocks() == free_before_reclaim

    # Complete Step 4 -> processed_step_seq == 4 drains fenced blocks cleanly!
    sched.update_from_output(out4, _dummy_output(out4))
    assert sched.processed_step_seq == 4
    assert len(sched.deferred_frees) == 0
    assert pool.get_num_free_blocks() >= free_before_reclaim + 2

    # Step 5: probe req is now safely admitted AND shrink map emitted!
    out5 = sched.schedule()
    assert probe_req.request_id in out5.num_scheduled_tokens
    shrink = out5.scheduled_cached_reqs.mamba_num_blocks_shrink
    assert shrink is not None
    for r in reqs1:
        assert shrink[r.request_id][1] == 2
    sched.update_from_output(out5, _dummy_output(out5))

    sched.finish_requests(list(sched.requests.keys()), RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == init_free


def test_sync_scheduler_real_draft_tokens_k0_non_monotonic_rejection() -> None:
    """Exercise real draft tokens, spec_token_ids trim, non-monotonic K(B),
    early-exit/rejection, k=0 reclaim with None verified lists, and recovery."""
    sched = _make_mamba_scheduler(
        schedule=[(1, 2, 1), (3, 4, 2), (5, 8, 0), (9, 16, 1)],
        num_blocks=64,
        k_max=2,
        max_num_seqs=16,
        block_size=16,
        async_scheduling=False,
    )
    ctrl = sched._mamba_dynamic_spec
    assert ctrl is not None
    pool = sched.kv_cache_manager.block_pool
    init_free = pool.get_num_free_blocks()
    _, mamba_mgr = ctrl.mamba_managers[0]

    reqs = create_requests(num_requests=6, num_tokens=8, max_tokens=20)
    # Phase 1: B=2 -> k=1 (prefill + propose 1 draft)
    for r in reqs[:2]:
        sched.add_request(r)
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 1
    sched.update_from_output(out, _dummy_output(out, none_when_no_drafts=True))
    _propose_drafts(sched, out, k_propose=1)

    # Phase 2: B=4 -> non-monotonic upshift k=2 (reqs[:2] run real drafts!)
    for r in reqs[2:4]:
        sched.add_request(r)
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 2
    assert len(out.scheduled_spec_decode_tokens[reqs[0].request_id]) == 1
    for r in reqs[:4]:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 3
    # Simulate rejection / early-exit (verified=1, accepted=0) on req 0
    sched.update_from_output(
        out,
        _dummy_output(
            out,
            verified_override={reqs[0].request_id: 1},
            accepted_override={reqs[0].request_id: 0},
        ),
    )
    _propose_drafts(sched, out, k_propose=2)
    assert len(reqs[0].spec_token_ids) == 2

    # Phase 3: B=6 -> drop to k=0! Real spec_token_ids MUST be trimmed 2 -> 0!
    for r in reqs[4:6]:
        sched.add_request(r)
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 0
    assert out.num_spec_tokens_to_schedule == 0
    assert out.scheduled_spec_decode_tokens == {}
    # Match real GPUModelRunner: returns (None, None) when no drafts scheduled
    sched.update_from_output(out, _dummy_output(out, none_when_no_drafts=True))

    # All 6 requests must hold strictly 1 Mamba block (all scratch reclaimed!)
    for r in reqs:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 1

    # Next step emits shrink map for reqs[:4]
    out_after_k0 = sched.schedule()
    shrink = out_after_k0.scheduled_cached_reqs.mamba_num_blocks_shrink
    assert shrink is not None
    for r in reqs[:4]:
        assert shrink[r.request_id][1] == 1
    sched.update_from_output(
        out_after_k0, _dummy_output(out_after_k0, none_when_no_drafts=True)
    )

    # Phase 4: finish 4 reqs (B=2 -> k=1) -> clean upshift recovery 1 -> 2
    sched.finish_requests(
        [r.request_id for r in reqs[2:]], RequestStatus.FINISHED_ABORTED
    )
    out_recover = sched.schedule()
    assert ctrl.active_spec_blocks == 1
    assert out_recover.num_spec_tokens_to_schedule == 1
    for r in reqs[:2]:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 2
    sched.update_from_output(
        out_recover, _dummy_output(out_recover, none_when_no_drafts=True)
    )

    sched.finish_requests(
        [r.request_id for r in reqs[:2]], RequestStatus.FINISHED_ABORTED
    )
    assert pool.get_num_free_blocks() == init_free


def test_scheduler_gating_replayssm_prefix_caching_pp_and_heterogeneous() -> None:
    """Verify ReplaySSM, prefix caching, PP>1 disable cleanly, and a non-spec
    Mamba group (max_speculative_blocks=0) does not disable spec decode."""
    sched_rs = _make_mamba_scheduler(
        schedule=[(1, 4, 2), (5, 16, 1)], use_replayssm=True
    )
    assert sched_rs._mamba_dynamic_spec is None

    sched_pc = _make_mamba_scheduler(
        schedule=[(1, 4, 2), (5, 16, 1)], enable_prefix_caching=True
    )
    assert sched_pc._mamba_dynamic_spec is None

    sched_pp = _make_mamba_scheduler(schedule=[(1, 4, 2), (5, 16, 1)])
    from vllm.v1.core.sched.mamba_dynamic_spec import MambaDynamicSpecController

    sched_pp.vllm_config.parallel_config.pipeline_parallel_size = 2
    assert (
        MambaDynamicSpecController.maybe_create(
            vllm_config=sched_pp.vllm_config,
            kv_cache_manager=sched_pp.kv_cache_manager,
            dynamic_sd_lookup=sched_pp.dynamic_sd_lookup,
            has_connector=False,
        )
        is None
    )

    # Heterogeneous model: group 1 has max_speculative_blocks=0, group 2 has 2
    sched_het = _make_mamba_scheduler(
        schedule=[(1, 2, 2), (3, 8, 1)],
        num_blocks=64,
        k_max=2,
        extra_non_spec_mamba_group=True,
    )
    ctrl = sched_het._mamba_dynamic_spec
    assert ctrl is not None
    assert [gid for gid, _ in ctrl.mamba_managers] == [2]

    reqs = create_requests(num_requests=4, num_tokens=8, max_tokens=20)
    for r in reqs[:2]:
        sched_het.add_request(r)
    out = sched_het.schedule()
    # Non-spec group 1 MUST NOT drag num_spec_tokens_to_schedule to 0!
    assert out.num_spec_tokens_to_schedule == 2
    sched_het.update_from_output(out, _dummy_output(out))

    # Burst to 4 reqs -> group 2 shrinks 3->2 while group 1 stays 1
    for r in reqs[2:]:
        sched_het.add_request(r)
    out = sched_het.schedule()
    assert out.num_spec_tokens_to_schedule == 1
    sched_het.update_from_output(out, _dummy_output(out))
    managers = sched_het.kv_cache_manager.coordinator.single_type_managers
    for r in reqs:
        assert len(managers[1].req_to_blocks[r.request_id]) == 1
        assert len(managers[2].req_to_blocks[r.request_id]) == 2


def test_scheduler_tight_pool_burst_upshift_guard_and_pool_conservation() -> None:
    """Verify tight-pool burst admits 8/8 and tight upshift guard prevents
    avoidable preemption when headroom is scarce."""
    # Pool of 26 blocks (25 usable):
    # 4 reqs @ k=2 -> 4 * 4 = 16 blocks; 8 reqs @ k=1 -> 8 * 3 = 24 <= 25.
    # Stock static k=2 needs 32 > 25 (starves 2 reqs: only 6/8 admitted).
    sched = _make_mamba_scheduler(
        schedule=[(1, 4, 2), (5, 8, 1)],
        num_blocks=26,
        k_max=2,
        max_num_seqs=8,
        block_size=16,
        async_scheduling=False,
    )
    pool = sched.kv_cache_manager.block_pool
    init_free = pool.get_num_free_blocks()
    mamba_mgr = next(
        m
        for m in sched.kv_cache_manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    )

    reqs = create_requests(num_requests=8, num_tokens=8, max_tokens=20)
    for r in reqs[:4]:
        sched.add_request(r)
    out = sched.schedule()
    assert len(sched.running) == 4
    assert out.num_spec_tokens_to_schedule == 2
    sched.update_from_output(out, _dummy_output(out))
    _propose_drafts(sched, out, k_propose=2)

    # Burst +4 reqs -> k drops 2->1 -> drain step reclaims Wave 1 tail blocks
    for r in reqs[4:]:
        sched.add_request(r)
    out = sched.schedule()
    assert out.num_spec_tokens_to_schedule == 1
    sched.update_from_output(out, _dummy_output(out))

    # Next step admits all 8/8 with zero starvation (stock admits only 6/8)!
    out = sched.schedule()
    assert len(sched.running) == 8
    assert len(sched.waiting) == 0
    for r in reqs:
        assert len(mamba_mgr.req_to_blocks[r.request_id]) == 2
    sched.update_from_output(out, _dummy_output(out))

    sched.finish_requests([r.request_id for r in reqs], RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == init_free


def test_upshift_headroom_clamp_and_deferred_waiting_exclusion() -> None:
    """Verify prepare_step() clamps k_target down when free_blocks < grow + headroom
    and excludes deferred_waiting requests from active batch demand."""
    # Pool of 12 blocks (11 usable):
    # 2 running reqs @ k=0 hold 2 * (1 attn + 1 mamba) = 4 blocks -> 7 free.
    # Upshift to k=2: grow_needed=4 + headroom=2 = 6 <= 7 (fits).
    # With 3 running reqs @ k=0 (6 blocks, 5 free):
    #   k=2: grow=6, headroom=3 -> 9 > 5 (clamped!)
    #   k=1: grow=3, headroom=3 -> 6 > 5 (clamped!)
    #   k=0: grow=0 -> stays 0 with ZERO preemption!
    sched = _make_mamba_scheduler(
        schedule=[(1, 3, 2), (4, 8, 0)],
        num_blocks=12,
        k_max=2,
        max_num_seqs=8,
        block_size=64,
        async_scheduling=False,
    )
    ctrl = sched._mamba_dynamic_spec
    assert ctrl is not None
    pool = sched.kv_cache_manager.block_pool
    init_free = pool.get_num_free_blocks()

    reqs = create_requests(num_requests=4, num_tokens=8, max_tokens=20)
    # Admit all 4 @ k=0 (4 * 2 = 8 blocks, 3 free)
    for r in reqs:
        sched.add_request(r)
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 0
    assert len(sched.running) == 4
    sched.update_from_output(out, _dummy_output(out, none_when_no_drafts=True))

    # Finish 1 req -> B=3 wants k=2, but 5 free < grow(3)+headroom(3)=6 ->
    # prepare_step() MUST clamp k_target down to 0 with 0 preemptions!
    sched.finish_requests([reqs[3].request_id], RequestStatus.FINISHED_ABORTED)
    preempt_before = sched._num_preempted_reqs
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 0
    assert out.num_spec_tokens_to_schedule == 0
    assert sched._num_preempted_reqs == preempt_before
    sched.update_from_output(out, _dummy_output(out, none_when_no_drafts=True))

    # Add 2 blocked waiting reqs in deferred_waiting: active_waiting must ignore
    # them so 2 running reqs (7 free >= grow(4)+headroom(2)=6) still upshift to k=2!
    sched.finish_requests([reqs[2].request_id], RequestStatus.FINISHED_ABORTED)
    blocked = create_requests(num_requests=2, num_tokens=8, max_tokens=20)
    for i, br in enumerate(blocked):
        br.request_id = f"deferred_{i}"
        sched.add_request(br)
        sched.deferred_waiting.add(br)
    out = sched.schedule()
    assert ctrl.active_spec_blocks == 2
    assert out.num_spec_tokens_to_schedule == 2
    sched.update_from_output(out, _dummy_output(out))

    sched.deferred_waiting.clear()
    sched.finish_requests(list(sched.requests.keys()), RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == init_free


def test_shrink_skipped_step_regrow_and_stale_output_safety() -> None:
    """Verify shrink -> genuine skipped step -> regrow computes pre-append row
    length cleanly, and stale speculative outputs never trigger reclaim."""
    sched = _make_mamba_scheduler(
        schedule=[(1, 2, 2), (3, 8, 1)],
        num_blocks=64,
        k_max=2,
        max_num_seqs=8,
        block_size=64,
        async_scheduling=True,
    )
    ctrl = sched._mamba_dynamic_spec
    assert ctrl is not None
    pool = sched.kv_cache_manager.block_pool
    init_free = pool.get_num_free_blocks()
    _, mamba_mgr = ctrl.mamba_managers[0]

    # Step 1: admit 2 reqs @ k=2
    reqs = create_requests(num_requests=2, num_tokens=8, max_tokens=20)
    for r in reqs:
        sched.add_request(r)
    out1 = sched.schedule()
    sched.update_from_output(out1, _dummy_output(out1))

    # Step 2: burst +1 req -> k drops 2->1 -> drain completes -> dirty_reqs populated
    extra = create_requests(num_requests=1, num_tokens=8, max_tokens=20)[0]
    extra.request_id = "burst_extra"
    sched.add_request(extra)
    out2 = sched.schedule()
    assert ctrl.active_spec_blocks == 1
    sched.update_from_output(out2, _dummy_output(out2))
    assert reqs[0].request_id in ctrl.dirty_reqs
    assert len(mamba_mgr.req_to_blocks[reqs[0].request_id]) == 2

    # Step 3 (GENUINE SKIPPED STEP): defer reqs[0] for 1 step so it is omitted
    # from scheduled_running_reqs while remaining in ctrl.dirty_reqs!
    # schedule() increments current_step at entry, so +2 skips Step 3 and runs Step 4.
    reqs[0].next_decode_eligible_step = sched.current_step + 2
    out_skip = sched.schedule()
    assert reqs[0].request_id not in out_skip.num_scheduled_tokens
    assert reqs[0].request_id in ctrl.dirty_reqs
    sched.update_from_output(out_skip, _dummy_output(out_skip))
    assert reqs[0].request_id in ctrl.dirty_reqs

    # Step 4 (REGROW AFTER SKIP): finish extra req so reqs[0] regrows 2 -> 3 in
    # the SAME step it finally runs after the skipped step!
    sched.finish_requests([extra.request_id], RequestStatus.FINISHED_ABORTED)
    out_regrow = sched.schedule()
    assert reqs[0].request_id in out_regrow.num_scheduled_tokens
    assert ctrl.active_spec_blocks == 2
    assert len(mamba_mgr.req_to_blocks[reqs[0].request_id]) == 3
    shrink = out_regrow.scheduled_cached_reqs.mamba_num_blocks_shrink
    assert shrink is not None
    # Pre-append length MUST be 2 (post_len 3 minus 1 newly appended block)!
    assert shrink[reqs[0].request_id][1] == 2
    assert reqs[0].request_id not in ctrl.dirty_reqs

    # Step 4 output arrives STALE (output_is_stale=True via num_stale_output_tokens)
    # after active_spec_blocks drops to 1: MUST NOT reclaim reqs[0]'s tail block!
    ctrl.active_spec_blocks = 1
    sched_toks = out_regrow.num_scheduled_tokens[reqs[0].request_id]
    reqs[0].num_stale_output_tokens = sched_toks
    reqs[0].drop_stale_output = False
    out_stale = _dummy_output(out_regrow, verified_override={reqs[0].request_id: 0})
    sched.update_from_output(out_regrow, out_stale)
    # Verify output_is_stale branch actually ran AND did NOT reclaim or mark dirty!
    assert reqs[0].num_stale_output_tokens == 0
    assert len(mamba_mgr.req_to_blocks[reqs[0].request_id]) == 3
    assert reqs[0].request_id not in ctrl.dirty_reqs
    assert len(sched.deferred_frees) == 0

    sched.finish_requests(list(sched.requests.keys()), RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == init_free


def test_ipc_serialization_mamba_num_blocks_shrink() -> None:
    """Verify non-None CachedRequestData.mamba_num_blocks_shrink (with int group
    IDs) round-trips cleanly through both shm_broadcast.MessageQueue (used for
    SchedulerOutput -> worker IPC) and vLLM MsgpackEncoder/MsgpackDecoder."""
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    shrink = {"req_0": {0: 2, 1: 1, 3: 1}, "req_1": {0: 1}}
    cached = CachedRequestData(
        req_ids=["req_0", "req_1"],
        new_token_ids=[],
        new_block_ids=[None, None],
        num_computed_tokens=[16, 16],
        num_output_tokens=[4, 4],
        mamba_num_blocks_shrink=shrink,
    )
    sched_out = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"req_0": 1, "req_1": 1},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    # 1. Real shm_broadcast.MessageQueue (SchedulerOutput -> worker IPC)
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        local_reader_ranks=[0],
        max_chunk_bytes=1024 * 1024,
        max_chunks=2,
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    try:
        writer.wait_until_ready()
        reader.wait_until_ready()
        writer.enqueue(sched_out)
        restored_out = reader.dequeue(timeout=5.0)
    finally:
        reader.shutdown()
        writer.shutdown()
    got_shm = restored_out.scheduled_cached_reqs.mamba_num_blocks_shrink
    assert got_shm == shrink
    assert got_shm is not None
    for req_map in got_shm.values():
        assert all(
            isinstance(k, int) and isinstance(v, int) for k, v in req_map.items()
        )

    # 2. vLLM MsgpackEncoder/MsgpackDecoder on CachedRequestData directly
    enc = MsgpackEncoder()
    dec = MsgpackDecoder(CachedRequestData)
    restored_cached = dec.decode(enc.encode(cached))
    got_msgpack = restored_cached.mamba_num_blocks_shrink
    assert got_msgpack == shrink
    assert got_msgpack is not None
    for req_map in got_msgpack.values():
        assert all(
            isinstance(k, int) and isinstance(v, int) for k, v in req_map.items()
        )
