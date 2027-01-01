# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.v1.core.test_scheduler import _model_output
from tests.v1.core.utils import create_requests, create_scheduler, new_kv_cache_group
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.request import Request, RequestStatus


def _make_mamba_manager(
    *,
    block_size: int = 16,
    num_gpu_blocks: int = 128,
    max_spec: int = 15,
    lazy: bool = True,
    prefix_caching: bool = True,
    num_prefill_checkpoint_blocks: int = 0,
):
    spec = MambaManager.layer_config(
        MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=prefix_caching,
        num_speculative_blocks=max_spec,
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
    )
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=prefix_caching,
        hash_block_size=block_size,
    )
    mgr = MambaManager(
        new_kv_cache_group(["mamba.0"], spec),
        block_pool=pool,
        enable_caching=prefix_caching,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    mgr.lazy_spec_blocks = lazy and prefix_caching and max_spec > 0
    return mgr, pool


def _make_hybrid_kcm(
    *,
    block_size: int = 16,
    num_blocks: int = 128,
    max_spec: int = 15,
    lazy: bool = True,
    max_model_len: int = 256,
):
    fa_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    mamba_spec = MambaSpec(
        block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)
    )
    kv_cfg = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attn.0"], FullAttentionManager.layer_config(fa_spec)),
            new_kv_cache_group(
                ["mamba.0"],
                MambaManager.layer_config(
                    mamba_spec,
                    enable_prefix_caching=True,
                    num_speculative_blocks=max_spec,
                ),
            ),
        ],
    )
    kcm = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=max_model_len,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
        enable_lazy_mamba_spec_blocks=lazy,
    )
    return kcm


def _make_request(
    req_id: str,
    prompt_len: int,
    block_size: int = 16,
    seed: int = 1,
    tokens: list[int] | None = None,
):
    init_none_hash(sha256)
    hasher = get_request_block_hasher(block_size, sha256)
    if tokens is None:
        tokens = [(seed * 1000 + i) % 997 + 1 for i in range(prompt_len)]
    return Request(
        request_id=req_id,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=64),
        pooling_params=None,
        block_hasher=hasher,
    )


def test_lazy_mamba_allocation_lifecycle_k_transitions():
    """Verify 0 (prefill) -> 7 -> 7 -> 15 -> 7 -> 0 -> 15 and zero leaks on free."""
    mgr, pool = _make_mamba_manager(block_size=16, num_gpu_blocks=128, max_spec=15)
    init_free = pool.get_num_free_blocks()
    req_id = "r0"

    # Multi-chunk prefill: chunk 1 (16 tok) and chunk 2 (32 tok) allocate 0 scratch.
    est = mgr.get_num_blocks_to_allocate(req_id, 16, (), 0, 0, 16, num_spec_tokens=0)
    assert est == 1
    out = mgr.allocate_new_blocks(req_id, 16, 16, num_spec_tokens=0)
    assert len(out) == 1
    assert mgr._req_spec_blocks[req_id] == 0

    est = mgr.get_num_blocks_to_allocate(req_id, 32, (), 16, 16, 32, num_spec_tokens=0)
    assert est == 1
    out = mgr.allocate_new_blocks(req_id, 32, 32, num_spec_tokens=0)
    assert len(out) == 1
    assert mgr._req_spec_blocks[req_id] == 0
    assert len(mgr.req_to_blocks[req_id]) == 2  # 0 scratch blocks during prefill

    # First decode at K=7 crossing boundary to block 3 (tok 40): 1 base + 7 scratch.
    est = mgr.get_num_blocks_to_allocate(req_id, 40, (), 32, 32, 40, num_spec_tokens=7)
    assert est == 8
    out = mgr.allocate_new_blocks(req_id, 40, 40, num_spec_tokens=7)
    assert len(out) == 8
    assert mgr._req_spec_blocks[req_id] == 7
    assert len(mgr.req_to_blocks[req_id]) == 3 + 7

    # Steady decode at K=7 inside same block (tok 45): 0 new blocks.
    est = mgr.get_num_blocks_to_allocate(req_id, 45, (), 37, 37, 45, num_spec_tokens=7)
    assert est == 0
    assert mgr.allocate_new_blocks(req_id, 45, 45, num_spec_tokens=7) == []
    assert mgr._req_spec_blocks[req_id] == 7

    # Upgrade 7 -> 15 inside same block (tok 47): adds exactly 8 scratch blocks.
    est = mgr.get_num_blocks_to_allocate(req_id, 47, (), 31, 31, 47, num_spec_tokens=15)
    assert est == 8
    out = mgr.allocate_new_blocks(req_id, 47, 47, num_spec_tokens=15)
    assert len(out) == 8
    assert mgr._req_spec_blocks[req_id] == 15
    assert len(mgr.req_to_blocks[req_id]) == 3 + 15

    # Downgrade 15 -> 7 and 15 -> 0 retain 15 (monotonic for previous-step rollback).
    for k_down in (7, 0, 15):
        est = mgr.get_num_blocks_to_allocate(
            req_id, 48, (), 40, 40, 48, num_spec_tokens=k_down
        )
        assert est == 0
        assert mgr.allocate_new_blocks(req_id, 48, 48, num_spec_tokens=k_down) == []
        assert mgr._req_spec_blocks[req_id] == 15

    # Boundary crossing at K=15 (tok 50 -> block 4): allocates exactly 1 new block.
    est = mgr.get_num_blocks_to_allocate(req_id, 50, (), 42, 42, 50, num_spec_tokens=7)
    assert est == 1
    out = mgr.allocate_new_blocks(req_id, 50, 50, num_spec_tokens=7)
    assert len(out) == 1
    assert len(mgr.req_to_blocks[req_id]) == 4 + 15

    # Free and request ID reuse must restore exact free pool count with zero leak.
    pool.free_blocks(mgr.pop_blocks_for_free(req_id))
    assert req_id not in mgr._req_spec_blocks
    assert pool.get_num_free_blocks() == init_free

    est = mgr.get_num_blocks_to_allocate(req_id, 16, (), 0, 0, 16, num_spec_tokens=0)
    assert est == 1


@pytest.mark.parametrize("block_size", [16, 624])
def test_lazy_mamba_reject_rollback_never_returns_negative_estimate(block_size):
    """After a draft boundary crossing is rejected, estimate must stay >= 0."""
    mgr, pool = _make_mamba_manager(
        block_size=block_size, num_gpu_blocks=64, max_spec=15
    )
    req_id = "reject-req"

    # Prefill to block_size - 2 (1 block, 0 scratch).
    mgr.allocate_new_blocks(req_id, block_size - 2, block_size - 2, num_spec_tokens=0)
    # Spec decode K=7 crosses boundary: block_size + 6 requires 2 base + 7 scratch.
    toks_cross = block_size + 6
    est = mgr.get_num_blocks_to_allocate(
        req_id,
        toks_cross,
        (),
        block_size - 2,
        block_size - 2,
        toks_cross,
        num_spec_tokens=7,
    )
    assert est == 8
    mgr.allocate_new_blocks(req_id, toks_cross, toks_cross, num_spec_tokens=7)
    assert len(mgr.req_to_blocks[req_id]) == 2 + 7

    # Drafts rejected -> next step schedules block_size - 1 (1 base + 7 < 9).
    toks_rolled_back = block_size - 1
    est_after_reject = mgr.get_num_blocks_to_allocate(
        req_id,
        toks_rolled_back,
        (),
        block_size - 2,
        block_size - 2,
        toks_rolled_back,
        num_spec_tokens=7,
    )
    assert est_after_reject == 0
    assert (
        mgr.allocate_new_blocks(
            req_id, toks_rolled_back, toks_rolled_back, num_spec_tokens=7
        )
        == []
    )

    # Upgrade 7 -> 15 while rolled back below the over-allocated boundary:
    # req_blocks already holds 9 entries; required is 1 + 15 = 16 -> 7 new blocks.
    est_up = mgr.get_num_blocks_to_allocate(
        req_id,
        toks_rolled_back,
        (),
        block_size - 2,
        block_size - 2,
        toks_rolled_back,
        num_spec_tokens=15,
    )
    assert est_up == 7
    out_up = mgr.allocate_new_blocks(
        req_id, toks_rolled_back, toks_rolled_back, num_spec_tokens=15
    )
    assert len(out_up) == 7
    assert len(mgr.req_to_blocks[req_id]) == 16
    assert mgr._req_spec_blocks[req_id] == 15

    pool.free_blocks(mgr.pop_blocks_for_free(req_id))
    assert pool.get_num_free_blocks() == 63  # excluding null block


def test_lazy_mamba_allocation_failure_preserves_bookkeeping():
    """Failed allocate_slots must not advance _req_spec_blocks."""
    kcm = _make_hybrid_kcm(block_size=16, num_blocks=12, max_spec=15, lazy=True)
    mamba_mgr = kcm.coordinator.single_type_managers[1]
    assert isinstance(mamba_mgr, MambaManager)
    assert mamba_mgr.lazy_spec_blocks is True

    req = _make_request("r-oom", prompt_len=16)
    blks = kcm.allocate_slots(req, 16, num_spec_tokens=0)
    assert blks is not None
    assert mamba_mgr._req_spec_blocks[req.request_id] == 0
    req.num_computed_tokens = 16

    # Requesting K=15 requires 15 Mamba blocks, exceeding the 12-block pool -> None.
    assert kcm.allocate_slots(req, 16, num_spec_tokens=15) is None
    assert mamba_mgr._req_spec_blocks[req.request_id] == 0

    # A smaller K=7 fits in the remaining pool and succeeds cleanly.
    blks_k7 = kcm.allocate_slots(req, 8, num_spec_tokens=7)
    assert blks_k7 is not None
    assert mamba_mgr._req_spec_blocks[req.request_id] == 7

    kcm.free(req)
    assert req.request_id not in mamba_mgr._req_spec_blocks


def test_lazy_mamba_conservative_admission_when_num_spec_tokens_none():
    """Queries with num_spec_tokens=None (admission/reservation) use max_k."""
    mgr, _ = _make_mamba_manager(block_size=16, num_gpu_blocks=64, max_spec=15)
    est_conservative = mgr.get_num_blocks_to_allocate(
        "r-adm", 16, (), 0, 0, 16, num_spec_tokens=None
    )
    assert est_conservative == 1 + 15


def test_lazy_mamba_disabled_for_replayssm_and_static_fallback():
    """ReplaySSM (max_spec=0) and static fallback (lazy=False) remain unchanged."""
    kcm_replay = _make_hybrid_kcm(block_size=16, num_blocks=64, max_spec=0, lazy=True)
    m_replay = kcm_replay.coordinator.single_type_managers[1]
    assert isinstance(m_replay, MambaManager)
    assert m_replay.lazy_spec_blocks is False

    kcm_static = _make_hybrid_kcm(block_size=16, num_blocks=64, max_spec=7, lazy=False)
    m_static = kcm_static.coordinator.single_type_managers[1]
    assert isinstance(m_static, MambaManager)
    assert m_static.lazy_spec_blocks is False

    req = _make_request("r-static", prompt_len=16)
    blks = kcm_static.allocate_slots(req, 16, num_spec_tokens=0)
    assert blks is not None
    assert len(m_static.req_to_blocks[req.request_id]) == 1 + 7


def test_lazy_mamba_disabled_when_block_size_smaller_than_spec_window():
    """B < 1 + max_spec falls back to static; B >= 1 + max_spec never hits NULL."""
    # B=8, max_spec=15 (8 < 16): must stay on upstream static path.
    kcm_small = _make_hybrid_kcm(block_size=8, num_blocks=64, max_spec=15, lazy=True)
    m_small = kcm_small.coordinator.single_type_managers[1]
    assert isinstance(m_small, MambaManager)
    assert m_small.lazy_spec_blocks is False
    r_small = _make_request("r-small-b", prompt_len=7, block_size=8)
    assert kcm_small.allocate_slots(r_small, 7, num_spec_tokens=0) is not None
    assert len(m_small.req_to_blocks[r_small.request_id]) == 1 + 15
    kcm_small.free(r_small)

    # Boundary B == 1 + max_spec (16 == 1 + 15): lazy enabled and decode can cross
    # at most 1 block, so reject rollback never exposes a NULL state slot.
    kcm_ok = _make_hybrid_kcm(block_size=16, num_blocks=64, max_spec=15, lazy=True)
    m_ok = kcm_ok.coordinator.single_type_managers[1]
    assert isinstance(m_ok, MambaManager)
    assert m_ok.lazy_spec_blocks is True

    req = _make_request("r-boundary-b", prompt_len=15, block_size=16)
    assert kcm_ok.allocate_slots(req, 15, num_spec_tokens=0) is not None
    assert len(m_ok.req_to_blocks[req.request_id]) == 1
    req.num_computed_tokens = 15
    # First decode K=15 crosses to block 1 (total 31 -> cdiv=2, 0 null gaps).
    assert kcm_ok.allocate_slots(req, 16, num_spec_tokens=15) is not None
    # All 15 drafts rejected -> computed=16; next step K=7 totals 24 (cdiv=2).
    req.num_computed_tokens = 16
    assert kcm_ok.allocate_slots(req, 8, num_spec_tokens=7) is not None
    blocks = m_ok.req_to_blocks[req.request_id]
    assert len(blocks) == 2 + 15
    assert all(not b.is_null and b.block_id > 0 for b in blocks)
    kcm_ok.free(req)


def test_scheduler_fixed_k_and_pad_spec_decode_keep_static_mamba():
    """Fixed-K schedulers (no Dynamic SD) keep static Mamba reservation and padding."""
    num_spec = 4
    scheduler = create_scheduler(
        num_speculative_tokens=num_spec,
        enable_prefix_caching=True,
        block_size=16,
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=num_spec,
        ),
    )
    mamba_mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    assert isinstance(mamba_mgr, MambaManager)
    assert mamba_mgr.lazy_spec_blocks is False

    r1, r2 = create_requests(
        num_requests=2, num_tokens=33, same_prompt=True, max_tokens=16
    )

    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens[r1.request_id] == 32
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 2 + num_spec
    _model_output(scheduler, out1, [[]])

    out1b = scheduler.schedule()
    assert out1b.num_scheduled_tokens[r1.request_id] == 1
    _model_output(scheduler, out1b, [[100]])
    scheduler.update_draft_token_ids(DraftTokenIds([r1.request_id], [[1, 2, 3, 4]]))

    # r2 hits 32/33 via APC and is padded to 1 + num_spec decode tokens.
    scheduler.add_request(r2)
    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens[r2.request_id] == 1 + num_spec
    assert out2.scheduled_spec_decode_tokens[r2.request_id] == [-1] * num_spec
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 3 + num_spec


def test_scheduler_dynamic_sd_and_async_mamba_lazy_allocation():
    """AsyncScheduler + Dynamic SD allocates 0 (chunked prefill) -> 3 -> 7."""
    scheduler = create_scheduler(
        async_scheduling=True,
        num_speculative_tokens=7,
        speculative_method="ngram_gpu",
        num_speculative_tokens_per_batch_size=[(1, 1, 7), (2, 16, 3)],
        enable_prefix_caching=True,
        block_size=16,
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=7,
        ),
    )
    mamba_mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    assert isinstance(mamba_mgr, MambaManager)
    assert mamba_mgr.lazy_spec_blocks is True

    r1, r2 = create_requests(num_requests=2, num_tokens=20, max_tokens=16)
    scheduler.add_request(r1)
    scheduler.add_request(r2)

    # Step 1 (aligned prefill chunk 1: 16/20 tokens): 0 Mamba spec blocks.
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens[r1.request_id] == 16
    assert out1.num_scheduled_tokens[r2.request_id] == 16
    assert out1.num_spec_tokens_to_schedule == 3
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 1
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 1

    # Step 2 (prefill chunk 2: remaining 4/20 tokens): still 0 Mamba spec blocks.
    out2 = scheduler.schedule()
    assert out2.num_scheduled_tokens[r1.request_id] == 4
    assert out2.num_scheduled_tokens[r2.request_id] == 4
    assert out2.num_spec_tokens_to_schedule == 3
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 2
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 2

    # Step 3 (first decode for both at bs=2 -> K=3): allocates 3 spec blocks each.
    out3 = scheduler.schedule()
    assert len(out3.scheduled_spec_decode_tokens[r1.request_id]) == 3
    assert len(out3.scheduled_spec_decode_tokens[r2.request_id]) == 3
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 2 + 3
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 2 + 3

    # Finish r2 so bs drops 2 -> 1 -> Dynamic SD upgrades K: 3 -> 7 on next step.
    scheduler.finish_requests(
        [r2.request_id], finished_status=RequestStatus.FINISHED_ABORTED
    )
    out4 = scheduler.schedule()
    assert out4.num_spec_tokens_to_schedule == 7
    out5 = scheduler.schedule()
    assert len(out5.scheduled_spec_decode_tokens[r1.request_id]) == 7
    # r1 has crossed 32 tokens (20 prompt + 4 + 4 + 8 = 36 -> cdiv=3) + 7 scratch.
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 3 + 7


def test_scheduler_kv_connector_disables_lazy_mamba_spec_blocks():
    """KV connectors keep static Mamba reservation even when Dynamic SD is set."""
    scheduler = create_scheduler(
        num_speculative_tokens=5,
        speculative_method="ngram_gpu",
        num_speculative_tokens_per_batch_size=[(1, 1, 5), (2, 16, 2)],
        enable_prefix_caching=True,
        block_size=16,
        use_kv_connector=True,
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=5,
        ),
    )
    mamba_mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    assert isinstance(mamba_mgr, MambaManager)
    assert scheduler.dynamic_sd_lookup is not None
    assert mamba_mgr.lazy_spec_blocks is False

    (r1,) = create_requests(num_requests=1, num_tokens=16, max_tokens=16)
    scheduler.add_request(r1)
    scheduler.schedule()
    assert len(mamba_mgr.req_to_blocks[r1.request_id]) == 1 + 5


def test_lazy_mamba_partial_hit_cow_and_scheduler_preempt_resume():
    """Verify real partial-hit CoW copies and Scheduler preempt/resume with lazy K."""
    # Part 1: Real partial-hit CoW (hash_block_size=16 < mamba block_size=32).
    mamba_bs = 32
    hash_bs = 16
    max_spec = 7
    fa_spec = AttentionSpec(
        block_size=hash_bs, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    mamba_spec = MambaSpec(
        block_size=mamba_bs, shapes=((1, 1),), dtypes=(torch.float32,)
    )
    kv_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attn.0"], FullAttentionManager.layer_config(fa_spec)),
            new_kv_cache_group(
                ["mamba.0"],
                MambaManager.layer_config(
                    mamba_spec,
                    enable_prefix_caching=True,
                    num_speculative_blocks=max_spec,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=hash_bs,
                ),
            ),
        ],
    )
    kcm = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=256,
        scheduler_block_size=mamba_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
        enable_lazy_mamba_spec_blocks=True,
    )
    mamba_mgr = kcm.coordinator.single_type_managers[1]
    assert isinstance(mamba_mgr, MambaManager)
    assert mamba_mgr.lazy_spec_blocks is True
    init_free = kcm.get_num_free_blocks()

    # r1 prefills 20 tokens (1 partial-tail cached boundary at 16 < mamba_bs=32).
    r1 = _make_request("r1", prompt_len=20, block_size=hash_bs, seed=7)
    assert kcm.allocate_slots(r1, 20, num_spec_tokens=0) is not None
    _, retained = kcm.take_mamba_prefill_checkpoints()
    kcm.free_blocks(retained)
    r1.num_computed_tokens = 20
    kcm.new_step_starts()

    # r2 shares first 16 tokens -> partial hit on r1's cached block -> real CoW copy!
    r2_tokens = list(r1.prompt_token_ids[:16]) + [900 + i for i in range(8)]
    r2 = _make_request("r2", prompt_len=24, block_size=hash_bs, tokens=r2_tokens)
    computed_blks, num_hit, _ = kcm.get_computed_blocks(r2)
    assert num_hit == hash_bs
    assert (
        kcm.allocate_slots(
            r2,
            24 - num_hit,
            num_new_computed_tokens=num_hit,
            new_computed_blocks=computed_blks,
            num_spec_tokens=0,
        )
        is not None
    )
    cow_copies, cow_retained = kcm.take_kv_cache_block_copies()
    assert len(cow_copies) == 1
    assert cow_copies[0].src_block_id != cow_copies[0].dst_block_id
    assert mamba_mgr.req_to_blocks[r2.request_id][0].block_id == (
        cow_copies[0].dst_block_id
    )
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 1
    kcm.free_blocks(cow_retained)
    _, retained2 = kcm.take_mamba_prefill_checkpoints()
    kcm.free_blocks(retained2)

    # r2 enters decode K=3 -> upgrades K=7 -> both free cleanly with zero leaks.
    r2.num_computed_tokens = 24
    assert kcm.allocate_slots(r2, 4, num_spec_tokens=3) is not None
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 1 + 3
    r2.num_computed_tokens = 28
    assert kcm.allocate_slots(r2, 8, num_spec_tokens=7) is not None
    assert len(mamba_mgr.req_to_blocks[r2.request_id]) == 2 + 7
    kcm.free(r1)
    kcm.free(r2)
    assert kcm.get_num_free_blocks() == init_free

    # Part 2: Real Scheduler preemption and resume of the same request under Dynamic SD.
    sched = create_scheduler(
        num_speculative_tokens=7,
        speculative_method="ngram_gpu",
        num_speculative_tokens_per_batch_size=[(1, 1, 7), (2, 16, 3)],
        enable_prefix_caching=True,
        block_size=16,
        num_blocks=11,  # 10 usable blocks (excl. null) to force preemption
        kv_cache_layer_config=MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((1, 1),), dtypes=(torch.float32,)),
            enable_prefix_caching=True,
            num_speculative_blocks=7,
        ),
    )
    sm = sched.kv_cache_manager.coordinator.single_type_managers[0]
    assert isinstance(sm, MambaManager)
    assert sm.lazy_spec_blocks is True

    # Two requests prefill 16 tokens (1 block each, 0 scratch).
    p1, p2 = create_requests(num_requests=2, num_tokens=16, max_tokens=16)
    sched.add_request(p1)
    sched.add_request(p2)
    o1 = sched.schedule()
    assert len(o1.num_scheduled_tokens) == 2
    _model_output(sched, o1, [[101], [102]])
    # Give p1 K=7 drafts (needs 1 base + 7 scratch = 8 blocks) and p2 K=3 drafts
    # (needs 1 base + 3 scratch = 4 blocks); total 12 > 10 forces p2 preemption!
    sched.update_draft_token_ids(
        DraftTokenIds([p1.request_id, p2.request_id], [[1] * 7, [2] * 3])
    )
    o2 = sched.schedule()
    assert p2.request_id in (o2.preempted_req_ids or set()) or p2 in sched.waiting
    assert p2.request_id not in sm._req_spec_blocks
    # Finish p1 so p2 resumes from waiting, re-prefills (0 scratch), and decodes.
    sched.finish_requests(
        [p1.request_id], finished_status=RequestStatus.FINISHED_ABORTED
    )
    # p2 now has 16 prompt + 1 output = 17 tokens -> 2 base blocks, 0 scratch.
    o3 = sched.schedule()
    assert p2.request_id in o3.num_scheduled_tokens
    assert len(sm.req_to_blocks[p2.request_id]) == 2
    assert sm._req_spec_blocks[p2.request_id] == 0
    _model_output(sched, o3, [[103]])
    sched.update_draft_token_ids(DraftTokenIds([p2.request_id], [[3] * 7]))
    o4 = sched.schedule()
    assert len(o4.scheduled_spec_decode_tokens[p2.request_id]) == 7
    assert len(sm.req_to_blocks[p2.request_id]) == 2 + 7
    sched.finish_requests(
        [p2.request_id], finished_status=RequestStatus.FINISHED_ABORTED
    )
    assert sched.kv_cache_manager.get_num_free_blocks() == 10


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA required")
def test_gpu_block_tables_zeroes_trailing_mamba_spec_columns():
    """Reused GPU block-table rows must zero trailing unallocated Mamba spec columns."""
    from vllm.v1.worker.gpu.block_table import BlockTables

    device = torch.device("cuda")
    max_spec = 15
    bt = BlockTables(
        block_sizes=[16, 624],
        max_num_reqs=4,
        max_num_batched_tokens=64,
        max_num_blocks_per_group=[32, 32],
        device=device,
        slot_mapping_enabled=[True, False],
        trailing_null_blocks=[0, max_spec],
    )

    # Seed reused input_block_tables row 0 with stale positive canary IDs (9999).
    canary = 9999
    bt.input_block_tables[0].fill_(canary)
    bt.input_block_tables[1].fill_(canary)

    # Populate request slot 0 with 4 FA blocks and 8 Mamba blocks (base + 7 scratch).
    bt.append_block_ids(0, ([11, 12, 13, 14], [21, 22, 23, 24, 25, 26, 27, 28]), True)
    bt.apply_staged_writes()

    idx_mapping = torch.tensor([0], dtype=torch.int32, device=device)
    out = bt.gather_block_tables(idx_mapping, num_reqs_padded=1)

    # Mamba group (group 1): columns 0..7 are real IDs; columns 8..22 (8 + 15 - 1)
    # MUST be zeroed (NULL_BLOCK_ID=0) with zero stale canary IDs.
    mamba_row = out[1][0].cpu().tolist()
    assert mamba_row[:8] == [21, 22, 23, 24, 25, 26, 27, 28]
    assert mamba_row[8 : 8 + max_spec] == [0] * max_spec

    # Full-attention group (group 0) has trailing_null_blocks=0: copies real blocks.
    fa_row = out[0][0].cpu().tolist()
    assert fa_row[:4] == [11, 12, 13, 14]
