# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for decoupling hash, recovery, and physical block granularity on
non-Mamba compressed hybrid KV caches (e.g. DeepSeek-V4 C4/C128 + SWA)."""

from math import gcd, lcm

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlockCopy,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MLAAttentionSpec,
)

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def make_ascend_dsv4_kv_config(
    *,
    num_blocks: int = 4096,
    base_block_size: int = 32,
    swa_window: int = 128,
) -> KVCacheConfig:
    """Exact 6-group Ascend DeepSeek-V4 layout:
    bs=32  -> (128, 4096, 32, 32, 2, 4),  S=4096, H=2, A=128
    bs=64  -> (256, 8192, 64, 64, 4, 8),  S=8192, H=4, A=128
    bs=128 -> (512, 16384, 128, 128, 8, 16), S=16384, H=8, A=128
    """
    scale = base_block_size // 32
    c4_bs = 128 * scale
    c128_bs = 4096 * scale
    swa_bs = 32 * scale
    c4_state_bs = 2 * scale
    c128_state_bs = 4 * scale
    groups = [
        new_kv_cache_group(
            ["c4_attn", "c4_idx"],
            MLAAttentionSpec(
                block_size=c4_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=4,
            ),
        ),
        new_kv_cache_group(
            ["c128_attn"],
            MLAAttentionSpec(
                block_size=c128_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=128,
            ),
        ),
        new_kv_cache_group(
            ["swa_0"],
            AttentionSpec(
                block_size=swa_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=swa_window),
        ),
        new_kv_cache_group(
            ["swa_1"],
            AttentionSpec(
                block_size=swa_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=swa_window),
        ),
        new_kv_cache_group(
            ["c4_state"],
            AttentionSpec(
                block_size=c4_state_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=8),
        ),
        new_kv_cache_group(
            ["c128_state"],
            AttentionSpec(
                block_size=c128_state_bs,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )


def make_cuda_dsv4_kv_config(num_blocks: int = 4096) -> KVCacheConfig:
    """Exact 5-group CUDA DeepSeek-V4 layout: (64, 256, 64, 4, 8), S=256, H=4, A=128."""
    groups = [
        new_kv_cache_group(
            ["c4_attn"],
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=4,
            ),
        ),
        new_kv_cache_group(
            ["c128_attn"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=128,
            ),
        ),
        new_kv_cache_group(
            ["swa"],
            AttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
        new_kv_cache_group(
            ["c4_state"],
            AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=8),
        ),
        new_kv_cache_group(
            ["c128_state"],
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )


def build_manager(kv_cfg: KVCacheConfig, max_model_len: int = 16384):
    sizes = [g.block_size for g in kv_cfg.kv_cache_groups]
    sched_bs = lcm(*sizes)
    hash_bs = gcd(*sizes)
    return make_kv_cache_manager(
        kv_cache_config=kv_cfg,
        max_model_len=max_model_len,
        enable_caching=True,
        scheduler_block_size=sched_bs,
        hash_block_size=hash_bs,
    )


@pytest.mark.parametrize(
    ("base_block_size", "expected"),
    [
        (32, (4096, 2, 128)),
        (64, (8192, 4, 128)),
        (128, (16384, 8, 128)),
    ],
)
def test_ascend_dsv4_alignment_resolution(
    base_block_size: int, expected: tuple[int, int, int]
):
    kv_cfg = make_ascend_dsv4_kv_config(base_block_size=base_block_size)
    vllm_cfg = VllmConfig(cache_config=CacheConfig(enable_prefix_caching=True))

    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    hit_align = resolve_cache_hit_alignment_tokens(kv_cfg, vllm_cfg, sched_bs, hash_bs)
    assert (sched_bs, hash_bs, hit_align) == expected

    # External KV connectors stay on scheduler_block_size for local isolation.
    vllm_cfg_conn = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=True),
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector", kv_role="kv_both"
        ),
    )
    conn_align = resolve_cache_hit_alignment_tokens(
        kv_cfg, vllm_cfg_conn, sched_bs, hash_bs
    )
    assert conn_align == sched_bs


def test_cuda_dsv4_alignment_resolution():
    kv_cfg = make_cuda_dsv4_kv_config()
    vllm_cfg = VllmConfig(cache_config=CacheConfig(enable_prefix_caching=True))
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    hit_align = resolve_cache_hit_alignment_tokens(kv_cfg, vllm_cfg, sched_bs, hash_bs)
    assert (sched_bs, hash_bs, hit_align) == (256, 4, 128)


def test_non_compressed_and_v41_layouts_stay_unchanged():
    # DeepSeek-V4.1 (C2 with logical block_size=128): A == S == 128 -> disabled.
    v41_cfg = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["c2"],
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                    tokens_per_state=2,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=128),
            ),
        ],
    )
    vllm_cfg = VllmConfig(cache_config=CacheConfig(enable_prefix_caching=True))
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(v41_cfg, vllm_cfg)
    assert (sched_bs, hash_bs) == (128, 128)
    assert (
        resolve_cache_hit_alignment_tokens(v41_cfg, vllm_cfg, sched_bs, hash_bs) == 128
    )
    mgr = build_manager(v41_cfg)
    assert not mgr.coordinator.enable_partial_hash_hits


def test_hash_stride_mismatch_prevents_false_kv_reuse():
    """Regression guard for H=2, A=128, B=4096 indexing:
    FullAttentionManager must index raw H-stride hashes at t // H - 1, never
    at t // A - 1 (which would alias token 64 to 4096 and token 104 to 6656)."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=8192)
    manager = build_manager(kv_cfg)
    assert isinstance(manager.coordinator, HybridKVCacheCoordinator)
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.coordinator._cache_hit_alignment_tokens == 128

    # Seed prompt of length 6742 -> caches C128 full@4096 and partial@6656.
    seed_tokens = list(range(1000, 1000 + 6742))
    seed = make_request("seed", seed_tokens, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(seed)
    assert nc == 0
    assert manager.allocate_slots(seed, len(seed_tokens), nc, cb) is not None
    seed.num_computed_tokens = len(seed_tokens)
    manager.free(seed)
    manager.new_step_starts()

    # Craft an adversarial request that matches ONLY the first 256 tokens
    # (covering false-index positions 64 and 104!) then diverges completely.
    divergent_tokens = seed_tokens[:256] + list(range(900000, 900000 + 6600))
    adv = make_request("adv", divergent_tokens, 2, sha256)
    c128_mgr = manager.coordinator.single_type_managers[1]
    assert isinstance(c128_mgr, FullAttentionManager)
    c128_blocks, c128_hit = FullAttentionManager.find_longest_cache_hit(
        block_hashes=adv.block_hashes,
        max_length=len(divergent_tokens) - 1,
        kv_cache_group_ids=[1],
        block_pool=manager.block_pool,
        block_size=4096,
        manager_config=kv_cfg.kv_cache_groups[1].manager_config,
        alignment_tokens=128,
    )
    assert c128_hit == 0
    assert c128_blocks == ([],)

    # Now verify a genuine extension sharing all 6742 tokens hits 6656 cleanly.
    ext_tokens = seed_tokens + list(range(50000, 50000 + 300))
    ext = make_request("ext", ext_tokens, 2, sha256)
    _, hit_len, _ = manager.get_computed_blocks(ext)
    assert hit_len == 6656


@pytest.mark.parametrize(
    ("prompt_len", "expected_resend", "expected_ext"),
    [
        (6528, 6400, 6528),
        (6656, 6528, 6656),
        (6784, 6656, 6784),
        (6742, 6656, 6656),
        (8064, 7936, 8064),
        (8192, 8064, 8192),
        (8320, 8192, 8320),
    ],
)
def test_exact_boundary_resend_and_extension_hits(
    prompt_len: int, expected_resend: int, expected_ext: int
):
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=8192)
    manager = build_manager(kv_cfg)
    tokens = list(range(100, 100 + prompt_len))

    owner = make_request("owner", tokens, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, prompt_len, nc, cb) is not None
    owner.num_computed_tokens = prompt_len
    manager.free(owner)
    manager.new_step_starts()

    # Exact resend leaves last token for logits.
    resend = make_request("resend", tokens, 2, sha256)
    _, hit_resend, _ = manager.get_computed_blocks(resend)
    assert hit_resend == expected_resend

    # Next-turn extension reuses the full aligned prompt boundary.
    for delta in (1, 127, 128, 129):
        ext = make_request(
            f"ext_{delta}",
            tokens + list(range(800000, 800000 + delta)),
            2,
            sha256,
        )
        _, hit_ext, _ = manager.get_computed_blocks(ext)
        assert hit_ext == expected_ext


def test_concurrent_branching_cow_isolation_and_multi_turn():
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)
    sys_prefix = list(range(1, 1 + 6742))

    # Warmup request caches 6656 on C128 block 1.
    warm = make_request("warm", sys_prefix, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(warm)
    assert manager.allocate_slots(warm, len(sys_prefix), nc, cb) is not None
    orig_c128_blk1 = manager.coordinator.single_type_managers[1].req_to_blocks["warm"][
        1
    ]
    manager.free(warm)
    manager.new_step_starts()

    # Three concurrent sessions branch from the same 6742 prefix.
    cow_dst_ids: set[int] = set()
    for idx in range(3):
        t1_tokens = sys_prefix + list(
            range(100000 + idx * 1000, 100000 + idx * 1000 + 400)
        )
        req = make_request(f"sess_{idx}", t1_tokens, 2, sha256)
        cb, nc, _ = manager.get_computed_blocks(req)
        assert nc == 6656
        assert cb.blocks[1][-1] is orig_c128_blk1
        alloc = manager.allocate_slots(req, len(t1_tokens) - nc, nc, cb)
        assert alloc is not None
        copies, retained = manager.take_kv_cache_block_copies()
        assert len(copies) == 1
        assert copies[0].src_block_id == orig_c128_blk1.block_id
        assert copies[0].dst_block_id != orig_c128_blk1.block_id
        cow_dst_ids.add(copies[0].dst_block_id)
        manager.block_pool.free_blocks(retained)

    assert len(cow_dst_ids) == 3

    # Original warmed block 1 must still serve 6656 cleanly on next step.
    manager.new_step_starts()
    probe = make_request("probe", sys_prefix + list(range(700000, 700200)), 2, sha256)
    cb_p, nc_p, _ = manager.get_computed_blocks(probe)
    assert nc_p == 6656
    assert cb_p.blocks[1][-1] is orig_c128_blk1


def test_shared_prefix_junction_caches_both_junction_and_tail_without_warmup():
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)
    sys_prefix = list(range(1, 1 + 6742))

    # Session 1 arrives cold (no warmup) with 6742 + 500 = 7242 tokens.
    s1_tokens = sys_prefix + list(range(200000, 200500))
    s1 = make_request("s1", s1_tokens, 2, sha256)
    cb1, nc1, spb1 = manager.get_computed_blocks(s1)
    assert (nc1, spb1) == (0, 0)
    assert manager.allocate_slots(s1, len(s1_tokens), nc1, cb1) is not None
    manager.free(s1)
    manager.new_step_starts()

    # Session 2 shares 6742 prefix with different suffix -> preserves 4096
    # fallback hit (zero regression vs baseline!) AND detects junction 6656.
    s2_tokens = sys_prefix + list(range(300000, 300500))
    s2 = make_request("s2", s2_tokens, 2, sha256)
    cb2, nc2, spb2 = manager.get_computed_blocks(s2)
    assert nc2 == 4096
    assert spb2 == 6656
    s2.shared_prefix_boundary = spb2
    assert manager.allocate_slots(s2, len(s2_tokens) - nc2, nc2, cb2) is not None
    manager.free(s2)
    manager.new_step_starts()

    # Session 3 immediately hits 6656 at the detected junction!
    s3_tokens = sys_prefix + list(range(400000, 400500))
    s3 = make_request("s3", s3_tokens, 2, sha256)
    _, nc3, _ = manager.get_computed_blocks(s3)
    assert nc3 == 6656

    # Session 2 Turn 2 STILL hits its own 7168 tail on the same physical block!
    s2_t2 = make_request("s2_t2", s2_tokens + list(range(500000, 500300)), 2, sha256)
    _, nc2_t2, _ = manager.get_computed_blocks(s2_t2)
    assert nc2_t2 == 7168


def test_promotion_same_step_deferral_preemption_and_eviction_cleanup():
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)
    prefix = list(range(1, 1 + 6742))

    # Step 1: req0 populates partial@6656 on block 1.
    req0 = make_request("req0", prefix, 2, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, len(prefix), nc0, cb0) is not None
    req0.num_computed_tokens = len(prefix)
    c128_blk1 = manager.coordinator.single_type_managers[1].req_to_blocks["req0"][1]

    # Same-step sibling hitting unmaterialized partial block must be deferred.
    sib = make_request("sib", prefix + [999999, 999998], 2, sha256)
    cb_s, nc_s, _ = manager.get_computed_blocks(sib)
    assert nc_s == 6656
    assert manager.allocate_slots(sib, 2, nc_s, cb_s) is None

    # Step 2: req0 decodes across 8192, promoting block 1 to full@8192 while
    # keeping partial@6656 reachable!
    manager.new_step_starts()
    extra = list(range(600000, 600000 + (8200 - len(prefix))))
    req0.append_output_token_ids(extra)
    assert manager.allocate_slots(req0, len(extra)) is not None
    req0.num_computed_tokens = 8200
    assert c128_blk1.block_hash_num_tokens == 8192
    manager.free(req0)
    manager.new_step_starts()

    # Sibling hitting 6656 STILL hits the promoted block 1 via CoW!
    sib2 = make_request("sib2", prefix + [888888, 888887], 2, sha256)
    cb_s2, nc_s2, _ = manager.get_computed_blocks(sib2)
    assert nc_s2 == 6656
    assert cb_s2.blocks[1][-1] is c128_blk1
    assert manager.allocate_slots(sib2, 2, nc_s2, cb_s2) is not None
    copies, retained = manager.take_kv_cache_block_copies()
    assert copies == [
        KVCacheBlockCopy(
            c128_blk1.block_id,
            manager.coordinator.single_type_managers[1]
            .req_to_blocks["sib2"][1]
            .block_id,
        )
    ]
    manager.block_pool.free_blocks(retained)
    manager.free(sib2)
    manager.new_step_starts()

    # Preempted request mid-step evicts uncomputed partial aliases cleanly.
    if hasattr(manager, "evict_uncomputed_blocks"):
        preempt = make_request("preempt", list(range(777000, 777000 + 6700)), 2, sha256)
        assert manager.allocate_slots(preempt, 6700) is not None
        preempt_blk1 = manager.coordinator.single_type_managers[1].req_to_blocks[
            "preempt"
        ][1]
        assert preempt_blk1.block_hash is not None
        manager.evict_uncomputed_blocks("preempt", 0)
        assert preempt_blk1.block_hash is None
        assert (
            preempt_blk1.block_id not in manager.block_pool.cached_block_hashes_by_block
        )
        manager.free(preempt)

    # Full prefix-cache reset leaves zero leaked aliases.
    assert manager.reset_prefix_cache()
    assert len(manager.block_pool.cached_block_hash_to_block) == 0
    assert len(manager.block_pool.cached_block_hashes_by_block) == 0


def test_cuda_dsv4_256_layout_128_subblock_hit_and_cow():
    kv_cfg = make_cuda_dsv4_kv_config(num_blocks=4096)
    manager = build_manager(kv_cfg)
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.coordinator._cache_hit_alignment_tokens == 128

    # 6784 = 256 * 26 + 128 -> previously truncated to 6656, now hits 6784!
    prefix = list(range(1, 1 + 6790))
    owner = make_request("owner", prefix, 4, sha256)
    cb, nc, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, len(prefix), nc, cb) is not None
    orig_c128_tail = manager.coordinator.single_type_managers[1].req_to_blocks["owner"][
        6784 // 256
    ]
    manager.free(owner)
    manager.new_step_starts()

    ext = make_request("ext", prefix + list(range(90000, 90100)), 4, sha256)
    cb2, nc2, _ = manager.get_computed_blocks(ext)
    assert nc2 == 6784
    assert cb2.blocks[1][-1] is orig_c128_tail
    assert (
        manager.allocate_slots(ext, len(ext.all_token_ids) - nc2, nc2, cb2) is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 1
    assert copies[0].src_block_id == orig_c128_tail.block_id
    manager.block_pool.free_blocks(retained)


def test_chunked_prefill_across_8192_boundary():
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)
    tokens = list(range(1, 1 + 9500))
    req = make_request("chunked", tokens, 2, sha256)

    # Chunk 1: [0, 8192) -> commits full blocks 0 and 1.
    assert manager.allocate_slots(req, 8192) is not None
    req.num_computed_tokens = 8192
    manager.new_step_starts()

    # Chunk 2: [8192, 9500) -> commits partial@9472 on block 2.
    assert manager.allocate_slots(req, 9500 - 8192) is not None
    req.num_computed_tokens = 9500
    manager.free(req)
    manager.new_step_starts()

    ext = make_request("ext", tokens + list(range(500000, 500200)), 2, sha256)
    _, hit_len, _ = manager.get_computed_blocks(ext)
    assert hit_len == 9472


def test_sparse_retention_preserves_4096_fallback_on_diverging_sibling():
    """Warm 6742 with retention_interval=0; a sibling sharing only 5000 tokens
    must still hit the 4096 scheduler-aligned fallback (never regress to 0)."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)
    prefix_6742 = list(range(1, 1 + 6742))

    warm = make_request("warm", prefix_6742, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(warm)
    assert manager.allocate_slots(warm, len(prefix_6742), nc, cb) is not None
    manager.free(warm)
    manager.new_step_starts()

    sibling = make_request(
        "sib_5000",
        prefix_6742[:5000] + list(range(900000, 900500)),
        2,
        sha256,
    )
    _, hit_len, spb = manager.get_computed_blocks(sibling)
    assert hit_len == 4096
    assert spb == 4992


def test_full_kv_event_reporting_on_compressed_partial_hit():
    """kv_cache_report_mode='full' must not IndexError on a 6656 partial hit
    when prompt_len=7000 only has 1 complete 4096-token block hash."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    sizes = [g.block_size for g in kv_cfg.kv_cache_groups]
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cfg,
        max_model_len=16384,
        enable_caching=True,
        enable_kv_cache_events=True,
        scheduler_block_size=lcm(*sizes),
        hash_block_size=gcd(*sizes),
    )

    prefix_6742 = list(range(1, 1 + 6742))
    warm = make_request("warm", prefix_6742, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(warm)
    assert manager.allocate_slots(warm, len(prefix_6742), nc, cb) is not None
    manager.free(warm)
    manager.new_step_starts()
    manager.block_pool.take_events()

    # Prompt len 7000 -> 1 full 4096 block + 1 partial tail at 6656.
    req = make_request(
        "full_report",
        prefix_6742 + list(range(500000, 500000 + (7000 - 6742))),
        2,
        sha256,
    )
    req.kv_cache_report_mode = "full"
    _, hit_len, _ = manager.get_computed_blocks(req)
    assert hit_len == 6656
    events = manager.block_pool.take_events()
    assert len(events) > 0
    c128_events = [e for e in events if getattr(e, "group_idx", None) == 1]
    # 1 full-block event (4096) + 1 partial-tail event (at 6656)
    assert len(c128_events) == 2


def test_cuda_dsv4_multi_group_256_cow():
    """Realistic CUDA DeepSeek-V4 layout where both C4 and C128 use block_size=256
    and A=128 triggers simultaneous CoW across multiple full-attention groups."""
    groups = [
        new_kv_cache_group(
            ["c4_attn", "c4_idx"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=4,
            ),
        ),
        new_kv_cache_group(
            ["c128_attn"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=128,
            ),
        ),
        new_kv_cache_group(
            ["swa"],
            AttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
        new_kv_cache_group(
            ["c4_state"],
            AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=8),
        ),
        new_kv_cache_group(
            ["c128_state"],
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    kv_cfg = KVCacheConfig(
        num_blocks=4096,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    manager = build_manager(kv_cfg)
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.coordinator._cache_hit_alignment_tokens == 128

    prefix = list(range(1, 1 + 6790))
    owner = make_request("owner", prefix, 4, sha256)
    cb, nc, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, len(prefix), nc, cb) is not None
    manager.free(owner)
    manager.new_step_starts()

    ext = make_request("ext", prefix + list(range(90000, 90100)), 4, sha256)
    cb2, nc2, _ = manager.get_computed_blocks(ext)
    assert nc2 == 6784
    assert (
        manager.allocate_slots(ext, len(ext.all_token_ids) - nc2, nc2, cb2) is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    # Both C4 (group 0) and C128 (group 1) perform CoW at 6784!
    assert len(copies) == 2
    manager.block_pool.free_blocks(retained)


def test_cuda_h800_real_layout_commit_alignment_and_decode_bookkeeping(
    monkeypatch: pytest.MonkeyPatch,
):
    """Real CUDA H800 DeepSeek-V4 5-group layout (64, 256, 64, 4, 8):
    - Compressed partial hits commit at alignment A=128 (not every token).
    - 4128 aligned guard hits 4096 with 0 CoW copies and <=1 decode cache call
      per small compressor group over 28 speculative decode steps.
    - 6850 warm extension hits 6784 with 1 CoW copy (c128 group only)."""
    groups = [
        new_kv_cache_group(
            ["c4_attn", "c4_idx"],
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=4,
            ),
        ),
        new_kv_cache_group(
            ["c128_attn"],
            MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
                tokens_per_state=128,
            ),
        ),
        new_kv_cache_group(
            ["swa"],
            AttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
        new_kv_cache_group(
            ["c4_state"],
            AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=8),
        ),
        new_kv_cache_group(
            ["c128_state"],
            AttentionSpec(
                block_size=8,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.float32,
            ),
            SlidingWindowManager.config(sliding_window=128),
        ),
    ]
    kv_cfg = KVCacheConfig(
        num_blocks=8192,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
    )
    manager = build_manager(kv_cfg)
    coord = manager.coordinator
    assert isinstance(coord, HybridKVCacheCoordinator)
    assert coord.enable_partial_hash_hits
    assert coord._cache_hit_alignment_tokens == 128
    assert coord._cache_commit_alignment == 128
    assert coord.get_num_cacheable_tokens(4388) == 4352
    assert all(m.compressed_partial_hits for m in coord.single_type_managers)

    # 1) 4128 aligned guard: seed 4128, extend +256 -> hits 4096 with 0 CoW.
    pref_4128 = list(range(10, 10 + 4128))
    seed_4128 = make_request("seed_4128", pref_4128, 4, sha256)
    cb, nc, _ = manager.get_computed_blocks(seed_4128)
    assert manager.allocate_slots(seed_4128, len(pref_4128), nc, cb) is not None
    manager.free(seed_4128)
    manager.new_step_starts()

    req_4128 = make_request(
        "req_4128", pref_4128 + list(range(200000, 200256)), 4, sha256
    )
    cb, nc, _ = manager.get_computed_blocks(req_4128)
    assert nc == 4096
    assert (
        manager.allocate_slots(req_4128, len(req_4128.all_token_ids) - nc, nc, cb)
        is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 0
    manager.block_pool.free_blocks(retained)
    req_4128.num_computed_tokens = len(req_4128.all_token_ids)

    # Track decode-phase cache_full_blocks invocations across 28 DSpark steps.
    calls_by_group: dict[int, int] = {}
    orig_cfb = manager.block_pool.cache_full_blocks

    def _counting_cfb(*args, **kwargs):
        gid = kwargs.get("kv_cache_group_id")
        if gid is None and len(args) >= 6:
            gid = args[5]
        calls_by_group[gid] = calls_by_group.get(gid, 0) + 1
        return orig_cfb(*args, **kwargs)

    monkeypatch.setattr(manager.block_pool, "cache_full_blocks", _counting_cfb)
    tok = 700000
    for step in range(28):
        n_gen = 5 if step % 2 == 0 else 4
        for _ in range(n_gen):
            req_4128.append_output_token_ids(tok)
            tok += 1
        assert manager.allocate_slots(req_4128, n_gen) is not None
        req_4128.num_computed_tokens += n_gen
    # With 128-token commit alignment, C4 (group 3) and C128 (group 4) should
    # only see <=2 calls across 126 decode tokens (not 28 / 15!).
    assert calls_by_group.get(3, 0) <= 2
    assert calls_by_group.get(4, 0) <= 2
    manager.free(req_4128)
    manager.new_step_starts()

    # 2) 6850 warm extension -> hits 6784 with exactly 1 CoW copy (c128 only).
    pref_6850 = list(range(50000, 50000 + 6850))
    seed_6850 = make_request("seed_6850", pref_6850, 4, sha256)
    cb, nc, _ = manager.get_computed_blocks(seed_6850)
    assert manager.allocate_slots(seed_6850, len(pref_6850), nc, cb) is not None
    manager.free(seed_6850)
    manager.new_step_starts()

    req_6850 = make_request(
        "req_6850", pref_6850 + list(range(300000, 300256)), 4, sha256
    )
    cb, nc, _ = manager.get_computed_blocks(req_6850)
    assert nc == 6784
    assert (
        manager.allocate_slots(req_6850, len(req_6850.all_token_ids) - nc, nc, cb)
        is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 1
    manager.block_pool.free_blocks(retained)
    manager.free(req_6850)


def test_compressed_hash_equals_alignment_mode():
    """When a compressed hybrid layout has H == A < B (e.g. H=128, A=128, B=256),
    it must use compressed_partial_hits (commit alignment A=128, preserving
    partial aliases for extension + resend) rather than Mamba 1-token commits."""
    kv_cfg = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["c128_attn"],
                MLAAttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                    tokens_per_state=128,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=128),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    manager = build_manager(kv_cfg)
    coord = manager.coordinator
    assert isinstance(coord, HybridKVCacheCoordinator)
    assert coord.enable_partial_hash_hits
    assert coord._cache_hit_alignment_tokens == 128
    assert coord._cache_commit_alignment == 128
    assert all(m.compressed_partial_hits for m in coord.single_type_managers)

    prompt = list(range(1, 1 + 384))
    owner = make_request("owner_ha", prompt, 128, sha256)
    cb, nc, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, len(prompt), nc, cb) is not None
    manager.free(owner)
    manager.new_step_starts()

    # Exact resend leaves last token for logits -> 256.
    resend = make_request("resend_ha", prompt, 128, sha256)
    _, hit_resend, _ = manager.get_computed_blocks(resend)
    assert hit_resend == 256

    # Extension reuses full 384-token aligned prompt boundary via CoW.
    ext = make_request("ext_ha", prompt + list(range(9000, 9100)), 128, sha256)
    cb_e, hit_ext, _ = manager.get_computed_blocks(ext)
    assert hit_ext == 384
    assert manager.allocate_slots(ext, 100, hit_ext, cb_e) is not None
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 1
    manager.block_pool.free_blocks(retained)
    manager.free(ext)


def test_swa_block_larger_than_compression_alignment_and_swa_fine_grained_guard(
    monkeypatch: pytest.MonkeyPatch,
):
    """When an SWA group's block size exceeds tokens_per_state, recovery
    alignment must include the SWA block size — even if SlidingWindowManager
    exposes supports_fine_grained_hash_lookup=True under a separate opt-in."""
    kv_cfg = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["c128_attn"],
                MLAAttentionSpec(
                    block_size=4096,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                    tokens_per_state=128,
                ),
            ),
            new_kv_cache_group(
                ["swa_256"],
                AttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=512),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    vllm_cfg = VllmConfig(cache_config=CacheConfig(enable_prefix_caching=True))
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg)
    assert (sched_bs, hash_bs) == (4096, 256)
    assert (
        resolve_cache_hit_alignment_tokens(kv_cfg, vllm_cfg, sched_bs, hash_bs) == 256
    )

    # Even if SWA advertises fine-grained lookup support at the class level,
    # compressed hybrid alignment must keep SWA whole-block aligned (256).
    monkeypatch.setattr(SlidingWindowManager, "supports_fine_grained_hash_lookup", True)
    assert (
        resolve_cache_hit_alignment_tokens(kv_cfg, vllm_cfg, sched_bs, hash_bs) == 256
    )


def test_no_partial_reuse_from_unregistered_interior_boundary():
    """Completing a whole compressed block must NOT expose arbitrary
    unregistered interior boundaries (only explicitly registered semantic
    boundaries such as resend, prompt-end, or shared-prefix junctions)."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    manager = build_manager(kv_cfg)

    # Complete an exact 4096-token block (registers full@4096 and resend@3968,
    # never unregistered interior 512).
    full_4096 = list(range(1, 1 + 4096))
    owner0 = make_request("owner_4096", full_4096, 2, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(owner0)
    assert manager.allocate_slots(owner0, len(full_4096), nc0, cb0) is not None
    manager.free(owner0)
    manager.new_step_starts()

    sib_600 = make_request(
        "sib_600", full_4096[:600] + list(range(800000, 800300)), 2, sha256
    )
    _, hit_600, spb_600 = manager.get_computed_blocks(sib_600)
    assert hit_600 == 0
    assert spb_600 == 512

    # Complete 8192 tokens -> sibling sharing 5200 hits whole block 4096,
    # NOT unregistered interior 5120.
    full_8192 = list(range(10000, 10000 + 8192))
    owner1 = make_request("owner_8192", full_8192, 2, sha256)
    cb1, nc1, _ = manager.get_computed_blocks(owner1)
    assert manager.allocate_slots(owner1, len(full_8192), nc1, cb1) is not None
    manager.free(owner1)
    manager.new_step_starts()

    sib_5200 = make_request(
        "sib_5200", full_8192[:5200] + list(range(900000, 900300)), 2, sha256
    )
    _, hit_5200, spb_5200 = manager.get_computed_blocks(sib_5200)
    assert hit_5200 == 4096
    assert spb_5200 == 5120


def test_promoted_block_shorter_alias_and_interior_null_kv_events():
    """Full KV event reporting must:
    1) Report the actual reused shorter alias boundary (6656) even after the
       physical block was promoted to a full 8192-token block.
    2) Skip leading and interior null blocks, splitting non-null blocks into
       separate contiguous BlockStored events with accurate parent hashes."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    sizes = [g.block_size for g in kv_cfg.kv_cache_groups]
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cfg,
        max_model_len=16384,
        enable_caching=True,
        enable_kv_cache_events=True,
        scheduler_block_size=lcm(*sizes),
        hash_block_size=gcd(*sizes),
    )

    # Warm 6742 -> partial@6656 on C128 block 1, then decode past 8192 to
    # promote block 1 to full@8192 while preserving the 6656 alias.
    prefix_6742 = list(range(1, 1 + 6742))
    owner = make_request("owner_prom", prefix_6742, 2, sha256)
    cb, nc, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, len(prefix_6742), nc, cb) is not None
    owner.num_computed_tokens = len(prefix_6742)
    manager.new_step_starts()

    extra = list(range(400000, 400000 + (8200 - len(prefix_6742))))
    owner.append_output_token_ids(extra)
    assert manager.allocate_slots(owner, len(extra)) is not None
    owner.num_computed_tokens = 8200
    manager.free(owner)
    manager.new_step_starts()
    manager.block_pool.take_events()

    # Reuse the shorter 6656 alias on the promoted 8192 block under full report.
    req = make_request(
        "reuse_prom",
        prefix_6742 + list(range(600000, 600300)),
        2,
        sha256,
    )
    req.kv_cache_report_mode = "full"
    computed, hit_len, _ = manager.get_computed_blocks(req)
    assert hit_len == 6656
    events = manager.block_pool.take_events()
    c128_events = [e for e in events if getattr(e, "group_idx", None) == 1]
    assert len(c128_events) == 2
    assert c128_events[0].block_size == 4096
    # Partial tail event matches cache_partial_block's hash-unit leaf contract
    # at the actual reused 6656 boundary (NOT promoted full block 8192).
    assert c128_events[1].block_size == 2
    assert c128_events[1].token_ids == req.all_token_ids[6654:6656]
    assert c128_events[1].parent_block_hash is not None

    # SWA group 2 has leading null blocks (only tail window is cached):
    # emitted events must skip null blocks (total emitted hashes < 6656 // 32).
    swa_events = [e for e in events if getattr(e, "group_idx", None) == 2]
    swa_blocks = computed.blocks[2]
    num_non_null_swa = sum(1 for b in swa_blocks if not b.is_null)
    assert num_non_null_swa < len(swa_blocks)
    assert sum(len(e.block_hashes) for e in swa_events) == num_non_null_swa

    # Direct interior-null run split test on BlockPool.emit_cached_block_events.
    pool = manager.block_pool
    null_b = pool.null_block
    real_b = pool.blocks[1]
    synthetic = [null_b, real_b, null_b, real_b, real_b]
    pool.emit_cached_block_events(
        req,
        num_cached_blocks=5,
        block_size=32,
        kv_cache_group_id=2,
        blocks=synthetic,
    )
    split_events = pool.take_events()
    assert len(split_events) == 2
    assert len(split_events[0].block_hashes) == 1
    assert split_events[0].parent_block_hash is not None
    assert len(split_events[1].block_hashes) == 2
    assert split_events[1].parent_block_hash is not None

    # Phantom BlockStored guard: if C128 has ONLY a full@8192 block (never
    # registered@6656) and SWA reconciliation truncates the combined hit to
    # 6656, full KV event reporting must NOT emit a phantom BlockStored@6656.
    assert manager.reset_prefix_cache()
    seq_8192 = list(range(200000, 200000 + 8192))
    r_full = make_request("full_8192", seq_8192, 2, sha256)
    cb_f, nc_f, _ = manager.get_computed_blocks(r_full)
    assert manager.allocate_slots(r_full, len(seq_8192), nc_f, cb_f) is not None
    manager.free(r_full)
    manager.new_step_starts()

    # Separately cache SWA window at 6656, then evict that request's C128
    # partial block so C128 block 1 has ONLY primary@8192 (not 6656).
    r_swa = make_request("swa_6742", seq_8192[:6742], 2, sha256)
    cb_sw, nc_sw, _ = manager.get_computed_blocks(r_swa)
    assert manager.allocate_slots(r_swa, 6742 - nc_sw, nc_sw, cb_sw) is not None
    swa_c128_blk1 = manager.coordinator.single_type_managers[1].req_to_blocks[
        "swa_6742"
    ][1]
    manager.free(r_swa)
    manager.new_step_starts()
    manager.block_pool.evict_blocks({swa_c128_blk1.block_id})
    manager.block_pool.take_events()

    r_trunc = make_request(
        "trunc_6656",
        seq_8192 + list(range(950000, 950200)),
        2,
        sha256,
    )
    # Remove SWA blocks above 6656 so SWA forces reconciliation to 6656 while
    # C128 still hits full@8192 (blocks=[blk0, blk1_8192]).
    for g_idx in (2, 3, 4, 5):
        mgr_g = manager.coordinator.single_type_managers[g_idx]
        evict_ids = {
            b.block_id
            for b in manager.block_pool.blocks
            if b.block_hash is not None
            and (b.block_hash_num_tokens or 0) > 6656
            and mgr_g.kv_cache_group_id
            == int.from_bytes(b.block_hash[-4:], "big", signed=False)
        }
        manager.block_pool.evict_blocks(evict_ids)
    manager.block_pool.take_events()

    r_trunc.kv_cache_report_mode = "full"
    _, hit_trunc, _ = manager.get_computed_blocks(r_trunc)
    assert hit_trunc == 6656
    trunc_events = manager.block_pool.take_events()
    c128_trunc_events = [e for e in trunc_events if getattr(e, "group_idx", None) == 1]
    # Only full block 0 (4096) is emitted; no phantom partial@6656 event!
    assert len(c128_trunc_events) == 1
    assert c128_trunc_events[0].block_size == 4096


def test_explicit_prefix_match_unit_validation_unchanged():
    """Explicit --prefix-match-unit that does not equal the resolved
    cache-hit alignment must still fail fast with ValueError."""
    kv_cfg = make_ascend_dsv4_kv_config()
    vllm_cfg_bad = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=True, prefix_match_unit=2)
    )
    with pytest.raises(ValueError, match="Invalid prefix_match_unit=2") as exc_info:
        resolve_kv_cache_block_sizes(kv_cfg, vllm_cfg_bad)
    msg = str(exc_info.value)
    assert "128 tokens" in msg
    assert "Unset prefix_match_unit" in msg
    assert "4096" not in msg.split("group block sizes")[0]

    # When explicit prefix_match_unit equals the resolved compressed alignment
    # (128) and divides every group block size, it is accepted cleanly.
    kv_cfg_ok = KVCacheConfig(
        num_blocks=2048,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["c128_attn"],
                MLAAttentionSpec(
                    block_size=4096,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                    tokens_per_state=128,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=256),
            ),
        ],
    )
    vllm_cfg_ok = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=True, prefix_match_unit=128)
    )
    sched_bs, hash_bs = resolve_kv_cache_block_sizes(kv_cfg_ok, vllm_cfg_ok)
    assert (sched_bs, hash_bs) == (4096, 128)
    assert (
        resolve_cache_hit_alignment_tokens(kv_cfg_ok, vllm_cfg_ok, sched_bs, hash_bs)
        == 128
    )


def test_mtp_lookahead_bounded_recovery_and_multi_swa_reconciliation():
    """With num_hash_lookahead_tokens=5 (DSpark K=5) on Ascend 6-group layout
    (H=2, A=128, B=4096) with multiple SWA groups, reconciliation must respect
    lookahead hash availability and never collapse hits to 0."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    sizes = [g.block_size for g in kv_cfg.kv_cache_groups]
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cfg,
        max_model_len=16384,
        enable_caching=True,
        scheduler_block_size=lcm(*sizes),
        hash_block_size=gcd(*sizes),
        num_hash_lookahead_tokens=5,
    )

    # Prompt of 6789 tokens with lookahead=5 -> last hashable token is 6784!
    prefix_6789 = list(range(1, 1 + 6789))
    warm = make_request("warm_la", prefix_6789, 2, sha256, num_hash_lookahead_tokens=5)
    cb, nc, _ = manager.get_computed_blocks(warm)
    assert nc == 0
    assert manager.allocate_slots(warm, len(prefix_6789), nc, cb) is not None
    manager.free(warm)
    manager.new_step_starts()

    # Exact resend has 6789 tokens (max hit = 6784 - 128 = 6656 or <= 6784).
    ext = make_request(
        "ext_la",
        prefix_6789 + list(range(500000, 500200)),
        2,
        sha256,
        num_hash_lookahead_tokens=5,
    )
    _, hit_ext, _ = manager.get_computed_blocks(ext)
    assert hit_ext == 6784


def test_duplicate_physical_copy_eviction_keeps_live_alias():
    """When two distinct physical blocks hold the same partial alias:
    1) Evicting one leaves the surviving physical block reachable cleanly.
    2) BlockRemoved is suppressed while another copy owns the hash, and
       emitted once the last physical copy is evicted."""
    kv_cfg = make_ascend_dsv4_kv_config(num_blocks=16384)
    sizes = [g.block_size for g in kv_cfg.kv_cache_groups]
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cfg,
        max_model_len=16384,
        enable_caching=True,
        enable_kv_cache_events=True,
        scheduler_block_size=lcm(*sizes),
        hash_block_size=gcd(*sizes),
    )
    prefix = list(range(1, 1 + 6742))

    # Two concurrent cold requests arrive in the same step and each caches
    # partial@6656 on its own distinct C128 block 1.
    r1 = make_request("dup1", prefix, 2, sha256)
    r2 = make_request("dup2", prefix, 2, sha256)
    cb1, nc1, _ = manager.get_computed_blocks(r1)
    assert manager.allocate_slots(r1, len(prefix), nc1, cb1) is not None
    blk1 = manager.coordinator.single_type_managers[1].req_to_blocks["dup1"][1]

    cb2, nc2, _ = manager.get_computed_blocks(r2)
    # r1's block is unmaterialized so r2 cannot reuse it in the same step;
    # allocate fresh blocks for r2.
    assert (
        manager.allocate_slots(r2, len(prefix), 0, manager.empty_kv_cache_blocks)
        is not None
    )
    blk2 = manager.coordinator.single_type_managers[1].req_to_blocks["dup2"][1]
    assert blk1 is not blk2

    manager.free(r1)
    manager.free(r2)
    manager.new_step_starts()
    manager.block_pool.take_events()

    # Evict blk1 only; blk2 still owns the 6656 hash -> ZERO BlockRemoved!
    manager.block_pool.evict_blocks({blk1.block_id})
    assert blk1.block_hash is None
    assert blk1.block_id not in manager.block_pool.cached_block_hashes_by_block
    ev_after_first = manager.block_pool.take_events()
    assert not [e for e in ev_after_first if getattr(e, "group_idx", None) == 1]

    probe = make_request("probe_dup", prefix + list(range(700000, 700100)), 2, sha256)
    cb_p, nc_p, _ = manager.get_computed_blocks(probe)
    assert nc_p == 6656
    assert cb_p.blocks[1][-1] is blk2

    # Evicting blk2 (the last copy!) must emit BlockRemoved for group 1.
    manager.block_pool.evict_blocks({blk2.block_id})
    ev_after_last = manager.block_pool.take_events()
    assert len([e for e in ev_after_last if getattr(e, "group_idx", None) == 1]) >= 1


def test_partial_hit_admission_livelock_falls_back_to_whole_block():
    """If a partial-hit CoW reservation makes an otherwise admissible request
    exceed total usable pool capacity, get_computed_blocks must retry at the
    whole scheduler-block boundary so an idle engine never livelocks."""

    def _make_tight_manager(num_blocks: int):
        kv_cfg = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["c4_attn"],
                    MLAAttentionSpec(
                        block_size=128,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float32,
                        tokens_per_state=4,
                    ),
                ),
                new_kv_cache_group(
                    ["c128_attn"],
                    MLAAttentionSpec(
                        block_size=256,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float32,
                        tokens_per_state=128,
                    ),
                ),
            ],
            prefix_cache_retention_interval=0,
        )
        return build_manager(kv_cfg, max_model_len=1024)

    # 1) Tight pool: num_blocks=7 (6 usable). 484 tokens needs 4+2=6 blocks
    # without CoW, but 7>6 with CoW on partial@384 -> must fall back to 256!
    mgr_tight = _make_tight_manager(num_blocks=7)
    seed_toks = list(range(1, 1 + 384))
    seed = make_request("seed_tight", seed_toks, 128, sha256)
    cb0, nc0, _ = mgr_tight.get_computed_blocks(seed)
    assert mgr_tight.allocate_slots(seed, len(seed_toks), nc0, cb0) is not None
    mgr_tight.free(seed)
    mgr_tight.new_step_starts()

    ext_toks = seed_toks + list(range(5000, 5100))  # 484 tokens
    ext = make_request("ext_tight", ext_toks, 128, sha256)
    cb1, nc1, _ = mgr_tight.get_computed_blocks(ext)
    assert nc1 == 256
    assert mgr_tight.allocate_slots(ext, len(ext_toks) - nc1, nc1, cb1) is not None
    copies, retained = mgr_tight.take_kv_cache_block_copies()
    assert len(copies) == 0
    mgr_tight.block_pool.free_blocks(retained)
    mgr_tight.free(ext)

    # 2) Spec-decode lookahead: num_blocks=9 (8 usable), 510 + 5 = 515 tokens
    # needs 5+3=8 blocks without CoW, 9>8 with CoW -> falls back to 256!
    mgr_spec = _make_tight_manager(num_blocks=9)
    seed2 = make_request("seed_spec", seed_toks, 128, sha256)
    cb2, nc2, _ = mgr_spec.get_computed_blocks(seed2)
    assert mgr_spec.allocate_slots(seed2, len(seed_toks), nc2, cb2) is not None
    mgr_spec.free(seed2)
    mgr_spec.new_step_starts()

    ext_spec_toks = seed_toks + list(range(6000, 6126))  # 510 tokens
    ext_spec = make_request("ext_spec", ext_spec_toks, 128, sha256)
    cb_sp, nc_sp, _ = mgr_spec.get_computed_blocks(ext_spec, num_extra_tokens=5)
    assert nc_sp == 256
    assert (
        mgr_spec.allocate_slots(
            ext_spec,
            len(ext_spec_toks) - nc_sp,
            nc_sp,
            cb_sp,
            num_lookahead_tokens=5,
        )
        is not None
    )
    mgr_spec.free(ext_spec)

    # 3) Normal pool (num_blocks=16): still uses partial@384 with CoW!
    mgr_ok = _make_tight_manager(num_blocks=16)
    seed3 = make_request("seed_ok", seed_toks, 128, sha256)
    cb3, nc3, _ = mgr_ok.get_computed_blocks(seed3)
    assert mgr_ok.allocate_slots(seed3, len(seed_toks), nc3, cb3) is not None
    mgr_ok.free(seed3)
    mgr_ok.new_step_starts()

    ext_ok = make_request("ext_ok", ext_toks, 128, sha256)
    cb_ok, nc_ok, _ = mgr_ok.get_computed_blocks(ext_ok)
    assert nc_ok == 384
    assert (
        mgr_ok.allocate_slots(ext_ok, len(ext_toks) - nc_ok, nc_ok, cb_ok) is not None
    )
    copies_ok, retained_ok = mgr_ok.take_kv_cache_block_copies()
    assert len(copies_ok) == 1
    mgr_ok.block_pool.free_blocks(retained_ok)
    mgr_ok.free(ext_ok)

    # 4) Retry-returns-shorter-partial-hit case: 3x MLA (B=256, TPS=128) +
    # 1x SWA (B=128, window=128), num_blocks=11 (10 usable). Seed 384, evict
    # SWA checkpoint at 256 so retry cap 256 reconciles down to partial@128
    # (still unaffordable with 3x CoW -> 13>10). Must step down to 0 and admit!
    kv_cfg_swa_retry = KVCacheConfig(
        num_blocks=11,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                [f"c128_{i}"],
                MLAAttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                    tokens_per_state=128,
                ),
            )
            for i in range(3)
        ]
        + [
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=128),
            )
        ],
        prefix_cache_retention_interval=None,
    )
    mgr_swa = build_manager(kv_cfg_swa_retry, max_model_len=1024)
    seed_swa = make_request("seed_swa_retry", seed_toks, 128, sha256)
    cb_s0, nc_s0, _ = mgr_swa.get_computed_blocks(seed_swa)
    assert mgr_swa.allocate_slots(seed_swa, len(seed_toks), nc_s0, cb_s0) is not None
    swa_blk_256 = mgr_swa.coordinator.single_type_managers[3].req_to_blocks[
        "seed_swa_retry"
    ][1]
    mgr_swa.free(seed_swa)
    mgr_swa.new_step_starts()

    # Evict SWA block covering [128, 256) so cap=256 reconciles down to 128.
    mgr_swa.block_pool.evict_blocks({swa_blk_256.block_id})

    ext_swa = make_request("ext_swa_retry", ext_toks, 128, sha256)
    assert (
        mgr_swa.coordinator.find_longest_cache_hit(
            ext_swa.block_hashes, 256, len(ext_toks)
        )[1]
        == 128
    )
    cb_s1, nc_s1, _ = mgr_swa.get_computed_blocks(ext_swa)
    assert nc_s1 == 0
    assert (
        mgr_swa.allocate_slots(ext_swa, len(ext_toks) - nc_s1, nc_s1, cb_s1) is not None
    )
    mgr_swa.free(ext_swa)
