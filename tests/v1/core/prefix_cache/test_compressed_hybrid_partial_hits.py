# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for compressed hybrid prefix caching, using logical KV layouts."""

from math import gcd
from unittest.mock import patch

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlockCopy,
    init_none_hash,
    maybe_convert_block_hash,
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
    KVCacheGroup,
    MLAAttentionSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def _mla(name: str, size: int, ratio: int) -> KVCacheGroup:
    return new_kv_cache_group(
        [name],
        MLAAttentionSpec(
            block_size=size,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.float32,
            tokens_per_state=ratio,
        ),
    )


def _swa(name: str, size: int, window: int) -> KVCacheGroup:
    return new_kv_cache_group(
        [name],
        AttentionSpec(
            block_size=size, num_kv_heads=1, head_size=16, dtype=torch.float32
        ),
        SlidingWindowManager.config(sliding_window=window),
    )


def _layout(
    *groups: KVCacheGroup, num_blocks: int = 16384, retention: int | None = 0
) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=list(groups),
        prefix_cache_retention_interval=retention,
    )


def make_ascend_dsv4_kv_config(*, num_blocks: int = 16384, base_block_size: int = 32):
    b = base_block_size
    return _layout(
        _mla("c4", 4 * b, 4),
        _mla("c128", 128 * b, 128),
        _swa("swa_0", b, 128),
        _swa("swa_1", b, 128),
        _swa("c4_state", b // 16, 8),
        _swa("c128_state", b // 8, 128),
        num_blocks=num_blocks,
    )


def make_cuda_dsv4_kv_config(num_blocks: int = 4096, *, c4_size: int = 64):
    return _layout(
        _mla("c4", c4_size, 4),
        _mla("c128", 256, 128),
        _swa("swa", 64, 128),
        _swa("c4_state", 4, 8),
        _swa("c128_state", 8, 128),
        num_blocks=num_blocks,
    )


def build_manager(
    cfg: KVCacheConfig, max_model_len: int = 16384, **kwargs
) -> KVCacheManager:
    return make_kv_cache_manager(
        cfg,
        max_model_len=max_model_len,
        hash_block_size=gcd(*(g.block_size for g in cfg.kv_cache_groups)),
        **kwargs,
    )


def _cold_prefill(manager: KVCacheManager, req: Request):
    blocks, hit, junction = manager.get_computed_blocks(req)
    assert (hit, junction) == (0, 0)
    assert manager.allocate_slots(req, req.num_tokens, hit, blocks) is not None
    req.num_computed_tokens = req.num_tokens


def _finish(manager: KVCacheManager, req: Request):
    manager.free(req)
    manager.new_step_starts()


def _warm(manager: KVCacheManager, tokens: list[int], h: int):
    req = make_request("owner", tokens, h, sha256)
    _cold_prefill(manager, req)
    _finish(manager, req)
    return req


def _resolve(cfg: KVCacheConfig, *, unit: int | None = None, connector: bool = False):
    config = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=True, prefix_match_unit=unit),
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector", kv_role="kv_both"
        )
        if connector
        else None,
    )
    s, h = resolve_kv_cache_block_sizes(cfg, config)
    return s, h, resolve_cache_hit_alignment_tokens(cfg, config, s, h)


@pytest.mark.parametrize(
    ("base", "expected"),
    [
        (32, (4096, 2, 128)),
        (64, (8192, 4, 128)),
        (128, (16384, 8, 128)),
    ],
)
def test_ascend_alignment(base, expected):
    assert _resolve(make_ascend_dsv4_kv_config(base_block_size=base)) == expected


def test_cuda_alignment():
    assert _resolve(make_cuda_dsv4_kv_config()) == (256, 4, 128)


def test_connector_forces_whole_block_recovery():
    cfg = make_ascend_dsv4_kv_config()
    s, h, a = _resolve(cfg, connector=True)
    assert (s, h, a) == (4096, 2, 4096)
    cfg.hash_block_size, cfg.cache_hit_alignment_tokens = h, a
    manager = build_manager(cfg)
    tokens = list(range(6742))
    _warm(manager, tokens, h)
    req = make_request("ext", tokens + [9000], h, sha256)
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 4096
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    assert not manager.take_kv_cache_block_copies()[0]


@pytest.mark.parametrize(("size", "ratio"), [(128, 2), (256, 1)])
def test_no_subblock_recovery(size, ratio):
    cfg = _layout(_mla("full", size, ratio), _swa("swa", 128, 128))
    assert _resolve(cfg) == (size, 128, size)
    assert not build_manager(cfg).coordinator.enable_partial_hash_hits


def test_swa_requires_whole_blocks(monkeypatch):
    # H=64, compressed alignment=128. Only SWA raises the result to 256.
    cfg = _layout(_mla("c4", 64, 4), _mla("c128", 4096, 128), _swa("swa", 256, 512))
    assert _resolve(cfg) == (4096, 64, 256)
    monkeypatch.setattr(SlidingWindowManager, "supports_fine_grained_hash_lookup", True)
    assert _resolve(cfg) == (4096, 64, 256)


def test_explicit_match_unit():
    with pytest.raises(
        ValueError, match="Invalid prefix_match_unit=2.*128 tokens.*Unset"
    ):
        _resolve(make_ascend_dsv4_kv_config(), unit=2)
    cfg = _layout(_mla("c128", 4096, 128), _swa("swa", 128, 256))
    assert _resolve(cfg, unit=128) == (4096, 128, 128)


@pytest.mark.parametrize(
    ("length", "resend", "extension"),
    [
        (6656, 6528, 6656),
        (6742, 6656, 6656),
        (8064, 7936, 8064),
        (8192, 8064, 8192),
        (8320, 8192, 8320),
    ],
)
def test_resend_and_extension(length, resend, extension):
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(length))
    _warm(manager, tokens, 2)
    same = make_request("same", tokens, 2, sha256)
    ext = make_request("ext", tokens + [9000], 2, sha256)
    assert manager.get_computed_blocks(same)[1] == resend
    assert manager.get_computed_blocks(ext)[1] == extension


def test_c128_uses_raw_hash_stride():
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(6742))
    owner = _warm(manager, tokens, 2)
    assert manager.has_cached_block(owner.block_hashes[6656 // 2 - 1], 1)
    assert not manager.has_cached_block(owner.block_hashes[6656 // 128 - 1], 1)
    # A single-token mismatch immediately before the alias must invalidate it.
    for shared, expected in [(6655, 4096), (6656, 6656)]:
        req = make_request("probe", tokens[:shared] + [9000] * 200, 2, sha256)
        assert manager.has_cached_block(req.block_hashes[6656 // 2 - 1], 1) == (
            shared == 6656
        )
        assert manager.get_computed_blocks(req)[1] == expected


@pytest.mark.parametrize(
    ("length", "shared", "interior", "hit"),
    [
        (4096, 600, 512, 0),
        (8192, 5200, 5120, 4096),
    ],
)
def test_only_registered_boundaries_are_reusable(length, shared, interior, hit):
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(length))
    owner = _warm(manager, tokens, 2)
    assert manager.has_cached_block(owner.block_hashes[(length - 128) // 2 - 1], 1)
    assert not manager.has_cached_block(owner.block_hashes[interior // 2 - 1], 1)
    sibling = make_request("sib", tokens[:shared] + [9000] * 300, 2, sha256)
    assert manager.get_computed_blocks(sibling)[1:] == (hit, interior)


def test_junction_and_prompt_tail_share_one_block():
    manager = build_manager(make_ascend_dsv4_kv_config())
    common = list(range(6742))
    _warm(manager, common + [10000] * 500, 2)
    branch = common + [20000] * 500
    req = make_request("branch", branch, 2, sha256)
    blocks, hit, junction = manager.get_computed_blocks(req)
    assert (hit, junction) == (4096, 6656)
    req.shared_prefix_boundary = junction
    assert manager.allocate_slots(req, len(branch) - hit, hit, blocks) is not None
    _finish(manager, req)

    sibling = make_request("sib", common + [30000] * 500, 2, sha256)
    follow = make_request("next", branch + [40000], 2, sha256)
    left, left_hit, _ = manager.get_computed_blocks(sibling)
    right, right_hit, _ = manager.get_computed_blocks(follow)
    assert (left_hit, right_hit) == (6656, 7168)
    assert left.blocks[1][-1] is right.blocks[1][-1]


def test_sparse_retention_keeps_fallback_after_learning_a_junction():
    manager = build_manager(make_ascend_dsv4_kv_config())
    common = list(range(6742))
    _warm(manager, common + [20001] * 3258, 2)
    req = make_request("learn", common + [20002] * 3258, 2, sha256)
    blocks, hit, junction = manager.get_computed_blocks(req)
    assert junction == 6656
    req.shared_prefix_boundary = junction
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    _finish(manager, req)
    early = make_request("early", common[:5000] + [20003] * 5000, 2, sha256)
    late = make_request("late", common + [20004] * 3258, 2, sha256)
    assert manager.get_computed_blocks(early)[1:] == (4096, 4992)
    assert manager.get_computed_blocks(late)[1] == 6656


@pytest.mark.parametrize(("length", "expected"), [(6788, 6656), (6789, 6784)])
def test_hash_lookahead_limits_recovery(length, expected):
    manager = build_manager(make_ascend_dsv4_kv_config(), num_hash_lookahead_tokens=5)
    tokens = list(range(length))
    owner = make_request("owner", tokens, 2, sha256, num_hash_lookahead_tokens=5)
    _cold_prefill(manager, owner)
    _finish(manager, owner)
    same = make_request("same", tokens, 2, sha256, num_hash_lookahead_tokens=5)
    assert manager.get_computed_blocks(same)[1] == expected
    # Keep the reusable prefix identical and alter only lookahead token 5.
    changed = tokens.copy()
    changed[expected + 4] = 9000
    sibling = make_request("sib", changed, 2, sha256, num_hash_lookahead_tokens=5)
    assert manager.get_computed_blocks(sibling)[1] < expected


@pytest.mark.parametrize(("c4_size", "copied_groups"), [(64, (1,)), (256, (0, 1))])
def test_cuda_cow_copies_each_partial_group(c4_size, copied_groups):
    manager = build_manager(make_cuda_dsv4_kv_config(c4_size=c4_size))
    tokens = list(range(6790))
    _warm(manager, tokens, 4)
    ext = make_request("ext", tokens + [9000] * 100, 4, sha256)
    blocks, hit, _ = manager.get_computed_blocks(ext)
    assert hit == 6784
    assert manager.allocate_slots(ext, ext.num_tokens - hit, hit, blocks) is not None
    dst = manager.get_blocks(ext.request_id).blocks
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == len(copied_groups)
    for group in copied_groups:
        src_id = blocks.blocks[group][-1].block_id
        dst_id = dst[group][hit // 256].block_id
        assert src_id != dst_id
        assert KVCacheBlockCopy(src_id, dst_id) in copies
    manager.block_pool.free_blocks(retained)
    manager.free(ext)


def test_concurrent_branches_have_distinct_cow_targets():
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(6742))
    owner = _warm(manager, tokens, 2)
    source = manager.get_cached_block_id(owner.block_hashes[6656 // 2 - 1], 1)
    assert source is not None
    targets = set()
    for i in range(3):
        req = make_request(str(i), tokens + [9000 + i] * 400, 2, sha256)
        blocks, hit, _ = manager.get_computed_blocks(req)
        assert hit == 6656
        assert (
            manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
        )
        dst = manager.get_blocks(req.request_id).blocks[1][1].block_id
        copies, retained = manager.take_kv_cache_block_copies()
        assert copies == [KVCacheBlockCopy(source, dst)]
        targets.add(dst)
        manager.block_pool.free_blocks(retained)
    assert source not in targets and len(targets) == 3
    manager.new_step_starts()
    probe = make_request("probe", tokens + [10000], 2, sha256)
    blocks, hit, _ = manager.get_computed_blocks(probe)
    assert hit == 6656 and blocks.blocks[1][-1].block_id == source


def test_same_step_defers_then_retries_the_same_request():
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(6742))
    owner = make_request("owner", tokens, 2, sha256)
    _cold_prefill(manager, owner)
    sibling = make_request("sib", tokens + [9000, 9001], 2, sha256)
    blocks, hit, _ = manager.get_computed_blocks(sibling)
    assert hit == 6656
    remaining = sibling.num_tokens - hit
    assert manager.allocate_slots(sibling, remaining, hit, blocks) is None
    assert not manager.take_kv_cache_block_copies()[0]
    manager.new_step_starts()
    blocks, hit, _ = manager.get_computed_blocks(sibling)
    assert hit == 6656
    assert manager.allocate_slots(sibling, remaining, hit, blocks) is not None
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 1
    manager.block_pool.free_blocks(retained)


def test_rollback_removes_both_uncomputed_aliases():
    manager = build_manager(make_ascend_dsv4_kv_config())
    req = make_request("pending", list(range(6656)), 2, sha256)
    assert manager.allocate_slots(req, req.num_tokens) is not None
    keys = [req.block_hashes[t // 2 - 1] for t in (6528, 6656)]
    block_id = manager.get_blocks(req.request_id).blocks[1][1].block_id
    assert all(manager.get_cached_block_id(k, 1) == block_id for k in keys)
    manager.evict_uncomputed_blocks(req.request_id, 0)
    assert all(not manager.has_cached_block(k, 1) for k in keys)
    assert not manager.get_block_hash_info(block_id).secondary_hashes
    manager.free(req)


def test_chunked_prefill_crosses_a_full_block():
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(9500))
    req = make_request("chunked", tokens, 2, sha256)
    assert manager.allocate_slots(req, 8191) is not None
    req.num_computed_tokens = 8191
    manager.new_step_starts()
    assert not manager.has_cached_block(req.block_hashes[8192 // 2 - 1], 1)
    assert manager.allocate_slots(req, len(tokens) - 8191) is not None
    _finish(manager, req)
    ext = make_request("ext", tokens + [10000], 2, sha256)
    assert manager.get_computed_blocks(ext)[1] == 9472


def test_decode_commits_only_at_next_alignment():
    manager = build_manager(make_cuda_dsv4_kv_config())
    tokens = list(range(4128))
    _warm(manager, tokens, 4)
    req = make_request("ext", tokens + [9000] * 350, 4, sha256)
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 4096
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    assert not manager.take_kv_cache_block_copies()[0]
    req.num_computed_tokens = req.num_tokens
    pool = manager.block_pool
    for end, frontier, expected_calls in [(4479, 4352, 0), (4480, 4480, 1)]:
        manager.new_step_starts()
        req.append_output_token_ids(end)
        with patch.object(
            pool, "cache_full_blocks", wraps=pool.cache_full_blocks
        ) as cache:
            assert manager.allocate_slots(req, 1) is not None
        req.num_computed_tokens += 1
        groups = [call.kwargs["kv_cache_group_id"] for call in cache.call_args_list]
        for gid in (3, 4):
            assert groups.count(gid) == expected_calls
            group = manager.coordinator.single_type_managers[gid]
            assert group.num_cached_block[req.request_id] * group.block_size == frontier


def test_hash_equals_recovery_alignment():
    cfg = _layout(_mla("c128", 256, 128), _swa("swa", 128, 128))
    manager = build_manager(cfg)
    assert manager.coordinator.get_num_cacheable_tokens(385) == 384
    tokens = list(range(384))
    _warm(manager, tokens, 128)
    assert (
        manager.get_computed_blocks(make_request("same", tokens, 128, sha256))[1] == 256
    )
    ext = make_request("ext", tokens + [9000] * 100, 128, sha256)
    blocks, hit, _ = manager.get_computed_blocks(ext)
    assert hit == 384
    assert manager.allocate_slots(ext, 100, hit, blocks) is not None
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == 1
    manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize("promote", [False, True])
def test_full_report_uses_the_reused_alias(promote):
    manager = build_manager(make_ascend_dsv4_kv_config(), enable_kv_cache_events=True)
    tokens = list(range(6742))
    owner = make_request(
        "owner", tokens, 2, sha256, sampling_params=SamplingParams(max_tokens=1600)
    )
    _cold_prefill(manager, owner)
    source = manager.get_blocks(owner.request_id).blocks[1][1]
    if promote:
        # Advance manager state directly to the next full block.
        manager.new_step_starts()
        extra = [20000] * (8200 - len(tokens))
        owner.append_output_token_ids(extra)
        assert manager.allocate_slots(owner, len(extra)) is not None
        owner.num_computed_tokens = owner.num_tokens
        assert source.block_hash_num_tokens == 8192
    _finish(manager, owner)
    manager.block_pool.take_events()

    req = make_request("report", tokens + [30000] * 258, 2, sha256)
    req.kv_cache_report_mode = "full"
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert hit == 6656 and blocks.blocks[1][-1] is source
    events = manager.block_pool.take_events()
    full, tail = [e for e in events if isinstance(e, BlockStored) and e.group_idx == 1]
    assert full.block_size == 4096
    assert tail.block_size == 2 and tail.token_ids == req.all_token_ids[6654:6656]
    assert tail.block_hashes == [maybe_convert_block_hash(req.block_hashes[3327])]
    assert tail.parent_block_hash == maybe_convert_block_hash(req.block_hashes[3326])
    swa = [e for e in events if isinstance(e, BlockStored) and e.group_idx == 2]
    valid = sum(not b.is_null for b in blocks.blocks[2])
    assert 0 < valid < len(blocks.blocks[2])
    assert sum(len(e.block_hashes) for e in swa) == valid
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    copies, retained = manager.take_kv_cache_block_copies()
    dst = manager.get_blocks(req.request_id).blocks[1][1]
    assert dst is not source and copies == [
        KVCacheBlockCopy(source.block_id, dst.block_id)
    ]
    manager.block_pool.free_blocks(retained)
    manager.free(req)
    assert manager.reset_prefix_cache()
    assert not manager.block_pool.cached_block_hash_to_block
    assert not manager.block_pool.cached_block_hashes_by_block


def test_interior_null_block_splits_cached_event_runs():
    manager = build_manager(make_ascend_dsv4_kv_config(), enable_kv_cache_events=True)
    pool = manager.block_pool
    req = make_request("interior", list(range(96)), 2, sha256)
    real_a, real_b = pool.get_new_blocks(2)
    pool.take_events()

    pool.emit_cached_block_events(
        request=req,
        num_cached_blocks=3,
        block_size=32,
        kv_cache_group_id=2,
        blocks=[real_a, pool.null_block, real_b],
    )
    events = [
        e for e in pool.take_events() if isinstance(e, BlockStored) and e.group_idx == 2
    ]
    assert len(events) == 2
    assert events[0].block_hashes == [maybe_convert_block_hash(req.block_hashes[15])]
    assert events[0].parent_block_hash is None
    assert events[1].block_hashes == [maybe_convert_block_hash(req.block_hashes[47])]
    assert events[1].parent_block_hash == maybe_convert_block_hash(req.block_hashes[31])
    pool.free_blocks([real_a, real_b])


def test_truncation_does_not_report_an_unregistered_alias():
    manager = build_manager(make_ascend_dsv4_kv_config(), enable_kv_cache_events=True)
    tokens = list(range(8192))
    owner = _warm(manager, tokens, 2)
    # Leave an SWA checkpoint at 6656 but remove its C128 alias.
    req = make_request("short", tokens[:6742], 2, sha256)
    blocks, hit, _ = manager.get_computed_blocks(req)
    assert manager.allocate_slots(req, req.num_tokens - hit, hit, blocks) is not None
    tail = manager.get_blocks(req.request_id).blocks[1][1]
    _finish(manager, req)
    pool = manager.block_pool
    pool.evict_blocks({tail.block_id})
    for end in (8064, 8192):
        block_id = manager.get_cached_block_id(owner.block_hashes[end // 2 - 1], 2)
        assert block_id is not None
        pool.evict_blocks({block_id})
    assert not manager.has_cached_block(owner.block_hashes[6656 // 2 - 1], 1)
    assert manager.has_cached_block(owner.block_hashes[8192 // 2 - 1], 1)
    pool.take_events()
    probe = make_request("probe", tokens + [9000], 2, sha256)
    probe.kv_cache_report_mode = "full"
    assert manager.get_computed_blocks(probe)[1] == 6656
    reports = [
        e for e in pool.take_events() if isinstance(e, BlockStored) and e.group_idx == 1
    ]
    assert [e.block_size for e in reports] == [4096]


def test_duplicate_alias_eviction_balances_events():
    manager = build_manager(make_ascend_dsv4_kv_config(), enable_kv_cache_events=True)
    tokens = list(range(6742))
    first = make_request("first", tokens, 2, sha256)
    # Prompt logprobs force a cold read while still populating the cache.
    second = make_request("second", tokens, 2, sha256, prompt_logprobs=1)
    _cold_prefill(manager, first)
    _cold_prefill(manager, second)
    a, b = [manager.get_blocks(r.request_id).blocks[1][1] for r in (first, second)]
    assert a is not b
    manager.free(first)
    _finish(manager, second)
    pool = manager.block_pool
    key = first.block_hashes[6656 // 2 - 1]

    def count(event_type):
        return sum(
            e.block_hashes.count(maybe_convert_block_hash(key))
            for e in pool.take_events()
            if isinstance(e, event_type) and e.group_idx == 1
        )

    stores = count(BlockStored)
    pool.evict_blocks({a.block_id})
    first_removal = count(BlockRemoved)
    probe = make_request("probe", tokens + [9000], 2, sha256)
    blocks, hit, _ = manager.get_computed_blocks(probe)
    assert hit == 6656 and blocks.blocks[1][-1] is b
    assert not manager.get_block_hash_info(a.block_id).secondary_hashes
    pool.evict_blocks({b.block_id})
    last_removal = count(BlockRemoved)
    assert not manager.has_cached_block(key, 1)
    assert (stores, first_removal, last_removal) == (2, 1, 1)


@pytest.mark.parametrize(
    ("pool_size", "max_len", "length", "extra", "expected"),
    [
        (7, 512, 484, 0, 256),
        (9, 640, 510, 5, 256),
        (8, 512, 484, 0, 384),
    ],
)
def test_partial_admission_reserves_cow(pool_size, max_len, length, extra, expected):
    cfg = _layout(_mla("c4", 128, 4), _mla("c128", 256, 128), num_blocks=pool_size)
    manager = build_manager(cfg, max_model_len=max_len)
    tokens = list(range(384))
    _warm(manager, tokens, 128)
    req = make_request("ext", tokens + [9000] * (length - 384), 128, sha256)
    blocks, hit, _ = manager.get_computed_blocks(req, num_extra_tokens=extra)
    assert hit == expected
    assert (
        manager.allocate_slots(
            req, length - hit, hit, blocks, num_lookahead_tokens=extra
        )
        is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    assert len(copies) == int(expected == 384)
    manager.block_pool.free_blocks(retained)
    manager.free(req)


def test_admission_rechecks_a_shorter_partial_hit():
    # 13 usable blocks fit cold prefill, but neither partial hit fits with CoW.
    cfg = _layout(
        *(_mla(f"c128_{i}", 256, 128) for i in range(4)),
        _swa("swa", 128, 128),
        num_blocks=14,
        retention=None,
    )
    manager = build_manager(cfg, max_model_len=512)
    tokens = list(range(384))
    owner = _warm(manager, tokens, 128)
    swa_id = manager.get_cached_block_id(owner.block_hashes[1], 4)
    assert swa_id is not None
    manager.block_pool.evict_blocks({swa_id})
    ext = make_request("ext", tokens + [9000] * 100, 128, sha256)
    for cap, expected in [(483, 384), (256, 128)]:
        assert (
            manager.coordinator.find_longest_cache_hit(
                ext.block_hashes, cap, ext.num_tokens
            )[1]
            == expected
        )
    blocks, hit, _ = manager.get_computed_blocks(ext)
    assert hit == 0
    assert manager.allocate_slots(ext, ext.num_tokens, hit, blocks) is not None


def test_cold_miss_short_circuits_without_losing_junction_learning():
    manager = build_manager(make_ascend_dsv4_kv_config())
    assert isinstance(manager.coordinator, HybridKVCacheCoordinator)
    assert manager.coordinator._can_short_circuit_miss is True

    # Pure cold miss on an empty cache stops after the first group's miss.
    cold = make_request("cold", list(range(6742)), 2, sha256)
    with (
        patch.object(
            FullAttentionManager,
            "find_longest_cache_hit",
            wraps=FullAttentionManager.find_longest_cache_hit,
        ) as full_spy,
        patch.object(
            SlidingWindowManager,
            "find_longest_cache_hit",
            wraps=SlidingWindowManager.find_longest_cache_hit,
        ) as swa_spy,
    ):
        _, hit, junction = manager.get_computed_blocks(cold)
        assert (hit, junction) == (0, 0)
        assert full_spy.call_count == 1
        assert swa_spy.call_count == 0

    # When an earlier group has a positive hit (e.g. C4=6656) and a later group
    # drops the hit to 0 (missing SWA checkpoint), junction learning survives.
    common = list(range(6742))
    _warm(manager, common + [10000] * 3258, 2)
    sibling = make_request("sib", common[:2000] + [20000] * 500, 2, sha256)
    _, hit, junction = manager.get_computed_blocks(sibling)
    assert (hit, junction) == (0, 1920)


def test_whole_block_hit_skips_partial_cow_capacity_check():
    manager = build_manager(make_cuda_dsv4_kv_config())
    tokens = list(range(4128))
    _warm(manager, tokens, 4)

    whole = make_request("whole", tokens[:4096] + [9000] * 20, 4, sha256)
    partial = make_request("partial", tokens + [9001] * 20, 4, sha256)
    with patch.object(
        manager,
        "_partial_hit_exceeds_pool_capacity",
        wraps=manager._partial_hit_exceeds_pool_capacity,
    ) as cap_spy:
        assert manager.get_computed_blocks(whole)[1] == 4096
        assert cap_spy.call_count == 0
        assert manager.get_computed_blocks(partial)[1] == 4096
        assert cap_spy.call_count == 0

    # A true sub-block hit (4224 % 256 == 128) still runs the capacity check.
    tokens_sub = [50000 + i for i in range(4250)]
    _warm(manager, tokens_sub, 4)
    sub_req = make_request("sub", tokens_sub + [9002] * 20, 4, sha256)
    with patch.object(
        manager,
        "_partial_hit_exceeds_pool_capacity",
        wraps=manager._partial_hit_exceeds_pool_capacity,
    ) as cap_spy:
        assert manager.get_computed_blocks(sub_req)[1] == 4224
        assert cap_spy.call_count == 1


def test_idle_partial_hit_retry_cap_guards():
    manager = build_manager(make_ascend_dsv4_kv_config())
    tokens = list(range(6742))
    owner = make_request("owner", tokens, 2, sha256)
    _cold_prefill(manager, owner)

    # Same-step unmaterialized source: never retry.
    sib = make_request("sib", tokens + [9000, 9001], 2, sha256)
    blocks, hit, _ = manager.get_computed_blocks(sib)
    assert hit == 6656
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, None) is None

    # After finishing on an idle pool: first retry -> 4096, second -> 0, then None.
    _finish(manager, owner)
    blocks, hit, _ = manager.get_computed_blocks(sib)
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, None) == 4096
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, 4096) == 0
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, 0) is None

    # Whole-block hit: not a partial hit -> None.
    whole_req = make_request("whole", tokens[:4096] + [9002] * 20, 2, sha256)
    w_blocks, w_hit, _ = manager.get_computed_blocks(whole_req)
    assert w_hit == 4096
    assert manager.get_idle_partial_hit_retry_cap(w_blocks, w_hit, None) is None

    # Non-idle pool (1 active block held): temporary contention -> None.
    held = manager.block_pool.get_new_blocks(1)
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, None) is None
    manager.block_pool.free_blocks(held)


def test_mamba_partial_hits_bypass_compressed_capacity_guards():
    from tests.v1.core.test_prefix_caching import _make_hybrid_kv_cache_config

    manager = make_kv_cache_manager(
        _make_hybrid_kv_cache_config(32, 32, ["full", "mamba"]),
        max_model_len=128,
        enable_caching=True,
        hash_block_size=4,
    )
    assert manager.enable_partial_hash_hits is True
    assert manager.enable_compressed_partial_hits is False

    # Mamba caches partial checkpoints at hash-aligned chunk boundaries.
    tokens = list(range(20))
    owner = make_request("mamba_owner", tokens, 4, sha256)
    for chunk in (16, 4):
        manager.new_step_starts()
        assert manager.allocate_slots(owner, chunk) is not None
        owner.num_computed_tokens += chunk
        _, retained_copies = manager.take_kv_cache_block_copies()
        manager.block_pool.free_blocks(retained_copies)
    _, retained_ckpts = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained_ckpts)
    _finish(manager, owner)
    assert manager.get_num_free_blocks() == manager.block_pool.num_gpu_blocks - 1

    ext = make_request("mamba_ext", tokens + [9000] * 8, 4, sha256)
    with patch.object(
        manager,
        "_partial_hit_exceeds_pool_capacity",
        wraps=manager._partial_hit_exceeds_pool_capacity,
    ) as cap_spy:
        blocks, hit, _ = manager.get_computed_blocks(ext, num_extra_tokens=4)
        assert hit == 16
        assert cap_spy.call_count == 0
    assert manager.get_idle_partial_hit_retry_cap(blocks, hit, None) is None
