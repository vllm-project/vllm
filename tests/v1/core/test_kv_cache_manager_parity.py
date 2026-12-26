# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lockstep differential tests for KV cache managers and scheduling."""

import copy
import random
from array import array
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from tests.v1.core.kv_cache_test_utils import (
    make_kv_cache_config,
    make_request,
    normalized_hash_info,
)
from tests.v1.core.utils import (
    create_scheduler,
    new_kv_cache_group,
    sliding_window_layer,
)
from vllm.distributed.kv_events import BlockRemoved
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.rust_kv_cache_manager import KVCacheManagerProtocol
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    MambaManager,
    RSWAManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


@contextmanager
def _operation_history(request: pytest.FixtureRequest):
    history: deque[str] = deque(maxlen=12)
    try:
        yield history
    except Exception:
        request.node.add_report_section("call", "Recent operations", "\n".join(history))
        raise


@dataclass
class _FuzzModelProfile:
    kv_cache_config: KVCacheConfig
    max_model_len: int
    scheduler_block_size: int
    hash_block_size: int
    max_in_flight_tokens: int | None = None
    enable_caching: bool = True
    num_hash_lookahead_tokens: int = 0
    dcp_world_size: int = 1
    watermark: float = 0.0
    enable_mamba_shared_prefix_checkpoint: bool = False
    is_cross_attn: bool = False


def _build_real_fuzz_profile(model_arch: str) -> _FuzzModelProfile:
    """Real vLLM model KV-cache architectures (scaled for dense eviction)."""

    def attn(bs: int, *, mla: bool = False) -> AttentionSpec:
        cls = MLAAttentionSpec if mla else AttentionSpec
        return cls(block_size=bs, num_kv_heads=1, head_size=16, dtype=torch.float32)

    def mamba(bs: int, **params: Any) -> KVCacheLayerConfig:
        return MambaManager.layer_config(
            MambaSpec(block_size=bs, shapes=((1, 1),), dtypes=(torch.float32,)),
            **params,
        )

    def cfg(
        num_blocks: int,
        *layers: Any,
        retention: int | None = None,
        zeroing: bool = False,
    ) -> KVCacheConfig:
        c = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group([f"l{i}"], layer) for i, layer in enumerate(layers)
            ],
        )
        if retention is not None:
            c.prefix_cache_retention_interval = retention
        if zeroing:
            c.needs_kv_cache_zeroing = True
        return c

    if model_arch == "llama3_full":
        return _FuzzModelProfile(
            make_kv_cache_config(16, 28),
            256,
            16,
            16,
            num_hash_lookahead_tokens=2,
            watermark=0.1,
        )
    if model_arch == "deepseek_v3_mla_dcp":
        return _FuzzModelProfile(
            cfg(32, attn(8, mla=True)), 256, 16, 16, dcp_world_size=2
        )
    if model_arch == "gemma3_full_swa":
        return _FuzzModelProfile(
            cfg(48, attn(16), sliding_window_layer(attn(16), 48), retention=32),
            256,
            16,
            16,
        )
    if model_arch == "gemma4_swa_extra_retained":
        return _FuzzModelProfile(
            cfg(
                48,
                attn(16),
                SlidingWindowManager.layer_config(
                    attn(16),
                    sliding_window=48,
                    extra_retained_tokens=16,
                    same_step_hits=True,
                ),
            ),
            256,
            16,
            16,
        )
    if model_arch == "qwen35_gdn_hybrid":
        return _FuzzModelProfile(
            cfg(
                72,
                attn(64),
                mamba(
                    64,
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=64,
                ),
                retention=0,
            ),
            320,
            64,
            16,
            enable_mamba_shared_prefix_checkpoint=True,
        )
    if model_arch == "kimi_k3_mla_kda_partial":
        return _FuzzModelProfile(
            cfg(
                72,
                attn(64, mla=True),
                mamba(
                    64,
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=64,
                ),
            ),
            320,
            64,
            16,
            enable_mamba_shared_prefix_checkpoint=True,
        )
    if model_arch == "nemotron_h_mamba2_hybrid":
        return _FuzzModelProfile(
            cfg(
                64,
                attn(32),
                mamba(
                    32,
                    enable_prefix_caching=True,
                    num_speculative_blocks=1,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=1,
                ),
                retention=0,
            ),
            256,
            32,
            16,
            enable_mamba_shared_prefix_checkpoint=True,
        )
    if model_arch == "qwen35_gdn_mtp":
        return _FuzzModelProfile(
            cfg(
                56,
                attn(16),
                mamba(16, enable_prefix_caching=True, num_speculative_blocks=2),
            ),
            256,
            16,
            16,
            num_hash_lookahead_tokens=1,
        )
    if model_arch == "kimi_k3_mla_kda_dcp":
        c = cfg(64, attn(8, mla=True), mamba(16, enable_prefix_caching=True))
        c.kv_cache_groups[1].dcp_sharded = False
        return _FuzzModelProfile(c, 256, 16, 16, dcp_world_size=2)
    if model_arch == "jamba_full_swa_mamba":
        return _FuzzModelProfile(
            cfg(
                72,
                attn(16),
                sliding_window_layer(attn(16), 48),
                mamba(16, enable_prefix_caching=True),
                zeroing=True,
            ),
            256,
            16,
            16,
        )
    if model_arch == "llama4_chunked_local":
        return _FuzzModelProfile(
            cfg(
                56,
                attn(16),
                ChunkedLocalAttentionManager.layer_config(
                    attn(16), attention_chunk_size=48
                ),
            ),
            256,
            16,
            16,
        )
    if model_arch == "openpangu_sink_full":
        return _FuzzModelProfile(
            cfg(36, SinkFullAttentionManager.layer_config(attn(16), sink_len=32)),
            256,
            16,
            16,
        )
    if model_arch == "unlimited_ocr_rswa":
        return _FuzzModelProfile(
            cfg(48, RSWAManager.layer_config(attn(16), rswa_window=48)), 256, 16, 16
        )
    if model_arch == "deepseek_v4_multi_bs":
        return _FuzzModelProfile(
            cfg(
                112,
                attn(64, mla=True),
                sliding_window_layer(attn(32, mla=True), 64),
                sliding_window_layer(attn(8, mla=True), 32),
                sliding_window_layer(attn(4, mla=True), 8),
            ),
            256,
            64,
            4,
        )
    if model_arch == "deepseek_v41_flash":
        return _FuzzModelProfile(
            cfg(
                64,
                attn(64, mla=True),
                SlidingWindowManager.layer_config(
                    attn(16, mla=True), sliding_window=64, bounded_replay=True
                ),
                CircularBufferManager.layer_config(attn(8)),
                SlidingWindowManager.layer_config(
                    attn(16, mla=True), sliding_window=16, rebuilt_by_replay=True
                ),
            ),
            256,
            64,
            64,
            max_in_flight_tokens=96,
        )
    if model_arch == "qwen3_dflash_draft":
        return _FuzzModelProfile(
            cfg(
                64,
                attn(16),
                DFlashSlidingWindowManager.layer_config(
                    attn(16),
                    sliding_window=64,
                    num_speculative_tokens=3,
                    max_in_flight_steps=2,
                    num_lookahead_tokens=3,
                ),
            ),
            256,
            16,
            16,
            max_in_flight_tokens=96,
        )
    if model_arch == "whisper_encoder_decoder":
        return _FuzzModelProfile(
            cfg(48, attn(16), CrossAttentionManager.layer_config(attn(16))),
            256,
            16,
            16,
            enable_caching=False,
            is_cross_attn=True,
        )
    if model_arch == "hybrid_full_sparse_swa":
        return _FuzzModelProfile(
            cfg(
                64,
                attn(64),
                SparseSlidingWindowManager.layer_config(
                    attn(16), sliding_window=64, extra_retained_tokens=16
                ),
                retention=0,
            ),
            320,
            64,
            16,
            max_in_flight_tokens=96,
        )
    raise ValueError(f"unknown model_arch: {model_arch}")


def _eviction_order(manager: KVCacheManagerProtocol):
    """Compare what each allocation would evict, including uncached slots."""
    count = manager.get_num_free_blocks()
    blocks = list(manager.iter_free_block_hashes(count + 1))
    assert len(blocks) == len({b.block_id for b in blocks}) == count
    return [
        (b.block_hash, tuple(sorted(b.secondary_hashes)), b.num_tokens) for b in blocks
    ]


def _assert_kv_blocks_equal(py_b: Any, rs_b: Any) -> None:
    assert (py_b is None) == (rs_b is None)
    if py_b is None:
        return
    assert rs_b.get_block_ids() == py_b.get_block_ids()
    assert rs_b.get_block_ids(allow_none=True) == py_b.get_block_ids(allow_none=True)
    rs_packed = rs_b.get_block_ids(packed=True)
    py_packed = py_b.get_block_ids(packed=True)
    assert all(isinstance(g, array) and g.typecode == "i" for g in rs_packed)
    assert rs_packed == py_packed
    assert rs_b.get_block_ids(allow_none=True, packed=True) == py_b.get_block_ids(
        allow_none=True, packed=True
    )
    assert (
        rs_b.get_unhashed_block_ids_all_groups()
        == py_b.get_unhashed_block_ids_all_groups()
    )
    assert (
        rs_b.get_num_hashed_blocks_per_group() == py_b.get_num_hashed_blocks_per_group()
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "model_arch",
    [
        "llama3_full",
        "deepseek_v3_mla_dcp",
        "gemma3_full_swa",
        "gemma4_swa_extra_retained",
        "qwen35_gdn_hybrid",
        "kimi_k3_mla_kda_partial",
        "nemotron_h_mamba2_hybrid",
        "qwen35_gdn_mtp",
        "kimi_k3_mla_kda_dcp",
        "jamba_full_swa_mamba",
        "llama4_chunked_local",
        "openpangu_sink_full",
        "unlimited_ocr_rswa",
        "deepseek_v4_multi_bs",
        "deepseek_v41_flash",
        "qwen3_dflash_draft",
        "whisper_encoder_decoder",
        "hybrid_full_sparse_swa",
    ],
)
@pytest.mark.parametrize("seed", range(5))
def test_rust_differential_fuzz_real_models(request, model_arch: str, seed: int):
    """Lockstep differential fuzzing of RustKVCacheManager vs KVCacheManager
    across real vLLM model architectures."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    profile = _build_real_fuzz_profile(model_arch)
    assert RustKVCacheManager.is_supported(profile.kv_cache_config)

    with _operation_history(request) as history:
        rng = random.Random(seed)
        py_metrics = KVCacheMetricsCollector(1.0)
        rs_metrics = KVCacheMetricsCollector(1.0)
        kwargs: dict[str, Any] = dict(
            kv_cache_config=copy.deepcopy(profile.kv_cache_config),
            max_model_len=profile.max_model_len,
            scheduler_block_size=profile.scheduler_block_size,
            hash_block_size=profile.hash_block_size,
            max_in_flight_tokens=profile.max_in_flight_tokens,
            enable_caching=profile.enable_caching,
            num_hash_lookahead_tokens=profile.num_hash_lookahead_tokens,
            collect_stats=True,
            enable_kv_cache_events=seed == 0 and profile.enable_caching,
            dcp_world_size=profile.dcp_world_size,
            watermark=profile.watermark,
            enable_mamba_shared_prefix_checkpoint=(
                profile.enable_mamba_shared_prefix_checkpoint
            ),
        )
        py = KVCacheManager(**kwargs, metrics_collector=py_metrics)
        rs = RustKVCacheManager(**copy.deepcopy(kwargs), metrics_collector=rs_metrics)

        assert rs.hash_block_size == py.hash_block_size
        assert rs.enable_partial_hash_hits == py.enable_partial_hash_hits
        assert rs.group_block_sizes == py.group_block_sizes
        assert rs.state_checkpoint_alignment == py.state_checkpoint_alignment
        assert rs.mamba_shared_prefix_checkpoint == py.mamba_shared_prefix_checkpoint

        roots = [
            [rng.randint(1, 50) for _ in range(rng.choice([12, 16, 24, 32, 48, 64]))]
            for _ in range(4)
        ]
        mids = [
            [rng.randint(51, 150) for _ in range(rng.choice([8, 16, 20, 32]))]
            for _ in range(4)
        ]
        lora_a = LoRARequest(lora_name="lora_a", lora_int_id=1, lora_path="/tmp/a")

        active: dict[str, tuple[Request, Request, bool, int]] = {}
        waiting: list[tuple[Request, Request, bool, int]] = []
        deferred: list[tuple[list[Any], list[Any], int]] = []
        pinned: list[tuple[list[int], int]] = []
        req_counter = 0
        step_num = 0
        next_tok = 10_000

        def check_state() -> None:
            assert _eviction_order(rs) == _eviction_order(py)
            assert rs.block_pool.get_num_uncached_free_blocks(
                8
            ) == py.block_pool.get_num_uncached_free_blocks(8)
            assert rs.usage == pytest.approx(py.usage, abs=1e-12)
            assert sorted(
                len(e.reuse_gaps_seconds) for e in rs_metrics.drain_events()
            ) == sorted(len(e.reuse_gaps_seconds) for e in py_metrics.drain_events())
            assert set(rs_metrics.block_metrics) == set(py_metrics.block_metrics)

        def evict_uncomputed(rid: str, cutoff: int) -> None:
            assert rs.take_events() == py.take_events()
            py.evict_uncomputed_blocks(rid, cutoff)
            rs.evict_uncomputed_blocks(rid, cutoff)
            # Python evicts a set per group. Only the order between groups is defined.
            expected, actual = py.take_events(), rs.take_events()
            assert Counter(actual) == Counter(expected)
            for a, b in zip(actual, expected):
                assert isinstance(a, BlockRemoved) and isinstance(b, BlockRemoved)
                assert a.group_idx == b.group_idx

        def drain_outputs() -> None:
            assert rs.take_events() == py.take_events()
            for rid in active:
                assert rs.get_block_ids(rid) == py.get_block_ids(rid)
            for bid in range(profile.kv_cache_config.num_blocks):
                assert (
                    rs.block_pool.blocks[bid].ref_cnt
                    == py.block_pool.blocks[bid].ref_cnt
                )
                assert normalized_hash_info(rs.get_block_hash_info(bid)) == (
                    normalized_hash_info(py.get_block_hash_info(bid))
                )
                assert rs.is_block_unmaterialized(bid) == py.is_block_unmaterialized(
                    bid
                )
            assert rs.take_new_block_ids() == py.take_new_block_ids()
            py_copies, py_cow_ret = py.take_kv_cache_block_copies()
            rs_copies, rs_cow_ret = rs.take_kv_cache_block_copies()
            assert rs_copies == py_copies
            assert [b.block_id for b in rs_cow_ret] == [b.block_id for b in py_cow_ret]
            if py_cow_ret:
                deferred.append((py_cow_ret, rs_cow_ret, step_num + rng.randint(1, 2)))

            py_ckpts, py_ckpt_ret = py.take_mamba_prefill_checkpoints()
            rs_ckpts, rs_ckpt_ret = rs.take_mamba_prefill_checkpoints()
            # Workers look up checkpoints by key. Retained blocks are freed in order.
            assert rs_ckpts == py_ckpts
            assert [b.block_id for b in rs_ckpt_ret] == [
                b.block_id for b in py_ckpt_ret
            ]
            if py_ckpt_ret:
                deferred.append(
                    (py_ckpt_ret, rs_ckpt_ret, step_num + rng.randint(1, 2))
                )

            assert (
                rs.take_boundary_state_offloads() == py.take_boundary_state_offloads()
            )
            assert rs.make_prefix_cache_stats() == py.make_prefix_cache_stats()

        def check_req(r_py: Request, r_rs: Request) -> None:
            rid = r_py.request_id
            assert rs.get_block_ids(rid) == py.get_block_ids(rid)
            _assert_kv_blocks_equal(py.get_blocks(rid), rs.get_blocks(rid))
            comp = r_py.num_computed_tokens
            assert rs.get_block_ids_for_computed_tokens(
                rid, comp
            ) == py.get_block_ids_for_computed_tokens(rid, comp)
            assert rs.estimate_cached_tokens(r_rs) == py.estimate_cached_tokens(r_py)
            assert rs.get_request_remaining_blocks(
                r_rs, 2
            ) == py.get_request_remaining_blocks(r_py, 2)

        def make_req_pair() -> tuple[Request, Request, bool, int]:
            nonlocal req_counter
            req_counter += 1
            rid = f"r{req_counter}"
            tokens = list(rng.choice(roots))
            if rng.random() < 0.75:
                tokens.extend(rng.choice(mids))
            tail_len = rng.randint(3, 56)
            if rng.random() < 0.4:
                tokens.extend(range(500, 500 + tail_len))
            else:
                tokens.extend(rng.randint(1000, 9000) for _ in range(tail_len))
            tokens = tokens[: profile.max_model_len - 40]
            lora = lora_a if rng.random() < 0.2 else None
            sess = "s1" if rng.random() < 0.2 else None
            mm_pos = (
                [PlaceholderRange(offset=2, length=6)]
                if len(tokens) > 20 and rng.random() < 0.15
                else None
            )
            mm_hashes = [rng.choice(["img0", "img1"])] if mm_pos is not None else None

            def mk() -> Request:
                return make_request(
                    rid,
                    list(tokens),
                    profile.hash_block_size,
                    sha256,
                    num_hash_lookahead_tokens=profile.num_hash_lookahead_tokens,
                    lora_request=lora,
                    session_id=sess,
                    mm_positions=mm_pos,
                    mm_hashes=mm_hashes,
                )

            r_py, r_rs = mk(), mk()
            if rng.random() < 0.1:
                r_py.prefix_cache_hit_limit = r_rs.prefix_cache_hit_limit = 0
            elif rng.random() < 0.15:
                lim = rng.randint(1, len(tokens))
                r_py.prefix_cache_hit_limit = r_rs.prefix_cache_hit_limit = lim
            enc = rng.choice([16, 32, 48]) if profile.is_cross_attn else 0
            return r_py, r_rs, False, enc

        def flush_deferred() -> None:
            nonlocal deferred, pinned
            still_def = []
            for py_blks, rs_blks, due in deferred:
                if step_num >= due:
                    py.free_blocks(py_blks)
                    rs.free_blocks(rs_blks)
                    if rng.random() < 0.3:
                        py.block_pool.deprioritize_blocks(py_blks)
                        rs.block_pool.deprioritize_blocks(rs_blks)
                    check_state()
                else:
                    still_def.append((py_blks, rs_blks, due))
            deferred = still_def
            still_pin = []
            for ids, due in pinned:
                if step_num >= due:
                    py.free_block_ids(ids)
                    rs.free_block_ids(ids)
                    check_state()
                else:
                    still_pin.append((ids, due))
            pinned = still_pin

        step_scheduled: set[str] = set()
        step_prev_computed: dict[str, int] = {}

        def end_step() -> None:
            drain_outputs()
            check_state()
            step_scheduled.clear()
            step_prev_computed.clear()

        def start_step() -> None:
            nonlocal step_num
            step_num += 1
            for r_py, r_rs, _, _ in active.values():
                r_py.num_in_flight_tokens = r_rs.num_in_flight_tokens = 0
            py.new_step_starts()
            rs.new_step_starts()
            flush_deferred()
            check_state()

        start_step()
        for op_idx in range(160):
            if op_idx > 0 and rng.random() < 0.35:
                end_step()
                start_step()

            schedulable_active = [rid for rid in active if rid not in step_scheduled]
            actions = ["admit"] * 4
            if schedulable_active:
                actions += ["step"] * 5
            if active:
                actions += ["finish"] * 3 + ["mid"] * 2
            if step_scheduled:
                actions += ["same_step_preempt"] * 2
            if not active or rng.random() < 0.2:
                actions.append("pool")
            action = rng.choice(actions)
            history.append(f"step={step_num} op={op_idx} {action}")

            if action == "admit":
                r_py, r_rs, _, enc = (
                    waiting.pop(0)
                    if waiting and rng.random() < 0.5
                    else make_req_pair()
                )
                history[-1] += f" {r_py.request_id} tokens={r_py.num_tokens}"
                py_nc = py.get_num_cached_tokens(r_py)
                assert rs.get_num_cached_tokens(r_rs) == py_nc
                assert rs.get_num_cached_tokens_per_group(
                    r_rs
                ) == py.get_num_cached_tokens_per_group(r_py)
                assert rs.extend_cached_prefix(r_rs, py_nc) == py.extend_cached_prefix(
                    r_py, py_nc
                )
                if r_py.block_hashes:
                    h = rng.choice(r_py.block_hashes)
                    gid = rng.randrange(py.num_kv_cache_groups)
                    assert rs.has_cached_block(h, gid) == py.has_cached_block(h, gid)
                assert rs.get_request_remaining_blocks(
                    r_rs
                ) == py.get_request_remaining_blocks(r_py)

                max_hit = (
                    rng.randint(0, r_py.num_tokens) if rng.random() < 0.25 else None
                )
                if rng.random() < 0.25:
                    py_b, py_hit, py_bnd, py_div = py.get_computed_blocks_for_connector(
                        r_py, max_hit
                    )
                    rs_b, rs_hit, rs_bnd, rs_div = rs.get_computed_blocks_for_connector(
                        r_rs, max_hit
                    )
                    assert (rs_hit, rs_bnd, rs_div) == (py_hit, py_bnd, py_div)
                    _assert_kv_blocks_equal(py_b, rs_b)
                    if py_div:
                        py_b, py_hit, py_bnd = py.get_computed_blocks(r_py, max_hit)
                        rs_b, rs_hit, rs_bnd = rs.get_computed_blocks(r_rs, max_hit)
                        assert (rs_hit, rs_bnd) == (py_hit, py_bnd)
                        _assert_kv_blocks_equal(py_b, rs_b)
                else:
                    py_b, py_hit, py_bnd = py.get_computed_blocks(r_py, max_hit)
                    rs_b, rs_hit, rs_bnd = rs.get_computed_blocks(r_rs, max_hit)
                    assert (rs_hit, rs_bnd) == (py_hit, py_bnd)
                    _assert_kv_blocks_equal(py_b, rs_b)

                py_defers = py.defers_hit(py_b)
                assert rs.defers_hit(rs_b) == py_defers
                if py_hit > 0 and rng.random() < 0.3:
                    cut = rng.choice(
                        list(range(0, py_hit + 1, profile.scheduler_block_size))
                    )
                    py_t = py.truncate_computed_blocks(py_b, cut)
                    rs_t = rs.truncate_computed_blocks(rs_b, cut)
                    _assert_kv_blocks_equal(py_t, rs_t)
                    if rng.random() < 0.5:
                        py_b, rs_b, py_hit, py_bnd = py_t, rs_t, cut, 0

                py.record_prefix_cache_stats(r_py, py_hit)
                rs.record_prefix_cache_stats(r_rs, py_hit)

                rem = r_py.num_tokens - py_hit
                ext = 0
                if (
                    not profile.is_cross_attn
                    and not py_defers
                    and rem > profile.scheduler_block_size
                    and rng.random() < 0.15
                ):
                    max_ext = (rem - 1) // profile.scheduler_block_size
                    ext = rng.randint(1, max_ext) * profile.scheduler_block_size
                rem_after = rem - ext
                if ext > 0 and rng.random() < 0.25:
                    num_new, delay_cache = 0, True
                else:
                    num_new = (
                        rng.randint(1, rem_after)
                        if rem_after > 1 and rng.random() < 0.55
                        else rem_after
                    )
                    delay_cache = (ext > 0 and rng.random() < 0.5) or (
                        rng.random() < 0.1
                    )
                lookahead = (
                    rng.randint(1, 3)
                    if num_new == rem_after and rng.random() < 0.2
                    else 0
                )
                full_fit = rng.random() < 0.3
                reserved = rng.choice([0, 0, 0, 2, 5])
                has_sched = bool(active) or rng.random() < 0.5
                skip_zero = (0,) if ext > 0 and rng.random() < 0.4 else ()
                r_py.shared_prefix_boundary = r_rs.shared_prefix_boundary = py_bnd

                py_alloc = py.allocate_slots(
                    r_py,
                    num_new,
                    num_new_computed_tokens=py_hit,
                    new_computed_blocks=py_b,
                    num_lookahead_tokens=lookahead,
                    num_external_computed_tokens=ext,
                    delay_cache_blocks=delay_cache,
                    num_encoder_tokens=enc,
                    full_sequence_must_fit=full_fit,
                    reserved_blocks=reserved,
                    has_scheduled_reqs=has_sched,
                    skip_zeroing_group_ids=skip_zero,
                )
                rs_alloc = rs.allocate_slots(
                    r_rs,
                    num_new,
                    num_new_computed_tokens=py_hit,
                    new_computed_blocks=rs_b,
                    num_lookahead_tokens=lookahead,
                    num_external_computed_tokens=ext,
                    delay_cache_blocks=delay_cache,
                    num_encoder_tokens=enc,
                    full_sequence_must_fit=full_fit,
                    reserved_blocks=reserved,
                    has_scheduled_reqs=has_sched,
                    skip_zeroing_group_ids=skip_zero,
                )
                _assert_kv_blocks_equal(py_alloc, rs_alloc)
                if py_alloc is not None:
                    step_prev_computed[r_py.request_id] = 0
                    step_scheduled.add(r_py.request_id)
                    r_py.status = r_rs.status = RequestStatus.RUNNING
                    r_py.num_computed_tokens = r_rs.num_computed_tokens = (
                        py_hit + ext + num_new
                    )
                    if rng.random() < 0.25:
                        r_py.num_in_flight_tokens = r_rs.num_in_flight_tokens = num_new
                    active[r_py.request_id] = (r_py, r_rs, delay_cache, enc)
                    check_req(r_py, r_rs)
                else:
                    r_py.shared_prefix_boundary = r_rs.shared_prefix_boundary = 0
                    if len(waiting) < 4:
                        waiting.append((r_py, r_rs, False, enc))
                check_state()

            elif action == "step":
                rid = rng.choice(schedulable_active)
                history[-1] += f" {rid}"
                r_py, r_rs, delayed, enc = active[rid]
                if delayed and rng.random() < 0.6:
                    py.cache_blocks(r_py, r_py.num_computed_tokens)
                    rs.cache_blocks(r_rs, r_rs.num_computed_tokens)
                    active[rid] = (r_py, r_rs, False, enc)
                    delayed = False
                    check_state()
                if r_py.num_computed_tokens >= profile.max_model_len - 4:
                    action = "finish"
                else:
                    prev_comp = r_py.num_computed_tokens
                    if r_py.num_computed_tokens < r_py.num_tokens:
                        rem = r_py.num_tokens - r_py.num_computed_tokens
                        num_new = rng.randint(1, rem)
                        lookahead = rng.randint(0, 2) if num_new == rem else 0
                    else:
                        n_gen = rng.randint(
                            1,
                            max(1, min(3, profile.max_model_len - 1 - r_py.num_tokens)),
                        )
                        toks = [next_tok + i for i in range(n_gen)]
                        next_tok += n_gen
                        verified = (
                            toks if n_gen == 1 or rng.random() < 0.7 else toks[:1]
                        )
                        r_py.append_output_token_ids(verified)
                        r_rs.append_output_token_ids(verified)
                        num_new = n_gen
                        lookahead = rng.choice([0, 0, 1, 2])
                    history[-1] += f" new={num_new} lookahead={lookahead}"
                    py_alloc = py.allocate_slots(
                        r_py, num_new, num_lookahead_tokens=lookahead
                    )
                    rs_alloc = rs.allocate_slots(
                        r_rs, num_new, num_lookahead_tokens=lookahead
                    )
                    _assert_kv_blocks_equal(py_alloc, rs_alloc)
                    if py_alloc is not None:
                        step_prev_computed[rid] = prev_comp
                        step_scheduled.add(rid)
                        new_comp = min(
                            r_py.num_computed_tokens + num_new, r_py.num_tokens
                        )
                        r_py.num_computed_tokens = r_rs.num_computed_tokens = new_comp
                        check_req(r_py, r_rs)
                    else:
                        py.free(r_py)
                        rs.free(r_rs)
                        del active[rid]
                        step_scheduled.discard(rid)
                        step_prev_computed.pop(rid, None)
                        r_py.status = r_rs.status = RequestStatus.PREEMPTED
                        r_py.num_computed_tokens = r_rs.num_computed_tokens = 0
                        r_py.num_in_flight_tokens = r_rs.num_in_flight_tokens = 0
                        r_py.shared_prefix_boundary = r_rs.shared_prefix_boundary = 0
                        r_py.num_preemptions += 1
                        r_rs.num_preemptions += 1
                        waiting.append((r_py, r_rs, False, enc))
                    check_state()

            elif action == "same_step_preempt" and step_scheduled:
                rid = rng.choice(sorted(step_scheduled))
                history[-1] += f" {rid}"
                step_scheduled.discard(rid)
                prev_comp = step_prev_computed.pop(rid, 0)
                if rid in active:
                    r_py, r_rs, _, enc = active.pop(rid)
                    r_py.num_computed_tokens = r_rs.num_computed_tokens = prev_comp
                    r_py.status = r_rs.status = RequestStatus.PREEMPTED
                    evict_uncomputed(rid, prev_comp)
                    if rng.random() < 0.35:
                        py_pop = py.pop_blocks_for_free(r_py)
                        rs_pop = rs.pop_blocks_for_free(r_rs)
                        assert [b.block_id for b in rs_pop] == [
                            b.block_id for b in py_pop
                        ]
                        deferred.append(
                            (
                                py_pop,
                                rs_pop,
                                step_num + rng.randint(1, 2),
                            )
                        )
                    else:
                        py.free(r_py)
                        rs.free(r_rs)
                    r_py.num_computed_tokens = r_rs.num_computed_tokens = 0
                    r_py.num_in_flight_tokens = r_rs.num_in_flight_tokens = 0
                    r_py.shared_prefix_boundary = r_rs.shared_prefix_boundary = 0
                    r_py.num_preemptions += 1
                    r_rs.num_preemptions += 1
                    if len(waiting) < 4:
                        waiting.append((r_py, r_rs, False, enc))
                    check_state()

            if action == "finish" and active:
                rid = rng.choice(list(active))
                history[-1] += f" {rid}"
                step_scheduled.discard(rid)
                step_prev_computed.pop(rid, None)
                r_py, r_rs, _, _ = active.pop(rid)
                assert rs.finalize_partial_tail_offloads(
                    r_rs
                ) == py.finalize_partial_tail_offloads(r_py)
                if rng.random() < 0.5:
                    py.cache_retained_blocks(r_py)
                    rs.cache_retained_blocks(r_rs)
                if rng.random() < 0.35:
                    py_pop = py.pop_blocks_for_free(r_py)
                    rs_pop = rs.pop_blocks_for_free(r_rs)
                    assert [b.block_id for b in rs_pop] == [b.block_id for b in py_pop]
                    deferred.append(
                        (
                            py_pop,
                            rs_pop,
                            step_num + rng.randint(1, 2),
                        )
                    )
                else:
                    py.free(r_py)
                    rs.free(r_rs)
                check_state()

            elif action == "mid" and active:
                rid = rng.choice(list(active))
                history[-1] += f" {rid}"
                r_py, r_rs, _, _ = active[rid]
                sub = rng.choice(["skip", "pin", "zero", "evict_uncomputed"])
                history[-1] += f" {sub}"
                if sub == "skip":
                    proc = max(0, r_py.num_computed_tokens - r_py.num_in_flight_tokens)
                    py.remove_skipped_blocks(
                        rid, proc, num_prompt_tokens=r_py.num_prompt_tokens
                    )
                    rs.remove_skipped_blocks(
                        rid, proc, num_prompt_tokens=r_rs.num_prompt_tokens
                    )
                    check_req(r_py, r_rs)
                elif sub == "pin":
                    hashed_ids = [
                        b.block_id
                        for grp in py.get_blocks(rid).blocks
                        for b in grp
                        if b.block_id != 0 and b.block_hash is not None
                    ]
                    if hashed_ids:
                        sample = rng.sample(
                            hashed_ids, k=min(len(hashed_ids), rng.randint(1, 3))
                        )
                        py.touch_block_ids(sample)
                        rs.touch_block_ids(sample)
                        pinned.append((sample, step_num + rng.randint(1, 2)))
                elif sub == "evict_uncomputed":
                    cutoff = rng.randint(0, r_py.num_computed_tokens)
                    evict_uncomputed(rid, cutoff)
                else:
                    sbs = profile.scheduler_block_size
                    max_start = (r_py.num_computed_tokens // sbs) * sbs
                    start = rng.randrange(0, max_start + 1, sbs)
                    py.record_blocks_for_zeroing(rid, start)
                    rs.record_blocks_for_zeroing(rid, start)
                check_state()

            elif action == "pool":
                if rng.random() < 0.7:
                    ev_ids = {
                        rng.randint(1, profile.kv_cache_config.num_blocks - 1)
                        for _ in range(rng.randint(1, 4))
                    }
                    history[-1] += f" evict={sorted(ev_ids)}"
                    py.evict_blocks(ev_ids)
                    rs.evict_blocks(ev_ids)
                else:
                    history[-1] += " reset"
                    assert rs.reset_prefix_cache() == py.reset_prefix_cache()
                check_state()

        end_step()

        for r_py, r_rs, _, _ in active.values():
            py.free(r_py)
            rs.free(r_rs)
        active.clear()
        step_num += 100
        flush_deferred()
        drain_outputs()
        check_state()
        assert rs.reset_prefix_cache() == py.reset_prefix_cache() is True
        drain_outputs()
        check_state()


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize(
    "model_arch",
    [
        "llama3_full",
        "gemma3_full_swa",
        "qwen35_gdn_hybrid",
        "nemotron_h_mamba2_hybrid",
        "jamba_full_swa_mamba",
        "deepseek_v41_flash",
    ],
)
@pytest.mark.parametrize("seed", range(2))
def test_rust_differential_fuzz_scheduler_real_models(
    request, monkeypatch, model_arch: str, async_scheduling: bool, seed: int
):
    """Compare scheduler outputs and the prefixes at risk of eviction."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    profile = _build_real_fuzz_profile(model_arch)
    sbs = profile.scheduler_block_size
    hbs = profile.hash_block_size
    max_batched = max(96, sbs * 2)

    def build_sched(use_rust: bool) -> Scheduler:
        monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1" if use_rust else "0")
        base_sched = create_scheduler(
            block_size=sbs,
            enable_prefix_caching=True,
            max_num_seqs=12,
            max_num_batched_tokens=max_batched,
            max_model_len=profile.max_model_len,
            async_scheduling=async_scheduling,
        )
        vllm_config = base_sched.vllm_config
        # CpuPlatform.check_and_update_config forces async_scheduling=False on
        # CPU runners; restore the test parameter so AsyncScheduler runs with a
        # matching scheduler_config on CPU CI.
        vllm_config.scheduler_config.async_scheduling = async_scheduling
        sched_cls = AsyncScheduler if async_scheduling else Scheduler
        sched = sched_cls(
            vllm_config=vllm_config,
            kv_cache_config=copy.deepcopy(profile.kv_cache_config),
            structured_output_manager=StructuredOutputManager(vllm_config),
            block_size=sbs,
            hash_block_size=hbs,
            collect_stats=True,
        )
        if use_rust:
            assert isinstance(sched.kv_cache_manager, RustKVCacheManager)
        else:
            assert type(sched.kv_cache_manager) is KVCacheManager
        return sched

    with _operation_history(request) as history:
        s_py = build_sched(use_rust=False)
        s_rs = build_sched(use_rust=True)
        rng = random.Random(seed)
        roots = [
            [rng.randint(1, 50) for _ in range(rng.choice([16, 24, 32, 48, 64]))]
            for _ in range(3)
        ]
        mids = [
            [rng.randint(51, 150) for _ in range(rng.choice([12, 16, 24, 32]))]
            for _ in range(4)
        ]
        block_hasher = get_request_block_hasher(hbs, sha256)
        req_idx = 0
        next_tok = 2000
        prev_py: SchedulerOutput | None = None
        prev_rs: SchedulerOutput | None = None
        prev_mro: ModelRunnerOutput | None = None

        def mk_req(rid: str, prompt_toks: list[int], max_toks: int) -> Request:
            sp = SamplingParams(max_tokens=max_toks)
            sp.update_from_generation_config({}, 50256)
            return Request(
                request_id=rid,
                prompt_token_ids=list(prompt_toks),
                sampling_params=sp,
                pooling_params=None,
                block_hasher=block_hasher,
            )

        def make_mro(sched: Scheduler, out: SchedulerOutput) -> ModelRunnerOutput:
            nonlocal next_tok
            req_ids = list(out.num_scheduled_tokens)
            sampled = []
            for rid in req_ids:
                req = sched.requests[rid]
                if not req.is_prefill_chunk:
                    next_tok += 1
                    sampled.append([next_tok % 50000])
                else:
                    sampled.append([])
            return ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=None,
            )

        for step in range(50):
            n_arrive = rng.choice([0, 1, 1, 2, 3]) if step < 40 else 0
            history.append(f"step={step} arrivals={n_arrive}")
            for _ in range(n_arrive):
                req_idx += 1
                toks = list(rng.choice(roots))
                if rng.random() < 0.7:
                    toks.extend(rng.choice(mids))
                toks.extend(rng.randint(200, 900) for _ in range(rng.randint(5, 40)))
                toks = toks[: profile.max_model_len - 64]
                max_toks = rng.randint(2, 20)
                rid = f"r{req_idx}"
                s_py.add_request(mk_req(rid, toks, max_toks))
                s_rs.add_request(mk_req(rid, toks, max_toks))

            if step > 3 and rng.random() < 0.15 and s_py.requests:
                victim = rng.choice(sorted(s_py.requests))
                history[-1] += f" abort={victim}"
                s_py.finish_requests([victim], RequestStatus.FINISHED_ABORTED)
                s_rs.finish_requests([victim], RequestStatus.FINISHED_ABORTED)

            out_py = s_py.schedule()
            out_rs = s_rs.schedule()
            history[-1] += f" scheduled={out_py.num_scheduled_tokens}"
            assert out_rs == out_py
            assert _eviction_order(s_rs.kv_cache_manager) == _eviction_order(
                s_py.kv_cache_manager
            )

            cur_mro = (
                make_mro(s_py, out_py)
                if out_py.total_num_scheduled_tokens > 0
                else None
            )
            if async_scheduling:
                if prev_py is not None and prev_mro is not None:
                    s_py.update_from_output(prev_py, copy.deepcopy(prev_mro))
                    assert prev_rs is not None
                    s_rs.update_from_output(prev_rs, copy.deepcopy(prev_mro))
                prev_py, prev_rs, prev_mro = out_py, out_rs, cur_mro
            elif cur_mro is not None:
                s_py.update_from_output(out_py, copy.deepcopy(cur_mro))
                s_rs.update_from_output(out_rs, copy.deepcopy(cur_mro))

        if async_scheduling and prev_py is not None and prev_mro is not None:
            s_py.update_from_output(prev_py, copy.deepcopy(prev_mro))
            assert prev_rs is not None
            s_rs.update_from_output(prev_rs, copy.deepcopy(prev_mro))
