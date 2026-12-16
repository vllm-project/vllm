# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and contract tests for `RustKVCacheManager` (`vllm._rust_kv_cache`)."""

import gc
import importlib.util
import sysconfig
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    _make_hybrid_kv_cache_config,
    _replace_group,
    make_kv_cache_config,
    make_kv_cache_config_hybrid_model,
    make_request,
    new_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHash, init_none_hash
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
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.structured_output import StructuredOutputManager


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def test_rust_full_attention_manager_matches_public_prefix_cache_contract():
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import KVCacheBlockIds, RustKVCacheManager

    block_size = 16
    manager = RustKVCacheManager(
        make_kv_cache_config(block_size, 256),
        max_model_len=4096,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    producer = make_request("producer", list(range(1600)), block_size, sha256)
    assert manager.allocate_slots(producer, producer.num_tokens) is not None
    manager.free(producer)

    consumer = make_request("consumer", list(range(2048)), block_size, sha256)
    assert manager.get_num_cached_tokens(consumer) == 1600
    assert manager.extend_cached_prefix(consumer, 0) == 1600
    computed, num_computed_tokens, shared_prefix_boundary = manager.get_computed_blocks(
        consumer
    )
    assert num_computed_tokens == 1600
    assert shared_prefix_boundary == 0
    assert len(computed.get_block_ids()[0]) == 100
    assert isinstance(computed, KVCacheBlockIds)
    assert computed.blocks[0][0].block_id == computed.get_block_ids()[0][0]
    assert not hasattr(manager, "_blocks")

    new_blocks = manager.allocate_slots(
        consumer,
        consumer.num_tokens - num_computed_tokens,
        num_new_computed_tokens=num_computed_tokens,
        new_computed_blocks=computed,
    )
    assert new_blocks is not None
    assert isinstance(new_blocks, KVCacheBlockIds)
    assert len(new_blocks.get_block_ids()[0]) == 28
    assert len(manager.get_block_ids("consumer")[0]) == 128
    assert manager.estimate_cached_tokens(consumer) == 2048

    manager.free(consumer)
    assert manager.usage == 0
    assert manager.reset_prefix_cache()


def test_rust_full_attention_lookup_stops_at_an_evicted_parent():
    """A cached descendant must not hide an evicted block in its prefix."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    block_size = 16
    manager = RustKVCacheManager(
        make_kv_cache_config(block_size, 16),
        max_model_len=4096,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    producer = make_request("producer", list(range(160)), block_size, sha256)
    assert manager.allocate_slots(producer, producer.num_tokens) is not None
    producer_block_ids = manager.get_block_ids(producer.request_id)[0]
    manager.free(producer)

    manager.evict_blocks({producer_block_ids[4]})
    consumer = make_request("consumer", list(range(160)), block_size, sha256)
    computed, num_computed_tokens, _ = manager.get_computed_blocks(consumer)

    assert num_computed_tokens == 4 * block_size
    assert computed.get_block_ids()[0] == producer_block_ids[:4]


def _make_target_model_layout(
    model: str, *, num_blocks: int = 2048
) -> tuple[KVCacheConfig, int, int]:
    def full(block_size: int, *, mla: bool = False) -> AttentionSpec:
        spec_cls = MLAAttentionSpec if mla else AttentionSpec
        return spec_cls(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
        )

    def sliding(
        block_size: int,
        window: int,
        *,
        extra_retained_tokens: int = 0,
        mla: bool = False,
    ) -> KVCacheLayerConfig:
        return sliding_window_layer(
            full(block_size, mla=mla),
            window,
            extra_retained_tokens=extra_retained_tokens,
        )

    if model == "gpt-oss":
        layers: list[KVCacheLayerConfig | AttentionSpec] = [full(16), sliding(16, 128)]
        scheduler_block_size = hash_block_size = 16
    elif model == "gemma4":
        layers = [full(16), sliding(16, 128, extra_retained_tokens=32)]
        scheduler_block_size = hash_block_size = 16
    elif model == "deepseek-v4":
        layers = [
            full(256, mla=True),
            sliding(64, 128, mla=True),
            sliding(64, 128, mla=True),
            sliding(4, 8, mla=True),
            sliding(8, 128, mla=True),
        ]
        scheduler_block_size = 256
        hash_block_size = 4
    elif model == "deepseek-v4.1-flash":
        layers = [
            full(128, mla=True),
            SlidingWindowManager.layer_config(
                full(32, mla=True),
                sliding_window=128,
                bounded_replay=True,
            ),
            CircularBufferManager.layer_config(full(8)),
        ]
        scheduler_block_size = 128
        hash_block_size = 128
    elif model == "glm-5.2":
        layers = [full(64, mla=True)]
        scheduler_block_size = hash_block_size = 64
    else:
        raise ValueError(f"unknown model layout: {model}")

    return (
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group([f"layer_{index}"], layer)
                for index, layer in enumerate(layers)
            ],
        ),
        scheduler_block_size,
        hash_block_size,
    )


@pytest.mark.parametrize(
    "model",
    ["gpt-oss", "gemma4", "deepseek-v4", "deepseek-v4.1-flash", "glm-5.2"],
)
def test_rust_manager_matches_important_model_layouts(model: str):
    """Protect sparse hits, recycling, and mixed block sizes used by target models."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import create_rust_kv_cache_manager

    config, scheduler_block_size, hash_block_size = _make_target_model_layout(model)

    def exercise(manager_cls):
        manager = manager_cls(
            kv_cache_config=config,
            max_model_len=2048,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            enable_caching=True,
        )
        token_ids = list(range(768))
        producer = make_request("producer", token_ids[:512], hash_block_size, sha256)
        producer_blocks = manager.allocate_slots(producer, producer.num_tokens)
        assert producer_blocks is not None
        producer_shape = tuple(len(group) for group in producer_blocks.get_block_ids())
        manager.free(producer)

        consumer = make_request("consumer", token_ids, hash_block_size, sha256)
        probed = manager.get_num_cached_tokens(consumer)
        extended = manager.extend_cached_prefix(consumer, 0)
        computed, hit_tokens, shared_prefix_boundary = manager.get_computed_blocks(
            consumer
        )
        computed_ids = computed.get_block_ids()
        hit_shape = tuple(
            (
                len(group),
                sum(block_id != 0 for block_id in group),
                next(
                    (index for index, block_id in enumerate(group) if block_id != 0),
                    len(group),
                ),
            )
            for group in computed_ids
        )
        new_blocks = manager.allocate_slots(
            consumer,
            consumer.num_tokens - hit_tokens,
            num_new_computed_tokens=hit_tokens,
            new_computed_blocks=computed,
        )
        assert new_blocks is not None
        admission_shape = tuple(len(group) for group in new_blocks.get_block_ids())

        consumer.num_computed_tokens = consumer.num_tokens
        steady_blocks = manager.allocate_slots(consumer, 1)
        assert steady_blocks is not None
        request_ids = manager.get_block_ids(consumer.request_id)
        steady_shape = tuple(
            (
                len(group),
                sum(block_id != 0 for block_id in group),
                next(
                    (index for index, block_id in enumerate(group) if block_id != 0),
                    len(group),
                ),
            )
            for group in request_ids
        )
        estimated_cached = manager.estimate_cached_tokens(consumer)
        truncated_shape = tuple(
            len(group)
            for group in manager.truncate_computed_blocks(
                computed, hit_tokens // 2 // scheduler_block_size * scheduler_block_size
            ).get_block_ids()
        )
        manager.free(consumer)
        final_state = (manager.usage, manager.reset_prefix_cache())
        return (
            producer_shape,
            probed,
            extended,
            hit_tokens,
            shared_prefix_boundary,
            hit_shape,
            admission_shape,
            steady_shape,
            estimated_cached,
            truncated_shape,
            final_state,
        )

    assert exercise(create_rust_kv_cache_manager) == exercise(KVCacheManager)


def test_rust_deepseek_v4_dspark_matches_speculative_block_lifecycle():
    """Guard DSpark's lookahead hashes and seven lookahead slots."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import create_rust_kv_cache_manager

    config, scheduler_block_size, hash_block_size = _make_target_model_layout(
        "deepseek-v4"
    )

    def exercise(manager_cls):
        manager = manager_cls(
            kv_cache_config=config,
            max_model_len=2048,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            enable_caching=True,
            num_hash_lookahead_tokens=1,
        )
        token_ids = list(range(1280))
        producer = make_request(
            "producer",
            token_ids[:1024],
            hash_block_size,
            sha256,
            num_hash_lookahead_tokens=1,
        )
        assert manager.allocate_slots(producer, producer.num_tokens) is not None
        manager.free(producer)

        consumer = make_request(
            "consumer",
            token_ids,
            hash_block_size,
            sha256,
            num_hash_lookahead_tokens=1,
        )
        computed, hit_tokens, shared_prefix_boundary = manager.get_computed_blocks(
            consumer
        )
        new_blocks = manager.allocate_slots(
            consumer,
            consumer.num_tokens - hit_tokens,
            num_new_computed_tokens=hit_tokens,
            new_computed_blocks=computed,
            num_lookahead_tokens=7,
        )
        assert new_blocks is not None
        result = (
            hit_tokens,
            shared_prefix_boundary,
            tuple(len(group) for group in computed.get_block_ids()),
            tuple(len(group) for group in new_blocks.get_block_ids()),
            tuple(len(group) for group in manager.get_block_ids("consumer")),
        )
        manager.free(consumer)
        return result, manager.usage

    expected = exercise(KVCacheManager)
    actual = exercise(create_rust_kv_cache_manager)
    assert actual == expected
    assert actual[0][0] == 768
    assert actual[0][1] == 0
    assert actual[1] == 0.0


@pytest.mark.parametrize("mamba_group_count", [1, 3])
def test_rust_hybrid_mamba_manager_matches_public_state_lifecycle(
    mamba_group_count: int,
):
    """Guard Qwen-style group routing, rollover, zeroing, and state release."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import KVCacheBlockIds, RustKVCacheManager

    block_size = 16
    config = _make_hybrid_kv_cache_config(
        block_size,
        num_blocks=256,
        spec_types=["full", *(["mamba"] * mamba_group_count)],
    )
    config.needs_kv_cache_zeroing = True

    def exercise(manager_cls):
        manager = manager_cls(
            config,
            max_model_len=4096,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        producer = make_request("producer", list(range(160)), block_size, sha256)
        producer_blocks = manager.allocate_slots(producer, producer.num_tokens)
        assert producer_blocks is not None
        if manager_cls is RustKVCacheManager:
            assert isinstance(producer_blocks, KVCacheBlockIds)
        producer_result = (
            tuple(len(group) for group in producer_blocks.get_block_ids()),
            len(manager.take_new_block_ids()),
        )
        manager.free(producer)

        consumer = make_request("consumer", list(range(256)), block_size, sha256)
        same_step_computed, same_step_hit, _ = manager.get_computed_blocks(consumer)
        same_step_allocation = manager.allocate_slots(
            consumer,
            consumer.num_tokens - same_step_hit,
            num_new_computed_tokens=same_step_hit,
            new_computed_blocks=same_step_computed,
        )
        manager.new_step_starts()
        computed, next_step_hit, _ = manager.get_computed_blocks(consumer)
        new_blocks = manager.allocate_slots(
            consumer,
            consumer.num_tokens - next_step_hit,
            num_new_computed_tokens=next_step_hit,
            new_computed_blocks=computed,
        )
        assert new_blocks is not None
        admission_result = (
            same_step_allocation is None,
            same_step_hit,
            next_step_hit,
            tuple(len(group) for group in computed.get_block_ids()),
            tuple(len(group) for group in new_blocks.get_block_ids()),
            tuple(len(group) for group in manager.get_block_ids("consumer")),
            len(manager.take_new_block_ids()),
        )

        consumer.num_computed_tokens = 256
        rollover = manager.allocate_slots(consumer, 1)
        assert rollover is not None
        rollover_result = (
            tuple(len(group) for group in rollover.get_block_ids()),
            len(manager.take_new_block_ids()),
        )
        consumer.num_computed_tokens = 257
        steady = manager.allocate_slots(consumer, 1)
        assert steady is not None
        block_ids = manager.get_block_ids("consumer")
        release_result = (
            tuple(len(group) for group in steady.get_block_ids()),
            sum(block_id != 0 for block_id in block_ids[1]),
        )
        manager.free(consumer)
        final_result = (manager.usage, manager.reset_prefix_cache())
        return (
            producer_result,
            admission_result,
            rollover_result,
            release_result,
            final_result,
        )

    expected = exercise(KVCacheManager)
    actual = exercise(RustKVCacheManager)
    assert actual == expected
    group_count = mamba_group_count + 1
    assert actual == (
        ((10,) * group_count, 10),
        (
            True,
            160,
            160,
            (10,) * group_count,
            (6,) * group_count,
            (16,) * group_count,
            6,
        ),
        ((1,) * group_count, 1),
        ((0,) * group_count, 1),
        (0.0, True),
    )


@pytest.mark.parametrize("spec_types", [["full", "sliding_window"], ["full", "mamba"]])
def test_rust_sparse_retention_matches_python(spec_types: list[str]):
    """Guard sparse retention (`prefix_cache_retention_interval=0`) parity."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import create_rust_kv_cache_manager

    block_size = 16
    config = _make_hybrid_kv_cache_config(
        block_size, num_blocks=256, spec_types=spec_types
    )
    config.prefix_cache_retention_interval = 0

    def exercise(manager_cls):
        manager = manager_cls(
            kv_cache_config=config,
            max_model_len=1024,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        prompt = list(range(128))
        producer = make_request("producer", prompt, block_size, sha256)
        assert manager.allocate_slots(producer, producer.num_tokens) is not None
        producer.num_computed_tokens = producer.num_tokens
        for step in range(20):
            producer.append_output_token_ids(1000 + step)
            assert manager.allocate_slots(producer, 1) is not None
            producer.num_computed_tokens += 1
        manager.free(producer)
        manager.new_step_starts()

        interior = make_request("interior", prompt[:64] + [999], block_size, sha256)
        _, interior_hit, interior_boundary = manager.get_computed_blocks(interior)
        resend = make_request("resend", prompt, block_size, sha256)
        _, resend_hit, resend_boundary = manager.get_computed_blocks(resend)
        extended = make_request(
            "extended", prompt + list(range(1000, 1025)), block_size, sha256
        )
        _, extended_hit, extended_boundary = manager.get_computed_blocks(extended)
        return (
            (interior_hit, interior_boundary),
            (resend_hit, resend_boundary),
            (extended_hit, extended_boundary),
        )

    assert exercise(create_rust_kv_cache_manager) == exercise(KVCacheManager)


def test_rust_manager_factory_routes_qwen_style_hybrid_groups():
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import (
        RustKVCacheManager,
        create_rust_kv_cache_manager,
    )

    block_size = 16
    config = _make_hybrid_kv_cache_config(
        block_size,
        num_blocks=256,
        spec_types=["full", "mamba", "mamba", "mamba"],
    )
    manager = create_rust_kv_cache_manager(
        kv_cache_config=config,
        max_model_len=4096,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )

    assert isinstance(manager, RustKVCacheManager)
    assert len(manager.empty_kv_cache_blocks.blocks) == 4


def test_rust_deepseek_v41_bounded_replay_and_batch_scheduler_parity(monkeypatch):
    """Verify DeepSeek-V4.1-Flash bounded replay, CircularBuffer, batch decode,
    mid-batch OOM preemption fallback, and Msgpack/NumPy worker handoff."""
    pytest.importorskip("vllm._rust_kv_cache")

    block_size = 64
    swa_block_size = 16
    window = 64
    prompt_len = 200  # 3 full blocks cached -> 192 hit, replay_start = 128

    def build_scheduler(
        *,
        use_rust: bool,
        num_blocks: int = 2048,
        long_prefill_token_threshold: int = 0,
        needs_zeroing: bool = False,
    ) -> Scheduler:
        monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1" if use_rust else "0")
        base = create_scheduler(
            block_size=block_size,
            enable_prefix_caching=True,
            long_prefill_token_threshold=long_prefill_token_threshold,
            max_num_seqs=16,
            max_num_batched_tokens=4096,
        )
        vllm_config = base.vllm_config
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    MLAAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                ),
                new_kv_cache_group(
                    ["swa"],
                    SlidingWindowManager.layer_config(
                        MLAAttentionSpec(
                            block_size=swa_block_size,
                            num_kv_heads=1,
                            head_size=64,
                            dtype=torch.bfloat16,
                        ),
                        sliding_window=window,
                        bounded_replay=True,
                    ),
                ),
                new_kv_cache_group(
                    ["ring"],
                    CircularBufferManager.layer_config(
                        AttentionSpec(
                            block_size=8,
                            num_kv_heads=1,
                            head_size=16,
                            dtype=torch.float32,
                        )
                    ),
                ),
                new_kv_cache_group(
                    ["rebuilt"],
                    SlidingWindowManager.layer_config(
                        MLAAttentionSpec(
                            block_size=swa_block_size,
                            num_kv_heads=1,
                            head_size=16,
                            dtype=torch.float32,
                        ),
                        sliding_window=16,
                        rebuilt_by_replay=True,
                    ),
                ),
            ],
        )
        kv_cache_config.needs_kv_cache_zeroing = needs_zeroing
        return Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            block_size=block_size,
            hash_block_size=block_size,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(vllm_config),
        )

    def step_out(out: SchedulerOutput, reqs) -> ModelRunnerOutput:
        scheduled = [r for r in reqs if r.request_id in out.num_scheduled_tokens]
        return ModelRunnerOutput(
            req_ids=[r.request_id for r in scheduled],
            sampled_token_ids=[
                [1000] if r.num_computed_tokens >= r.num_prompt_tokens else []
                for r in scheduled
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
        )

    def exercise_replay_and_decode(use_rust: bool):
        sched = build_scheduler(
            use_rust=use_rust,
            long_prefill_token_threshold=32,
            needs_zeroing=True,
        )
        reqs = create_requests(
            num_requests=4,
            num_tokens=prompt_len,
            same_prompt=True,
            block_size=block_size,
            max_tokens=64,
        )
        sched.add_request(reqs[0])
        while reqs[0].num_computed_tokens < prompt_len:
            out = sched.schedule()
            sched.update_from_output(out, step_out(out, [reqs[0]]))

        for req in reqs[1:]:
            sched.add_request(req)
        replay_starts: dict[str, int] = {}
        first_chunk_tokens: dict[str, int] = {}
        zeroed_counts: list[int] = []
        while any(r.num_computed_tokens < prompt_len for r in reqs[1:]):
            out = sched.schedule()
            zeroed_counts.append(len(out.new_block_ids_to_zero or ()))
            for nr in out.scheduled_new_reqs:
                replay_starts[nr.req_id] = nr.replay_start
                first_chunk_tokens[nr.req_id] = out.num_scheduled_tokens[nr.req_id]
                if use_rust:
                    assert all(isinstance(g, np.ndarray) for g in nr.block_ids)
                    nr.__setstate__(nr.__dict__.copy())
                    encoded = MsgpackEncoder().encode(nr.block_ids)
                    decoded = MsgpackDecoder(tuple[np.ndarray, ...]).decode(encoded)
                    assert tuple(len(g) for g in decoded) == tuple(
                        len(g) for g in nr.block_ids
                    )
            sched.update_from_output(out, step_out(out, reqs))

        decode_appends: list[int] = []
        for _ in range(40):
            out = sched.schedule()
            decode_appends.append(
                sum(
                    sum(len(g) for g in b)
                    for b in out.scheduled_cached_reqs.new_block_ids
                    if b is not None
                )
            )
            sched.update_from_output(out, step_out(out, reqs))

        final_shapes = [
            tuple(
                (len(g), sum(bid != 0 for bid in g))
                for g in sched.kv_cache_manager.get_block_ids(r.request_id)
            )
            for r in reqs
        ]
        for shape in final_shapes:
            assert shape[2] == (1, 1)
        return (
            replay_starts,
            first_chunk_tokens,
            zeroed_counts,
            decode_appends,
            final_shapes,
        )

    assert exercise_replay_and_decode(use_rust=True) == exercise_replay_and_decode(
        use_rust=False
    )

    def exercise_mid_batch_oom(use_rust: bool):
        sched = build_scheduler(use_rust=use_rust, num_blocks=43)
        reqs = create_requests(
            num_requests=4,
            num_tokens=block_size,
            same_prompt=False,
            block_size=block_size,
            max_tokens=200,
        )
        for req in reqs:
            sched.add_request(req)
        out = sched.schedule()
        assert len(out.scheduled_new_reqs) == 4
        sched.update_from_output(out, step_out(out, reqs))
        preempted_history: list[tuple[int, int]] = []
        for _ in range(130):
            out = sched.schedule()
            preempted_history.append(
                (len(out.num_scheduled_tokens), len(out.preempted_req_ids))
            )
            sched.update_from_output(out, step_out(out, reqs))
        return preempted_history

    py_hist = exercise_mid_batch_oom(use_rust=False)
    rs_hist = exercise_mid_batch_oom(use_rust=True)
    assert rs_hist == py_hist
    assert any(preempted > 0 for _, preempted in rs_hist)


def test_rust_deepseek_v41_cache_aware_queue_and_async_decode_parity(monkeypatch):
    """Guard parity on AsyncScheduler decode + cache-aware waiting queue +
    WaitingPrefillEstimator."""
    pytest.importorskip("vllm._rust_kv_cache")

    kvc, sbs, hbs = _make_target_model_layout("deepseek-v4.1-flash", num_blocks=4096)
    prompt_tokens = 1024
    num_running = 8
    num_waiting = 16
    max_model_len = 4096

    class _CountingKVManager:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.call_count = 0
            self.called_methods: set[str] = set()

        def __getattr__(self, name: str) -> Any:
            attr = getattr(self._inner, name)
            if not callable(attr):
                return attr

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                self.call_count += 1
                self.called_methods.add(name)
                return attr(*args, **kwargs)

            return wrapped

    def model_output(sched: AsyncScheduler, out: SchedulerOutput) -> ModelRunnerOutput:
        req_ids = list(out.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[
                [1]
                if sched.requests[rid].num_computed_tokens
                >= sched.requests[rid].num_prompt_tokens
                else []
                for rid in req_ids
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
        )

    def exercise(use_rust: bool):
        monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1" if use_rust else "0")
        mc = ModelConfig(
            model="facebook/opt-125m",
            trust_remote_code=True,
            dtype="float16",
            seed=42,
            skip_tokenizer_init=True,
            max_model_len=max_model_len,
            hf_overrides={"max_position_embeddings": max_model_len},
        )
        cc = CacheConfig(
            block_size=sbs,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        )
        cc.num_gpu_blocks = kvc.num_blocks
        sc = SchedulerConfig(
            max_num_seqs=num_running,
            max_num_batched_tokens=2048,
            max_model_len=max_model_len,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            watermark=0.0,
            async_scheduling=True,
            cache_aware_admission_window=num_waiting,
            cache_aware_admission_threshold=0.0,
        )
        vc = VllmConfig(model_config=mc, cache_config=cc, scheduler_config=sc)
        sched = AsyncScheduler(
            vllm_config=vc,
            kv_cache_config=kvc,
            block_size=sbs,
            hash_block_size=hbs,
            collect_stats=False,
            structured_output_manager=StructuredOutputManager(vc),
        )

        # Seed shared prefix into cache.
        seed = make_request("seed", [0] * prompt_tokens, hbs, sha256)
        assert sched.kv_cache_manager.allocate_slots(seed, seed.num_tokens) is not None
        sched.kv_cache_manager.free(seed)
        sched.kv_cache_manager.new_step_starts()

        running_reqs = [
            make_request(f"run-{i}", [0] * prompt_tokens, hbs, sha256)
            for i in range(num_running)
        ]
        for req in running_reqs:
            req.max_tokens = 20
            sched.add_request(req)
        while any(req.num_output_tokens == 0 for req in running_reqs):
            out = sched.schedule()
            sched.update_from_output(out, model_output(sched, out))

        for i in range(num_waiting):
            tok = 0 if i % 2 == 0 else i + 10
            req = make_request(f"wait-{i}", [tok] * prompt_tokens, hbs, sha256)
            req.max_tokens = 20
            sched.add_request(req)

        cold_total = sum(
            sched.prefill_estimator.num_prefill_tokens(r) for r in sched.waiting
        )
        counted = _CountingKVManager(sched.kv_cache_manager)
        sched.kv_cache_manager = counted  # type: ignore[assignment]

        step_calls: list[int] = []
        warm_total = 0
        for _ in range(3):
            warm_total = sum(
                sched.prefill_estimator.num_prefill_tokens(r) for r in sched.waiting
            )
            counted.call_count = 0
            counted.called_methods.clear()
            out = sched.schedule()
            step_calls.append(counted.call_count)
            sched.update_from_output(out, model_output(sched, out))

        return (
            cold_total,
            warm_total,
            [r.request_id for r in sched.waiting],
            step_calls,
            set(counted.called_methods),
        )

    py_cold, py_warm, py_order, py_calls, py_methods = exercise(use_rust=False)
    rs_cold, rs_warm, rs_order, rs_calls, rs_methods = exercise(use_rust=True)
    assert rs_cold == py_cold
    assert rs_warm == py_warm
    assert rs_order == py_order
    # Both Python and Rust execute the exact same Scheduler <-> KVCacheManager API.
    assert rs_calls == py_calls
    assert "get_num_cached_tokens" in py_methods
    assert "get_num_cached_tokens" in rs_methods


@pytest.mark.parametrize(
    "model_family",
    [
        "sink-full",
        "rswa",
        "llama4-chunked-local",
        "dflash-swa",
        "whisper-cross-attn",
        "encoder-only-empty",
        "mamba-no-prefix-cache",
        "mamba-spec-blocks",
        "mamba-swa-hybrid",
    ],
)
def test_rust_universal_model_policies_match_python(model_family: str):
    """Verify RustKVCacheManager matches Python KVCacheManager across all
    standard vLLM attention/state policies and hybrid combinations."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import (
        RustKVCacheManager,
        create_rust_kv_cache_manager,
    )

    def attn(bs: int) -> AttentionSpec:
        return AttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=16, dtype=torch.float32
        )

    def mamba(bs: int, **params) -> KVCacheLayerConfig:
        return MambaManager.layer_config(
            MambaSpec(block_size=bs, shapes=((1, 1),), dtypes=(torch.float32,)),
            **params,
        )

    enable_caching = True
    num_encoder_tokens = 0
    bs = sbs = hbs = 16
    num_blocks = 1024

    if model_family == "sink-full":
        groups = [
            new_kv_cache_group(
                ["sink"], SinkFullAttentionManager.layer_config(attn(bs), sink_len=64)
            ),
            new_kv_cache_group(["swa"], sliding_window_layer(attn(bs), 64)),
        ]
    elif model_family == "rswa":
        groups = [
            new_kv_cache_group(
                ["rswa"], RSWAManager.layer_config(attn(bs), rswa_window=64)
            )
        ]
    elif model_family == "llama4-chunked-local":
        groups = [
            new_kv_cache_group(["full"], attn(bs)),
            new_kv_cache_group(
                ["chunked"],
                ChunkedLocalAttentionManager.layer_config(
                    attn(bs), attention_chunk_size=64
                ),
            ),
        ]
    elif model_family == "dflash-swa":
        groups = [
            new_kv_cache_group(["full"], attn(bs)),
            new_kv_cache_group(
                ["dflash"],
                DFlashSlidingWindowManager.layer_config(
                    attn(bs),
                    sliding_window=64,
                    num_speculative_tokens=3,
                    max_in_flight_steps=2,
                    num_lookahead_tokens=3,
                ),
            ),
        ]
    elif model_family == "whisper-cross-attn":
        enable_caching = False
        num_encoder_tokens = 96
        groups = [
            new_kv_cache_group(["self"], attn(bs)),
            new_kv_cache_group(["cross"], CrossAttentionManager.layer_config(attn(bs))),
        ]
    elif model_family == "encoder-only-empty":
        enable_caching = False
        num_blocks = 1
        groups = []
    elif model_family == "mamba-no-prefix-cache":
        enable_caching = False
        groups = [
            new_kv_cache_group(["full"], attn(bs)),
            new_kv_cache_group(
                ["mamba"],
                mamba(bs, enable_prefix_caching=False, num_speculative_blocks=2),
            ),
        ]
    elif model_family == "mamba-spec-blocks":
        groups = [
            new_kv_cache_group(["full"], attn(bs)),
            new_kv_cache_group(
                ["mamba"],
                mamba(bs, enable_prefix_caching=True, num_speculative_blocks=2),
            ),
        ]
    elif model_family == "mamba-swa-hybrid":
        groups = [
            new_kv_cache_group(["full"], attn(bs)),
            new_kv_cache_group(["swa"], sliding_window_layer(attn(bs), 64)),
            new_kv_cache_group(["mamba"], mamba(bs, enable_prefix_caching=True)),
        ]
    else:
        raise ValueError(model_family)

    config = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )
    assert RustKVCacheManager.is_supported(config)

    def exercise(factory):
        mgr = factory(
            kv_cache_config=config,
            max_model_len=2048,
            max_in_flight_tokens=128,
            scheduler_block_size=sbs,
            hash_block_size=hbs,
            enable_caching=enable_caching,
        )
        if factory is create_rust_kv_cache_manager:
            assert isinstance(mgr, RustKVCacheManager)

        tokens = list(range(256))
        req0 = make_request("req0", tokens[:160], hbs, sha256)
        alloc0 = mgr.allocate_slots(
            req0,
            req0.num_tokens,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=True,
        )
        assert alloc0 is not None
        req0.num_computed_tokens = req0.num_tokens
        for step in range(96):
            req0.append_output_token_ids(10_000 + step)
            step_alloc = mgr.allocate_slots(req0, 1)
            assert step_alloc is not None
            req0.num_computed_tokens += 1

        req0_shapes = tuple(
            (len(g), sum(bid != 0 for bid in g))
            for g in mgr.get_block_ids(req0.request_id)
        )
        clipped_lens = tuple(
            len(g)
            for g in mgr.get_block_ids_for_computed_tokens(
                req0.request_id, req0.num_computed_tokens
            )
        )
        est0 = mgr.estimate_cached_tokens(req0)
        free_while_active = mgr.block_pool.get_num_free_blocks()
        mgr.free(req0)
        mgr.new_step_starts()

        req1 = make_request("req1", tokens, hbs, sha256)
        probed = mgr.get_num_cached_tokens(req1)
        computed, hit_tokens, boundary = mgr.get_computed_blocks(req1)
        alloc1 = mgr.allocate_slots(
            req1,
            req1.num_tokens - hit_tokens,
            num_new_computed_tokens=hit_tokens,
            new_computed_blocks=computed,
            num_encoder_tokens=num_encoder_tokens,
            full_sequence_must_fit=True,
        )
        assert alloc1 is not None
        req1.num_computed_tokens = req1.num_tokens
        for step in range(20):
            req1.append_output_token_ids(20_000 + step)
            assert mgr.allocate_slots(req1, 1) is not None
            req1.num_computed_tokens += 1
        req1_shapes = tuple(
            (len(g), sum(bid != 0 for bid in g))
            for g in mgr.get_block_ids(req1.request_id)
        )
        mgr.free(req1)
        return (
            req0_shapes,
            clipped_lens,
            est0,
            free_while_active,
            probed,
            hit_tokens,
            boundary,
            req1_shapes,
            mgr.usage,
            mgr.reset_prefix_cache(),
        )

    assert exercise(create_rust_kv_cache_manager) == exercise(KVCacheManager)


def test_rust_mamba_partial_hits_cow_checkpoints_and_tips_match_python():
    """Verify Mamba fine-grained partial hash hits, consumer/producer CoW,
    detached prefill checkpoints, shared prefix checkpoints, boundary offloads,
    and tip-chain LRU deprioritization match Python KVCacheManager."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    hash_bs = 16
    mamba_bs = 64
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=mamba_bs,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=mamba_bs,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=hash_bs,
                ),
            ),
        ],
    )

    def exercise(mgr_cls):
        mgr = mgr_cls(
            kv_cache_config=config,
            max_model_len=2048,
            scheduler_block_size=mamba_bs,
            hash_block_size=hash_bs,
            enable_caching=True,
            enable_mamba_shared_prefix_checkpoint=True,
        )
        assert mgr.coordinator.enable_partial_hash_hits is True
        assert mgr.mamba_shared_prefix_checkpoint is True
        assert mgr.state_checkpoint_alignment == hash_bs

        prompt_a = list(range(100))
        req_a = make_request("a", prompt_a, hash_bs, sha256)
        assert mgr.allocate_slots(req_a, 100) is not None
        ckpts_a, ckpt_ret_a = mgr.take_mamba_prefill_checkpoints()
        offloads_a = mgr.take_boundary_state_offloads()
        mgr.block_pool.free_blocks(ckpt_ret_a)
        req_a.num_computed_tokens = 100
        req_a.status = RequestStatus.FINISHED_STOPPED
        finalized_a = mgr.finalize_partial_tail_offloads(req_a)
        mgr.free(req_a)
        mgr.new_step_starts()

        prompt_b = prompt_a[:96] + [900 + i for i in range(40)]
        req_b = make_request("b", prompt_b, hash_bs, sha256)
        comp_b, hit_b, _ = mgr.get_computed_blocks(req_b)
        assert (
            mgr.allocate_slots(
                req_b,
                len(prompt_b) - hit_b,
                num_new_computed_tokens=hit_b,
                new_computed_blocks=comp_b,
            )
            is not None
        )
        copies_b, cow_ret_b = mgr.take_kv_cache_block_copies()
        _, ckpt_ret_b = mgr.take_mamba_prefill_checkpoints()
        mgr.block_pool.free_blocks(cow_ret_b + ckpt_ret_b)
        req_b.num_computed_tokens = len(prompt_b)
        req_b.append_output_token_ids(5555)
        assert mgr.allocate_slots(req_b, 1) is not None
        copies_b2, cow_ret_b2 = mgr.take_kv_cache_block_copies()
        mgr.block_pool.free_blocks(cow_ret_b2)
        req_b.status = RequestStatus.FINISHED_STOPPED
        mgr.free(req_b)
        mgr.new_step_starts()

        prompt_c = prompt_b[:128] + [800 + i for i in range(64)]
        req_c = make_request("c", prompt_c, hash_bs, sha256)
        comp_c, hit_c, _ = mgr.get_computed_blocks(req_c)
        assert (
            mgr.allocate_slots(
                req_c,
                len(prompt_c) - hit_c,
                num_new_computed_tokens=hit_c,
                new_computed_blocks=comp_c,
            )
            is not None
        )
        _, ret_c1 = mgr.take_kv_cache_block_copies()
        _, ret_c2 = mgr.take_mamba_prefill_checkpoints()
        mgr.block_pool.free_blocks(ret_c1 + ret_c2)
        req_c.num_computed_tokens = len(prompt_c)
        req_c.status = RequestStatus.FINISHED_STOPPED
        mgr.free(req_c)

        return (
            {gid: {k: off for k, (off, _) in v.items()} for gid, v in ckpts_a.items()},
            {k: [(g, b) for g, _, b in v] for k, v in offloads_a.items()},
            [(g, b) for g, _, b in finalized_a],
            hit_b,
            len(copies_b),
            len(copies_b2),
            hit_c,
            mgr.block_pool.get_num_free_blocks(),
            mgr.reset_prefix_cache(),
        )

    res_py = exercise(KVCacheManager)
    res_rs = exercise(RustKVCacheManager)
    assert res_rs == res_py
    assert res_rs[3] == 96
    assert res_rs[4] == 2


@pytest.mark.parametrize(
    (
        "num_local_tokens",
        "num_external_tokens",
        "num_new_tokens",
        "num_speculative_blocks",
        "prefill_checkpoint",
        "evictable_hit",
    ),
    [
        (0, 64, 96, 0, False, False),
        (0, 64, 96, 2, False, False),
        (0, 64, 96, 0, True, False),
        (0, 64, 1, 0, False, False),
        (0, 60, 100, 0, False, False),
        (0, 70, 2, 2, False, False),
        (32, 48, 64, 0, False, False),
        (32, 48, 64, 2, True, True),
        (32, 17, 7, 0, False, True),
        (32, 17, 7, 2, False, False),
    ],
)
def test_rust_mamba_sync_external_hit_fits_its_prediction(
    num_local_tokens: int,
    num_external_tokens: int,
    num_new_tokens: int,
    num_speculative_blocks: int,
    prefill_checkpoint: bool,
    evictable_hit: bool,
):
    """Same-step Mamba external hits must take the exact blocks predicted."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    block_size = 16
    num_blocks = 64
    config = make_kv_cache_config_hybrid_model(
        block_size, num_blocks, 0, second_spec_type="mamba"
    )
    changes: dict[str, Any] = {"num_speculative_blocks": num_speculative_blocks}
    if prefill_checkpoint:
        changes["num_prefill_checkpoint_blocks"] = 1
        changes["prefill_checkpoint_alignment"] = block_size
    for group_index in (1, 2):
        _replace_group(config, group_index, **changes)

    manager = RustKVCacheManager(
        config,
        max_model_len=4096,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    tokens = list(range(12 * block_size))
    if num_local_tokens:
        warm = make_request(
            "warm", tokens[:num_local_tokens] + [9999] * 3, block_size, sha256
        )
        for n in (num_local_tokens, 3):
            assert manager.allocate_slots(warm, n) is not None
            warm.num_computed_tokens += n
        manager.new_step_starts()
        if evictable_hit:
            warm.status = RequestStatus.FINISHED_STOPPED
            manager.free(warm)

    req = make_request("req", tokens, block_size, sha256)
    computed_blocks, num_computed_tokens = manager.get_computed_blocks(req)[:2]
    assert num_computed_tokens == num_local_tokens

    predicted = manager.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id,
        num_tokens=num_local_tokens + num_external_tokens + num_new_tokens,
        new_computed_blocks=computed_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=num_local_tokens + num_external_tokens,
        num_local_computed_tokens=num_local_tokens,
        num_tokens_main_model=num_local_tokens + num_external_tokens + num_new_tokens,
        prefill_end=req.num_prompt_tokens,
        num_prompt_tokens=req.num_prompt_tokens,
    )
    pool = manager.block_pool
    filler = pool.get_new_blocks(pool.get_num_free_blocks() - predicted)

    blocks = manager.allocate_slots(
        req,
        num_new_tokens,
        num_new_computed_tokens=num_local_tokens,
        new_computed_blocks=computed_blocks,
        num_external_computed_tokens=num_external_tokens,
    )
    assert blocks is not None
    assert pool.get_num_free_blocks() == 0
    pool.free_blocks(filler)


@pytest.mark.parametrize("dcp_world_size", [2, 4])
def test_rust_dcp_parity_with_python(dcp_world_size: int):
    """Verify DCP > 1 per-group scaling for hybrid FullAttention + Mamba."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    phys_bs = 16
    eff_bs = phys_bs * dcp_world_size
    hybrid_cfg = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=phys_bs,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=phys_bs,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )

    def exercise(mgr_cls):
        mgr = mgr_cls(
            kv_cache_config=hybrid_cfg,
            max_model_len=2048,
            scheduler_block_size=eff_bs,
            hash_block_size=phys_bs,
            enable_caching=True,
            dcp_world_size=dcp_world_size,
        )
        assert tuple(m.block_size for m in mgr.coordinator.single_type_managers) == (
            eff_bs,
            phys_bs,
        )
        tokens = list(range(eff_bs * 3 + phys_bs))
        p = make_request("p", tokens, phys_bs, sha256)
        assert mgr.allocate_slots(p, len(tokens)) is not None
        p_ids = tuple(len(g) for g in mgr.get_block_ids("p"))
        mgr.free(p)
        mgr.new_step_starts()

        c = make_request("c", tokens + [999, 998], phys_bs, sha256)
        comp, hit, _ = mgr.get_computed_blocks(c)
        assert (
            mgr.allocate_slots(
                c,
                c.num_tokens - hit,
                num_new_computed_tokens=hit,
                new_computed_blocks=comp,
            )
            is not None
        )
        copies, ret = mgr.take_kv_cache_block_copies()
        mgr.block_pool.free_blocks(ret)
        c_ids = tuple(len(g) for g in mgr.get_block_ids("c"))
        mgr.free(c)
        return p_ids, hit, len(copies), c_ids, mgr.usage

    assert exercise(RustKVCacheManager) == exercise(KVCacheManager)


def test_rust_kv_connector_and_metrics_match_python():
    """Verify KV connector operations, unpin watchers, and KV cache residency
    metrics match Python KVCacheManager."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    config = _make_hybrid_kv_cache_config(
        bs, num_blocks=64, spec_types=["full", "mamba"]
    )
    config.needs_kv_cache_zeroing = True

    def exercise(mgr_cls):
        collector = KVCacheMetricsCollector(sample_rate=1.0)
        mgr = mgr_cls(
            kv_cache_config=config,
            max_model_len=1024,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
            metrics_collector=collector,
        )
        assert mgr.hash_block_size == bs
        assert mgr.group_block_sizes == (bs, bs)
        assert mgr.enable_partial_hash_hits is False
        initial_free = mgr.get_num_free_blocks()

        r0 = make_request("r0", list(range(64)), bs, sha256)
        assert mgr.allocate_slots(r0, 64) is not None
        assert len(mgr.take_new_block_ids()) == 4
        r0_ids = mgr.get_block_ids("r0")
        fa_bid = r0_ids[0][0]
        mgr.evict_blocks({r0_ids[1][3]})
        popped = mgr.pop_blocks_for_free(r0)
        mgr.free_blocks(reversed(popped))
        assert mgr.get_num_free_blocks() == initial_free
        mgr.touch_block_ids([fa_bid])
        assert mgr.get_num_free_blocks() == initial_free - 1
        mgr.free_block_ids([fa_bid])
        assert mgr.get_num_free_blocks() == initial_free
        mgr.new_step_starts()

        r1 = make_request("r1", list(range(96)), bs, sha256)
        per_group_hits = mgr.get_num_cached_tokens_per_group(r1)
        remaining = mgr.get_request_remaining_blocks(r1, num_extra_tokens=4)
        has_fa_hit = mgr.has_cached_block(r1.block_hashes[0], 0)
        has_missing = mgr.has_cached_block(BlockHash(b"missing"), 0)
        comp, local_hit, _, diverged = mgr.get_computed_blocks_for_connector(r1)
        assert mgr.defers_hit(comp) is False
        hashed_counts = comp.get_num_hashed_blocks_per_group()
        assert (
            mgr.allocate_slots(
                r1,
                num_new_tokens=0,
                num_new_computed_tokens=local_hit,
                new_computed_blocks=comp,
                num_external_computed_tokens=16,
                delay_cache_blocks=True,
                skip_zeroing_group_ids=(0,),
            )
            is not None
        )
        zeroed_skipped = len(mgr.take_new_block_ids())
        r1.num_computed_tokens = local_hit + 16
        mgr.cache_blocks(r1, r1.num_computed_tokens)

        reused_ids: list[int] = []
        raw_blk = mgr.block_pool.get_new_blocks(1)[0]
        mgr.block_pool.unpin_blocks([raw_blk], lambda b: reused_ids.append(b.block_id))
        uncached_free = mgr.block_pool.get_num_uncached_free_blocks(10)

        mgr.free(r1)
        assert mgr.reset_prefix_cache()
        assert mgr.take_events() == []

        return (
            per_group_hits,
            local_hit,
            diverged,
            zeroed_skipped,
            len(reused_ids),
            uncached_free > 0,
            len(collector.block_metrics),
            remaining,
            has_fa_hit,
            has_missing,
            hashed_counts,
        )

    res_py = exercise(KVCacheManager)
    res_rs = exercise(RustKVCacheManager)
    assert res_rs == res_py
    assert res_rs[2] is True
    assert res_rs[3] == 0
    assert res_rs[4] == 1
    assert res_rs[7] > 0
    assert res_rs[8] is True
    assert res_rs[9] is False
    assert res_rs[10] == (4, 0)


def test_rust_manager_falls_back_cleanly_for_unsupported_configs():
    """Host-resident/HiSparse configs must fall back to Python KVCacheManager
    rather than raising, while enable_kv_cache_events=True and
    same_step_hits=False run natively on RustKVCacheManager."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import (
        RustKVCacheManager,
        create_rust_kv_cache_manager,
    )

    host_cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["host"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                host_resident=True,
            )
        ],
    )
    assert not RustKVCacheManager.is_supported(host_cfg)
    mgr = create_rust_kv_cache_manager(
        kv_cache_config=host_cfg,
        max_model_len=1024,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    assert isinstance(mgr, KVCacheManager)

    std_cfg = _make_hybrid_kv_cache_config(16, num_blocks=32, spec_types=["full"])
    assert RustKVCacheManager.is_supported(std_cfg)
    assert RustKVCacheManager.is_supported(std_cfg, enable_kv_cache_events=True)
    ev_mgr = create_rust_kv_cache_manager(
        kv_cache_config=std_cfg,
        max_model_len=512,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_kv_cache_events=True,
    )
    assert isinstance(ev_mgr, RustKVCacheManager)
    r0 = make_request("r0", list(range(32)), 16, sha256)
    assert ev_mgr.allocate_slots(r0, 32) is not None
    assert len(ev_mgr.take_events()) == 1

    deferred_swa_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float32,
                    ),
                    sliding_window=32,
                    same_step_hits=False,
                ),
            )
        ],
    )
    assert RustKVCacheManager.is_supported(deferred_swa_cfg)
    swa_mgr = create_rust_kv_cache_manager(
        kv_cache_config=deferred_swa_cfg,
        max_model_len=512,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    assert isinstance(swa_mgr, RustKVCacheManager)


def test_rust_kv_cache_build_wiring():
    """Verify tools/build_rust.py wires vllm._rust_kv_cache as an abi3 PyO3
    extension matching vLLM's wheel and Docker build stages."""
    pytest.importorskip("setuptools_rust")
    from setuptools_rust import Binding

    repo_root = Path(__file__).resolve().parents[3]
    build_rust_path = repo_root / "tools" / "build_rust.py"
    if not build_rust_path.exists():
        pytest.skip("tools/build_rust.py not present in test workspace")

    spec = importlib.util.spec_from_file_location("_test_build_rust", build_rust_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert "_rust_kv_cache" in mod.rust_py_extension_module_names()
    kv_exts = [
        ext
        for ext in mod.rust_extensions(optional=False)
        if "vllm._rust_kv_cache" in ext.target.values()
    ]
    assert len(kv_exts) == 1
    ext = kv_exts[0]
    assert ext.binding == Binding.PyO3
    assert ext.path == "rust/src/kv-cache/python/Cargo.toml"
    expected_limited = not bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    assert ext.py_limited_api is expected_limited
    if expected_limited:
        assert "pyo3/abi3-py310" in (ext.features or ())


def test_rust_connector_unhashed_and_hashed_block_queries_parity():
    """Verify native KVCacheBlocks unhashed/hashed queries match Python on both
    single-group and hybrid full+mamba PD external-KV allocation paths."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    for spec_types in (["full"], ["full", "mamba"]):
        cfg = _make_hybrid_kv_cache_config(bs, num_blocks=64, spec_types=spec_types)
        kwargs = dict(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        py_mgr, rs_mgr = KVCacheManager(**kwargs), RustKVCacheManager(**kwargs)

        # Seed a 32-token shared prefix (2 blocks) into both managers.
        prefix = list(range(32))
        for mgr in (py_mgr, rs_mgr):
            seed = make_request("seed", prefix, bs, sha256)
            assert mgr.allocate_slots(seed, seed.num_tokens) is not None
            mgr.free(seed)
            mgr.new_step_starts()

        # D-node remote KV load: 32 local cached tokens + 32 external tokens
        # allocated with delay_cache_blocks=True so external blocks stay unhashed.
        prompt = prefix + list(range(1000, 1032))
        py_req = make_request("d-req", prompt, bs, sha256)
        rs_req = make_request("d-req", prompt, bs, sha256)

        py_comp, py_hit, _ = py_mgr.get_computed_blocks(py_req)
        rs_comp, rs_hit, _ = rs_mgr.get_computed_blocks(rs_req)
        assert py_hit == rs_hit == 32

        # _NativeKVCacheBlocks (from get_computed_blocks) parity.
        assert (
            rs_comp.get_unhashed_block_ids_all_groups()
            == py_comp.get_unhashed_block_ids_all_groups()
        )
        assert (
            rs_comp.get_num_hashed_blocks_per_group()
            == py_comp.get_num_hashed_blocks_per_group()
        )

        assert (
            py_mgr.allocate_slots(
                py_req,
                0,
                num_new_computed_tokens=py_hit,
                new_computed_blocks=py_comp,
                num_external_computed_tokens=32,
                delay_cache_blocks=True,
            )
            is not None
        )
        assert (
            rs_mgr.allocate_slots(
                rs_req,
                0,
                num_new_computed_tokens=rs_hit,
                new_computed_blocks=rs_comp,
                num_external_computed_tokens=32,
                delay_cache_blocks=True,
            )
            is not None
        )

        py_blocks = py_mgr.get_blocks("d-req")
        rs_blocks = rs_mgr.get_blocks("d-req")
        assert (
            rs_blocks.get_unhashed_block_ids_all_groups()
            == py_blocks.get_unhashed_block_ids_all_groups()
        )
        assert (
            rs_blocks.get_num_hashed_blocks_per_group()
            == py_blocks.get_num_hashed_blocks_per_group()
        )
        if len(spec_types) == 1:
            assert (
                rs_blocks.get_unhashed_block_ids() == py_blocks.get_unhashed_block_ids()
            )
        # Empty singleton parity.
        assert (
            rs_mgr.empty_kv_cache_blocks.get_unhashed_block_ids_all_groups()
            == py_mgr.empty_kv_cache_blocks.get_unhashed_block_ids_all_groups()
        )
        assert (
            rs_mgr.empty_kv_cache_blocks.get_num_hashed_blocks_per_group()
            == py_mgr.empty_kv_cache_blocks.get_num_hashed_blocks_per_group()
        )


def test_rust_native_block_proxy_is_read_only():
    """Verify _NativeKVCacheBlock rejects metadata mutations instead of silently
    swallowing writes."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, num_blocks=8, spec_types=["full"])
    mgr = RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=128,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    req = make_request("r0", list(range(32)), bs, sha256)
    assert mgr.allocate_slots(req, 32) is not None
    blk = mgr.get_blocks("r0").blocks[0][0]
    assert blk.ref_cnt == 1
    assert blk.block_hash is not None

    with pytest.raises(AttributeError):
        blk.ref_cnt = 99
    with pytest.raises(AttributeError):
        blk.block_hash = None
    with pytest.raises(AttributeError):
        blk.block_hash_num_tokens = 123
    with pytest.raises(AttributeError):
        blk.reset_hash()

    assert blk.ref_cnt == 1
    assert blk.block_hash is not None


def test_rust_kv_cache_block_ids_add_preserves_metadata_lookup():
    """Verify KVCacheBlockIds.__add__ and new_empty preserve live metadata
    lookup for .blocks and unhashed/hashed queries."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, num_blocks=16, spec_types=["full"])
    kwargs = dict(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    py_mgr, rs_mgr = KVCacheManager(**kwargs), RustKVCacheManager(**kwargs)

    py_r1 = make_request("r1", list(range(32)), bs, sha256)
    rs_r1 = make_request("r1", list(range(32)), bs, sha256)
    py_r2 = make_request("r2", list(range(100, 132)), bs, sha256)
    rs_r2 = make_request("r2", list(range(100, 132)), bs, sha256)

    # r1 is cached (hashed), r2 uses delay_cache_blocks=True (unhashed).
    assert py_mgr.allocate_slots(py_r1, 32) is not None
    assert rs_mgr.allocate_slots(rs_r1, 32) is not None
    assert py_mgr.allocate_slots(py_r2, 32, delay_cache_blocks=True) is not None
    assert rs_mgr.allocate_slots(rs_r2, 32, delay_cache_blocks=True) is not None

    py_sum = py_mgr.get_blocks("r1") + py_mgr.get_blocks("r2")
    rs_sum = rs_mgr.get_blocks("r1") + rs_mgr.get_blocks("r2")

    assert (
        rs_sum.get_num_hashed_blocks_per_group()
        == py_sum.get_num_hashed_blocks_per_group()
        == (2,)
    )
    assert (
        rs_sum.get_unhashed_block_ids_all_groups()
        == py_sum.get_unhashed_block_ids_all_groups()
    )
    assert [b.ref_cnt for b in rs_sum.blocks[0]] == [
        b.ref_cnt for b in py_sum.blocks[0]
    ]
    assert [b.block_hash is not None for b in rs_sum.blocks[0]] == [
        True,
        True,
        False,
        False,
    ]

    # Adding with empty_kv_cache_blocks / new_empty also preserves metadata.
    rs_from_empty = rs_mgr.empty_kv_cache_blocks + rs_mgr.get_blocks("r1")
    assert rs_from_empty.get_num_hashed_blocks_per_group() == (2,)
    from vllm.v1.core.rust_kv_cache_manager import KVCacheBlockIds

    rs_empty = rs_sum.new_empty()
    assert isinstance(rs_empty, KVCacheBlockIds)
    assert rs_empty._block_lookup is rs_mgr.block_pool.blocks


def test_rust_manager_rejects_reclaim_callbacks():
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    mgr = RustKVCacheManager(
        kv_cache_config=_make_hybrid_kv_cache_config(bs, 4, ["full"]),
        max_model_len=128,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    mgr.reclaim_blocks = None
    with pytest.raises(NotImplementedError):
        mgr.reclaim_blocks = lambda req_id, deficit, avail: True


def test_rust_manager_releases_its_native_core():
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    mgr = RustKVCacheManager(
        kv_cache_config=_make_hybrid_kv_cache_config(bs, 4, ["full"]),
        max_model_len=128,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    # The lazy block list holds the native core.
    blocks = weakref.ref(mgr.block_pool.blocks)
    del mgr
    gc.collect()
    assert blocks() is None


def test_rust_failed_free_does_not_recycle_req_id():
    """Verify an error during free() does not prematurely recycle ReqId into
    the freelist and corrupt subsequent requests."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, num_blocks=16, spec_types=["full", "mamba"])
    mgr = RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    initial_free = mgr._core.num_free_blocks

    r1 = make_request("r1", list(range(32)), bs, sha256)
    assert mgr.allocate_slots(r1, 32) is not None
    r1_blocks_before = mgr.get_block_ids("r1")

    # Pass an invalid (non-sized) block_hashes object so prepare_free fails
    # before manager release.
    with pytest.raises(TypeError):
        mgr._core.free("r1", object(), 32, 32, 0, True)

    # r1 must still be intact and its ReqId must NOT be recycled to r2.
    assert mgr.get_block_ids("r1") == r1_blocks_before
    r2 = make_request("r2", list(range(100, 132)), bs, sha256)
    assert mgr.allocate_slots(r2, 32) is not None
    assert mgr.get_block_ids("r1") == r1_blocks_before
    assert mgr.get_block_ids("r2") != r1_blocks_before

    # Retrying free on both requests releases every block cleanly.
    mgr.free(r1)
    mgr.free(r2)
    assert mgr._core.num_free_blocks == initial_free


def test_rust_block_hash_errors_reach_the_caller_unchanged():
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    class HashReadError(Exception):
        pass

    class FailingHashes:
        def __len__(self):
            return 1

        def __getitem__(self, idx):
            raise HashReadError(f"hash {idx} is unavailable")

    bs = 16
    cfg = _make_hybrid_kv_cache_config(bs, num_blocks=16, spec_types=["full"])
    mgr = RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    with pytest.raises(HashReadError, match="^hash 0 is unavailable$"):
        mgr._core.match_prefix(FailingHashes(), bs)


def test_rust_allocate_slots_exercises_all_request_contract_fields():
    """Exercise every KVCacheRequest field read across the Python/Rust boundary
    (request_id, num_computed_tokens, num_prompt_tokens, num_in_flight_tokens,
    num_tokens, block_hashes, shared_prefix_boundary) plus Python-side
    watermark status handling against real Request objects."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16

    def run(mgr_cls):
        cfg = _make_hybrid_kv_cache_config(
            bs, num_blocks=32, spec_types=["full", "sliding_window", "mamba"]
        )
        cfg.prefix_cache_retention_interval = 0
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
            watermark=0.25,  # 8 watermark blocks out of 32 (31 usable)
        )

        # Warm and hold blocks with a running request so watermark gating trips
        # on WAITING/PREEMPTED requests when has_scheduled_reqs=True.
        r0 = make_request("r0", list(range(64)), bs, sha256)
        r0.status = RequestStatus.RUNNING
        assert mgr.allocate_slots(r0, 64, has_scheduled_reqs=False) is not None
        r0.num_computed_tokens = 64

        r1 = make_request("r1", list(range(100, 164)), bs, sha256)
        r1.shared_prefix_boundary = 32
        r1.status = RequestStatus.WAITING
        # Occupy enough blocks via r_pad so r1 fits without watermark but not with it.
        r_pad = make_request("r_pad", list(range(200, 248)), bs, sha256)
        r_pad.status = RequestStatus.RUNNING
        assert mgr.allocate_slots(r_pad, 48, has_scheduled_reqs=False) is not None
        r_pad.num_computed_tokens = 48

        # r1 needs full_sequence_must_fit=True across 3 groups + watermark(6).
        free_before_gate = mgr.block_pool.get_num_free_blocks()
        waiting_blocked = mgr.allocate_slots(
            r1, 32, full_sequence_must_fit=True, has_scheduled_reqs=True
        )
        r1.status = RequestStatus.PREEMPTED
        preempted_blocked = mgr.allocate_slots(
            r1, 32, full_sequence_must_fit=True, has_scheduled_reqs=True
        )

        # Without scheduled reqs (or once RUNNING), watermark does not apply.
        r1.status = RequestStatus.WAITING
        chunk1 = mgr.allocate_slots(
            r1, 32, full_sequence_must_fit=True, has_scheduled_reqs=False
        )
        assert chunk1 is not None
        r1.status = RequestStatus.RUNNING
        r1.num_computed_tokens = 32
        r1.num_in_flight_tokens = 16

        # Second prefill chunk exercises remove_skipped_blocks (num_in_flight_tokens),
        # Mamba prefill checkpoints, and caching with shared_prefix_boundary.
        chunk2 = mgr.allocate_slots(
            r1, 32, full_sequence_must_fit=True, has_scheduled_reqs=True
        )
        assert chunk2 is not None
        r1.num_computed_tokens = 64
        r1.num_in_flight_tokens = 0
        r1.append_output_token_ids(999)

        # Steady-state decode step.
        decode = mgr.allocate_slots(r1, 1, has_scheduled_reqs=True)
        assert decode is not None

        result = (
            free_before_gate,
            waiting_blocked is None,
            preempted_blocked is None,
            tuple(len(g) for g in mgr.get_block_ids("r1")),
            mgr.estimate_cached_tokens(r1),
            mgr.block_pool.get_num_free_blocks(),
        )
        mgr.free(r1)
        mgr.free(r_pad)
        mgr.free(r0)
        return result, mgr.block_pool.get_num_free_blocks()

    py_out, py_free_after = run(KVCacheManager)
    rs_out, rs_free_after = run(RustKVCacheManager)
    assert rs_out == py_out
    assert rs_out[1] is True and rs_out[2] is True
    assert rs_free_after == py_free_after == 31


def test_rust_core_allocate_slots_typed_computed_blocks_contract():
    """Verify KVCacheManagerCore.allocate_slots rejects untyped new_computed_blocks
    with TypeError (no silent _view fallback), while RustKVCacheManager unwraps
    both NativeBlockView and plain KVCacheBlocks with full Python parity."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.rust_kv_cache_manager import (
        RustKVCacheManager,
        _NativeKVCacheBlocks,
    )

    bs = 16
    cfg = make_kv_cache_config(bs, num_blocks=128)
    kwargs = dict(
        kv_cache_config=cfg,
        max_model_len=2048,
        scheduler_block_size=bs,
        hash_block_size=bs,
        enable_caching=True,
    )
    py_mgr, rs_mgr = KVCacheManager(**kwargs), RustKVCacheManager(**kwargs)

    # Populate 40 cached blocks (> SMALL_ALLOC_LIST_LIMIT=32) so lookup
    # returns a _NativeKVCacheBlocks backed by NativeBlockView.
    prompt = list(range(40 * bs))
    for mgr in (py_mgr, rs_mgr):
        seed = make_request("seed", prompt, bs, sha256)
        assert mgr.allocate_slots(seed, seed.num_tokens) is not None
        mgr.free(seed)

    rs_req = make_request("c_view", prompt + [9999], bs, sha256)
    rs_computed, hit_tokens, _ = rs_mgr.get_computed_blocks(rs_req)
    assert hit_tokens == 40 * bs
    assert isinstance(rs_computed, _NativeKVCacheBlocks)

    class _DuckComputed:
        def __init__(self, view):
            self._view = view

        def get_block_ids(self):
            return [[1]]

    free_before = rs_mgr._core.num_free_blocks
    for bad in (
        rs_computed,
        rs_mgr.empty_kv_cache_blocks,
        KVCacheBlocks(rs_computed.blocks),
        _DuckComputed(rs_computed._view),
        object(),
    ):
        with pytest.raises(TypeError):
            rs_mgr._core.allocate_slots(
                rs_req,
                1,
                hit_tokens,
                bad,  # type: ignore[arg-type]
            )
    with pytest.raises(AttributeError):
        rs_mgr._core.allocate_slots(object(), 1)  # type: ignore[arg-type]
    assert rs_mgr._core.num_free_blocks == free_before

    # Both _NativeKVCacheBlocks (NativeBlockView fast path) and plain
    # KVCacheBlocks (get_block_ids path) succeed through RustKVCacheManager.
    py_req_view = make_request("c_view", prompt + [9999], bs, sha256)
    py_computed, py_hits, _ = py_mgr.get_computed_blocks(py_req_view)
    assert py_hits == hit_tokens
    py_alloc_a = py_mgr.allocate_slots(
        py_req_view, 1, py_hits, new_computed_blocks=py_computed
    )
    rs_alloc_a = rs_mgr.allocate_slots(
        rs_req, 1, hit_tokens, new_computed_blocks=rs_computed
    )
    assert py_alloc_a is not None and rs_alloc_a is not None
    assert len(rs_mgr.get_block_ids("c_view")[0]) == len(
        py_mgr.get_block_ids("c_view")[0]
    )

    py_req_plain = make_request("c_plain", prompt + [8888], bs, sha256)
    rs_req_plain = make_request("c_plain", prompt + [8888], bs, sha256)
    py_c2, py_h2, _ = py_mgr.get_computed_blocks(py_req_plain)
    rs_c2, rs_h2, _ = rs_mgr.get_computed_blocks(rs_req_plain)
    plain_blocks = KVCacheBlocks(rs_c2.blocks)
    assert not isinstance(plain_blocks, _NativeKVCacheBlocks)

    py_alloc_b = py_mgr.allocate_slots(
        py_req_plain, 1, py_h2, new_computed_blocks=py_c2
    )
    rs_alloc_b = rs_mgr.allocate_slots(
        rs_req_plain, 1, rs_h2, new_computed_blocks=plain_blocks
    )
    assert py_alloc_b is not None and rs_alloc_b is not None
    assert len(rs_mgr.get_block_ids("c_plain")[0]) == len(
        py_mgr.get_block_ids("c_plain")[0]
    )
    assert rs_mgr.block_pool.get_num_free_blocks() == (
        py_mgr.block_pool.get_num_free_blocks()
    )


@pytest.mark.parametrize("same_step_hits", [True, False])
def test_rust_sliding_window_same_step_hits_parity(same_step_hits: bool):
    """Parity for #70473: SlidingWindowManager(same_step_hits=False) defers
    same-step hits via defers_hit() and allocate_slots() until new_step_starts(),
    tracking physical block IDs so warm blocks remain immediately hittable."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    block_size = 16
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    prompt = list(range(3 * block_size + 5))

    def run(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=40,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["attn"], spec),
                new_kv_cache_group(
                    ["conv"],
                    sliding_window_layer(spec, 4, same_step_hits=same_step_hits),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=8192,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )

        # Step 1: producer caches prompt; consumer tries same-step hit.
        r0 = make_request("r0", prompt, block_size, sha256)
        r1 = make_request("r1", prompt, block_size, sha256)
        mgr.new_step_starts()
        b0, n0, _ = mgr.get_computed_blocks(r0)
        assert mgr.allocate_slots(r0, len(prompt), n0, b0) is not None
        b1, n1, _ = mgr.get_computed_blocks(r1)
        same_step_deferred = mgr.defers_hit(b1)
        same_step_alloc = mgr.allocate_slots(r1, len(prompt) - n1, n1, b1) is not None

        # Step 2: previous step's blocks are now warm.
        mgr.new_step_starts()
        b1_next, n1_next, _ = mgr.get_computed_blocks(r1)
        next_step_deferred = mgr.defers_hit(b1_next)
        if not same_step_alloc:
            next_step_alloc = (
                mgr.allocate_slots(r1, len(prompt) - n1_next, n1_next, b1_next)
                is not None
            )
        else:
            next_step_alloc = True

        # Same-step duplicate published in Step 2 must not defer warm hit.
        dup = make_request("dup", prompt, block_size, sha256)
        assert mgr.allocate_slots(dup, len(prompt)) is not None
        r2 = make_request("r2", prompt, block_size, sha256)
        b2, n2, _ = mgr.get_computed_blocks(r2)
        warm_deferred = mgr.defers_hit(b2)
        warm_alloc = mgr.allocate_slots(r2, len(prompt) - n2, n2, b2) is not None

        return (
            n1,
            same_step_deferred,
            same_step_alloc,
            next_step_deferred,
            next_step_alloc,
            warm_deferred,
            warm_alloc,
            mgr.block_pool.get_num_free_blocks(),
        )

    py_out = run(KVCacheManager)
    rs_out = run(RustKVCacheManager)
    assert rs_out == py_out
    assert rs_out[0] == 3 * block_size
    assert rs_out[1] is (not same_step_hits)
    assert rs_out[2] is same_step_hits
    assert rs_out[3] is False and rs_out[4] is True
    assert rs_out[5] is False and rs_out[6] is True


def test_rust_unmaterialized_partial_hit_and_mamba_parity():
    """Parity for #69899: unmaterialized block tracking prevents chained CoW
    copies by falling back to materialized partial blocks when present, defers
    partial hits when only an unmaterialized full-attention block exists, and
    keeps materialized decode/duplicate hits immediately usable."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def make_mgr(
        mgr_cls, dcp_world_size: int, hash_bs: int, full_bs: int, mamba_bs: int
    ):
        full_spec = AttentionSpec(
            block_size=full_bs, num_kv_heads=1, head_size=16, dtype=torch.float32
        )
        mamba_spec = MambaSpec(
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            block_size=mamba_bs,
        )
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["full"], full_spec),
                new_kv_cache_group(
                    ["mamba"],
                    mamba_spec,
                    MambaManager.config(
                        enable_prefix_caching=True,
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=16,
                    ),
                ),
            ],
            prefix_cache_retention_interval=0,
        )
        return mgr_cls(
            kv_cache_config=cfg,
            max_model_len=32768,
            scheduler_block_size=full_bs * dcp_world_size,
            hash_block_size=hash_bs,
            enable_caching=True,
            dcp_world_size=dcp_world_size,
        )

    # Scenario A1: DCP truncated partial hit falls back to materialized partial
    # block without chained CoW.
    # Scenario A2: When that materialized partial block is evicted and only an
    # unmaterialized full-attention block exists, the hit defers until
    # new_step_starts().
    def run_dcp(mgr_cls):
        def seed_mamba_1024(mgr):
            prefix_1024 = list(range(1024))
            req0 = make_request("req0", prefix_1024 + [9999], 128, sha256)
            cb0, nc0, _ = mgr.get_computed_blocks(req0)
            assert mgr.allocate_slots(req0, len(req0.all_token_ids), nc0, cb0)
            mgr.take_kv_cache_block_copies()
            _, ckpt_ret = mgr.take_mamba_prefill_checkpoints()
            mgr.free_blocks(ckpt_ret)
            mgr.free(req0)
            mgr.new_step_starts()
            b1 = mgr.block_pool.get_cached_block(
                req0.block_hashes[1024 // 128 - 1], [0]
            )
            assert b1 is not None
            return prefix_1024, b1[0].block_id

        mgr1 = make_mgr(
            mgr_cls, dcp_world_size=8, hash_bs=128, full_bs=896, mamba_bs=896
        )
        prefix_1024, b1_id = seed_mamba_1024(mgr1)
        shared_7500 = prefix_1024 + list(range(10000, 10000 + 6476))
        req1 = make_request(
            "req1", shared_7500 + list(range(20000, 20500)), 128, sha256
        )
        req2 = make_request(
            "req2", shared_7500 + list(range(30000, 30500)), 128, sha256
        )
        cb1, nc1, _ = mgr1.get_computed_blocks(req1)
        assert mgr1.allocate_slots(req1, len(req1.all_token_ids) - nc1, nc1, cb1)
        cb2, nc2, spb2 = mgr1.get_computed_blocks(req2)
        admitted_fallback = (
            mgr1.allocate_slots(req2, len(req2.all_token_ids) - nc2, nc2, cb2)
            is not None
        )
        copies, ret = mgr1.take_kv_cache_block_copies()
        src_ids = {c.src_block_id for c in copies}
        dst_ids = {c.dst_block_id for c in copies}
        no_chain = not (src_ids & dst_ids) and (b1_id in src_ids)
        mgr1.free_blocks(ret)

        mgr2 = make_mgr(
            mgr_cls, dcp_world_size=8, hash_bs=128, full_bs=896, mamba_bs=896
        )
        _, b1_id2 = seed_mamba_1024(mgr2)
        mgr2.evict_blocks({b1_id2})
        req3 = make_request(
            "req3", shared_7500 + list(range(40000, 40500)), 128, sha256
        )
        req4 = make_request(
            "req4", shared_7500 + list(range(50000, 50500)), 128, sha256
        )
        cb3, nc3, _ = mgr2.get_computed_blocks(req3)
        assert mgr2.allocate_slots(req3, len(req3.all_token_ids) - nc3, nc3, cb3)
        cb4, nc4, _ = mgr2.get_computed_blocks(req4)
        deferred_same_step = (
            mgr2.allocate_slots(req4, len(req4.all_token_ids) - nc4, nc4, cb4) is None
        )
        mgr2.new_step_starts()
        admitted_next_step = (
            mgr2.allocate_slots(req4, len(req4.all_token_ids) - nc4, nc4, cb4)
            is not None
        )
        copies2, ret2 = mgr2.take_kv_cache_block_copies()
        mgr2.free_blocks(ret2)
        return (
            nc1,
            nc2,
            spb2,
            admitted_fallback,
            no_chain,
            nc3,
            nc4,
            deferred_same_step,
            admitted_next_step,
            len(copies2),
        )

    py_dcp = run_dcp(KVCacheManager)
    rs_dcp = run_dcp(RustKVCacheManager)
    assert rs_dcp == py_dcp
    assert rs_dcp[3] is True and rs_dcp[4] is True
    assert rs_dcp[5] == 0 and rs_dcp[6] == 1024
    assert rs_dcp[7] is True and rs_dcp[8] is True and rs_dcp[9] > 0

    # Scenario B: same-step duplicate under identical hash does not defer a
    # materialized Step 1 Mamba hit.
    def run_mamba_dup(mgr_cls):
        mgr = make_mgr(mgr_cls, dcp_world_size=1, hash_bs=16, full_bs=16, mamba_bs=16)
        tokens = list(range(33))
        r0 = make_request("r0", tokens, 16, sha256)
        cb0, nc0, _ = mgr.get_computed_blocks(r0)
        assert mgr.allocate_slots(r0, len(tokens), nc0, cb0) is not None
        mgr.new_step_starts()

        r1 = make_request("r1", tokens, 16, sha256)
        assert mgr.allocate_slots(r1, len(tokens)) is not None

        r2 = make_request("r2", tokens, 16, sha256)
        cb2, nc2, _ = mgr.get_computed_blocks(r2)
        admitted = mgr.allocate_slots(r2, len(tokens) - nc2, nc2, cb2) is not None
        return nc2, admitted, mgr.block_pool.get_num_free_blocks()

    assert run_mamba_dup(RustKVCacheManager) == run_mamba_dup(KVCacheManager)


@pytest.mark.parametrize("chunks", [(100,), (13, 51, 36), (64, 36)])
def test_rust_sparse_sliding_window_parity(chunks: tuple[int, ...]):
    """Parity for #74292: SparseSlidingWindowManager chunked prefill,
    shared-prefix junction, resume from backed tail, external load, and
    capped-admission same-step deferral."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.v1.core.rust_kv_cache_manager import (
        RustKVCacheManager,
        create_rust_kv_cache_manager,
    )

    spec = {"num_kv_heads": 1, "head_size": 1, "dtype": torch.float32}

    def make_mgr(mgr_cls, *, same_step_hits: bool = True):
        cfg = KVCacheConfig(
            num_blocks=200,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec)),
                new_kv_cache_group(
                    ["conv"],
                    SparseSlidingWindowManager.layer_config(
                        AttentionSpec(block_size=4, **spec),
                        sliding_window=4,
                        same_step_hits=same_step_hits,
                        max_in_flight_steps=2,
                    ),
                ),
            ],
            prefix_cache_retention_interval=0,
        )
        assert RustKVCacheManager.is_supported(cfg)
        return mgr_cls(
            kv_cache_config=cfg,
            max_model_len=8192,
            scheduler_block_size=16,
            hash_block_size=4,
            enable_caching=True,
        )

    def prefill(mgr, req, chunk_sizes, computed_blocks=None, num_hit=0):
        start = num_hit
        for step_tokens in chunk_sizes:
            res = mgr.allocate_slots(
                req,
                step_tokens,
                num_hit if start == num_hit else 0,
                computed_blocks if start == num_hit else None,
                full_sequence_must_fit=True,
            )
            assert res is not None
            start += step_tokens
            req.num_computed_tokens = start
        conv_ids = mgr.get_block_ids(req.request_id)[1]
        return [i for i, bid in enumerate(conv_ids) if bid != 0]

    def run(mgr_cls):
        mgr = make_mgr(mgr_cls)
        req0 = make_request("0", list(range(100)), 4, sha256)
        cb0, _, _ = mgr.get_computed_blocks(req0)
        backed0 = prefill(mgr, req0, chunks, cb0)
        mgr.free(req0)

        # Follower hits 96 and resumes from backed tail.
        follower = make_request("1", list(range(140)), 4, sha256)
        cb_f, hit_f, _ = mgr.get_computed_blocks(follower)
        backed_f = prefill(mgr, follower, (44,), cb_f, num_hit=hit_f)
        mgr.free(follower)

        # Shared-prefix junction at 64.
        req_j = make_request("j", list(range(70)) + [999] * 40, 4, sha256)
        cb_j, hit_j, spb_j = mgr.get_computed_blocks(req_j)
        req_j.shared_prefix_boundary = spb_j
        backed_j = prefill(mgr, req_j, (110,), cb_j)
        mgr.free(req_j)
        req_j2 = make_request("j2", list(range(70)) + [888] * 40, 4, sha256)
        _, hit_j2, _ = mgr.get_computed_blocks(req_j2)

        # External KV load backs the rows before its hit.
        ext = make_request("ext", list(range(164)), 4, sha256)
        free_before_ext = mgr.block_pool.get_num_free_blocks()
        assert mgr.allocate_slots(ext, 100, num_external_computed_tokens=64) is not None
        backed_ext = [
            i for i, bid in enumerate(mgr.get_block_ids("ext")[1]) if bid != 0
        ]
        ext_delta = free_before_ext - mgr.block_pool.get_num_free_blocks()
        mgr.free(ext)

        return (
            backed0,
            hit_f,
            backed_f,
            hit_j,
            spb_j,
            backed_j,
            hit_j2,
            backed_ext,
            ext_delta,
            mgr.block_pool.get_num_free_blocks(),
        )

    py_out = run(KVCacheManager)
    rs_out = run(RustKVCacheManager)
    assert rs_out == py_out
    assert rs_out[1] == 96
    assert rs_out[4] == 64 and rs_out[6] == 64
    assert rs_out[7] == [15, 39, 40]
    if chunks == (64, 36):
        assert rs_out[0] == [15, 23, 24]

    # Capped admission with same_step_hits=False defers same-step hit.
    mgr_defer = create_rust_kv_cache_manager(
        kv_cache_config=KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["full"], AttentionSpec(block_size=16, **spec)),
                new_kv_cache_group(
                    ["conv"],
                    SparseSlidingWindowManager.layer_config(
                        AttentionSpec(block_size=4, **spec),
                        sliding_window=4,
                        same_step_hits=False,
                        max_in_flight_steps=2,
                    ),
                ),
            ],
            prefix_cache_retention_interval=0,
        ),
        max_model_len=8192,
        scheduler_block_size=16,
        hash_block_size=4,
        enable_caching=True,
    )
    assert isinstance(mgr_defer, RustKVCacheManager)
    p = make_request("p", list(range(100)), 4, sha256)
    c = make_request("c", list(range(100)), 4, sha256)
    assert mgr_defer.allocate_slots(p, 100, full_sequence_must_fit=True) is not None
    cb_c, hit_c, _ = mgr_defer.get_computed_blocks(c)
    assert hit_c == 96
    assert mgr_defer.defers_hit(cb_c) is True
    assert (
        mgr_defer.allocate_slots(c, 4, hit_c, cb_c, full_sequence_must_fit=True) is None
    )
    mgr_defer.new_step_starts()
    assert mgr_defer.defers_hit(cb_c) is False
    assert (
        mgr_defer.allocate_slots(c, 4, hit_c, cb_c, full_sequence_must_fit=True)
        is not None
    )


def test_rust_kv_cache_events_full_lifecycle_parity():
    """Side-by-side parity for KV cache events across BlockStored, eviction
    BlockRemoved, explicit evict_blocks, AllBlocksCleared, LoRA, session_id,
    multimodal extra_keys, and lookahead_token_ids."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.distributed.kv_events import AllBlocksCleared, BlockRemoved, BlockStored
    from vllm.lora.request import LoRARequest
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    block_size = 16
    blocks_to_cache = 3
    lora_req = LoRARequest(lora_name="lora_a", lora_int_id=7, lora_path="/tmp/a")

    def run(mgr_cls):
        cfg = make_kv_cache_config(block_size, num_blocks=blocks_to_cache + 2)
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            num_hash_lookahead_tokens=2,
            enable_caching=True,
            enable_kv_cache_events=True,
        )

        # Store with LoRA, session_id, MM feature, and lookahead tokens.
        num_tokens = block_size * blocks_to_cache + 2
        r0 = make_request(
            "r0",
            list(range(num_tokens)),
            block_size,
            sha256,
            num_hash_lookahead_tokens=2,
            lora_request=lora_req,
            session_id="sess-1",
            mm_positions=[PlaceholderRange(offset=4, length=6)],
            mm_hashes=["img-hash-0"],
        )
        assert mgr.allocate_slots(r0, num_tokens) is not None
        ev_store = mgr.take_events()
        assert mgr.take_events() == []
        assert len(mgr.block_pool.kv_event_queue) == 0

        # Free and reallocate with a different prompt to force LRU eviction
        # (BlockRemoved events must precede the new BlockStored event).
        mgr.free(r0)
        r1 = make_request(
            "r1",
            list(range(1000, 1000 + num_tokens)),
            block_size,
            sha256,
            num_hash_lookahead_tokens=2,
        )
        assert mgr.allocate_slots(r1, r1.num_tokens) is not None
        ev_evict_and_store = mgr.take_events()

        # Explicit evict_blocks emits BlockRemoved.
        r1_first_bid = mgr.get_block_ids("r1")[0][0]
        mgr.evict_blocks({r1_first_bid})
        ev_explicit_evict = mgr.take_events()

        # Reset emits AllBlocksCleared (only when all blocks are free).
        assert mgr.reset_prefix_cache() is False
        assert mgr.take_events() == []
        mgr.free(r1)
        assert mgr.reset_prefix_cache() is True
        ev_reset = mgr.take_events()

        # Disabled events emit nothing.
        mgr_off = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
            enable_kv_cache_events=False,
        )
        r_off = make_request("r_off", list(range(32)), block_size, sha256)
        assert mgr_off.allocate_slots(r_off, 32) is not None
        mgr_off.free(r_off)
        assert mgr_off.reset_prefix_cache() is True
        assert mgr_off.take_events() == []

        return ev_store, ev_evict_and_store, ev_explicit_evict, ev_reset

    py_out = run(KVCacheManager)
    rs_out = run(RustKVCacheManager)
    assert rs_out == py_out
    ev_store, ev_evict_and_store, ev_explicit_evict, ev_reset = rs_out
    assert len(ev_store) == 1 and isinstance(ev_store[0], BlockStored)
    assert ev_store[0].lora_id == 7 and ev_store[0].session_id == "sess-1"
    assert ev_store[0].extra_keys is not None
    assert ev_store[0].lookahead_token_ids is not None
    assert all(isinstance(e, BlockRemoved) for e in ev_evict_and_store[:-1])
    assert isinstance(ev_evict_and_store[-1], BlockStored)
    assert len(ev_explicit_evict) == 1 and isinstance(
        ev_explicit_evict[0], BlockRemoved
    )
    assert len(ev_reset) == 1 and isinstance(ev_reset[0], AllBlocksCleared)


def test_rust_kv_cache_events_hybrid_partial_and_full_report_parity():
    """Side-by-side parity for hybrid multi-group KV cache events (group_idx,
    kv_cache_spec_kind, sliding_window, partial-block store & promotion
    remove-then-store, Mamba free decode-resume / null-slot skip) and
    `kv_cache_report_mode='full'` with DCP effective block size."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm.distributed.kv_events import BlockRemoved, BlockStored
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    # 1. Hybrid full (bs=64) + Mamba (bs=16) with partial hash hits,
    # partial -> full promotion (BlockRemoved then BlockStored), and Mamba free.
    def run_hybrid_partial(mgr_cls):
        cfg = _make_hybrid_kv_cache_config(
            16, num_blocks=128, spec_types=["full", "mamba"]
        )
        _replace_group(cfg, 0, block_size=64)
        _replace_group(cfg, 1, block_size=64)
        cfg.prefix_cache_retention_interval = 0
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=64,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        assert mgr.enable_partial_hash_hits is True

        # Prompt of 35 tokens -> partial block at 32 in full-attn (bs=64) +
        # full blocks in Mamba (bs=16).
        r0 = make_request("r0", list(range(35)), 16, sha256)
        assert mgr.allocate_slots(r0, 35) is not None
        r0.num_computed_tokens = 35
        ev_prefill = mgr.take_events()

        # Decode past 64 tokens -> promotes full-attn block 0 from partial@32
        # to full@64 (emits BlockRemoved for partial, then BlockStored for full).
        for tok in range(1000, 1030):
            r0.append_output_token_ids(tok)
            assert mgr.allocate_slots(r0, 1) is not None
            r0.num_computed_tokens += 1
        ev_promote = mgr.take_events()
        mgr.free(r0)
        ev_free = mgr.take_events()
        return ev_prefill, ev_promote, ev_free

    py_hyb = run_hybrid_partial(KVCacheManager)
    rs_hyb = run_hybrid_partial(RustKVCacheManager)
    assert rs_hyb == py_hyb
    assert any(isinstance(e, BlockRemoved) for e in rs_hyb[1])
    assert any(isinstance(e, BlockStored) for e in rs_hyb[1])

    # 2. Three-group hybrid (full + SWA + Mamba) per-group event metadata.
    def run_three_group_meta(mgr_cls):
        cfg = _make_hybrid_kv_cache_config(
            16, num_blocks=64, spec_types=["full", "sliding_window", "mamba"]
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=1024,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        r = make_request("r_meta", list(range(32)), 16, sha256)
        assert mgr.allocate_slots(r, 32) is not None
        return mgr.take_events()

    py_meta = run_three_group_meta(KVCacheManager)
    rs_meta = run_three_group_meta(RustKVCacheManager)
    assert rs_meta == py_meta
    assert {
        (e.group_idx, e.kv_cache_spec_kind, e.kv_cache_spec_sliding_window)
        for e in rs_meta
        if isinstance(e, BlockStored)
    } == {
        (0, "full_attention", None),
        (1, "sliding_window", 32),
        (2, "mamba", None),
    }

    # 3. `kv_cache_report_mode == "full"` with DCP effective block size.
    def run_dcp_full_report(mgr_cls):
        phys_bs = 64
        dcp = 8
        eff_bs = phys_bs * dcp
        mgr = mgr_cls(
            kv_cache_config=make_kv_cache_config(phys_bs, num_blocks=8),
            max_model_len=8192,
            scheduler_block_size=eff_bs,
            hash_block_size=eff_bs,
            enable_caching=True,
            enable_kv_cache_events=True,
            dcp_world_size=dcp,
        )
        tokens = list(range(2 * eff_bs))
        prime = make_request("prime", tokens, eff_bs, sha256)
        assert mgr.allocate_slots(prime, len(tokens)) is not None
        ev_prime = mgr.take_events()
        mgr.free(prime)

        trigger = make_request("trigger", tokens, eff_bs, sha256)
        trigger.kv_cache_report_mode = "full"
        mgr.get_computed_blocks(trigger)
        ev_full_report = mgr.take_events()
        return ev_prime, ev_full_report

    py_dcp = run_dcp_full_report(KVCacheManager)
    rs_dcp = run_dcp_full_report(RustKVCacheManager)
    assert rs_dcp == py_dcp
    assert len(rs_dcp[1]) == 1 and isinstance(rs_dcp[1][0], BlockStored)
    assert rs_dcp[1][0].block_size == 64 * 8


def test_rust_kv_cache_manager_env_modes(monkeypatch):
    """VLLM_USE_RUST_KV_CACHE_MANAGER follows 0 (Python), 1 (force Rust), auto."""
    pytest.importorskip("vllm._rust_kv_cache")
    from vllm import envs
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "0")
    assert envs.VLLM_USE_RUST_KV_CACHE_MANAGER is False
    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1")
    assert envs.VLLM_USE_RUST_KV_CACHE_MANAGER is True
    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "auto")
    assert envs.VLLM_USE_RUST_KV_CACHE_MANAGER is None

    host_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["host"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float32,
                ),
                host_resident=True,
            )
        ],
    )
    base = create_scheduler(block_size=16, enable_prefix_caching=True)

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "auto")
    sched_auto = Scheduler(
        vllm_config=base.vllm_config,
        kv_cache_config=host_cfg,
        structured_output_manager=base.structured_output_manager,
        block_size=16,
    )
    assert type(sched_auto.kv_cache_manager) is KVCacheManager

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1")
    with pytest.raises(ValueError, match="host-resident"):
        Scheduler(
            vllm_config=base.vllm_config,
            kv_cache_config=host_cfg,
            structured_output_manager=base.structured_output_manager,
            block_size=16,
        )

    std_cfg = _make_hybrid_kv_cache_config(16, num_blocks=32, spec_types=["full"])
    sched_forced = Scheduler(
        vllm_config=base.vllm_config,
        kv_cache_config=std_cfg,
        structured_output_manager=base.structured_output_manager,
        block_size=16,
    )
    assert isinstance(sched_forced.kv_cache_manager, RustKVCacheManager)


def test_rust_scheduler_output_ndarray_contract_with_connectors(monkeypatch):
    """Scheduler emits packed int32 NumPy block IDs on a single unified path,
    and scheduler-side KV connectors + __setstate__ consume them cleanly."""
    pytest.importorskip("vllm._rust_kv_cache")

    from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.hf3fs_connector import (
        HF3FSKVConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.hf3fs.utils.common import (
        RequestSchedulingState,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
        RequestTracker as MooncakeRequestTracker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.umbp.data import (
        RequestTracker as UMBPRequestTracker,
    )
    from vllm.v1.core.sched.output import NewRequestData, to_block_id_list

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1")
    sched = create_scheduler(
        block_size=16,
        enable_prefix_caching=True,
        max_num_batched_tokens=560,
        max_num_seqs=4,
        num_blocks=256,
    )
    # 1. 40-token prompt (reproduces HF3FS / LMCache native tuple.copy() failure)
    # 2. 1120-token chunked prefill (> 32 blocks per chunk, reproduces
    #    MooncakeStore ndarray .extend() and ambiguous truth value failures).
    short_req = make_request("r_short", list(range(40)), 16, sha256)
    sched.add_request(short_req)
    out_short = sched.schedule()
    short_data = out_short.scheduled_new_reqs[0]
    assert isinstance(short_data.block_ids[0], np.ndarray)

    # __setstate__ / untrack_long_lists skips ndarray cleanly.
    restored = NewRequestData.__new__(NewRequestData)
    restored.__setstate__(short_data.__dict__.copy())
    assert np.array_equal(restored.block_ids[0], short_data.block_ids[0])

    long_req = make_request("r_long", list(range(1120)), 16, sha256)
    sched.add_request(long_req)
    out1 = sched.schedule()
    out2 = sched.schedule()
    long_new = out1.scheduled_new_reqs[0]
    long_idx = out2.scheduled_cached_reqs.req_ids.index("r_long")
    long_cached = out2.scheduled_cached_reqs.new_block_ids[long_idx]
    assert isinstance(long_new.block_ids[0], np.ndarray)
    assert long_cached is not None and isinstance(long_cached[0], np.ndarray)
    expected_long = long_new.block_ids[0].tolist() + long_cached[0].tolist()

    # HF3FS: new request init + chunked update.
    hf3fs_sched = HF3FSKVConnector.__new__(HF3FSKVConnector)
    hf3fs_state = RequestSchedulingState(request_id="r_long", token_ids=[])
    hf3fs_sched._initialize_state_from_new_request(hf3fs_state, long_new, 528)
    hf3fs_state.update_tokens_and_blocks(list(range(528, 1056)), long_cached)
    assert hf3fs_state.allocated_block_ids == expected_long
    assert all(type(b) is int for b in hf3fs_state.allocated_block_ids)

    # LMCache (use_native=True): optional dependency; verify when installed.
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration.vllm_v1_adapter import (  # noqa: E501
            RequestTracker as LMCacheRequestTracker,
        )
    except ImportError:
        pass
    else:
        lmc_tracker = LMCacheRequestTracker.from_new_request(
            new_request=long_new,
            num_tokens_to_compute=528,
            lmcache_cached_tokens=0,
            skip_save=False,
            tmp_disagg_tracker={},
        )
        lmc_tracker.update(list(range(528, 1056)), long_cached)
        assert lmc_tracker.allocated_block_ids == expected_long
        assert all(type(b) is int for b in lmc_tracker.allocated_block_ids)

    # MooncakeStore: new request init + chunked update.
    mc_tracker = MooncakeRequestTracker(
        req_id="r_long",
        token_len=528,
        allocated_block_ids=(to_block_id_list(long_new.block_ids[0]),),
    )
    mc_tracker.update(long_cached)
    assert mc_tracker.allocated_block_ids[0] == expected_long
    assert all(type(b) is int for b in mc_tracker.allocated_block_ids[0])

    # UMBP: multi-step update_blocks on ndarray.
    umbp_tracker = UMBPRequestTracker()
    umbp_tracker.update_blocks(long_new.block_ids)
    umbp_tracker.update_blocks(long_cached)
    assert umbp_tracker.block_ids[0] == expected_long
    assert all(type(b) is int for b in umbp_tracker.block_ids[0])

    # yield_req_data normalizes to pure tuple[list[int], ...] for NIXL / offload.
    yielded = dict(
        (req_id, (groups, full)) for req_id, groups, full in yield_req_data(out1)
    )
    groups, full = yielded["r_long"]
    assert full is True and groups is not None
    assert isinstance(groups[0], list) and all(type(b) is int for b in groups[0])
    assert groups[0] == long_new.block_ids[0].tolist()


@pytest.mark.parametrize(
    "test_name",
    [
        # Allocation failures
        "test_prefill_not_enough_free_blocks_with_computed_blocks",
        "test_can_fit_full_sequence_full_attention_still_gates_oversized",
        # Block eviction & free-queue ordering
        "test_evict",
        "test_computed_blocks_not_evicted",
        "test_hash_block_correct_reuse",
        "test_swa_free_split_keeps_cached_tail_ahead_of_scratch",
        # Cross-group allocation & hybrid models
        "test_prefill_hybrid_model_hash_lookahead",
        "test_cache_blocks_multi_group",
        "test_hybrid_cache_blocks_clamped_to_lcm",
        "test_prefill_hybrid_model_mamba_align",
        "test_hybrid_cache_mamba_align_shared_prefix_detection",
        "test_hybrid_model_mamba_align_with_dynamic_draft_tokens",
        "test_mamba_align_siblings_hit_committed_boundary_in_one_step",
        "test_prefill_plp",
        # Core prefix-caching lifecycle & KV events
        "test_decode",
        "test_extend_cached_prefix",
        "test_mm_prefix_caching",
        "test_cache_key_salting",
        "test_basic_prefix_caching_disabled",
        "test_emit_cached_block_events",
        "test_emit_cached_block_events_disabled",
        "test_emit_cached_block_events_zero_cached",
        "test_block_stored_event_session_id",
        "test_null_parent_block_hash",
    ],
)
def test_prefix_caching_suite_on_rust_manager(monkeypatch, test_name: str):
    """Run existing prefix-caching tests directly against RustKVCacheManager."""
    pytest.importorskip("vllm._rust_kv_cache")
    from tests.v1.core import test_prefix_caching as tpc
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    monkeypatch.setattr(tpc, "KVCacheManager", RustKVCacheManager)
    getattr(tpc, test_name)()
