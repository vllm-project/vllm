# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parity and contract tests for `RustKVCacheManager` (`vllm._rust_kv_cache`)."""

import copy
import gc
import importlib.util
import random
import sysconfig
import weakref
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch

import vllm._rust_kv_cache  # noqa: F401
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
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    get_request_block_hasher,
    init_none_hash,
)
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


def test_rust_full_attention_manager_matches_public_prefix_cache_contract():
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
    mid-batch OOM preemption fallback, and packed array('i') worker handoff."""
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
                    assert all(
                        isinstance(g, array) and g.typecode == "i"
                        for g in nr.packed_block_ids
                    )
                    assert nr.block_ids == tuple(
                        g.tolist() for g in nr.packed_block_ids
                    )
                    assert "_block_id_lists" not in nr.__getstate__()
                    restored = copy.deepcopy(nr)
                    assert restored.packed_block_ids == nr.packed_block_ids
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
        mgr.free_blocks(popped)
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

    # Scenario C: block_pool.is_block_unmaterialized and OffloadingConnector's
    # bind_kv_cache_manager cached_block_ids callback match Python parity.
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    class _RecorderScheduler:
        def __init__(self) -> None:
            self.cached_block_ids = None

        def bind_core_block_ids(self, fn) -> None:
            self.core_block_ids = fn

        def bind_cached_block_ids(self, fn) -> None:
            self.cached_block_ids = fn

    def run_offload_callback(mgr_cls):
        mgr = make_mgr(mgr_cls, dcp_world_size=1, hash_bs=16, full_bs=16, mamba_bs=16)
        connector = OffloadingConnector.__new__(OffloadingConnector)
        recorder = _RecorderScheduler()
        connector.connector_scheduler = recorder
        connector.bind_kv_cache_manager(mgr)
        assert recorder.cached_block_ids is not None

        tokens = list(range(33))
        req = make_request("r_offload", tokens, 16, sha256)
        assert mgr.allocate_slots(req, len(tokens)) is not None
        # Mamba caches the latest aligned prefill checkpoint (32 tokens -> index 1).
        block_hash = req.block_hashes[1]

        cached_same_step = mgr.block_pool.get_cached_block(block_hash, [0, 1])
        assert cached_same_step is not None
        unmat_same_step = [
            mgr.block_pool.is_block_unmaterialized(b) for b in cached_same_step
        ]
        null_unmat = mgr.block_pool.is_block_unmaterialized(mgr.block_pool.null_block)
        cb_same_step = recorder.cached_block_ids(block_hash, [0, 1])

        mgr.new_step_starts()
        unmat_next_step = [
            mgr.block_pool.is_block_unmaterialized(b) for b in cached_same_step
        ]
        cb_next_step = recorder.cached_block_ids(block_hash, [0, 1])

        # Verify reset_prefix_cache clears unmaterialized tracking as well.
        req2 = make_request("r_reset", list(range(100, 133)), 16, sha256)
        assert mgr.allocate_slots(req2, len(req2.all_token_ids)) is not None
        cached_req2 = mgr.block_pool.get_cached_block(req2.block_hashes[1], [0, 1])
        assert cached_req2 is not None
        unmat_before_reset = [
            mgr.block_pool.is_block_unmaterialized(b) for b in cached_req2
        ]
        _, ckpt_ret = mgr.take_mamba_prefill_checkpoints()
        mgr.free_blocks(ckpt_ret)
        mgr.free(req)
        mgr.free(req2)
        assert mgr.reset_prefix_cache() is True
        unmat_after_reset = [
            mgr.block_pool.is_block_unmaterialized(b) for b in cached_req2
        ]
        return (
            unmat_same_step,
            null_unmat,
            cb_same_step,
            unmat_next_step,
            cb_next_step,
            unmat_before_reset,
            unmat_after_reset,
        )

    py_cb = run_offload_callback(KVCacheManager)
    rs_cb = run_offload_callback(RustKVCacheManager)
    assert rs_cb == py_cb
    assert rs_cb[0] == [True, True]
    assert rs_cb[1] is False
    assert rs_cb[2] is None
    assert rs_cb[3] == [False, False]
    assert rs_cb[4] is not None and len(rs_cb[4]) == 2
    assert rs_cb[5] == [True, True]
    assert rs_cb[6] == [False, False]


def test_rust_connector_encapsulation_helpers_parity():
    """Parity for #75614: get_cached_block_id, is_block_unmaterialized,
    get_block_hash_info (including secondary aliases), iter_free_block_hashes,
    and deprioritize_block_ids."""
    from vllm.v1.core.kv_cache_manager import BlockHashInfo
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def make_mgr(mgr_cls):
        full_spec = AttentionSpec(
            block_size=32, num_kv_heads=1, head_size=16, dtype=torch.float32
        )
        mamba_spec = MambaSpec(shapes=((1, 1),), dtypes=(torch.float32,), block_size=32)
        cfg = KVCacheConfig(
            num_blocks=16,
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
            max_model_len=512,
            scheduler_block_size=32,
            hash_block_size=16,
            enable_caching=True,
        )

    def normalize(info: BlockHashInfo):
        return (
            info.block_id,
            info.block_hash,
            frozenset(info.secondary_hashes),
            info.num_tokens,
        )

    def run(mgr_cls):
        mgr = make_mgr(mgr_cls)
        tokens_64 = list(range(64))
        r1 = make_request("r1", tokens_64, 16, sha256)
        assert mgr.allocate_slots(r1, 64) is not None
        _, ckpt1 = mgr.take_mamba_prefill_checkpoints()
        mgr.free_blocks(ckpt1)

        fa_blk0 = mgr.get_cached_block_id(r1.block_hashes[1], 0)
        fa_blk1 = mgr.get_cached_block_id(r1.block_hashes[3], 0)
        miss_blk = mgr.get_cached_block_id(b"missing-hash", 0)
        assert fa_blk0 is not None and fa_blk1 is not None
        unmat_same_step = (
            mgr.is_block_unmaterialized(0),
            mgr.is_block_unmaterialized(fa_blk0),
            mgr.is_block_unmaterialized(fa_blk1),
        )
        mgr.new_step_starts()
        unmat_next_step = (
            mgr.is_block_unmaterialized(fa_blk0),
            mgr.is_block_unmaterialized(fa_blk1),
        )

        # Free r1 so its cached blocks sit in the free queue, then allocate r2
        # with a 48-token prefix that shares fa_blk0 and attaches a partial
        # secondary hash at token 48 onto fa_blk1 (already hashed at 64).
        mgr.free(r1)
        r2 = make_request("r2", tokens_64[:48] + [999], 16, sha256)
        cb2, nc2, _ = mgr.get_computed_blocks(r2)
        assert mgr.allocate_slots(r2, len(r2.all_token_ids) - nc2, nc2, cb2) is not None
        _, ckpt2 = mgr.take_mamba_prefill_checkpoints()
        mgr.free_blocks(ckpt2)
        mgr.new_step_starts()
        mgr.free(r2)

        # Also leave one unhashed block in-use and one unhashed block freed.
        r_active = make_request("r_active", list(range(200, 210)), 16, sha256)
        assert mgr.allocate_slots(r_active, 10) is not None
        active_bid = mgr.get_block_ids(r_active.request_id)[0][0]

        r_unhashed = make_request("r_unhashed", list(range(300, 310)), 16, sha256)
        assert mgr.allocate_slots(r_unhashed, 10) is not None
        unhashed_bid = mgr.get_block_ids(r_unhashed.request_id)[0][0]
        mgr.free(r_unhashed)

        alias_bid = mgr.get_cached_block_id(r2.block_hashes[2], 0)
        assert alias_bid == fa_blk1

        null_info = normalize(mgr.get_block_hash_info(0))
        unhashed_info = normalize(mgr.get_block_hash_info(unhashed_bid))
        primary_info = normalize(mgr.get_block_hash_info(fa_blk0))
        alias_info = normalize(mgr.get_block_hash_info(fa_blk1))

        empty_iter = list(mgr.iter_free_block_hashes(0))
        neg_iter = list(mgr.iter_free_block_hashes(-2))
        partial_iter = [normalize(x) for x in mgr.iter_free_block_hashes(3)]
        full_before = [normalize(x) for x in mgr.iter_free_block_hashes(100)]

        # Deprioritize a mixed iterable: null, unhashed free, in-use, and
        # the later cached free block. Only the cached free block should move.
        mgr.deprioritize_block_ids(
            bid for bid in (0, unhashed_bid, active_bid, fa_blk0)
        )
        full_after = [normalize(x) for x in mgr.iter_free_block_hashes(100)]
        mgr.free(r_active)
        return (
            fa_blk0,
            fa_blk1,
            miss_blk,
            mgr.has_cached_block(r1.block_hashes[1], 0),
            mgr.has_cached_block(b"missing-hash", 0),
            unmat_same_step,
            unmat_next_step,
            null_info,
            unhashed_info,
            primary_info,
            alias_info,
            empty_iter,
            neg_iter,
            partial_iter,
            full_before,
            full_after,
        )

    py_out = run(KVCacheManager)
    rs_out = run(RustKVCacheManager)
    assert rs_out == py_out
    assert rs_out[2] is None and rs_out[3] is True and rs_out[4] is False
    assert rs_out[5] == (False, True, True) and rs_out[6] == (False, False)
    assert rs_out[7] == (0, None, frozenset(), None)
    assert rs_out[8][1] is None and rs_out[8][2] == frozenset() and rs_out[8][3] is None
    assert len(rs_out[10][2]) >= 1  # secondary alias recorded
    assert rs_out[11] == [] and rs_out[12] == []
    assert len(rs_out[13]) == 3 and rs_out[13] == rs_out[14][:3]
    assert rs_out[15] != rs_out[14]  # cached block moved in free queue
    # Unhashed free block stays at the same front index.
    assert rs_out[15][0][0] == rs_out[14][0][0]


def test_rust_lookup_partition_matches_python_prefix_lookup_groups():
    """A1 regression: two SWA groups differing only in `same_step_hits` must stay
    in distinct lookup partitions, matching Python `prefix_lookup_groups()`."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run(mgr_cls):
        spec = AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
        )
        cfg = KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["swa0"],
                    SlidingWindowManager.layer_config(
                        spec, sliding_window=4, same_step_hits=False
                    ),
                ),
                new_kv_cache_group(
                    ["swa1"],
                    SlidingWindowManager.layer_config(
                        spec, sliding_window=4, same_step_hits=True
                    ),
                ),
            ],
            prefix_cache_retention_interval=0,
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        tokens = list(range(48))
        r0 = make_request("r0", tokens, 16, sha256)
        assert mgr.allocate_slots(r0, 48) is not None
        g1_last = mgr.get_block_ids("r0")[1][-1]
        mgr.free(r0)
        mgr.new_step_starts()
        mgr.evict_blocks({g1_last})

        r1 = make_request("r1", tokens + [99], 16, sha256)
        per_group = mgr.get_num_cached_tokens_per_group(r1)
        _, hit_len, shared_boundary = mgr.get_computed_blocks(r1)
        return per_group, hit_len, shared_boundary

    py_res = run(KVCacheManager)
    rs_res = run(RustKVCacheManager)
    assert rs_res == py_res
    assert rs_res == ((48, 32), 32, 48)


def test_rust_failed_cache_does_not_misattribute_events_to_next_request():
    """A2 regression: an error mid-caching must not leave uncommitted Stored
    events in Rust to be emitted under a subsequent request."""
    from vllm.distributed.kv_events import BlockStored
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
    )
    cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["f0"], spec),
            new_kv_cache_group(["f1"], spec),
        ],
        prefix_cache_retention_interval=0,
    )
    mgr = RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
        enable_kv_cache_events=True,
    )

    class _FailingHashList:
        def __init__(self, hashes: list[BlockHash]) -> None:
            self._hashes = hashes
            self._reads = 0

        def __len__(self) -> int:
            return len(self._hashes)

        def __getitem__(self, idx: int) -> BlockHash:
            self._reads += 1
            if self._reads == 2:
                raise RuntimeError("forced hash read failure")
            return self._hashes[idx]

    req_a = make_request("req_a", list(range(16)), 16, sha256)
    req_a.block_hashes = _FailingHashList(req_a.block_hashes)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="forced hash read failure"):
        mgr.allocate_slots(req_a, 16)

    req_b = make_request("req_b", list(range(100, 116)), 16, sha256)
    assert mgr.allocate_slots(req_b, 16) is not None
    events = [ev for ev in mgr.take_events() if isinstance(ev, BlockStored)]
    assert [(ev.group_idx, ev.token_ids[0]) for ev in events] == [
        (0, 100),
        (1, 100),
    ]


def test_rust_free_block_ids_is_atomic_on_invalid_id():
    """A3 regression: an invalid block ID mid-batch must not leak earlier blocks."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    mgr = RustKVCacheManager(
        make_kv_cache_config(16, 16),
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    req = make_request("r0", list(range(32)), 16, sha256)
    assert mgr.allocate_slots(req, 32) is not None
    bids = mgr.get_block_ids("r0")[0]
    free_before = mgr.get_num_free_blocks()

    with pytest.raises(ValueError):
        mgr.free_block_ids([bids[0], 900])

    assert mgr.block_pool.blocks[bids[0]].ref_cnt == 1
    assert mgr.get_num_free_blocks() == free_before
    mgr.free(req)
    assert mgr.get_num_free_blocks() == 15


def test_rust_live_view_generation_and_duplicate_group_ids_and_queries():
    """A4, B4.2 & A7 regression:
    - Live view binds to admission generation and never rebinds after free/re-admit.
    - Duplicate `group_ids=[0, 0]` returns independent containers.
    - Direct pure-Rust unhashed/hashed queries on live views match Python."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    cfg = _make_hybrid_kv_cache_config(16, num_blocks=32, spec_types=["full", "full"])
    py_mgr = KVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    rs_mgr = RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    req_py = make_request("a", list(range(24)), 16, sha256)
    req_rs = make_request("a", list(range(24)), 16, sha256)
    assert py_mgr.allocate_slots(req_py, 24) is not None
    assert rs_mgr.allocate_slots(req_rs, 24) is not None

    py_view = py_mgr.get_blocks("a")
    rs_view = rs_mgr.get_blocks("a")

    # A7: live-view unhashed/hashed queries match Python directly.
    assert (
        rs_view.get_unhashed_block_ids_all_groups()
        == py_view.get_unhashed_block_ids_all_groups()
    )
    assert (
        rs_view.get_num_hashed_blocks_per_group()
        == py_view.get_num_hashed_blocks_per_group()
    )

    # B4.2: duplicate group_ids produce independent containers (list and array).
    for packed in (False, True):
        dup = rs_view.get_block_ids(group_ids=[0, 0], packed=packed)
        assert dup is not None
        dup[0].append(999)
        assert 999 not in dup[1]

    # Live growth within the same admission generation is observed.
    req_rs.num_computed_tokens = 24
    req_rs.append_output_token_ids([100] * 16)
    assert rs_mgr.allocate_slots(req_rs, 16) is not None
    assert len(rs_view.get_block_ids()[0]) == 3

    # A4: after free + re-admission under the same request_id, old view must
    # NOT rebind to the new request's block table.
    rs_mgr.free(req_rs)
    req_rs_new = make_request("a", list(range(500, 516)), 16, sha256)
    assert rs_mgr.allocate_slots(req_rs_new, 16) is not None
    assert rs_view.get_block_ids() == ([], [])
    assert rs_view.get_block_ids(packed=True) == (array("i"), array("i"))
    assert rs_view.get_unhashed_block_ids_all_groups() == [[], []]
    assert rs_view.get_num_hashed_blocks_per_group() == (0, 0)
    assert len(rs_view.blocks[0]) == 0
    # Fresh get_blocks() sees the new admission.
    assert len(rs_mgr.get_blocks("a").get_block_ids()[0]) == 1


def test_rust_public_api_contract_and_non_subclass_descriptors():
    """A5, A6 & A8 regression:
    - Group descriptors do not dynamically subclass `SingleTypeKVCacheManager`.
    - Every public method on `KVCacheManager` exists on `RustKVCacheManager`.
    - Unknown manager classes are rejected by `unsupported_reason` / constructor."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager

    mgr = RustKVCacheManager(
        make_kv_cache_config(16, 16),
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    assert not isinstance(
        mgr.coordinator.single_type_managers[0], SingleTypeKVCacheManager
    )

    py_public = {
        name
        for name, val in vars(KVCacheManager).items()
        if not name.startswith("_") and callable(val)
    } - {"create_kv_cache_blocks"}
    rs_public = {
        name
        for name in dir(RustKVCacheManager)
        if not name.startswith("_") and callable(getattr(RustKVCacheManager, name))
    }
    assert py_public <= rs_public, (
        f"Missing on RustKVCacheManager: {py_public - rs_public}"
    )

    class _DummyManager(SingleTypeKVCacheManager):
        pass

    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float32
    )
    bad_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["l0"], _DummyManager.layer_config(spec))],
    )
    reason = RustKVCacheManager.unsupported_reason(bad_cfg)
    assert reason is not None and "_DummyManager" in reason
    assert RustKVCacheManager.is_supported(bad_cfg) is False
    with pytest.raises(ValueError, match="_DummyManager"):
        RustKVCacheManager(
            bad_cfg, max_model_len=256, scheduler_block_size=16, hash_block_size=16
        )


@pytest.mark.parametrize("chunks", [(100,), (13, 51, 36), (64, 36)])
def test_rust_sparse_sliding_window_parity(chunks: tuple[int, ...]):
    """Parity for #74292: SparseSlidingWindowManager chunked prefill,
    shared-prefix junction, resume from backed tail, external load, and
    capped-admission same-step deferral."""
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


def test_rust_scheduler_output_packed_array_contract_with_connectors(monkeypatch):
    """Scheduler emits packed array('i') block IDs on NewRequestData and lazy
    list[int] views via .block_ids, consumed cleanly by KV connectors."""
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

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1")
    sched = create_scheduler(
        block_size=16,
        enable_prefix_caching=True,
        max_num_batched_tokens=560,
        max_num_seqs=4,
        num_blocks=256,
    )
    short_req = make_request("r_short", list(range(40)), 16, sha256)
    sched.add_request(short_req)
    out_short = sched.schedule()
    short_data = out_short.scheduled_new_reqs[0]
    assert (
        isinstance(short_data.packed_block_ids[0], array)
        and short_data.packed_block_ids[0].typecode == "i"
    )
    assert isinstance(short_data.block_ids[0], list)
    assert short_data.block_ids[0] == short_data.packed_block_ids[0].tolist()
    assert "_block_id_lists" not in short_data.__getstate__()

    # __getstate__ / __setstate__ and deepcopy preserve packed_block_ids
    # without carrying cached list views.
    from vllm.v1.core.sched.output import NewRequestData

    restored = NewRequestData.__new__(NewRequestData)
    restored.__setstate__(short_data.__getstate__())
    assert restored.packed_block_ids == short_data.packed_block_ids
    assert restored.block_ids == short_data.block_ids
    assert copy.deepcopy(short_data).packed_block_ids == short_data.packed_block_ids

    long_req = make_request("r_long", list(range(1120)), 16, sha256)
    sched.add_request(long_req)
    out1 = sched.schedule()
    out2 = sched.schedule()
    long_new = out1.scheduled_new_reqs[0]
    long_idx = out2.scheduled_cached_reqs.req_ids.index("r_long")
    long_cached = out2.scheduled_cached_reqs.new_block_ids[long_idx]
    assert (
        isinstance(long_new.packed_block_ids[0], array)
        and long_new.packed_block_ids[0].typecode == "i"
    )
    assert isinstance(long_new.block_ids[0], list)
    assert long_cached is not None and isinstance(long_cached[0], list)
    expected_long = long_new.block_ids[0] + long_cached[0]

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
        allocated_block_ids=(long_new.block_ids[0].copy(),),
    )
    mc_tracker.update(long_cached)
    assert mc_tracker.allocated_block_ids[0] == expected_long
    assert all(type(b) is int for b in mc_tracker.allocated_block_ids[0])

    # UMBP: multi-step update_blocks.
    umbp_tracker = UMBPRequestTracker()
    umbp_tracker.update_blocks(long_new.block_ids)
    umbp_tracker.update_blocks(long_cached)
    assert umbp_tracker.block_ids[0] == expected_long
    assert all(type(b) is int for b in umbp_tracker.block_ids[0])

    # yield_req_data returns pure tuple[list[int], ...] for NIXL / offload.
    yielded = dict(
        (req_id, (groups, full)) for req_id, groups, full in yield_req_data(out1)
    )
    groups, full = yielded["r_long"]
    assert full is True and groups is not None
    assert isinstance(groups[0], list) and all(type(b) is int for b in groups[0])
    assert groups[0] == long_new.block_ids[0]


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
    from tests.v1.core import test_prefix_caching as tpc
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    monkeypatch.setattr(tpc, "KVCacheManager", RustKVCacheManager)
    getattr(tpc, test_name)()


def test_rust_partial_tail_rehash_and_zeroing_parity():
    """Regression parity for:
    1) FullAttentionManager registering a secondary partial tail hash when a
       preempted request re-admits on another request's full blocks;
    2) record_blocks_for_zeroing matching Python on SWA groups with null blocks.
    """
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run_partial_tail(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["l0"],
                    AttentionSpec(
                        block_size=32,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float32,
                    ),
                ),
                new_kv_cache_group(
                    ["l1"],
                    MambaManager.layer_config(
                        MambaSpec(
                            block_size=32, shapes=((1, 1),), dtypes=(torch.float32,)
                        ),
                        enable_prefix_caching=True,
                        num_prefill_checkpoint_blocks=1,
                        prefill_checkpoint_alignment=1,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=32,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        toks = list(range(160))
        # Req A: prompt=97 -> reusable prefix=96 (aligned to 32), no partial hash at 80.
        r_a = make_request("rA", toks[:97], 16, sha256)
        assert mgr.allocate_slots(r_a, 97) is not None
        mgr.take_events()
        _, ckpt_ret = mgr.take_mamba_prefill_checkpoints()
        mgr.free(r_a)
        mgr.free_blocks(ckpt_ret)
        mgr.new_step_starts()

        # Req B: prompt=81 (reusable prefix=80), decoded to 97, preempted, re-admitted
        # hitting A's 96 tokens -> must register partial hash at 80 on block 2.
        r_b = make_request("rB", toks[:81], 16, sha256)
        r_b.append_output_token_ids(toks[81:97])
        comp, hit, _ = mgr.get_computed_blocks(r_b)
        assert hit == 96
        assert (
            mgr.allocate_slots(
                r_b, 1, num_new_computed_tokens=hit, new_computed_blocks=comp
            )
            is not None
        )
        ev_b = mgr.take_events()
        mgr.free(r_b)
        mgr.new_step_starts()

        r_c = make_request("rC", toks[:81], 16, sha256)
        hit_c = mgr.get_num_cached_tokens_per_group(r_c)

        # Evicting a shared block then another request re-caching a different
        # partial key must still trigger rE to re-register its partial tail@80.
        r_d = make_request("rD", toks[:100], 16, sha256)
        r_e = make_request("rE", toks[:81], 16, sha256)
        r_e.append_output_token_ids(toks[81:129])
        mgr_64 = mgr_cls(
            kv_cache_config=KVCacheConfig(
                num_blocks=64,
                kv_cache_tensors=[],
                kv_cache_groups=[
                    new_kv_cache_group(
                        ["l0"],
                        AttentionSpec(
                            block_size=64,
                            num_kv_heads=1,
                            head_size=16,
                            dtype=torch.float32,
                        ),
                    ),
                    new_kv_cache_group(
                        ["l1"],
                        sliding_window_layer(
                            AttentionSpec(
                                block_size=16,
                                num_kv_heads=1,
                                head_size=16,
                                dtype=torch.float32,
                            ),
                            64,
                        ),
                    ),
                ],
            ),
            max_model_len=256,
            scheduler_block_size=64,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        r_d.append_output_token_ids(toks[100:129])
        assert mgr_64.allocate_slots(r_d, 129) is not None
        r_d.num_computed_tokens = 129
        mgr_64.take_events()
        mgr_64.new_step_starts()
        comp_e, hit_e, _ = mgr_64.get_computed_blocks(r_e)
        assert hit_e == 128
        assert (
            mgr_64.allocate_slots(
                r_e, 1, num_new_computed_tokens=hit_e, new_computed_blocks=comp_e
            )
            is not None
        )
        r_e.num_computed_tokens = 129
        mgr_64.take_events()
        mgr_64.new_step_starts()
        # Evict shared block 1, let rD re-populate primary cache_key (@96),
        # then verify rE still re-registers its secondary partial tail (@80).
        shared_bid = mgr_64.get_block_ids("rD")[0][1]
        assert shared_bid == mgr_64.get_block_ids("rE")[0][1]
        mgr_64.evict_blocks({shared_bid})
        mgr_64.take_events()
        r_d.append_output_token_ids([300])
        assert mgr_64.allocate_slots(r_d, 1) is not None
        r_d.num_computed_tokens = 130
        mgr_64.take_events()
        mgr_64.new_step_starts()
        r_e.append_output_token_ids([301])
        assert mgr_64.allocate_slots(r_e, 1) is not None
        ev_rehash = mgr_64.take_events()
        return ev_b, hit_c, ev_rehash

    py_res = run_partial_tail(KVCacheManager)
    rs_res = run_partial_tail(RustKVCacheManager)
    assert rs_res == py_res
    assert len(rs_res[0]) == 1 and rs_res[1] == (80, 0) and len(rs_res[2]) == 1

    def run_zeroing_parity(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["l0"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float32,
                    ),
                ),
                new_kv_cache_group(
                    ["l1"],
                    sliding_window_layer(
                        AttentionSpec(
                            block_size=16,
                            num_kv_heads=1,
                            head_size=16,
                            dtype=torch.float32,
                        ),
                        32,
                    ),
                ),
            ],
        )
        cfg.needs_kv_cache_zeroing = True
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        req = make_request("r0", list(range(64)), 16, sha256)
        assert mgr.allocate_slots(req, 64) is not None
        mgr.take_new_block_ids()
        mgr.remove_skipped_blocks("r0", 64)
        assert mgr.get_block_ids("r0")[1][0] == 0
        mgr.record_blocks_for_zeroing("r0", 0)
        return mgr.take_new_block_ids()

    py_zero = run_zeroing_parity(KVCacheManager)
    rs_zero = run_zeroing_parity(RustKVCacheManager)
    assert rs_zero == py_zero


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


def _blocks_to_lists(ids: Any) -> Any:
    if ids is None:
        return None
    return tuple(g.tolist() if isinstance(g, array) else list(g) for g in ids)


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
def test_rust_differential_fuzz_real_models(model_arch: str):
    """Lockstep differential fuzzing of RustKVCacheManager vs KVCacheManager
    across real vLLM model architectures."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    profile = _build_real_fuzz_profile(model_arch)
    assert RustKVCacheManager.is_supported(profile.kv_cache_config)

    def run_seed(seed: int) -> None:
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
            enable_kv_cache_events=False,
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
            assert rs.get_num_free_blocks() == py.get_num_free_blocks()
            py_fq = [
                b.block_id for b in py.block_pool.free_block_queue.get_all_free_blocks()
            ]
            rs_fq = [
                b.block_id for b in rs.block_pool.free_block_queue.get_all_free_blocks()
            ]
            assert rs_fq == py_fq
            assert rs.block_pool.get_num_uncached_free_blocks(
                8
            ) == py.block_pool.get_num_uncached_free_blocks(8)
            assert rs.usage == pytest.approx(py.usage, abs=1e-12)
            assert sorted(
                len(e.reuse_gaps_seconds) for e in rs_metrics.drain_events()
            ) == sorted(len(e.reuse_gaps_seconds) for e in py_metrics.drain_events())
            assert set(rs_metrics.block_metrics) == set(py_metrics.block_metrics)

        def drain_outputs() -> None:
            assert rs.take_new_block_ids() == py.take_new_block_ids()
            py_copies, py_cow_ret = py.take_kv_cache_block_copies()
            rs_copies, rs_cow_ret = rs.take_kv_cache_block_copies()
            assert rs_copies == py_copies
            assert [b.block_id for b in rs_cow_ret] == [b.block_id for b in py_cow_ret]
            if py_cow_ret:
                deferred.append((py_cow_ret, rs_cow_ret, step_num + rng.randint(1, 2)))

            py_ckpts, py_ckpt_ret = py.take_mamba_prefill_checkpoints()
            rs_ckpts, rs_ckpt_ret = rs.take_mamba_prefill_checkpoints()
            assert {g: list(d.items()) for g, d in rs_ckpts.items()} == {
                g: list(d.items()) for g, d in py_ckpts.items()
            }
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

            if action == "admit":
                r_py, r_rs, _, enc = (
                    waiting.pop(0)
                    if waiting and rng.random() < 0.5
                    else make_req_pair()
                )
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
                step_scheduled.discard(rid)
                prev_comp = step_prev_computed.pop(rid, 0)
                if rid in active:
                    r_py, r_rs, _, enc = active.pop(rid)
                    r_py.num_computed_tokens = r_rs.num_computed_tokens = prev_comp
                    r_py.status = r_rs.status = RequestStatus.PREEMPTED
                    py.evict_uncomputed_blocks(rid, prev_comp)
                    rs.evict_uncomputed_blocks(rid, prev_comp)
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
                r_py, r_rs, _, _ = active[rid]
                sub = rng.choice(["skip", "pin", "zero", "evict_uncomputed"])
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
                    py.evict_uncomputed_blocks(rid, cutoff)
                    rs.evict_uncomputed_blocks(rid, cutoff)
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
                    py.evict_blocks(ev_ids)
                    rs.evict_blocks(ev_ids)
                else:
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

    for seed in range(5):
        run_seed(seed)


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
def test_rust_differential_fuzz_scheduler_real_models(
    monkeypatch, model_arch: str, async_scheduling: bool
):
    """Lockstep Scheduler / AsyncScheduler differential fuzzing across real
    vLLM model architectures, asserting identical SchedulerOutput and free queue."""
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

    def normalize(out: SchedulerOutput):
        return (
            [
                (
                    r.req_id,
                    r.num_computed_tokens,
                    r.replay_start,
                    r.packed_block_ids,
                    r.block_ids,
                )
                for r in out.scheduled_new_reqs
            ],
            (
                list(out.scheduled_cached_reqs.req_ids),
                [_blocks_to_lists(b) for b in out.scheduled_cached_reqs.new_block_ids],
                list(out.scheduled_cached_reqs.num_computed_tokens),
                list(out.scheduled_cached_reqs.num_output_tokens),
            ),
            dict(out.num_scheduled_tokens),
            out.total_num_scheduled_tokens,
            set(out.finished_req_ids),
            set(out.preempted_req_ids or ()),
            list(out.kv_cache_block_copies or ()),
            (
                {
                    gid: list(d.items())
                    for gid, d in out.mamba_prefill_checkpoints.items()
                }
                if out.mamba_prefill_checkpoints is not None
                else None
            ),
            out.new_block_ids_to_zero,
        )

    def run_seed(seed: int) -> None:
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
                s_py.finish_requests([victim], RequestStatus.FINISHED_ABORTED)
                s_rs.finish_requests([victim], RequestStatus.FINISHED_ABORTED)

            out_py = s_py.schedule()
            out_rs = s_rs.schedule()
            assert normalize(out_rs) == normalize(out_py)
            assert (
                s_rs.kv_cache_manager.get_num_free_blocks()
                == s_py.kv_cache_manager.get_num_free_blocks()
            )
            rs_free = s_rs.kv_cache_manager.block_pool.free_block_queue
            py_free = s_py.kv_cache_manager.block_pool.free_block_queue
            assert [b.block_id for b in rs_free.get_all_free_blocks()] == [
                b.block_id for b in py_free.get_all_free_blocks()
            ]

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

    for seed in range(2):
        run_seed(seed)


@pytest.mark.cpu_test
@pytest.mark.parametrize("deferred_free", [False, True])
def test_rust_mamba_same_step_preemption_free_queue_parity(deferred_free: bool):
    """Same-step preemption of a FA + Mamba request with an undrained prefill
    checkpoint must preserve exact per-group teardown and free-queue order."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    hash_bs = 16
    mamba_bs = 64
    num_blocks = 32

    def make_cfg() -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["attn"],
                    AttentionSpec(
                        block_size=hash_bs,
                        num_kv_heads=1,
                        head_size=1,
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

    def run(mgr_cls: type[Any]):
        mgr = mgr_cls(
            kv_cache_config=make_cfg(),
            max_model_len=256,
            scheduler_block_size=mamba_bs,
            hash_block_size=hash_bs,
            enable_caching=True,
        )
        # 56 tokens -> 4 FA blocks (3 hashed, 1 unhashed tail) + 1 Mamba block
        # + 1 detached Mamba checkpoint at token 48 (alignment 16).
        req = make_request("r_preempt", list(range(56)), hash_bs, sha256)
        mgr.new_step_starts()
        blocks = mgr.allocate_slots(req, num_new_tokens=56)
        assert blocks is not None

        # Preempt in the same step BEFORE draining pending checkpoints/offloads.
        mgr.evict_uncomputed_blocks(req.request_id, req.num_computed_tokens)
        req.status = RequestStatus.PREEMPTED
        if deferred_free:
            popped = mgr.pop_blocks_for_free(req)
            popped_ids = [b.block_id for b in popped]
            mid_fq = [
                b.block_id
                for b in mgr.block_pool.free_block_queue.get_all_free_blocks()
            ]
            mgr.free_blocks(popped)
        else:
            popped_ids = None
            mid_fq = None
            mgr.free(req)

        fq_after = [
            b.block_id for b in mgr.block_pool.free_block_queue.get_all_free_blocks()
        ]
        ckpts = mgr.take_mamba_prefill_checkpoints()
        offloads = mgr.take_boundary_state_offloads()
        # Verify next allocation sees the exact same physical block IDs.
        req2 = make_request("r_next", list(range(100, 148)), hash_bs, sha256)
        mgr.new_step_starts()
        next_alloc = mgr.allocate_slots(req2, num_new_tokens=48)
        assert next_alloc is not None
        return (
            popped_ids,
            mid_fq,
            fq_after,
            ckpts,
            offloads,
            mgr.get_num_free_blocks(),
            next_alloc.get_block_ids(),
        )

    assert run(RustKVCacheManager) == run(KVCacheManager)


@pytest.mark.cpu_test
def test_rust_block_ids_mutation_isolation_and_live_get_blocks():
    """get_block_ids() must return fresh independent containers (both list and
    packed array), and get_blocks() must stay live across request mutations."""
    from vllm.v1.core.rust_kv_cache_manager import KVCacheBlockIds, RustKVCacheManager

    cfg_py = make_kv_cache_config(16, 128)
    cfg_rs = make_kv_cache_config(16, 128)
    py_mgr = KVCacheManager(
        cfg_py,
        max_model_len=2048,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )
    rs_mgr = RustKVCacheManager(
        cfg_rs,
        max_model_len=2048,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=True,
    )

    # 1. Mutation isolation on KVCacheBlockIds, empty_kv_cache_blocks,
    #    _from_nonempty_lists (small alloc), _NativeKVCacheBlocks (large alloc),
    #    and _LiveRequestKVCacheBlocks (get_blocks).
    raw_ids = KVCacheBlockIds(([7],))
    list_view = raw_ids.get_block_ids()
    list_view[0].append(99)
    assert raw_ids.get_block_ids() == ([7],)
    packed_view = raw_ids.get_block_ids(packed=True)
    packed_view[0].append(88)
    assert raw_ids.get_block_ids(packed=True) == (array("i", [7]),)
    assert raw_ids.get_block_ids() == ([7],)

    empty_list = rs_mgr.empty_kv_cache_blocks.get_block_ids()
    empty_list[0].append(123)
    assert rs_mgr.empty_kv_cache_blocks.get_block_ids() == ([],)

    # Unknown request returns non-live empty_kv_cache_blocks (matching Python).
    assert py_mgr.get_blocks("unknown") is py_mgr.empty_kv_cache_blocks
    assert rs_mgr.get_blocks("unknown") is rs_mgr.empty_kv_cache_blocks

    # Small allocation (_from_nonempty_lists) + live get_blocks() across growth.
    r_py = make_request("r1", list(range(64)), 16, sha256)
    r_rs = make_request("r1", list(range(64)), 16, sha256)
    py_alloc1 = py_mgr.allocate_slots(r_py, 16)
    rs_alloc1 = rs_mgr.allocate_slots(r_rs, 16)
    assert py_alloc1 is not None and rs_alloc1 is not None
    rs_a1_list = rs_alloc1.get_block_ids()
    rs_a1_list[0].append(999)
    assert rs_alloc1.get_block_ids() == py_alloc1.get_block_ids()
    rs_a1_packed = rs_alloc1.get_block_ids(packed=True)
    rs_a1_packed[0].append(888)
    assert rs_alloc1.get_block_ids(packed=True) == py_alloc1.get_block_ids(packed=True)

    r_py.num_computed_tokens = r_rs.num_computed_tokens = 16
    py_live = py_mgr.get_blocks("r1")
    rs_live = rs_mgr.get_blocks("r1")
    assert rs_live.get_block_ids() == py_live.get_block_ids()

    # Mutating returned containers from live view does not affect subsequent reads.
    rs_live_list = rs_live.get_block_ids()
    rs_live_list[0].append(777)
    assert rs_live.get_block_ids() == py_live.get_block_ids()
    rs_live_packed = rs_live.get_block_ids(packed=True)
    rs_live_packed[0].append(666)
    assert rs_live.get_block_ids(packed=True) == py_live.get_block_ids(packed=True)

    # Second allocation updates the retained get_blocks() handle live.
    py_mgr.allocate_slots(r_py, 16)
    rs_mgr.allocate_slots(r_rs, 16)
    assert rs_live.get_block_ids() == py_live.get_block_ids()
    assert len(rs_live.get_block_ids()[0]) == 2
    assert [b.block_id for b in rs_live.blocks[0]] == [
        b.block_id for b in py_live.blocks[0]
    ]

    # Large allocation (> 32 blocks -> _NativeKVCacheBlocks) mutation isolation.
    r_big_py = make_request("r_big", list(range(640)), 16, sha256)
    r_big_rs = make_request("r_big", list(range(640)), 16, sha256)
    py_big = py_mgr.allocate_slots(r_big_py, 640)
    rs_big = rs_mgr.allocate_slots(r_big_rs, 640)
    assert py_big is not None and rs_big is not None
    rs_big_list = rs_big.get_block_ids()
    rs_big_list[0].clear()
    assert rs_big.get_block_ids() == py_big.get_block_ids()
    rs_big_packed = rs_big.get_block_ids(packed=True)
    rs_big_packed[0].append(555)
    assert rs_big.get_block_ids(packed=True) == py_big.get_block_ids(packed=True)


@pytest.mark.cpu_test
def test_rust_evict_uncomputed_event_order_and_watcher_reset_order():
    """Verify per-group KV event order in evict_uncomputed_blocks() and
    insertion-order reuse watcher callbacks on reset_prefix_cache()."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def make_hybrid_cfg() -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["attn"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                new_kv_cache_group(
                    ["mamba"],
                    MambaManager.layer_config(
                        MambaSpec(
                            block_size=16,
                            shapes=((1, 1),),
                            dtypes=(torch.float32,),
                        ),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )

    def run_evict_events(mgr_cls: type[Any]):
        mgr = mgr_cls(
            kv_cache_config=make_hybrid_cfg(),
            max_model_len=256,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        # Seed free queue as [2, 3, 1, ...] so group 0 gets [2, 3] and
        # group 1 gets a smaller block_id [1].
        seed = mgr.block_pool.get_new_blocks(3)  # [1, 2, 3]
        mgr.block_pool.free_blocks([seed[0]])  # queue head: 1
        mgr.block_pool.free_blocks([seed[2], seed[1]])  # queue head: 2, 3, 1, ...
        req = make_request("r_ev", list(range(32)), 16, sha256)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 32) is not None
        mgr.take_events()
        mgr.evict_uncomputed_blocks(req.request_id, 0)
        return mgr.take_events()

    assert run_evict_events(RustKVCacheManager) == run_evict_events(KVCacheManager)

    # Reuse watcher callback ordering across unpin, partial reuse, re-unpin, and reset.
    def run_watcher_order(mgr_cls: type[Any]) -> tuple[list[int], list[int]]:
        mgr = mgr_cls(
            kv_cache_config=make_kv_cache_config(16, 6),
            max_model_len=128,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
        )
        fired_alloc: list[int] = []
        fired_reset: list[int] = []
        blks = mgr.block_pool.get_new_blocks(4)
        mgr.block_pool.unpin_blocks(
            [blks[2], blks[0], blks[3], blks[1]],
            lambda b: fired_alloc.append(b.block_id),
        )
        # Re-unpin existing watcher -> original insertion order preserved.
        mgr.block_pool.touch([blks[0]])
        mgr.block_pool.unpin_blocks([blks[0]], lambda b: fired_reset.append(b.block_id))
        # Pop the first free block (blks[2]), then re-unpin it at the tail of order.
        reused = mgr.block_pool.get_new_blocks(1)
        mgr.block_pool.unpin_blocks(reused, lambda b: fired_reset.append(b.block_id))
        # Also overwrite remaining watchers to collect into fired_reset.
        for blk in (blks[3], blks[1]):
            mgr.block_pool.touch([blk])
            mgr.block_pool.unpin_blocks([blk], lambda b: fired_reset.append(b.block_id))
        assert mgr.reset_prefix_cache() is True
        return fired_alloc, fired_reset

    assert run_watcher_order(RustKVCacheManager) == run_watcher_order(KVCacheManager)


@pytest.mark.cpu_test
def test_rust_swa_lookup_distinguishes_extra_retained_tokens():
    """SWA groups with identical block_size/sliding_window but different
    extra_retained_tokens must not share a lookup group."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16

    def make_cfg() -> KVCacheConfig:
        spec = AttentionSpec(
            block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
        return KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(["full"], spec),
                new_kv_cache_group(
                    ["swa0"],
                    SlidingWindowManager.layer_config(
                        spec, sliding_window=32, extra_retained_tokens=0
                    ),
                ),
                new_kv_cache_group(
                    ["swa16"],
                    SlidingWindowManager.layer_config(
                        spec, sliding_window=32, extra_retained_tokens=16
                    ),
                ),
            ],
        )

    def run(mgr_cls: type[Any]):
        mgr = mgr_cls(
            kv_cache_config=make_cfg(),
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        tokens = list(range(96))
        req = make_request("r1", tokens, bs, sha256)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 80) is not None
        req.num_computed_tokens = 80
        req.status = RequestStatus.FINISHED_STOPPED
        # Evict block index 2 (tokens [32, 48)) from swa16 (group 2):
        # swa0 (extra=0) needs 2 blocks ([48, 80)), swa16 (extra=16) needs 3 ([32, 80)).
        swa16_blocks = mgr.get_block_ids("r1")[2]
        mgr.free(req)
        mgr.evict_blocks({swa16_blocks[2]})

        probe = make_request("r2", tokens, bs, sha256)
        blocks, hit_tokens, bnd = mgr.get_computed_blocks(probe)
        return hit_tokens, bnd, blocks.get_block_ids()

    py_res = run(KVCacheManager)
    rs_res = run(RustKVCacheManager)
    assert py_res[0] == 32
    assert rs_res == py_res


@pytest.mark.cpu_test
def test_rust_mamba_tips_recomputed_prefix_eviction_parity():
    """Recomputing an evicted root prefix with skip_reading_prefix_cache=True
    must not trigger premature deprioritization on a later continuation."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16

    def make_cfg() -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["attn"],
                    AttentionSpec(
                        block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.float32
                    ),
                ),
                new_kv_cache_group(
                    ["mamba"],
                    MambaManager.layer_config(
                        MambaSpec(
                            block_size=bs, shapes=((1, 1),), dtypes=(torch.float32,)
                        ),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )

    def run(mgr_cls: type[Any]):
        mgr = mgr_cls(
            kv_cache_config=make_cfg(),
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        toks_a = list(range(16))
        toks_b = list(range(32))
        toks_c = list(range(48))

        def finish_req(
            rid: str, toks: list[int], *, skip_read: bool = False
        ) -> list[int]:
            req = make_request(rid, toks, bs, sha256)
            req.skip_reading_prefix_cache = skip_read
            mgr.new_step_starts()
            comp, hit, bnd = mgr.get_computed_blocks(req)
            req.shared_prefix_boundary = bnd
            assert (
                mgr.allocate_slots(
                    req,
                    len(toks) - hit,
                    num_new_computed_tokens=hit,
                    new_computed_blocks=comp,
                )
                is not None
            )
            req.num_computed_tokens = len(toks)
            req.status = RequestStatus.FINISHED_STOPPED
            mamba_ids = mgr.get_block_ids(rid)[1]
            mgr.free(req)
            return mamba_ids

        # 1. Establish A, then extend A -> B.
        mamba_a = finish_req("a1", toks_a)
        finish_req("b1", toks_b)
        # 2. Evict A's cached Mamba block and recompute A with prefix reads disabled.
        mgr.evict_blocks({mamba_a[-1]})
        finish_req("a2", toks_a, skip_read=True)
        # 3. Extend B -> C; newly recomputed A must NOT be deprioritized.
        finish_req("c1", toks_c)
        return [
            b.block_id for b in mgr.block_pool.free_block_queue.get_all_free_blocks()
        ]

    assert run(RustKVCacheManager) == run(KVCacheManager)


@pytest.mark.cpu_test
def test_rust_block_pool_offload_compat_and_live_per_group_blocks():
    """Verify iter_blocks_after(), cached_block_hashes_by_block, and O(G*B)
    per-group caching on _LiveRequestKVCacheBlocks.blocks."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    hash_bs = 16
    mamba_bs = 64

    def make_cfg() -> KVCacheConfig:
        return KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["attn"],
                    AttentionSpec(
                        block_size=hash_bs,
                        num_kv_heads=1,
                        head_size=1,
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

    def run_offload_probes(mgr_cls: type[Any]):
        mgr = mgr_cls(
            kv_cache_config=make_cfg(),
            max_model_len=256,
            scheduler_block_size=mamba_bs,
            hash_block_size=hash_bs,
            enable_caching=True,
        )
        # 1. Free-queue iter_blocks_after(None) and iter_blocks_after(cursor).
        all_free = list(mgr.block_pool.free_block_queue.iter_blocks_after(None))
        mid = all_free[5]
        after_mid = list(mgr.block_pool.free_block_queue.iter_blocks_after(mid))
        assert [b.block_id for b in after_mid] == [b.block_id for b in all_free[6:]]

        # 2. Secondary block hashes via partial Mamba prefix caching.
        req = make_request("r_sec", list(range(48)), hash_bs, sha256)
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 16) is not None
        req.num_computed_tokens = 16
        mgr.new_step_starts()
        assert mgr.allocate_slots(req, 16) is not None
        req.num_computed_tokens = 32
        sec_map = {
            bid: frozenset(mgr.block_pool.cached_block_hashes_by_block.get(bid, ()))
            for grp in mgr.get_block_ids("r_sec")
            for bid in grp
            if bid != 0
        }
        return [b.block_id for b in all_free], sec_map

    assert run_offload_probes(RustKVCacheManager) == run_offload_probes(KVCacheManager)

    # 3. _LiveRequestKVCacheBlocks.blocks avoids re-exporting all groups on
    #    repeated group/element indexing, while still updating after mutations.
    rs_mgr = RustKVCacheManager(
        kv_cache_config=make_cfg(),
        max_model_len=256,
        scheduler_block_size=mamba_bs,
        hash_block_size=hash_bs,
        enable_caching=True,
    )
    req = make_request("r_live", list(range(128)), hash_bs, sha256)
    rs_mgr.new_step_starts()
    assert rs_mgr.allocate_slots(req, 64) is not None
    req.num_computed_tokens = 64
    live = rs_mgr.get_blocks("r_live")
    ver_before = rs_mgr._core.block_table_version

    # Access both groups and all elements multiple times without mutation.
    g0 = live.blocks[0]
    g1 = live.blocks[1]
    ids_g0 = [g0[i].block_id for i in range(len(g0))]
    ids_g1 = [g1[i].block_id for i in range(len(g1))]
    assert rs_mgr._core.block_table_version == ver_before
    assert len(ids_g0) == 4 and len(ids_g1) == 1

    # Mutate via second allocate_slots -> live view immediately observes growth.
    rs_mgr.new_step_starts()
    assert rs_mgr.allocate_slots(req, 32) is not None
    assert rs_mgr._core.block_table_version != ver_before
    assert len(live.blocks[0]) == 6
    assert [b.block_id for b in live.blocks[0]] == rs_mgr.get_block_ids("r_live")[0]


@pytest.mark.cpu_test
def test_rust_auto_mode_falls_back_when_extension_missing(monkeypatch):
    """VLLM_USE_RUST_KV_CACHE_MANAGER=auto must fall back cleanly to Python
    KVCacheManager if vllm._rust_kv_cache is unavailable, while forced=1 raises."""
    import vllm.v1.core.rust_kv_cache_manager as rkvm

    monkeypatch.setattr(rkvm, "_RUST_IMPORT_ERROR", ImportError("missing test ext"))
    cfg = make_kv_cache_config(16, 32)
    assert rkvm.RustKVCacheManager.is_supported(cfg) is False

    mgr_auto = rkvm.create_rust_kv_cache_manager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
    )
    assert type(mgr_auto) is KVCacheManager

    with pytest.raises(ImportError, match="vllm._rust_kv_cache"):
        rkvm.RustKVCacheManager(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=16,
            hash_block_size=16,
        )


@pytest.mark.cpu_test
def test_rust_import_succeeds_when_native_extension_missing():
    """Importing rust_kv_cache_manager must not fail at class-definition time
    when vllm._rust_kv_cache is absent (e.g. None | None annotation evaluation)."""
    import subprocess
    import sys

    code = """
import sys
from importlib.abc import MetaPathFinder

class _BlockRustExt(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "vllm._rust_kv_cache":
            raise ModuleNotFoundError("blocked vllm._rust_kv_cache for test")
        return None

sys.meta_path.insert(0, _BlockRustExt())

import torch
from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core import rust_kv_cache_manager as rkvm
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

assert rkvm._RUST_IMPORT_ERROR is not None
assert rkvm._NativeKVCacheManagerCore is None

cfg = KVCacheConfig(
    num_blocks=32,
    kv_cache_tensors=[],
    kv_cache_groups=[
        new_kv_cache_group(
            ["layer"],
            AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float16,
            ),
        )
    ],
)
assert rkvm.RustKVCacheManager.is_supported(cfg) is False
mgr = rkvm.create_rust_kv_cache_manager(
    kv_cache_config=cfg,
    max_model_len=256,
    scheduler_block_size=16,
    hash_block_size=16,
)
assert type(mgr) is KVCacheManager

try:
    rkvm.RustKVCacheManager(
        kv_cache_config=cfg,
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
    )
except ImportError as exc:
    assert "vllm._rust_kv_cache" in str(exc)
else:
    raise AssertionError("Expected ImportError when Rust extension is missing")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.cpu_test
@pytest.mark.parametrize("enable_caching", [True, False])
def test_rust_hybrid_interleaved_free_and_pop_parity(enable_caching):
    """Verify Rust matches Python's #63851 tail-first hybrid free ordering
    (interleaved by descending token end when caching, group-wise otherwise)."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float16,
                    ),
                ),
                new_kv_cache_group(
                    ["swa"],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=1,
                            dtype=torch.float16,
                        ),
                        sliding_window=32,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=32,
            hash_block_size=16,
            enable_caching=enable_caching,
        )
        r0 = make_request("r0", list(range(96)), 16, sha256)
        assert mgr.allocate_slots(r0, 96) is not None
        r0.num_computed_tokens = 96
        mgr.remove_skipped_blocks("r0", 96)
        popped = mgr.pop_blocks_for_free(r0)
        popped_ids = [b.block_id for b in popped]
        mgr.free_blocks(popped)
        fq_after_pop = [
            b.block_id for b in mgr.block_pool.free_block_queue.get_all_free_blocks()
        ]

        r1 = make_request("r1", list(range(200, 296)), 16, sha256)
        assert mgr.allocate_slots(r1, 96) is not None
        r1.num_computed_tokens = 96
        mgr.free(r1)
        fq_after_free = [
            b.block_id for b in mgr.block_pool.free_block_queue.get_all_free_blocks()
        ]
        return popped_ids, fq_after_pop, fq_after_free

    assert run(RustKVCacheManager) == run(KVCacheManager)


@pytest.mark.cpu_test
def test_rust_cache_retained_blocks_parity():
    """Verify cache_retained_blocks publishes decode-resume Mamba checkpoints
    before free() and remains idempotent when free() subsequently runs."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            prefix_cache_retention_interval=0,
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float16,
                    ),
                ),
                new_kv_cache_group(
                    ["mamba"],
                    MambaManager.layer_config(
                        MambaSpec(
                            shapes=((2, 2),),
                            dtypes=(torch.float32,),
                            block_size=16,
                        ),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        req = make_request("r_ret", list(range(20)), 16, sha256)
        assert mgr.allocate_slots(req, 20) is not None
        req.num_computed_tokens = 20
        mgr.new_step_starts()
        # Append decode tokens crossing the 32-token boundary.
        for tok in range(20, 34):
            req.append_output_token_ids(tok)
            assert mgr.allocate_slots(req, 1) is not None
            req.num_computed_tokens += 1
            mgr.new_step_starts()
        mgr.take_events()

        before_hit = mgr.has_cached_block(req.block_hashes[1], 1)
        mgr.cache_retained_blocks(req)
        after_retained_hit = mgr.has_cached_block(req.block_hashes[1], 1)
        retained_events = len(mgr.take_events())

        req.status = RequestStatus.FINISHED_STOPPED
        mgr.free(req)
        free_events = len(mgr.take_events())
        fq = [b.block_id for b in mgr.block_pool.free_block_queue.get_all_free_blocks()]
        return before_hit, after_retained_hit, retained_events, free_events, fq

    py_res = run(KVCacheManager)
    rs_res = run(RustKVCacheManager)
    assert rs_res == py_res
    assert py_res[0] is False and py_res[1] is True


@pytest.mark.cpu_test
def test_rust_block_ids_from_token_first_of_and_evict_by_group_parity():
    """Verify #65923 helpers: get_block_ids_from_token,
    get_block_ids_from_first_of, and evict_blocks_by_group."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float16,
                    ),
                ),
                new_kv_cache_group(
                    ["swa"],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=32,
                            num_kv_heads=1,
                            head_size=1,
                            dtype=torch.float16,
                        ),
                        sliding_window=32,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=32,
            hash_block_size=16,
            enable_caching=True,
            enable_kv_cache_events=True,
        )
        req = make_request("r_fail", list(range(96)), 16, sha256)
        assert mgr.allocate_slots(req, 96) is not None
        req.num_computed_tokens = 96
        mgr.remove_skipped_blocks("r_fail", 96)
        ids = mgr.get_block_ids("r_fail")
        from_0 = mgr.get_block_ids_from_token("r_fail", 0)
        from_48 = mgr.get_block_ids_from_token("r_fail", 48)
        from_missing = mgr.get_block_ids_from_token("unknown", 0)

        first_none = mgr.get_block_ids_from_first_of("r_fail", [{999}, {998}])
        first_null_only = mgr.get_block_ids_from_first_of("r_fail", [{0}, {0}])
        # Hit group 0 block 3 (token 48) and group 1 block 1 (token 32) -> earliest 32.
        first_hit = mgr.get_block_ids_from_first_of(
            "r_fail", [{ids[0][3]}, {ids[1][1]}]
        )
        mgr.take_events()
        mgr.evict_blocks_by_group([{ids[0][0]}, {ids[1][1]}])
        evict_events = len(mgr.take_events())
        cached_after = (
            mgr.has_cached_block(req.block_hashes[0], 0),
            mgr.has_cached_block(req.block_hashes[3], 1),
        )
        return (
            from_0,
            from_48,
            from_missing,
            first_none,
            first_null_only,
            first_hit,
            evict_events,
            cached_after,
        )

    assert run(RustKVCacheManager) == run(KVCacheManager)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "evicted_group", [None, 1, 2], ids=["intact", "draft", "mamba"]
)
def test_rust_connector_lookup_reconciles_lagging_attention_group_parity(evicted_group):
    """Verify #66132: get_computed_blocks_for_connector falls back to reconciled
    lookup whenever any non-Mamba prefix-cacheable group lags full attention,
    while still allowing a lagging Mamba group with hit_diverged=True."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    AttentionSpec(
                        block_size=32,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float16,
                    ),
                ),
                new_kv_cache_group(
                    ["draft_full"],
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float16,
                    ),
                ),
                new_kv_cache_group(
                    ["mamba"],
                    MambaManager.layer_config(
                        MambaSpec(
                            shapes=((2, 2),),
                            dtypes=(torch.float32,),
                            block_size=32,
                        ),
                        enable_prefix_caching=True,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=32,
            hash_block_size=16,
            enable_caching=True,
        )
        tokens = list(range(65))
        r0 = make_request("r0", tokens, 16, sha256)
        assert mgr.allocate_slots(r0, 64) is not None
        r0.num_computed_tokens = 64
        ids = mgr.get_block_ids("r0")
        mgr.free(r0)

        if evicted_group is not None:
            mgr.evict_blocks({ids[evicted_group][-1]})
        r1 = make_request("r1", tokens, 16, sha256)
        blocks, num_local, boundary, diverged = mgr.get_computed_blocks_for_connector(
            r1
        )
        truncated = mgr.truncate_computed_blocks(blocks, num_local)
        return (
            blocks.get_block_ids(),
            truncated.get_block_ids(),
            num_local,
            boundary,
            diverged,
        )

    py_res = run(KVCacheManager)
    rs_res = run(RustKVCacheManager)
    assert rs_res == py_res
    if evicted_group == 1:
        assert py_res[2] == 0 and py_res[4] is False
    else:
        assert py_res[2] == 64 and py_res[4] is (evicted_group == 2)


@pytest.mark.cpu_test
def test_rust_admission_cap_recyclable_and_decode_step_parity():
    """Verify #75724 parity: recyclable-block admission cap accounting,
    num_recyclable_hit_blocks, max_model_len clamping, reserved_blocks on
    full_sequence_must_fit, and num_decode_step_tokens."""
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    def run_swa_recyclable(mgr_cls):
        cfg = KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["swa"],
                    SlidingWindowManager.layer_config(
                        AttentionSpec(
                            block_size=16,
                            num_kv_heads=1,
                            head_size=1,
                            dtype=torch.float16,
                        ),
                        sliding_window=32,
                    ),
                ),
            ],
        )
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=128,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=True,
            max_in_flight_tokens=16,
        )
        tokens = list(range(120))
        r0 = make_request("r0", tokens, 16, sha256)
        assert mgr.allocate_slots(r0, 64) is not None
        r0.num_computed_tokens = 64
        mgr.remove_skipped_blocks("r0", 64)
        mgr.new_step_starts()

        rem_exclusive = mgr.get_request_remaining_blocks(r0)
        rem_clamped = mgr.get_request_remaining_blocks(r0, num_extra_tokens=50)
        empty_rec = mgr.num_recyclable_hit_blocks(mgr.empty_kv_cache_blocks)

        r1 = make_request("r1", tokens, 16, sha256)
        hits, n_hit, _ = mgr.get_computed_blocks(r1)
        hit_rec = mgr.num_recyclable_hit_blocks(hits)
        assert (
            mgr.allocate_slots(
                r1,
                num_new_tokens=16,
                num_new_computed_tokens=n_hit,
                new_computed_blocks=hits,
            )
            is not None
        )
        r1.num_computed_tokens = n_hit + 16
        # After r1 shares r0's suffix blocks (ref_cnt=2), r0 can recycle fewer
        # blocks, raising its capped remaining-blocks estimate.
        rem_shared = mgr.get_request_remaining_blocks(r0)
        hit_rec_after_share = mgr.num_recyclable_hit_blocks(hits)
        return (
            empty_rec,
            hit_rec,
            hit_rec_after_share,
            rem_exclusive,
            rem_clamped,
            rem_shared,
        )

    py_swa = run_swa_recyclable(KVCacheManager)
    rs_swa = run_swa_recyclable(RustKVCacheManager)
    assert rs_swa == py_swa
    assert py_swa[0] == 0 and py_swa[1] > 0 and py_swa[2] == 0
    assert py_swa[5] > py_swa[3]

    def run_admission_gates(mgr_cls):
        cfg = make_kv_cache_config(16, 4)  # 3 usable blocks after null block.
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=48,
            scheduler_block_size=16,
            hash_block_size=16,
            enable_caching=False,
        )
        # 30-token prompt needs 2 blocks; +4 decode-step tokens needs 3 blocks.
        r_reserved_fail = make_request("r_res_fail", list(range(30)), 16, sha256)
        res_fail = (
            mgr.allocate_slots(
                r_reserved_fail,
                16,
                full_sequence_must_fit=True,
                reserved_blocks=2,
            )
            is not None
        )
        # With reserved_blocks=1 (2 free left), 30 tokens alone fits, but
        # +4 decode-step tokens requires 3 blocks -> fails.
        r_step_fail = make_request("r_step_fail", list(range(30)), 16, sha256)
        step_fail = (
            mgr.allocate_slots(
                r_step_fail,
                16,
                full_sequence_must_fit=True,
                reserved_blocks=1,
                num_decode_step_tokens=4,
            )
            is not None
        )
        # 46 + 10 decode-step tokens clamps to max_model_len=48 (3 blocks) -> fits.
        r_clamp_ok = make_request("r_clamp_ok", list(range(46)), 16, sha256)
        clamp_ok = (
            mgr.allocate_slots(
                r_clamp_ok,
                16,
                full_sequence_must_fit=True,
                num_decode_step_tokens=10,
            )
            is not None
        )
        return res_fail, step_fail, clamp_ok

    py_gates = run_admission_gates(KVCacheManager)
    rs_gates = run_admission_gates(RustKVCacheManager)
    assert rs_gates == py_gates == (False, False, True)


@pytest.mark.cpu_test
def test_rust_forward_anchored_sends_and_skipped_tokens_parity():
    """Verify #69857 / #77720 ForwardAnchoredSends.arm() and per-group
    get_num_skipped_tokens() match Python across Full, SWA, ChunkedLocal, and Mamba."""
    from types import SimpleNamespace

    from vllm.distributed.kv_transfer.kv_connector.utils import ForwardAnchoredSends
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    bs = 16
    cfg = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=bs,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.float16,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=bs,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float16,
                    ),
                    sliding_window=32,
                ),
            ),
            new_kv_cache_group(
                ["chunked"],
                ChunkedLocalAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=bs,
                        num_kv_heads=1,
                        head_size=16,
                        dtype=torch.float16,
                    ),
                    attention_chunk_size=32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        shapes=((2, 4),),
                        dtypes=(torch.float16,),
                        block_size=bs,
                    ),
                    enable_prefix_caching=True,
                ),
            ),
        ],
    )

    def run(mgr_cls):
        mgr = mgr_cls(
            kv_cache_config=cfg,
            max_model_len=256,
            scheduler_block_size=bs,
            hash_block_size=bs,
            enable_caching=True,
        )
        skipped_matrix = [
            [stm.get_num_skipped_tokens(n) for n in (0, 1, 15, 16, 31, 32, 33, 64, 80)]
            for stm in mgr.coordinator.single_type_managers
        ]
        req = make_request("r_fas", list(range(80)), bs, sha256)
        req.max_tokens = 1
        assert mgr.allocate_slots(req, 80) is not None

        fas = ForwardAnchoredSends(cfg, enabled=True)
        fas.track(req)
        sched_out = SimpleNamespace(
            has_sync_kv_loads=False,
            kv_connector_block_state=None,
            kv_checksum_scheduled=None,
            num_scheduled_tokens={"r_fas": 80},
        )
        armed = fas.arm(sched_out, mgr)
        assert len(armed) == 1
        armed_req, prompt_blocks = armed[0]
        assert armed_req.request_id == "r_fas"
        return skipped_matrix, prompt_blocks

    py_skipped, py_blocks = run(KVCacheManager)
    rs_skipped, rs_blocks = run(RustKVCacheManager)
    assert rs_skipped == py_skipped
    assert rs_blocks == py_blocks
    # Confirm non-trivial null-prefix masking happened for SWA, ChunkedLocal, and Mamba.
    assert py_blocks[0][0] != 0
    assert py_blocks[1][:3] == [0, 0, 0] and py_blocks[1][3] != 0
    assert py_blocks[2][:4] == [0, 0, 0, 0] and py_blocks[2][4] != 0
    assert py_blocks[3][:4] == [0, 0, 0, 0] and py_blocks[3][4] != 0
