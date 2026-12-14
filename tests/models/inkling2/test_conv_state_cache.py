# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache hits on Inkling 2's short-conv state, through the KV cache
planner and manager the engine uses (CPU only).

A hit at `h` resumes the convolutions at `h`, which read the conv state of the
`sliding_window - 1` positions before it. Those blocks must be real cached
blocks: the conv-state manager backs only each prefill chunk's tail, so the
blocks below a tail are the null block, and a hit that maps them reads its
contents as conv state.
"""

import json
from types import SimpleNamespace

import pytest
import torch

import vllm.models.inkling.amd.sconv_swa_attn as sconv_swa_attn
import vllm.models.inkling2.amd.sconv as inkling2_sconv
from tests.models.inkling2.test_model import TINY_CONFIG
from tests.v1.core.utils import full_layer, plan_kv_cache
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

CHUNK = 256  # prefill chunk (max_num_batched_tokens)
PROMPT = 1000  # the first request's prompt: four chunks, not hit-aligned

PLANS = [(1, 16), (2, 16)]  # (TP size, attention block size)
# 128-token attention blocks raise the prefix-hit alignment to 128, above the
# planned conv-state margin, as for Inkling 2 Small at TP4 on MI355X.
WIDE_PLANS = [(1, 128), (2, 128)]


def plan_id(plan: tuple[int, int]) -> str:
    tp_size, attn_block_size = plan
    return f"tp{tp_size}-attn{attn_block_size}"


@pytest.fixture
def manager(request, tmp_path, monkeypatch):
    """A prefix-caching KV cache manager over one full-attention layer and one
    Inkling 2 conv state, as planned by the engine."""
    tp_size, attn_block_size = request.param
    for module in (sconv_swa_attn, inkling2_sconv):
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: tp_size
        )
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            max_model_len=4096,
        )
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    text = TINY_CONFIG["text_config"]
    num_kv_heads = text["num_key_value_heads"]
    with set_current_vllm_config(config):
        conv_state = inkling2_sconv.Inkling2ConvState(
            num_kv_heads=num_kv_heads,
            head_dim=text["head_dim"],
            hidden_size=text["hidden_size"],
            kernel_size=4,
            prefix="layers.0.conv_state",
        )
        layers = {
            "layers.0.attn": full_layer(
                AttentionSpec(
                    block_size=attn_block_size,
                    num_kv_heads=num_kv_heads // tp_size,
                    head_size=text["head_dim"],
                    dtype=torch.bfloat16,
                )
            ),
            "layers.0.conv_state": conv_state.get_kv_cache_config(config),
        }
        kv_cache_config, _ = plan_kv_cache(config, [layers], [2**30])

    conv_group = next(
        i
        for i, group in enumerate(kv_cache_config.kv_cache_groups)
        if "layers.0.conv_state" in group.layer_names
    )
    block_sizes = [g.block_size for g in kv_cache_config.kv_cache_groups]
    alignment = max(block_sizes)
    assert all(alignment % size == 0 for size in block_sizes)
    init_none_hash(sha256)
    return SimpleNamespace(
        kv=KVCacheManager(
            kv_cache_config,
            max_model_len=4096,
            enable_caching=True,
            hash_block_size=min(block_sizes),
            scheduler_block_size=alignment,
        ),
        conv_group=conv_group,
        window=conv_state.sliding_window,
        alignment=alignment,
        hash_block_size=min(block_sizes),
    )


def make_request(manager, request_id, token_ids):
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(manager.hash_block_size, sha256),
    )


def prefill(manager, request):
    """Prefill a request after its prefix hit in CHUNK-token steps."""
    kv_cache_manager = manager.kv
    kv_cache_manager.new_step_starts()
    computed, num_hit, request.shared_prefix_boundary = (
        kv_cache_manager.get_computed_blocks(request)
    )
    assert not kv_cache_manager.defers_hit(computed)
    num_new = min(CHUNK, request.num_tokens - num_hit)
    assert kv_cache_manager.allocate_slots(request, num_new, num_hit, computed)
    request.num_computed_tokens = num_hit + num_new
    while request.num_computed_tokens < request.num_tokens:
        kv_cache_manager.new_step_starts()
        num_new = min(CHUNK, request.num_tokens - request.num_computed_tokens)
        assert kv_cache_manager.allocate_slots(request, num_new)
        request.num_computed_tokens += num_new
    kv_cache_manager.free(request)


def assert_hit_reads_cached_conv_state(manager, request):
    """The hit's conv blocks for the `window - 1` positions before it are real
    (non-null) blocks. Returns the hit length."""
    computed, hit, _ = manager.kv.get_computed_blocks(request)
    conv_block_ids = computed.get_block_ids()[manager.conv_group]
    block_size = manager.kv.kv_cache_config.kv_cache_groups[
        manager.conv_group
    ].block_size
    assert len(conv_block_ids) == hit // block_size
    read = range(max(0, hit - manager.window + 1), hit)
    null_block_id = manager.kv.block_pool.null_block.block_id
    null_reads = [p for p in read if conv_block_ids[p // block_size] == null_block_id]
    assert not null_reads, (
        f"a hit at {hit} maps conv-state positions {null_reads} to the null block"
    )
    return hit


@pytest.mark.parametrize("manager", PLANS + WIDE_PLANS, ids=plan_id, indirect=True)
def test_follow_up_hit_reads_cached_conv_state(manager):
    """A chat follow-up (the earlier prompt plus new tokens) hits at the last
    aligned position below the earlier prompt's end, with its conv state."""
    prompt = list(range(PROMPT))
    prefill(manager, make_request(manager, "0", prompt))

    follow_up = make_request(manager, "1", prompt + list(range(5000, 5100)))
    hit = assert_hit_reads_cached_conv_state(manager, follow_up)
    assert hit == PROMPT // manager.alignment * manager.alignment


@pytest.mark.parametrize("manager", WIDE_PLANS, ids=plan_id, indirect=True)
def test_conv_tail_grows_to_an_alignment_above_the_margin(manager):
    """The manager backs, and admits requests for, the tail it would have with
    the alignment as its planned margin."""
    assert manager.alignment > inkling2_sconv.CONV_TAIL_MARGIN
    conv = manager.kv.coordinator.single_type_managers[manager.conv_group]
    planned = conv.manager_config.replace_params(tail_margin=manager.alignment)
    assert conv.tail_tokens == planned.params.tail_tokens
    assert conv.max_admission_blocks_per_request == type(conv).max_admission_blocks(
        planned, conv.group_block_size, max_in_flight_tokens=4096, max_model_len=4096
    )


@pytest.mark.parametrize("manager", PLANS + WIDE_PLANS, ids=plan_id, indirect=True)
@pytest.mark.parametrize("num_shared", [300, 700, 900])
def test_mid_prompt_hit_reads_cached_conv_state(manager, num_shared):
    """A request sharing only part of an earlier prompt must not hit at an
    aligned position whose conv state was never backed (inside a chunk, below
    its tail)."""
    prompt = list(range(PROMPT))
    prefill(manager, make_request(manager, "0", prompt))

    request = make_request(manager, "1", prompt[:num_shared] + list(range(5000, 5100)))
    hit = assert_hit_reads_cached_conv_state(manager, request)
    assert hit <= num_shared


@pytest.mark.parametrize("manager", PLANS + WIDE_PLANS, ids=plan_id, indirect=True)
@pytest.mark.parametrize("num_shared", [300, 700, 900])
def test_shared_prompt_start_is_cached_at_the_junction(manager, num_shared):
    """Prompts sharing only their start: the first to share it finds the
    junction (full attention hits further than the conv state) and backs the
    conv state there inside its chunk, so later ones hit at it."""
    pool = manager.kv.block_pool
    prompt = list(range(PROMPT))
    prefill(manager, make_request(manager, "0", prompt))

    junction = num_shared // manager.alignment * manager.alignment
    # The first sibling hits only where the first prompt's last tail is cached.
    first = (
        junction if junction == PROMPT // manager.alignment * manager.alignment else 0
    )
    for i in range(1, 4):
        request = make_request(
            manager, str(i), prompt[:num_shared] + [5000 + 100 * i] * 100
        )
        hit = assert_hit_reads_cached_conv_state(manager, request)
        assert hit == (first if i == 1 else junction)
        prefill(manager, request)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("manager", PLANS + WIDE_PLANS, ids=plan_id, indirect=True)
def test_external_load_backs_the_conv_state_the_next_chunk_reads(manager):
    """A KV-connector load followed by a long chunk: the chunk's first token
    reads the conv state of the `window - 1` loaded positions before it."""
    kv = manager.kv
    request = make_request(manager, "0", list(range(2000)))
    num_external = 256
    computed, num_hit, _ = kv.get_computed_blocks(request)
    conv = kv.coordinator.single_type_managers[manager.conv_group]
    expected = conv.get_num_blocks_to_allocate(
        request.request_id,
        1024 + num_external,
        [],
        num_external,
        0,
        1024 + num_external,
    )
    assert kv.allocate_slots(
        request, 1024, num_hit, computed, num_external_computed_tokens=num_external
    )
    blocks = conv.req_to_blocks[request.request_id]
    assert sum(not block.is_null for block in blocks) == expected
    read = range(num_external - manager.window + 1, num_external)
    assert not [p for p in read if blocks[p // conv.block_size].is_null]
    kv.free(request)
    assert kv.block_pool.get_num_free_blocks() == kv.block_pool.num_gpu_blocks - 1


@pytest.mark.parametrize("manager", PLANS, ids=plan_id, indirect=True)
def test_same_step_hit_defers_until_next_step(manager):
    """A short-conv prefix hit on blocks cached in the current step must wait
    for the next step (`same_step_hits=False`)."""
    kv = manager.kv
    prompt = list(range(CHUNK))

    kv.new_step_starts()
    req_a = make_request(manager, "a", prompt)
    computed_a, hit_a, _ = kv.get_computed_blocks(req_a)
    assert hit_a == 0
    assert kv.allocate_slots(req_a, CHUNK, hit_a, computed_a)

    # Same step: req_b hits req_a's cached conv blocks and must defer.
    req_b = make_request(manager, "b", prompt + [9999])
    computed_b, hit_b, _ = kv.get_computed_blocks(req_b)
    assert hit_b == CHUNK // manager.alignment * manager.alignment
    assert kv.defers_hit(computed_b)
    assert kv.allocate_slots(req_b, req_b.num_tokens - hit_b, hit_b, computed_b) is None

    # Next step: req_a's conv blocks are materialized, so req_b can hit them.
    kv.new_step_starts()
    assert not kv.defers_hit(computed_b)
    assert kv.allocate_slots(req_b, req_b.num_tokens - hit_b, hit_b, computed_b)

    kv.free(req_a)
    kv.free(req_b)
    assert kv.block_pool.get_num_free_blocks() == kv.block_pool.num_gpu_blocks - 1


def test_disable_hybrid_kv_cache_manager_rejects_conv_state(tmp_path, monkeypatch):
    """`--disable-hybrid-kv-cache-manager` must fail closed instead of
    promoting `Inkling2ConvState` (with `same_step_hits=False`) to full
    attention."""
    for module in (sconv_swa_attn, inkling2_sconv):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            max_model_len=4096,
        )
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    config.scheduler_config.disable_hybrid_kv_cache_manager = True
    text = TINY_CONFIG["text_config"]
    num_kv_heads = text["num_key_value_heads"]
    with set_current_vllm_config(config):
        conv_state = inkling2_sconv.Inkling2ConvState(
            num_kv_heads=num_kv_heads,
            head_dim=text["head_dim"],
            hidden_size=text["hidden_size"],
            kernel_size=4,
            prefix="layers.0.conv_state",
        )
        layers = {
            "layers.0.attn": full_layer(
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=num_kv_heads,
                    head_size=text["head_dim"],
                    dtype=torch.bfloat16,
                )
            ),
            "layers.0.conv_state": conv_state.get_kv_cache_config(config),
        }
        with pytest.raises(ValueError, match="Failed to promote local KV cache specs"):
            plan_kv_cache(config, [layers], [2**30])
