# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash-2 with Muse Glimmer 1.5's NVFP4 / SWA-FP8 page geometry."""

from dataclasses import replace

import pytest
import torch
from transformers import Qwen3Config

from tests.config_utils import create_test_model_config, create_test_vllm_config
from tests.v1.core.utils import (
    create_requests,
    full_layer,
    plan_kv_cache,
    sliding_window_layer,
)
from vllm.config import CacheConfig, KVTransferConfig, SpeculativeConfig
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.utils import (
    get_flashinfer_kv_cache_layouts,
    resolve_kv_cache_layout,
)
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    get_kv_cache_capacity,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout, KVQuantMode

pytestmark = pytest.mark.cpu_test
MAX_LEN = 1 << 20
LAYOUTS = [[m.name for m in get_flashinfer_kv_cache_layouts()]]


@pytest.fixture
def glimmer(monkeypatch):
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = create_test_vllm_config(
        Qwen3Config(
            architectures=["Qwen3ForCausalLM"], max_position_embeddings=MAX_LEN
        ),
        cache_config=CacheConfig(
            block_size=32, cache_dtype="nvfp4_swa_fp8", enable_prefix_caching=False
        ),
    )
    config.scheduler_config.max_num_seqs = 4
    config.scheduler_config.max_num_batched_tokens = 8192
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    draft = create_test_model_config(
        Qwen3Config(
            architectures=["DFlash2DraftModel"], max_position_embeddings=MAX_LEN
        )
    )
    config.speculative_config = SpeculativeConfig(
        target_model_config=config.model_config,
        target_parallel_config=config.parallel_config,
        model=draft.model,
        method="dflash",
        num_speculative_tokens=15,
    )

    # FlashInfer stores K and V separately, with one scale byte per 16 values.
    nvfp4 = AttentionSpec(
        block_size=32,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        num_head_slots=4,
        state_content_bytes=nvfp4_kv_cache_full_dim(128),
        block_stride_alignment=MultipleOf(64),
    )
    fp8 = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        page_size_padded=nvfp4.page_size_bytes,
        block_stride_alignment=MultipleOf(64),
    )
    window = sliding_window_layer(fp8, 2048)
    target = {
        f"target.{i}": full_layer(nvfp4) if i % 4 == 3 else window for i in range(52)
    }
    draft_layer = DFlashSlidingWindowManager.layer_config(
        replace(fp8, block_size=32, num_kv_heads=8, page_size_padded=None),
        sliding_window=2048,
        num_speculative_tokens=15,
        num_lookahead_tokens=16,
        max_in_flight_steps=2,
    )
    layers = target | {
        f"draft.{i}": replace(draft_layer, is_draft=True) for i in range(5)
    }
    return config, layers


def _plan(config, layers):
    config.cache_config.kv_cache_layout = None
    resolve_kv_cache_layout(config, LAYOUTS, layers.values())
    kv, _ = plan_kv_cache(config, [layers], [48 << 30])
    return kv, get_kv_cache_capacity(config, kv)[0]


def test_dflash_nvfp4_capacity(glimmer, monkeypatch):
    config, layers = glimmer
    kv, automatic = _plan(config, layers)
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBNHC")
    padded, forced = _plan(config, layers)
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT")
    config.speculative_config = None
    target, reference = _plan(
        config, {k: v for k, v in layers.items() if not v.is_draft}
    )

    def full_page(cache):
        group = cache.kv_cache_groups[cache.group_id_by_layer["target.3"]]
        return group.kv_cache_specs["target.3"].page_size_bytes

    assert target.kv_cache_layout == padded.kv_cache_layout == "LBNHC"
    assert full_page(padded) == 64 * 1024
    assert 6 * forced < reference < 8 * forced
    assert automatic >= 0.95 * reference
    assert kv.kv_cache_layout == "BLNHC"
    assert full_page(kv) == full_page(target) == 9 * 1024


@pytest.mark.parametrize("requested", ["LBHNC", "BLHNC", "BLNHC", "NHD", "HND"])
def test_dflash_respects_explicit_layout(glimmer, monkeypatch, requested, caplog_vllm):
    config, layers = glimmer
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", requested)
    expected = {"NHD": "LBNHC", "HND": "LBHNC"}.get(requested, requested)
    layout = resolve_kv_cache_layout(config, LAYOUTS, layers.values())
    assert layout.name == expected
    assert (
        "9216 to 65536 bytes (7.11x)" in caplog_vllm.text
    ) == layout.is_layer_compact


@pytest.mark.parametrize("forced", [False, True])
def test_dflash_window_eviction(glimmer, monkeypatch, forced):
    config, layers = glimmer
    if forced:
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBNHC")
    kv, _ = _plan(config, layers)
    sched, hash_size = resolve_kv_cache_block_sizes(kv, config)
    manager = KVCacheManager(
        kv,
        max_model_len=MAX_LEN,
        scheduler_block_size=sched,
        hash_block_size=hash_size,
        enable_caching=False,
    )
    (req,) = create_requests(1, num_tokens=4096)
    assert manager.allocate_slots(req, 4096) is not None
    before = manager.get_num_free_blocks()
    held = manager.get_blocks(req.request_id).blocks
    live = sum(not b.is_null for table in held for b in table)
    manager.remove_skipped_blocks(req.request_id, 4096)
    blocks = manager.get_blocks(req.request_id).blocks
    for group, table in zip(kv.kv_cache_groups, blocks, strict=True):
        if issubclass(group.manager_cls, SlidingWindowManager):
            half = 2048 // group.block_size
            assert all(b.is_null for b in table[:half])
            assert len(table) == 2 * half
            assert not any(b.is_null for b in table[half:])
        else:
            assert not any(b.is_null for b in table)
    released = live - sum(not b.is_null for table in blocks for b in table)
    assert manager.get_num_free_blocks() - before == released > 0


@pytest.mark.parametrize("dtype", ["fp8", "bfloat16"])
def test_non_nvfp4_keeps_default_layout(glimmer, dtype):
    config, layers = glimmer
    config.cache_config = CacheConfig(cache_dtype=dtype, block_size=32)
    mode = KVQuantMode.FP8_PER_TENSOR if dtype == "fp8" else KVQuantMode.NONE
    for name, layer in layers.items():
        spec = replace(
            layer.spec,
            kv_quant_mode=mode,
            dtype=torch.float8_e4m3fn if dtype == "fp8" else torch.bfloat16,
            num_head_slots=None,
            state_content_bytes=None,
            page_size_padded=None,
        )
        layers[name] = replace(layer, spec=spec)
    assert (
        resolve_kv_cache_layout(config, LAYOUTS, layers.values()) == KVCacheLayout.LBNHC
    )


@pytest.mark.parametrize(
    "case",
    ["non_dflash", "divisible", "split", "unsupported", "prefix", "small", "disabled"],
)
def test_dflash_keeps_default_without_safe_savings(glimmer, case):
    config, layers = glimmer
    layouts = LAYOUTS
    if case == "non_dflash":
        config.speculative_config.method = "dspark"
    elif case == "prefix":
        config.cache_config.enable_prefix_caching = True
        config.cache_config.prefix_match_unit = 32
    elif case == "disabled":
        config.scheduler_config.disable_hybrid_kv_cache_manager = True
    elif case == "unsupported":
        layouts = [LAYOUTS[0], ["LBNHC"]]
    elif case == "split":
        layer = layers["target.3"]
        layers["target.3"] = replace(
            layer, spec=replace(layer.spec, block_stride_alignment=MultipleOf(16))
        )
    else:
        # Nine heads give 72 KiB (an integer multiple of 9 KiB), two give 16 KiB.
        heads = 9 if case == "divisible" else 2
        for name, layer in layers.items():
            if layer.is_draft:
                layers[name] = replace(
                    layer, spec=replace(layer.spec, num_kv_heads=heads)
                )
    assert (
        resolve_kv_cache_layout(config, layouts, layers.values()) == KVCacheLayout.LBNHC
    )


def test_dflash_packs_with_head_major_backends(glimmer):
    config, layers = glimmer
    layout = resolve_kv_cache_layout(config, [["LBHNC", "BLHNC"]], layers.values())
    assert layout == KVCacheLayout.BLHNC


def test_dflash_respects_connector_layout(glimmer):
    config, layers = glimmer
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector", kv_role="kv_both"
    )
    assert (
        resolve_kv_cache_layout(config, LAYOUTS, layers.values()) == KVCacheLayout.LBHNC
    )
