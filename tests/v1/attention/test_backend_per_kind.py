# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for attention configuration and per-KV-group backend selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.model_executor.layers.attention.attention import (
    Attention,
    _largest_kernel_block_within,
)
from vllm.v1.attention.backend import AttentionType, MultipleOf
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import get_attn_spec_kind
from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpecKind,
    get_kv_quant_mode,
)


@pytest.mark.parametrize(
    "supported_sizes,expected",
    [
        ([MultipleOf(16)], 1536),
        ([16, 32], 32),
        ([2048], 2048),
        ([MultipleOf(2048)], 2048),
    ],
)
def test_largest_kernel_block_within(supported_sizes, expected):
    class Backend:
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return supported_sizes

    assert _largest_kernel_block_within(Backend, 1024, 1024 * 1536, 2048) == expected


@pytest.mark.parametrize(
    "supported_sizes,divisor_of,expected",
    [
        # FlashInfer on sm_120 next to a 1648-token hybrid (GDN) block: neither
        # 64 nor 32 divides 1648, so only 16 lets ``unify`` scale the page.
        ([16, 32, 64], 1648, 16),
        ([16, 32, 64], 1536, 64),
        ([MultipleOf(16)], 1648, 1648),
        # No supported block divides it: keep the largest fitting block.
        ([MultipleOf(32)], 1648, 1632),
        ([2048], 1648, 2048),
    ],
)
def test_largest_kernel_block_within_divisor_of(supported_sizes, divisor_of, expected):
    class Backend:
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return supported_sizes

    per_token = 1024
    got = _largest_kernel_block_within(
        Backend, per_token, per_token * divisor_of, divisor_of, divisor_of=divisor_of
    )
    assert got == expected


@pytest.mark.parametrize("primary_block_size", [1648, 1536])
def test_sliding_window_spec_unifies_without_padding(primary_block_size):
    # A SW draft layer next to a hybrid primary block, on a backend limited to
    # small kernel blocks (FlashInfer on sm_120).
    backend = SimpleNamespace(
        is_mla=lambda: False,
        customize_spec=lambda spec: spec,
        get_supported_kernel_block_sizes=lambda kv_cache_spec=None: [16, 32, 64],
        get_supported_kernel_block_sizes_for_layers=lambda *_: [16, 32, 64],
    )
    layer = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype="fp8",
        kv_cache_torch_dtype=torch.float8_e4m3fn,
        sliding_window=2048,
        attn_backend=backend,
        num_kv_heads=8,
        head_size=128,
        head_size_v=128,
        layer_name="layer.0",
        is_draft_layer=True,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=primary_block_size, skip_page_size_padded=None
        ),
        speculative_config=None,
    )
    sw_config = Attention.get_kv_cache_config(layer, vllm_config)
    assert sw_config is not None
    assert sw_config.manager_cls is SlidingWindowManager
    assert primary_block_size % sw_config.spec.block_size == 0

    primary_spec = AttentionSpec(
        block_size=primary_block_size,
        num_kv_heads=4,
        head_size=256,
        dtype=torch.float8_e4m3fn,
        kv_quant_mode=get_kv_quant_mode("fp8"),
    )
    unified = unify_kv_cache_spec_page_size(
        {"sw": sw_config, "full": FullAttentionManager.layer_config(primary_spec)}
    )
    assert unified["sw"].manager_cls is SlidingWindowManager
    unified_sw = unified["sw"].spec
    assert isinstance(unified_sw, AttentionSpec)
    assert unified_sw.block_size == primary_block_size
    assert unified_sw.page_size_padded is None


@pytest.mark.parametrize(
    "is_draft,shared_page,expected_block,expected_padded",
    [
        # Draft SWA never inherits target skip_page_size_padded, whether target's
        # shared_page is smaller (32 KiB < 128 * 1 KiB = 128 KiB) or larger
        # (256 KiB > 64 * 1 KiB = 64 KiB): it keeps native pages so unify scales.
        (True, 32768, 128, None),
        (True, 262144, 128, None),
        # Non-draft SWA whose minimum kernel block (64 * 1 KiB = 64 KiB) exceeds
        # shared_page (32 KiB) drops the undersized padding instead of asserting.
        (False, 32768, 128, None),
        # Non-draft SWA that fits shared_page (128 * 1 KiB <= 196608) keeps it.
        (False, 196608, 128, 196608),
    ],
)
def test_sliding_window_skip_page_size_padded_draft_and_undersized_fallback(
    is_draft: bool,
    shared_page: int,
    expected_block: int,
    expected_padded: int | None,
):
    backend = SimpleNamespace(
        is_mla=lambda: False,
        customize_spec=lambda spec: spec,
        get_supported_kernel_block_sizes=lambda kv_cache_spec=None: [64, 128],
        get_supported_kernel_block_sizes_for_layers=lambda *_: [64, 128],
    )
    layer = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype="auto",
        kv_cache_torch_dtype=torch.bfloat16,
        sliding_window=1024,
        attn_backend=backend,
        num_kv_heads=2,
        head_size=128,
        head_size_v=128,
        layer_name="layer.0",
        is_draft_layer=is_draft,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=256,
            skip_page_size_padded=shared_page,
        ),
        speculative_config=None,
    )

    sw_config = Attention.get_kv_cache_config(layer, vllm_config)
    assert sw_config is not None
    assert sw_config.spec.block_size == expected_block
    assert sw_config.spec.page_size_padded == expected_padded
    assert sw_config.spec.page_size_bytes == (
        expected_padded or expected_block * 2 * 2 * 128 * 2
    )


def test_unify_scales_padded_attention_specs_with_larger_swa_page():
    """When a draft or non-draft SWA layer drops skip_page_size_padded and its
    native page becomes max_page_size, unifying target layers that already carry
    page_size_padded must scale or drop page_size_padded alongside block_size.
    """
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )

    # Target full-attention skip layer (bf16, bs=16 -> 32 KiB) and quantized
    # layer (fp8, bs=16 -> 16 KiB padded to 32 KiB), plus a target SWA layer
    # whose unpadded page equals its padding (fp8, bs=64 -> 64 KiB padded to
    # 64 KiB), unified against a larger draft SWA layer (bf16, bs=64 -> 128 KiB).
    target_bf16 = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.bfloat16,
        )
    )
    target_fp8_padded = FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.uint8,
            page_size_padded=32768,
        )
    )
    target_swa_exact_padded = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.uint8,
            page_size_padded=65536,
        ),
        sliding_window=128,
    )
    draft_swa = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.bfloat16,
        ),
        sliding_window=128,
    )

    unified = unify_kv_cache_spec_page_size(
        {
            "target.0": target_bf16,
            "target.1": target_fp8_padded,
            "target.2": target_swa_exact_padded,
            "draft.0": draft_swa,
        }
    )

    assert unified["target.0"].spec.block_size == 64
    assert unified["target.0"].spec.page_size_padded is None
    assert unified["target.0"].spec.page_size_bytes == 131072

    assert unified["target.1"].spec.block_size == 64
    assert unified["target.1"].spec.page_size_padded == 131072
    assert unified["target.1"].spec.page_size_bytes == 131072

    assert unified["target.2"].spec.block_size == 128
    assert unified["target.2"].spec.page_size_padded is None
    assert unified["target.2"].spec.page_size_bytes == 131072

    assert unified["draft.0"].spec.block_size == 64
    assert unified["draft.0"].spec.page_size_padded is None
    assert unified["draft.0"].spec.page_size_bytes == 131072


@pytest.mark.parametrize(
    "signals,expected",
    [
        (dict(use_mla=False, has_sliding_window=False), "full"),
        (dict(use_mla=True, has_sliding_window=False), "mla"),
        (dict(use_mla=True, has_sliding_window=True), "sw_mla"),
        (dict(use_mla=False, has_sliding_window=True), "sw"),
    ],
)
def test_get_attn_spec_kind_decoder(signals, expected):
    kind_by_name = {
        "full": KVCacheSpecKind.FULL_ATTENTION,
        "mla": KVCacheSpecKind.MLA_ATTENTION,
        "sw_mla": KVCacheSpecKind.SLIDING_WINDOW_MLA,
        "sw": KVCacheSpecKind.SLIDING_WINDOW,
    }
    kind = get_attn_spec_kind(attn_type=AttentionType.DECODER, **signals)
    assert kind is kind_by_name[expected]


@pytest.mark.parametrize(
    "attn_type,expected",
    [
        (AttentionType.ENCODER_ONLY, KVCacheSpecKind.ENCODER_ONLY_ATTENTION),
        (AttentionType.ENCODER_DECODER, KVCacheSpecKind.CROSS_ATTENTION),
    ],
)
def test_get_attn_spec_kind_attn_type(attn_type, expected):
    kind = get_attn_spec_kind(
        use_mla=False,
        has_sliding_window=False,
        attn_type=attn_type,
    )
    assert kind is expected


def test_backend_per_kind_parses_strings():
    # The field's before-validator parses backend names from strings.
    backend_per_kind: dict[str, str] = {
        "mla_attention": "FLASHINFER_MLA",
        "sliding_window_mla": "triton_mla",  # case-insensitive
    }
    cfg = AttentionConfig(backend_per_kind=backend_per_kind)
    assert cfg.backend_per_kind["mla_attention"] is AttentionBackendEnum.FLASHINFER_MLA
    assert cfg.backend_per_kind["sliding_window_mla"] is AttentionBackendEnum.TRITON_MLA


def test_backend_per_kind_rejects_unknown_kind():
    backend_per_kind: dict[str, str] = {"not_a_kind": "TRITON_MLA"}
    with pytest.raises(ValueError, match="Unknown KV cache group kind"):
        AttentionConfig(backend_per_kind=backend_per_kind)


@pytest.mark.parametrize(
    "config",
    [
        {"backend": "TORCH_SDPA"},
        {"backend": AttentionBackendEnum.TORCH_SDPA},
        {"backend_per_kind": {"full_attention": "TORCH_SDPA"}},
        {"backend_per_kind": {"full_attention": AttentionBackendEnum.TORCH_SDPA}},
    ],
)
def test_decoder_backend_rejects_torch_sdpa(config):
    with pytest.raises(
        ValueError,
        match="only supported for multi-modal encoder attention",
    ):
        AttentionConfig(**config)


def test_backend_per_kind_defaults_empty():
    assert AttentionConfig().backend_per_kind == {}


def test_hisparse_device_buffer_size_boundaries():
    vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
        speculative_config=None,
    )
    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 256

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=127
    )
    with pytest.raises(ValueError, match="expected at least 128"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=32768
    )
    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 32768

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=32769
    )
    with pytest.raises(ValueError, match="int16 slot-index limit"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)


def test_hisparse_device_buffer_covers_speculative_window():
    vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
    )

    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 5 * 128

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=4 * 128 - 1
    )
    with pytest.raises(ValueError, match="expected at least 512"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
