# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the extensible --kv-cache-dtype registry.

Run `pytest tests/config/test_kv_cache_dtype.py`.
"""

import logging
from pathlib import Path

import pytest
import regex as re
import torch

from vllm.config.cache import (
    KV_CACHE_DTYPES,
    CacheConfig,
    get_kv_cache_dtype_handler,
    is_known_kv_cache_dtype,
    register_kv_cache_dtype,
)
from vllm.utils.torch_utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
)
from vllm.v1.kv_cache_interface import (
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
    kv_cache_uses_per_token_head_scales,
)

pytestmark = pytest.mark.skip_global_cleanup


@register_kv_cache_dtype("test-c8")
class TestC8Handler:
    """Backend-managed custom dtype used by the tests below."""

    name = "test-c8"

    def torch_dtype(self):
        return torch.int8

    def quant_mode(self):
        return KVQuantMode.CUSTOM


@register_kv_cache_dtype("test-ith")
class TestIthHandler:
    """Custom dtype reusing the INT8 per-token-head kernel path."""

    name = "test-ith"

    def torch_dtype(self):
        return torch.int8

    def quant_mode(self):
        return KVQuantMode.INT8_PER_TOKEN_HEAD


def test_register_kv_cache_dtype():
    """Registration appends to the mutable lists and injects the dtype."""
    assert "test-c8" in KV_CACHE_DTYPES
    assert STR_DTYPE_TO_TORCH_DTYPE["test-c8"] == torch.int8

    handler = get_kv_cache_dtype_handler("test-c8")
    assert handler is not None
    assert handler.quant_mode() == KVQuantMode.CUSTOM

    assert is_known_kv_cache_dtype("test-c8") is True
    assert is_known_kv_cache_dtype("auto") is True
    assert is_known_kv_cache_dtype("definitely-not-a-dtype") is False

    # Upstream dtypes have no handler and keep their existing mapping.
    assert get_kv_cache_dtype_handler("fp8") is None
    assert get_kv_quant_mode("fp8") == KVQuantMode.FP8_PER_TENSOR
    assert get_kv_quant_mode("test-c8") == KVQuantMode.CUSTOM


def test_merged_quantized_helpers():
    """The shared helpers answer for custom dtypes via their handlers."""
    assert is_quantized_kv_cache("test-c8") is True
    assert kv_cache_uses_per_token_head_scales("test-c8") is False

    assert is_quantized_kv_cache("test-ith") is True
    assert kv_cache_uses_per_token_head_scales("test-ith") is True

    # String fallback for upstream dtypes is unchanged.
    assert is_quantized_kv_cache("fp8_e4m3") is True
    assert is_quantized_kv_cache("float16") is False
    assert kv_cache_uses_per_token_head_scales("int4_per_token_head") is True


def test_re_register_kv_cache_dtype_warns(caplog_vllm):
    """Re-registering an existing dtype warns and overwrites."""
    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        register_kv_cache_dtype("test-c8")(TestC8Handler)

    assert any(
        "The kv-cache-dtype 'test-c8' already exists" in message
        for message in caplog_vllm.messages
    )


def test_cache_config_accepts_custom_dtype():
    """Custom dtypes pass Pydantic validation; unknown names fail fast."""
    cache_config = CacheConfig(cache_dtype="test-c8")
    assert cache_config.cache_dtype == "test-c8"

    with pytest.raises(ValueError, match="Invalid kv_cache_dtype: 'not-a-dtype'"):
        CacheConfig(cache_dtype="not-a-dtype")


@pytest.mark.parametrize(
    ("recipe", "full_attention_dtype"),
    [("nvfp4_swa_fp8", "nvfp4"), ("nvfp4_4over6_swa_fp8", "nvfp4_4over6")],
)
def test_cache_config_expands_kv_cache_dtype_recipe(recipe, full_attention_dtype):
    """A recipe splits into full-attention and sliding-window dtypes, and
    leaves layer-index skip layers alone."""
    cache_config = CacheConfig(cache_dtype=recipe, kv_cache_dtype_skip_layers=["0"])
    assert cache_config.cache_dtype == full_attention_dtype
    assert cache_config.sliding_window_cache_dtype == "fp8"
    assert cache_config.kv_cache_dtype_skip_layers == ["0"]


def test_kv_cache_dtype_recipe_rejects_sliding_window_skip_layers():
    """The recipe already sets the sliding-window dtype."""
    with pytest.raises(ValueError, match="cannot be combined"):
        CacheConfig(
            cache_dtype="nvfp4_swa_fp8",
            kv_cache_dtype_skip_layers=["sliding_window"],
        )


def test_sliding_window_cache_dtype_is_only_set_by_recipes():
    assert CacheConfig(cache_dtype="nvfp4").sliding_window_cache_dtype is None
    with pytest.raises(ValueError, match="sliding_window_cache_dtype"):
        CacheConfig(sliding_window_cache_dtype="fp8")  # type: ignore[call-arg]


def test_kv_cache_dtype_per_layer_validation():
    cache_config = CacheConfig(
        cache_dtype="nvfp4_ds_mla",
        kv_cache_dtype_per_layer={"fp8_ds_mla": "0-2,5", "nvfp4_ds_mla": "3"},
    )
    assert cache_config.resolved_kv_cache_dtype_per_layer == {
        0: "fp8_ds_mla",
        1: "fp8_ds_mla",
        2: "fp8_ds_mla",
        5: "fp8_ds_mla",
        3: "nvfp4_ds_mla",
    }

    with pytest.raises(ValueError, match="only supports"):
        CacheConfig(kv_cache_dtype_per_layer={"fp8": "0"})
    with pytest.raises(ValueError):
        CacheConfig(kv_cache_dtype_per_layer={"fp8_ds_mla": "x"})
    with pytest.raises(ValueError, match="more than one dtype"):
        CacheConfig(kv_cache_dtype_per_layer={"fp8_ds_mla": "0-1", "nvfp4_ds_mla": "1"})
    with pytest.raises(ValueError, match="kv_cache_dtype_skip_layers"):
        CacheConfig(
            kv_cache_dtype_per_layer={"fp8_ds_mla": "1"},
            kv_cache_dtype_skip_layers=["1"],
        )


def test_backend_sentinel_properties():
    """CUSTOM reads as quantized but matches no generic kernel mode."""
    mode = KVQuantMode.CUSTOM
    assert mode != KVQuantMode.NONE
    assert mode.is_per_token_head is False
    assert mode.is_nvfp4 is False
    assert mode.is_octave is False


def test_no_snapshot_of_shared_dtype_registry():
    """The registration-time-mutable registries must never be snapshotted.

    Snapshots (dict(...), .copy(), list(.keys()), etc.) would silently miss
    dtypes registered later by platform backends.
    """
    vllm_root = Path(__file__).resolve().parents[2] / "vllm"
    patterns = [
        re.compile(r"dict\(\s*STR_DTYPE_TO_TORCH_DTYPE\s*\)"),
        re.compile(r"STR_DTYPE_TO_TORCH_DTYPE\.copy\(\)"),
        re.compile(r"list\(\s*STR_DTYPE_TO_TORCH_DTYPE"),
        re.compile(r"tuple\(\s*STR_DTYPE_TO_TORCH_DTYPE"),
        re.compile(r"STR_DTYPE_TO_TORCH_DTYPE\.keys\(\)"),
        re.compile(r"list\(\s*KV_CACHE_DTYPES"),
        re.compile(r"tuple\(\s*KV_CACHE_DTYPES"),
    ]
    offenders: dict[str, list[str]] = {}
    for path in vllm_root.rglob("*.py"):
        text = path.read_text()
        for pattern in patterns:
            if pattern.search(text):
                offenders.setdefault(pattern.pattern, []).append(str(path))
    assert not offenders, f"Shared dtype registry snapshots found: {offenders}"


def test_int4_per_token_head_customize_spec_d128():
    """D=128 int4 packs to C=136 B/token-head (64+64 data + 2×fp32 scales)."""
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

    head_size = 128
    num_kv_heads = 8
    block_size = 16
    for dtype in (torch.uint8, torch.float16):
        full = TritonAttentionBackend.customize_spec(
            FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=dtype,
                kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
            )
        )
        assert full.state_content_bytes == 136
        assert full.page_size_bytes == num_kv_heads * block_size * 136

        sw = TritonAttentionBackend.customize_spec(
            SlidingWindowSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=dtype,
                kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
                sliding_window=4096,
            )
        )
        assert sw.state_content_bytes == 136
        assert sw.page_size_bytes == num_kv_heads * block_size * 136

        # Dense fallback (no customize) must also pack — SW pages that skip
        # customize_spec used to budget C=256/264 and break reshape.
        raw = SlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
            kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
            sliding_window=4096,
        )
        assert raw.state_content_size_bytes == 136
        assert raw.page_size_bytes == num_kv_heads * block_size * 136

        # FA customize_spec must share the same C=136 helper (FA2 int4 path).
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

        fa = FlashAttentionBackend.customize_spec(
            FullAttentionSpec(
                block_size=block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=dtype,
                kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
            )
        )
        assert fa.state_content_bytes == 136
        assert fa.page_size_bytes == num_kv_heads * block_size * 136


def test_int4_dequant_scale_zp_steganography():
    """Python mirror of csrc/xpu/attn/int4_kv_dequant.hpp unpack rules."""
    import struct

    scale = 0.125
    zp = 7
    bits = struct.unpack("I", struct.pack("f", scale))[0]
    packed_bits = (bits & ~0xF) | (zp & 0xF)
    packed = struct.unpack("f", struct.pack("I", packed_bits))[0]

    # unpack
    pb = struct.unpack("I", struct.pack("f", packed))[0]
    got_zp = pb & 0xF
    got_scale = struct.unpack("f", struct.pack("I", pb & ~0xF))[0]
    assert got_zp == zp
    assert abs(got_scale - scale) < 1e-6

    # nibble pack/dequant: q=3,11 → values (3-zp)*s, (11-zp)*s
    lo, hi = 3, 11
    byte = (lo & 0xF) | ((hi & 0xF) << 4)
    even = (lo - zp) * got_scale
    odd = (hi - zp) * got_scale
    assert byte == 0xB3
    assert abs(even - (3 - 7) * 0.125) < 1e-6
    assert abs(odd - (11 - 7) * 0.125) < 1e-6
