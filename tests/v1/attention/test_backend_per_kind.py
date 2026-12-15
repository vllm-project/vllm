# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for attention configuration and per-KV-group backend selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig
from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.model_executor.layers.attention.attention import (
    Attention,
    _largest_kernel_block_within,
)
from vllm.v1.attention.backend import AttentionType, MultipleOf
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.attention.backends.ultraquant_attn import UltraQuantAttentionBackend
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
@pytest.mark.parametrize("skip_page_size_padded", [None, 16384])
def test_sliding_window_spec_unifies_without_padding(
    primary_block_size, skip_page_size_padded
):
    # A SW draft layer next to a hybrid primary block, on a backend limited to
    # small kernel blocks (FlashInfer on sm_120). Target skip_page_size_padded
    # (16 KiB < draft's 16 * 2 KiB = 32 KiB minimum block) must not be
    # inherited by the draft layer.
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
        kv_sink_len=0,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=primary_block_size,
            skip_page_size_padded=skip_page_size_padded,
            mamba_page_size_padded=None,
        ),
        speculative_config=None,
    )
    sw_config = Attention.get_kv_cache_config(layer, vllm_config)
    assert sw_config is not None
    assert sw_config.manager_cls is SlidingWindowManager
    assert isinstance(sw_config.spec, AttentionSpec)
    assert sw_config.spec.page_size_padded is None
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
    ("block_size", "full_block_size", "sw_block_size"),
    [
        # 64 NVFP4 tokens already cover a 16-token FP8 page.
        (None, 64, 32),
        # 16 NVFP4 tokens (9216 B) do not; the full-attention block grows.
        (16, 32, 16),
    ],
)
def test_kv_cache_dtype_recipe_pads_sliding_window_to_full_page(
    block_size, full_block_size, sw_block_size
):
    """Under nvfp4_swa_fp8, FP8 sliding-window pages pad up to the NVFP4
    full-attention page, so both groups share one page size."""
    pytest.importorskip("flashinfer")
    from vllm.config import CacheConfig
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    backend = SimpleNamespace(
        is_mla=lambda: False,
        customize_spec=FlashInferBackend.customize_spec,
        get_supported_kernel_block_sizes=lambda kv_cache_spec=None: [16, 32, 64],
        get_supported_kernel_block_sizes_for_layers=lambda *_: [16, 32, 64],
    )
    vllm_config = SimpleNamespace(
        cache_config=CacheConfig(cache_dtype="nvfp4_swa_fp8", block_size=block_size),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            get_num_kv_heads=lambda parallel_config: 4,
            get_head_size=lambda: 128,
        ),
        parallel_config=None,
        speculative_config=None,
    )
    Platform._align_heterogeneous_kv_block_size(vllm_config, backend)
    assert vllm_config.cache_config.block_size == full_block_size

    sw_layer = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype="fp8",
        kv_cache_torch_dtype=torch.float8_e4m3fn,
        sliding_window=4096,
        attn_backend=backend,
        num_kv_heads=4,
        head_size=128,
        head_size_v=128,
        layer_name="layer.1",
        is_draft_layer=False,
    )
    sw_config = Attention.get_kv_cache_config(sw_layer, vllm_config)
    assert sw_config is not None
    full_spec = FlashInferBackend.customize_spec(
        AttentionSpec(
            block_size=full_block_size,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.uint8,
            kv_quant_mode=get_kv_quant_mode("nvfp4"),
        )
    )
    unified = unify_kv_cache_spec_page_size(
        {"sw": sw_config, "full": FullAttentionManager.layer_config(full_spec)}
    )
    assert unified["sw"].spec.block_size == sw_block_size
    assert unified["sw"].spec.page_size_bytes == full_spec.page_size_bytes


@pytest.mark.parametrize(
    ("group_quant_dtype", "expected"), [("nvfp4", "nvfp4"), ("fp8", "fp8")]
)
def test_flashinfer_resolves_kv_cache_dtype_recipe_per_group(
    monkeypatch, group_quant_dtype, expected
):
    """Under nvfp4_swa_fp8, the FP8 sliding-window group takes its layers' dtype
    instead of the global NVFP4 `cache_dtype`, and the NVFP4 group keeps it."""
    pytest.importorskip("flashinfer")
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends import flashinfer

    monkeypatch.setattr(flashinfer, "get_kv_cache_dtype_from_layers", lambda *_: "fp8")
    builder = SimpleNamespace(
        cache_config=CacheConfig(cache_dtype="nvfp4_swa_fp8"),
        kv_cache_spec=SimpleNamespace(
            kv_quant_mode=get_kv_quant_mode(group_quant_dtype)
        ),
        vllm_config=None,
        layer_names=["layer.0"],
    )
    resolved = flashinfer.FlashInferMetadataBuilder._resolve_cache_dtype(builder)
    assert resolved == expected


@pytest.mark.parametrize(
    "skip_page_size_padded,expected_padded",
    [
        # 36 KiB > 16 * 2 KiB = 32 KiB: target SWA keeps padding.
        (36864, 36864),
        # 32 KiB == 16 * 2 KiB: exact match drops redundant page_size_padded.
        (32768, None),
    ],
)
def test_target_sliding_window_skip_page_size_padded(
    skip_page_size_padded, expected_padded
):
    backend = SimpleNamespace(
        is_mla=lambda: False,
        customize_spec=lambda spec: spec,
        get_supported_kernel_block_sizes=lambda kv_cache_spec=None: [16, 32, 64],
        get_supported_kernel_block_sizes_for_layers=lambda *_: [16, 32, 64],
    )
    layer = SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype="auto",
        kv_cache_torch_dtype=torch.bfloat16,
        sliding_window=2048,
        attn_backend=backend,
        num_kv_heads=4,
        head_size=128,
        head_size_v=128,
        layer_name="layer.0",
        is_draft_layer=False,
        kv_sink_len=0,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=64, skip_page_size_padded=skip_page_size_padded
        ),
        speculative_config=None,
    )
    sw_config = Attention.get_kv_cache_config(layer, vllm_config)
    assert sw_config is not None
    assert isinstance(sw_config.spec, AttentionSpec)
    assert sw_config.spec.block_size == 16
    assert sw_config.spec.page_size_padded == expected_padded
    assert sw_config.spec.page_size_bytes == skip_page_size_padded


def _draft_sw_layer(kv_cache_dtype: str, dtype: torch.dtype) -> SimpleNamespace:
    # Qwen3.8-27B DFlash2 draft layer: sliding window, 8 KV heads of 128.
    return SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_torch_dtype=dtype,
        sliding_window=2048,
        attn_backend=TritonAttentionBackend,
        num_kv_heads=8,
        head_size=128,
        head_size_v=128,
        layer_name="draft.layers.0.self_attn.attn",
        is_draft_layer=True,
        kv_sink_len=0,
    )


def _ultraquant_target_spec(block_size: int) -> AttentionSpec:
    # Qwen3.8-27B full-attention layer: 4 KV heads of 256, 1088 B per token.
    return UltraQuantAttentionBackend.customize_spec(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=4,
            head_size=256,
            dtype=torch.uint8,
            kv_quant_mode=get_kv_quant_mode("ultraquant_4bit"),
        )
    )


@pytest.mark.parametrize(
    "kv_cache_dtype,dtype,expected_block",
    [("auto", torch.bfloat16, 784), ("fp8", torch.float8_e4m3fn, 1568)],
)
def test_draft_sliding_window_fits_hybrid_page(kv_cache_dtype, dtype, expected_block):
    # UltraQuant hybrid target: 3136-token manager block, 3,411,968 B page. At
    # 3136 tokens the draft page would be 4x (bf16) or 2x (fp8) the target
    # page, and unify would pad every target page up to it.
    manager_block = 3136
    target_spec = _ultraquant_target_spec(manager_block)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            block_size=manager_block,
            mamba_page_size_padded=target_spec.page_size_bytes,
        )
    )
    draft_config = Attention.get_kv_cache_config(
        _draft_sw_layer(kv_cache_dtype, dtype), vllm_config
    )
    assert draft_config is not None
    assert draft_config.manager_cls is SlidingWindowManager
    draft_spec = draft_config.spec
    assert isinstance(draft_spec, AttentionSpec)
    assert draft_spec.block_size == expected_block
    assert manager_block % draft_spec.block_size == 0
    assert draft_spec.page_size_bytes == target_spec.page_size_bytes

    unified = unify_kv_cache_spec_page_size(
        {
            "draft": draft_config,
            "full": FullAttentionManager.layer_config(target_spec),
        }
    )
    assert unified["full"].spec == target_spec
    assert unified["draft"].spec.page_size_bytes == target_spec.page_size_bytes


def test_draft_sliding_window_that_fits_keeps_primary_block():
    # A draft page that already fits the hybrid page keeps the primary block.
    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=784, mamba_page_size_padded=3411968)
    )
    draft_config = Attention.get_kv_cache_config(
        _draft_sw_layer("auto", torch.bfloat16), vllm_config
    )
    assert draft_config is not None
    assert isinstance(draft_config.spec, AttentionSpec)
    assert draft_config.spec.block_size == 784
    assert draft_config.spec.page_size_padded is None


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


def test_dspark_sink_draft_fits_hybrid_page_on_the_dflash_manager():
    """The windowed DSpark draft gets the same hybrid-page fit, on the
    tail-only DFlash manager with its sink."""
    from vllm.v1.attention.backends.rocm_aiter_fa_dspark import (
        AiterFlashAttentionDSparkBackend,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
    )

    manager_block = 3136
    target_spec = _ultraquant_target_spec(manager_block)
    layer = _draft_sw_layer("auto", torch.bfloat16)
    layer.attn_backend = AiterFlashAttentionDSparkBackend
    layer.kv_sink_len = 4
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=manager_block,
            skip_page_size_padded=None,
            mamba_page_size_padded=target_spec.page_size_bytes,
        ),
        speculative_config=SimpleNamespace(
            speculator_config=SimpleNamespace(projects_context_kv=True)
        ),
        num_speculative_tokens=7,
        max_concurrent_batches=1,
        num_lookahead_tokens=0,
    )
    draft_config = Attention.get_kv_cache_config(layer, vllm_config)
    assert draft_config is not None
    assert draft_config.manager_cls is DFlashSlidingWindowManager
    assert draft_config.spec.block_size == 784
    assert draft_config.spec.page_size_bytes == target_spec.page_size_bytes
    assert (
        DFlashSlidingWindowManager.num_sink_blocks(draft_config.manager_config, 784)
        == 1
    )
