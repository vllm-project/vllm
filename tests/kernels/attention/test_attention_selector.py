# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from typing import Any, Literal
from unittest.mock import patch

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.attention import HiSparseConfig
from vllm.config.cache import CacheDType
from vllm.platforms import current_platform
from vllm.platforms.cpu import CpuPlatform
from vllm.platforms.interface import DeviceCapability

if current_platform.is_cuda():
    from vllm.platforms.cuda import CudaPlatform
else:
    CudaPlatform = None

if current_platform.is_rocm():
    from vllm.platforms.rocm import RocmPlatform
else:
    RocmPlatform = None  # type: ignore[misc]  # Unavailable platform import.

from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import (
    AttentionSelectorConfig,
    _cached_get_attn_backend,
    get_attn_backend,
)


@pytest.fixture(autouse=True)
def clear_cache():
    """Clear lru cache to ensure each test case runs without caching."""
    _cached_get_attn_backend.cache_clear()


# Define MLA and non-MLA backends separately
DEVICE_MLA_BACKENDS = {
    "cuda": [
        "TRITON_MLA",
        "FLASHMLA",
        "FLASHINFER_MLA",
        "FLASH_ATTN_MLA",
        "CUTLASS_MLA",
    ],
    "hip": ["TRITON_MLA", "ROCM_AITER_MLA"],
    "cpu": [],
}

DEVICE_REGULAR_ATTN_BACKENDS = {
    "cuda": ["FLASHINFER", "FLASH_ATTN"],
    "hip": ["ROCM_ATTN"],
    "cpu": ["CPU_ATTN"],
}

DEVICE_MLA_BLOCK_SIZES = {
    "cuda": [16, 64],  # CUDA supports both standard and extended block sizes
    "hip": [16, 1],  # HIP requires special handling for block_size=1
    # "cpu": [16]  # CPU uses fixed block size from test cases
    "cpu": [],  # FIXME(woosuk): Temporarily disable CPU tests
}


def generate_params():
    is_rocm = current_platform.is_rocm()
    params = []
    device_list = ["cuda", "cpu"] if not is_rocm else ["hip", "cpu"]
    for use_mla in [True, False]:
        for device in device_list:
            backends = (
                DEVICE_MLA_BACKENDS[device]
                if use_mla
                else DEVICE_REGULAR_ATTN_BACKENDS[device]
            )
            for name in backends:
                block_sizes = (
                    [128]
                    if name == "CUTLASS_MLA"
                    else DEVICE_MLA_BLOCK_SIZES[device]
                    if use_mla
                    else [16]
                )
                for block_size in block_sizes:
                    for use_dcp in [False, True] if device != "cpu" else [False]:
                        params.append(
                            pytest.param(
                                device,
                                name,
                                use_mla,
                                block_size,
                                use_dcp,
                                id=(
                                    f"{device}_{name}_mla_{str(use_mla)[0]}"
                                    f"_blks{block_size}_dcp{use_dcp}"
                                ),
                            )
                        )
    return params


@pytest.mark.parametrize(
    "device, name, use_mla, block_size, use_dcp", generate_params()
)
def test_backend_selection(
    device: str,
    name: str,
    use_mla: bool,
    block_size: int,
    use_dcp: bool,
):
    """Supported GPU backends remain selectable when DCP is enabled."""
    # Create AttentionConfig with the specified backend
    attention_config = AttentionConfig(backend=AttentionBackendEnum[name])
    cache_config = CacheConfig(block_size=block_size)
    vllm_config = VllmConfig(
        attention_config=attention_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(
            # Skip GPU-count autodetection: selection does not launch workers.
            distributed_executor_backend="mp" if use_dcp else None,
            tensor_parallel_size=2 if use_dcp else 1,
            decode_context_parallel_size=2 if use_dcp else 1,
        ),
    )

    with set_current_vllm_config(vllm_config):
        if device == "cpu":
            with patch("vllm.platforms.current_platform", CpuPlatform()):
                backend = get_attn_backend(16, torch.float16, None)
            assert backend.get_name() == "CPU_ATTN"

        elif device == "hip":
            if RocmPlatform is None:
                pytest.skip("RocmPlatform not available")
            with patch("vllm.platforms.current_platform", RocmPlatform()):
                if use_mla:
                    # ROCm MLA backend logic:
                    # - TRITON_MLA: supported when block_size != 1
                    # - ROCM_AITER_MLA: supported when block_size == 1
                    # If backend is forced but doesn't match block_size,
                    # should raise ValueError

                    if name == "TRITON_MLA" and block_size == 1:
                        # TRITON_MLA doesn't support block_size == 1
                        with pytest.raises(ValueError):
                            get_attn_backend(576, torch.float16, None, use_mla=use_mla)
                    else:
                        # Valid backend-block_size combination
                        backend = get_attn_backend(
                            576, torch.float16, None, use_mla=use_mla
                        )
                        expected = name
                        assert backend.get_name() == expected
                else:
                    if use_dcp:
                        with pytest.raises(ValueError, match="DCP not supported"):
                            get_attn_backend(32, torch.float16, None, use_mla=use_mla)
                    else:
                        backend = get_attn_backend(
                            32, torch.float16, None, use_mla=use_mla
                        )
                        expected = "ROCM_ATTN"
                        assert backend.get_name() == expected

        elif device == "cuda":
            if CudaPlatform is None:
                pytest.skip("CudaPlatform not available")
            with patch("vllm.platforms.current_platform", CudaPlatform()):
                capability = torch.cuda.get_device_capability()
                if use_mla:
                    # CUDA MLA backend logic:
                    # - CUTLASS_MLA: only supported with block_size == 128
                    #   and Blackwell GPUs (SM 10.x), V1 only
                    # - FLASHINFER_MLA: only supported on Blackwell GPUs
                    #   (SM 10.x), V1 only
                    # - FLASHMLA: only supported with block_size == 64
                    # - FLASH_ATTN_MLA: V1 only
                    # - TRITON_MLA: fallback for other cases

                    if name == "CUTLASS_MLA":
                        if block_size != 128:
                            # CUTLASS_MLA only supports block_size == 128
                            pytest.skip("CUTLASS_MLA only supports block_size 128")
                        if capability[0] != 10:
                            pytest.skip("CUTLASS MLA is not supported on this platform")
                        backend = get_attn_backend(
                            576, torch.float16, None, use_mla=use_mla
                        )
                        expected = "CUTLASS_MLA"
                        assert backend.get_name() == expected
                    elif name == "FLASHINFER_MLA":
                        if capability[0] != 10:
                            pytest.skip(
                                "FlashInfer MLA is not supported on this platform"
                            )
                        if block_size not in [32, 64]:
                            # FlashInfer MLA only supports block_size 32 or 64
                            pytest.skip(
                                "FlashInfer MLA only supports block_size 32 or 64"
                            )
                        backend = get_attn_backend(
                            576, torch.float16, None, use_mla=use_mla
                        )
                        expected = "FLASHINFER_MLA"
                        assert backend.get_name() == expected
                    elif name == "FLASHMLA":
                        if block_size != 64:
                            # FlashMLA only supports block_size == 64
                            pytest.skip("FlashMLA only supports block_size 64")
                        from vllm.v1.attention.backends.mla.flashmla import (
                            is_flashmla_dense_supported,
                        )

                        is_supported, _ = is_flashmla_dense_supported()
                        if not is_supported:
                            pytest.skip("FlashMLA not supported on this platform")
                        backend = get_attn_backend(
                            576,
                            torch.float16,
                            None,
                            use_mla=use_mla,
                        )
                        expected = name
                        assert backend.get_name() == expected
                    elif name == "FLASH_ATTN_MLA":
                        from vllm.v1.attention.backends.fa_utils import (
                            flash_attn_supports_mla,
                        )

                        if not flash_attn_supports_mla():
                            pytest.skip(
                                "FlashAttention MLA not supported on this platform"
                            )
                        backend = get_attn_backend(
                            576, torch.float16, None, use_mla=use_mla
                        )
                        expected = "FLASH_ATTN_MLA"
                        assert backend.get_name() == expected
                    else:
                        # TRITON_MLA or other fallback
                        backend = get_attn_backend(
                            576, torch.float16, None, use_mla=use_mla
                        )
                        expected = "TRITON_MLA"
                        assert backend.get_name() == expected
                elif name == "FLASHINFER":
                    backend = get_attn_backend(64, torch.float16, None, use_mla=use_mla)
                    expected = "FLASHINFER"
                    assert backend.get_name() == expected
                elif name == "FLASH_ATTN":
                    backend = get_attn_backend(32, torch.float16, None, use_mla=use_mla)
                    expected = "FLASH_ATTN"
                    assert backend.get_name() == expected


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="GPU attention backends"
)
@pytest.mark.parametrize(
    "backend_name",
    [
        "FLASH_ATTN",
        "FLASH_ATTN_DIFFKV",
        "FLASHINFER",
        "TRITON_MLA",
        "ROCM_AITER_MLA",
        "ROCM_AITER_TRITON_MLA",
        "CUTLASS_MLA",
        "FLASHMLA",
        "FLASHINFER_MLA",
        "TOKENSPEED_MLA",
        "FLASH_ATTN_MLA",
        "FLASHMLA_SPARSE",
        "FLASHINFER_MLA_SPARSE",
    ],
)
def test_supported_backend_preserves_dcp_eligibility(backend_name, default_vllm_config):
    """DCP opt-ins preserve eligibility and unrelated configuration restrictions."""
    if backend_name.startswith("ROCM_") and not current_platform.is_rocm():
        pytest.skip("ROCm-specific backend")
    try:
        backend_cls = AttentionBackendEnum[backend_name].get_class()
    except ImportError as error:
        pytest.skip(f"Optional backend dependency unavailable: {error}")

    config = AttentionSelectorConfig(
        head_size=576 if backend_cls.is_mla() else 128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=backend_cls.get_preferred_block_size(64),
        use_mla=backend_cls.is_mla(),
        use_sparse=backend_cls.is_sparse(),
    )
    kwargs = dict(
        device_capability=current_platform.get_device_capability(), **config._asdict()
    )
    invalid_without_dcp = backend_cls.validate_configuration(**kwargs)
    kwargs["use_dcp"] = True
    assert backend_cls.validate_configuration(**kwargs) == invalid_without_dcp


@pytest.mark.parametrize("device", ["cpu", "cuda", "hip"])
def test_fp32_fallback(device: str):
    """Test attention backend selection with fp32."""
    # Use default config (no backend specified)
    vllm_config = VllmConfig()

    with set_current_vllm_config(vllm_config):
        if device == "cpu":
            with patch("vllm.platforms.current_platform", CpuPlatform()):
                backend = get_attn_backend(16, torch.float32, None)
            assert backend.get_name() == "CPU_ATTN"

        elif device == "cuda":
            if CudaPlatform is None:
                pytest.skip("CudaPlatform not available")
            with patch("vllm.platforms.current_platform", CudaPlatform()):
                backend = get_attn_backend(16, torch.float32, None)
            assert backend.get_name() == "FLEX_ATTENTION"

        elif device == "hip":
            if RocmPlatform is None:
                pytest.skip("RocmPlatform not available")
            # ROCm backends do not support head_size=16 (minimum is 32).
            # No known HuggingFace transformer model uses head_size=16.
            # Revisit if a real model with this head size is identified
            # and accuracy-tested.
            with (
                patch("vllm.platforms.current_platform", RocmPlatform()),
                pytest.raises(ValueError, match="No valid attention backend"),
            ):
                get_attn_backend(16, torch.float32, None)


def test_invalid_backend():
    """Test that invalid attention backend names raise ValueError."""
    with (
        pytest.raises(ValueError),
    ):
        # Invalid backend name should raise ValueError when creating enum
        AttentionConfig(backend=AttentionBackendEnum["INVALID"])


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("tag", ["backbone", "dflash_head", "dspark_head"])
def test_dflash_dspark_model_tag_skips_pcp_backend_requirement(pcp_size, tag):
    """Backbone backend selection follows the configured PCP size, while
    rank-local DFlash/DSpark drafts do not require a PCP backend."""
    from contextlib import nullcontext

    from vllm.compilation.backends import set_model_tag

    with patch("vllm.platforms.current_platform", CpuPlatform()):
        vllm_config = VllmConfig()
    selector_configs: list[AttentionSelectorConfig] = []

    def record_selection(backend, attn_selector_config, num_heads=None, **kwargs):
        selector_configs.append(attn_selector_config)
        return object

    tag_ctx = nullcontext() if tag == "backbone" else set_model_tag(tag)
    with (
        set_current_vllm_config(vllm_config),
        patch.object(
            vllm_config.parallel_config, "prefill_context_parallel_size", pcp_size
        ),
        patch("vllm.v1.attention.selector._cached_get_attn_backend", record_selection),
        tag_ctx,
    ):
        get_attn_backend(16, torch.float16, None)

    expected = pcp_size > 1 and tag == "backbone"
    assert [config.use_pcp for config in selector_configs] == [expected]


@pytest.mark.parametrize("auto_value", ["auto", "AUTO", "Auto"])
def test_auto_backend_string(auto_value: str):
    """Test that 'auto' string value triggers automatic backend selection."""
    # Using "auto" should result in backend=None (automatic selection)
    attention_config = AttentionConfig(backend=auto_value)
    assert attention_config.backend is None


def test_auto_backend_selection_behavior():
    """Test that 'auto' backend behaves same as None (automatic selection)."""
    # Create config with explicit "auto"
    auto_config = AttentionConfig(backend="auto")

    # Create config with None (default)
    none_config = AttentionConfig(backend=None)

    # Both should have backend=None
    assert auto_config.backend is None
    assert none_config.backend is None

    # Both configs should result in the same automatic backend selection
    vllm_config_auto = VllmConfig(attention_config=auto_config)
    vllm_config_none = VllmConfig(attention_config=none_config)

    with (
        set_current_vllm_config(vllm_config_auto),
        patch("vllm.platforms.current_platform", CpuPlatform()),
    ):
        backend_auto = get_attn_backend(16, torch.float16, None)

    _cached_get_attn_backend.cache_clear()

    with (
        set_current_vllm_config(vllm_config_none),
        patch("vllm.platforms.current_platform", CpuPlatform()),
    ):
        backend_none = get_attn_backend(16, torch.float16, None)

    # Both should select the same backend
    assert backend_auto.get_name() == backend_none.get_name()


@pytest.mark.parametrize(
    "backend_name,flash_attn_version,should_succeed",
    [
        ("FLASH_ATTN", 3, True),  # FA3 supports per-head quant scales
        ("FLASH_ATTN", 2, False),  # FA2 does not support per-head quant scales
        ("FLASHINFER", None, False),  # FlashInfer does not support
        ("FLEX_ATTENTION", None, False),  # Flex does not support
    ],
)
@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="Attention backend FA3 is not supported on ROCm. This test can't succeed.",
)
def test_per_head_quant_scales_backend_selection(
    backend_name: str, flash_attn_version: Literal[2, 3, 4] | None, should_succeed: bool
):
    """Test backend selection when use_per_head_quant_scales=True."""
    # Clear cache to ensure fresh backend selection
    _cached_get_attn_backend.cache_clear()

    attention_config = AttentionConfig(
        backend=AttentionBackendEnum[backend_name],
        flash_attn_version=flash_attn_version,
    )
    cache_config = CacheConfig(block_size=64)
    vllm_config = VllmConfig(
        attention_config=attention_config, cache_config=cache_config
    )

    if CudaPlatform is None:
        pytest.skip("CudaPlatform not available")
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm.platforms.current_platform", CudaPlatform()),
    ):
        if backend_name == "FLASH_ATTN" and flash_attn_version == 3:
            if not torch.cuda.is_available():
                pytest.skip("FA3 requires CUDA")
            capability = torch.cuda.get_device_capability()
            if capability[0] != 9:
                pytest.skip("FA3 is only supported on Hopper (SM 9.x) GPUs")

        if should_succeed:
            backend = get_attn_backend(
                head_size=128,
                dtype=torch.float16,
                kv_cache_dtype="fp8",
                use_per_head_quant_scales=True,
            )
            assert backend.get_name() == backend_name
        else:
            with pytest.raises(ValueError) as exc_info:
                get_attn_backend(
                    head_size=128,
                    dtype=torch.float16,
                    kv_cache_dtype="fp8",
                    use_per_head_quant_scales=True,
                )
            assert backend_name in str(exc_info.value)


@pytest.mark.skipif(
    CudaPlatform is None and RocmPlatform is None,
    reason="CUDA or ROCm platform is required for this test",
)
@pytest.mark.parametrize("head_size", [64, 80, 96, 128, 192, 256])
def test_int4_per_token_head_head_size_selection(head_size: int):
    """INT4 per-token-head KV cache is selectable at any even head size.

    The Hadamard rotation the INT4 write path applies is now defined for
    non-power-of-two rows as well (it runs block-diagonally, see
    `fast_hadamard_transform`), so a model such as Phi-3 (head_size=96) must
    keep selecting TRITON_ATTN instead of being rejected.
    """
    vllm_config = VllmConfig(cache_config=CacheConfig(block_size=64))
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm.platforms.current_platform", (CudaPlatform or RocmPlatform)()),
    ):
        backend = get_attn_backend(
            head_size=head_size,
            dtype=torch.float16,
            kv_cache_dtype="int4_per_token_head",
        )
        assert backend.get_name() == "TRITON_ATTN"


@pytest.mark.parametrize(
    "backend_name,use_non_causal,should_succeed",
    [
        ("FLASH_ATTN", True, True),  # FlashAttn supports non-causal
        ("FLASH_ATTN", False, True),  # FlashAttn also works with causal
    ]
    + (
        [
            ("FLASHINFER", True, True),  # FlashInfer supports non-causal
            ("FLASHINFER", False, True),  # FlashInfer works with causal
        ]
        if CudaPlatform is not None
        else []
    ),
)
def test_non_causal_backend_selection(
    backend_name: str, use_non_causal: bool, should_succeed: bool
):
    """Test that use_non_causal on AttentionConfig controls backend filtering.

    DFlash draft model configs set use_non_causal=True on the
    AttentionConfig so only non-causal-capable backends are selected.
    The target model keeps use_non_causal=False (default) and can use
    any backend.
    """
    _cached_get_attn_backend.cache_clear()

    attention_config = AttentionConfig(
        backend=AttentionBackendEnum[backend_name],
        use_non_causal=use_non_causal,
    )
    cache_config = CacheConfig(block_size=16)
    vllm_config = VllmConfig(
        attention_config=attention_config, cache_config=cache_config
    )

    platform = CudaPlatform or RocmPlatform
    if platform is None:
        pytest.skip("CudaPlatform and RocmPlatform are not available")
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm.platforms.current_platform", platform()),
    ):
        if should_succeed:
            backend = get_attn_backend(
                head_size=128,
                dtype=torch.float16,
                kv_cache_dtype=None,
            )
            assert backend.get_name() == backend_name
        else:
            with pytest.raises(ValueError) as exc_info:
                get_attn_backend(
                    head_size=128,
                    dtype=torch.float16,
                    kv_cache_dtype=None,
                )
            assert "non-causal" in str(exc_info.value).lower()


def test_non_causal_autoselect_backend():
    """Test that when backend=None with use_non_causal=True, auto-selection
    picks a compatible backend.

    This simulates the DFlash scenario where the user doesn't specify
    --attention-backend or --speculative-config.attention_backend.
    The drafter inherits backend=None and auto-selects a backend that
    supports non-causal attention.
    """
    _cached_get_attn_backend.cache_clear()

    attention_config = AttentionConfig(
        backend=None,
        use_non_causal=True,
    )
    cache_config = CacheConfig(block_size=16)
    vllm_config = VllmConfig(
        attention_config=attention_config, cache_config=cache_config
    )

    platform = CudaPlatform or RocmPlatform
    if platform is None:
        pytest.skip("CudaPlatform and RocmPlatform are not available")
    with (
        set_current_vllm_config(vllm_config),
        patch("vllm.platforms.current_platform", platform()),
    ):
        backend = get_attn_backend(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype=None,
        )
        assert backend.supports_non_causal()


@pytest.mark.parametrize(
    "kv_cache_dtype",
    [
        "fp8_e5m2",
        "fp8_ds_mla",
        "fp8_inc",
        "nvfp4",
        "nvfp4_4over6",
        "fp8_per_token_head",
        "int8_per_token_head",
    ],
)
def test_flash_attn_rejects_unhandled_kv_cache_dtypes(kv_cache_dtype: CacheDType):
    """FlashAttentionBackend must not claim support for kv_cache dtypes
    that it cannot handle."""
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

    assert not FlashAttentionBackend.supports_kv_cache_dtype(kv_cache_dtype)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3"])
def test_flash_attn_accepts_handled_fp8_variants(
    kv_cache_dtype: CacheDType, monkeypatch: pytest.MonkeyPatch
):
    """FlashAttentionBackend must accept the two fp8 dtypes it can actually
    handle: 'fp8' (alias for fp8_e4m3fn) and 'fp8_e4m3'."""
    import vllm.v1.attention.backends.fa_utils as fa_utils_mod
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

    # The fp8 decision is made in fa_utils, using its own current_platform
    # binding, so patch is_xpu there (not on flash_attn's) to stay robust to
    # import order across earlier tests that patch vllm.platforms.current_platform.
    monkeypatch.setattr(fa_utils_mod.current_platform, "is_xpu", lambda: True)
    assert FlashAttentionBackend.supports_kv_cache_dtype(kv_cache_dtype)


blackwell_only = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="FA4 is CUDA-only"
)


@pytest.fixture
def blackwell_selection():
    with (
        patch.object(
            type(current_platform),
            "get_device_capability",
            return_value=DeviceCapability(10, 0),
        ),
        patch(
            "vllm.v1.attention.backends.fa_utils.is_fa_version_supported",
            return_value=True,
        ),
    ):
        yield


@pytest.fixture
def hopper_selection():
    with (
        patch.object(
            type(current_platform),
            "get_device_capability",
            return_value=DeviceCapability(9, 0),
        ),
        patch(
            "vllm.v1.attention.backends.fa_utils.is_fa_version_supported",
            return_value=True,
        ),
    ):
        yield


@blackwell_only
@pytest.mark.parametrize("use_hisparse", [False, True])
def test_hopper_sparse_mla_selects_flashinfer_with_hisparse(
    use_hisparse, hopper_selection
):
    """Head-512 sparse MLA prefers FlashInfer on Hopper, which supports
    HiSparse, so HiSparse keeps it."""
    vllm_config = VllmConfig()
    if use_hisparse:
        vllm_config.attention_config.hisparse_config = HiSparseConfig()
    with set_current_vllm_config(vllm_config):
        backend = get_attn_backend(
            512, torch.bfloat16, None, use_mla=True, use_sparse=True
        )
    assert backend.get_name() == "FLASHINFER_MLA_SPARSE_SM90"


@pytest.fixture
def sm120():
    with patch.object(
        type(current_platform),
        "get_device_capability",
        return_value=DeviceCapability(12, 0),
    ):
        yield


@blackwell_only
def test_sm120_selects_flashinfer_sparse_mla(sm120):
    with set_current_vllm_config(VllmConfig()):
        backend = get_attn_backend(
            512, torch.bfloat16, None, use_mla=True, use_sparse=True
        )
    assert backend.get_name() == "FLASHINFER_MLA_SPARSE_SM120"


@blackwell_only
def test_sm120_sparse_mla_has_no_hisparse_backend(sm120):
    """SM120's only sparse MLA backend has no validated HiSparse path, so
    HiSparse must fail selection rather than run on it."""
    vllm_config = VllmConfig()
    vllm_config.attention_config.hisparse_config = HiSparseConfig()
    with (
        set_current_vllm_config(vllm_config),
        pytest.raises(ValueError, match="HiSparse not supported"),
    ):
        get_attn_backend(512, torch.bfloat16, None, use_mla=True, use_sparse=True)


@blackwell_only
@pytest.mark.parametrize("use_mm_prefix", [False, True])
@pytest.mark.parametrize("flash_attn_version", [None, 3, 4])
def test_hopper_mm_prefix_selects_triton_flash_attn(
    use_mm_prefix, flash_attn_version, hopper_selection
):
    """Hopper selects the composite when its causal route resolves FA3 or FA4."""
    from vllm.engine.arg_utils import EngineArgs

    config = EngineArgs(
        model="google/gemma-4-31B-it",
        dtype="bfloat16",
        attention_config=AttentionConfig(flash_attn_version=flash_attn_version),
    ).create_engine_config()
    with set_current_vllm_config(config):
        backend = get_attn_backend(
            256, torch.bfloat16, None, use_mm_prefix=use_mm_prefix
        )
    expected = "TRITON_FLASH_ATTN" if use_mm_prefix else "FLASH_ATTN"
    assert backend.get_name() == expected


@blackwell_only
@pytest.mark.parametrize("use_mm_prefix", [False, True])
@pytest.mark.parametrize("kv_cache_dtype", [None, "fp8_e4m3"])
@pytest.mark.parametrize("selected", [None, AttentionBackendEnum.FLASHINFER])
def test_mm_prefix_selects_composite_without_changing_causal_default(
    use_mm_prefix, kv_cache_dtype, selected, blackwell_selection
):
    """The image-mask requirement must reach CUDA's automatic backend priority;
    selecting FLASHINFER serves it natively."""
    from vllm.engine.arg_utils import EngineArgs

    config = EngineArgs(
        model="google/gemma-4-31B-it",
        dtype="bfloat16",
        attention_config=AttentionConfig(backend=selected),
    ).create_engine_config()
    with set_current_vllm_config(config):
        backend = get_attn_backend(
            256, torch.bfloat16, kv_cache_dtype, use_mm_prefix=use_mm_prefix
        )
    composite = use_mm_prefix and selected is None
    assert backend.get_name() == ("TRITON_FLASHINFER" if composite else "FLASHINFER")


@blackwell_only
@pytest.mark.parametrize("selected", [None, AttentionBackendEnum.FLASHINFER])
@pytest.mark.parametrize("swizzled", [False, True])
def test_mm_prefix_nvfp4_needs_swizzled_flashinfer(
    selected, swizzled, blackwell_selection
):
    """An NVFP4 cache serves mm-prefix only on an explicit FLASHINFER whose
    wrapper reads the swizzled V scales."""
    from vllm.engine.arg_utils import EngineArgs

    config = EngineArgs(
        model="google/gemma-4-31B-it",
        dtype="bfloat16",
        kv_cache_dtype="nvfp4",
        attention_config=AttentionConfig(backend=selected),
    ).create_engine_config()
    supported = selected is not None and swizzled
    with (
        patch(
            "vllm.v1.attention.backends.flashinfer._MM_PREFIX_READS_SWIZZLED_V_SF",
            swizzled,
        ),
        set_current_vllm_config(config),
        nullcontext() if supported else pytest.raises(ValueError),
    ):
        backend = get_attn_backend(256, torch.bfloat16, "nvfp4", use_mm_prefix=True)
        assert backend.get_name() == "FLASHINFER"


@blackwell_only
@pytest.mark.parametrize(
    "feature_kwargs,reason",
    [
        ({"use_rswa": True}, "R-SWA not supported"),
        ({"kv_cache_dtype": "int8_per_token_head"}, "kv_cache_dtype not supported"),
        ({"block_size": 16}, "block_size not supported"),
        ({"use_dcp": True}, "DCP not supported"),
        ({"use_pcp": True}, "PCP not supported"),
        ({"use_adaptive_verification": True}, "device-cpu query lens mismatch"),
    ],
)
def test_composite_rejects_features_not_shared_by_both_routes(feature_kwargs, reason):
    """Automatic selection must not admit features only one child can execute."""
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.attention.backends.triton_flashinfer import TritonFlashInferBackend

    config = EngineArgs(
        model="google/gemma-4-31B-it", dtype="bfloat16"
    ).create_engine_config()
    args = dict(
        head_size=256,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=128,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=True,
        use_per_head_quant_scales=False,
        device_capability=DeviceCapability(10, 0),
        attn_type=AttentionType.DECODER,
    )
    args.update(feature_kwargs)
    with set_current_vllm_config(config):
        reasons = TritonFlashInferBackend.validate_configuration(**args)
    assert any(reason in message for message in reasons), reasons


@blackwell_only
def test_rswa_selection_does_not_reuse_causal_result(blackwell_selection):
    """An R-SWA requirement must invalidate a previously cached causal selection."""
    from vllm.engine.arg_utils import EngineArgs

    config = EngineArgs(
        model="google/gemma-4-31B-it",
        dtype="bfloat16",
        attention_config=AttentionConfig(
            backend=AttentionBackendEnum.TRITON_FLASHINFER
        ),
    ).create_engine_config()
    with set_current_vllm_config(config):
        assert (
            get_attn_backend(256, torch.bfloat16, None).get_name()
            == "TRITON_FLASHINFER"
        )
        config.model_config.model_arch_config.rswa_window = 128
        with pytest.raises(ValueError, match="R-SWA"):
            get_attn_backend(256, torch.bfloat16, None)
        config.attention_config.backend = AttentionBackendEnum.TRITON_ATTN
        assert get_attn_backend(256, torch.bfloat16, None).get_name() == "TRITON_ATTN"


@blackwell_only
@pytest.mark.parametrize(
    ("architecture", "kv_cache_dtype", "expected"),
    [
        ("Gemma4ForConditionalGeneration", "nvfp4", "FLASHINFER"),
        ("Gemma4ForConditionalGeneration", "nvfp4_4over6", "TRITON_ATTN"),
        ("Gemma4ForConditionalGeneration", "auto", "TRITON_ATTN"),
        ("DiffusionGemmaForBlockDiffusion", "nvfp4", "TRITON_ATTN"),
        ("EmbeddingGemma2Model", "nvfp4", "TRITON_ATTN"),
    ],
)
def test_gemma4_without_fa4_backend(architecture, kv_cache_dtype, expected):
    from vllm.config import ModelConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models.config import Gemma4Config

    config = EngineArgs(
        model="google/gemma-4-31B-it", language_model_only=True
    ).create_engine_config()
    config.attention_config.backend = None
    config.cache_config.cache_dtype = kv_cache_dtype
    with (
        patch(
            "vllm.v1.attention.backends.fa_utils.is_fa_version_supported",
            return_value=False,
        ),
        patch.object(ModelConfig, "architecture", architecture),
    ):
        Gemma4Config.verify_and_update_config(config)
    assert config.attention_config.backend == AttentionBackendEnum[expected]


def test_cache_config_kv_sharing_fast_prefill_tristate():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    default_cfg = CacheConfig()
    assert default_cfg.kv_sharing_fast_prefill is False
    assert default_cfg.user_specified_kv_sharing_fast_prefill is False

    explicit_false = CacheConfig(kv_sharing_fast_prefill=False)
    assert explicit_false.kv_sharing_fast_prefill is False
    assert explicit_false.user_specified_kv_sharing_fast_prefill is True

    explicit_true = CacheConfig(kv_sharing_fast_prefill=True)
    assert explicit_true.kv_sharing_fast_prefill is True
    assert explicit_true.user_specified_kv_sharing_fast_prefill is True

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    default_args = EngineArgs.from_cli_args(parser.parse_args([]))
    assert default_args.kv_sharing_fast_prefill is None

    opt_out_args = EngineArgs.from_cli_args(
        parser.parse_args(["--no-kv-sharing-fast-prefill"])
    )
    assert opt_out_args.kv_sharing_fast_prefill is False


def _make_gemma4_verify_config(**overrides):
    from types import SimpleNamespace

    arch_layers = [SimpleNamespace(head_size=16) for _ in range(4)]

    class _ArchConfig:
        total_num_hidden_layers = 4

        def __getitem__(self, idx):
            return arch_layers[idx]

    hf_text_config = SimpleNamespace(
        layer_types=["sliding_attention"] * 4,
        num_kv_shared_layers=2,
    )
    model_config = SimpleNamespace(
        architecture="Gemma4ForConditionalGeneration",
        architectures=["Gemma4ForConditionalGeneration"],
        hf_text_config=hf_text_config,
        model_arch_config=_ArchConfig(),
        is_diffusion=False,
        runner_type="generate",
        convert_type="none",
        pooler_config=None,
    )
    cache_config = CacheConfig()
    parallel_config = SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASH_ATTN,
        flash_attn_version=None,
    )
    cfg = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        attention_config=attention_config,
        speculative_config=None,
        aux_output_config=SimpleNamespace(enabled=False),
        lora_config=None,
    )
    for key, value in overrides.items():
        if key in (
            "model_config",
            "cache_config",
            "parallel_config",
            "attention_config",
        ) and isinstance(value, dict):
            for k, v in value.items():
                setattr(getattr(cfg, key), k, v)
        elif key == "hf_text_config" and isinstance(value, dict):
            for k, v in value.items():
                setattr(hf_text_config, k, v)
        else:
            setattr(cfg, key, value)
    return cfg


def test_gemma4_kv_sharing_fast_prefill_auto_enable_and_opt_out(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.models.config import Gemma4Config

    # Eligible Gemma4 E2B/E4B-like config auto-enables when user did not specify.
    for arch in (
        "Gemma4ForCausalLM",
        "Gemma4ForConditionalGeneration",
        "Gemma4UnifiedForConditionalGeneration",
    ):
        cfg = _make_gemma4_verify_config(model_config={"architecture": arch})
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is True

    # Both Hopper (TRITON_FLASH_ATTN) and Blackwell (TRITON_FLASHINFER)
    # composite backends support kv_sharing_fast_prefill.
    for backend in (
        AttentionBackendEnum.TRITON_FLASH_ATTN,
        AttentionBackendEnum.TRITON_FLASHINFER,
    ):
        cfg = _make_gemma4_verify_config(attention_config={"backend": backend})
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is True, backend

    # Explicit user opt-out (--no-kv-sharing-fast-prefill) is never overridden.
    opt_out_cfg = _make_gemma4_verify_config(
        cache_config=CacheConfig(kv_sharing_fast_prefill=False)
    )
    Gemma4Config.verify_and_update_config(opt_out_cfg)
    assert opt_out_cfg.cache_config.kv_sharing_fast_prefill is False

    # num_kv_shared_layers == 0 disables even if user set True, and warns.
    zero_shared_cfg = _make_gemma4_verify_config(
        hf_text_config={"num_kv_shared_layers": 0},
        cache_config=CacheConfig(kv_sharing_fast_prefill=True),
    )
    Gemma4Config.verify_and_update_config(zero_shared_cfg)
    assert zero_shared_cfg.cache_config.kv_sharing_fast_prefill is False

    # Heterogeneous fallback when num_kv_shared_layers == 0 never auto-enables.
    zero_shared_default = _make_gemma4_verify_config(
        hf_text_config={"num_kv_shared_layers": 0}
    )
    Gemma4Config.verify_and_update_config(zero_shared_default)
    assert zero_shared_default.cache_config.kv_sharing_fast_prefill is False

    # Negative eligibility checks:
    disqualifiers = [
        {"model_config": {"architecture": "EmbeddingGemma2Model"}},
        {"model_config": {"architecture": "DiffusionGemmaForBlockDiffusion"}},
        {"model_config": {"is_diffusion": True}},
        {"model_config": {"runner_type": "pooling"}},
        {"model_config": {"convert_type": "embed"}},
        {"model_config": {"pooler_config": object()}},
        {"speculative_config": object()},
        {"parallel_config": {"pipeline_parallel_size": 2}},
        {"parallel_config": {"prefill_context_parallel_size": 2}},
        {"parallel_config": {"decode_context_parallel_size": 2}},
        {"aux_output_config": SimpleNamespace(enabled=True)},
        {"attention_config": {"backend": AttentionBackendEnum.FLEX_ATTENTION}},
    ]
    for override in disqualifiers:
        cfg = _make_gemma4_verify_config(**override)
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is False, override

    # VLLM_BATCH_INVARIANT=1 prevents auto-enablement.
    with monkeypatch.context() as m:
        m.setenv("VLLM_BATCH_INVARIANT", "1")
        cfg = _make_gemma4_verify_config()
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is False

    # Standalone CPU + LoRA prevents auto-enablement.
    with patch.object(
        current_platform, "uses_standalone_cpu_model_runner", return_value=True
    ):
        cfg = _make_gemma4_verify_config(lora_config=object())
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is False

    # Explicit user --kv-sharing-fast-prefill (True) MUST be force-disabled on
    # hard architectural/platform disqualifiers (eliminating split-brain).
    hard_disqualifiers: list[dict[str, Any]] = [
        {"parallel_config": {"pipeline_parallel_size": 2}},
        {"parallel_config": {"enable_expert_parallel": True}},
        {
            "parallel_config": {"data_parallel_size": 2},
            "model_config": {"is_moe": True},
        },
        {"model_config": {"is_diffusion": True}},
        {"model_config": {"runner_type": "pooling"}},
        {
            "cache_config": CacheConfig(
                kv_sharing_fast_prefill=True, cache_dtype="turboquant_k8v4"
            )
        },
        {
            "cache_config": CacheConfig(
                kv_sharing_fast_prefill=True, cache_dtype="ultraquant_4bit"
            )
        },
        {"attention_config": {"backend": AttentionBackendEnum.FLEX_ATTENTION}},
    ]
    for override in hard_disqualifiers:
        if "cache_config" not in override:
            override = {
                **override,
                "cache_config": CacheConfig(kv_sharing_fast_prefill=True),
            }
        cfg = _make_gemma4_verify_config(**override)
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is False, override

    # Unsupported platform also disables explicit True.
    with (
        patch.object(current_platform, "is_cuda_alike", return_value=False),
        patch.object(current_platform, "is_cpu", return_value=False),
    ):
        cfg = _make_gemma4_verify_config(
            cache_config=CacheConfig(kv_sharing_fast_prefill=True)
        )
        Gemma4Config.verify_and_update_config(cfg)
        assert cfg.cache_config.kv_sharing_fast_prefill is False

    # compile_factors distinguishes kv_sharing_fast_prefill True vs False,
    # while ignoring user_specified_kv_sharing_fast_prefill.
    from vllm.config.utils import hash_config

    assert hash_config(CacheConfig()) == hash_config(
        CacheConfig(kv_sharing_fast_prefill=False)
    )
    assert hash_config(CacheConfig(kv_sharing_fast_prefill=False)) != hash_config(
        CacheConfig(kv_sharing_fast_prefill=True)
    )
