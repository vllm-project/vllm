# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for CUDA attention backend selection and probe error handling.

Environment-shaped probe failures (missing packages, unreadable caches,
broken driver installs) must mark the backend unavailable rather than
terminating engine init; programming errors must still propagate.
See https://github.com/vllm-project/vllm/issues/51658.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm.platforms.cuda import CudaPlatform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
from vllm.v1.attention.selector import AttentionSelectorConfig

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA-specific tests"
)

SELECTOR_CONFIG = AttentionSelectorConfig(
    head_size=64,
    dtype=torch.float16,
    kv_cache_dtype=None,
    block_size=16,
)

SM90 = DeviceCapability(major=9, minor=0)


@pytest.mark.parametrize(
    "exc",
    [
        ImportError("flashinfer is not installed"),
        PermissionError(13, "Permission denied", "/root/.cache/flashinfer"),
        OSError("libcuda.so.1: cannot open shared object file"),
    ],
)
def test_get_valid_backends_records_environment_failure(exc):
    with patch("vllm.platforms.cuda._get_attn_backend_class", side_effect=exc):
        valid, invalid_reasons = CudaPlatform.get_valid_backends(
            device_capability=SM90,
            attn_selector_config=SELECTOR_CONFIG,
            num_heads=32,
        )
    assert valid == []
    assert invalid_reasons
    for _priority, reasons in invalid_reasons.values():
        assert reasons == [f"{type(exc).__name__}: {exc}"]


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("CUDA error: no kernel image is available"),
        AttributeError("module has no attribute 'get_builder_cls'"),
        KeyboardInterrupt(),
    ],
)
def test_get_valid_backends_propagates_unexpected_errors(exc):
    with (
        patch("vllm.platforms.cuda._get_attn_backend_class", side_effect=exc),
        pytest.raises(type(exc)),
    ):
        CudaPlatform.get_valid_backends(
            device_capability=SM90,
            attn_selector_config=SELECTOR_CONFIG,
            num_heads=32,
        )


def test_get_valid_backends_keeps_probing_after_failure():
    healthy = MagicMock()
    healthy.validate_configuration.return_value = []
    side_effects = [OSError("probe failed")] + [healthy] * 32

    with patch("vllm.platforms.cuda._get_attn_backend_class", side_effect=side_effects):
        valid, invalid_reasons = CudaPlatform.get_valid_backends(
            device_capability=SM90,
            attn_selector_config=SELECTOR_CONFIG,
            num_heads=32,
        )
    assert len(invalid_reasons) == 1
    assert valid


def test_sm90_nope_mla_prefers_flashinfer_without_changing_rope_order():
    backend_cls = MagicMock()
    backend_cls.validate_configuration.return_value = []
    sparse_backends = {
        AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM90,
    }

    def sparse_order(head_size: int) -> list[AttentionBackendEnum]:
        config = SELECTOR_CONFIG._replace(
            head_size=head_size,
            use_mla=True,
            use_sparse=True,
        )
        with patch(
            "vllm.platforms.cuda._get_attn_backend_class",
            return_value=backend_cls,
        ):
            valid, _ = CudaPlatform.get_valid_backends(
                device_capability=SM90,
                attn_selector_config=config,
                num_heads=32,
            )
        return [
            candidate.backend
            for candidate in valid
            if candidate.backend in sparse_backends
        ]

    assert sparse_order(512) == [
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM90,
        AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE,
    ]
    assert sparse_order(576) == [
        AttentionBackendEnum.FLASH_ATTN_MLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM90,
    ]


def test_selected_backend_probe_failure_raises_value_error_with_cause():
    exc = OSError("libcuda.so.1: cannot open shared object file")
    with (
        patch("vllm.platforms.cuda._get_attn_backend_class", side_effect=exc),
        patch.object(CudaPlatform, "get_device_capability", return_value=SM90),
        pytest.raises(ValueError, match="OSError") as excinfo,
    ):
        CudaPlatform.get_attn_backend_cls(
            selected_backend=AttentionBackendEnum.FLASH_ATTN,
            attn_selector_config=SELECTOR_CONFIG,
            num_heads=32,
        )
    assert excinfo.value.__cause__ is exc


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (12, 0)])
@pytest.mark.parametrize("cache_dtype", ["turboquant_k8v4", "turboquant_4bit_nc"])
def test_turboquant_boundary_layers_share_a_layout(capability, cache_dtype):
    """Native-dtype boundary layers must share a KV layout with TURBOQUANT."""
    vllm_config = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))

    def resolve(kv_cache_dtype):
        path = CudaPlatform.get_attn_backend_cls(
            selected_backend=None,
            attn_selector_config=SELECTOR_CONFIG._replace(
                head_size=128, kv_cache_dtype=kv_cache_dtype
            ),
            num_heads=32,
        )
        return resolve_obj_by_qualname(path)

    with (
        patch.object(
            CudaPlatform,
            "get_device_capability",
            return_value=DeviceCapability(*capability),
        ),
        set_current_vllm_config(vllm_config),
    ):
        quantized_backend = resolve(cache_dtype)
        assert quantized_backend is AttentionBackendEnum.TURBOQUANT.get_class()
        # Raises when the intersection is empty, which is the startup failure.
        assert get_supported_kv_cache_layouts([resolve("auto"), quantized_backend])


@pytest.mark.parametrize("cache_dtype", ["turboquant_k8v4", "turboquant_4bit_nc"])
def test_turboquant_starts_with_automatic_backend_selection(vllm_runner, cache_dtype):
    """The engine starts and answers when boundary layers pick their own backend."""
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        kv_cache_dtype=cache_dtype,
        max_model_len=1024,
        enforce_eager=True,
    ) as llm:
        outputs = llm.generate_greedy(["The capital of France is"], max_tokens=8)
    assert "Paris" in outputs[0][1]
