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
from transformers import DeepseekV2Config

from tests.config_utils import create_test_vllm_config
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.platforms.cuda import CudaPlatform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.registry import AttentionBackendEnum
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


@pytest.mark.parametrize(
    ("head_size", "kv_lora_rank", "kv_cache_dtype", "flashmla_valid"),
    [
        (576, 512, "fp8", True),
        (576, 512, "fp8_e4m3", True),
        (576, 512, "auto", True),
        (512, 512, "fp8", False),
        (512, 512, "fp8_e4m3", False),
        (512, 512, "auto", True),
        (512, 448, "auto", False),
        (320, 256, "fp8", False),
        (320, 256, "auto", False),
    ],
)
def test_sm90_dense_flashmla_requires_kernel_head_size(
    head_size, kv_lora_rank, kv_cache_dtype, flashmla_valid
):
    config = SELECTOR_CONFIG._replace(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=64,
        use_mla=True,
    )
    vllm_config = create_test_vllm_config(
        DeepseekV2Config(
            architectures=["DeepseekV2ForCausalLM"],
            vocab_size=1024,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=128,
            qk_rope_head_dim=head_size - kv_lora_rank,
            v_head_dim=128,
        ),
        model_config_kwargs={"max_model_len": 2048},
    )
    with (
        # The host GPU may not be the SM90 that this test selects for.
        patch(
            "vllm.v1.attention.ops.flashmla.is_flashmla_dense_supported",
            return_value=(True, None),
        ),
        set_current_vllm_config(vllm_config),
    ):
        valid, _ = CudaPlatform.get_valid_backends(
            device_capability=SM90,
            attn_selector_config=config,
            num_heads=32,
        )

    # FLASH_ATTN_MLA availability depends on the host build.
    backends = [
        candidate.backend
        for candidate in valid
        if candidate.backend != AttentionBackendEnum.FLASH_ATTN_MLA
    ]
    expected = [AttentionBackendEnum.TRITON_MLA]
    if flashmla_valid:
        expected.insert(0, AttentionBackendEnum.FLASHMLA)
    assert backends == expected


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
