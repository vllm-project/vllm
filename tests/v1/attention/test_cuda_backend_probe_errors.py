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


@pytest.mark.parametrize(
    (
        "capability",
        "use_spec_decode",
        "use_non_causal",
        "use_dcp",
        "expected_first",
    ),
    [
        (DeviceCapability(8, 0), True, False, False, AttentionBackendEnum.FLASHINFER),
        (DeviceCapability(8, 0), False, False, False, AttentionBackendEnum.FLASH_ATTN),
        (DeviceCapability(8, 0), True, True, False, AttentionBackendEnum.FLASH_ATTN),
        (DeviceCapability(8, 0), True, False, True, AttentionBackendEnum.FLASH_ATTN),
        (DeviceCapability(8, 6), True, False, False, AttentionBackendEnum.FLASH_ATTN),
        (DeviceCapability(8, 9), True, False, False, AttentionBackendEnum.FLASH_ATTN),
        (DeviceCapability(9, 0), True, False, False, AttentionBackendEnum.FLASH_ATTN),
    ],
)
def test_sm80_spec_decode_prefers_flashinfer_over_flash_attn(
    capability: DeviceCapability,
    use_spec_decode: bool,
    use_non_causal: bool,
    use_dcp: bool,
    expected_first: AttentionBackendEnum,
):
    from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config

    backend_cls = MagicMock()
    backend_cls.validate_configuration.return_value = []
    config = SELECTOR_CONFIG._replace(
        head_size=128,
        dtype=torch.bfloat16,
        use_non_causal=use_non_causal,
        use_dcp=use_dcp,
    )
    vllm_config = VllmConfig(
        speculative_config=(
            SpeculativeConfig(method="ngram", num_speculative_tokens=3)
            if use_spec_decode
            else None
        )
    )
    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.platforms.cuda._get_attn_backend_class",
            return_value=backend_cls,
        ),
    ):
        valid, _ = CudaPlatform.get_valid_backends(
            device_capability=capability,
            attn_selector_config=config,
            num_heads=32,
        )
    assert [c.backend for c in valid[:2]] == (
        [AttentionBackendEnum.FLASHINFER, AttentionBackendEnum.FLASH_ATTN]
        if expected_first == AttentionBackendEnum.FLASHINFER
        else [AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.FLASHINFER]
    )


def test_sm80_spec_decode_falls_back_to_flash_attn_when_flashinfer_unavailable():
    from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config

    healthy = MagicMock()
    healthy.validate_configuration.return_value = []

    def probe_backend(backend: AttentionBackendEnum):
        if backend == AttentionBackendEnum.FLASHINFER:
            raise ImportError("flashinfer is not installed")
        return healthy

    config = SELECTOR_CONFIG._replace(head_size=128, dtype=torch.bfloat16)
    vllm_config = VllmConfig(
        speculative_config=SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    )
    with (
        set_current_vllm_config(vllm_config),
        patch(
            "vllm.platforms.cuda._get_attn_backend_class",
            side_effect=probe_backend,
        ),
    ):
        valid, invalid_reasons = CudaPlatform.get_valid_backends(
            device_capability=DeviceCapability(8, 0),
            attn_selector_config=config,
            num_heads=32,
        )
    assert AttentionBackendEnum.FLASHINFER in invalid_reasons
    assert valid[0].backend == AttentionBackendEnum.FLASH_ATTN


def test_sm80_spec_decode_selector_cache_and_explicit_override():
    from vllm.config import (
        AttentionConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.v1.attention.selector import _cached_get_attn_backend, get_attn_backend

    sm80 = DeviceCapability(8, 0)

    def make_mock_backend(name: str):
        cls = MagicMock()
        cls.get_name.return_value = name
        cls.validate_configuration.return_value = []
        cls.full_cls_name.return_value = ("mock_mod", name)
        return cls

    backends = {
        AttentionBackendEnum.FLASH_ATTN: make_mock_backend("FLASH_ATTN"),
        AttentionBackendEnum.FLASHINFER: make_mock_backend("FLASHINFER"),
    }

    def get_backend_cls(backend: AttentionBackendEnum):
        if backend in backends:
            return backends[backend]
        raise ImportError(f"{backend.name} unavailable")

    def resolve_qualname(path: str):
        return backends[AttentionBackendEnum[path.split(".")[-1]]]

    spec_cfg = SpeculativeConfig(method="ngram", num_speculative_tokens=3)
    _cached_get_attn_backend.cache_clear()
    try:
        with (
            patch.object(CudaPlatform, "get_device_capability", return_value=sm80),
            patch(
                "vllm.platforms.cuda._get_attn_backend_class",
                side_effect=get_backend_cls,
            ),
            patch(
                "vllm.v1.attention.selector.resolve_obj_by_qualname",
                side_effect=resolve_qualname,
            ),
        ):
            with set_current_vllm_config(VllmConfig()):
                assert (
                    get_attn_backend(128, torch.bfloat16, None).get_name()
                    == "FLASH_ATTN"
                )

            with set_current_vllm_config(VllmConfig(speculative_config=spec_cfg)):
                assert (
                    get_attn_backend(128, torch.bfloat16, None).get_name()
                    == "FLASHINFER"
                )

            cfg_override = VllmConfig(
                attention_config=AttentionConfig(
                    backend=AttentionBackendEnum.FLASH_ATTN
                ),
                speculative_config=spec_cfg,
            )
            with set_current_vllm_config(cfg_override):
                assert (
                    get_attn_backend(128, torch.bfloat16, None).get_name()
                    == "FLASH_ATTN"
                )
    finally:
        _cached_get_attn_backend.cache_clear()
