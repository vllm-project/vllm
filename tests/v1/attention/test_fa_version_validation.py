# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An explicitly requested flash_attn_version that cannot run makes the
FlashAttention backends report an unsupported combination at backend selection,
instead of failing later in attention forward. The device capability and the
supported versions are mocked, so no GPU is needed."""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.platforms.interface import DeviceCapability

fa_interface = pytest.importorskip(
    "vllm.vllm_flash_attn.flash_attn_interface",
    reason="requires compiled CUDA flash-attention extensions",
    exc_type=ImportError,
)

from vllm.v1.attention.backends.fa_utils import get_flash_attn_version  # noqa: E402
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend  # noqa: E402
from vllm.v1.attention.backends.mla.flashattn_mla import (  # noqa: E402
    FlashAttnMLABackend,
)


@contextmanager
def _device(capability, supported_versions, requested):
    platform = MagicMock()
    platform.is_xpu.return_value = False
    platform.is_rocm.return_value = False
    platform.get_device_capability.return_value = capability
    config = MagicMock()
    config.attention_config.flash_attn_version = requested
    config.model_config.is_diffusion = False
    with (
        patch("vllm.v1.attention.backends.fa_utils.current_platform", platform),
        patch.object(
            fa_interface,
            "is_fa_version_supported",
            side_effect=lambda v: v in supported_versions,
        ),
        patch.object(
            fa_interface, "fa_version_unsupported_reason", return_value="mocked"
        ),
        patch("vllm.config.get_current_vllm_config_or_none", return_value=config),
    ):
        yield


def _combination(backend, capability):
    return backend.supports_combination(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype=None,
        block_size=16,
        use_mla=backend is FlashAttnMLABackend,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=capability,
    )


SM89 = DeviceCapability(8, 9)
SM100 = DeviceCapability(10, 0)


@pytest.mark.parametrize("requested", [3, 4])
def test_unsupported_request_is_an_unsupported_combination(requested):
    with _device(SM89, {2}, requested):
        reason = _combination(FlashAttentionBackend, SM89)
    assert reason is not None
    assert f"flash_attn_version={requested}" in reason
    assert "[2]" in reason


def test_automatic_selection_is_unaffected():
    with _device(SM89, {2}, None):
        assert _combination(FlashAttentionBackend, SM89) is None


def test_request_served_by_a_fallback_is_accepted():
    # FA3 is not used on Blackwell; get_flash_attn_version falls back to FA4.
    with _device(SM100, {2, 4}, 3):
        assert _combination(FlashAttentionBackend, SM100) is None


def test_mla_backend_reports_an_unsupported_request():
    with (
        _device(SM89, {2}, 3),
        patch(
            "vllm.v1.attention.backends.mla.flashattn_mla.flash_attn_supports_mla",
            return_value=True,
        ),
    ):
        reason = _combination(FlashAttnMLABackend, SM89)
    assert reason is not None and "flash_attn_version=3" in reason


def test_get_flash_attn_version_does_not_raise():
    with _device(SM89, {2}, 3):
        assert get_flash_attn_version() is None
