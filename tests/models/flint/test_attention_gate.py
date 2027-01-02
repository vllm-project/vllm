# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint's SM100 kernels are gated by device family, and any other GPU must
get an attention backend that can run with sinks and Flint's KV-cache layout."""

import pytest

from vllm.models.flint import model as flint_model
from vllm.platforms import current_platform
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
from vllm.v1.attention.backends.flashinfer import FlashInferImpl
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl


def _impl(cls: type) -> object:
    return object.__new__(cls)  # only the type is checked


@pytest.mark.parametrize("cls", [FlashInferImpl, TritonAttentionImpl])
def test_generic_path_accepts_flashinfer_and_triton(cls):
    flint_model._check_attention_impl(_impl(cls), flint_decode=False)


def test_decode_kernels_require_flashinfer():
    flint_model._check_attention_impl(_impl(FlashInferImpl), flint_decode=True)
    with pytest.raises(ValueError, match="TritonAttentionImpl"):
        flint_model._check_attention_impl(_impl(TritonAttentionImpl), flint_decode=True)


def test_other_backends_fail_closed_with_hint():
    with pytest.raises(ValueError, match="--attention-backend TRITON_ATTN"):
        flint_model._check_attention_impl(_impl(FlashAttentionImpl), flint_decode=False)


def test_kernels_off_below_sm100(monkeypatch):
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: False
    )
    assert not flint_model._flint_kernels(None)
