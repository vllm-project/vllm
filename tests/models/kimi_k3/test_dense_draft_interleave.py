# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests: the Kimi K3.1 MLA draft's attention backend under DCP at a KV
interleave other than 1 (`configure_dense_draft`). FlashInfer's MLA DCP decode
masks causal draft rows with interleave-1 positions, so the draft takes
KIMI_K3_KV_BALANCED_MLA wherever the final interleave is (or will be) not 1."""

from types import SimpleNamespace

import pytest

from vllm.models.kimi_k3.nvidia.dense_draft import (
    configure_dense_draft,
    draft_needs_interleaved_dcp,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

pytestmark = pytest.mark.skipif(current_platform.is_rocm(), reason="CUDA backends")


class _KV:
    is_kv_transfer_instance = True

    def __init__(self, connector: str):
        self._connector = connector

    def has_connector(self, name: str) -> bool:
        return name == self._connector


def _vllm_config(dcp=8, interleave=1, auto=True, kv=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            cp_kv_cache_interleave_size=interleave,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=auto,
        ),
        kv_transfer_config=kv,
        speculative_config=None,
        cache_config=SimpleNamespace(block_size=1024),
        model_config=SimpleNamespace(max_model_len=1 << 18),
    )


def _spec(backend=None):
    draft = SimpleNamespace(hf_text_config=SimpleNamespace(kv_lora_rank=512))
    return SimpleNamespace(
        method="dspark",
        draft_model_config=draft,
        attention_backend=backend,
        kv_cache_dtype=None,
    )


TEXT = SimpleNamespace(linear_attn_config=object())


@pytest.mark.parametrize(
    ("cfg", "backend"),
    [
        (None, AttentionBackendEnum.FLASHINFER_MLA),
        (_vllm_config(), AttentionBackendEnum.FLASHINFER_MLA),
        (_vllm_config(dcp=1, interleave=64), AttentionBackendEnum.FLASHINFER_MLA),
        (_vllm_config(interleave=64), AttentionBackendEnum.KIMI_K3_KV_BALANCED_MLA),
        # NIXL raises an interleave that was not set to the KV block later.
        (
            _vllm_config(kv=_KV("NixlPullConnector")),
            AttentionBackendEnum.KIMI_K3_KV_BALANCED_MLA,
        ),
        (
            _vllm_config(kv=_KV("NixlPullConnector"), auto=False),
            AttentionBackendEnum.FLASHINFER_MLA,
        ),
    ],
)
def test_mla_draft_backend(cfg, backend):
    spec = _spec()
    configure_dense_draft(spec, TEXT, cfg)
    assert spec.attention_backend == backend
    assert spec.kv_cache_dtype == "fp8"
    assert draft_needs_interleaved_dcp(cfg) is (
        backend == AttentionBackendEnum.KIMI_K3_KV_BALANCED_MLA
    )


def test_config_without_parallel_config():
    """A config that carries no parallel config (no DCP): FlashInfer MLA."""
    spec = _spec()
    configure_dense_draft(spec, TEXT, SimpleNamespace())
    assert spec.attention_backend == AttentionBackendEnum.FLASHINFER_MLA


def test_explicit_draft_backend_is_kept():
    spec = _spec(AttentionBackendEnum.FLASHINFER_MLA)
    configure_dense_draft(spec, TEXT, _vllm_config(interleave=64))
    assert spec.attention_backend == AttentionBackendEnum.FLASHINFER_MLA
