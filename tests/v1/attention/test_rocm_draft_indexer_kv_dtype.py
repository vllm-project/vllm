# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which DSA indexer caches use MXFP4 on ROCm when the target selects it:
the MTP draft's follow the target unless `draft_indexer_kv_dtype` is "fp8"."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-only", allow_module_level=True)

from vllm.models.deepseek_v32.amd import rocm  # noqa: E402


def _config(architectures, draft_indexer_kv_dtype="auto", num_hidden_layers=78):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=architectures,
            hf_text_config=SimpleNamespace(num_hidden_layers=num_hidden_layers),
        ),
        attention_config=SimpleNamespace(draft_indexer_kv_dtype=draft_indexer_kv_dtype),
    )


@pytest.mark.parametrize(
    ("architectures", "prefix", "expected"),
    [
        # Target model: decoder layers 0..77 are the target's, 78 is the NextN layer.
        (["GlmMoeDsaForCausalLM"], "model.layers.0.self_attn.indexer.k_cache", False),
        (["GlmMoeDsaForCausalLM"], "model.layers.77.self_attn.indexer.k_cache", False),
        (["GlmMoeDsaForCausalLM"], "model.layers.78.self_attn.indexer.k_cache", True),
        # The draft model built from the MTP config.
        (["DeepseekV32MTPModel"], "model.layers.78.self_attn.indexer.k_cache", True),
        (["DeepseekV32MTPModel"], "model.layers.0.self_attn.indexer.k_cache", True),
        # No layer index in the prefix: only the architecture decides.
        (["DeepseekV32ForCausalLM"], "indexer.k_cache", False),
    ],
)
def test_is_mtp_draft_layer(architectures, prefix, expected):
    assert rocm._is_mtp_draft_layer(_config(architectures), prefix) is expected


@pytest.mark.parametrize("target_mxfp4", [True, False])
@pytest.mark.parametrize("draft_indexer_kv_dtype", ["auto", "fp8"])
@pytest.mark.parametrize(
    ("architectures", "prefix", "is_draft"),
    [
        (["GlmMoeDsaForCausalLM"], "model.layers.3.self_attn.indexer.k_cache", False),
        (["DeepseekV32MTPModel"], "model.layers.78.self_attn.indexer.k_cache", True),
    ],
)
def test_uses_mxfp4_indexer_cache(
    target_mxfp4, draft_indexer_kv_dtype, architectures, prefix, is_draft
):
    config = _config(architectures, draft_indexer_kv_dtype)
    with patch.object(rocm, "dsa_indexer_uses_fp4", return_value=target_mxfp4):
        got = rocm._uses_mxfp4_indexer_cache(config, prefix)
    keep_draft_fp8 = is_draft and draft_indexer_kv_dtype == "fp8"
    assert got is (target_mxfp4 and not keep_draft_fp8)
