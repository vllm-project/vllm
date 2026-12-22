# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for Muse Glimmer's default attention backends."""

import pytest
from transformers import MuseGlimmerConfig

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import AttentionConfig, ParallelConfig, SpeculativeConfig
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "capability,attention,dcp,drafts,expected",
    [
        (86, {}, 1, False, {"sliding_window": "TRITON_ATTN"}),
        (90, {}, 1, False, {}),
        # The user's choice wins.
        (86, {"backend": "FLASH_ATTN"}, 1, False, {}),
        (86, {"flash_attn_version": 2}, 1, False, {}),
        # Triton does not support DCP.
        (86, {}, 2, False, {}),
        (86, {}, 1, True, {}),
    ],
    ids=["sm86", "sm90", "user_backend", "user_fa_version", "dcp", "drafts"],
)
def test_sliding_window_backend_default(
    monkeypatch, capability, attention, dcp, drafts, expected
) -> None:
    model_config = create_test_model_config(
        MuseGlimmerConfig(architectures=["MuseGlimmerForConditionalGeneration"])
    )
    # DCP needs more TP ranks than the model has KV heads (2).
    parallel_config = ParallelConfig(
        tensor_parallel_size=2 * dcp, decode_context_parallel_size=dcp
    )
    speculative_config = None
    if drafts:
        speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=2,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    vllm_config = create_test_vllm_config(
        model_config=model_config,
        attention_config=AttentionConfig(**attention),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )

    per_kind = vllm_config.attention_config.backend_per_kind
    assert {kind: backend.name for kind, backend in per_kind.items()} == expected
