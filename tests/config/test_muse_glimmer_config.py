# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for Muse Glimmer's default attention backends."""

from types import SimpleNamespace

import pytest

from vllm.config import AttentionConfig
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.platforms import current_platform

TRITON_SLIDING_WINDOW = {"sliding_window": "TRITON_ATTN"}


@pytest.mark.parametrize(
    "arch", ["MuseGlimmerForCausalLM", "MuseGlimmerForConditionalGeneration"]
)
@pytest.mark.parametrize(
    "capability,attention,speculative,dcp,expected",
    [
        (86, {}, None, 1, TRITON_SLIDING_WINDOW),
        # Measured on SM86 only.
        (80, {}, None, 1, {}),
        (89, {}, None, 1, {}),
        (90, {}, None, 1, {}),
        # The user's choice wins.
        (86, {"backend": "FLASH_ATTN"}, None, 1, {}),
        (86, {"flash_attn_version": 2}, None, 1, {}),
        (
            86,
            {"backend_per_kind": {"full_attention": "FLASH_ATTN"}},
            None,
            1,
            {"full_attention": "FLASH_ATTN"},
        ),
        # Not measured with drafts; Triton does not support DCP.
        (86, {}, SimpleNamespace(), 1, {}),
        (86, {}, None, 2, {}),
    ],
)
def test_sm86_sliding_window_layers_default_to_triton(
    monkeypatch, arch, capability, attention, speculative, dcp, expected
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    attention_config = AttentionConfig(**attention)
    backend = attention_config.backend

    MODELS_CONFIG_MAP[arch].verify_and_update_config(
        SimpleNamespace(
            attention_config=attention_config,
            speculative_config=speculative,
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp),
        )
    )

    per_kind = {k: b.name for k, b in attention_config.backend_per_kind.items()}
    assert per_kind == expected
    assert attention_config.backend == backend
