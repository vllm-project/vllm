# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selection of the Kimi K3 fused KDA step prep: off by default, on with
`additional_config["kimi_k3_fused_step_prep"]` or under the sm107_specialized
decode backend, and never taking over a step while off."""

from types import SimpleNamespace

import pytest

from vllm.models.kimi_k3.nvidia.model_state import (
    FUSED_STEP_PREP_KEY,
    KimiK3ModelState,
    fused_step_prep_enabled,
)

pytestmark = pytest.mark.cpu_test


def _config(additional_config=None, monokernel=False):
    return SimpleNamespace(
        additional_config=additional_config or {},
        kernel_config=SimpleNamespace(monokernel=monokernel),
    )


@pytest.mark.parametrize(
    "extra, monokernel, enabled",
    [
        ({}, False, False),
        ({}, True, False),  # latency_specialized alone does not select it
        ({"decode_backend": "latency_specialized"}, False, False),
        ({"decode_backend": "sm107_specialized"}, False, True),
        ({FUSED_STEP_PREP_KEY: True}, False, True),
        ({FUSED_STEP_PREP_KEY: "true"}, False, True),
        (
            {FUSED_STEP_PREP_KEY: False, "decode_backend": "sm107_specialized"},
            False,
            False,
        ),
        ({FUSED_STEP_PREP_KEY: "0"}, False, False),
    ],
)
def test_fused_step_prep_selection(extra, monokernel, enabled):
    assert fused_step_prep_enabled(_config(extra, monokernel)) is enabled


def test_disabled_state_never_defers():
    state = object.__new__(KimiK3ModelState)
    state._fused_step_prep = False
    state._step_prep = object()
    batch = SimpleNamespace()
    assert not state.defers_step_prep(batch, batch, object(), object())


def test_trim_capability():
    assert KimiK3ModelState.supports_trimmed_new_requests is True
