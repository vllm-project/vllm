# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KIMI_K3_FULL_STEP_112_ROWS under VLLM_KIMI_K3_LOW_LATENCY_DECODE: TP8 engines
without expert parallelism keep it on; other engines get 0
(vllm/k31_served_defaults.py)."""

import os
from types import SimpleNamespace

import pytest

from vllm import k31_served_defaults

NAME = "VLLM_KIMI_K3_FULL_STEP_112_ROWS"


@pytest.fixture
def unset(monkeypatch):
    # setenv first records the original state, so whatever the test leaves in
    # os.environ is undone afterwards.
    monkeypatch.setenv(NAME, "")
    monkeypatch.delenv(NAME)


def _config(tp, ep=False):
    parallel = SimpleNamespace(tensor_parallel_size=tp, enable_expert_parallel=ep)
    return SimpleNamespace(parallel_config=parallel)


@pytest.mark.parametrize(
    ("tp", "ep", "low_latency", "expected"),
    [
        (8, False, "1", None),
        (16, False, "1", "0"),
        (8, True, "1", "0"),
        (1, True, "1", "0"),
        (16, False, "0", None),
    ],
)
def test_full_step_tp8_only(monkeypatch, unset, tp, ep, low_latency, expected):
    monkeypatch.setenv("VLLM_KIMI_K3_LOW_LATENCY_DECODE", low_latency)
    k31_served_defaults._full_step_tp8_only(_config(tp, ep))
    assert os.environ.get(NAME) == expected


def test_full_step_user_value_kept(monkeypatch):
    monkeypatch.setenv("VLLM_KIMI_K3_LOW_LATENCY_DECODE", "1")
    monkeypatch.setenv(NAME, "1")
    k31_served_defaults._full_step_tp8_only(_config(16))
    assert os.environ[NAME] == "1"
