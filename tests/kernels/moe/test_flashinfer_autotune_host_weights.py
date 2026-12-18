# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer autotuning is skipped for host-resident (UVA) MoE weights."""

from contextlib import contextmanager

import pytest
import torch

import vllm.model_executor.layers.fused_moe.utils as moe_utils
from vllm.model_executor.layers.fused_moe.utils import (
    TRTLLM_FP4_MOE_AUTOTUNE_OP,
    flashinfer_autotune_skip_for_host_weights,
)
from vllm.utils.flashinfer import has_flashinfer

pytestmark = pytest.mark.cpu_test


def _weights(w1_uva: bool, w2_uva: bool) -> tuple[torch.Tensor, torch.Tensor]:
    w1, w2 = torch.empty(4), torch.empty(4)
    w1._vllm_is_uva_offloaded = w1_uva  # type: ignore[attr-defined]
    w2._vllm_is_uva_offloaded = w2_uva  # type: ignore[attr-defined]
    return w1, w2


@pytest.mark.parametrize(
    "w1_uva,w2_uva",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_autotune_skip_follows_weight_residency(
    w1_uva: bool, w2_uva: bool, monkeypatch
):
    """The op is skipped only while one of the weights is host-resident, and
    never by switching FlashInfer to tuning mode."""
    active: list[tuple[bool, dict]] = []

    @contextmanager
    def autotune(tune_mode: bool = True, **kwargs):
        active.append((tune_mode, kwargs))
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(moe_utils, "flashinfer_autotune", autotune)
    with flashinfer_autotune_skip_for_host_weights(*_weights(w1_uva, w2_uva)):
        during = list(active)

    host_resident = w1_uva or w2_uva
    skip = [(False, {"skip_ops": {TRTLLM_FP4_MOE_AUTOTUNE_OP}})]
    assert during == (skip if host_resident else [])
    assert active == []


def test_host_resident_weights_are_not_profiled():
    """In FlashInfer's tuning pass a host-resident layer gets the default
    tactic without any candidate being run, and tuning stays on for the
    layers after it."""
    if not has_flashinfer():
        pytest.skip("needs FlashInfer")
    from flashinfer.autotuner import AutoTuner, TunableRunner, TuningConfig, autotune

    class Runner(TunableRunner):
        runs = 0

        def get_valid_tactics(self, inputs, profile, **kwargs):
            Runner.runs += 1
            return [0]

        def forward(self, inputs, tactic=-1, do_preparation=False, **kwargs):
            Runner.runs += 1
            return inputs[0]

    tuner = AutoTuner.get()
    with autotune(True):
        with flashinfer_autotune_skip_for_host_weights(*_weights(True, False)):
            _, tactic = tuner.choose_one(
                TRTLLM_FP4_MOE_AUTOTUNE_OP,
                [Runner()],
                TuningConfig(),
                [torch.zeros(2, 4)],
            )
        assert tuner.is_tuning_mode
    assert tactic == -1
    assert Runner.runs == 0
    assert not tuner.is_tuning_mode
