# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An MTP draft ships in the target checkpoint, so it takes the target's
`--quantization-config` together with its `--quantization`."""

from types import SimpleNamespace

import pytest

from vllm.config.quantization import resolve_quantization_config
from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import (
    DraftModelSpeculatorConfig,
)

MOE_ONLY = {"linear": {"activation": None, "weight": None}}


def _spec(
    draft_quantization: str | None,
    target_quantization: str | None = "mxfp4",
    draft_quantization_config: dict | None = None,
):
    target = SimpleNamespace(
        quantization=target_quantization,
        quantization_config=resolve_quantization_config(target_quantization, MOE_ONLY),
        model="target",
        model_weights=None,
    )
    return SimpleNamespace(
        quantization=draft_quantization,
        quantization_config=draft_quantization_config,
        target_model_config=target,
    )


@pytest.mark.cpu_test
def test_mtp_draft_inherits_target_quantization_config():
    spec = _spec(draft_quantization=None)
    # Resolving the draft checkpoint aligns its quantization with the target's.
    assert MTPSpeculatorConfig.default_model(spec) == "target"
    assert spec.quantization == "mxfp4"

    draft_args = MTPSpeculatorConfig.draft_quantization_config(spec)

    target_args = spec.target_model_config.quantization_config
    assert draft_args == target_args
    assert draft_args is not target_args
    # MoE-only: the draft's linears stay unquantized like the target's.
    assert draft_args.linear.weight is None
    assert "weight" in draft_args.linear.fields_set


@pytest.mark.cpu_test
def test_mtp_draft_with_its_own_quantization_keeps_its_own_config():
    spec = _spec(draft_quantization="fp8_per_tensor")

    assert MTPSpeculatorConfig.draft_quantization_config(spec) is None


@pytest.mark.cpu_test
def test_separate_draft_checkpoint_does_not_inherit():
    spec = _spec(draft_quantization="mxfp4")

    assert DraftModelSpeculatorConfig.draft_quantization_config(spec) is None


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "config_cls", [DraftModelSpeculatorConfig, MTPSpeculatorConfig]
)
def test_draft_quantization_config_overrides_default(config_cls):
    targets = {"targets": {"*mlp*": "nvfp4_weight_only"}}
    spec = _spec(draft_quantization="online", draft_quantization_config=targets)

    assert config_cls.draft_quantization_config(spec) is targets
