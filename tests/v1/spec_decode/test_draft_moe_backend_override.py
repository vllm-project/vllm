# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft model must honour `moe_backend` from --speculative-config.

The draft is loaded with the target's VllmConfig, so without an explicit
override it inherits the target's --moe-backend. An MTP head on a quantized
target is typically unquantized, and quantized-only backends reject it, so the
server fails to start rather than falling back.
"""

from unittest.mock import patch

import pytest

from tests.v1.spec_decode.utils import local_speculative_config
from vllm.config import DeviceConfig, KernelConfig, VllmConfig
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model


def _config(tmp_path, target_moe: str, draft_moe: str | None) -> VllmConfig:
    spec = local_speculative_config(tmp_path, "eagle3", moe_backend=draft_moe)
    return VllmConfig(
        model_config=spec.target_model_config,
        kernel_config=KernelConfig(moe_backend=target_moe),
        device_config=DeviceConfig("cpu"),
        speculative_config=spec,
    )


class _Captured(Exception):
    """Stops load_eagle_model once we hold the config it would have used."""

    def __init__(self, vllm_config):
        self.vllm_config = vllm_config


def _capture_draft_config(cfg):
    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.v1.worker.gpu.spec_decode.eagle.utils.get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load_eagle_model(object(), cfg)
    return exc.value.vllm_config


def test_draft_moe_backend_overrides_the_target(tmp_path):
    """A draft moe_backend must reach the draft's kernel config."""
    cfg = _config(tmp_path, "flashinfer_b12x", "flashinfer_cutlass")
    used = _capture_draft_config(cfg)
    assert used.kernel_config.moe_backend == "flashinfer_cutlass"


def test_draft_inherits_target_when_no_override(tmp_path):
    """No override means the draft still inherits the target, as before."""
    used = _capture_draft_config(_config(tmp_path, "flashinfer_b12x", None))
    assert used.kernel_config.moe_backend == "flashinfer_b12x"


def test_override_does_not_mutate_the_target_config(tmp_path):
    """The target must keep its own backend after the draft is built."""
    cfg = _config(tmp_path, "flashinfer_b12x", "flashinfer_cutlass")
    _capture_draft_config(cfg)
    assert cfg.kernel_config.moe_backend == "flashinfer_b12x"
