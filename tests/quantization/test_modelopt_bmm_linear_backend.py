# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt MXFP8 BMM layers reselect their kernel during weight
post-processing, which runs outside the config the layer was built under. A
drafter's speculative_config.linear_backend must still apply there."""

from types import SimpleNamespace

import torch

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    current_linear_backend,
    override_linear_backend,
)
from vllm.model_executor.layers.quantization import modelopt
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod


def test_bmm_reselection_uses_backend_captured_at_build(monkeypatch):
    seen = []
    monkeypatch.setattr(
        modelopt,
        "init_mxfp8_linear_kernel",
        lambda **kwargs: seen.append(current_linear_backend()),
    )
    method = object.__new__(ModelOptLinearMethod)
    method.spec = SimpleNamespace(activation=None)
    layer = SimpleNamespace(weight=torch.empty(2, 8, 4), bmm_batch_size=2)

    target = VllmConfig(kernel_config=KernelConfig(linear_backend="b12x"))
    with set_current_vllm_config(target):
        # As when the draft layer was built under its own linear backend.
        with override_linear_backend("auto"):
            method._linear_backend = current_linear_backend()
        # Post-processing sees only the target config.
        assert current_linear_backend() == "b12x"
        method._select_bmm_kernel(layer)

    assert seen == ["auto"]
