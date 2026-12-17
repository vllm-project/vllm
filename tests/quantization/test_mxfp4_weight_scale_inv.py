# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 checkpoints with MXFP4 experts (`expert_dtype: mxfp4`, e.g. ERNIE 5.5)
store expert scales as `weight_scale_inv`; `Mxfp4MoEMethod` registers
`w13_weight_scale` / `w2_weight_scale`. The loader must resolve the
checkpoint name onto the same parameter kernels read.
"""

import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.online.requantization import (
    skip_checkpoint_backend_selection,
)
from vllm.model_executor.utils import kernel_parameters


def test_mxfp4_expert_scales_load_from_weight_scale_inv():
    moe_config = make_dummy_moe_config(
        num_experts=2, hidden_dim=64, intermediate_size=64
    )
    # Weight registration does not need a compute backend.
    with skip_checkpoint_backend_selection():
        method = Mxfp4MoEMethod(moe_config)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        num_experts=2,
        hidden_size=64,
        intermediate_size_per_partition=64,
        params_dtype=torch.bfloat16,
        weight_loader=lambda *args, **kwargs: None,
    )

    for name in ("w13_weight_scale", "w2_weight_scale"):
        checkpoint_param = getattr(layer, f"{name}_inv")
        assert checkpoint_param is getattr(layer, name)
        checkpoint_param.data.fill_(127)
        assert (getattr(layer, name).data == 127).all()

    # Kernels see each scale once, under its runtime name.
    params = kernel_parameters(layer)
    assert "w13_weight_scale" in params
    assert "w13_weight_scale_inv" not in params
    assert "w2_weight_scale" in params
    assert "w2_weight_scale_inv" not in params
