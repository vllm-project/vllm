# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the Transformers modeling backend's mHC fuser."""

import pytest
import torch
from transformers.integrations import use_kernel_forward_from_hub
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Config,
    DeepseekV4HyperConnection,
    DeepseekV4HyperHead,
)
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextConfig,
    Glm5NextTextHyperConnection,
)
from transformers.models.hy_v4.modeling_hy_v4 import HYV4Config, HYV4HyperHead
from transformers.models.hy_v4_vl.modeling_hy_v4_vl import (
    HYV4VLHyperHead,
    HYV4VLTextConfig,
)

from vllm.model_executor.models.transformers.fuser import get_fuser
from vllm.model_executor.models.transformers.fusers import MHCFuser
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.parametrize(
    ("cls", "config_cls", "layer_name"),
    [
        (DeepseekV4HyperConnection, DeepseekV4Config, "ManifoldHyperConnection"),
        (Glm5NextTextHyperConnection, Glm5NextTextConfig, "ManifoldHyperConnection"),
        (DeepseekV4HyperHead, DeepseekV4Config, "ManifoldHyperHead"),
        (HYV4HyperHead, HYV4Config, "ManifoldHyperHead"),
        (HYV4VLHyperHead, HYV4VLTextConfig, "ManifoldHyperHead"),
    ],
    ids=[
        "dsv4-connection",
        "glm5next-connection",
        "dsv4-head",
        "hyv4-head",
        "hyv4vl-head",
    ],
)
def test_mhc_fuser_matches_transformers(
    cls, config_cls, layer_name, default_vllm_config
):
    """A Transformers layer marked with an mHC kernel layer name runs on the vLLM op
    and returns what its own forward returns."""
    # Distinct, large eps and few Sinkhorn iterations make each constant matter
    config = config_cls(rms_norm_eps=0.25, hc_eps=0.01, hc_sinkhorn_iters=3)
    if not hasattr(cls, "kernel_layer_name"):  # Transformers without the marks
        cls = use_kernel_forward_from_hub(layer_name)(type(cls.__name__, (cls,), {}))

    torch.manual_seed(0)
    device = torch.device(current_platform.device_type)
    with set_default_torch_dtype(torch.bfloat16), device:
        module = cls(config)
        x = torch.randn(1, 5, config.hc_mult, config.hidden_size)
    with torch.no_grad():
        for param in module.parameters():
            param.normal_(std=0.1)
        expected = module(x)

        fuser = get_fuser(module, MHCFuser)
        assert fuser is not None
        fused = fuser.fuse(module, "hc", default_vllm_config)
        assert not hasattr(fused, "input_norm")
        torch.testing.assert_close(fused(x), expected)
