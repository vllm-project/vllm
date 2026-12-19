# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from transformers import SiglipVisionConfig

from vllm.model_executor.models.paddleocr_vl import SiglipEncoder
from vllm.platforms import current_platform


@torch.no_grad()
def test_paddleocr_vision_rope(default_vllm_config, dist_init):
    """Compare packed images with the out-of-place RoPE path before attention."""
    torch.manual_seed(831)
    config = SiglipVisionConfig(hidden_size=864, num_hidden_layers=1)
    with torch.device(current_platform.device_type):
        encoder = SiglipEncoder(config)
        hidden = torch.randn(1, 16, config.hidden_size)
    for param in encoder.parameters():
        param.uniform_(-0.03, 0.03)
    for module in encoder.modules():
        if getattr(module, "quant_method", None) is not None:
            module.quant_method.process_weights_after_loading(module)

    inputs = []
    attn = encoder.layers[0].self_attn.attn
    attn.register_forward_pre_hook(lambda m, a, kw: inputs.append(kw), with_kwargs=True)
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32)
    grids = [(1, 2, 4), (1, 4, 2)]
    with torch.enable_grad():
        encoder(hidden, offsets, grids)
    encoder(hidden, offsets, grids)
    ref, actual = inputs
    assert torch.equal(actual["value"], ref["value"])
    for key in ("query", "key"):
        torch.testing.assert_close(actual[key], ref[key], atol=2e-7, rtol=2e-7)
        if current_platform.is_cuda():
            assert actual[key].stride(1) == 3 * config.hidden_size
