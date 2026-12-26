# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    IdentityInputNorm,
)
from vllm.models.bailing_v3.common.multimodal import BailingMoeV3VisionTransformer
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype


@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@torch.inference_mode()
def test_bailing_input_norm(dist_init):
    """Compare raw and host-normalized patches through the same small tower."""
    cfg = SimpleNamespace(
        hidden_size=64,
        num_heads=2,
        num_position_embeddings=16,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=64,
        in_channels=3,
        depth=1,
        intermediate_size=128,
        hidden_act="gelu",
        disable_merger_proj=False,
    )
    mean = [0.5, 0.4, 0.3]
    std = [0.25, 0.2, 0.3]
    with set_current_vllm_config(VllmConfig()), set_default_torch_dtype(torch.float16):
        norm = FusedMMInputNorm(mean, std, 1 / 255)
        tower = BailingMoeV3VisionTransformer(cfg, input_norm=norm).cuda().eval()

    generator = torch.Generator(device="cuda").manual_seed(42)
    for name, param in tower.named_parameters():
        if param.ndim > 1:
            param.normal_(std=0.02, generator=generator)
        elif name.endswith("bias"):
            param.zero_()
        else:
            param.fill_(1)

    # One image followed by a video with two temporal patch groups.
    grid = [[1, 4, 4], [2, 4, 4]]
    raw = torch.arange(48 * 3 * 32).to(torch.uint8).reshape(48, 3, 32)
    centered = raw.float() / 255 - torch.tensor(mean)[:, None]
    host = centered / torch.tensor(std)[:, None]
    actual = tower(raw.flatten(1).cuda(), grid_thw=grid)
    tower.input_norm = IdentityInputNorm()
    expected = tower(host.flatten(1).half().cuda(), grid_thw=grid)
    assert actual.shape == expected.shape == (12, 64)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
