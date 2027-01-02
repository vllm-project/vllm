# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash draft attention's fused QK norm + RoPE (`ops.fused_qk_norm_rope`)."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="the in-place fused path is ROCm's"
)


class _CaptureAttention(torch.nn.Module):
    """Stands in for the draft's Attention: records the q/k/v it is given."""

    def __init__(self, layer_name: str):
        super().__init__()
        self.layer_name = layer_name

    def forward(self, q, k, v):
        self.qkv = tuple(t.clone() for t in (q, k, v))
        return torch.zeros_like(q)


@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("partial_rotary_factor", [1.0, 0.5])
@torch.inference_mode()
def test_fused_qk_norm_rope_matches_stock(
    dist_init, default_vllm_config, head_dim, is_neox_style, partial_rotary_factor
):
    """The fused in-place QK norm + RoPE hands attention the q/k/v of the
    layer's q-norm, k-norm and RoPE."""
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention

    torch.manual_seed(0)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        attn = DFlashQwen3Attention(
            hidden_size=512,
            num_heads=8,
            num_kv_heads=2,
            rope_parameters={
                "rope_theta": 1000000.0,
                "partial_rotary_factor": partial_rotary_factor,
            },
            max_position=8192,
            head_dim=head_dim,
            is_neox_style=is_neox_style,
            prefix="model.layers.0.self_attn",
        )
    attn.qkv_proj.weight.data.normal_(std=0.05)
    for norm in (attn.q_norm, attn.k_norm):
        norm.weight.data.normal_(mean=1.0, std=0.1)
    assert attn.can_fuse_qk_norm_rope()
    attn.attn = _CaptureAttention(attn.attn.layer_name)

    hidden = torch.randn(7, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 127, 128, 4000, 8190, 9], device="cuda")
    captured = []
    for fused in (False, True):
        attn.fuse_qk_norm_rope = fused
        attn(positions, hidden)
        captured.append(attn.attn.qkv)
    for stock, fused in zip(*captured):
        torch.testing.assert_close(fused, stock, atol=2e-2, rtol=2e-2)
