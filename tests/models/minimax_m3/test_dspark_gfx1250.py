# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MiniMax-M3.1 DSpark draft on gfx1250's fused paths
(`models/minimax_m3/amd/dspark_gfx1250.py`) against the stock DFlash ops."""

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx1250() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    return on_gfx1250()


pytestmark = pytest.mark.skipif(not _on_gfx1250(), reason="needs gfx1250")

DEVICE = "cuda"
HIDDEN, INTER = 512, 3072


@pytest.mark.parametrize("num_tokens", [1, 7, 56])
def test_draft_mlp_is_not_further_from_fp32_than_stock(dist_init, num_tokens):
    """The fp32 SwiGLU-OAI replaces the stock bf16-per-op chain; down_proj's
    input must not move away from the fp32 activation."""
    from transformers import MiniMaxM3VLTextConfig

    from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkMLP

    config = MiniMaxM3VLTextConfig(hidden_size=HIDDEN, dspark_ffn_hidden_size=INTER)
    torch.set_default_device(DEVICE)
    try:
        mlp = MiniMaxM3DSparkMLP(config, quant_config=None, prefix="mlp")
    finally:
        torch.set_default_device(None)
    assert mlp.fused_swiglu
    torch.manual_seed(0)
    for p in mlp.parameters():
        p.data = (torch.randn_like(p, dtype=torch.float32) * 0.05).bfloat16()
    x = torch.randn(num_tokens, HIDDEN, device=DEVICE).bfloat16()

    seen = []
    mlp.down_proj.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    mlp(x)
    act = mlp.act_fn
    gate_up = mlp.gate_up_proj(x)[0]
    gate = gate_up[:, :INTER].float().clamp(max=act.swiglu_limit)
    up = gate_up[:, INTER:].float().clamp(-act.swiglu_limit, act.swiglu_limit)
    ref = gate * torch.sigmoid(act.alpha * gate) * (up + act.beta)

    def rel(y: torch.Tensor) -> float:
        return float((y.float() - ref).norm() / ref.norm())

    assert rel(seen[0]) <= rel(act.forward_native(gate_up))


@pytest.mark.parametrize("num_tokens", [1, 7, 56])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_boundary_matches_stock_norm_and_quant(dist_init, num_tokens, mxfp8):
    """A folded boundary is the stock all-reduce + Gemma add-norm, and its MXFP8
    output is the quant the next linear would apply to those rows."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )
    from vllm.models.minimax_m3.amd import dspark_gfx1250
    from vllm.models.minimax_m3.amd.model import MiniMAXGemmaRMSNorm

    torch.manual_seed(0)
    norm = MiniMAXGemmaRMSNorm(HIDDEN, eps=1e-6).to(DEVICE)
    norm.weight.data = (torch.randn(HIDDEN, device=DEVICE) * 0.1).bfloat16()
    partial = torch.randn(num_tokens, HIDDEN, device=DEVICE).bfloat16()
    residual = torch.randn(num_tokens, HIDDEN, device=DEVICE).bfloat16()
    ref, ref_residual = norm(partial.clone(), residual.clone())

    out, out_residual = dspark_gfx1250.boundary(
        partial.clone(), residual.clone(), norm, mxfp8
    )

    torch.testing.assert_close(out_residual, ref_residual, rtol=0, atol=0)
    if not mxfp8:
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        return
    assert isinstance(out, QuantizedActivation)
    ref_q, ref_scale = mxfp8_e4m3_quantize(ref.contiguous())
    assert torch.equal(out.data.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out.scale.view(torch.uint8), ref_scale.view(torch.uint8))
