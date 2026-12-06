# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.models.qwen4_exp.cpu.hyperconnection import GatedResidual
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(),
    reason="Qwen4Exp CPU HC tests require a CPU platform",
)

EPS = 1e-6


def _ref_combine_and_mix(
    gr: GatedResidual,
    residual: torch.Tensor,
    block_out: torch.Tensor,
    injection: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hc, hs = gr.hc_count, gr.hidden_size
    r = residual.float().view(-1, hc, hs)
    b = block_out.float().view(-1, 1, hs)
    if injection is None:
        comb = (r + b).view(-1, hc * hs).to(residual.dtype)
    else:
        inj_w = 2.0 * torch.sigmoid(injection.float() / hc).unsqueeze(-1)
        comb = (r + b * inj_w).view(-1, hc * hs).to(residual.dtype)
    x = comb.float().view(-1, hc, hs)
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    w = (1.0 + gr.hc_norm.weight.float()).view(
        1, hc if gr.config.hc_per_branch_norm else 1, hs
    )
    x_norm = (x * rms * w).view(-1, hc * hs).to(residual.dtype)
    down_inj = gr.input_mix_weight_down_block_inject(x_norm)
    down, new_inj, _ = down_inj.split([gr.hc_lowrank, hc, gr.pad_size], dim=-1)
    act = F.silu(down.float() / hc).to(residual.dtype)
    up = gr.input_mix_weight_up(act)
    gate = torch.sigmoid(up.float()).view(-1, hc, hs)
    block_in = (x_norm.float().view(-1, hc, hs) * gate).mean(dim=1).to(residual.dtype)
    return comb, block_in, new_inj


@pytest.mark.parametrize(
    ("num_tokens", "unit_injection", "per_branch_norm"),
    [
        (1, False, True),
        (16, True, True),
        (16, False, False),
        (1, True, False),
    ],
)
def test_gated_residual_eager_and_compiled_parity(
    dist_init: None,
    num_tokens: int,
    unit_injection: bool,
    per_branch_norm: bool,
) -> None:
    del dist_init
    torch.manual_seed(3)
    hc, hs, lowrank = 4, 256, 32
    cfg = HyperConnectionConfig(
        hidden_size=hs,
        hc_count=hc,
        hc_lowrank=lowrank,
        hc_per_branch_norm=per_branch_norm,
        rms_norm_eps=EPS,
        params_dtype=torch.bfloat16,
    )
    gr = GatedResidual(cfg, use_combine=True)
    with torch.no_grad():
        gr.hc_norm.weight.copy_(torch.randn_like(gr.hc_norm.weight))
        for p in gr.parameters():
            if p is not gr.hc_norm.weight:
                p.normal_(0.0, 0.02)
    for mod in gr.modules():
        qm = getattr(mod, "quant_method", None)
        if qm is not None:
            qm.process_weights_after_loading(mod)

    residual = torch.randn(num_tokens, hc * hs, dtype=torch.bfloat16)
    block_out = torch.randn(num_tokens, hs, dtype=torch.bfloat16)
    inj = None if unit_injection else torch.randn(num_tokens, hc, dtype=torch.bfloat16)

    ref_out = _ref_combine_and_mix(gr, residual, block_out, inj)
    eager_out = gr.combine_and_mix(residual, block_out, inj)
    compiled_out = torch.compile(gr.combine_and_mix)(residual, block_out, inj)

    for actual, expected in zip(eager_out, ref_out):
        assert actual is not None
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    for compiled, eager in zip(compiled_out, eager_out):
        assert compiled is not None and eager is not None
        torch.testing.assert_close(compiled, eager, rtol=1e-2, atol=1e-2)
