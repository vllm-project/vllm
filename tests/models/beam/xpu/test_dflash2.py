# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Beam DFlash2 drafter on XPU runs the Triton grouped convolution and edge
scores of `qwen3_dflash2` with fp32 arithmetic, where the shared module's torch
fallbacks round to the activation dtype: both stay within fp32 accumulation
error of an fp64 reference."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="Beam XPU")

DEVICE = "xpu"


def _ulp(x: torch.Tensor) -> torch.Tensor:
    magnitude = x.abs()
    step = torch.nextafter(magnitude, magnitude.new_tensor(float("inf")))
    return (step - magnitude).double()


def _conv_reference(hidden, delta, base, block_size, group_size):
    """fp64 grouped convolution and the sum of its terms' magnitudes."""
    taps, channels = base.shape
    groups = channels // group_size
    h = hidden.double().view(-1, block_size, groups, group_size)
    b = base.double().view(taps, groups, group_size)
    d = delta.double().reshape(-1, block_size, taps, groups)
    out, magnitude = torch.zeros_like(h), torch.zeros_like(h)
    for position in range(block_size):
        for tap in range(min(taps, position + 1)):
            term = (b[tap] + d[:, position, tap, :, None]) * h[:, position - tap]
            out[:, position] += term
            magnitude[:, position] += term.abs()
    return out.flatten(0, 1).flatten(-2), magnitude.flatten(0, 1).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "batch,groups,group_size,block_size,taps",
    [(16, 320, 16, 8, 2), (7, 13, 11, 5, 3)],
)
@torch.inference_mode()
def test_grouped_conv_rounds_only_the_output(
    default_vllm_config, dist_init, dtype, batch, groups, group_size, block_size, taps
):
    """Both convolutions of a drafter layer (`prepare`, `finish`) round only
    their output: within one ulp plus fp32 accumulation error of fp64."""
    from vllm.models.beam.xpu.dflash2 import XpuDFlashGroupedConv

    torch.manual_seed(0)
    hidden_size = groups * group_size
    conv = XpuDFlashGroupedConv(
        hidden_size=hidden_size,
        taps=taps,
        group_size=group_size,
        block_size=block_size,
        params_dtype=dtype,
        prefix="conv",
    ).to(DEVICE)
    conv.base_kernel.copy_(torch.randn_like(conv.base_kernel))
    projection = conv.kernel_projection.weight
    projection.copy_(torch.randn_like(projection) / hidden_size**0.5)
    hidden = torch.randn(batch * block_size, hidden_size, device=DEVICE, dtype=dtype)

    first, coefficients = conv.prepare(hidden)
    second = conv.finish(hidden, coefficients)
    deltas = conv.kernel_projection(hidden).view(-1, 2, taps, groups).unbind(1)
    for side, actual in enumerate((first, second)):
        expected, magnitude = _conv_reference(
            hidden, deltas[side], conv.base_kernel[side], block_size, group_size
        )
        bound = _ulp(expected.to(dtype)) + taps * 2**-23 * magnitude
        assert ((actual.double() - expected).abs() <= bound).all()


@pytest.mark.parametrize("batch,steps,top_k,rank", [(1, 1, 3, 5), (32, 15, 16, 256)])
@torch.inference_mode()
def test_candidate_selector_edges_accumulate_in_fp32(
    default_vllm_config, dist_init, batch, steps, top_k, rank
):
    """The selector's edge scores (bf16 codebooks, fp32 output) keep the fp32
    dot product: within fp32 accumulation error of fp64, with anchors past
    the draft vocabulary clamped as in `_score_edges_reference`."""
    from vllm.models.beam.xpu.dflash2 import DFlash2BeamCandidateSelector

    torch.manual_seed(1)
    vocab, hidden_size = 257, 64
    selector = DFlash2BeamCandidateSelector(
        hidden_size=hidden_size,
        vocab_size=vocab,
        rank=rank,
        top_k=top_k,
        params_dtype=torch.bfloat16,
        prefix="selector",
    ).to(DEVICE)
    for param in selector.parameters():
        param.copy_(torch.randn_like(param))
    candidates = torch.randint(vocab, (batch, steps, top_k), device=DEVICE)
    unary = torch.randn(batch, steps, top_k, device=DEVICE)
    hidden = torch.randn(batch, steps, hidden_size, device=DEVICE).bfloat16()
    anchors = torch.randint(2 * vocab, (batch * 8,), device=DEVICE)[::8]

    actual = selector(candidates, unary, hidden, anchors)

    projected = selector.hidden_projection(hidden)
    predecessor_ids = torch.cat(
        (
            anchors.clamp(max=vocab - 1)[:, None, None].expand(-1, 1, top_k),
            candidates[:, :-1],
        ),
        dim=1,
    )
    # The kernel rounds predecessor x hidden to bf16 before its fp32 dot.
    weighted = selector.predecessor_codebook[predecessor_ids] * projected[:, :, None]
    successors = selector.successor_codebook[candidates].double()
    terms = weighted.double()[:, :, :, None] * successors[:, :, None]
    expected = unary.double()[:, :, None] + terms.sum(-1)
    bound = _ulp(expected.float()) + rank * 2**-23 * terms.abs().sum(-1)
    assert actual.dtype == torch.float32
    assert ((actual.double() - expected).abs() <= bound).all()
