# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's Triton gate router (gate GEMM, sigmoid + bias top-8, renormalize,
routed scaling) selects the experts and weights of the stock reference."""

import pytest
import torch

from vllm.models.ergo.amd.ops import gate_router as gr
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm only"
)

SCALING = 2.5


def _reference(x, weight, bias):
    logits = x.float() @ weight.float().t()
    scores = torch.sigmoid(logits)
    _, ids = torch.topk(scores + bias, gr.TOP_K, dim=-1)
    w = scores.gather(1, ids)
    return w / w.sum(-1, keepdim=True) * SCALING, ids.int()


def _inputs(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, gr.HIDDEN_SIZE, generator=g, device="cuda").bfloat16()
    w = (
        torch.randn(gr.NUM_EXPERTS, gr.HIDDEN_SIZE, generator=g, device="cuda") * 0.02
    ).bfloat16()
    bias = torch.randn(gr.NUM_EXPERTS, generator=g, device="cuda") * 0.05
    return x, w, bias


@pytest.mark.parametrize("m", [289, 360, 433, 511, 512])
def test_matches_reference_and_is_deterministic(m):
    x, w, bias = _inputs(m, seed=m)
    assert gr.serves(x, w)
    tw, ti = gr.gate_router(x, w, bias, SCALING)
    rw, ri = _reference(x, w, bias)
    # an expert at a rank boundary can swap with its neighbour under the
    # reference's different summation order: require the same expert sets for
    # all but a few rows, and the weights of identical rows to match
    same = (ti.sort(-1).values == ri.sort(-1).values).all(-1)
    assert same.float().mean() >= 0.99
    torch.testing.assert_close(
        tw[same].sort(-1).values, rw[same].sort(-1).values, rtol=2e-3, atol=2e-4
    )
    tw2, ti2 = gr.gate_router(x, w, bias, SCALING)
    assert torch.equal(tw, tw2) and torch.equal(ti, ti2)


def test_serves_only_declined_sizes():
    x, w, _ = _inputs(289, seed=0)
    assert gr.serves(x, w)
    assert not gr.serves(x[:288], w)
    assert gr.serves(torch.empty(512, gr.HIDDEN_SIZE).bfloat16(), w)
    assert not gr.serves(torch.empty(513, gr.HIDDEN_SIZE).bfloat16(), w)
    assert not gr.serves(x.float(), w)
