# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The logit-space router (`NemotronShortcutMoE.route_logit_space`).

Its fused top-k kernel gives the torch ops' results: the same ids in the same
order and the same weight bits, padding rows routed to no expert included. The
layer takes the kernel unless VLLM_BATCH_INVARIANT asks for sorted ids, and
masks padding rows only under data parallelism.
"""

import pytest
import torch

from vllm.config import get_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.models.nemotron_shortcut.nvidia.moe import NemotronShortcutMoE
from vllm.models.nemotron_shortcut.nvidia.moe.fused_topk import fused_logit_bias_topk
from vllm.models.nemotron_shortcut.nvidia.moe.layer import dp_padding_rows
from vllm.platforms import current_platform

from ..utils import build, make_config

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")

SCALE = 2.5


def torch_route(logits, bias, top_k, *, sorted_ids=False, is_padding=None):
    """`route_logit_space`'s torch ops (renormalized for top_k > 1)."""
    ids = torch.topk(logits + bias, k=top_k, dim=-1, sorted=sorted_ids)[1]
    weights = logits.gather(1, ids).sigmoid()
    if top_k > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * SCALE
    if is_padding is not None:
        weights = weights.masked_fill(is_padding.unsqueeze(1), 0.0)
        ids = ids.masked_fill(is_padding.unsqueeze(1), -1)
    return weights, ids


def fused_route(logits, bias, top_k, is_padding=None):
    return fused_logit_bias_topk(
        logits,
        bias,
        top_k,
        renormalize=top_k > 1,
        routed_scaling_factor=SCALE,
        is_padding=is_padding,
    )


def assert_bitwise(got, want):
    (got_weights, got_ids), (want_weights, want_ids) = got, want
    assert torch.equal(got_ids.long(), want_ids)
    assert torch.equal(got_weights.view(torch.int32), want_weights.view(torch.int32))


def router_inputs(num_tokens, num_experts, ties, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if not ties:
        logits = torch.randn(num_tokens, num_experts, device="cuda", generator=gen)
        bias = torch.randn(num_experts, device="cuda", generator=gen) * 0.5
        return logits * 3, bias
    # Five values, so rows tie at the k-th key, with +0.0 and -0.0 keys side by
    # side (a -0.0 bias keeps both signs).
    values = torch.randint(
        -2, 3, (num_tokens, num_experts), device="cuda", generator=gen
    )
    flip = torch.rand(num_tokens, num_experts, device="cuda", generator=gen) < 0.5
    logits = torch.where(flip, -values.float(), values.float()) * 0.5
    return logits, torch.full((num_experts,), -0.0, device="cuda")


@pytest.mark.parametrize("num_experts", [96, 256])
@pytest.mark.parametrize("top_k", [1, 2, 6, 8, 12])
@pytest.mark.parametrize("ties", [False, True])
def test_fused_topk_matches_the_torch_ops(num_experts, top_k, ties):
    logits, bias = router_inputs(257, num_experts, ties)
    assert_bitwise(fused_route(logits, bias, top_k), torch_route(logits, bias, top_k))


def test_fused_topk_replays_in_a_cuda_graph():
    logits, bias = router_inputs(64, 128, ties=False)
    fused_route(logits, bias, 6)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fused_route(logits, bias, 6)
    logits.copy_(router_inputs(64, 128, ties=False, seed=1)[0])
    graph.replay()
    assert_bitwise(out, torch_route(logits, bias, 6))


def test_fused_topk_routes_padding_rows_to_no_expert():
    """Padding rows get id -1 and weight 0; every other row is unchanged."""
    logits, bias = router_inputs(100, 128, ties=False)
    pad = torch.arange(100, device="cuda") % 3 == 1
    pad[-10:] = True
    assert_bitwise(
        fused_route(logits, bias, 6, is_padding=pad),
        torch_route(logits, bias, 6, is_padding=pad),
    )


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_layer_routes_with_the_kernel_unless_batch_invariant(
    monkeypatch, dist_init, workspace_init, batch_invariant
):
    """The router's results are the torch ops' either way; the batch-invariant
    mode keeps the torch ops for their sorted ids."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    config = make_config(
        n_routed_experts=64,
        num_experts_per_tok=6,
        routed_scaling_factor=SCALE,
        moe_router_bias_space="logit",
    )
    logits, bias = router_inputs(33, 64, ties=True)
    with torch.inference_mode(), set_forward_context(None, get_current_vllm_config()):
        moe = build(lambda: NemotronShortcutMoE(config))
        moe.gate.e_score_correction_bias.copy_(bias)
        hidden_states = logits.new_zeros(33, config.hidden_size)
        routed = moe.experts.router.select_experts(hidden_states, logits)
    assert moe.fused_topk is not batch_invariant
    assert_bitwise(routed, torch_route(logits, bias, 6, sorted_ids=batch_invariant))


def test_padding_rows_are_routed_normally_without_data_parallelism(dist_init):
    """With one DP rank no engine pads to another's token count, and the
    router keeps routing the CUDA graph padding rows as before."""
    pad = torch.arange(8, device="cuda") >= 5
    with set_forward_context(None, get_current_vllm_config(), is_padding=pad):
        assert dp_padding_rows(8) is None
