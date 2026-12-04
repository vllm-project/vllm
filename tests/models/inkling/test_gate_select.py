# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling gate select: routed ids stay in [0, R) and padding rows are masked."""

import pytest
import torch

from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.models.inkling.nvidia import moe
from vllm.platforms import current_platform

# Inkling-FP8 routing: routed experts, sink experts, routed top-k.
R, S, K = 256, 2, 6
G = R + S

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="requires CUDA"
)


def _logits(num_tokens: int) -> torch.Tensor:
    # The gate GEMM output carries junk columns up to a multiple of 8.
    logits = torch.randn(num_tokens, G + (-G) % 8, device="cuda")
    logits[:, G:] = float("nan")
    return logits


def _select(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return moe.inkling_gate_select(
        logits, G, R, K, S, bias, 2.5, None, is_padding=is_padding
    )


@requires_cuda
def test_gate_select_matches_reference() -> None:
    torch.manual_seed(0)
    logits = _logits(64)
    bias = torch.randn(R, device="cuda") * 0.1
    global_scale = torch.tensor([1.7], device="cuda")

    weights, ids = moe.inkling_gate_select(logits, G, R, K, S, bias, 2.5, global_scale)

    routed = torch.topk(torch.sigmoid(logits[:, :R]) + bias, K).indices
    active = torch.cat([logits.gather(1, routed), logits[:, R:G]], dim=1)
    expected = torch.softmax(torch.nn.functional.logsigmoid(active), dim=1) * 2.5 * 1.7
    sinks = torch.arange(R, G, device="cuda").expand(64, S)
    torch.testing.assert_close(ids, torch.cat([routed, sinks], dim=1).int())
    torch.testing.assert_close(weights, expected)


@requires_cuda
def test_gate_select_masks_padding_rows() -> None:
    torch.manual_seed(0)
    logits = _logits(16)
    bias = torch.randn(R, device="cuda") * 0.1
    is_padding = torch.arange(16, device="cuda") % 3 == 1
    unmasked_weights, unmasked_ids = _select(logits, bias)
    # Padding rows can carry non-finite activations.
    logits[is_padding] = float("nan")

    weights, ids = _select(logits, bias, is_padding)

    assert (ids[is_padding, :K] == -1).all()
    assert (weights[is_padding, :K] == 0).all()
    real = ~is_padding
    torch.testing.assert_close(ids[real], unmasked_ids[real], atol=0, rtol=0)
    torch.testing.assert_close(weights[real], unmasked_weights[real], atol=0, rtol=0)

    # The kernel reads the mask on device, so a captured graph follows it.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        weights, ids = _select(logits, bias, is_padding)
    is_padding.fill_(True)
    graph.replay()
    assert (ids[:, :K] == -1).all()
    assert (weights[:, :K] == 0).all()


@requires_cuda
@pytest.mark.parametrize("use_bias", [False, True])
def test_gate_select_routed_ids_stay_in_range_for_non_finite_logits(
    use_bias: bool,
) -> None:
    torch.manual_seed(0)
    logits = _logits(6)
    logits[0] = float("nan")
    logits[1, :R] = float("nan")
    logits[2, 5:200] = float("nan")
    logits[3, :R] = float("nan")
    logits[3, 77] = 1.0
    logits[4] = float("inf")
    logits[5] = float("-inf")
    bias = torch.randn(R, device="cuda") * 0.1 if use_bias else None

    _, ids = _select(logits, bias)

    routed = ids[:, :K]
    assert ((routed >= 0) & (routed < R)).all()
    assert all(len(set(row.tolist())) == K for row in routed)
    assert 77 in routed[3].tolist()
    assert (ids[:, K:] == torch.arange(R, G, device="cuda")).all()


@pytest.mark.parametrize(
    ("mask_rows", "num_rows", "applies"),
    [(8, 8, True), (16, 8, False), (8, 64, False)],
)
def test_padding_mask_applies_only_to_the_rows_it_describes(
    monkeypatch: pytest.MonkeyPatch, mask_rows: int, num_rows: int, applies: bool
) -> None:
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")
    is_padding = torch.arange(mask_rows) >= 5

    with set_forward_context(None, VllmConfig(), is_padding=is_padding):
        mask = moe._padding_mask_for_rows(num_rows)

    if applies:
        assert mask is not None and torch.equal(mask, is_padding)
    else:
        assert mask is None


def test_padding_mask_is_none_without_runner_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_MOE_SKIP_PADDING", "1")

    with set_forward_context(None, VllmConfig()):
        assert moe._padding_mask_for_rows(8) is None
    assert moe._padding_mask_for_rows(8) is None
