# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`FusedRMSNormGated` must reach its Triton kernel on out-of-tree platforms.
`CustomOp.dispatch_forward` sends an out-of-tree platform to `forward_oot`,
whose base implementation runs `forward_native`. KDA's gated RMSNorm keeps its
kernel in `forward_cuda`, and that kernel is Triton, so an out-of-tree
platform can run it as well -- `forward_xpu` already routes there for the same
reason. Without a `forward_oot` override those platforms silently take the
decomposed PyTorch path for the plain case while the residual/prenorm case
still reaches the kernel through `forward_native`'s own fallback, which is
both slower and inconsistent.
"""

from types import SimpleNamespace

import torch

from vllm.model_executor.custom_op import CustomOp
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated


def test_forward_oot_is_overridden() -> None:
    assert FusedRMSNormGated.forward_oot is not CustomOp.forward_oot


def test_forward_oot_routes_to_the_kernel() -> None:
    calls: list[tuple] = []
    sentinel = torch.zeros(1)

    def _record(x, g, *, residual, prenorm, residual_in_fp32):
        calls.append((x, g, residual, prenorm, residual_in_fp32))
        return sentinel

    x, g, residual = torch.zeros(2, 4), torch.ones(2, 4), torch.full((2, 4), 2.0)

    out = FusedRMSNormGated.forward_oot(
        SimpleNamespace(forward_cuda=_record),
        x,
        g,
        residual=residual,
        prenorm=True,
        residual_in_fp32=True,
    )

    assert out is sentinel
    assert len(calls) == 1
    got_x, got_g, got_residual, got_prenorm, got_residual_in_fp32 = calls[0]
    assert got_x is x
    assert got_g is g
    assert got_residual is residual
    assert got_prenorm is True
    assert got_residual_in_fp32 is True


def test_forward_oot_matches_forward_xpu() -> None:
    """Both platform hooks defer to the same kernel with the same arguments."""
    seen: list[str] = []

    def _record(hook: str):
        def _call(x, g, *, residual, prenorm, residual_in_fp32):
            seen.append(hook)
            return torch.zeros(1)

        return _call

    x, g = torch.zeros(2, 4), torch.ones(2, 4)
    for hook, fn in (
        ("oot", FusedRMSNormGated.forward_oot),
        ("xpu", FusedRMSNormGated.forward_xpu),
    ):
        fn(SimpleNamespace(forward_cuda=_record(hook)), x, g)

    assert seen == ["oot", "xpu"]
