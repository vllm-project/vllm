# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 doubly stochastic hyper-connections (DS-mHC).

Differs from DeepSeek V4's mHC in the gates: the pre-mix is a softmax over the
streams and the post-mix logits go through an algebraic softcap. The projection
GEMM and the post block are shared with it.
"""

import torch
from torch import nn

from vllm.model_executor.kernels.mhc.tilelang import _hc_prenorm_gemm_outputs
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.mhc import MHCPostOp
from vllm.transformers_utils.configs.river1 import River1Config
from vllm.triton_utils import tl, triton


def normalized_projection(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """`[T, rows]` fp32 projection of the flattened streams over their RMS."""
    _, streams, hidden_size = x.shape
    split_out, split_sqrsum = _hc_prenorm_gemm_outputs(
        x.flatten(1), weight, hidden_size=hidden_size, hc_mult=streams
    )
    mean_square = split_sqrsum.sum(0) / (streams * hidden_size)
    return split_out.sum(0) * torch.rsqrt(mean_square + eps)[:, None]


@triton.jit
def _mix_gates_kernel(
    mixes_ptr,  # [T, N * (N + 2)] fp32
    scale_ptr,  # [3]
    pre_bias_ptr,  # [N]
    post_bias_ptr,  # [N]
    residual_bias_ptr,  # [N, N]
    pre_ptr,  # [T, N]
    post_ptr,  # [T, N]
    comb_ptr,  # [T, N, N]
    post_softcap,
    eps,
    N: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    stream = tl.arange(0, N)
    mixes = mixes_ptr + token * N * (N + 2)

    pre = tl.load(mixes + stream) * tl.load(scale_ptr) + tl.load(pre_bias_ptr + stream)
    pre = tl.exp(pre - tl.max(pre, axis=0))
    tl.store(pre_ptr + token * N + stream, pre / tl.sum(pre, axis=0))

    post = tl.load(mixes + N + stream) * tl.load(scale_ptr + 1)
    post += tl.load(post_bias_ptr + stream)
    capped = post / post_softcap
    post *= tl.rsqrt(capped * capped + 1.0)
    tl.store(post_ptr + token * N + stream, 2.0 * tl.sigmoid(post))

    cell = stream[:, None] * N + stream[None, :]
    comb = tl.load(mixes + 2 * N + cell) * tl.load(scale_ptr + 2)
    comb += tl.load(residual_bias_ptr + cell)
    comb = tl.exp(comb - tl.max(comb, axis=1, keep_dims=True))
    comb = comb / tl.sum(comb, axis=1, keep_dims=True) + eps
    comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + eps)
    for _ in range(SINKHORN_ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1, keep_dims=True) + eps)
        comb = comb / (tl.sum(comb, axis=0, keep_dims=True) + eps)
    tl.store(comb_ptr + token * N * N + cell, comb)


def _fp32_param(*shape: int) -> nn.Parameter:
    return nn.Parameter(torch.empty(shape, dtype=torch.float32), requires_grad=False)


class River1HyperConnection(nn.Module):
    """Reads one sublayer's input from the residual streams and writes its
    output back."""

    def __init__(self, config: River1Config) -> None:
        super().__init__()
        n = self.streams = config.mhc_streams
        self.norm_eps = config.layer_norm_eps
        self.eps = config.mhc_eps
        self.post_softcap = config.mhc_post_softcap
        self.sinkhorn_iters = config.mhc_sinkhorn_iters
        self.projection = _fp32_param(n * (n + 2), n * config.hidden_size)
        self.scale = _fp32_param(3)
        self.pre_bias = _fp32_param(n)
        self.post_bias = _fp32_param(n)
        self.residual_bias = _fp32_param(n, n)
        self.post = MHCPostOp()

    def pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the sublayer input and the `post` gates `[T, n, 1]` / `[T, n, n]`."""
        num_tokens, n = x.shape[0], self.streams
        mixes = normalized_projection(x, self.projection, self.norm_eps)
        pre = mixes.new_empty(num_tokens, n)
        post = mixes.new_empty(num_tokens, n, 1)
        comb = mixes.new_empty(num_tokens, n, n)
        _mix_gates_kernel[(num_tokens,)](
            mixes,
            self.scale,
            self.pre_bias,
            self.post_bias,
            self.residual_bias,
            pre,
            post,
            comb,
            self.post_softcap,
            self.eps,
            N=n,
            SINKHORN_ITERS=self.sinkhorn_iters,
            num_warps=1,
        )
        return hc_collapse_triton(x, pre), post, comb


class River1StreamReadout(nn.Module):
    """Collapses the residual streams into the final hidden state."""

    def __init__(self, config: River1Config) -> None:
        super().__init__()
        n = config.mhc_streams
        self.norm_eps = config.layer_norm_eps
        self.projection = _fp32_param(n, n * config.hidden_size)
        self.scale = _fp32_param(1)
        self.bias = _fp32_param(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = normalized_projection(x, self.projection, self.norm_eps)
        pre = torch.softmax(logits * self.scale + self.bias, dim=-1)
        return hc_collapse_triton(x, pre)
