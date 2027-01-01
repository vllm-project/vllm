# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 doubly stochastic hyper-connections (DS-mHC).

Differs from DeepSeek V4's mHC in the gates: the pre-mix is a softmax over the
streams and the post-mix logits go through an algebraic softcap. The projection
GEMM and the post block are shared with it.
"""

import torch
from torch import nn

from vllm.model_executor.kernels.mhc.tilelang import hc_prenorm_gemm
from vllm.model_executor.kernels.mhc.triton import hc_collapse_triton
from vllm.model_executor.layers.mhc import HAS_TILELANG_MHC, MHCPostOp
from vllm.transformers_utils.configs.river1 import River1Config
from vllm.triton_utils import HAS_TRITON, tl, triton


def normalized_projection(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """`[T, rows]` fp32 projection of the flattened streams over their RMS."""
    _, streams, hidden_size = x.shape
    flat = x.flatten(1)
    if HAS_TILELANG_MHC:
        split_out, split_sqrsum = hc_prenorm_gemm(
            flat, weight, hidden_size=hidden_size, hc_mult=streams
        )
        out, mean_square = split_out.sum(0), split_sqrsum.sum(0) / flat.shape[1]
    else:
        flat = flat.float()
        out, mean_square = flat @ weight.t(), flat.square().mean(-1)
    return out * torch.rsqrt(mean_square + eps)[:, None]


def collapse_streams(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """`[T, hidden]` mix of the `[T, streams, hidden]` residual streams."""
    if HAS_TRITON:
        return hc_collapse_triton(x, pre)
    return (x.float() * pre[:, :, None]).sum(1).to(x.dtype)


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
        for name, shape in {
            "projection": (n * (n + 2), n * config.hidden_size),
            "scale": (3,),
            "pre_bias": (n,),
            "post_bias": (n,),
            "residual_bias": (n, n),
        }.items():
            param = nn.Parameter(
                torch.empty(shape, dtype=torch.float32), requires_grad=False
            )
            self.register_parameter(name, param)
        self.post = MHCPostOp()

    def pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the sublayer input and the `post` gates `[T, n, 1]` / `[T, n, n]`."""
        mixes = normalized_projection(x, self.projection, self.norm_eps)
        pre, post, comb = (self._gates if HAS_TRITON else self._gates_torch)(mixes)
        return collapse_streams(x, pre), post[:, :, None], comb

    def _gates(
        self, mixes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_tokens, n = mixes.shape[0], self.streams
        pre, post = mixes.new_empty(2, num_tokens, n).unbind()
        comb = mixes.new_empty(num_tokens, n, n)
        if num_tokens:
            _mix_gates_kernel[(num_tokens,)](
                mixes.contiguous(),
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
        return pre, post, comb

    def _gates_torch(
        self, mixes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reference for `_mix_gates_kernel`."""
        n = self.streams
        pre, post, comb = mixes.split([n, n, n * n], dim=-1)
        pre = torch.softmax(pre * self.scale[0] + self.pre_bias, dim=-1)
        post = post * self.scale[1] + self.post_bias
        post = post * torch.rsqrt((post / self.post_softcap).square() + 1.0)
        comb = comb.reshape(-1, n, n) * self.scale[2] + self.residual_bias
        comb = torch.softmax(comb, dim=-1) + self.eps
        comb = comb / (comb.sum(1, keepdim=True) + self.eps)
        for _ in range(self.sinkhorn_iters - 1):
            comb = comb / (comb.sum(2, keepdim=True) + self.eps)
            comb = comb / (comb.sum(1, keepdim=True) + self.eps)
        return pre, 2.0 * torch.sigmoid(post), comb


class River1StreamReadout(nn.Module):
    """Collapses the residual streams into the final hidden state."""

    def __init__(self, config: River1Config) -> None:
        super().__init__()
        n = config.mhc_streams
        self.norm_eps = config.layer_norm_eps
        for name, shape in {
            "projection": (n, n * config.hidden_size),
            "scale": (1,),
            "bias": (n,),
        }.items():
            param = nn.Parameter(
                torch.empty(shape, dtype=torch.float32), requires_grad=False
            )
            self.register_parameter(name, param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = normalized_projection(x, self.projection, self.norm_eps)
        pre = torch.softmax(logits * self.scale + self.bias, dim=-1)
        return collapse_streams(x, pre)
