# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One Muse Spark PTPC FP8 decoder layer in float64, from the o-path to the
next layer's QKVG GEMM, for the gfx942 specialized decode tests.

`Rounding` says where the math rounds: `EXACT` nowhere (the model's math on
the dequantized weights), `STOCK` where the stock forward does, with the
rounding rules stated here from the formats (`tests/models/common/
specialized_decode/reference.py`) and the stock ops' definitions, not taken
from the kernels."""

from dataclasses import dataclass

import torch

from tests.models.common.specialized_decode import reference as R

RMS_EPS = 1e-5
POST_EPS = 1e-8
ROUTE_EPS = 1e-15
HEAD_DIM = 64


@dataclass(frozen=True)
class TokenQuant:
    """A dynamic per-token e4m3fnuz quant: f32 `scale = max(amax / fp8_max,
    min_scale)` (`divide`) or `amax * f32(1 / fp8_max)`, codes
    `rne(f32(x * f32(1 / scale)))` saturated at `fp8_max`."""

    fp8_max: float
    min_scale: float
    divide: bool

    def __call__(self, x: torch.Tensor, nudge: bool = False) -> torch.Tensor:
        """The dequantized `x`. `nudge` takes `1 / scale` an f32 ulp down: the
        kernels' `v_rcp_f32` is within an ulp, and bf16 inputs land on FP8
        midpoints often, so the nudged reference is the reference's own noise
        floor."""
        amax = x.abs().amax(-1, keepdim=True)
        if self.divide:
            scale = R.f32_rne(amax / self.fp8_max)
        else:
            scale = R.f32_rne(amax * R.f32_rne(torch.tensor(1.0 / self.fp8_max)))
        scale = scale.clamp(min=self.min_scale)
        factor = R.f32_rne(1.0 / scale)
        if nudge:
            f = factor.float()
            factor = torch.nextafter(f, torch.zeros_like(f)).double()
        codes = R.round_float(R.f32_rne(x * factor), 3, -7, self.fp8_max)
        return codes * scale


# The stock ops with VLLM_ROCM_USE_AITER=1: dense inputs through AITER's
# `dynamic_per_token_scaled_quant` (the FNUZ format max 240, scale
# `amax * (1/240)`), the expert input through vLLM's `scaled_fp8_quant` and the
# expert intermediate through `silu_mul_token_quant` (vLLM's FNUZ max 224,
# floor `1/(224*512)`).
DENSE = TokenQuant(240.0, 0.0, divide=False)
MOE_IN = TokenQuant(224.0, 1.0 / (224.0 * 512.0), divide=False)
MOE_MID = TokenQuant(224.0, 1.0 / (224.0 * 512.0), divide=True)


@dataclass(frozen=True)
class Rounding:
    exact: bool
    nudge: bool = False

    def bf(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.exact else R.bf16_rne(x)

    def f32(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.exact else R.f32_rne(x)

    def quant(self, x: torch.Tensor, q: TokenQuant) -> torch.Tensor:
        return x if self.exact else q(x, self.nudge)


EXACT = Rounding(exact=True)
STOCK = Rounding(exact=False)
STOCK_NUDGED = Rounding(exact=False, nudge=True)


def dequant(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FNUZ codes [..., N, K] with per-row scales [..., N] -> float64."""
    return codes.double() * scale.double().unsqueeze(-1)


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def fp8_linear(rnd: Rounding, x, q: TokenQuant, w: torch.Tensor) -> torch.Tensor:
    """Per-token activation quant, the GEMM on the dequantized weight, bf16."""
    return rnd.bf(rnd.quant(x, q) @ w.T)


def boundary(
    rnd: Rounding, branch, stream, post_w, post_input_scale, alpha, beta, pre_w
):
    """`fused_norm_residual_norm_fwd`: the post-norm of `branch` (weightless
    when `post_w` is None, weight-first when `post_input_scale`), the gated
    residual in fp32, the next pre-norm (`w + 1`) in bf16. `(x, stream)`."""
    x = branch
    if post_w is not None and post_input_scale:
        x = x * (post_w + 1.0)
    y = rms(x, POST_EPS)
    if post_w is not None and not post_input_scale:
        y = y * (post_w + 1.0)
    new = rnd.f32(alpha * stream + beta * y)
    return rnd.bf(rms(new, RMS_EPS) * (pre_w + 1.0)), new


def route(logits: torch.Tensor, bias: torch.Tensor, topk: int):
    """`fused_muse_spark_routing`: the top-k of `sigmoid(l) + bias` (ties: the
    lowest id), weights `score / (sum + 1e-15)`; also the margin between the
    k-th and the next biased score."""
    scores = torch.sigmoid(logits)
    biased = scores + bias[None, :]
    order = torch.sort(biased, dim=-1, descending=True, stable=True)
    ids = order.indices[:, :topk]
    margin = order.values[:, topk - 1] - order.values[:, topk]
    picked = scores.gather(1, ids)
    return ids, picked / (picked.sum(-1, keepdim=True) + ROUTE_EPS), margin


def layer(
    rnd: Rounding, w: dict, rank: int, attn, og, stream, gather_sum, e_local: int
) -> dict:
    """The layer on rank `rank` in float64. `w`: the weights (float64 where
    dequantized; the experts as codes and scales, dequantized one at a
    time); `gather_sum`: the TP sum of the ranks' partials in rank order."""
    rows = attn.shape[0]
    d = lambda n: w[n].double()  # noqa: E731
    a = attn.double().view(rows, -1, HEAD_DIM)
    g = og.double().view(rows, -1, HEAD_DIM)
    gated = rnd.bf(rms(a, RMS_EPS) * torch.sigmoid(g)).reshape(rows, -1)
    y = rnd.bf(gather_sum(fp8_linear(rnd, gated, DENSE, w["o"])))
    x2, s1 = boundary(
        rnd,
        y,
        stream.double(),
        None,
        False,
        d("attn_alpha"),
        d("attn_beta"),
        d("pre_ffn_w"),
    )
    logits = rnd.f32(x2 @ w["router"].T)
    ids, tw, margin = route(logits, d("bias"), w["topk"])
    tw = rnd.f32(tw)
    pooled = rnd.bf(x2 @ w["pooler"].T)
    h = rnd.bf(rms(pooled, RMS_EPS) * (d("pre_expert_w") + 1.0))
    hq = rnd.quant(h, MOE_IN)
    part = torch.zeros_like(pooled)
    first = rank * e_local
    inter = w["w2"].shape[-1]
    for e in range(e_local):
        tok, k = (ids == first + e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        gu = rnd.bf(hq[tok] @ dequant(w["w13"][e], w["w13s"][e]).T)
        gate, up = gu[:, :inter], gu[:, inter:]
        act = rnd.bf(rnd.bf(gate * torch.sigmoid(gate)) * up)
        ye = rnd.bf(rnd.quant(act, MOE_MID) @ dequant(w["w2"][e], w["w2s"][e]).T)
        xe = ye * (d("post_expert_w") + 1.0)
        part.index_add_(0, tok, rms(xe, POST_EPS) * tw[tok, k][:, None])
    reduced = rnd.bf(gather_sum(rnd.bf(part)))
    branch = rnd.bf(reduced @ w["unpooler"].T)
    x3, s2 = boundary(
        rnd,
        branch,
        s1,
        d("post_ffn_w"),
        True,
        d("ffn_alpha"),
        d("ffn_beta"),
        d("pre_qkv_w"),
    )
    qkv = fp8_linear(rnd, x3, DENSE, w["qkvg"])
    return dict(x2=x2, ids=ids, margin=margin, stream=s2, qkv=qkv)
