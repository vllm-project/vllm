# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multiway Dynamic Dense (MUDD) routing and zero-centered RMS norms.

Purpose and Design
------------------
Every NCP layer constructs four hidden streams (query, key, value, residual)
from weighted mixtures of retained hidden states. ``SelfMuddRoute`` mixes the
current tower's input, block-end outputs, and current layer output to form new
streams; ``CrossMuddRoute`` mixes a predecessor tower's published bank and adds
a tanh-gated delta to the existing streams.

All MUDD and tower norms store zero-centered weights in checkpoints
(``gamma - 1``). ``effective_gamma`` attaches ``effective_gamma_loader`` so the
unit offset is added once at weight-loading time rather than during forward
execution.

Both the router and the fused ``mix_norm_scale_add`` step are registered as
``flexible_layout`` custom operators so ``torch.compile`` preserves strided bank
views without inserting copies and dispatches the concrete row-count kernel
geometry at runtime (including inside FULL decode CUDA graph captures).

Public Functions and Classes
----------------------------
- ``effective_gamma_loader(param, loaded) -> None``: Weight loader that copies
  ``loaded`` into ``param`` and adds ``1.0`` in place.
- ``effective_gamma(*shape, init=1.0) -> nn.Parameter``: Parameter initialized
  to ``init`` carrying ``effective_gamma_loader``.
- ``ZeroCenteredNorm(width, eps)``: RMS normalization module backed by
  ``effective_gamma``.
- ``norm_and_add(norm, x, residual, out=None) -> torch.Tensor``: Computes
  ``residual + norm(x)`` in one fused Triton pass.
- ``route_weights(x, norm_weight, w1, w2, static, eps) -> torch.Tensor``:
  Computes per-token softmax mixing weights ``[rows, streams, sources]`` via
  ``torch.ops.vllm.ncp_route_weights``.
- ``bank_width(num_layers, block_size) -> int``: Number of sources in a
  published tower bank (block-end count plus the tower input).
- ``SelfMuddRoute(config, layer_index, depth)``: Intra-tower MUDD route taking
  ``sources [count, rows, hidden]`` and returning ``[4, rows, hidden]``.
- ``MuddRoutes(config)``: Top-level container holding ``encoder``, ``predictor``,
  and ``decoder`` ``SelfMuddRoute`` lists at their checkpoint parameter paths.
- ``CrossMuddRoute(config, num_sources)``: Inter-tower MUDD route taking
  ``(current, bank, streams, scales=None, bias=None)`` and returning
  ``[4, rows, hidden]``; ``fold_absorbed()`` pre-multiplies ``tanh(gate_param)``
  into ``post_norm_weight``.

Usage
-----
::

    streams = self_route(stacked_sources)
    streams = cross_route(raw, cross_bank, streams, cross_scales)
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from ..nvidia.ops.route_kernels import (
    FUSED_ROUTER_ROWS,
    mix_norm_scale_add,
    norm_scale_add,
    router_tail,
    router_weights,
    source_scales,
)
from .config import NCPQwen35V3Config


def effective_gamma_loader(param: nn.Parameter, loaded: torch.Tensor) -> None:
    param.data.copy_(loaded)
    param.data.add_(1.0)


def effective_gamma(*shape: int, init: float = 1.0) -> nn.Parameter:
    param = nn.Parameter(torch.full(shape, init))
    param.weight_loader = effective_gamma_loader
    return param


class ZeroCenteredNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = effective_gamma(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.numel(),), self.weight, self.eps)


def norm_and_add(
    norm: ZeroCenteredNorm,
    x: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    return norm_scale_add(
        x.unsqueeze(0),
        norm.weight.unsqueeze(0),
        residual,
        norm.eps,
        None if out is None else out.unsqueeze(0),
    ).squeeze(0)


def _ncp_route_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if x.shape[0] < FUSED_ROUTER_ROWS:
        return router_weights(x, norm_weight, w1, w2, static, eps)
    projected = F.linear(
        F.rms_norm(x, (norm_weight.numel(),), norm_weight, eps), w1
    )
    return router_tail(projected, w2, static)


def _ncp_route_weights_fake(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    streams, sources = static.shape
    return x.new_empty((x.shape[0], streams, sources))


direct_register_custom_op(
    op_name="ncp_route_weights",
    op_func=_ncp_route_weights,
    mutates_args=[],
    fake_impl=_ncp_route_weights_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


def _ncp_source_scales(sources: torch.Tensor, eps: float) -> torch.Tensor:
    return source_scales(sources, eps)


def _ncp_source_scales_fake(sources: torch.Tensor, eps: float) -> torch.Tensor:
    return sources.new_empty(
        (sources.shape[0], sources.shape[1]), dtype=torch.float32
    )


direct_register_custom_op(
    op_name="ncp_source_scales",
    op_func=_ncp_source_scales,
    mutates_args=[],
    fake_impl=_ncp_source_scales_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


def _ncp_mix_norm_scale_add(
    sources: torch.Tensor,
    weights: torch.Tensor,
    source_norm: torch.Tensor,
    post_norm: torch.Tensor,
    residual: torch.Tensor,
    source_eps: float,
    post_eps: float,
    scales: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return mix_norm_scale_add(
        sources,
        weights,
        source_norm,
        post_norm,
        residual,
        source_eps,
        post_eps,
        scales,
        bias,
    )


def _ncp_mix_norm_scale_add_fake(
    sources: torch.Tensor,
    weights: torch.Tensor,
    source_norm: torch.Tensor,
    post_norm: torch.Tensor,
    residual: torch.Tensor,
    source_eps: float,
    post_eps: float,
    scales: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return sources.new_empty(
        (weights.shape[1], sources.shape[0], sources.shape[2])
    )


direct_register_custom_op(
    op_name="ncp_mix_norm_scale_add",
    op_func=_ncp_mix_norm_scale_add,
    mutates_args=[],
    fake_impl=_ncp_mix_norm_scale_add_fake,
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


def route_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.vllm.ncp_route_weights(
        x, norm_weight, w1, w2, static, eps
    )


def bank_width(num_layers: int, block_size: int) -> int:
    ends = len(range(block_size - 1, num_layers, block_size))
    if num_layers % block_size:
        ends += 1
    return ends + 1


class SelfMuddRoute(nn.Module):
    def __init__(
        self, config: NCPQwen35V3Config, layer_index: int, depth: int
    ) -> None:
        super().__init__()
        self.eps = config.mudd_epsilon
        self.num_sources = 2 + layer_index // config.self_mudd_block_size
        self.residual_only = layer_index == depth - 1
        self.streams = 1 if self.residual_only else 4
        width = self.streams * self.num_sources
        self.source_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.router_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.post_norm = effective_gamma(
            self.streams, config.hidden_size, init=0.001
        )
        self.router_w1 = ReplicatedLinear(
            config.hidden_size, width, bias=False, return_bias=False
        )
        self.router_w2 = ReplicatedLinear(
            width, width, bias=False, return_bias=False
        )
        self.static_weight = nn.Parameter(
            torch.zeros(self.streams, self.num_sources)
        )

    def forward(self, sources: torch.Tensor) -> torch.Tensor:
        if sources.shape[0] != self.num_sources:
            raise ValueError(
                f"self route expects {self.num_sources} sources, "
                f"got {sources.shape[0]}"
            )
        current = sources[-1]
        weights = route_weights(
            current,
            self.router_norm.weight,
            self.router_w1.weight,
            self.router_w2.weight,
            self.static_weight,
            self.eps,
        )
        streams = torch.ops.vllm.ncp_mix_norm_scale_add(
            sources.permute(1, 0, 2),
            weights,
            self.source_norm.weight,
            self.post_norm,
            current,
            self.eps,
            self.eps,
            None,
        )
        return streams.expand(4, -1, -1) if self.residual_only else streams


class MuddRoutes(nn.Module):
    def __init__(self, config: NCPQwen35V3Config) -> None:
        super().__init__()
        depths = {
            "encoder": config.encoder_layers,
            "predictor": config.predictor_layers,
            "decoder": config.decoder_layers,
        }
        self.routes = nn.ModuleDict(
            {
                tower: nn.ModuleList(
                    SelfMuddRoute(config, index, depth)
                    for index in range(depth)
                )
                for tower, depth in depths.items()
            }
        )


class CrossMuddRoute(nn.Module):
    def __init__(self, config: NCPQwen35V3Config, num_sources: int) -> None:
        super().__init__()
        self.eps = config.cross_mudd_epsilon
        self.num_sources = num_sources
        width = 4 * num_sources
        self.source_norm_weight = effective_gamma(config.hidden_size)
        self.router_norm_weight = effective_gamma(config.hidden_size)
        self.post_norm_weight = effective_gamma(4, config.hidden_size)
        self.router_w1 = ReplicatedLinear(
            config.hidden_size, width, bias=False, return_bias=False
        )
        self.router_w2 = ReplicatedLinear(
            width, width, bias=False, return_bias=False
        )
        self.static_logits = nn.Parameter(torch.zeros(4, num_sources))
        self.gate_param = nn.Parameter(torch.full((4,), math.atanh(0.02)))
        self.gated_post: torch.Tensor | None = None

    def fold_absorbed(self) -> None:
        self.gated_post = (
            torch.tanh(self.gate_param).unsqueeze(-1) * self.post_norm_weight
        ).contiguous()

    def forward(
        self,
        current: torch.Tensor,
        bank: torch.Tensor,
        streams: torch.Tensor,
        scales: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bank.shape[1] != self.num_sources:
            raise ValueError(
                f"cross route expects {self.num_sources} sources, got "
                f"{bank.shape[1]}"
            )
        if self.gated_post is None:
            raise RuntimeError(
                "CrossMuddRoute weights have not been folded; "
                "call fold_absorbed() after loading weights"
            )
        weights = route_weights(
            current,
            self.router_norm_weight,
            self.router_w1.weight,
            self.router_w2.weight,
            self.static_logits,
            self.eps,
        )
        return torch.ops.vllm.ncp_mix_norm_scale_add(
            bank,
            weights,
            self.source_norm_weight,
            self.gated_post,
            streams,
            self.eps,
            self.eps,
            scales,
            bias,
        )
