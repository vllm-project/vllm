# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multiway dynamic dense connections: a per-token router and the mixes it drives.

Every layer builds its four streams -- query, key, value and residual -- as
weighted mixtures of what the tower has retained, with the weights produced per
token by a two-matrix router: normalize, project, GELU, project, add a static
logit per (stream, source), softmax over the sources. Self-MUDD mixes a tower's
own block-end outputs and replaces the streams; Cross-MUDD mixes a previous
tower's bank and adds a gated delta to the streams it was given. A layer's
source count grows with depth in blocks, so the router's width changes between
layers while the arithmetic does not.

Every norm here stores zero-centered gamma: what the checkpoint holds is the
effective weight minus one, and a norm applied to the stored value would scale
by about zero instead of about one. The offset is added once, when the weight is
loaded, by the loader `effective_gamma` attaches to the parameter -- so the
parameters these modules hold are the effective weights, and a forward is a
plain RMS norm. Doing it in the forward instead costs a pass over every weight
on every step for a value that never changes.

Public functions and classes

`ZeroCenteredNorm` is RMS normalization under that convention, as a module so
that the checkpoint's parameter names land on it. One ATen kernel, measured
against the engine's RMSNorm, which is slower for these widths.

`effective_gamma_loader(param, loaded)` is the rule itself, for a parameter
built elsewhere -- a norm inherited from the tree, whose weight this checkpoint
stores zero-centered although the tree's own models do not. Interface: a
parameter and the checkpoint's tensor; writes the effective weight. Principle:
one rule, wherever the parameter came from.

`effective_gamma(*shape, init=1.0)` creates one of those parameters, both for
the module above and for the routes below that hold several at once. Interface:
the shape, and the effective value to initialize to for a parameter that is
never loaded; returns a parameter carrying the loader that adds the one back.
Principle: the convention is applied in one place, and that place is the load
rather than the forward.

`norm_and_add(norm, x, residual, out)` is `residual + norm(x)` in one pass,
for the two places a layer ends that way; `out` is where to write, so a tower
can have the layer write into its bank of sources.

`norm_scale_add` in `nvidia.ops.route_kernels` does the same for a weight per
stream, and the scale and the residual with it, in one kernel.
Interface: `[streams, rows, hidden]` and a `[streams, hidden]` weight; returns
the same shape. Principle: `F.rms_norm` takes a weight over the normalized axis
only, so the per-stream scale is applied as a separate broadcast multiply and
all four streams are covered by one normalization instead of four.

`norm_and_mix` in `nvidia.ops.route_kernels` is the middle of a route: the
sources normalized and then summed into the streams, in the three passes the
arithmetic needs. Both routes call it, so neither can drift from the other.

`route_weights(x, norm_weight, w1, w2, static, eps, streams, sources)` produces
the mixing weights. Interface: `[rows, hidden]` and the router's parameters;
returns `[rows, streams, sources]` summing to one over the last axis. Below
`FUSED_ROUTER_ROWS` rows it is one Triton program per row -- registered as an
operator, so that a compiler keeps it whole instead of replacing it with five
library calls whose two projections are twenty numbers wide -- and above it the
library's five kernels, which is a choice of kernel and not of arithmetic: the
two agree to bfloat16's resolution. Principle: both routers share it, so they
cannot drift apart, and the row count decides the form so that neither width
pays for the other's.

`SelfMuddRoute` is one layer's self route. Interface: constructed with the
config, the layer's index within its tower and the tower's depth;
`forward(sources)` takes `[count, rows, hidden]`, the tower's input and the
block-end outputs with this layer's own output last, and returns the four
streams. Principle: the sources arrive laid out rather than gathered, with the
sources outermost so that each is contiguous, and the last layer of a tower
computes only the residual stream, since nothing downstream reads the other
three.

`CrossMuddRoute` is one layer's cross route. Interface: constructed with the
config and the bank's width; `forward(current, bank, streams)` takes the bank
as a `[rows, sources, hidden]` tensor and returns the four streams with a gated
delta added. Principle: the gate starts near zero, so a freshly initialized
cross route is nearly the identity.

`bank_width(num_layers, block_size)` is how many sources a tower's bank has.
Interface: the publishing tower's depth and the cross-MUDD block size; returns
its block-end count plus one for the tower's own input. Principle: a bank's
width follows from the depth, so no router is built with a count a caller
guessed.

Usage

    streams = self_route(current, history)
    streams = cross_route(current, stacked_encoder_bank, streams)
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .config import NCPQwen35V3Config
from ..nvidia.ops.route_kernels import (
    FUSED_ROUTER_ROWS,
    norm_and_mix,
    norm_scale_add,
    router_weights,
)

# Above this many rows a sum of scaled sources beats a two-source matmul:
# measured between 8 rows, where the matmul is 1.3 microseconds ahead, and 32,
# where it is 4.3 behind.


def effective_gamma_loader(param: nn.Parameter, loaded: torch.Tensor) -> None:
    """Add back the one the checkpoint's zero-centered gamma leaves out.

    Attached to a parameter as its `weight_loader`, which is how the loader
    finds it. Separate from `effective_gamma` because a norm this model
    inherits from the tree builds its own parameter: that one is given this
    loader after the fact, since the convention is the checkpoint's and not the
    inherited layer's.
    """
    param.data.copy_(loaded)
    param.data.add_(1.0)


def effective_gamma(*shape: int, init: float = 1.0) -> nn.Parameter:
    """A gamma stored one less than it is used, holding the value it is used as.

    Training centers these weights on zero, so the checkpoint keeps gamma minus
    one. Adding the one back is a pass over the whole weight, and a forward that
    does it pays for that pass on every norm of every step although the result
    never changes after loading. So it belongs to the load, and the parameter
    carries the loader that does it: on an H200 at decode widths, moving this one
    addition out of the forward took a norm from 13.0 to 5.4 microseconds, which
    over this model's norms is more than a millisecond a step.

    `init` is the effective value, for the case of a parameter never loaded.
    """
    param = nn.Parameter(torch.full(shape, init))
    param.weight_loader = effective_gamma_loader
    return param


class ZeroCenteredNorm(nn.Module):
    """RMS normalization whose weight the checkpoint stores as gamma minus one.

    `F.rms_norm` and not the engine's RMSNorm, which was tried and measured:
    the engine's dispatches to its C extension only for the widths and layouts
    that extension covers, and this model's norms -- a stream slice of
    `[3, rows, hidden]`, a head's content of 128, a position's 64 -- land on
    its native path instead, which is an upcast, a square, a mean, a reciprocal
    square root and a multiply as five kernels against this one. A prefill step
    went from 319.5 ms to 382.9 and a decode step from 4.61 to 5.59, so the
    engine's norm is the wrong choice here even though it is the engine's.
    """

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
    """`residual + norm(x)`, in one pass over the data.

    A layer ends twice this way, and written as two operators that is two
    passes and two kernels: a profile of a prefill step put 11.8 ms of a 321
    ms step in the additions alone. The engine's own fused form is not this
    one -- `RMSNorm(x, residual)` normalizes the sum, where this model adds
    the norm -- so the kernel the routes use serves here too. The residual is
    read through its strides, so a stream of a wider tensor needs no copy.

    The two operators were tried under a compiler, on the reasoning that a
    kernel it cannot see into is a kernel it cannot fuse, and that Triton's
    own launch path is the more expensive one -- a profile counted 370 of
    those launches in a prefill step and ten percent of the time the card
    spent idle. It is not faster: a prefill and a step at a batch of four
    measured 72.39 ms against this form's 72.65, and at a batch of 64 578.9
    against 563.1, where three processes of the same tree spread 2.7 and 3.0
    percent. The arithmetic says why, and it should have been done first: one
    pass here becomes a norm and an add, so a compiler that does not fuse the
    two across this call launches two kernels where this launches one.
    """
    # One stream, on the axis the streams live on: the route's tail counts the
    # streams outermost, so a lone stream is `[1, rows, hidden]`.
    return norm_scale_add(
        x.unsqueeze(0),
        norm.weight.unsqueeze(0),
        residual,
        norm.eps,
        None if out is None else out.unsqueeze(0),
    ).squeeze(0)


def _fused_route_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """The fused router as an operator the compiler keeps whole."""
    return router_weights(x, norm_weight, w1, w2, static, eps)


def _fused_route_weights_fake(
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
    op_func=_fused_route_weights,
    mutates_args=[],
    fake_impl=_fused_route_weights_fake,
    dispatch_key=current_platform.dispatch_key,
)


def route_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
    streams: int,
    sources: int,
) -> torch.Tensor:
    # Which of the two is faster depends on the row count, and the fused
    # program wins by about two to one up to `FUSED_ROUTER_ROWS`: at 128 rows
    # and four streams of five sources, 8.62 microseconds against 17.42.
    #
    # The fused program is kept under a compiler as well. A compiler fuses
    # the norm, the gelu and the softmax, and leaves the two projections as
    # library calls whose second dimension is the router's width, twenty
    # numbers at most: a trace of a decode step at a batch of 128 is 72 percent
    # GEMM, every heavy GEMM in it has a tile whose second dimension is 8, 16
    # or 24, and a `splitKreduce` runs 266 times a step behind them. Those are
    # these projections, and one Triton program replaces all of it.
    #
    # So the fused program is registered as an operator instead: the compiler
    # keeps it whole, which is the point, and the row count decides as it does
    # eagerly. A graph compiled for a given width knows that width, so the
    # branch is static per graph and no guard is asked for.
    if x.shape[0] < FUSED_ROUTER_ROWS:
        return torch.ops.vllm.ncp_route_weights(
            x, norm_weight, w1, w2, static, eps
        )
    hidden = F.linear(
        F.rms_norm(x, (norm_weight.numel(),), norm_weight, eps), w1
    )
    logits = F.linear(F.gelu(hidden), w2) + static.reshape(1, -1)
    return logits.unflatten(-1, (streams, sources)).softmax(dim=-1)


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
        # The self route names its norms as modules and its post norm as a bare
        # parameter; the cross route below does the opposite. Both follow the
        # checkpoint rather than one another.
        self.source_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.router_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.post_norm = effective_gamma(
            self.streams, config.hidden_size, init=0.001
        )
        # The engine's linear, not `nn.Linear`: these are replicated rather
        # than sharded -- the router's output is twenty numbers -- and going
        # through the engine's layer means its weight loader and its parallel
        # conventions rather than a second set of ours. The parameter names are
        # the same either way, so the checkpoint does not notice.
        self.router_w1 = ReplicatedLinear(
            config.hidden_size, width, bias=False, return_bias=False
        )
        self.router_w2 = ReplicatedLinear(
            width, width, bias=False, return_bias=False
        )
        self.static_weight = nn.Parameter(torch.zeros(self.streams, self.num_sources))

    def forward(self, sources: torch.Tensor) -> torch.Tensor:
        """This route's sources, laid out with the sources outermost.

        `sources` is `[count, rows, hidden]` and its last one is what this
        layer produced, which the tower wrote there: nothing is gathered here.
        A stack per layer cost 9.89 ms of a 321 ms prefill step. The sources
        are outermost so that each one is a contiguous block of rows -- the
        router needs that and would otherwise copy -- while the mixing kernel
        reads them through the strides of the transposed view, which is all it
        asks for.
        """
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
            self.streams,
            self.num_sources,
        )
        # The norm and the mix together, in three passes over the sources
        # rather than four: the stack is read once for the scales and once for
        # the sum, and the streams are written once.
        mixed = norm_and_mix(
            sources.permute(1, 0, 2),
            weights,
            self.source_norm.weight,
            self.eps,
        )
        streams = norm_scale_add(mixed, self.post_norm, current, self.eps)
        return streams.expand(4, -1, -1) if self.residual_only else streams


class MuddRoutes(nn.Module):
    """Every tower's self routes, which belong to the model rather than a tower.

    The checkpoint stores them at `mudd.routes.<tower>.<layer>`, so a tower
    receives its list and does not own it; a tower that registered them would
    rename every one of their parameters.
    """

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
                    SelfMuddRoute(config, index, depth) for index in range(depth)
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

    def forward(
        self,
        current: torch.Tensor,
        bank: torch.Tensor,
        streams: torch.Tensor,
    ) -> torch.Tensor:
        if bank.shape[1] != self.num_sources:
            raise ValueError(
                f"cross route expects {self.num_sources} sources, got "
                f"{bank.shape[1]}"
            )
        weights = route_weights(
            current,
            self.router_norm_weight,
            self.router_w1.weight,
            self.router_w2.weight,
            self.static_logits,
            self.eps,
            4,
            self.num_sources,
        )
        # The norm and the mix together, as in the self route. The bank arrives
        # as the tensor its owner holds -- a tower's stacked block ends, or a
        # slice of the predictor's pooled sources -- so nothing is copied to
        # make it one, and the kernel reads it through its strides.
        mixed = norm_and_mix(
            bank, weights, self.source_norm_weight, self.eps
        )
        if self.gated_post is None:
            raise ValueError(
                "a cross route was asked to mix before its gate was folded "
                "into its post norm; the model folds it when loading finishes"
            )
        return norm_scale_add(mixed, self.gated_post, streams, self.eps)

    def fold_absorbed(self) -> None:
        """The gate joins the post norm, once, after the weights are loaded.

        Both are constants at inference: `tanh(gate)` scales each stream's
        delta and the post norm scales each stream's row, so their product is
        one weight of the shape the fused tail wants. Folding it here rather
        than on the first forward keeps it out of whatever memory pool that
        forward runs in, which for a graph capture is a pool that is reused as
        soon as the capture ends.
        """
        self.gated_post = (
            torch.tanh(self.gate_param).unsqueeze(-1) * self.post_norm_weight
        )
