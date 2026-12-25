# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DeepSeek-V4.1 AMD mono decode held to `DecodeNumerics` (RFC #68016, T2).

`DSV41MonoLayer.ffn` is the launch this file exercises: a layer whose attention
vLLM ran, from this rank's unreduced `wo_b` output through the attention's TP
reduce, the delayed mHC seam, the router, the routed and shared experts, the
top-k combine and the MoE's own all-reduce. The whole launch runs. Two of its
results are declared, with no tolerance anywhere: `res_out`, the folded mHC
streams the next layer reads, and the routing.

Three things are worth reading before the arithmetic below.

**The seam is replayed, not bounded, and `res_out` is declared exactly.** Every
operand reaching the fold is a bf16 or fp32 input the kernel receives bit for
bit, and nothing between them is a reduction whose order the kernel's source
leaves open: the TP reduce, the mHC fold, the collapse and the RMSNorm's sum of
squares all have their operation order written out in `mono/stages/seam.py`,
and the package sets no fast-math flag anywhere, so no multiply is contracted
into a following add. All four are therefore *replayed* operation for
operation, which makes `res_out` an equality and not a comparison: its declared
error is zero at every width of the sweep. Roundings that are not replayed are
*emulated* instead (`_nearer`), carrying only the chance that the kernel's own
value fell on the other side of a tie.

Replaying is not a refinement, it is the difference between a usable bound and
an unusable one. Charging a roundoff per operation instead declares the router's
scores to 1.5e-3 of themselves and leaves 61 of the sweep's 642 rows with the
top-6 boundary inside the bound, one row in eleven. Replayed, the scores come
out between 4e-5 and 1.6e-4, within a factor of two of the floor the router's
own GEMV sets, and 3 rows of 642 overlap.

**The routing is read, not inferred.** `DSV41MonoLayer.route_view` hands back
the experts the kernel picked. Which expert ran is a discrete choice that no
bound on an output can speak to: one flipped pick of a top-6-of-384 moves a
token further than any roundoff, and a test comparing only outputs would report
that as a numerical failure somewhere else entirely. The router's own path is
deep (the collapse, the RMSNorm, a GEMV over K=5120, an exponential, a softplus
and a square root), and the one piece of it that cannot be replayed is
`hw_rsq`, one ulp by the ISA, which is a single common factor a token rather
than a per-column noise. `max_undetermined` is 0.0: of the three rows in the
sweep whose score bounds overlap the top-6 boundary, none may be excused unless
the kernel picks differently there first, and over the measured sweep none did.

`max_overlapping` is 2, which is the separate claim that the bound is tight.
It caps how many rows of one width may overlap at all, which is the only thing
holding the declared scores down from above: a bound declared far too wide
excuses nothing, matches every pick and makes `Routing.admissible` easier, so
without this cap it would be invisible to every other assertion in the suite.
The measured maximum at any width is 1, and 2 leaves one row of headroom for
an arch whose RNG stream puts its near-ties elsewhere.

**The MoE output is not declared, and cannot be.** `out` is two FP8 GEMVs with
an FP8 requantization between them. The requantization's step (an E4M3 ulp, 12%
relative) is smaller than the first GEMV's own error envelope, so it cannot be
emulated the way the seam's roundings are: the reference does not know which
side of it the kernel landed. Charging it instead puts a whole step of error on
every intermediate element, and the second GEMV then amplifies that by
`sum |m||w| / |sum m w|`, about 7x at K=2304. The result is a declared bound 4.7
times the answer it bounds, which is exactly the vacuity
`test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` exists to
reject. Measured at width 2, that 4.7 is the *ceiling*: it assumes a perfectly
reproduced expert operand and the tightest defensible rounding fallback. So
this is a property of the arithmetic, not of how hard this file tries, and
nothing short of a non-worst-case model of `bounds._FP8_BLOCK_PRECISION` would
change it. Reported to RFC #68016 rather than papered over with a tolerance.

Not bounding `out` is not the same as not looking at it, though, and the two
should not be confused. No other check here reaches the expert path at all: the
bound checks compare `res_out`, which the fold produces before any expert runs,
and the routing check compares which experts were picked rather than what they
produced. So `test_the_moe_output_is_live` holds `out` to the two things that
can be asserted of it without a tolerance, that it is finite and that every
token row was written, which is what an all-NaN expert path or a combine that
never ran would fail.

Deliberate limits, each with its reason:

- `vllm()` returns None. The two-sided comparison is advisory, it can only
  suppress a failure, and composing an unfused vLLM FFN to compare against is a
  separate piece of work.
- Only the FFN launch, not `DSV41MonoLayer.forward`. The full layer needs
  reference definitions for the indexer, SWA key selection, the `fp8_ds_mla`
  record layout and the four attention projections, none of which exist yet.
  The FFN launch is a production entry point on its own.
- TP4. TP1 is impossible here (`mono/attention/plan.py` asserts
  `tp in (2, 4, 8)`, and `MERGE_WIDTHS` has no TP1 key), so the contract's
  "sweep at TP1" cannot apply to this package at all.
"""

import math
from dataclasses import dataclass, field
from typing import Any

import pytest
import ray
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import numerics as N
from tests.models.common.specialized_decode import reference as R
from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)
from vllm.platforms import current_platform

TP = 4

# ---------------------------------------------------------------- shapes
# Mirrored from the kernel rather than imported, so that one of them changing
# under this file is a failure and not a silently different comparison.
# `MonoLayerWeights.check` and the assertion in `declare_ffn` hold them to it.
HIDDEN = 5120
HC = 4  # mHC residual streams
MIX = HC * (HC + 2)  # 24: the mix projection's rows, pre | post | comb
EXPERTS, TOPK = 384, 6

MXFP8_GROUP = 32  # the MX block an E8M0 scale code covers

# (mantissa bits, minimum normal exponent), as `reference.round_float` takes.
F32 = (23, -126)
BF16 = (7, -126)

# ----------------------------------------------------------------- depth
# The one reduction in this file that is *bounded* rather than replayed. A
# `depth=` counts the dependent fp32 adds the reduction performs, and the
# default `bounds.dot` would charge is the whole K, which here is 5120 and far
# past the point where the bound exceeds the answer. Overstating a depth is
# safe, it only buys the kernel slack that
# `test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` then has to
# catch; understating one fails loudly.
#
# `bounds.mfma_accumulation_bound` names this one itself: DeepSeek-V4.1's router
# sums 5120 products as 4 parts of 8 waves of 5 butterfly steps, a longest
# dependent chain of 47 adds rather than 5121.
ROUTER_DEPTH = 47

# ------------------------------------------------- the seam's own shape
# `seam.stage_norm`: 256 threads, thread `tt` owning columns `8 tt + 2048 ch`
# for the three chunks `ch`, the columns past HIDDEN contributing a zero.
NORM_THREADS = 256
NORM_QUAD = 8  # columns a thread of a chunk
NORM_CHUNKS = 3
# The lane and wave butterflies that reduce the per-thread sums, xor offsets in
# the order `common/ops.butterfly` applies them, which is the numerical
# contract that routine's docstring names.
LANE_OFFSETS = (1, 2, 4, 8, 16, 32)
WAVE_OFFSETS = (1, 2)
WAVE = 64
NORM_EPS = 1e-20  # `seam.EPS`, inside the `fma` with 1 / HIDDEN


# ------------------------------------------------------- emulated rounding
def _quantum(x: torch.Tensor, fmt: tuple[int, int]) -> torch.Tensor:
    """The spacing of `fmt` at `x`: one ulp, or the subnormal spacing below the
    format's smallest normal. `reference.round_float` rounds onto exactly this
    grid and derives it the same way, which is what lets the two be compared."""
    mantissa_bits, min_exponent = fmt
    exponent = (torch.frexp(x.double().abs()).exponent.long() - 1).clamp(
        min=min_exponent
    )
    return torch.exp2((exponent - mantissa_bits).double())


def _nearer(x: B.Bounded, value: torch.Tensor, quantum: torch.Tensor) -> B.Bounded:
    """`x` put through a rounding onto the grid `quantum`, *emulated* into the
    reference: `value` is this reference's own value rounded, and what is left of
    the error is only the chance that the kernel's value rounded the other way.

    A rounding is a step function, so it returns the same grid point for the
    kernel's value as for this one unless the two straddle a tie. The distance
    from `x.value` to the nearest tie is what is left of the half-step once the
    rounding has moved it, so where the declared error cannot reach that, the
    rounding contributes nothing at all. Where it can, the two grid points are
    at most `|x_hat - x|` plus a step and a half apart (a half from each
    rounding, and the step may double across a binade boundary); two steps is
    charged, which is that with room.

    An input carrying *no* error is settled whatever the gap, including the
    gap of zero that an exact tie gives: the kernel's value is then this value,
    and a rounding is a function, so the two land on the same grid point by the
    same tie-break. That case is not a corner here. A bf16 operand summed in
    fp32 lands on a bf16 tie about one time in seven, so without this the seam
    would hand a sixth of its elements a whole step of error and nothing
    downstream of the RMSNorm, whose denominator every element shares, could be
    emulated at all.

    This is `bounds.Bounded.stored` generalized to a value that already carries
    error, and it degrades gracefully: an input whose error is already far wider
    than a step comes out at `error + 2 quantum`, which is about what bounding
    the rounding outright would have given."""
    gap = (quantum / 2 - (x.value - value).abs()).clamp(min=0.0)
    settled = (x.error < gap) | (x.error == 0)
    error = torch.where(settled, torch.zeros_like(gap), x.error + 2 * quantum)
    return B.Bounded(value, error)


def _rounded(x: B.Bounded, fmt: tuple[int, int] = BF16) -> B.Bounded:
    """`x` rounded to `fmt`, emulated."""
    return _nearer(x, R.round_float(x.value, *fmt), _quantum(x.value, fmt))


def _f32(x: torch.Tensor) -> torch.Tensor:
    """One exact fp32 arithmetic result, rounded the way the hardware rounds it.

    Every `*` and `+` on an `fx.Float32` lowers to `arith.mulf` / `arith.addf`
    carrying the ambient fast-math flags (`flydsl.expr.utils.arith`), and this
    package never opens a `fastmath(...)` context, so no multiply is contracted
    into a following add and each operation rounds once. `stages/seam.fma` is
    the only fusion in the seam, and it is written out wherever it is meant,
    which is what makes the arithmetic below reproducible rather than merely
    boundable."""
    return R.round_float(x, *F32)


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True, slots=True)
class FFNInputs:
    """One decode step's operands, in both of the forms the two halves of the
    contract need: the kernel's own layouts for `run`, and float64 logicals for
    `declare`.

    The float64 ones are not a second copy. They are *derived* from the kernel's
    by unshuffling and dequantizing (`reference.unshuffle_weight`,
    `unshuffle_scale`, `dequant_mxfp4`, `dequant_fp8`), so a weight the kernel
    reads differently from the way this file reads it shows up as a failure and
    not as two tests agreeing with each other.

    Everything but `part` and `weights` is identical on every rank: the
    attention partial is this rank's share of a sum, and the expert weights are
    this rank's shard. Both are held for all `tp` ranks, because the declaration
    describes the all-reduced output and so needs all of them."""

    width: int
    tp: int
    device: torch.device
    inter: int  # a routed expert's padded intermediate on one rank
    sh_inter: int  # the shared expert's

    # ---- the kernel's layouts, one entry a rank
    part: list[torch.Tensor]  # [M, HIDDEN] bf16
    weights: list[Any]  # MonoLayerWeights

    # ---- replicated across ranks, the kernel's layouts
    residual: torch.Tensor  # [M, HC, HIDDEN] bf16
    post_mix: torch.Tensor  # [M, HC, 1] f32
    res_mix: torch.Tensor  # [M, HC, HC] f32
    pre_mix: torch.Tensor  # [M, HC] f32

    # ---- float64 logicals, what `declare` reads
    gate_w: torch.Tensor  # [EXPERTS, HIDDEN]
    bias: torch.Tensor  # [EXPERTS]
    ffn_norm: torch.Tensor  # [HIDDEN]


def _shuffle_weight(weight: torch.Tensor, rows: int = 16) -> torch.Tensor:
    """The inverse of `reference.unshuffle_weight`: a row-major `[..., N, K]`
    weight into AITER's preshuffle, which is the layout `MonoLayerWeights`
    holds. It is that function's permutation read the other way round, so the
    two have to be changed together."""
    n, k = weight.shape[-2:]
    lane = 16 // weight.element_size()
    blocks = weight.reshape(-1, n // rows, rows, k // lane, lane)
    return blocks.transpose(-3, -2).reshape(weight.shape)


def _shuffle_scale(scales: torch.Tensor) -> torch.Tensor:
    """The inverse of `reference.unshuffle_scale`. Row `32 r + 16 a + b` and
    column `8 c + 4 d + e` are stored in `(r, c, e, b, d, a)` order, so going
    the other way is that permutation inverted."""
    rows, cols = scales.shape[-2:]
    logical = scales.reshape(-1, rows // 32, 2, 16, cols // 8, 2, 4)
    return logical.permute(0, 1, 4, 6, 3, 5, 2).reshape(scales.shape)


def _random_mxfp4(
    shape: tuple[int, ...], generator: torch.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A random MXFP4 weight `[..., N, K]` in AITER's layouts: packed `fp4x2`
    bytes `[..., N, K / 2]` and E8M0 codes `[..., N, K / 32]`.

    Drawn logically and then shuffled, rather than straight into the stored
    layout, so that each scale stays with the group it scales. A random byte
    pattern would dequantize just as happily with every scale attached to the
    wrong 32 values, and the kernel and this file would then disagree for a
    reason that has nothing to do with arithmetic.

    Codes 118..122 are `2^-9 .. 2^-5` and E2M1 reaches 6, which puts a group in
    the same range as the bf16 activations it meets."""
    *lead, n, k = shape
    codes = torch.randint(
        0,
        256,
        (*lead, n, k // 2),
        generator=generator,
        device=device,
        dtype=torch.uint8,
    )
    scales = torch.randint(
        118,
        123,
        (*lead, n, k // MXFP8_GROUP),
        generator=generator,
        device=device,
        dtype=torch.uint8,
    )
    return _shuffle_weight(codes), scales


def _random_mxfp8(
    shape: tuple[int, int], generator: torch.Generator, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """A random MXFP8 weight `[N, K]`: E4M3 bytes row-major with E8M0 codes over
    32 x 32 blocks, the layout the shared expert's linears keep."""
    n, k = shape
    values = torch.randn((n, k), generator=generator, device=device)
    scales = torch.randint(
        118,
        123,
        (n // 32, k // 32),
        generator=generator,
        device=device,
        dtype=torch.uint8,
    )
    return values.clamp(-6.0, 6.0).to(torch.float8_e4m3fn), scales


def build_inputs(width: int, seed: int, tp: int, device: torch.device) -> FFNInputs:
    """One step's weights and activations, drawn identically on every rank.

    One generator a shard, all seeded off `seed`, so that every rank draws every
    rank's shard and arrives at the same tensors without the ranks having to
    agree on anything at run time, which they cannot do inside a declaration."""
    from vllm.models.deepseek_v41.amd.mono.runner import MonoLayerWeights
    from vllm.models.deepseek_v41.amd.mono.stages.dims import Dims

    dims = Dims(tp)
    inter, sh_inter = dims.inter, dims.sh_inter

    def generator(tag: int) -> torch.Generator:
        g = torch.Generator(device=device)
        g.manual_seed(seed * 1_000_003 + tag)
        return g

    g = generator(0)
    # Replicated. Every rank's seam and router has to see the same bits, or the
    # all-reduce at the end is summing four different layers.
    residual = torch.randn((width, HC, HIDDEN), generator=g, device=device).to(
        torch.bfloat16
    )
    # The kernel produces `post_mix` as `2 sigmoid(.)` and `pre_mix` positive,
    # so these are the ranges the fold and the collapse really see.
    post_mix = torch.rand((width, HC, 1), generator=g, device=device) * 2.0
    res_mix = torch.rand((width, HC, HC), generator=g, device=device) / HC
    pre_mix = torch.rand((width, HC), generator=g, device=device) + 0.1
    gate_w = (torch.randn((EXPERTS, HIDDEN), generator=g, device=device) * 0.02).to(
        torch.bfloat16
    )
    bias = torch.randn((EXPERTS,), generator=g, device=device) * 0.02
    ffn_norm = torch.randn((HIDDEN,), generator=g, device=device).to(torch.bfloat16)
    # The mix projection publishes the *next* seam's mixes, so none of this
    # reaches this launch's `out`. It is supplied because the kernel reads it.
    mix_fn = torch.randn((MIX, HC * HIDDEN), generator=g, device=device) * 0.02
    mix_scale = torch.ones((3,), device=device)
    mix_base = torch.zeros((MIX,), device=device)
    attn_norm = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)

    part: list[torch.Tensor] = []
    weights: list[Any] = []
    for rank in range(tp):
        gp = generator(1 + rank)
        # The attention partial is one rank's share of a sum of `tp` of them.
        part.append(
            (torch.randn((width, HIDDEN), generator=gp, device=device) / tp).to(
                torch.bfloat16
            )
        )
        w13, w13_s = _random_mxfp4((EXPERTS, 2 * inter, HIDDEN), gp, device)
        w2, w2_s = _random_mxfp4((EXPERTS, HIDDEN, inter), gp, device)
        w2_s = torch.nn.functional.pad(
            w2_s, (0, dims.down_scale_cols - inter // MXFP8_GROUP)
        )
        sgu, sgu_s = _random_mxfp8((2 * sh_inter, HIDDEN), gp, device)
        sw2, sw2_s = _random_mxfp8((HIDDEN, sh_inter), gp, device)
        w = MonoLayerWeights(
            attn=None,
            hc_attn_fn=mix_fn,
            hc_attn_scale=mix_scale,
            hc_attn_base=mix_base,
            attn_norm=attn_norm,
            hc_ffn_fn=mix_fn,
            hc_ffn_scale=mix_scale,
            hc_ffn_base=mix_base,
            ffn_norm=ffn_norm,
            gate_w=gate_w,
            bias=bias,
            w13=w13.view(torch.float4_e2m1fn_x2),
            w13_s=_shuffle_scale(
                w13_s.reshape(EXPERTS * 2 * inter, HIDDEN // MXFP8_GROUP)
            ),
            w2=w2.view(torch.float4_e2m1fn_x2),
            w2_s=_shuffle_scale(w2_s.reshape(EXPERTS * HIDDEN, dims.down_scale_cols)),
            sgu=sgu,
            sgu_s=sgu_s,
            sw2=sw2,
            sw2_s=sw2_s,
        )
        w.check(tp, EXPERTS)
        weights.append(w)

    return FFNInputs(
        width=width,
        tp=tp,
        device=device,
        inter=inter,
        sh_inter=sh_inter,
        part=part,
        weights=weights,
        residual=residual,
        post_mix=post_mix,
        res_mix=res_mix,
        pre_mix=pre_mix,
        gate_w=gate_w.double(),
        bias=bias.double(),
        ffn_norm=ffn_norm.double(),
    )


# ------------------------------------------------------------ declaration
def _agrees(replayed: torch.Tensor, closed_form: torch.Tensor, what: str) -> None:
    """Hold a replayed fp32 expression to the float64 closed form of the same
    quantity, to a *generous* multiple of the roundoff the replay can carry.

    The replays below are transcriptions of kernel source, and a transcription
    slip (a term in the wrong order, a product paired with the wrong mix) would
    otherwise reach the hardware as a confidently wrong declaration with no
    bound wide enough to make the failure readable. This catches it on CPU
    instead, and it is deliberately loose: it is checking that two expressions
    are the same expression, not how closely they round."""
    scale = closed_form.abs().amax().clamp(min=R.FLT_MIN)
    allowed = 64 * B.F32_ROUNDOFF * scale.item()
    apart = (replayed - closed_form).abs().amax().item()
    assert apart <= allowed, (
        f"{what} replayed from the kernel's source differs from the reference "
        f"closed form by {apart:.3e}, over the {allowed:.3e} that the replay's "
        "own rounding can account for: the two are not the same expression."
    )


def _normed(inputs: FFNInputs, lin: torch.Tensor) -> B.Bounded:
    """`seam.stage_norm` replayed on the collapsed row `lin` `[M, HIDDEN]`:
    `bf16((x rsq(fma(sum, 1/H, eps))) w)`. -> the router's input, declared.

    The sum of squares is not a reduction whose order has to be guessed. 256
    threads each take 24 columns, `8 tt + 2048 ch`, square and accumulate them
    in series; a 6-step lane butterfly reduces the wave, four wave totals go
    through a 2-step butterfly, and `common/ops.butterfly` applies its offsets
    in the order it is given, which that routine's docstring names as the
    numerical contract. All of it is replayed, so the sum is the kernel's sum
    and not a bound on it.

    What is left is `hw_rsq`, one ulp, and the two fp32 multiplies that apply
    it. Those two are *charged* rather than replayed: an error already the size
    of an fp32 step cannot be emulated through an fp32 rounding (the step the
    two values may disagree by is wider than the roundoff being avoided), so
    emulating there would cost more than it saves. The final store to bf16 is
    emulated again, because by then the error is four orders below a bf16
    step."""
    width = lin.shape[0]
    columns = NORM_THREADS * NORM_QUAD
    thread = torch.arange(NORM_THREADS, device=lin.device)
    base = (
        thread[:, None] * NORM_QUAD
        + torch.arange(NORM_CHUNKS, device=lin.device) * columns
    )
    taken = base < HIDDEN  # [NORM_THREADS, NORM_CHUNKS]
    at = base.clamp(max=HIDDEN - NORM_QUAD)[..., None] + torch.arange(
        NORM_QUAD, device=lin.device
    )
    mine = torch.where(
        taken[..., None], lin[:, at.reshape(-1)].view(-1, *at.shape), 0.0
    )

    # 24 squares a thread, chunk by chunk and column by column inside a chunk.
    square = mine.reshape(width, NORM_THREADS, NORM_CHUNKS * NORM_QUAD)
    total = torch.zeros(width, NORM_THREADS, dtype=lin.dtype, device=lin.device)
    for column in range(NORM_CHUNKS * NORM_QUAD):
        total = _f32(total + _f32(square[..., column] * square[..., column]))

    lane = torch.arange(WAVE, device=lin.device)
    total = total.reshape(width, NORM_THREADS // WAVE, WAVE)
    for offset in LANE_OFFSETS:
        total = _f32(total + total[..., lane ^ offset])
    wave = total[..., 0]  # [M, NORM_THREADS // WAVE], lane 0's store to `red`
    slot = torch.arange(NORM_THREADS // WAVE, device=lin.device)
    for offset in WAVE_OFFSETS:
        wave = _f32(wave + wave[..., slot ^ offset])

    # `fma(tot, 1 / HIDDEN, EPS)`: the reciprocal is the fp32 constant the
    # kernel holds, the product and the sum round once between them.
    scale = R.round_float(torch.full_like(wave[..., :1], 1.0 / HIDDEN), *F32)
    mean = _f32(wave[..., :1] * scale + R.round_float(_like(lin, NORM_EPS), *F32))
    root = mean.rsqrt()
    rstd = B.Bounded(root, B.transcendental_bound(root))

    scaled = B.mul(B.Bounded.exact(lin), rstd)
    scaled = B.Bounded(scaled.value, scaled.error + B.F32_ROUNDOFF * scaled.value.abs())
    weighted = B.mul(scaled, B.Bounded.exact(inputs.ffn_norm))
    weighted = B.Bounded(
        weighted.value, weighted.error + B.F32_ROUNDOFF * weighted.value.abs()
    )
    return _rounded(weighted)


def _like(x: torch.Tensor, value: float) -> torch.Tensor:
    """`value` as a one-element tensor of `x`'s dtype and device, so that a
    constant the kernel holds in fp32 can be rounded to fp32 the same way."""
    return torch.full((1,), value, dtype=x.dtype, device=x.device)


def _seam(inputs: FFNInputs) -> tuple[B.Bounded, B.Bounded]:
    """The FFN launch up to the router's input: the attention's TP reduce, the
    delayed mHC fold, the collapse and the RMSNorm (`seam.reduce_slice_quad`
    then `seam.stage_norm`). -> the fold `[M, HC, HIDDEN]`, which the kernel
    returns as `res_out` and the next layer reads as its residual, and `normed`
    `[M, HIDDEN]`, which the router scores.

    Every operand here is a bf16 or f32 input the kernel receives bit for bit,
    and no step between them is a reduction whose order the source leaves open,
    so the whole stretch is *reproduced* rather than bounded: the TP reduce, the
    fold, the collapse and the RMSNorm's sum of squares are each replayed
    operation for operation in `_f32`, and `res_out` is declared exactly. The
    one thing that cannot be replayed is `hw_rsq`, a hardware reciprocal square
    root the ISA documents to 1 ulp, so that is the only error the router's
    input carries and it is one common factor a token rather than a per-column
    noise.

    Replaying is not merely tighter than charging a roundoff per operation, it
    is the difference between a usable bound and an unusable one: charged, this
    stretch declares a routing score to about 1.5e-3 of itself and leaves one
    row in eleven with the top-6 boundary inside the bound, which excuses a
    tenth of the routing comparison. Replayed, it declares to about 6e-5 and
    excuses almost nothing."""
    parts = [p.double() for p in inputs.part]
    # `common/ops.sum_partials`: fp32, rank order 0 .. tp - 1, then bf16. Every
    # partial sum is emulated rather than charged, because every operand is a
    # bf16 the kernel receives bit for bit: the reduce is reproduced exactly,
    # down to the tie-break of the bf16 store, and `pend` carries no error at
    # all. Charging the fp32 roundings instead would cost a sixth of the
    # elements a whole bf16 step, since a sum of bf16s lands on a bf16 tie that
    # often, and the RMSNorm below would spread that over every element.
    pend = B.Bounded.exact(parts[0])
    for rank in range(1, inputs.tp):
        pend = _rounded(B.Bounded(pend.value + parts[rank], pend.error), fmt=F32)
    pend = _rounded(pend)

    # The fold applies the mixes the *previous* seam handed out, which is what
    # "delayed" means: the mixes this seam publishes feed the next launch, not
    # this one, so no Sinkhorn lies on the path to `res_out` or to the router,
    # and none is declared. `seam.reduce_slice_quad`, output stream by output
    # stream: `post pend + comb_0 r_0`, then the two middle terms added one at
    # a time, then the last folded in by the one explicit `fma` in the routine,
    # which rounds its product and its sum together and so is written as one
    # `_f32` of the whole expression.
    post = inputs.post_mix.squeeze(-1).double().unsqueeze(-1)  # [M, HC out, 1]
    comb = inputs.res_mix.double().transpose(-1, -2)  # [M, HC out, HC source]
    residual = inputs.residual.double()  # [M, HC source, HIDDEN]
    fold = _f32(
        _f32(post * pend.value.unsqueeze(-2))
        + _f32(comb[..., 0:1] * residual[..., 0:1, :])
    )
    for h in range(1, HC - 1):
        fold = _f32(fold + _f32(comb[..., h : h + 1] * residual[..., h : h + 1, :]))
    fold = _f32(comb[..., HC - 1 :] * residual[..., HC - 1 :, :] + fold)
    folded = B.Bounded.exact(R.round_float(fold, *BF16))
    _agrees(
        fold,
        R.mhc_post(
            pend.value, inputs.residual, inputs.post_mix.squeeze(-1), inputs.res_mix
        ),
        "the mHC fold",
    )

    # The same routine's collapse, `sum_h pre_h rows_h` over the bf16 values the
    # fold just stored, accumulated from zero in stream order and published as
    # one more bf16 pair.
    pre = inputs.pre_mix.double().unsqueeze(-1)  # [M, HC, 1]
    collapse = _f32(pre[..., 0, :] * folded.value[..., 0, :])
    for source in range(1, HC):
        collapse = _f32(
            collapse + _f32(pre[..., source, :] * folded.value[..., source, :])
        )
    collapsed = R.round_float(collapse, *BF16)
    _agrees(collapse, R.mhc_collapse(folded.value, inputs.pre_mix), "the collapse")

    return folded, _normed(inputs, collapsed)


def _scores(inputs: FFNInputs, normed: B.Bounded) -> B.Bounded:
    """The quantity the router takes its top-k by: `sqrt(softplus(logit))` plus
    the correction bias, declared, `[M, EXPERTS]`.

    The bias steps back out of the arithmetic afterwards (a pick's weight comes
    off the score alone), but it is in the comparison, so it is what the tie
    margin has to be measured on. The router sums its four parts in fp32, not
    bf16, and `ROUTER_DEPTH` is the chain that sum really has."""
    logits = B.dot(normed, B.Bounded.exact(inputs.gate_w), depth=ROUTER_DEPTH)
    # `moe._score`: exp2, log2, then sqrt, each a 1-ulp hardware transcendental.
    exponential = B.exp2(B.Bounded(logits.value * R.LOG2E, logits.error * R.LOG2E))
    one_plus = B.add(B.Bounded.exact(torch.ones_like(exponential.value)), exponential)
    logarithm = B.elementwise(
        one_plus,
        torch.log2(one_plus.value),
        1.0 / (one_plus.value * math.log(2.0)),
        relative=B.TRANSCENDENTAL_RELATIVE,
        absolute=B.TRANSCENDENTAL_FLUSH,
    )
    ln2 = math.log(2.0)
    softplus = B.Bounded(logarithm.value * ln2, logarithm.error * ln2)
    # Past 20 both the kernel and `F.softplus` return the logit itself.
    big = logits.value > 20.0
    softplus = B.Bounded(
        torch.where(big, logits.value, softplus.value),
        torch.where(big, logits.error, softplus.error),
    )
    root = softplus.value.clamp(min=0.0).sqrt()
    score = B.elementwise(
        softplus,
        root,
        0.5 / root.clamp(min=R.FLT_MIN),
        relative=B.TRANSCENDENTAL_RELATIVE,
        absolute=B.TRANSCENDENTAL_FLUSH,
    )
    return B.add(score, B.Bounded.exact(inputs.bias))


@dataclass(frozen=True, slots=True)
class Declared:
    """One width's declaration: the output the two bound checks compare against,
    and the scores the routing check needs. Held together because both come out
    of one walk of the seam, which is the part worth not repeating."""

    res: B.Bounded  # [M, HC, HIDDEN], the kernel's `res_out`
    scores: B.Bounded  # [M, EXPERTS]


def declare_ffn(inputs: FFNInputs) -> Declared:
    """`DSV41MonoLayer.ffn`'s `res_out` and its router scores, declared: the
    float64 values and the bounds on them, from one walk of the same
    expression."""
    folded, normed = _seam(inputs)
    assert folded.value.shape == (inputs.width, HC, HIDDEN), folded.value.shape
    assert normed.value.shape == (inputs.width, HIDDEN), normed.value.shape
    return Declared(res=folded, scores=_scores(inputs, normed))


# ---------------------------------------------------------------- the spec
@dataclass(slots=True)
class DSV41MonoFFN:
    """`DecodeSpec` over `DSV41MonoLayer.ffn` on one TP rank.

    Stateful only in its caches. Every check of the suite runs against one
    instance at one width, and the declaration is the expensive half of this
    file, so `build`, `declare` and `run` are each memoized: recomputing the
    declaration for the routing check would double the step for nothing, and
    re-running the kernel would leave `route_view` reading a different launch's
    scratch than the one the bound was compared against."""

    layer: Any
    rank: int
    tp: int
    device: torch.device
    widths: tuple[int, ...]
    max_width: int
    # Nothing is excused, and over the sweep nothing has needed to be: across
    # the 29 widths (642 rows, seed = width) the kernel picked the reference's
    # six experts in every row. This cap counts only rows the excusal actually
    # carried, so it stays at zero whether or not a bound happens to overlap.
    max_undetermined: float = 0.0
    # How wide the score bound is, which is the separate question. Measured on
    # a TP4 MI355X over the same sweep: 3 rows of 642 have the top-6 boundary
    # inside the declared score bound, at widths 18, 19 and 48, one row each,
    # so the measured maximum at any one width is 1.
    #
    # Declared at 2, one row of headroom. `build_inputs` draws on the device,
    # so a different arch walks a different RNG stream and lands its near-ties
    # in different rows; the gfx942 arm has not been swept yet. The headroom
    # costs nothing against what this cap is for: an unpinned router bound
    # leaves 14 of 48 rows overlapping at the widest width (see the PR's
    # measurement), which 2 still rejects by a factor of seven.
    max_overlapping: int = 2
    max_excused: float = 0.0  # `vllm()` is None, so there is nothing to excuse
    _built: dict[int, FFNInputs] = field(default_factory=dict)
    _declared: dict[int, Declared] = field(default_factory=dict)
    _ran: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    def build(self, width: int, seed: int) -> FFNInputs:
        if width not in self._built:
            self._built[width] = build_inputs(width, seed, self.tp, self.device)
        return self._built[width]

    def _declaration(self, inputs: FFNInputs) -> Declared:
        if inputs.width not in self._declared:
            self._declared[inputs.width] = declare_ffn(inputs)
        return self._declared[inputs.width]

    def declare(self, inputs: FFNInputs) -> B.Bounded:
        return self._declaration(inputs).res

    def _launch(self, inputs: FFNInputs) -> tuple[torch.Tensor, torch.Tensor]:
        """One memoized launch, as `(out, res_out)`.

        The whole FFN runs: the router, both expert paths and the MoE's
        all-reduce all execute, and `route` reads the picks the same launch
        made."""
        if inputs.width not in self._ran:
            out, res_out, *_ = self.layer.ffn(
                inputs.weights[self.rank],
                inputs.part[self.rank],
                inputs.residual,
                inputs.post_mix,
                inputs.res_mix,
                inputs.pre_mix,
                topk=TOPK,
            )
            torch.accelerator.synchronize()
            self._ran[inputs.width] = (out, res_out)
        return self._ran[inputs.width]

    def run(self, inputs: FFNInputs) -> torch.Tensor:
        """The launch's `res_out`, the folded mHC streams the next layer reads.

        `out` is the one thing this file does not *bound*, for the reason the
        module docstring gives. It is still held to being finite and written,
        by `test_the_moe_output_is_live`, which reads it through
        `moe_output`."""
        return self._launch(inputs)[1]

    def moe_output(self, inputs: FFNInputs) -> torch.Tensor:
        """The launch's `out`, the MoE result after the top-6 combine and the
        all-reduce. Same launch as `run`, not a second one."""
        return self._launch(inputs)[0]

    def supports(self, width: int) -> bool:
        return self.layer.supports(width)

    def vllm(self, inputs: FFNInputs) -> torch.Tensor | None:
        return None

    def route(self, inputs: FFNInputs) -> N.Routing:
        # The picks live in scratch, which only the launch writes, so the launch
        # has to have happened. `run` is memoized, so this is the step the bound
        # was compared against rather than a second one.
        self.run(inputs)
        chosen, _ = self.layer.route_view(inputs.width, EXPERTS, TOPK)
        return N.Routing(
            chosen=chosen.long(),
            scores=self._declaration(inputs).scores,
            topk=TOPK,
        )


# --------------------------------------------------------------- the suite
def _widths() -> tuple[int, ...]:
    """The step widths the decode merges to at TP4. Not filtered by arch:
    `DSV41MonoLayer.ffn` compiles for the width it is handed and
    `MERGE_WIDTHS` is the same on both, while gfx942's lower cap
    (`mono_decode.MAX_ROWS_GFX942`) lives in the dispatcher above this layer. A
    CI step that cannot afford the widest widths names the ones it wants, which
    is what one test id a width is for."""
    from vllm.models.deepseek_v41.amd.mono_decode import MERGE_WIDTHS

    return MERGE_WIDTHS[(TP, False)]


def _max_width() -> int:
    from vllm.models.deepseek_v41.amd.mono.runner import MAX_TOKENS

    return MAX_TOKENS


class DSV41MonoFFNNumerics(N.DecodeNumerics):
    """The adapter: which package this decode is, which widths it is held at,
    and the object the workers run the suite's checks on.

    Deliberately not named `Test...`, so pytest does not collect it, because it
    cannot be: its spec needs a `DSV41MonoLayer`, whose constructor performs a
    peer-memory handshake collective over the TP group, and the collecting
    process has no TP group. The collected surface is
    `test_the_ffn_meets_its_declared_numerics` below, which starts the workers;
    this class is what each of them instantiates once and walks with
    `check_all`."""

    # A string literal rather than `PACKAGE`: the static gate reads this
    # without importing the file, and a name it would have to resolve reads as
    # no declaration at all.
    package = "vllm/models/deepseek_v41/amd/mono"
    # Which collected test runs this class, since pytest does not collect it by
    # name. Without it the gate cannot tell a deliberately uncollected adapter
    # from one that is silently never run.
    driven_by = "test_the_ffn_meets_its_declared_numerics"
    widths = _widths()
    max_width = _max_width()

    def test_the_moe_output_is_live(self, spec: "DSV41MonoFFN", width: int):
        """`out` cannot be bounded, for the reason the module docstring gives,
        but it is still two FP8 GEMVs, a requantization, the top-6 combine and
        an all-reduce, and no other check here reaches any of it.

        Left unexamined that is a whole expert path which can return NaN, or
        never be written at all, with this suite green: the two bound checks
        compare `res_out`, which the fold produces before the experts run, and
        the routing check compares picks rather than what was done with them.
        Being unable to say how close `out` is to right is not a reason to
        decline to notice that it is missing. Finiteness and a non-empty row
        are what can be asserted without inventing a tolerance, and an all-NaN
        or never-written expert path fails both."""
        out = spec.moe_output(spec.build(width, seed=width))
        assert out.shape == (width, HIDDEN), (
            f"width {width}: the MoE output is {tuple(out.shape)}, not "
            f"{(width, HIDDEN)}"
        )
        N.assert_finite(out, "the MoE output", width)
        empty = ~(out != 0).any(dim=-1)
        assert not empty.any(), (
            f"width {width}: {int(empty.sum())} token rows of the MoE output "
            f"are entirely zero, first at {int(empty.nonzero()[0])}. Nothing "
            "the experts or the combine produced reached those tokens."
        )


def _numerics_worker(monkeypatch, tp_size, pp_size, rank, port, width):
    from vllm.v1.worker.workspace import init_workspace_manager

    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        init_workspace_manager(device)

        from vllm.distributed import get_tp_group
        from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer

        suite = DSV41MonoFFNNumerics()
        spec = DSV41MonoFFN(
            layer=DSV41MonoLayer(tp_size, rank, get_tp_group().cpu_group, device),
            rank=rank,
            tp=tp_size,
            device=device,
            widths=suite.widths,
            max_width=suite.max_width,
        )
        # Every check the suite has, read off the class rather than listed
        # here: a check added to the contract has to reach this adapter without
        # this file being edited, or the gate goes on reporting the package
        # covered while one fewer check runs.
        ran = suite.check_all(spec, width)
        assert len(ran) >= 5, (
            f"rank {rank} ran only {len(ran)} checks ({list(ran)}), which is "
            "fewer than the four of the contract plus this adapter's own"
        )


@ray.remote(num_gpus=1, max_calls=1)
def _ffn_numerics(monkeypatch, tp_size, pp_size, rank, distributed_init_port, width):
    _numerics_worker(monkeypatch, tp_size, pp_size, rank, distributed_init_port, width)


@dataclass(frozen=True, slots=True)
class _At:
    """`multi_process_parallel` calls `test_target.remote(monkeypatch, tp, pp,
    rank, port)` and passes nothing of the caller's own, so the width rides on
    the target instead of on the call."""

    width: int

    def remote(self, *args):
        return _ffn_numerics.remote(*args, self.width)


@pytest.mark.skipif(
    not current_platform.is_rocm(), reason="the mono decode is an AMD kernel"
)
@pytest.mark.skipif(
    torch.accelerator.device_count() < TP,
    reason=f"needs {TP} devices; this decode has no TP1 build",
)
@pytest.mark.parametrize(
    "width",
    N.sweep_widths(DSV41MonoFFNNumerics.widths, DSV41MonoFFNNumerics.max_width),
)
def test_the_ffn_meets_its_declared_numerics(
    monkeypatch: pytest.MonkeyPatch, width: int
):
    """Every check of the T2 suite at one width, at TP4.

    One id a width rather than one a check, because each id costs a Ray cluster,
    a layer build on every rank and a float64 declaration over most of 384
    experts: a launch per check would pay all of that over again to assert one
    more thing about the same numbers. The sweep stays one id a width, which is
    what lets a CI step name a single one."""
    multi_process_parallel(monkeypatch, TP, 1, _At(width))
