# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Error bounds for helpers that cannot be bit-exact.

The bounds are derived from the ISA's documented accuracy and from the
arithmetic each helper performs, not measured from the kernel they check.
They are shared so that every model's tests are bounded the same way.
The one exception is `_FP8_BLOCK_PRECISION`, an empirical envelope.

Two ways to carry a bound. `RoundingModel` differentiates an elementwise
formula by autograd: the short way to write a primitive. `Bounded` and its
propagators carry `(value, bound)` forward one operation at a time with a
closed form per reduction: the way to write a whole decode. Autograd cannot
do the second, since it differentiates `result.sum()`, which is the
per-element derivative only for a diagonal Jacobian.

Three things the result is not:

- Not second order. Products of two error terms are dropped.
- Not a distance from the real number, but from an *emulation*. Rounding
  the caller already reproduced in its float64 reference is excluded by a
  smaller `depth`; see `mfma_accumulation_bound`. `nearer` is the same
  trade for one rounding of a value already carrying error, and is the
  only propagator here that is exact rather than a bound.
- Not tight over a deep unemulated reduction. The worst case grows like K
  where the real error grows like sqrt(K), 79x at K=5120, enough for the
  bound to exceed the answer it bounds. Emulated rounding and a declared
  `depth` buy that back.

`_FP8_BLOCK_PRECISION` is the one empirical number here, about 97% of the
GEMV bound at K=5120 with block=32. So "no model supplies a tolerance" is
true of this file; "every bound is derived" is not.

ISA references:
- CDNA3: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf
- CDNA4: https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from tests.models.common.specialized_decode import reference as R

# Unit roundoff of float32 (half an ulp at 1): the relative error of one
# round-to-nearest operation.
F32_ROUNDOFF = 2.0**-24

# The ISA documents V_EXP_F32, V_LOG_F32, V_RSQ_F32 and V_RCP_F32 as accurate
# to 1 ulp, with denormal results flushed to zero.
TRANSCENDENTAL_RELATIVE = 2 * F32_ROUNDOFF
TRANSCENDENTAL_FLUSH = R.FLT_MIN


def transcendental_bound(reference: torch.Tensor) -> torch.Tensor:
    """Allowed error of a hardware transcendental: 1 ulp of `reference`, or
    the whole result where it may be flushed to zero.

    The flush region starts just above `FLT_MIN`, because a result there may
    round down to a denormal and then be flushed.
    """
    return torch.where(
        reference.abs() < TRANSCENDENTAL_FLUSH * (1 + TRANSCENDENTAL_RELATIVE),
        TRANSCENDENTAL_FLUSH,
        R.ulp(reference, torch.float32),
    )


# Empirical, not derived: the gfx950 FP8 MFMA sums each K block at the
# precision of the block's largest product, and the ISA does not say how much
# that drops. The measured error of `test_mfma_scaled` is 0.20-0.24 of the
# resulting bound.
_FP8_BLOCK_PRECISION = 2.0**-14


class RoundingModel:
    """First-order rounding error of a float32 formula, computed by autograd.

    Evaluate the formula in float64 and wrap each float32 operation in a call
    to the instance, which models it as `value * (1 + relative) + absolute`.
    `bound` then returns `sum_i |d result / d e_i| * |e_i|` over those error
    terms. Second-order terms are ignored.

    Only elementwise formulas are supported, since the gradient is taken of
    `result.sum()`.
    """

    def __init__(self) -> None:
        # (error term, its maximum magnitude)
        self._perturbations: list[tuple[torch.Tensor, float]] = []

    def __call__(
        self,
        value: torch.Tensor,
        relative: float = F32_ROUNDOFF,
        absolute: float = 0.0,
    ) -> torch.Tensor:
        """Model one operation with the given relative and absolute error.
        The defaults are a correctly rounded float32 operation."""
        relative_term = torch.zeros_like(value, requires_grad=True)
        self._perturbations.append((relative_term, relative))
        value = value * (1 + relative_term)
        # Skipped when zero to save autograd memory on large inputs.
        if absolute:
            absolute_term = torch.zeros_like(value, requires_grad=True)
            self._perturbations.append((absolute_term, absolute))
            value = value + absolute_term
        return value

    def transcendental(self, value: torch.Tensor) -> torch.Tensor:
        """Model a 1-ulp, flush-to-zero hardware transcendental."""
        return self(value, TRANSCENDENTAL_RELATIVE, TRANSCENDENTAL_FLUSH)

    def bound(self, result: torch.Tensor) -> torch.Tensor:
        """Maximum error of `result` from the exact formula."""
        assert self._perturbations, "the formula went through no rounding"
        assert all(term.shape == result.shape for term, _ in self._perturbations), (
            "elementwise formulas only: a rounding whose shape differs from "
            "the result's means the formula reduced across elements"
        )
        gradients = torch.autograd.grad(
            result.sum(), [term for term, _ in self._perturbations]
        )
        total = torch.zeros_like(gradients[0])
        for (_, size), gradient in zip(self._perturbations, gradients):
            total = total + size * gradient.abs()
        return total


def _block_max_products(a: torch.Tensor, b: torch.Tensor, block: int) -> torch.Tensor:
    """Sum over K blocks of `max_k |a_k b_k|`, for `a` `[..., M, K]` and
    `b` `[..., N, K]`."""
    a, b = a.double().abs(), b.double().abs()
    total = torch.zeros(*a.shape[:-1], b.shape[-2], dtype=R.F64, device=a.device)
    for k in range(0, a.shape[-1], block):
        a_block, b_block = a[..., k : k + block], b[..., k : k + block]
        total = total + (a_block.unsqueeze(-2) * b_block.unsqueeze(-3)).amax(-1)
    return total


def mfma_accumulation_bound(
    a: torch.Tensor,
    b: torch.Tensor,
    acc: torch.Tensor,
    block: int | None = None,
    *,
    depth: int | None = None,
) -> torch.Tensor:
    """Worst-case error of an MFMA computing `D = C + A B^T` with fp32
    accumulation over K: `depth * 2^-24 (|C| + |A| |B|^T)`.

    Products of bf16 or fp8 operands are exact in fp32, so only the adds
    round. For FP8 MFMAs, pass `block` to add the block-sum term
    `block * _FP8_BLOCK_PRECISION * sum_blocks max_k |a_k b_k|`.

    `depth` counts the rounding steps the caller's float64 reference did
    **not** already reproduce. The `K + 1` default (every add, plus the
    accumulator's) assumes the worst on both counts, and two things shrink
    it at no cost in rigor:

    - A pinned summation order is a tree, not a chain. DeepSeek-V4.1's
      router sums 5120 products as 4 parts of 8 waves of 5 butterfly steps,
      so its longest dependent chain is 47 adds rather than 5121:
      `depth=47`, 109x tighter and equally true.
    - Rounding the reference already emulated is not rounding this bound
      has to cover. `depth=0` once it emulated all of it.

    Args:
        a: Dequantized float64 operand, `[..., M, K]`.
        b: Dequantized float64 operand, `[..., N, K]`.
        acc: Accumulator input C, `[..., M, N]`.
        block: FP8 K-block size, or None for an fp32 accumulation.
        depth: Unemulated rounding steps, or None for `K + 1`.

    """
    if depth is None:
        depth = a.shape[-1] + 1
    assert depth >= 0, f"a rounding depth cannot be negative, got {depth}"
    bound = depth * F32_ROUNDOFF * (acc.abs() + a.abs() @ b.abs().transpose(-1, -2))
    if block is not None:
        bound = bound + block * _FP8_BLOCK_PRECISION * _block_max_products(a, b, block)
    return bound


# ------------------------------------------------------------- propagation
@dataclass(frozen=True, slots=True)
class Bounded:
    """A float64 value and a bound on how far an implementation of it lands.

    `value` is the exact result so far, possibly with a kernel's
    intermediate rounding emulated into it; `error` bounds
    `|implementation - value|` elementwise and is non-negative.

    Each propagator below carries `error` through its own Jacobian and adds
    what its own arithmetic rounds off, so one walk through them yields a
    decode's reference and its tolerance from the same expression.
    """

    value: torch.Tensor
    error: torch.Tensor

    def __post_init__(self) -> None:
        assert self.value.shape == self.error.shape, (
            f"a bound is elementwise: {tuple(self.error.shape)} does not "
            f"match the value's {tuple(self.value.shape)}"
        )
        assert self.value.dtype == R.F64 and self.error.dtype == R.F64, (
            "propagate in float64, so the propagation is not itself the "
            f"error: got {self.value.dtype} and {self.error.dtype}"
        )

    @staticmethod
    def exact(value: torch.Tensor) -> "Bounded":
        """An input the kernel receives bit-exactly, so far contributing no
        error of its own."""
        value = value.double()
        return Bounded(value, torch.zeros_like(value))

    @staticmethod
    def stored(
        value: torch.Tensor, round_to: Callable[[torch.Tensor], torch.Tensor]
    ) -> "Bounded":
        """An input the kernel receives already rounded to a storage format,
        `round_to` being the rule from `reference` (`bf16_rne`, say).

        The rounding is *emulated*, not bounded: the reference holds the
        rounded value, so it contributes nothing. This is the cheapest
        tightening available and the reason the rules are shared."""
        return Bounded.exact(round_to(value.double()))

    def relative(self) -> torch.Tensor:
        """The bound as a fraction of the value, for reporting."""
        return self.error / self.value.abs().clamp(min=R.FLT_MIN)


def elementwise(
    argument: Bounded,
    value: torch.Tensor,
    derivative: torch.Tensor,
    *,
    relative: float = F32_ROUNDOFF,
    absolute: float = 0.0,
) -> Bounded:
    """An elementwise function of one argument, given its exact `value` and
    its `derivative` at `argument.value`.

    `|f(x_hat) - f(x)| <= |f'(x)| |x_hat - x|` to first order, plus the
    rounding of computing it, modelled as `value * (1 + relative) +
    absolute` exactly as `RoundingModel` does."""
    error = derivative.abs() * argument.error + relative * value.abs() + absolute
    return Bounded(value, error)


def rounded(
    x: Bounded, *, relative: float = F32_ROUNDOFF, absolute: float = 0.0
) -> Bounded:
    """One more rounding of a value already computed, such as a float32
    result being stored to bf16 (`relative=2**-8`). The rounding is *charged*:
    see `emulated_rounding` for the same step reproduced instead."""
    return Bounded(x.value, x.error + relative * x.value.abs() + absolute)


def nearer(x: Bounded, round_to: Callable[[torch.Tensor], torch.Tensor]) -> Bounded:
    """`x` put through `round_to`, the rounding *emulated* into the reference
    rather than charged: the value becomes this reference's own value rounded,
    and what is left of the error is only the chance that the kernel's value
    landed on a different grid point. `round_to` must be elementwise and
    monotone, which every rule in `reference` is except `mx_quantize`, whose
    E8M0 scale a group of 32 shares: moving one element there moves the scale,
    so the three roundings below are not of the same function.

    Monotone is what makes this exact. The kernel's value, somewhere within
    `x.error` of `x.value`, rounds to a grid point somewhere between the two
    ends of that interval rounded, and both ends are reachable: no smaller
    error is sound and no larger one is needed. Most of the time the three
    roundings agree and the error is zero. Exact to float64, that is: an error
    below float64's own spacing at the value moves neither end and comes back
    settled, which takes an error more than 2^52 times smaller than the value
    carrying it.

    Nothing here reasons about step sizes, which is the point. A half-step
    argument has to know which side of a binade boundary it is on, because the
    grid just below a power of two is half the grid just above it, and getting
    that wrong declares an exact equality that is a whole step out.

    An input carrying *no* error is settled whatever else is true, including at
    an exact tie: the kernel's value is then this value, and a rounding is a
    function. Not a corner case. A sum of bf16 values accumulated in fp32 lands
    on a bf16 tie often enough to matter (about one element in six for the
    4-term TP reduce at the DeepSeek-V4.1 seam, falling as the term count rises
    and as the exponents spread), so without this a seam would hand those
    elements a whole step of error, and nothing below an RMSNorm, whose
    denominator every element shares, could be emulated at all.

    This is `Bounded.stored` generalized to a value that already carries error,
    and takes the same `round_to` rule from `reference`. `rounded` is the
    counterpart that charges the step instead; prefer this one wherever the
    reference can follow the kernel onto the grid, and `rounded` only where it
    cannot."""
    value = round_to(x.value)
    low = round_to(x.value - x.error)
    high = round_to(x.value + x.error)
    return Bounded(value, torch.maximum(value - low, high - value))


def emulated_rounding(x: Bounded, dtype: torch.dtype = torch.bfloat16) -> Bounded:
    """`x` rounded to `dtype` by `nearer`, for the common case of a storage
    format named by a torch dtype rather than by a rule."""
    return nearer(x, lambda value: R.rne_to(value, dtype))


def exp2(x: Bounded) -> Bounded:
    """`V_EXP_F32`, which is base 2: the kernels fold `LOG2E` into the
    argument rather than paying a second transcendental. 1 ulp, denormals
    flushed, as `transcendental_bound` documents."""
    value = torch.exp2(x.value)
    return elementwise(
        x,
        value,
        value * math.log(2.0),
        relative=TRANSCENDENTAL_RELATIVE,
        absolute=TRANSCENDENTAL_FLUSH,
    )


def add(x: Bounded, y: Bounded, *, relative: float = F32_ROUNDOFF) -> Bounded:
    """`x + y`. The errors add because they may point the same way; this is
    a bound, not an estimate."""
    value = x.value + y.value
    return Bounded(value, x.error + y.error + relative * value.abs())


def mul(x: Bounded, y: Bounded, *, relative: float = F32_ROUNDOFF) -> Bounded:
    """`x * y`, first order: `|y| dx + |x| dy`."""
    value = x.value * y.value
    error = y.value.abs() * x.error + x.value.abs() * y.error + relative * value.abs()
    return Bounded(value, error)


def dot(
    a: Bounded,
    b: Bounded,
    acc: Bounded | None = None,
    *,
    depth: int | None = None,
    block: int | None = None,
) -> Bounded:
    """`acc + a b^T`, for `a` `[..., M, K]` and `b` `[..., N, K]`.

    The operands' own errors go through the product's Jacobian, `|da| |b|^T
    + |a| |db|^T`, and the accumulation's rounding comes from
    `mfma_accumulation_bound`, which is where `depth` and `block` are
    explained. The second-order `|da| |db|^T` is dropped."""
    value = a.value @ b.value.transpose(-1, -2)
    propagated = a.error @ b.value.abs().transpose(-1, -2) + a.value.abs() @ (
        b.error.transpose(-1, -2)
    )
    if acc is None:
        acc = Bounded.exact(torch.zeros_like(value))
    value = value + acc.value
    propagated = propagated + acc.error
    generated = mfma_accumulation_bound(a.value, b.value, acc.value, block, depth=depth)
    return Bounded(value, propagated + generated)


def normalize(x: Bounded, dim: int = -1, *, depth: int | None = None) -> Bounded:
    """`x / sum(x)` over `dim`, for non-negative `x`: a softmax's second
    half, a Sinkhorn pass, a renormalized route.

    With `p = x / s` the Jacobian is `(delta_ij - p_i) / s`, so the error
    propagates as `((1 - p) e_i + p (sum(e) - e_i)) / s`, non-negative
    throughout because `0 <= p <= 1`. Composing `exp2` with this gives back
    the exact softmax Jacobian `p_i (delta_ij - p_j)` in `O(n)`."""
    assert (x.value >= 0).all(), (
        "normalize is for non-negative values; its Jacobian bound uses "
        "0 <= p <= 1, which a mixed-sign row breaks"
    )
    total = x.value.sum(dim, keepdim=True)
    assert (total > 0).all(), "normalize cannot divide an all-zero row"
    p = x.value / total
    propagated = (
        (1 - p) * x.error + p * (x.error.sum(dim, keepdim=True) - x.error)
    ) / total
    # The sum rounds `depth` times and the divide once, both relative to p.
    if depth is None:
        depth = x.value.shape[dim]
    generated = p.abs() * (depth + 1) * F32_ROUNDOFF
    return Bounded(p, propagated + generated)


def rms_norm(x: Bounded, eps: float, *, depth: int | None = None) -> Bounded:
    """`x * rsqrt(mean(x^2) + eps)` over the last dimension, without the
    learned weight: multiply that in with `mul` afterwards. `eps` sits next
    to a *mean*, so a kernel that adds it to a *sum* must divide by `n`
    first.

    With `m = mean(x^2) + eps` and `r = m^-0.5` the Jacobian is
    `delta_ij r - x_i x_j r^3 / n`. The diagonal keeps its sign rather than
    being split by the triangle inequality, which would overstate by
    `2 x_i^2 / (n m)`, a third of the bound at a typical element."""
    n = x.value.shape[-1]
    m = (x.value * x.value).mean(-1, keepdim=True) + eps
    r = m.rsqrt()
    value = x.value * r
    off_diagonal = x.value.abs() * r.pow(3) / n
    diagonal = (r - x.value * x.value * r.pow(3) / n).abs()
    weighted = x.value.abs() * x.error
    propagated = diagonal * x.error + off_diagonal * (
        weighted.sum(-1, keepdim=True) - weighted
    )
    # n products and n-1 adds and the eps, then rsqrt, then the multiply. A
    # relative error on m is halved on r, hence on the result.
    if depth is None:
        depth = n + 1
    generated = (
        value.abs()
        * (depth * F32_ROUNDOFF / 2 + TRANSCENDENTAL_RELATIVE + F32_ROUNDOFF)
        + x.value.abs() * TRANSCENDENTAL_FLUSH
    )
    return Bounded(value, propagated + generated)


def weighted_sum(
    values: Bounded,
    weights: Bounded,
    dim: int = -2,
    *,
    depth: int | None = None,
) -> Bounded:
    """`sum_i w_i v_i` over `dim`, which is how a token combines its
    experts and how flash decoding combines its chunks.

    The sum's order is part of what the kernel computes, so a caller whose
    float64 reference already summed in that order, rounding to the
    kernel's dtype at each step, passes the `depth` that is left, down to
    0."""
    terms = values.value * weights.value
    value = terms.sum(dim)
    propagated = (
        weights.value.abs() * values.error + values.value.abs() * weights.error
    ).sum(dim)
    # Each product rounds once, and summing them in a fixed order rounds
    # `depth` more, relative to the sum of the magnitudes. Counted on
    # `terms`, not `values`: the operands broadcast, so values shared across
    # `dim` still contribute as many terms as the weights have.
    if depth is None:
        depth = terms.shape[dim] - 1
    generated = (depth + 1) * F32_ROUNDOFF * terms.abs().sum(dim)
    return Bounded(value, propagated + generated)
