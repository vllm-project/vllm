# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`DecodeNumerics`: the T2 contract a specialized decode is held to.

A specialized decode is one kernel standing in for a whole transformer
layer, so "is it right" cannot be answered by comparison: the thing it
replaces runs different arithmetic in a different order. What can be
answered is "is it within the error its own arithmetic can produce".

So a model supplies no tolerance. It supplies a **declaration**: one walk
of its decode through `bounds.Bounded`, naming each operation with its
reduction depth and storage format. Reference and bound come out of that
one expression, so they cannot disagree about what the kernel computes.
This file turns that into tests, identically for every model.

Two caveats on a green run. The declaration is checked in one direction
only: understating the arithmetic fails loudly, overstating it buys silent
slack, which is what
`test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` exists to
catch (see `bounds` for where the numbers are empirical). Routing is an
equality rather than a tolerance, because one flipped expert of a
top-6-of-384 moves a
DeepSeek-V4.1 token by about 0.17, roughly 200x any roundoff bound; rows
are excused only where the declared score bounds leave the choice
undetermined, and the excused count is itself asserted.

A model subclasses `DecodeNumerics` and overrides the `spec` fixture.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R


# ---------------------------------------------------------------- metrics
# Shared so that two models' numerics reports mean the same thing. Both take
# any dtype and compare in float64.
def relative_error(result: torch.Tensor, reference: torch.Tensor) -> float:
    """`||result - reference|| / ||reference||`, 2-norm over every element."""
    result, reference = result.double(), reference.double()
    return ((result - reference).norm() / reference.norm().clamp(min=R.FLT_MIN)).item()


def cosine(result: torch.Tensor, reference: torch.Tensor) -> float:
    """Cosine similarity of the flattened tensors: direction only, which
    separates a wrongly scaled result from a differently shaped one."""
    a, b = result.double().flatten(), reference.double().flatten()
    return (a @ b / (a.norm() * b.norm()).clamp(min=R.FLT_MIN)).item()


# ------------------------------------------------------------ width sweep
def sweep_widths(widths: Sequence[int], max_width: int) -> tuple[int, ...]:
    """The token counts a decode is tested at, derived from `widths` rather
    than written out by hand, which would drift as widths are added.

    A specialized decode merges its tokens into one of a fixed set of
    widths and pads the rest, so the interesting counts are the small ones,
    each declared width, and each width's neighbours, where an off-by-one
    in the padding shows up.

    `max_width` and the width below it are always swept, even when no
    declared width is near them. `supports(max_width)` being true is not
    the same claim as the numerics being right there, and a decode whose
    largest merge width is well below its largest supported width would
    otherwise never be compared at the top of its own range.
    `max_width + 1` stays out: it must be refused, not compared at, which
    `test_a_width_past_the_maximum_is_refused` covers."""
    assert widths, "a decode that declares no widths has nothing to sweep"
    assert min(widths) >= 1, (
        f"a width is a token count, so it is at least 1, got {min(widths)}. "
        "Without this the sweep can come back empty and every test that "
        "loops over it passes without comparing anything."
    )
    assert max_width >= max(widths), (
        f"max_width {max_width} is below the declared width {max(widths)}"
    )
    swept = {1, 2, 3, max_width - 1, max_width}
    for width in widths:
        swept.update((width - 1, width, width + 1))
    return tuple(sorted(w for w in swept if 1 <= w <= max_width))


# ---------------------------------------------------------------- routing
@dataclass(frozen=True, slots=True)
class Routing:
    """What a decode with a router reports: the experts its kernel chose,
    and the scores it chose them from, as a declared `Bounded`.

    The tie margin comes from `scores.error`, so it tightens and loosens
    with the arithmetic rather than sitting in a constant somebody
    picked."""

    chosen: torch.Tensor  # `[tokens, topk]`, the kernel's expert ids
    scores: B.Bounded  # `[tokens, experts]`, declared
    topk: int

    def __post_init__(self) -> None:
        assert self.chosen.shape[-1] == self.topk, (
            f"chose {self.chosen.shape[-1]} experts for a top-{self.topk}"
        )
        assert self.chosen.shape[0] == self.scores.value.shape[0], (
            "one row of chosen experts per row of scores"
        )
        assert self.topk < self.scores.value.shape[-1], (
            f"top-{self.topk} of {self.scores.value.shape[-1]} experts leaves "
            "no (k+1)-th score, so there is no tie margin to derive"
        )
        distinct = self.chosen.sort(dim=-1).values.diff(dim=-1) > 0
        assert distinct.all() or self.topk == 1, (
            "a row chose the same expert twice, which `admissible` would "
            "then score against one fewer competitor than the kernel ran"
        )

    def reference_choice(self) -> torch.Tensor:
        """The top-k of the declared scores, sorted by id so that a set is
        compared to a set: which expert ran is the contract, the order the
        kernel visits them in is not."""
        picked = self.scores.value.topk(self.topk, dim=-1).indices
        return picked.sort(dim=-1).values

    def undetermined(self) -> torch.Tensor:
        """`[tokens]`: rows where an expert outside the top-k could reach it
        within the declared bound, so either choice is consistent and a
        difference is not evidence of a bug.

        Compared as sets rather than as the adjacent k-th/(k+1)-th pair,
        which would call a row determined when an expert further down
        carries a bound wide enough to overtake a selected one. The two
        agree when the per-expert bounds are equal."""
        order = self.scores.value.argsort(dim=-1, descending=True)
        value = self.scores.value.gather(-1, order)
        error = self.scores.error.gather(-1, order)
        lowest_selected = (value - error)[..., : self.topk].min(dim=-1).values
        highest_unselected = (value + error)[..., self.topk :].max(dim=-1).values
        return lowest_selected <= highest_unselected

    def admissible(self) -> torch.Tensor:
        """`[tokens]`: rows where the experts the kernel chose could be the
        top-k within the declared bounds.

        This is what the routing test asserts, rather than excusing a whole
        row for being undetermined. A row is undetermined when *some* pair
        straddles the boundary, which says nothing about the pair the
        kernel actually picked: with exact scores `[10, 10, -10]` and
        top-1, experts 0 and 1 tie, and excusing the row would accept a
        kernel that routed to expert 2.

        The chosen set is admissible when every chosen expert can still
        reach every unchosen one, so no ordering inside the set is implied
        and a row with no slack admits only the reference choice."""
        picked = torch.zeros_like(self.scores.value, dtype=torch.bool)
        picked.scatter_(-1, self.chosen, True)
        upper = self.scores.value + self.scores.error
        lower = self.scores.value - self.scores.error
        weakest_chosen = upper.masked_fill(~picked, torch.inf).min(dim=-1).values
        strongest_unchosen = lower.masked_fill(picked, -torch.inf).max(dim=-1).values
        return weakest_chosen >= strongest_unchosen


# ------------------------------------------------------------------- spec
class DecodeSpec(Protocol):
    """What a model supplies to be held to `DecodeNumerics`.

    Everything here is about the model's own decode. Nothing here is a
    tolerance: the bound is derived, never tuned."""

    widths: tuple[int, ...]
    """The token counts the kernel merges to, its own `MERGE_WIDTHS`."""

    max_width: int
    """The largest token count it accepts, its own `supports` upper bound."""

    max_undetermined: float
    """The fraction of rows that may route differently *and* be excused as a
    near-tie, asserted.

    Raising it above 0.0 claims the router really does produce near-ties at
    that rate, which is the one thing in this contract a reviewer has to
    take on trust, so it is kept to one scalar. A near-tie whose experts
    match the reference is reported but not charged against the cap."""

    max_excused: float
    """The fraction of elements the vLLM path may excuse, asserted.

    Like `max_undetermined`, the excusal is allowed but counted rather than
    applied silently. At the 0.0 default a spec supplying `vllm()` gets the
    second opinion in the report and no leniency until it raises this."""

    def build(self, width: int, seed: int) -> Any:
        """Weights and activations for a decode of `width` tokens."""

    def declare(self, inputs: Any) -> B.Bounded:
        """The decode walked through `bounds`, yielding the float64 output
        and the bound on it from the same expression."""

    def run(self, inputs: Any) -> torch.Tensor:
        """The specialized kernel."""

    def supports(self, width: int) -> bool:
        """Whether the kernel accepts this token count at all."""

    def vllm(self, inputs: Any) -> torch.Tensor | None:
        """The ordinary vLLM path on the same inputs, or None.

        Advisory only. It is a second implementation with its own error, not
        a yardstick, so it may excuse a failure where it is the worse of the
        two and may never cause one."""

    def route(self, inputs: Any) -> Routing | None:
        """The routing decision, or None for a decode without a router."""


# --------------------------------------------------------------- the suite
def _assert_finite(tensor: torch.Tensor, what: str, width: int) -> None:
    """A NaN is invisible to every comparison below: `nan > bound` is False,
    so a kernel that returns one would pass without a bound ever rejecting
    it. Checked explicitly rather than trusted."""
    bad = ~tensor.isfinite()
    assert not bad.any(), (
        f"width {width}: {what} has {int(bad.sum())} non-finite elements, "
        f"first at {bad.nonzero()[0].tolist()}. These cannot be bounded: "
        "every comparison against them is False, so they would pass."
    )


def _table(rows: list[tuple]) -> str:
    header = ("width", "relative", "cosine", "bound/|ref|", "over", "excused")
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = [
        "  ".join(str(c).rjust(w) for c, w in zip(row, widths))
        for row in [header, *rows]
    ]
    return "\n".join(lines)


class DecodeNumerics:
    """The T2 suite. Subclass it and override `spec`.

    Each width is built with `seed=width`: one draw per width, not a
    search. A bound that only holds for some inputs is a wrong bound, so
    what establishes these bounds bite is the mutation suite in
    `test_specialized_decode_numerics.py`, not a larger sample here."""

    @pytest.fixture
    def spec(self) -> DecodeSpec:
        raise NotImplementedError("override the `spec` fixture with a DecodeSpec")

    def test_the_decode_lands_within_its_declared_bound(self, spec: DecodeSpec):
        """Every output element is within the error its own declared
        arithmetic can produce, at every width the kernel merges to.

        vLLM's path, where the spec supplies one, may only excuse an element
        on which it is itself further from the reference: it is a second
        implementation, so it can never fail the kernel. That excusal is
        capped by `max_excused` and reported either way."""
        rows: list[tuple] = []
        failures: list[str] = []
        for width in sweep_widths(spec.widths, spec.max_width):
            inputs = spec.build(width, seed=width)
            declared = spec.declare(inputs)
            result = spec.run(inputs).double()
            assert result.shape == declared.value.shape, (
                f"width {width}: the kernel returned {tuple(result.shape)} "
                f"where the declaration says {tuple(declared.value.shape)}. "
                "Every comparison below broadcasts, so a missing or extra "
                "dimension would be compared against without complaint."
            )
            _assert_finite(result, "the kernel's output", width)
            _assert_finite(declared.value, "the declared reference", width)
            _assert_finite(declared.error, "the declared bound", width)
            gap = (result - declared.value).abs()
            over = gap > declared.error
            advisory = spec.vllm(inputs)
            excused = torch.zeros_like(over)
            if advisory is not None:
                excused = over & (gap <= (advisory.double() - declared.value).abs())
                over = over & ~excused
            excused_fraction = excused.double().mean().item()
            rows.append(
                (
                    width,
                    f"{relative_error(result, declared.value):.3e}",
                    f"{cosine(result, declared.value):.6f}",
                    f"{(declared.error.norm() / declared.value.norm()).item():.3e}",
                    int(over.sum()),
                    f"{int(excused.sum())} ({excused_fraction:.3%})",
                )
            )
            if over.any():
                worst = (gap[over] / declared.error[over].clamp(min=R.FLT_MIN)).max()
                failures.append(
                    f"width {width}: {int(over.sum())} of {over.numel()} elements "
                    f"outside the declared bound, worst {worst.item():.2f}x it"
                )
            if excused_fraction > spec.max_excused:
                failures.append(
                    f"width {width}: {excused_fraction:.3%} of elements were "
                    f"excused because vLLM's own path is further off, over the "
                    f"declared {spec.max_excused:.3%}. The bound is too tight "
                    "for the kernel, or vLLM's path is the one that drifted."
                )
        print("\n" + _table(rows))
        assert not failures, "\n".join(failures)

    def test_the_declared_bound_can_tell_the_answer_from_a_wrong_one(
        self, spec: DecodeSpec
    ):
        """A bound wide enough to admit the all-zero output has decided
        nothing.

        This is the check a worst-case forward bound over a deep unemulated
        reduction fails: at K=5120 such a bound is 2.85 relative, where the
        all-zero output is 1. Asserted in norm, with no constant to tune:
        `||bound||` against `||reference||`."""
        for width in sweep_widths(spec.widths, spec.max_width):
            declared = spec.declare(spec.build(width, seed=width))
            bound = declared.error.norm().item()
            magnitude = declared.value.norm().item()
            assert bound < magnitude, (
                f"width {width}: the declared bound ({bound:.3e}) admits the "
                f"all-zero output ({magnitude:.3e}), so it rejects nothing. "
                "Emulate the kernel's rounding into the reference, or declare "
                "the reduction depth the kernel actually has."
            )

    def test_the_routing_matches_the_reference_exactly(self, spec: DecodeSpec):
        """Which experts ran is a discrete choice, so it is compared by
        equality, not by tolerance.

        What is asserted is that the set the kernel chose could be the
        top-k within the declared bounds, not that the row it sits in had
        some tie somewhere. The count of rows with any slack at all is
        reported and held to the spec's own `max_undetermined`."""
        for width in sweep_widths(spec.widths, spec.max_width):
            inputs = spec.build(width, seed=width)
            routing = spec.route(inputs)
            if routing is None:
                pytest.skip("this decode has no router")
            undetermined = routing.undetermined()
            fraction = undetermined.double().mean().item()
            print(
                f"width {width}: {int(undetermined.sum())} of "
                f"{undetermined.numel()} rows undetermined ({fraction:.3%})"
            )
            assert fraction <= spec.max_undetermined, (
                f"width {width}: {fraction:.3%} of rows have a top-k boundary "
                f"inside their score bound, over the declared "
                f"{spec.max_undetermined:.3%}. Either the scores are noisier "
                "than the spec claims or the declaration overstates them."
            )
            rejected = ~routing.admissible()
            assert not rejected.any(), (
                f"width {width}: {int(rejected.sum())} rows chose a set of "
                "experts that cannot be the top-k within the declared score "
                "bounds, so the difference is not roundoff. Reference picks "
                f"{routing.reference_choice()[rejected][:4].tolist()} where the "
                f"kernel picked {routing.chosen[rejected][:4].tolist()}. "
                f"Rows: {rejected.nonzero().flatten().tolist()[:8]}"
            )

    def test_a_width_past_the_maximum_is_refused(self, spec: DecodeSpec):
        """The kernel must say it cannot take more tokens than it merges to,
        rather than silently truncating to its largest width: a decode that
        drops tokens is wrong by a whole token, not by an ulp, and no bound
        in this file would see it."""
        assert spec.supports(spec.max_width), (
            f"the declared maximum {spec.max_width} is not supported"
        )
        assert not spec.supports(spec.max_width + 1), (
            f"{spec.max_width + 1} tokens is past the declared maximum "
            f"{spec.max_width} and must be refused, not merged"
        )
        assert not spec.supports(0), "zero tokens is not a decode"
