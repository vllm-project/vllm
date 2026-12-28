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

A model subclasses `DecodeNumerics`, names the package it covers, and
overrides the `spec` fixture. A decode that needs more than one GPU cannot
build its spec in the collecting process, so for those the subclass carries
the declarations and dispatches into its own workers, which walk the suite
with `check_all`; see `check_one` and `check_all` for that path.
"""

import importlib.util
import inspect
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import reference as R

# tests/models/common/specialized_decode/numerics.py -> the checkout root.
CHECKOUT_ROOT = Path(__file__).resolve().parents[4]


def package_roots() -> tuple[Path, ...]:
    """The directories a repo-relative `package` path may be rooted at.

    A checkout has `vllm/` beside `tests/`, so the root is this file's own
    ancestor. The ROCm CI image does not: `docker/Dockerfile.rocm` copies the
    tree with `--exclude=vllm` and puts the package under `/vllm-workspace/src`,
    so rooting at this file alone rejects every correct `package` the moment CI
    runs it. A wheel install moves it again. Both are the directory `vllm`
    imports from, which is the second root.

    `find_spec` rather than `import vllm`, so validating a declaration does not
    drag the package in at class-definition time.
    """
    roots = [CHECKOUT_ROOT]
    try:
        spec = importlib.util.find_spec("vllm")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin is not None:
        roots.append(Path(spec.origin).resolve().parents[1])
    return tuple(dict.fromkeys(roots))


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

    Raising it above 0.0 claims the router really does near-tie at that rate
    *and* that the kernel takes the other side, the one thing in this contract
    a reviewer takes on trust, so it is kept to one scalar. A row whose bounds
    overlap but whose experts match is reported and not charged: the excusal
    did no work there, and at the sweep's small widths one such row would
    otherwise be a fifth of a declared rate.

    This counts excusals *used*. `max_overlapping` counts how often one was
    offered, and both are needed."""

    max_overlapping: int
    """How many rows of one width may have the top-k boundary inside their
    declared score bound at all, asserted.

    The only thing constraining the score bound from above. Declare it far too
    wide and every row becomes undetermined, but a correct kernel still picks
    what the reference picks, so `max_undetermined` stays at zero and
    `admissible` only gets easier: the declaration would mean nothing and the
    suite would stay green.

    An absolute count a width rather than a fraction, which is not comparable
    across a sweep: one overlapping row is 20% at width 5 and 2% at width 48,
    so one declared fraction either passes vacuously at the wide end or cannot
    be met at the narrow one. Lowering it is always safe."""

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
def assert_finite(tensor: torch.Tensor, what: str, width: int) -> None:
    """A NaN is invisible to every comparison below: `nan > bound` is False,
    so a kernel that returns one would pass without a bound ever rejecting
    it. Checked explicitly rather than trusted."""
    bad = ~tensor.isfinite()
    assert not bad.any(), (
        f"width {width}: {what} has {int(bad.sum())} non-finite elements, "
        f"first at {bad.nonzero()[0].tolist()}. These cannot be bounded: "
        "every comparison against them is False, so they would pass."
    )


def assert_same_expression(
    replayed: torch.Tensor, closed_form: torch.Tensor, what: str
) -> None:
    """Hold a replayed fp32 expression to the float64 closed form of the same
    quantity, to a *generous* multiple of the roundoff the replay can carry.

    A replay is a transcription of kernel source, and a slip (a term in the
    wrong order, a product paired with the wrong mix) would otherwise reach the
    hardware as a confidently wrong declaration, with no bound wide enough to
    make the failure readable. Loose on purpose: it checks that the two are the
    same expression, not how closely they round.

    The tolerance is normwise, scaled by the largest element of the closed
    form, so it says nothing about a quantity whose every element is the small
    remainder of a cancellation: there the scale is set by a magnitude none of
    the elements have. Use it on a replay whose output is the size of its
    inputs, which is what the two call sites here are."""
    scale = closed_form.abs().amax().clamp(min=R.FLT_MIN)
    allowed = 64 * B.F32_ROUNDOFF * scale.item()
    apart = (replayed - closed_form).abs().amax().item()
    assert apart <= allowed, (
        f"{what} replayed from the kernel's source differs from the reference "
        f"closed form by {apart:.3e}, over the {allowed:.3e} that the replay's "
        "own rounding can account for: the two are not the same expression."
    )


def _assert_declares_width(
    suite: "DecodeNumerics", spec: DecodeSpec, width: int
) -> None:
    """The collected widths come from the class and the swept width comes from
    the spec, so the two have to be checked against each other. Here, the first
    point where both exist: a spec that merges to different widths than its
    class declares would otherwise be tested at widths it never sees in
    production, and silently not at the ones it does.

    The whole sweep, not only the width in hand. Membership alone is blind in
    one direction: a class declaring a subset of what the spec merges to passes
    at every id it collects, while the widths only the spec names are never run
    and nothing reports it. The class is what pytest parametrizes, so a width
    missing from the class is a width missing from CI.

    Compared only where the class declares a sweep at all: the base is
    instantiated bare by the harness's own self-tests, which hold a spec
    against `check_one` with no collected parametrization to agree with."""
    theirs = sweep_widths(spec.widths, spec.max_width)
    declared = getattr(type(suite), "widths", None)
    cap = getattr(type(suite), "max_width", None)
    if declared is not None and cap is not None:
        ours = sweep_widths(declared, cap)
        assert ours == theirs, (
            f"{type(suite).__name__} collects {ours} but the spec sweeps "
            f"{theirs}. The class's `widths` / `max_width` and the spec's have "
            f"drifted apart, so {sorted(set(theirs) - set(ours))} is merged to "
            "in production and never tested."
        )
    assert width in theirs, (
        f"width {width} was collected but the spec sweeps {theirs}. The "
        "class's `widths` / `max_width` and the spec's have drifted apart."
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
    """The T2 suite. Subclass it, declare `package` / `widths` / `max_width`,
    and override `spec`.

    Each width is built with `seed=width`: one draw per width, not a
    search. A bound that only holds for some inputs is a wrong bound, so
    what establishes these bounds bite is the mutation suite in
    `test_specialized_decode_numerics.py`, not a larger sample here.

    The sweep is collected rather than looped, so every width is its own test
    id. That is what lets a CI step name a single width, and what lets the
    widths of one decode be sharded across machines; a `for` loop inside the
    tests would put the whole sweep behind one id and one result."""

    package: ClassVar[str | None]
    """The source package this adapter covers, relative to the checkout root.

    `None` only for the harness's own synthetic self-test, which stands in for
    no package. Required rather than optional so that forgetting it is an
    error instead of an opt-out: it is what tells a static check which of the
    specialized decodes have an adapter and which are still uncovered."""

    widths: ClassVar[tuple[int, ...]]
    """The same widths the spec declares, visible at collection time.

    The spec cannot be built during collection (a multi-GPU decode has no
    device yet), so the sweep is declared on the class and checked against the
    spec once it exists, rather than being read off the spec."""

    max_width: ClassVar[int]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("package", "widths", "max_width"):
            if name not in vars(cls):
                raise TypeError(
                    f"{cls.__name__} must set `{name}`. A subclass that silently "
                    "inherited these would be collected under another decode's "
                    "widths and counted as covering another decode's package."
                )
        roots = package_roots()
        if cls.package is not None and not any(
            (root / cls.package).is_dir() for root in roots
        ):
            raise ValueError(
                f"{cls.__name__}.package is not a directory under any of "
                f"{[str(root) for root in roots]}: {cls.package}"
            )
        # Fails here rather than at the first parametrized test, where an empty
        # sweep reads as "collected nothing" instead of as a bad declaration.
        sweep_widths(cls.widths, cls.max_width)

    def pytest_generate_tests(self, metafunc: pytest.Metafunc) -> None:
        """One test id a width, from the class's own declarations."""
        if "width" in metafunc.fixturenames:
            cls = metafunc.cls
            metafunc.parametrize("width", sweep_widths(cls.widths, cls.max_width))

    @pytest.fixture
    def spec(self) -> DecodeSpec:
        raise NotImplementedError("override the `spec` fixture with a DecodeSpec")

    def check_one(self, name: str, spec: DecodeSpec, width: int) -> None:
        """Run one check of this suite, by name, against an already-built spec.

        The entry point for a decode that needs more than one GPU: `spec` holds
        a live kernel bound to a rank, so it can only be built inside a worker,
        past the point where a fixture could supply it. Such a subclass
        dispatches into its own workers and calls this from inside each. The
        suite holds no state, so this is the same code path the collected tests
        take, not a second one.

        `width` is ignored by a check that does not sweep, so a caller can walk
        the whole suite at a width without knowing which checks parametrize."""
        check = getattr(self, name)
        if "width" in inspect.signature(check).parameters:
            check(spec, width)
        else:
            check(spec)

    @classmethod
    def checks(cls) -> tuple[str, ...]:
        """Every check of this suite, named, in `dir`'s alphabetical order.

        Read off the class rather than written down, so a check added to the
        contract reaches a multi-GPU adapter without that adapter being edited.
        A written list stays green while running one fewer check than the suite
        has, with the static gate still reporting the package covered.

        The checks are independent, so the order only decides which failure a
        worker reports first. A subclass's own checks are included too, which
        is how a model-specific check joins the same walk."""
        return tuple(
            name
            for name in dir(cls)
            if name.startswith("test_") and callable(getattr(cls, name, None))
        )

    def check_all(self, spec: DecodeSpec, width: int) -> tuple[str, ...]:
        """Run every check of this suite against `spec` at `width`.

        What a multi-GPU adapter's worker calls. Returns the names it ran, so
        the caller can say in its own assertion how many it expected rather
        than trusting a walk that found none.

        A check that skips itself (one the spec does not have, a router it does
        not route through) is left out of that count and the walk continues.
        Outside collection a skip is an exception like any other, so letting it
        through would end the worker's whole suite at the first check that
        declines, and the ones after it in `dir`'s order would never run with
        nothing saying so."""
        names = self.checks()
        assert names, (
            f"{type(self).__name__} has no checks to run, so a worker calling "
            "this would pass having asserted nothing"
        )
        ran: list[str] = []
        for name in names:
            try:
                self.check_one(name, spec, width)
            except pytest.skip.Exception:
                continue
            ran.append(name)
        return tuple(ran)

    def test_the_decode_lands_within_its_declared_bound(
        self, spec: DecodeSpec, width: int
    ):
        """Every output element is within the error its own declared
        arithmetic can produce, at every width the kernel merges to.

        vLLM's path, where the spec supplies one, may only excuse an element
        on which it is itself further from the reference: it is a second
        implementation, so it can never fail the kernel. That excusal is
        capped by `max_excused` and reported either way."""
        _assert_declares_width(self, spec, width)
        failures: list[str] = []
        inputs = spec.build(width, seed=width)
        declared = spec.declare(inputs)
        result = spec.run(inputs).double()
        assert result.shape == declared.value.shape, (
            f"width {width}: the kernel returned {tuple(result.shape)} "
            f"where the declaration says {tuple(declared.value.shape)}. "
            "Every comparison below broadcasts, so a missing or extra "
            "dimension would be compared against without complaint."
        )
        assert_finite(result, "the kernel's output", width)
        assert_finite(declared.value, "the declared reference", width)
        assert_finite(declared.error, "the declared bound", width)
        gap = (result - declared.value).abs()
        over = gap > declared.error
        advisory = spec.vllm(inputs)
        excused = torch.zeros_like(over)
        if advisory is not None:
            excused = over & (gap <= (advisory.double() - declared.value).abs())
            over = over & ~excused
        excused_fraction = excused.double().mean().item()
        print(
            "\n"
            + _table(
                [
                    (
                        width,
                        f"{relative_error(result, declared.value):.3e}",
                        f"{cosine(result, declared.value):.6f}",
                        f"{(declared.error.norm() / declared.value.norm()).item():.3e}",
                        int(over.sum()),
                        f"{int(excused.sum())} ({excused_fraction:.3%})",
                    )
                ]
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
        assert not failures, "\n".join(failures)

    def test_the_declared_bound_can_tell_the_answer_from_a_wrong_one(
        self, spec: DecodeSpec, width: int
    ):
        """A bound wide enough to admit the all-zero output has decided
        nothing.

        This is the check a worst-case forward bound over a deep unemulated
        reduction fails: at K=5120 such a bound is 2.85 relative, where the
        all-zero output is 1. Asserted in norm, with no constant to tune:
        `||bound||` against `||reference||`."""
        _assert_declares_width(self, spec, width)
        declared = spec.declare(spec.build(width, seed=width))
        bound = declared.error.norm().item()
        magnitude = declared.value.norm().item()
        assert bound < magnitude, (
            f"width {width}: the declared bound ({bound:.3e}) admits the "
            f"all-zero output ({magnitude:.3e}), so it rejects nothing. "
            "Emulate the kernel's rounding into the reference, or declare "
            "the reduction depth the kernel actually has."
        )

    def test_the_routing_matches_the_reference_exactly(
        self, spec: DecodeSpec, width: int
    ):
        """Which experts ran is a discrete choice, so it is compared by
        equality, not by tolerance.

        A row is excused only where it picked different experts *and* its
        declared bounds leave the selected and unselected sets overlapping,
        charged against `max_undetermined`; rows that merely overlap go to
        `max_overlapping` instead (see both on `DecodeSpec` for why they are
        separate).

        The hard assertion is narrower than either: the set the kernel chose
        has to be reachable as the top-k within the declared bounds
        (`Routing.admissible`), not merely sit in a row with a tie somewhere."""
        _assert_declares_width(self, spec, width)
        inputs = spec.build(width, seed=width)
        routing = spec.route(inputs)
        if routing is None:
            pytest.skip("this decode has no router")
        undetermined = routing.undetermined()
        chosen = routing.chosen.sort(dim=-1).values
        differs = (chosen != routing.reference_choice()).any(dim=-1)
        excused = differs & undetermined
        fraction = excused.double().mean().item()
        overlapping = int(undetermined.sum())
        print(
            f"width {width}: {int(differs.sum())} of {undetermined.numel()} "
            f"rows picked differently, {int(excused.sum())} excused as a "
            f"near-tie ({fraction:.3%}); {overlapping} rows had "
            "overlapping bounds at all"
        )
        assert fraction <= spec.max_undetermined, (
            f"width {width}: {fraction:.3%} of rows picked different experts "
            "and were excused because the top-k boundary sat inside their "
            f"score bound, over the declared {spec.max_undetermined:.3%}. "
            "Either the router really does near-tie that often or the "
            "declaration overstates its scores."
        )
        # The one thing holding the score bound down. Without it a declaration
        # could widen without limit: the picks would still match, nothing would
        # be excused, and `admissible` below would only get easier to satisfy.
        assert overlapping <= spec.max_overlapping, (
            f"width {width}: {overlapping} of {undetermined.numel()} rows have "
            "the top-k boundary inside their declared score bound, over the "
            f"declared {spec.max_overlapping}. The bound offers an excusal on "
            "that many rows whether or not it was used, so it is too wide to "
            "pin the routing: emulate more of the router's rounding, or "
            "declare the reduction depth its GEMV actually has."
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
