# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Holds `numerics.DecodeNumerics`, the `bounds` propagators and the `reference`
rounding rules they stand on to account.

A harness that decides whether other people's kernels are correct has to be
checked itself, and it cannot be checked against a real specialized decode:
that needs a GPU, and a passing GPU test would not say whether the harness
*rejects* anything. So this file defines a synthetic decode, in plain torch
on the CPU, shaped like the real ones (store, project, attend, normalize,
route, combine) and small enough to reason about, and then:

- runs the whole `DecodeNumerics` suite against it, which must pass;
- mutates the synthetic kernel one way at a time and asserts the suite
  fails, because a suite that cannot fail is not a test;
- checks the closed-form Jacobians in `bounds` against autograd, which is
  the thing they replace and the thing they could silently disagree with;
- reproduces the two numbers the design rests on: that a worst-case bound
  over a deep unemulated reduction admits the all-zero output, and that
  declaring a pinned reduction's real depth is worth 109x at K=5120;
- samples `bounds.nearer` against the grid points a kernel could actually
  reach, since an emulated rounding that claims to be exact and is not
  would be caught nowhere else: everything downstream of it compares
  against the reference it just moved.

No GPU, no FlyDSL, no device code.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from tests.models.common.specialized_decode import bounds as B
from tests.models.common.specialized_decode import numerics as N
from tests.models.common.specialized_decode import reference as R

# A decode small enough that every intermediate can be printed, and wide
# enough that each reduction is a reduction. Not a model: a shape.
HIDDEN = 16
KEYS = 24
EXPERTS = 4
TOPK = 2
WIDTHS = (2, 4, 6)
MAX_WIDTH = 8
# bf16 keeps 8 significand bits, so one rounding is at most 2^-8 relative.
BF16_ROUNDOFF = 2.0**-8


@dataclass(frozen=True, slots=True)
class _Weights:
    """bf16 as the kernel holds them, so both arms read the same bits."""

    x: torch.Tensor  # [width, HIDDEN] float32 activations, not yet stored
    wq: torch.Tensor  # [HIDDEN, HIDDEN]
    keys: torch.Tensor  # [KEYS, HIDDEN]
    values: torch.Tensor  # [KEYS, HIDDEN]
    gain: torch.Tensor  # [HIDDEN]
    router: torch.Tensor  # [EXPERTS, HIDDEN]
    experts: torch.Tensor  # [EXPERTS, HIDDEN, HIDDEN]


def _softmax2(x: torch.Tensor) -> torch.Tensor:
    """Base-2 softmax, which is what a kernel computes: the hardware has
    `V_EXP_F32` and no base-e exponential, so `LOG2E` is folded into the
    logits rather than paid for twice. `exp2(z)/sum(exp2(z))` is
    `softmax(z ln2)`, and it is a different function from `softmax(z)`."""
    return torch.softmax(x * math.log(2.0), dim=-1)


def _transposed(b: B.Bounded) -> B.Bounded:
    """Exact, so the error transposes with the value."""
    return B.Bounded(b.value.transpose(-1, -2), b.error.transpose(-1, -2))


def _gathered(b: B.Bounded, index: torch.Tensor) -> B.Bounded:
    """Selecting rows is exact: `index` is `[tokens, topk]` into `[tokens,
    experts, hidden]`."""
    index = index[..., None].expand(-1, -1, b.value.shape[-1])
    return B.Bounded(b.value.gather(1, index), b.error.gather(1, index))


@dataclass(frozen=True, slots=True)
class SyntheticDecode:
    """A `numerics.DecodeSpec` whose kernel is written here, so the suite
    can be shown to reject a wrong one.

    `mutation` names a way to break the kernel; `declared_depth` set False
    declares the reduction as an unpinned chain, which is what makes a
    worst-case bound vacuous."""

    mutation: str | None = None
    declared_depth: bool = True
    widths: tuple[int, ...] = WIDTHS
    max_width: int = MAX_WIDTH
    max_undetermined: float = 0.0
    max_overlapping: int = 0
    max_excused: float = 0.0

    def build(self, width: int, seed: int) -> _Weights:
        generator = torch.Generator().manual_seed(seed)

        def normal(*shape: int, scale: float = 1.0) -> torch.Tensor:
            raw = torch.randn(*shape, generator=generator, dtype=torch.float32)
            return R.bf16_rne((raw * scale).double()).float()

        return _Weights(
            # Not pre-rounded: the kernel stores it, and the reference
            # emulates that store, which is what makes it cost nothing.
            x=torch.randn(width, HIDDEN, generator=generator, dtype=torch.float32),
            wq=normal(HIDDEN, HIDDEN, scale=HIDDEN**-0.5),
            keys=normal(KEYS, HIDDEN, scale=HIDDEN**-0.5),
            values=normal(KEYS, HIDDEN),
            gain=normal(HIDDEN),
            router=normal(EXPERTS, HIDDEN, scale=HIDDEN**-0.5),
            experts=normal(EXPERTS, HIDDEN, HIDDEN, scale=HIDDEN**-0.5),
        )

    def supports(self, width: int) -> bool:
        return 1 <= width <= self.max_width

    def vllm(self, inputs: _Weights) -> torch.Tensor | None:
        return None

    # ------------------------------------------------------------ declared
    def _depth(self, reduction: int) -> int | None:
        """The rounding steps the kernel's reduction really takes.

        A pinned tree of `n` terms has a `log2(n)` chain, not `n`. Passing
        None instead declares the worst case, which
        `test_declaring_an_unpinned_chain_loosens_the_bound` prices."""
        if not self.declared_depth:
            return None
        return math.ceil(math.log2(reduction)) + 1

    def _attend(self, x: B.Bounded, inputs: _Weights) -> B.Bounded:
        query = B.dot(x, B.Bounded.exact(inputs.wq), depth=self._depth(HIDDEN))
        logits = B.dot(query, B.Bounded.exact(inputs.keys), depth=self._depth(HIDDEN))
        # Softmax shifts by the row max. The shift cancels exactly in the
        # ratio, so it carries no error of its own; the subtraction rounds.
        shifted = B.Bounded(
            logits.value - logits.value.amax(-1, keepdim=True), logits.error
        )
        weights = B.normalize(B.exp2(B.rounded(shifted)), depth=self._depth(KEYS))
        return B.dot(
            weights,
            _transposed(B.Bounded.exact(inputs.values)),
            depth=self._depth(KEYS),
        )

    def _route(self, hidden: B.Bounded, inputs: _Weights) -> B.Bounded:
        return B.dot(hidden, B.Bounded.exact(inputs.router), depth=self._depth(HIDDEN))

    def _combine(
        self, hidden: B.Bounded, inputs: _Weights, chosen: torch.Tensor
    ) -> B.Bounded:
        scores = self._route(hidden, inputs)
        picked = B.Bounded(
            scores.value.gather(-1, chosen), scores.error.gather(-1, chosen)
        )
        shifted = B.Bounded(
            picked.value - picked.value.amax(-1, keepdim=True), picked.error
        )
        gate = B.normalize(B.exp2(B.rounded(shifted)), depth=self._depth(TOPK))
        flat = B.Bounded.exact(inputs.experts.reshape(EXPERTS * HIDDEN, HIDDEN))
        dense = B.dot(hidden, flat, depth=self._depth(HIDDEN))
        dense = B.Bounded(
            dense.value.unflatten(-1, (EXPERTS, HIDDEN)),
            dense.error.unflatten(-1, (EXPERTS, HIDDEN)),
        )
        return B.weighted_sum(
            _gathered(dense, chosen),
            B.Bounded(gate.value[..., None], gate.error[..., None]),
            depth=self._depth(TOPK),
        )

    def declare(self, inputs: _Weights) -> B.Bounded:
        # The kernel receives `x` already rounded, so the reference holds
        # the rounded value and the store contributes nothing.
        x = B.Bounded.stored(inputs.x, R.bf16_rne)
        attended = self._attend(x, inputs)
        # The kernel spills the attention output to bf16. That one is
        # *bounded*, not emulated: rounding a value that already carries
        # error can land on the other side of a tie, so emulating it in the
        # reference would understate by a whole bf16 ulp on those elements.
        attended = B.rounded(attended, relative=BF16_ROUNDOFF)
        normed = B.rms_norm(attended, eps=1e-6, depth=self._depth(HIDDEN))
        hidden = B.mul(normed, B.Bounded.exact(inputs.gain))
        chosen = self._route(hidden, inputs).value.topk(TOPK, dim=-1).indices
        return self._combine(hidden, inputs, chosen)

    # -------------------------------------------------------- the "kernel"
    def _hidden(self, inputs: _Weights) -> torch.Tensor:
        """Everything the kernel does before the router, mutations included.

        `run` and `run_scores` both go through here so they cannot disagree
        about what the kernel computed: a mutation honoured by only one of
        them would be invisible to the other's test."""
        x = R.bf16_rne(inputs.x.double()).float()
        wq = inputs.wq.T if self.mutation == "transposed_weight" else inputs.wq
        attended = _softmax2(x @ wq.T @ inputs.keys.T) @ inputs.values
        attended = R.bf16_rne(attended.double()).float()
        if self.mutation == "unnormalized":
            normed = attended
        else:
            rstd = (attended.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            normed = attended * rstd
        return normed * inputs.gain

    def run(self, inputs: _Weights) -> torch.Tensor:
        assert self.supports(inputs.x.shape[0]), "unsupported width"
        hidden = self._hidden(inputs)
        scores = hidden @ inputs.router.T
        if self.mutation == "lowest_experts":
            chosen = scores.topk(TOPK, dim=-1, largest=False).indices
        else:
            chosen = scores.topk(TOPK, dim=-1).indices
        gate = _softmax2(scores.gather(-1, chosen))
        if self.mutation == "dropped_expert":
            gate = gate * torch.tensor([1.0] + [0.0] * (TOPK - 1))
        dense = torch.einsum("td,eod->teo", hidden, inputs.experts)
        picked = dense.gather(1, chosen[..., None].expand(-1, -1, HIDDEN))
        out = (picked * gate[..., None]).sum(1)
        if self.mutation == "flipped_sign":
            out = -out
        if self.mutation == "truncated_width":
            out[-1] = out[0]
        if self.mutation == "wrong_at_max_width" and inputs.x.shape[0] == MAX_WIDTH:
            out = out * 2.0
        return out

    def route(self, inputs: _Weights) -> N.Routing | None:
        x = B.Bounded.stored(inputs.x, R.bf16_rne)
        attended = B.rounded(self._attend(x, inputs), relative=BF16_ROUNDOFF)
        normed = B.rms_norm(attended, eps=1e-6, depth=self._depth(HIDDEN))
        hidden = B.mul(normed, B.Bounded.exact(inputs.gain))
        kernel = self.run_scores(inputs)
        chosen = kernel.topk(TOPK, dim=-1, largest=self.mutation != "lowest_experts")
        return N.Routing(
            chosen=chosen.indices,
            scores=self._route(hidden, inputs),
            topk=TOPK,
        )

    def run_scores(self, inputs: _Weights) -> torch.Tensor:
        """The kernel's router scores, which is what it takes its top-k from."""
        return self._hidden(inputs) @ inputs.router.T


# ------------------------------------------------------- the suite itself
class TestSyntheticDecode(N.DecodeNumerics):
    """`DecodeNumerics` against a kernel that is right, which must pass."""

    # This decode is written in this file to exercise the suite, so it stands
    # in for no package in `vllm/`. Spelled out rather than left unset: the
    # suite requires the declaration so that a real adapter cannot forget it.
    package = None
    widths = WIDTHS
    max_width = MAX_WIDTH

    @pytest.fixture
    def spec(self) -> SyntheticDecode:
        return SyntheticDecode()


# ------------------------------------------------------------- rejections
def _rejects(spec: N.DecodeSpec, check: str, match: str, width: int | None = None):
    """Assert `check` rejects `spec`, at `width` or at the first swept width
    that does.

    Calls the suite directly on a bare `DecodeNumerics`, which is the same
    entry point a multi-GPU adapter uses from inside its workers: the suite
    holds no state, so a mutation rejected here is rejected there."""
    widths = (
        (width,) if width is not None else N.sweep_widths(spec.widths, spec.max_width)
    )
    with pytest.raises(AssertionError, match=match):
        for one in widths:
            N.DecodeNumerics().check_one(check, spec, one)


# One mutation at a time, each a way a real specialized decode has been
# wrong, each asserted to be caught by the named test rather than by any
# test. A suite that catches a sign flip but not a dropped expert is not
# covering what it claims to.
@pytest.mark.parametrize(
    "mutation",
    [
        "flipped_sign",
        "transposed_weight",
        "unnormalized",
        "dropped_expert",
        "truncated_width",
    ],
)
def test_a_mutated_kernel_is_outside_its_declared_bound(mutation: str):
    spec = SyntheticDecode(mutation=mutation)
    _rejects(
        spec,
        "test_the_decode_lands_within_its_declared_bound",
        "outside the declared bound",
    )


def test_a_flipped_route_is_caught_by_equality_not_absorbed_by_a_tolerance():
    """The routing test must be what rejects a wrong expert. If only the
    bound caught it, a model with a wider bound would stop catching it."""
    spec = SyntheticDecode(mutation="lowest_experts")
    _rejects(
        spec,
        "test_the_routing_matches_the_reference_exactly",
        "cannot be the top-k",
    )


def test_a_mutation_before_the_router_is_caught_by_the_routing_test():
    """`transposed_weight` corrupts the hidden state the router scores, so
    the routing test must see it too, not only the bound test.

    This is what stops the kernel's scores from being computed by a second
    code path that quietly stays correct while `run` is broken."""
    spec = SyntheticDecode(mutation="transposed_weight")
    _rejects(
        spec,
        "test_the_routing_matches_the_reference_exactly",
        "cannot be the top-k",
    )


def test_a_non_finite_output_is_rejected_rather_than_passing_every_comparison():
    """`nan > bound` is False, so an all-NaN kernel satisfies every
    comparison in the suite. It has to be rejected by name."""

    @dataclass(frozen=True)
    class NotANumber(SyntheticDecode):
        def run(self, inputs: _Weights) -> torch.Tensor:
            out = super().run(inputs).clone()
            out[0, 0] = float("nan")
            return out

    _rejects(
        NotANumber(), "test_the_decode_lands_within_its_declared_bound", "non-finite"
    )


def test_a_kernel_that_returns_the_wrong_shape_is_rejected():
    """An extra leading dimension broadcasts against the reference, so every
    comparison in the suite still runs and still passes. The shape has to be
    asserted before any of them."""

    @dataclass(frozen=True)
    class Reshaped(SyntheticDecode):
        def run(self, inputs: _Weights) -> torch.Tensor:
            return super().run(inputs)[None]

    _rejects(
        Reshaped(),
        "test_the_decode_lands_within_its_declared_bound",
        "where the declaration says",
    )


def test_an_excusal_by_the_vllm_path_is_counted_against_the_declared_cap():
    """A spec may let vLLM excuse an element where vLLM is itself further
    off, but not silently and not without limit: the default cap is 0.0, so
    the first excusal is a failure until the spec declares one."""

    @dataclass(frozen=True)
    class Generous(SyntheticDecode):
        def vllm(self, inputs: _Weights) -> torch.Tensor:
            # Three times the wrong sign, so vLLM is further from the
            # reference than the flipped kernel is and excuses every element.
            return SyntheticDecode().run(inputs) * -3.0

    spec = Generous(mutation="flipped_sign")
    _rejects(spec, "test_the_decode_lands_within_its_declared_bound", "were excused")


def test_an_adapter_that_does_not_name_its_package_is_refused_at_import():
    """`package` is what tells a static check which specialized decodes have
    an adapter, so an adapter that omits it would read as covering nothing
    while still passing. Inheriting one silently is the same problem, so the
    declaration has to be on the subclass itself."""
    for missing in ("package", "widths", "max_width"):
        body = {"package": None, "widths": WIDTHS, "max_width": MAX_WIDTH}
        del body[missing]
        with pytest.raises(TypeError, match=f"must set `{missing}`"):
            type("Incomplete", (N.DecodeNumerics,), body)


def test_an_adapter_naming_a_package_that_does_not_exist_is_refused_at_import():
    """A typo or a renamed package would otherwise leave the adapter
    collected, passing, and attached to nothing."""
    with pytest.raises(ValueError, match="not a directory"):
        type(
            "Misnamed",
            (N.DecodeNumerics,),
            {
                "package": "vllm/models/not_a_real_model/amd/mono",
                "widths": WIDTHS,
                "max_width": MAX_WIDTH,
            },
        )


def test_a_real_package_is_accepted_from_the_layout_ci_actually_runs():
    """The `package` check has to pass where CI runs it, not only in a
    checkout.

    `docker/Dockerfile.rocm` copies the tree with `--exclude=vllm` and puts the
    package under `/vllm-workspace/src`, so `/vllm-workspace/vllm` does not
    exist and rooting the check at this file alone would reject every correct
    `package` the moment CI imports one. Hence two roots, the checkout and the
    directory `vllm` imports from: both have to be real, and one of them has to
    contain a package that exists."""
    roots = N.package_roots()
    assert roots, "no root at all would make the check vacuous"
    assert N.CHECKOUT_ROOT in roots

    import vllm

    installed = Path(vllm.__file__).resolve().parents[1]
    assert installed in roots, (
        f"the directory vllm imports from ({installed}) has to be a root, or "
        "an adapter is refused wherever vllm is not beside tests/"
    )

    # An arbitrary real package, declared the way an adapter declares it. Held
    # against the installed root specifically, because in the CI image that is
    # the only one of the two that resolves.
    real = "vllm/models/deepseek_v41/amd/mono"
    assert (installed / real).is_dir(), (
        f"{real} is not under {installed}, so an adapter naming it would be "
        "refused wherever the checkout root is not also the import root"
    )
    type(
        "Placed",
        (N.DecodeNumerics,),
        {"package": real, "widths": WIDTHS, "max_width": MAX_WIDTH},
    )


def test_the_suite_runs_every_check_it_has_rather_than_a_written_list():
    """A multi-GPU adapter reaches the suite through `check_all`, not through
    collection, so what it runs has to be read off the class.

    A written list of check names is the failure this prevents: it stays green
    while running one fewer check than the suite has, and the static gate goes
    on reporting the package covered."""
    declared = set(N.DecodeNumerics.checks())
    expected = {
        name
        for name in vars(N.DecodeNumerics)
        if name.startswith("test_") and callable(vars(N.DecodeNumerics)[name])
    }
    assert declared == expected, "every check of the contract, and only those"
    assert len(declared) >= 4, "the contract has not shrunk silently"

    ran: list[str] = []

    class Recording(N.DecodeNumerics):
        package = None
        widths = WIDTHS
        max_width = MAX_WIDTH

        def check_one(self, name, spec, width):
            ran.append(name)

    assert Recording().check_all(SyntheticDecode(), WIDTHS[0]) == tuple(ran)
    assert set(ran) == declared, "check_all walks the whole suite"

    # A subclass that adds a check of its own gets it run too, which is how a
    # model-specific check reaches the same walk.
    class Extended(Recording):
        package = None
        widths = WIDTHS
        max_width = MAX_WIDTH

        def test_something_only_this_decode_has(self, spec, width):
            pass

    assert "test_something_only_this_decode_has" in Extended.checks()


def test_a_check_that_skips_itself_does_not_end_the_walk():
    """Outside collection a skip is an exception, so a check the spec does not
    have (a decode with no router) would otherwise end the worker's suite where
    it stands, and every check after it in `dir`'s order would go unrun with
    nothing saying so. The skipped one is left out of the count, so a caller
    asserting on how many ran still notices."""
    ran: list[str] = []

    class Skipping(N.DecodeNumerics):
        package = None
        widths = WIDTHS
        max_width = MAX_WIDTH

        def check_one(self, name, spec, width):
            if name.endswith("_exactly"):
                pytest.skip("this decode has no router")
            ran.append(name)

    walked = Skipping().check_all(SyntheticDecode(), WIDTHS[0])
    assert walked == tuple(ran), "only the checks that ran are counted"
    assert len(walked) == len(N.DecodeNumerics.checks()) - 1
    assert not any(name.endswith("_exactly") for name in walked)


def test_an_adapter_whose_declared_widths_are_empty_is_refused_at_import():
    """An empty sweep collects nothing, which reads as "this decode has no
    tests to run" rather than as a bad declaration."""
    with pytest.raises(AssertionError, match="declares no widths"):
        type(
            "Widthless",
            (N.DecodeNumerics,),
            {"package": None, "widths": (), "max_width": MAX_WIDTH},
        )


def test_a_spec_that_sweeps_other_widths_than_its_class_declares_is_rejected():
    """The collected widths come from the class and the swept widths from the
    spec, so the two can drift. If they do, the decode is tested at widths it
    never merges to and silently not at the ones it does."""

    @dataclass(frozen=True)
    class Elsewhere(SyntheticDecode):
        widths: tuple[int, ...] = (MAX_WIDTH,)

    spec = Elsewhere()
    # Derived rather than written out: the two sweeps overlap on the small
    # widths every decode is tested at, so a hardcoded width could drift into
    # the overlap and leave this passing without comparing anything.
    drifted = set(N.sweep_widths(WIDTHS, MAX_WIDTH)) - set(
        N.sweep_widths(spec.widths, spec.max_width)
    )
    assert drifted, "the two declarations have to disagree somewhere to test this"
    with pytest.raises(AssertionError, match="have drifted apart"):
        N.DecodeNumerics().check_one(
            "test_the_decode_lands_within_its_declared_bound", spec, min(drifted)
        )


def test_a_class_that_collects_fewer_widths_than_the_spec_sweeps_is_rejected():
    """The drift membership alone cannot see: every width the class collects is
    one the spec sweeps, so each id passes, while the widths only the spec names
    are never run. The class is what pytest parametrizes, so those are widths
    the kernel merges to in production with nothing asserted about them."""

    class Narrow(N.DecodeNumerics):
        package = None
        widths = (WIDTHS[0],)
        max_width = MAX_WIDTH

    spec = SyntheticDecode()  # WIDTHS, a strict superset of the class's
    collected = set(N.sweep_widths(Narrow.widths, Narrow.max_width))
    swept = set(N.sweep_widths(spec.widths, spec.max_width))
    assert collected < swept, "the class's sweep has to be the strict subset"
    # Every collected width passes the membership check, which is the point.
    for width in sorted(collected):
        with pytest.raises(AssertionError, match="have drifted apart"):
            Narrow().check_one(
                "test_the_decode_lands_within_its_declared_bound", spec, width
            )


def test_a_kernel_that_accepts_too_many_tokens_is_rejected():
    @dataclass(frozen=True)
    class Greedy(SyntheticDecode):
        def supports(self, width: int) -> bool:
            return width >= 1

    # The only check that does not sweep: it is about the width ceiling
    # itself, so it takes no width.
    with pytest.raises(AssertionError, match="must be refused"):
        N.DecodeNumerics().test_a_width_past_the_maximum_is_refused(Greedy())


def _seated(routing: N.Routing, bump: float) -> N.Routing:
    """`routing` with the (k+1)-th score lifted onto the k-th, plus `bump`.

    Above zero the reference prefers the (k+1)-th and the two disagree, with
    the whole disagreement inside the declared bound; below zero the k-th
    survives by less than its bound, so the picks still match and the row is
    undetermined without the excusal having to do anything."""
    scores = routing.scores
    tied = scores.value.clone()
    order = tied.argsort(dim=-1, descending=True)
    tied.scatter_(
        -1,
        order[:, TOPK : TOPK + 1],
        tied.gather(-1, order[:, TOPK - 1 : TOPK]) + bump,
    )
    return N.Routing(routing.chosen, B.Bounded(tied, scores.error), TOPK)


def test_an_undetermined_route_is_counted_rather_than_quietly_dropped():
    """A row that picked differently and whose top-k boundary sits inside its
    score bound is excused, and a spec that does not declare any such rows
    fails rather than excusing them silently."""
    spec = SyntheticDecode()
    inputs = spec.build(WIDTHS[0], seed=WIDTHS[0])
    routing = spec.route(inputs)
    assert not routing.undetermined().any(), (
        "well separated scores must leave nothing undetermined, or the "
        "excusing mechanism is doing work it should not"
    )

    assert _seated(routing, 0.0).undetermined().all(), (
        "an exact tie must be undetermined"
    )
    # Far enough past the tie for the reference to prefer the other expert,
    # far short of the bound that separates them.
    overtaken = _seated(routing, routing.scores.error.amin().item() / 2)
    assert overtaken.undetermined().all()

    @dataclass(frozen=True)
    class Tied(SyntheticDecode):
        def route(self, inputs: _Weights) -> N.Routing:
            return overtaken

    # `overtaken` was built at this width, so the check runs at it rather than
    # at whichever swept width happens to fail first.
    _rejects(
        Tied(),
        "test_the_routing_matches_the_reference_exactly",
        "over the declared",
        width=WIDTHS[0],
    )


def test_a_near_tie_the_kernel_got_right_is_reported_and_not_charged():
    """`max_undetermined` caps how often the excusal is *used*, not how often
    it is available.

    A row whose score bounds overlap but whose experts match the reference
    costs the comparison nothing, and charging it would turn the cap into a
    statement about the width of the bound. At the sweep's small widths that is
    not a rate a spec can honestly declare: one such row at a width of five is
    a fifth of the sample, so every adapter would have to raise
    `max_undetermined` to 0.2 to survive a seed that produced one."""
    spec = SyntheticDecode()
    inputs = spec.build(WIDTHS[0], seed=WIDTHS[0])
    routing = spec.route(inputs)
    seated = _seated(routing, -routing.scores.error.amin().item() / 2)
    assert seated.undetermined().all()
    chosen = seated.chosen.sort(dim=-1).values
    assert (chosen == seated.reference_choice()).all(), (
        "a boundary this side of the tie leaves the kernel's own picks "
        "standing, which is the case this test is about"
    )

    @dataclass(frozen=True)
    class Tied(SyntheticDecode):
        # Every row of this construction overlaps, so the overlap is declared
        # rather than charged to the cap that counts excusals. That is what the
        # two caps separate: this one says the bound is wide, the other says
        # the excusal was used, and only the second is at 0.0 here.
        max_overlapping: int = WIDTHS[0]

        def route(self, inputs: _Weights) -> N.Routing:
            return seated

    # Passes at `max_undetermined` of 0.0, where charging the row would not.
    N.DecodeNumerics().test_the_routing_matches_the_reference_exactly(Tied(), WIDTHS[0])


def test_a_score_bound_wide_enough_to_excuse_everything_is_rejected():
    """The cap that holds the score bound down from above.

    `max_undetermined` cannot do it: widen the declared scores without limit
    and a correct kernel still picks what the reference picks, so nothing is
    excused and that cap stays satisfied at 0.0. `admissible` cannot either,
    because a wider bound only admits more. So a declaration could claim scores
    it has no right to and stay green on everything else in the suite."""
    spec = SyntheticDecode()
    inputs = spec.build(WIDTHS[0], seed=WIDTHS[0])
    routing = spec.route(inputs)
    assert not routing.undetermined().any(), "the honest bound overlaps nowhere"

    # Nothing about the kernel changes. Only the declared error widens, past
    # the gap between the k-th and (k+1)-th scores.
    gap = routing.scores.value.sort(dim=-1, descending=True).values
    slack = (gap[:, TOPK - 1] - gap[:, TOPK]).max().item()
    inflated = N.Routing(
        routing.chosen,
        B.Bounded(routing.scores.value, torch.full_like(routing.scores.value, slack)),
        TOPK,
    )
    assert inflated.undetermined().all(), "a bound this wide reaches every expert"
    chosen = inflated.chosen.sort(dim=-1).values
    assert (chosen == inflated.reference_choice()).all(), (
        "the picks are unchanged, which is why the excusal cap cannot see this"
    )
    assert inflated.admissible().all(), "and a wider bound only admits more"

    @dataclass(frozen=True)
    class Overwide(SyntheticDecode):
        def route(self, inputs: _Weights) -> N.Routing:
            return inflated

    _rejects(
        Overwide(),
        "test_the_routing_matches_the_reference_exactly",
        "too wide to pin the routing",
        width=WIDTHS[0],
    )


def test_a_wider_bound_further_down_the_order_leaves_the_route_undetermined():
    """`undetermined` compares the selected set against the unselected set,
    not the k-th score against the (k+1)-th.

    Here the top-1 is separated from the runner-up by far more than either
    bound, so an adjacent-pair test would call the row determined. The third
    expert is lower but carries a bound wide enough to reach the top, so the
    choice really is undetermined and a kernel picking it is not wrong."""
    value = torch.tensor([[1.0, 0.999, 0.998]]).double()
    error = torch.tensor([[1e-6, 1e-6, 3e-3]]).double()
    routing = N.Routing(
        chosen=torch.tensor([[0]]), scores=B.Bounded(value, error), topk=1
    )
    assert routing.undetermined().all()

    # Equal bounds collapse the set comparison back to the adjacent pair.
    flat = N.Routing(
        chosen=torch.tensor([[0]]),
        scores=B.Bounded(value, torch.full_like(value, 1e-6)),
        topk=1,
    )
    assert not flat.undetermined().any()


def test_a_tie_between_two_experts_does_not_excuse_a_third():
    """A row is undetermined when *some* pair straddles the top-k boundary,
    which says nothing about the pair the kernel actually picked.

    Excusing the whole row was the hole: with exact scores `[10, 10, -10]`
    and top-1, experts 0 and 1 tie, so the row is undetermined, and a kernel
    routing to expert 2 used to be accepted."""
    value = torch.tensor([[10.0, 10.0, -10.0]]).double()
    scores = B.Bounded(value, torch.full_like(value, 1e-6))

    tied = N.Routing(chosen=torch.tensor([[0]]), scores=scores, topk=1)
    assert tied.undetermined().all(), "experts 0 and 1 are within their bounds"
    assert tied.admissible().all(), "either tied expert is a legitimate choice"

    other = N.Routing(chosen=torch.tensor([[1]]), scores=scores, topk=1)
    assert other.admissible().all(), "and so is the other one"

    wrong = N.Routing(chosen=torch.tensor([[2]]), scores=scores, topk=1)
    assert wrong.undetermined().all(), "the row is undetermined either way"
    assert not wrong.admissible().any(), (
        "expert 2 is 20 below the tie and cannot reach the top-1"
    )


def test_the_sweep_reaches_the_largest_supported_width():
    """`supports(max_width)` being true is not the same claim as the
    numerics being right there.

    A decode whose largest merge width is below its largest supported width
    would otherwise never be compared at the top of its own range, so a
    kernel wrong only there would pass."""
    swept = N.sweep_widths(WIDTHS, MAX_WIDTH)
    assert MAX_WIDTH in swept, "the largest supported width is compared at"
    assert MAX_WIDTH - 1 in swept, "and so is its lower neighbour"
    assert MAX_WIDTH + 1 not in swept, "but one past it is refused, not compared"

    # The gap between the largest declared width and max_width is covered.
    assert N.sweep_widths((1, 2), 5) == (1, 2, 3, 4, 5)


def test_a_kernel_wrong_only_at_the_largest_supported_width_is_caught():
    """The end-to-end form of the same point: the synthetic decode merges to
    6 but supports 8, and a mutation that fires only at 8 has to fail."""
    spec = SyntheticDecode(mutation="wrong_at_max_width")
    assert MAX_WIDTH not in spec.widths, "the mutation fires at an undeclared width"
    _rejects(
        spec,
        "test_the_decode_lands_within_its_declared_bound",
        "outside the declared bound",
        width=MAX_WIDTH,
    )


def test_routing_to_every_expert_is_refused_rather_than_indexing_off_the_end():
    """`undetermined` needs a (k+1)-th score to measure the tie margin
    against. With top-k over every expert there is none, and the raw
    IndexError says nothing about why."""
    scores = B.Bounded.exact(torch.randn(WIDTHS[0], EXPERTS).double())
    chosen = torch.zeros(WIDTHS[0], EXPERTS, dtype=torch.long)
    with pytest.raises(AssertionError, match="no .* tie margin"):
        N.Routing(chosen=chosen, scores=scores, topk=EXPERTS)


# ------------------------------------------------- the design's two numbers
def test_bounding_an_unemulated_quantization_at_depth_admits_the_zero_answer():
    """The number that rules out a pure worst-case forward bound.

    MXFP8 e4m3 keeps 4 significand bits inside a block, so quantizing an
    activation is 2^-4 relative. Carried through a K=5120 GEMV as a *bound*
    that is `2^-4 * 0.6366 * K / sqrt(K)`, around 2.8, where the all-zero
    answer is 1: the bound rejects nothing, and it overstates what the error
    actually does by `0.6366 sqrt(3) sqrt(K)`, about 79 at this K. The same
    rounding *emulated* into the reference costs nothing, which is why
    `reference` exposes the rounding rules and the orders."""
    k = 5120
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(1, k, generator=generator, dtype=R.F64)
    b = torch.randn(1, k, generator=generator, dtype=R.F64)
    exact = B.Bounded.exact(b)
    # `depth=0` isolates the operand's own error from the accumulation's.
    bounded = B.dot(B.Bounded(a, a.abs() * 2.0**-4), exact, depth=0)
    assert bounded.relative().item() > 1.0, bounded.relative().item()
    emulated = B.dot(B.Bounded.exact(a), exact, depth=0)
    assert emulated.error.count_nonzero() == 0


def test_declaring_an_unpinned_chain_loosens_the_bound():
    """The other half of the same point, on the decode itself: declaring
    every reduction as a chain rather than the tree the kernel runs costs
    resolution for nothing."""
    pinned, chained = SyntheticDecode(), SyntheticDecode(declared_depth=False)
    inputs = pinned.build(WIDTHS[-1], seed=WIDTHS[-1])
    assert chained.declare(inputs).error.norm() > pinned.declare(inputs).error.norm()


def test_declaring_a_pinned_reductions_depth_is_worth_109x():
    """The DeepSeek-V4.1 router sums 5120 products as 4 parts of 8 waves of
    5 butterfly steps: 47 dependent adds, not 5121. Same arithmetic, same
    rigor, 109x the resolution."""
    k, pinned = 5120, 47
    a = _perturbed(seed=12, n=k)[0].reshape(1, k)
    b = _perturbed(seed=13, n=k)[0].reshape(1, k)
    acc = torch.zeros(1, 1, dtype=R.F64)
    chain = B.mfma_accumulation_bound(a, b, acc)
    tree = B.mfma_accumulation_bound(a, b, acc, depth=pinned)
    ratio = (chain / tree).item()
    assert ratio == pytest.approx((k + 1) / pinned)
    assert round(ratio) == 109


def test_a_fully_emulated_reduction_contributes_nothing():
    """`depth=0` is the other end of the same dial: a reference that summed
    in the kernel's order with the kernel's rounding has nothing left to
    bound."""
    a = _perturbed(seed=14, n=64)[0].reshape(1, 64)
    acc = torch.zeros(1, 1, dtype=R.F64)
    assert B.mfma_accumulation_bound(a, a, acc, depth=0).count_nonzero() == 0
    with pytest.raises(AssertionError, match="cannot be negative"):
        B.mfma_accumulation_bound(a, a, acc, depth=-1)


# --------------------------------------------- the closed forms vs autograd
# The propagators exist because `vmap(jacrev)` does not scale: a 640-key
# softmax would need its Jacobian materialized. These check the closed
# forms against the autograd they replace, at a size where both fit.
def _absolute_jacobian_product(
    function, x: torch.Tensor, e: torch.Tensor
) -> torch.Tensor:
    """`|J| e`, by forming `J` explicitly. Only tractable because n is 6."""
    jacobian = torch.autograd.functional.jacobian(function, x)
    return jacobian.abs() @ e


def _perturbed(seed: int, n: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    """A value and a small error on it, from a named seed. These tests
    compare two closed forms to within the arithmetic's own rounding, so an
    unseeded draw would make the margin, and the verdict, a different number
    every run."""
    generator = torch.Generator().manual_seed(seed)
    value = torch.randn(n, generator=generator, dtype=R.F64)
    error = torch.rand(n, generator=generator, dtype=R.F64) * 1e-3
    return value, error


def test_normalize_propagates_exactly_the_jacobian_autograd_gives():
    x, e = _perturbed(seed=1)
    x = x.abs() + 0.5
    closed = B.normalize(B.Bounded(x, e), depth=0)
    expected = _absolute_jacobian_product(lambda v: v / v.sum(), x, e)
    # `depth=0` leaves only the divide's own rounding.
    generated = closed.value.abs() * B.F32_ROUNDOFF
    assert torch.allclose(closed.error - generated, expected)


def test_exp2_then_normalize_is_the_softmax_jacobian():
    """The claim that justifies having no `softmax` propagator: composing
    the two reproduces `p_i (delta_ij - p_j)` in O(n), without forming it."""
    z, e = _perturbed(seed=2)
    # Propagation only, so the comparison is of Jacobians and not of
    # rounding models: exp2's own error is left out on both sides.
    exponentiated = B.Bounded(torch.exp2(z), torch.exp2(z) * math.log(2.0) * e)
    closed = B.normalize(exponentiated, depth=0)
    generated = closed.value.abs() * B.F32_ROUNDOFF
    expected = _absolute_jacobian_product(
        lambda v: torch.softmax(v * math.log(2.0), dim=-1), z, e
    )
    assert torch.allclose(closed.error - generated, expected)


def test_rms_norm_propagation_covers_the_jacobian():
    """Exactly the Jacobian, not merely above it: the diagonal keeps its
    sign, so a split by the triangle inequality (a third too wide at a
    typical element) would not fit under an equality. Subtracting the stated
    generation rather than allowing it as slack is what also holds the
    generation itself to what the docstring counts."""
    x, e = _perturbed(seed=3)
    closed = B.rms_norm(B.Bounded(x, e), eps=1e-6)
    expected = _absolute_jacobian_product(
        lambda v: v * (v.square().mean() + 1e-6).rsqrt(), x, e
    )
    # n products, n-1 adds and the eps is a depth of n+1 on the mean, halved
    # by the rsqrt, then the transcendental and the multiply.
    generated = (
        closed.value.abs()
        * (7 * B.F32_ROUNDOFF / 2 + B.TRANSCENDENTAL_RELATIVE + B.F32_ROUNDOFF)
        + x.abs() * B.TRANSCENDENTAL_FLUSH
    )
    assert torch.allclose(closed.error - generated, expected)


def test_an_exact_input_still_carries_the_arithmetics_own_rounding():
    """Propagation is not the whole bound: an operation on an exact input
    still rounds, and a propagator that returned zero there would let a
    kernel's own error through unmeasured."""
    exact = B.Bounded.exact(_perturbed(seed=16)[0].abs() + 0.5)
    for produced in (
        B.normalize(exact),
        B.rms_norm(exact, eps=1e-6),
        B.exp2(exact),
        B.add(exact, exact),
        B.mul(exact, exact),
    ):
        assert (produced.error > 0).all()


def test_exp2_propagates_its_argument_through_its_own_derivative():
    """`2^x` is the one transcendental in the vocabulary, and the term that
    carries its argument's error is `2^x ln2`, not `2^x`. The composition
    test above builds that factor by hand, so this is what holds the
    propagator itself to it."""
    z, e = _perturbed(seed=4)
    closed = B.exp2(B.Bounded(z, e))
    expected = _absolute_jacobian_product(torch.exp2, z, e)
    generated = closed.value.abs() * B.TRANSCENDENTAL_RELATIVE + B.TRANSCENDENTAL_FLUSH
    assert torch.allclose(closed.error - generated, expected)


def test_a_product_propagates_both_of_its_operands():
    """`|y| dx + |x| dy`. Either half alone is still a plausible-looking
    number, so the test pins the pair rather than an inequality."""
    x, ex = _perturbed(seed=5)
    y, ey = _perturbed(seed=6)
    closed = B.mul(B.Bounded(x, ex), B.Bounded(y, ey))
    expected = _absolute_jacobian_product(
        lambda v: v[:6] * v[6:], torch.cat((x, y)), torch.cat((ex, ey))
    )
    generated = closed.value.abs() * B.F32_ROUNDOFF
    assert torch.allclose(closed.error - generated, expected)


def test_a_weighted_sum_propagates_both_the_values_and_the_weights():
    """How a token combines its experts: the gate carries error too, and a
    propagator that only walked the values would miss it."""
    values, ev = (column.reshape(6, 1) for column in _perturbed(seed=7))
    weights, ew = (column.reshape(6, 1) for column in _perturbed(seed=8))
    weights = weights.abs()
    closed = B.weighted_sum(
        B.Bounded(values, ev), B.Bounded(weights, ew), dim=-2, depth=0
    )
    expected = _absolute_jacobian_product(
        lambda v: (v[:6] * v[6:]).sum().reshape(1),
        torch.cat((values, weights)).flatten(),
        torch.cat((ev, ew)).flatten(),
    )
    # `depth=0` leaves one rounding per product and none for the chain.
    generated = B.F32_ROUNDOFF * (values * weights).abs().sum(-2)
    assert torch.allclose(closed.error - generated, expected)


def test_a_weighted_sum_counts_a_rounding_for_every_step_it_takes():
    """Exact operands, so nothing is propagated and all that is left is the
    sum's own arithmetic: one rounding per product plus `n - 1` for an
    unpinned chain of `n`."""
    values = _perturbed(seed=9)[0].reshape(6, 1)
    weights = _perturbed(seed=10)[0].abs().reshape(6, 1)
    terms = (values * weights).abs().sum(-2)
    unpinned = B.weighted_sum(B.Bounded.exact(values), B.Bounded.exact(weights))
    assert torch.allclose(unpinned.error, 6 * B.F32_ROUNDOFF * terms)
    # A pinned tree of 6 is 3 steps deep, so it pays half of the chain's.
    pinned = B.weighted_sum(B.Bounded.exact(values), B.Bounded.exact(weights), depth=3)
    assert torch.allclose(pinned.error, 4 * B.F32_ROUNDOFF * terms)


def test_a_weighted_sum_counts_the_terms_it_actually_sums():
    """The two operands broadcast against each other, so the default depth
    has to come from the product, not from `values`.

    A value shared across the summed dimension is the case that breaks a
    count taken on `values`: it has extent 1 there, which would declare
    depth 0 and drop every add's rounding from the bound."""
    shared = B.Bounded.exact(torch.ones(1, 4).double())
    per_expert = B.Bounded.exact(torch.ones(3, 1).double())
    broadcast = B.weighted_sum(shared, per_expert, dim=-2)
    spelled_out = B.weighted_sum(
        B.Bounded.exact(torch.ones(3, 4).double()), per_expert, dim=-2
    )
    assert torch.equal(broadcast.value, spelled_out.value)
    assert torch.equal(broadcast.error, spelled_out.error), (
        "broadcasting the values must not change the bound: the same three "
        "terms are summed either way"
    )


def test_a_stored_input_holds_what_the_kernel_was_handed():
    """`stored` is free only because it is honest: the reference moves to
    the rounded value. Keeping the full-precision value and calling the
    error zero would be the one way to understate a bound silently."""
    x = _perturbed(seed=11, n=64)[0]
    stored = B.Bounded.stored(x, R.bf16_rne)
    assert (stored.error == 0).all(), "an emulated rounding contributes nothing"
    assert torch.equal(stored.value, R.bf16_rne(x))
    assert not torch.equal(stored.value, x), "bf16 does not hold float64"


# ------------------------------------------------------- emulated rounding
def test_the_ulp_names_the_binade_the_value_is_actually_in():
    """`ulp` is derived from `frexp` rather than from `floor(log2(x))`, and
    this is the difference. Just below a high power of two, `log2` rounds up
    to the integer and names the binade above, for a spacing twice the real
    one. `transcendental_bound` charges an ISA accuracy in ulps, so naming the
    wrong binade there doubles the bound it hands out."""
    x = torch.tensor([2.0**100 * (1 - 2**-50)], dtype=R.F64)
    assert torch.floor(torch.log2(x)).item() == 100.0, "the trap this avoids"
    assert R.ulp(x, torch.float32).item() == 2.0**76


def test_the_ulp_at_zero_is_the_smallest_spacing_the_format_has():
    """`frexp(0)` reports exponent 0, which would name the spacing at 1 rather
    than the smallest step the format has."""
    zero = torch.zeros(3, dtype=R.F64)
    assert (R.ulp(zero, torch.float32) == 2.0**-149).all()
    assert (R.ulp(zero, torch.bfloat16) == 2.0**-133).all()


def test_the_ulp_of_a_non_finite_value_is_passed_through():
    """A spacing at infinity is not a number anyone should get back quietly.
    `transcendental_bound` takes `assert_finite`d references, so this is the
    behaviour at a caller that did not, and it stays loud."""
    x = torch.tensor([float("inf"), float("-inf"), float("nan")], dtype=R.F64)
    out = R.ulp(x, torch.float32)
    assert out[0].item() == float("inf") and out[1].item() == float("inf")
    assert math.isnan(out[2].item())


def test_the_ulp_is_the_grid_the_rounding_lands_on():
    """The two are derived the same way, so a value and the grid `rne_to` puts
    it on can be talked about in the same sentence."""
    x = _perturbed(seed=21, n=256)[0] * 1e3
    for dtype in (torch.float32, torch.bfloat16):
        rounded = R.rne_to(x, dtype)
        quantum = R.ulp(x, dtype)
        assert (torch.remainder(rounded.abs(), quantum) == 0).all(), (
            f"{dtype} rounds onto a grid that is not its own ulp"
        )
        assert ((rounded - x).abs() <= quantum / 2).all()


def test_an_unknown_format_is_refused_rather_than_guessed():
    x = torch.ones(2, dtype=R.F64)
    with pytest.raises(AssertionError, match="no rounding for"):
        R.rne_to(x, torch.float16)
    with pytest.raises(AssertionError, match="no ulp for"):
        R.ulp(x, torch.float16)


def test_an_emulated_rounding_of_a_settled_value_costs_nothing():
    """The reason this exists rather than `rounded`: an error far under the
    half-step cannot move the value to a different grid point, so the rounding
    is a function of what the kernel holds and contributes no error at all."""
    grid = R.bf16_rne(_perturbed(seed=22, n=256)[0])
    quantum = R.ulp(grid, torch.bfloat16)
    # A tenth of a step off the grid, and an error a thousandth of a step.
    # Constructed rather than drawn: a draw that happened to land on a tie
    # would make this pass or fail by its seed.
    out = B.emulated_rounding(B.Bounded(grid + quantum / 10, quantum * 1e-3))
    assert torch.equal(out.value, grid)
    assert (out.error == 0).all(), "a settled rounding is an equality"


def test_an_exact_tie_is_settled_only_when_the_input_carries_no_error():
    """An exact input is the kernel's own bits and a rounding is a function of
    them, so a tie is settled like anything else; an input carrying anything at
    all over a tie may land either way."""
    # Halfway between 1 and the next bf16 above it, which rounds down to 1
    # under round-to-nearest-even.
    tie = torch.tensor([1.0 + 2.0**-8], dtype=R.F64)
    assert B.emulated_rounding(B.Bounded.exact(tie)).value.item() == 1.0
    assert B.emulated_rounding(B.Bounded.exact(tie)).error.item() == 0.0
    # Well above float64's own spacing at 1 and well below the bf16 step, so
    # the interval really does straddle the tie: the low end still rounds to
    # 1, the high end has crossed and rounds to the bf16 above.
    nudged = B.emulated_rounding(B.Bounded(tie, torch.full_like(tie, 2.0**-30)))
    assert nudged.error.item() == 2.0**-7


def test_an_emulated_rounding_of_an_exactly_zero_value_is_settled():
    """Zero is where a half-step argument is most tempting to get wrong: the
    spacing there is the denormal one, so a reasoning that reached for the
    spacing at 1 would call a wildly unsettled value settled. Reproducing the
    rounding instead of measuring a gap means there is nothing to get wrong,
    and an exact zero stays an exact zero."""
    zero = torch.zeros(4, dtype=R.F64)
    settled = B.emulated_rounding(B.Bounded.exact(zero))
    assert torch.equal(settled.value, zero) and (settled.error == 0).all()
    loose = B.emulated_rounding(B.Bounded(zero, torch.full_like(zero, 0.5)))
    assert torch.equal(loose.value, zero)
    assert (loose.error >= R.bf16_rne(torch.tensor(0.5, dtype=R.F64))).all()


def test_an_emulated_rounding_is_settled_only_where_the_rounding_really_is():
    """A value that rounds onto a power of two is the case a half-step argument
    gets wrong: the grid just below a power of two is half the grid just above
    it, so an error under half a step above can still reach a whole grid point
    below. Declaring that settled would declare an equality that is one step
    out, and every check downstream compares against the moved reference, so
    nothing else would catch it."""
    value = torch.ones(1, dtype=R.F64)
    quantum = R.ulp(value, torch.bfloat16)  # 2^-7; the grid below 1 is 2^-8
    out = B.emulated_rounding(B.Bounded(value, quantum * 0.499))
    kernel = R.bf16_rne(value - quantum * 0.499)
    assert kernel.item() == 1.0 - 2.0**-8, "the kernel's value crossed a step"
    assert (out.error >= (kernel - out.value).abs()).all()


@pytest.mark.parametrize("relative", [1e-5, 1e-2, 0.1, 4.0])
def test_an_emulated_rounding_still_bounds_the_value_the_kernel_rounded(relative):
    """The property the whole thing rests on, checked by sampling rather than
    argued: wherever the kernel's value sits inside the declared error, the
    grid point it rounds to is inside the error that comes back. A rounding
    that called an unsettled value settled would fail here and nowhere else,
    because every check downstream compares against the reference it moved.

    `relative=4.0` is the regime where a half-step-plus-the-error argument
    stops being a bound at all, because the error reaches across binades and
    the step at the far end is no longer the step here. The two endpoints are
    drawn explicitly rather than left to the sampling: that is the whole of
    where the old derivation is unsound, by 1.8 at this width, and `rand` is
    open at both ends, so sixteen interior draws never once see it."""
    value = _perturbed(seed=23, n=512)[0] * 1e2
    error = value.abs() * relative
    out = B.emulated_rounding(B.Bounded(value, error))
    generator = torch.Generator().manual_seed(24)
    ends = torch.ones_like(value)
    for offset in [-ends, ends] + [
        torch.rand(value.shape, generator=generator, dtype=R.F64) * 2 - 1
        for _ in range(16)
    ]:
        kernel = R.bf16_rne(value + offset * error)
        assert ((kernel - out.value).abs() <= out.error).all(), (
            "an emulated rounding let the kernel's own grid point out of the "
            "bound it declared"
        )


def test_an_unsettled_rounding_declares_exactly_the_worst_grid_point():
    """It is not a cliff, and it is not slack either. A rounding is monotone,
    so the two ends of the declared interval round to the two extreme grid
    points the kernel can reach, and the error that comes back is the distance
    to the further of them: attained, so nothing smaller is sound, and nothing
    larger is needed. Charging the step instead would give about `error + 2
    quantum`, which this stays under."""
    value, _ = _perturbed(seed=25, n=128)
    wide = value.abs() * 0.1 + 1e-6
    out = B.emulated_rounding(B.Bounded(value, wide))
    reach = torch.maximum(
        (R.bf16_rne(value - wide) - out.value).abs(),
        (R.bf16_rne(value + wide) - out.value).abs(),
    )
    assert torch.equal(out.error, reach), "the declared error is attained"
    quantum = R.ulp(value, torch.bfloat16)
    assert (out.error <= wide + 2 * quantum).all(), "no worse than charging it"


def test_an_emulated_rounding_takes_the_format_it_is_given():
    """The seam rounds to fp32 between operations and to bf16 at its end, and
    the two grids are 2^16 apart: a default that quietly applied bf16 to the
    fp32 steps would understate every one of them."""
    value, _ = _perturbed(seed=26, n=64)
    exact = B.Bounded.exact(value)
    assert torch.equal(
        B.emulated_rounding(exact, torch.float32).value, R.f32_rne(value)
    )
    assert torch.equal(B.emulated_rounding(exact).value, R.bf16_rne(value))


def test_an_emulated_rounding_takes_a_rule_a_dtype_cannot_name():
    """`nearer` takes the rounding itself, the same way `Bounded.stored` does,
    so an elementwise format with no torch dtype (an E4M3 scale) is reached by
    passing its rule rather than by extending a table."""
    value, error = _perturbed(seed=29, n=64)
    out = B.nearer(B.Bounded(value, error), lambda v: R.to_e4m3_rne(v, fnuz=False))
    assert torch.equal(out.value, R.to_e4m3_rne(value, fnuz=False))
    kernel = R.to_e4m3_rne(value + error, fnuz=False)
    assert ((kernel - out.value).abs() <= out.error).all()


def test_a_replay_that_is_not_the_closed_form_is_caught_before_the_hardware():
    """`assert_same_expression` is what stands between a mistranscribed replay
    and a confidently wrong declaration. Loose on purpose, so it has to still
    fire on a term in the wrong place."""
    a, b = _perturbed(seed=27, n=64)[0], _perturbed(seed=28, n=64)[0]
    N.assert_same_expression(R.f32_rne(a * b), a * b, "a product")
    with pytest.raises(AssertionError, match="not the same expression"):
        N.assert_same_expression(a * b, a + b, "a product")


def test_a_bound_must_be_shaped_like_its_value():
    x = torch.rand(4, dtype=R.F64)
    with pytest.raises(AssertionError, match="elementwise"):
        B.Bounded(x, torch.rand(3, dtype=R.F64))
    with pytest.raises(AssertionError, match="float64"):
        B.Bounded(x.float(), x.float())


def test_normalize_refuses_what_its_derivation_does_not_cover():
    """The `0 <= p <= 1` the propagation uses is false for a mixed-sign row,
    so the propagator says so rather than returning a number that is not a
    bound."""
    with pytest.raises(AssertionError, match="non-negative"):
        B.normalize(B.Bounded.exact(torch.tensor([1.0, -2.0], dtype=R.F64)))
    with pytest.raises(AssertionError, match="all-zero"):
        B.normalize(B.Bounded.exact(torch.zeros(3, dtype=R.F64)))


# ------------------------------------------------------------ width sweep
def test_the_sweep_covers_each_declared_width_and_its_neighbours():
    swept = N.sweep_widths(WIDTHS, MAX_WIDTH)
    assert set(WIDTHS) <= set(swept), "every declared width is compared at"
    assert {1, 2, 3} <= set(swept), "the small counts are where padding shows"
    for width in WIDTHS:
        assert {width - 1, width + 1} & set(swept), f"{width} has no neighbour"
    assert max(swept) <= MAX_WIDTH, "the sweep does not exceed the maximum"
    assert min(swept) >= 1, "zero tokens is not a decode"


def test_the_sweep_tracks_the_declared_widths_rather_than_a_written_list():
    """Adding a width must change the sweep without anybody editing it.

    Written against a wider range than the synthetic decode's own, whose
    eight supported widths are now swept exhaustively and so cannot grow."""
    before = N.sweep_widths((2, 4), 20)
    after = N.sweep_widths((2, 4, 10), 20)
    assert set(before) < set(after)
    assert {9, 10, 11}.isdisjoint(before), "the new width was not already swept"
    assert {9, 10, 11} <= set(after), "and it brings its neighbours with it"


def test_the_sweep_refuses_a_maximum_below_a_declared_width():
    with pytest.raises(AssertionError, match="below the declared width"):
        N.sweep_widths(WIDTHS, max(WIDTHS) - 1)
    with pytest.raises(AssertionError, match="no widths"):
        N.sweep_widths((), MAX_WIDTH)
    # A zero width would sweep to the empty tuple, and every test that loops
    # over the sweep would then pass without comparing anything.
    with pytest.raises(AssertionError, match="at least 1"):
        N.sweep_widths((0,), MAX_WIDTH)


# ---------------------------------------------------------------- metrics
def test_the_metrics_separate_a_wrongly_scaled_result_from_a_wrong_one():
    reference = _perturbed(seed=15, n=128)[0].reshape(8, 16)
    assert N.relative_error(reference, reference) == 0.0
    assert N.cosine(reference, reference) == pytest.approx(1.0)
    # Scaled: pointing the right way, the wrong length.
    assert N.cosine(reference * 2, reference) == pytest.approx(1.0)
    assert N.relative_error(reference * 2, reference) == pytest.approx(1.0)
    # Negated: the error metric alone would call this "100% off" too, which
    # is why both are reported.
    assert N.cosine(-reference, reference) == pytest.approx(-1.0)


def test_relative_error_does_not_divide_by_zero():
    zero = torch.zeros(4, dtype=R.F64)
    assert math.isfinite(N.relative_error(zero, zero))
    assert math.isfinite(N.cosine(zero, zero))


# -------------------------------------------------------------- vacuity
def test_the_vacuity_check_fires_on_a_bound_that_admits_zero():
    """`test_the_declared_bound_can_tell_the_answer_from_a_wrong_one` is the
    backstop against an overstated declaration, so it has to be shown to
    fire."""

    @dataclass(frozen=True)
    class Overstated(SyntheticDecode):
        def declare(self, inputs: _Weights) -> B.Bounded:
            declared = super().declare(inputs)
            return B.Bounded(declared.value, declared.value.abs() * 2)

    _rejects(
        Overstated(),
        "test_the_declared_bound_can_tell_the_answer_from_a_wrong_one",
        "admits the all-zero output",
    )


def test_the_synthetic_decodes_bound_is_dominated_by_what_it_says_it_is():
    """The one intermediate this decode *bounds* rather than emulates is the
    bf16 spill of the attention output, so the bound should sit near 2^-8
    and not at the float32 floor. A bound far below that would mean the
    declaration forgot the spill; far above, that something else is loose."""
    spec = SyntheticDecode()
    declared = spec.declare(spec.build(WIDTHS[-1], seed=WIDTHS[-1]))
    relative = (declared.error.norm() / declared.value.norm()).item()
    assert BF16_ROUNDOFF < relative < 32 * BF16_ROUNDOFF, relative
