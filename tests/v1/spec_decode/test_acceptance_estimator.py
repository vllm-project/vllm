# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`predict` writes one probability into two index spaces at once.

Adaptive verification reads the estimate in this step's batch order, while the
next step's refit reads it in persistent request-state slots. A mix-up between
the two is silent -- every value stays a plausible probability, it just belongs
to another request -- so it is asserted here rather than left to acceptance
metrics to hint at.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    _INIT_BIAS,
    _INIT_SLOPE,
    _MAX_LOG_ODDS,
    _MAX_STEP_BIAS,
    _STUCK_LIMIT,
    OnlineAcceptanceEstimator,
    _accumulate_kernel,
    _refit_kernel,
)

pytest.importorskip("triton")
if not current_platform.is_cuda_alike() and not current_platform.is_xpu():
    pytest.skip(
        "CUDA/XPU required for acceptance estimator tests", allow_module_level=True
    )

MAX_NUM_REQS = 16
NUM_STEPS = 4
VOCAB_SIZE = 2048

# predict() reduces the vocabulary in blocks of this width and then combines the
# per-block partials. VOCAB_SIZE is narrower than one block, so tests using it
# never exercise that combine; the multi-block tests below size their vocabulary
# from this instead.
VOCAB_BLOCK_SIZE = 4096


def _make_estimator(device: torch.device) -> OnlineAcceptanceEstimator:
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    # Distinct per-position intercepts, so reading the wrong one shows up.
    estimator.slope.fill_(0.7)
    estimator.intercepts[:] = torch.tensor([1.5, 1.0, 0.5, 0.0], device=device)
    return estimator


def _expected_probs(
    estimator: OnlineAcceptanceEstimator,
    logits: torch.Tensor,
    steps: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """logit(q_max) by a different route than the kernel takes.

    The kernel shifts by the max and drops the unit term; here the argmax is
    masked out and the complement is reduced with logsumexp, so agreement is
    evidence about the value rather than about a shared formula.
    """
    temp = torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    scaled = logits.double() / temp[:, None].double()
    top = scaled.max(dim=-1)
    rest = scaled.scatter(1, top.indices[:, None], float("-inf"))
    feature = (top.values - torch.logsumexp(rest, dim=-1)).clamp(-40.0, 40.0)
    weight, bias = estimator.slope, estimator.intercepts
    return torch.sigmoid(weight.double() * feature + bias[steps].double()).float()


def _reference_feature(logits: torch.Tensor) -> torch.Tensor:
    """logit(q_max) for one row, in fp64, by a different route than the kernel.

    Masks the top token out and reduces the remainder, so `1 + complement` is
    never formed. The kernel instead excludes the top entry inside its own block
    and rescales the other blocks' partials, so agreement is evidence about the
    value rather than about a shared formula.
    """
    scaled = logits.double()
    top = scaled.max(dim=-1, keepdim=True)
    rest = scaled.scatter(-1, top.indices, float("-inf"))
    return -torch.logsumexp(rest - top.values, dim=-1)[0]


def _predict_one_row(
    estimator: OnlineAcceptanceEstimator, logits: torch.Tensor, device
) -> torch.Tensor:
    """Score a single [1, vocab] row at draft position 0 and return its feature."""
    idx_mapping = torch.zeros(1, device=device, dtype=torch.int32)
    draft_step = torch.tensor(0, device=device, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS, device=device)
    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)
    return estimator.features[0, 0]


@pytest.mark.parametrize("tokens_per_req", [1, NUM_STEPS])
def test_predict_agrees_across_slot_and_batch_order(tokens_per_req: int):
    """One row per request (per-step drafting) and a whole block at once.

    Which one it is is inferred from whether the draft step is per-row, so the
    two cases differ only in how `draft_step` is shaped.
    """
    device = current_platform.device_type
    torch.manual_seed(0)
    estimator = _make_estimator(device)
    num_reqs = 5

    # Batch position i holds a shuffled persistent slot, as a served batch would.
    slots = torch.randperm(MAX_NUM_REQS, device=device)[:num_reqs].to(torch.int32)
    if tokens_per_req == 1:
        idx_mapping = slots
        draft_step = torch.tensor(2, device=device, dtype=torch.int32)
        steps = draft_step.expand(num_reqs)
    else:
        idx_mapping = slots.repeat_interleave(NUM_STEPS)
        draft_step = torch.arange(NUM_STEPS, device=device, dtype=torch.int32).repeat(
            num_reqs
        )
        steps = draft_step
    batch_rows = torch.arange(num_reqs, device=device).repeat_interleave(tokens_per_req)
    logits = torch.randn(idx_mapping.shape[0], VOCAB_SIZE, device=device) * 4.0

    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    temperature = torch.rand(MAX_NUM_REQS, device=device) + 0.5
    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)

    expected = _expected_probs(
        estimator, logits, steps.long(), temperature[idx_mapping.long()]
    )
    torch.testing.assert_close(
        estimator.predictions[idx_mapping.long(), steps.long()],
        expected,
        atol=2e-3,
        rtol=2e-3,
    )
    torch.testing.assert_close(
        confidence_probs[batch_rows, steps.long()], expected, atol=2e-3, rtol=2e-3
    )
    assert estimator.valid[idx_mapping.long(), steps.long()].all()


def test_predict_skips_cudagraph_padded_rows():
    """Padded rows carry slot -1 and must not land on a live request."""
    device = current_platform.device_type
    torch.manual_seed(0)
    estimator = _make_estimator(device)
    num_reqs, num_padded = 3, 6

    slots = torch.tensor([7, 2, 11], device=device, dtype=torch.int32)
    idx_mapping = torch.cat(
        [slots, torch.full((num_padded,), -1, device=device, dtype=torch.int32)]
    )
    draft_step = torch.tensor(1, device=device, dtype=torch.int32)
    logits = torch.randn(num_reqs + num_padded, VOCAB_SIZE, device=device) * 4.0

    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    temperature = torch.rand(MAX_NUM_REQS, device=device) + 0.5
    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)

    live = (slots.long(), torch.full((num_reqs,), 1, device=device))
    expected = _expected_probs(
        estimator, logits[:num_reqs], live[1], temperature[slots.long()]
    )
    torch.testing.assert_close(
        estimator.predictions[live], expected, atol=2e-3, rtol=2e-3
    )
    # Nothing outside the live (request, position) cells was touched.
    untouched = torch.ones(MAX_NUM_REQS, NUM_STEPS, dtype=torch.bool, device=device)
    untouched[live] = False
    assert not estimator.predictions[untouched].any()
    assert not confidence_probs[num_reqs:].any()
    assert estimator.valid[live].all()
    assert not estimator.valid[untouched].any()


# A refit takes one undamped Newton step, so it needs a realistic number of
# observations per round to be well conditioned -- a handful of requests can
# send the step far past the optimum. This is the batch a served step sees.
REFIT_NUM_REQS = 512


def _drive_round(estimator, features, num_accepted, slots):
    """Feed one step's graded drafts through predict's buffers into `step`."""
    estimator.features[slots.long()] = features
    estimator.predictions[slots.long()] = torch.sigmoid(
        estimator.slope * features + estimator.intercepts
    )
    estimator.valid[slots.long()] = True
    estimator.step(
        slots,
        (num_accepted + 1).to(torch.int32),
        (features.shape[1] - num_accepted).to(torch.int32),
    )


def test_refit_recovers_a_shared_slope_and_per_position_intercepts():
    """The fit must find the logistic that generated the observations.

    One slope is shared across draft positions and each keeps its own intercept,
    so the arrowhead solve is only correct if it recovers both from data whose
    positions differ in level but not in slope.
    """
    device = current_platform.device_type
    torch.manual_seed(0)
    true_slope = 0.6
    true_bias = torch.tensor([1.4, 0.9, 0.4, -0.1], device=device)

    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 5
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    for _ in range(60):
        features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device) * 8.0
        accepted = torch.rand_like(features) < torch.sigmoid(
            true_slope * features + true_bias
        )
        # Verification stops at the first rejection, so a position's label is
        # conditional on every shallower one having been accepted.
        num_accepted = (~accepted).float().argmax(dim=1)
        num_accepted[accepted.all(dim=1)] = NUM_STEPS
        _drive_round(estimator, features, num_accepted, slots)

    slope, bias = estimator.slope, estimator.intercepts
    torch.testing.assert_close(
        slope[0], torch.tensor(true_slope, device=device), atol=0.1, rtol=0
    )
    torch.testing.assert_close(bias, true_bias, atol=0.3, rtol=0)


def test_refit_stays_bounded_under_sustained_separation():
    """Separation (Albert & Anderson, 1984): once a position's predictions
    saturate, the IRLS weight w = p(1-p) that should measure its own Fisher
    information collapses toward zero regardless of whether the prediction
    is right. Pin one position's feature to a constant so it saturates fast,
    and accept it the overwhelming majority of the time so it does -- but
    reject it a small minority of the time. Those rejections carry a real,
    non-vanishing residual (label - p ≈ -1) against a weight that has
    already collapsed to ~0, through the real accumulate/refit path (not
    engineered raw statistics): textbook separation, driven honestly.

    Before the circuit breaker, a sustained run of this sends the position's
    intercept into the tens of thousands over a few dozen refits (observed:
    -107,872 on a real production-shaped repro). This asserts it instead
    stays near the healthy range every other position in this estimator
    converges to.
    """
    device = current_platform.device_type
    torch.manual_seed(0)
    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 5
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    stuck = 1

    for _ in range(40):
        features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device) * 8.0
        # `stuck`'s own feature is pinned to a maximally confident constant,
        # so it saturates fast; a small minority of requests reject there
        # anyway, each one a real, disagreeing sample.
        features[:, stuck] = 40.0
        rejected_at_stuck = torch.rand(REFIT_NUM_REQS, device=device) < 0.03
        num_accepted = torch.where(
            rejected_at_stuck,
            torch.full((REFIT_NUM_REQS,), float(stuck), device=device),
            torch.full((REFIT_NUM_REQS,), float(stuck + 1), device=device),
        )
        _drive_round(estimator, features, num_accepted, slots)

    assert estimator.intercepts.isfinite().all()
    assert estimator.intercepts[stuck].abs().item() < 200.0, (
        f"intercept at the stuck position diverged to "
        f"{estimator.intercepts[stuck].item()}"
    )


def test_refit_survives_a_position_with_no_observations():
    """A draft position nobody reached must not stall the shared slope.

    Its statistics stay zero while the others accumulate, which is the degenerate
    case the arrowhead denominator has to tolerate.
    """
    device = current_platform.device_type
    torch.manual_seed(0)
    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 5
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    before_slope = estimator.slope.clone()
    before_intercepts = estimator.intercepts.clone()

    # Every request is rejected at position 1, so positions 2+ are never graded.
    num_accepted = torch.ones(REFIT_NUM_REQS, device=device)
    for _ in range(20):
        features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device) * 8.0
        _drive_round(estimator, features, num_accepted, slots)

    assert estimator.slope.isfinite().all()
    assert estimator.intercepts.isfinite().all()
    assert not torch.equal(estimator.slope, before_slope), "slope never moved"
    # Positions 2 and 3 were never observed, so their intercepts must be untouched.
    torch.testing.assert_close(
        estimator.intercepts[2:], before_intercepts[2:], rtol=0, atol=0
    )


def test_refit_rejects_a_non_finite_slope_step():
    """Discard an infinite slope step while still updating valid intercepts."""
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    # These nonnegative moments lose L2 in fp32, making a - sum(b*b/c) zero.
    estimator.info[:] = 2.0**16
    estimator.grad[:, 0] = 2.0**15 + 1.0
    estimator.grad[:, 1] = 2.0**15
    estimator.counts[:] = 2.0**18
    before_slope = estimator.slope.clone()
    before_intercepts = estimator.intercepts.clone()
    expected_intercepts = before_intercepts + (
        estimator.grad[:, 1] / (estimator.info[:, 2] + estimator.L2)
    ) * (estimator.counts / (estimator.counts + estimator.DAMPING_OBSERVATIONS))

    empty = torch.empty(0, dtype=torch.int32, device=device)
    estimator.step(empty, empty, empty)

    torch.testing.assert_close(estimator.slope, before_slope, rtol=0, atol=0)
    torch.testing.assert_close(estimator.intercepts, expected_intercepts)


@pytest.mark.parametrize("gradient", [float("inf"), float("-inf"), float("nan")])
def test_refit_rejects_only_non_finite_intercept_steps(gradient: float):
    """A bad intercept step must not suppress updates at healthy positions."""
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    estimator.info[:, 2] = 1.0
    estimator.grad[:, 1] = 0.5
    estimator.grad[0, 1] = gradient
    estimator.counts[:] = estimator.DAMPING_OBSERVATIONS
    before_slope = estimator.slope.clone()
    expected_intercepts = estimator.intercepts.clone()
    expected_intercepts[1:] += 0.25 / (1.0 + estimator.L2)

    empty = torch.empty(0, dtype=torch.int32, device=device)
    estimator.step(empty, empty, empty)

    torch.testing.assert_close(estimator.slope, before_slope, rtol=0, atol=0)
    torch.testing.assert_close(
        estimator.intercepts[:1], expected_intercepts[:1], rtol=0, atol=0
    )
    torch.testing.assert_close(estimator.intercepts[1:], expected_intercepts[1:])


def test_step_damping_scales_with_the_evidence():
    """A round moves a coefficient in proportion to the samples behind it.

    The Newton step itself barely changes with how much data a round carries --
    curvature and score both scale with it -- so scaling a round's statistics
    isolates the damping factor n / (n + DAMPING_OBSERVATIONS). The slope/
    intercept coupling is zeroed so the two parameters can be checked apart.
    """
    device = current_platform.device_type
    damping = OnlineAcceptanceEstimator.DAMPING_OBSERVATIONS
    per_position_n = 20.0

    def refit_with(scale):
        estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
        estimator.info[:, 1] = 0.0  # sum(w*margin): no slope/intercept coupling
        estimator.info[:, 2] = 1.0 * scale  # sum(w)
        estimator.grad[:, 1] = 0.5 * scale  # sum(y - p)
        # The slope's information and score are accumulated as per-position
        # partials that the refit sums, so spread each total over the positions.
        estimator.info[:, 0] = 30.0 * scale / NUM_STEPS  # sum(w*margin^2)
        estimator.grad[:, 0] = 2.0 * scale / NUM_STEPS  # sum((y - p)*margin)
        estimator.counts[:] = per_position_n * scale
        estimator._steps_since_refit = estimator.REFIT_INTERVAL - 1
        before_slope = estimator.slope.clone()
        before_intercepts = estimator.intercepts.clone()
        empty = torch.zeros(0, dtype=torch.int32, device=device)
        estimator.step(empty, empty, empty)
        return (
            (estimator.slope - before_slope)[0].item(),
            (estimator.intercepts - before_intercepts)[0].item(),
        )

    for scale in (1.0, 10.0, 100.0):
        total_n = per_position_n * scale * NUM_STEPS
        slope_delta, bias_delta = refit_with(scale)
        assert slope_delta == pytest.approx(
            (2.0 / 30.0) * total_n / (total_n + damping), rel=1e-3
        )
        assert bias_delta == pytest.approx(
            0.5 * (per_position_n * scale) / (per_position_n * scale + damping),
            rel=1e-3,
        )

    # A round with no observations at all must leave the coefficients alone.
    assert refit_with(0.0) == (0.0, 0.0)


def _force_refit(
    estimator: OnlineAcceptanceEstimator,
    device,
    *,
    stuck_position: int | None,
) -> None:
    """Drive one refit round. Every position gets ordinary, well-conditioned
    statistics (real samples, a real gradient, non-zero own information), so
    the shared slope's aggregate stays healthy throughout.

    If `stuck_position` is given, that one position's own raw Fisher
    information (`info[:, 2]`, i.e. raw_c_k) is left at zero while it still
    carries a real gradient and a real sample count -- separation's
    signature: the position disagrees with its own prediction on genuine
    data, but the IRLS weight that should register the disagreement
    collapses to nothing.
    """
    num_steps = estimator.num_speculative_steps
    estimator.info[:, 0] = 5.0
    estimator.info[:, 1] = 0.5
    estimator.info[:, 2] = 5.0
    estimator.grad[:, 0] = 1.0
    estimator.grad[:, 1] = 1.0
    estimator.counts[:] = 50.0
    if stuck_position is not None:
        assert 0 <= stuck_position < num_steps
        estimator.info[stuck_position, 2] = 0.0
        estimator.grad[stuck_position, 1] = 5.0
    empty = torch.zeros(0, dtype=torch.int32, device=device)
    estimator.step(empty, empty, empty)


def test_circuit_breaker_resets_a_stuck_position_after_the_limit():
    """A position whose own raw Fisher information stays near zero, refit
    after refit, despite a real sample count and a real gradient every
    time, must reset to its cold-start default on the STUCK_LIMIT-th such
    refit in a row -- and only then, not on an earlier one.
    """
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    stuck = 1

    for i in range(int(_STUCK_LIMIT) - 1):
        _force_refit(estimator, device, stuck_position=stuck)
        assert estimator.intercepts[stuck].item() != pytest.approx(_INIT_BIAS), (
            f"position {stuck} was reset on refit {i + 1}, "
            f"before STUCK_LIMIT={_STUCK_LIMIT} was reached"
        )
        assert estimator.pos_stuck[stuck].item() == pytest.approx(i + 1)

    _force_refit(estimator, device, stuck_position=stuck)
    assert estimator.intercepts[stuck].item() == pytest.approx(_INIT_BIAS)
    assert estimator.pos_stuck[stuck].item() == 0.0
    # Every other position kept taking ordinary steps and was never touched
    # by the breaker.
    for k in range(NUM_STEPS):
        if k != stuck:
            assert estimator.pos_stuck[k].item() == 0.0


def test_circuit_breaker_self_clears_before_the_limit():
    """A position stuck for fewer than STUCK_LIMIT consecutive refits, that
    then sees real information again, must not be reset -- the counter
    clears instead of carrying over into the next stuck streak.
    """
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    stuck = 2

    for _ in range(int(_STUCK_LIMIT) - 1):
        _force_refit(estimator, device, stuck_position=stuck)
    assert estimator.pos_stuck[stuck].item() == pytest.approx(_STUCK_LIMIT - 1)

    _force_refit(estimator, device, stuck_position=None)  # a healthy refit
    assert estimator.pos_stuck[stuck].item() == 0.0

    # The streak above must not count toward this one: STUCK_LIMIT - 1 more
    # stuck refits should again fall just short of a reset.
    for _ in range(int(_STUCK_LIMIT) - 1):
        _force_refit(estimator, device, stuck_position=stuck)
    assert estimator.intercepts[stuck].item() != pytest.approx(_INIT_BIAS), (
        "stuck_count carried over across the intervening healthy refit"
    )


def test_circuit_breaker_resets_the_shared_slope():
    """The shared slope has its own breaker, keyed on the aggregate
    information a = sum(a_k) across every position, not on any single
    position's c_k. If every position's a_k stays near zero for
    STUCK_LIMIT consecutive refits, the slope resets to its cold-start
    default, independently of what the per-position breaker is doing.
    """
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    empty = torch.zeros(0, dtype=torch.int32, device=device)

    def starve_the_slope():
        estimator.info[:, 0] = 0.0  # a_k: starves the shared aggregate `a`
        estimator.info[:, 1] = 0.0
        estimator.info[:, 2] = 5.0  # positions themselves stay healthy
        estimator.grad[:, 0] = 1.0
        estimator.grad[:, 1] = 1.0
        estimator.counts[:] = 50.0
        estimator.step(empty, empty, empty)

    for _ in range(int(_STUCK_LIMIT) - 1):
        starve_the_slope()
    assert estimator.slope.item() != pytest.approx(_INIT_SLOPE)

    starve_the_slope()
    assert estimator.slope.item() == pytest.approx(_INIT_SLOPE)
    assert estimator.slope_stuck.item() == 0.0


def test_circuit_breaker_ignores_unobserved_windows():
    """Empty refits preserve learned coefficients and their stuck counters."""
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    estimator.intercepts[-1] = 2.5
    estimator.slope.fill_(0.9)
    before_intercepts = estimator.intercepts.clone()
    before_slope = estimator.slope.clone()
    empty = torch.empty(0, dtype=torch.int32, device=device)

    for _ in range(int(_STUCK_LIMIT) + 2):
        estimator.step(empty, empty, empty)
        torch.testing.assert_close(
            estimator.intercepts, before_intercepts, rtol=0, atol=0
        )
        torch.testing.assert_close(estimator.slope, before_slope, rtol=0, atol=0)
        assert torch.count_nonzero(estimator.pos_stuck).item() == 0
        assert estimator.slope_stuck.item() == 0


def test_step_clip_bounds_a_single_refit_at_near_zero_information():
    """Before the circuit breaker's reset can ever trigger, the floor and
    clip must already bound a single refit's step on their own -- this is
    the safety net the breaker sits on top of, not a substitute for it. A
    position with near-zero information but a very large real gradient is
    exactly what an unbounded Newton step divides into a huge jump.
    """
    device = current_platform.device_type
    estimator = OnlineAcceptanceEstimator(MAX_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 1
    position = 0
    estimator.info[:, 0] = 5.0
    estimator.info[:, 1] = 0.0
    estimator.info[:, 2] = 5.0
    estimator.info[position, 2] = 0.0
    estimator.counts[:] = 50.0
    estimator.grad[:, 1] = 1e6
    empty = torch.zeros(0, dtype=torch.int32, device=device)
    estimator.step(empty, empty, empty)

    step = (estimator.intercepts[position] - _INIT_BIAS).abs().item()
    assert step <= _MAX_STEP_BIAS + 1e-3, (
        f"a single refit moved the intercept by {step}, past "
        f"MAX_STEP_BIAS={_MAX_STEP_BIAS}"
    )


@pytest.mark.parametrize("complement_mass", [1e-3, 1e-6, 1e-12])
def test_feature_resolves_a_tiny_complement_mass(complement_mass: float):
    """A confident row's whole signal lives below an fp32 ulp of 1.0.

    The feature is -log of the mass on every token but the top one. Summing all
    of it, including the top token's own unit term, and subtracting 1 afterwards
    cancels that mass away entirely once it drops under ~6e-8 -- and a drafter
    on an easy continuation is far more confident than that. Spread the mass
    over the tail so no single competitor is close to the top token.
    """
    device = current_platform.device_type
    estimator = _make_estimator(device)

    # Top logit at 0; the rest share `complement_mass` of relative mass.
    logits = torch.full(
        (1, VOCAB_SIZE), float(torch.tensor(complement_mass / (VOCAB_SIZE - 1)).log())
    ).to(device)
    logits[0, 0] = 0.0

    feature = _predict_one_row(estimator, logits, device)
    expected = _reference_feature(logits)

    # The tail holds `complement_mass` by construction, so the reference should
    # land on -log of it. Guards the test's own setup, loosely: the logit written
    # into each tail slot is fp32-rounded.
    torch.testing.assert_close(
        expected.item(), -torch.tensor(complement_mass).log().item(), rtol=1e-5, atol=0
    )
    # rtol is ~3 orders looser than fp32 needs here, to stay robust across
    # backends' exp(); the bug this pins produced 40.0 against a true 27.63.
    torch.testing.assert_close(feature.double(), expected, rtol=1e-5, atol=0)


# Three blocks, the last one partial, so the masked tail is covered too.
MULTI_BLOCK_VOCAB = 2 * VOCAB_BLOCK_SIZE + 1536


@pytest.mark.parametrize("vocab_size", [VOCAB_SIZE, MULTI_BLOCK_VOCAB])
@pytest.mark.parametrize("invalid", ["all_masked", "nan", "inf", "overflow"])
def test_invalid_logits_use_fallback_and_do_not_train(vocab_size: int, invalid: str):
    """Invalid rows replace stale predictions without entering the fit."""
    device = current_platform.device_type
    estimator = _make_estimator(device)
    healthy = _make_estimator(device)
    slots = torch.tensor([7, 2], device=device, dtype=torch.int32)
    draft_step = torch.tensor(0, device=device, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS, device=device)
    confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
    logits = torch.full((2, vocab_size), float("-inf"), device=device)
    logits[0, :2] = 0.0
    logits[1, -1] = 0.0
    estimator.predict(logits, slots, draft_step, confidence, temperature)
    assert estimator.features[slots[1].long(), 0].item() == _MAX_LOG_ODDS

    logits[1].fill_(float("-inf"))
    if invalid != "all_masked":
        # In the multi-block case, NaN shares its block only with -inf.
        logits[1, -1] = 0.0
        logits[1, 0] = {
            "nan": float("nan"),
            "inf": float("inf"),
            "overflow": torch.finfo(torch.float32).max,
        }[invalid]
    if invalid == "overflow":
        temperature[slots[1].long()] = 0.01
    estimator.predict(logits, slots, draft_step, confidence, temperature)

    assert confidence[1, 0].item() == 0.0
    assert estimator.predictions[slots[1].long(), 0].item() == 0.0
    assert estimator.features[slots[1].long(), 0].item() == 0.0
    assert not estimator.valid[slots[1].long(), 0].item()

    healthy.predict(logits[:1], slots[:1], draft_step, confidence, temperature)
    num_sampled = torch.ones(2, device=device, dtype=torch.int32)
    num_rejected = torch.ones_like(num_sampled)
    estimator.step(slots, num_sampled, num_rejected)
    healthy.step(slots[:1], num_sampled[:1], num_rejected[:1])
    torch.testing.assert_close(estimator.info, healthy.info, rtol=0, atol=0)
    torch.testing.assert_close(estimator.grad, healthy.grad, rtol=0, atol=0)
    torch.testing.assert_close(estimator.counts, healthy.counts, rtol=0, atol=0)
    assert estimator.counts[0].item() == 1.0

    logits[1].fill_(float("-inf"))
    logits[1, :2] = 0.0
    estimator.predict(logits, slots, draft_step, confidence, temperature)
    assert estimator.valid[slots.long(), 0].all()
    estimator.step(slots, num_sampled, num_rejected)
    assert estimator.counts[0].item() == 3.0


@pytest.mark.parametrize("tokens_per_req", [1, NUM_STEPS])
@pytest.mark.parametrize("invalid_step", range(NUM_STEPS))
def test_invalid_position_leaves_the_other_positions_in_the_fit(
    tokens_per_req: int, invalid_step: int
):
    """One invalid draft position must be masked alone, not with its neighbors."""
    device = current_platform.device_type
    torch.manual_seed(0)
    slot = torch.tensor([5], device=device, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS, device=device)
    logits = torch.randn(NUM_STEPS, VOCAB_SIZE, device=device) * 4.0
    corrupted = logits.clone()
    corrupted[invalid_step, 0] = float("nan")

    def predict_every_position(estimator, logits):
        confidence = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)
        if tokens_per_req == NUM_STEPS:
            steps = torch.arange(NUM_STEPS, device=device, dtype=torch.int32)
            estimator.predict(
                logits, slot.repeat(NUM_STEPS), steps, confidence, temperature
            )
        else:
            for step in range(NUM_STEPS):
                draft_step = torch.tensor(step, device=device, dtype=torch.int32)
                estimator.predict(
                    logits[step : step + 1], slot, draft_step, confidence, temperature
                )
        return confidence

    estimator = _make_estimator(device)
    healthy = _make_estimator(device)
    confidence = predict_every_position(estimator, corrupted)
    healthy_confidence = predict_every_position(healthy, logits)

    expected_valid = torch.zeros_like(estimator.valid)
    expected_valid[slot.long()] = True
    expected_valid[slot.long(), invalid_step] = False
    assert torch.equal(estimator.valid, expected_valid)
    others = torch.arange(NUM_STEPS, device=device) != invalid_step
    assert confidence[0, invalid_step].item() == 0.0
    torch.testing.assert_close(
        confidence[0, others], healthy_confidence[0, others], rtol=0, atol=0
    )

    # Accept all but the last draft, so every position is graded.
    num_sampled = torch.full_like(slot, NUM_STEPS)
    num_rejected = torch.ones_like(slot)
    estimator.step(slot, num_sampled, num_rejected)
    healthy.step(slot, num_sampled, num_rejected)

    assert healthy.counts.tolist() == [1.0] * NUM_STEPS
    assert estimator.counts.tolist() == [
        0.0 if step == invalid_step else 1.0 for step in range(NUM_STEPS)
    ]
    assert not estimator.info[invalid_step].any()
    assert not estimator.grad[invalid_step].any()
    torch.testing.assert_close(
        estimator.info[others], healthy.info[others], rtol=0, atol=0
    )
    torch.testing.assert_close(
        estimator.grad[others], healthy.grad[others], rtol=0, atol=0
    )


@pytest.mark.parametrize("max_block", [0, 1, 2])
def test_one_hot_logits_remain_valid_across_empty_blocks(max_block: int):
    """A zero complement is valid even beside empty or partial vocab blocks."""
    device = current_platform.device_type
    estimator = _make_estimator(device)
    logits = torch.full((1, MULTI_BLOCK_VOCAB), float("-inf"), device=device)
    logits[0, max_block * VOCAB_BLOCK_SIZE + 7] = 0.0

    feature = _predict_one_row(estimator, logits, device)
    assert feature.item() == _MAX_LOG_ODDS
    assert estimator.valid[0, 0].item()
    slot = torch.zeros(1, device=device, dtype=torch.int32)
    estimator.step(slot, torch.full_like(slot, 2), torch.zeros_like(slot))
    assert estimator.counts[0].item() == 1.0


@pytest.mark.parametrize("max_block", [0, 1, 2])
def test_feature_combines_blocks_around_the_global_max(max_block: int):
    """The top token's block must be found among several, not assumed.

    Each block reduces against its own local max, so the partials are on
    different scales and only become comparable once rescaled by the global
    max. Exactly one block holds the top token and must contribute its
    excluding sum; the rest contribute in full. Pointing that exclusion at the
    wrong block subtracts a token that is not the maximum and leaves the real
    one in, which is wrong by a factor of e^(gap) -- invisible with a
    single-block vocabulary, where the max's block is trivially block 0.

    Mass is spread over every block, in decreasing decades, so a block whose
    partial is dropped or left unrescaled changes the result.
    """
    device = current_platform.device_type
    estimator = _make_estimator(device)
    complement_mass = 1e-9

    weights = torch.zeros(MULTI_BLOCK_VOCAB, dtype=torch.float64)
    for block in range(3):
        start = block * VOCAB_BLOCK_SIZE
        end = min(start + VOCAB_BLOCK_SIZE, MULTI_BLOCK_VOCAB)
        weights[start:end] = 10.0**-block
    top_idx = max_block * VOCAB_BLOCK_SIZE + 7
    weights[top_idx] = 0.0
    weights *= complement_mass / weights.sum()

    logits = weights.log().float()[None, :].to(device)
    logits[0, top_idx] = 0.0

    feature = _predict_one_row(estimator, logits, device)
    expected = _reference_feature(logits)
    # The tail carries `complement_mass` by construction.
    torch.testing.assert_close(
        expected.item(),
        -torch.tensor(complement_mass).log().item(),
        rtol=1e-5,
        atol=0,
    )
    torch.testing.assert_close(feature.double(), expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize("num_tied", [2, 3])
@pytest.mark.parametrize("placement", ["same_block", "across_blocks"])
def test_feature_drops_exactly_one_tied_maximum(num_tied: int, placement: str):
    """Tied maxima: remove exactly one, keep the rest.

    The complement is the mass on every token *except the single most likely
    one*, so k tokens at the maximum leave k-1 of them in it, and the feature
    is -log(k-1): 0 for a 2-way tie, -log 2 for a 3-way. Dropping all k instead
    reports a complement of 0 -- a one-hot row -- clamping the feature to
    +MAX_LOG_ODDS, i.e. maximal confidence for a maximally ambiguous row, the
    exact inversion of the truth.

    Both placements are needed because they fail differently, and each is blind
    to the other's bug:

    - `same_block` catches excluding by value (`logits == block_max`)
      without adding the other tied copies back, which zeroes every tied entry
      inside the block at once. Spread across blocks it would hit one entry per
      block and look correct.
    - `across_blocks` catches excluding from every block whose local max ties
      the global max, instead of from the single selected one. Within one block
      there is no second block to wrongly exclude from.

    The floor is low enough that the ~12k other tokens contribute ~1e-22, so the
    surviving ties are effectively the entire complement.
    """
    device = current_platform.device_type
    estimator = _make_estimator(device)

    if placement == "same_block":
        tied = [5 + i for i in range(num_tied)]
    else:
        tied = [block * VOCAB_BLOCK_SIZE + 5 for block in range(num_tied)]
    logits = torch.full((1, MULTI_BLOCK_VOCAB), -60.0, device=device)
    logits[0, tied] = 0.0

    feature = _predict_one_row(estimator, logits, device)
    expected = -torch.tensor(float(num_tied - 1)).log().item()
    # Spelled out before the value check: this is the inversion that matters,
    # and it reports better than "40.0 != -0.69" would.
    assert feature.item() < _MAX_LOG_ODDS, (
        f"{num_tied} tied maxima ({placement}) scored as a one-hot row, so an "
        "ambiguous draft was handed maximal confidence"
    )
    torch.testing.assert_close(feature.item(), expected, rtol=0, atol=1e-5)


def test_feature_ignores_which_token_was_drawn():
    """The score must depend on the draft distribution, not on the draw.

    This is what keeps rejection sampling lossless: if the score read the drawn
    token, trimming a draft would condition on the token being trimmed and tilt
    the emitted distribution toward the drafter's confident modes. `predict`
    takes no token argument, and this pins that -- two rows with identical
    logits must score identically no matter what was sampled from them.
    """
    device = current_platform.device_type
    torch.manual_seed(0)
    estimator = _make_estimator(device)

    row = torch.randn(VOCAB_SIZE, device=device) * 4.0
    logits = row.expand(2, VOCAB_SIZE).contiguous()
    idx_mapping = torch.tensor([0, 1], device=device, dtype=torch.int32)
    draft_step = torch.tensor(0, device=device, dtype=torch.int32)
    temperature = torch.ones(MAX_NUM_REQS, device=device)
    confidence_probs = torch.zeros(MAX_NUM_REQS, NUM_STEPS, device=device)

    estimator.predict(logits, idx_mapping, draft_step, confidence_probs, temperature)
    assert estimator.features[0, 0] == estimator.features[1, 0]

    # And the value is the top token's log-odds, not the top-2 margin.
    scaled = row.double()
    top = scaled.max(dim=-1)
    rest = scaled.scatter(0, top.indices[None], float("-inf"))
    torch.testing.assert_close(
        estimator.features[0, 0].double(),
        (top.values - torch.logsumexp(rest, dim=-1)).clamp(-40.0, 40.0),
        atol=2e-3,
        rtol=2e-3,
    )


def test_warmup_covers_every_batch_size_and_the_refit():
    """After warmup, no batch size and no refit may JIT-compile during serving."""
    device = current_platform.device_type

    def compiled_variants() -> set:
        return {
            (kernel.fn.__name__, key)
            for kernel in (_accumulate_kernel, _refit_kernel)
            for caches in kernel.device_caches.values()
            for key in caches[0]
        }

    estimator = OnlineAcceptanceEstimator(REFIT_NUM_REQS, NUM_STEPS, device)
    estimator.REFIT_INTERVAL = 2
    slots = torch.arange(REFIT_NUM_REQS, device=device, dtype=torch.int32)
    num_accepted = torch.ones(REFIT_NUM_REQS, device=device)
    features = torch.rand(REFIT_NUM_REQS, NUM_STEPS, device=device)
    _drive_round(estimator, features[:1], num_accepted[:1], slots[:1])
    estimator.warmup()
    warmed = compiled_variants()

    for num_reqs in (8, 300):
        _drive_round(
            estimator, features[:num_reqs], num_accepted[:num_reqs], slots[:num_reqs]
        )
    torch.accelerator.synchronize()

    assert estimator._refits == 1
    assert compiled_variants() == warmed
