# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

from vllm.v1.core.sched.adaptive_prefill import AdaptivePrefillController, PrefillBudget


class TestAdaptivePrefill(unittest.TestCase):
    def test_fixed_overhead_above_target_batches_long_only_progress(self):
        controller = AdaptivePrefillController(target_ms=200, token_ms=0.7)
        controller.step_ms = 271
        budget = controller.begin(0, 0, 2048, {"long"}, allow_drain_recovery=True)
        self.assertEqual(budget.limit("long", 2048, 0), 1024)
        budget.admit("long", 1024, 0)
        self.assertEqual(budget.limit("other", 2048, 0), 0)
        controller.commit(1, budget, {"long": 1024}, {"long": 0}, 0, 0)

        blocked = controller.begin(1, 0, 2048, {"long"}, allow_drain_recovery=True)
        self.assertEqual(blocked.limit("long", 2048, 0), 0)
        self.assertEqual(controller.begin(1, 0, 2048, {"short"}).drain_grant_tokens, 0)
        self.assertEqual(
            controller.begin(
                1, 1, 2048, {"long"}, allow_drain_recovery=True
            ).drain_grant_tokens,
            0,
        )
        controller.complete(1, 311)
        bounded = controller.begin(2, 0, 64, {"long"}, allow_drain_recovery=True)
        self.assertEqual(bounded.limit("long", 2048, 0), 64)

    def test_scaled_overhead_probe_does_not_chain_behind_another_probe(self):
        controller = AdaptivePrefillController(target_ms=200, token_ms=1.33)
        controller.step_ms = 117.94
        controller.scale = 0.1
        for step in range(6):
            budget = controller.begin(
                step, 0, 2048, {"long"}, allow_drain_recovery=True
            )
            controller.commit(step, budget, {"long": 30}, {"long": 0}, 0, step)
            controller.complete(step, 226)
        controller.commit(6, budget, {"long": 30}, {"long": 0}, 0, 6)
        probe = controller.begin(7, 0, 2048, {"long"}, allow_drain_recovery=True)
        self.assertEqual(probe.limit("long", 2048, 0), 128)
        controller.commit(7, probe, {"long": 128}, {"long": 0}, 0, 7)
        controller.complete(6, 226)
        blocked = controller.begin(8, 0, 2048, {"long"}, allow_drain_recovery=True)
        self.assertEqual(blocked.drain_grant_tokens, 0)
        controller.complete(7, 226)
        recovered = controller.begin(9, 0, 2048, {"long"}, allow_drain_recovery=True)
        self.assertEqual(recovered.drain_grant_tokens, 0)

    def test_respects_aggregate_time(self):
        b = PrefillBudget(10, 0.1, 1000)
        self.assertEqual(b.limit("a", 1000, 0), 100)
        b.admit("a", 60, 0)
        self.assertEqual(b.limit("b", 1000, 0), 40)
        b.refund("a")
        self.assertEqual(b.limit("b", 1000, 0), 100)

    def test_prefill_only_reservation_is_carried_into_first_mixed_step(self):
        controller = AdaptivePrefillController(target_ms=10, token_ms=1)
        budget = controller.begin(0, 0, 100, {"a"})
        controller.commit(1, budget, {"a": 10}, {"a": 0}, 0, 0)

        following = controller.begin(0, 1, 100, {"a"})

        self.assertEqual(following.limit_ms, 0)

    def test_mixed_steps_get_separate_allowances_with_a_two_step_bound(self):
        controller = AdaptivePrefillController(target_ms=10, token_ms=1)
        first = controller.begin(0, 1, 100, {"a"})
        controller.commit(1, first, {"a": 9}, {"a": 0}, 1, 0)

        second = controller.begin(0, 1, 100, {"a"})
        self.assertEqual(second.limit_ms, first.limit_ms)
        controller.commit(2, second, {"a": 9}, {"a": 0}, 1, 0)

        self.assertEqual(controller.begin(0, 1, 100, {"a"}).limit_ms, 0)

    def test_tiny_prefill_timings_do_not_set_marginal_cost(self):
        controller = AdaptivePrefillController(target_ms=40)
        for step in range(4):
            budget = controller.begin(0, 1, 100, {"a"})
            actual = {"a": 1} if step else {}
            controller.commit(step, budget, actual, {"a": 0}, 1, 0)
            controller.complete(step, 20.0 if step else 1.0)

        self.assertEqual(controller.token_ms, 0.02)

    def test_waiting_prefill_does_not_enable_forced_progress(self):
        controller = AdaptivePrefillController(target_ms=40, max_wait_ms=250)
        controller.begin(0, 1, 8192, {"waiting"}, running_prefill_ids=set())
        budget = controller.begin(0.3, 1, 8192, {"waiting"}, running_prefill_ids=set())
        self.assertFalse(budget.force_progress)
        budget = controller.begin(
            0.3, 1, 8192, {"waiting"}, running_prefill_ids={"waiting"}
        )
        self.assertTrue(budget.force_progress)

    def test_waiting_escape_only_applies_to_budget_deferred_request(self):
        controller = AdaptivePrefillController(target_ms=40, token_ms=41)
        controller.record_waiting_grant("deferred", 0, 0)
        prefill = {"deferred", "other"}
        budget = controller.begin(0.3, 1, 64, prefill, running_prefill_ids=set())
        self.assertEqual(budget.limit("other", 32, 0), 0)
        self.assertEqual(budget.limit("deferred", 32, 0), 1)

        controller.record_waiting_grant("deferred", 1, 0.3)
        budget = controller.begin(0.4, 1, 64, prefill, running_prefill_ids=set())
        self.assertFalse(budget.force_progress)

    def test_context_and_token_limit(self):
        b = PrefillBudget(10, 0.1, 80)
        self.assertEqual(b.limit("a", 1000, 0), 80)
        self.assertEqual(b.limit("a", 1000, 8192), 50)
        self.assertEqual(b.limit("a", 8, 8192), 8)

    def test_pending_work_is_reserved(self):
        c = AdaptivePrefillController(target_ms=10, token_ms=1)
        b = c.begin(0, 0, 100, {"a"})
        c.commit(1, b, {"a": 10}, {"a": 0}, 0, 0)
        self.assertEqual(c.begin(0, 1, 100, {"a"}).limit_ms, 0)
        c.complete(1, 10)
        self.assertGreater(c.begin(0, 1, 100, {"a"}).limit_ms, 0)

    def test_only_successful_allocations_spend_credit(self):
        c = AdaptivePrefillController()
        b = c.begin(0, 1, 100, {"a", "b"})
        b.admit("a", 100, 0)
        c.commit(1, b, {"b": 1}, {"b": 0}, 0, 0)
        self.assertAlmostEqual(c.pending[1].units, 1)
        self.assertAlmostEqual(c.credit_ms, 3.98)

    def test_age_credit_prevents_zero_allowance_forever(self):
        c = AdaptivePrefillController(target_ms=10, token_ms=1, max_wait_ms=20)
        c.decode_ms = 10
        c.begin(0, 2, 100, {"a"})
        b = c.begin(0.03, 2, 100, {"a"})
        self.assertGreater(b.limit("a", 100, 0), 0)
        self.assertLessEqual(b.limit_ms, c.target_ms)

    def test_idle_and_removed_requests(self):
        c = AdaptivePrefillController()
        c.begin(0, 0, 10, {"a"})
        c.begin(1, 0, 10, set())
        self.assertEqual(c.last_progress, {})
        self.assertEqual(c.credit_ms, 0)

    def test_feedback_backoff_does_not_fit_one_prefill_sample(self):
        c = AdaptivePrefillController(target_ms=10, token_ms=0.01)
        b = c.begin(0, 0, 1000, {"a"})
        c.commit(1, b, {"a": 100}, {"a": 0}, 0, 0)
        c.complete(1, 20)
        self.assertEqual(c.scale, 0.7)
        self.assertEqual(c.token_ms, 0.01)
        c.commit(2, b, {"d": 1}, {}, 1, 0)
        c.complete(2, 1)
        self.assertAlmostEqual(c.scale, 0.8)

    def test_invalid_or_absent_timing_releases_reservation(self):
        for value in (None, float("nan"), float("inf"), 0, -1):
            c = AdaptivePrefillController()
            b = c.begin(0, 0, 10, {"a"})
            c.commit(1, b, {"a": 1}, {"a": 0}, 0, 0)
            c.complete(1, value)
            self.assertEqual(c.pending, {})
            self.assertEqual(c.token_ms, 0.02)

    def test_invalid_configuration(self):
        for kwargs in (
            {"target_ms": 0},
            {"token_ms": float("nan")},
            {"min_share": 1},
            {"max_wait_ms": -1},
        ):
            with self.assertRaises(ValueError):
                AdaptivePrefillController(**kwargs)

    def test_bounded_credit_under_permanent_overload(self):
        c = AdaptivePrefillController()
        c.decode_ms = 100
        for i in range(10000):
            c.begin(i, 10, 100, {"a"})
        self.assertLessEqual(c.credit_ms, c.target_ms)
        self.assertEqual(len(c.last_progress), 1)

    def test_out_of_order_completion(self):
        c = AdaptivePrefillController()
        b = c.begin(0, 0, 100, {"a"})
        for step in (1, 2):
            c.commit(step, b, {"a": 1}, {"a": 0}, 0, 0)
        c.complete(2, 1)
        self.assertEqual(set(c.pending), {1})
        c.complete(1, 1)
        self.assertEqual(c.pending, {})

    def test_aged_expensive_token_makes_soft_slo_progress(self):
        c = AdaptivePrefillController(target_ms=1, token_ms=10, max_wait_ms=1)
        c.begin(0, 1, 100, {"a"})
        b = c.begin(0.01, 1, 100, {"a"})
        self.assertEqual(b.limit("a", 100, 100000), 1)
        b.admit("a", 1, 100000)
        # "a" already spent this budget's escape, so it gets no more tokens
        # until the next step. "b" is not aged in this budget, so it is
        # correctly limited by the ordinary (exhausted) allowance, not by
        # the aged-escape gate.
        self.assertEqual(b.limit("a", 100, 100000), 0)
        self.assertEqual(b.limit("b", 100, 100000), 0)
        c.commit(1, b, {"a": 1}, {"a": 100000}, 1, 0.01)
        second = c.begin(1, 1, 100, {"a"})
        self.assertEqual(second.limit("a", 100, 100000), 1)
        c.commit(2, second, {"a": 1}, {"a": 100000}, 1, 1)
        self.assertEqual(c.begin(2, 1, 100, {"a"}).limit("a", 100, 100000), 0)
        c.complete(1, None)
        self.assertEqual(c.begin(3, 1, 100, {"a"}).limit("a", 100, 100000), 1)

    def test_aged_escape_is_not_blocked_by_a_different_charged_request(self):
        budget = PrefillBudget(10, 10, 100, aged_prefill_ids=frozenset({"a", "b"}))
        self.assertEqual(budget.limit("running", 100, 0), 1)
        budget.admit("running", 1, 0)
        self.assertEqual(budget.limit("a", 100, 0), 1)
        self.assertEqual(budget.limit("a", 100, 0), 1)
        self.assertEqual(budget.limit("b", 100, 0), 0)
        budget.admit("a", 1, 0)
        self.assertEqual(budget.limit("b", 100, 0), 0)
        budget.refund("a")
        self.assertEqual(budget.limit("b", 100, 0), 1)

    def test_unadmitted_escape_reservation_can_be_refunded_within_the_step(self):
        # Mirrors what the scheduler now does when a request that reserved
        # the escape is never admitted this step (e.g. it preempted itself):
        # it calls refund() even though admit() was never called for it.
        # That must release the reservation for a different aged request.
        budget = PrefillBudget(5, 10, 100, aged_prefill_ids=frozenset({"a", "b"}))
        self.assertEqual(budget.limit("a", 100, 0), 1)
        # "a" was never admitted this step (its allocation failed), so the
        # scheduler refunds it without ever having charged it.
        budget.refund("a")
        self.assertEqual(budget.limit("b", 100, 0), 1)

    def test_waiting_escape_priority_blocks_a_running_candidate(self):
        # When a waiting request has been deferred by this budget, it takes
        # the one-per-step escape ahead of a merely-aged running request,
        # since the waiting request has had no share at all.
        budget = PrefillBudget(
            5,
            10,
            100,
            aged_prefill_ids=frozenset({"running", "waiting"}),
            escape_priority_ids=frozenset({"waiting"}),
        )
        self.assertEqual(budget.limit("running", 100, 0), 0)
        self.assertEqual(budget.limit("waiting", 100, 0), 1)

    def test_escape_priority_does_not_restrict_when_nobody_is_waiting(self):
        # With no budget-deferred waiter this step, escape_priority_ids is
        # empty and a running candidate may still use the escape as before.
        budget = PrefillBudget(5, 10, 100, aged_prefill_ids=frozenset({"running"}))
        self.assertEqual(budget.limit("running", 100, 0), 1)

    def test_escape_priority_does_not_apply_with_no_free_running_slot(self):
        # A waiting request can only reach adaptive_budget.limit() if the
        # scheduler's waiting-admission loop gets to it, which it never
        # does with no running slot free. Giving it escape priority in
        # that case only costs the running candidates their one-per-step
        # escape for nothing, since the waiting request never claims it.
        c = AdaptivePrefillController(max_wait_ms=1)
        c.begin(0, 1, 1000, {"running"}, running_prefill_ids={"running"})
        c.record_waiting_grant("waiting", 0, 0)
        b = c.begin(
            1,
            1,
            1000,
            {"running", "waiting"},
            running_prefill_ids={"running"},
            has_free_running_slot=False,
        )
        self.assertEqual(b.escape_priority_ids, frozenset())

    def test_escape_priority_applies_with_a_free_running_slot(self):
        # Same aging as above, but a running slot is free this step, so the
        # waiting-admission loop can actually reach the waiter and the
        # existing priority-over-running-candidates behavior still applies.
        c = AdaptivePrefillController(max_wait_ms=1)
        c.begin(0, 1, 1000, {"running"}, running_prefill_ids={"running"})
        c.record_waiting_grant("waiting", 0, 0)
        b = c.begin(
            1,
            1,
            1000,
            {"running", "waiting"},
            running_prefill_ids={"running"},
            has_free_running_slot=True,
        )
        self.assertEqual(b.escape_priority_ids, frozenset({"waiting"}))

    def test_mixed_steps_still_bootstrap_a_step_baseline(self):
        # If every step since startup mixes prefill and decode, no isolated
        # prefill-only or decode-only sample ever arrives to set
        # _has_step_baseline, so _prefill_costs never accumulates and
        # calibration_cap never lifts. A single mixed sample can't resolve
        # fixed overhead from per-token cost - solving for step_ms with
        # this step's own unverified token_ms would just reproduce that
        # same guess as "measured" later, never actually learning it (see
        # test_repeated_capped_mixed_steps_do_not_lift_calibration). Two
        # differently-sized mixed samples can, by slope, the same way two
        # isolated prefill-only samples already do.
        c = AdaptivePrefillController()
        self.assertFalse(c._has_step_baseline)
        b = c.begin(0, 1, 1000, {"a"})
        c.commit(0, b, {"a": 100}, {"a": 0}, 1, 0)
        c.complete(0, 25.0)
        self.assertFalse(c._has_step_baseline)
        b = c.begin(1, 1, 1000, {"a"})
        c.commit(1, b, {"a": 200}, {"a": 0}, 1, 1)
        c.complete(1, 35.0)
        self.assertTrue(c._has_step_baseline)

    def test_repeated_capped_mixed_steps_do_not_lift_calibration_on_faith(self):
        # Reviewer-reported (lkhun9311, PR #67811): with default settings and
        # a single long request stuck at calibration_cap for every step, the
        # old single-sample mixed bootstrap baked its own unverified
        # token_ms into step_ms, so later same-size samples reproduced that
        # same stale value as "measured" rather than a real one - three
        # such repeats lifted calibration_cap on faith, admitting a grant
        # ~8x too large the moment it lifted. The fix must neither repeat
        # that (grant stays bounded near target) nor regress to never
        # lifting calibration for this, the common, single-long-request
        # shape (grant must still rise well past the probe cap eventually).
        c = AdaptivePrefillController(target_ms=40, token_ms=0.02)
        now = 0.0
        grants = []
        for step in range(6):
            b = c.begin(now, 4, 2048, {"long"}, running_prefill_ids={"long"})
            grant = b.limit("long", 100000, 0)
            grants.append(grant)
            b.admit("long", grant, 0)
            c.commit(step, b, {"long": grant}, {"long": 0}, 4, now)
            device_ms = 5.0 + 4 * 1.0 + 0.1 * grant  # true cost: 0.1 ms/token
            c.complete(step, device_ms)
            now += device_ms / 1000
            self.assertLess(device_ms, 65.0, f"step {step} overshot target too far")
        self.assertGreater(max(grants), 128, "calibration never lifted")

    def test_decode_batch_overhead_is_not_multiplied_by_population(self):
        c = AdaptivePrefillController()
        for step, count in enumerate((1, 8, 4)):
            b = c.begin(step, count, 1000, set())
            c.commit(step, b, {}, {}, count, step)
            c.complete(step, 14.76 + 0.53 * count)
        b = c.begin(4, 16, 1000, {"a"})
        self.assertGreater(b.limit("a", 1000, 0), 0)

    def test_isolated_prefill_spike_does_not_poison_marginal_cost(self):
        c = AdaptivePrefillController()
        b = c.begin(0, 1, 1000, set())
        c.commit(0, b, {}, {}, 1, 0)
        c.complete(0, 15.29)
        for step, elapsed in enumerate((163.6, 21.76, 21.76), 1):
            b = c.begin(step, 0, 1000, {"a"})
            c.commit(step, b, {"a": 100}, {"a": 0}, 0, step)
            c.complete(step, elapsed)
        b = c.begin(4, 0, 1000, {"a", "b", "c", "d"})
        self.assertGreaterEqual(b.limit("a", 1000, 0), 32)

    def test_zero_fixed_overhead_still_learns_prefill_cost(self):
        c = AdaptivePrefillController()
        for step, count in enumerate((1, 8)):
            b = c.begin(step, count, 1000, set())
            c.commit(step, b, {}, {}, count, step)
            c.complete(step, 0.5 * count)
        for step in range(2, 5):
            b = c.begin(step, 0, 1000, {"a"})
            c.commit(step, b, {"a": 100}, {"a": 0}, 0, step)
            c.complete(step, 7)
        self.assertLess(c.begin(5, 0, 1000, {"a"}).limit("a", 1000, 0), 1000)

    def test_prefill_sizes_identify_overhead_without_decode(self):
        c = AdaptivePrefillController()
        for step, count in enumerate((100, 200, 300, 100)):
            b = c.begin(step, 0, 1000, {"a"})
            c.commit(step, b, {"a": count}, {"a": 0}, 0, step)
            c.complete(step, 14.76 + 0.07 * count)
        self.assertGreater(c.step_ms, 14)
        self.assertGreater(c.token_ms, 0.02)

    def test_prefill_pipeline_is_bounded_and_releases_on_feedback(self):
        c = AdaptivePrefillController()
        for step in range(2):
            b = c.begin(step, 0, 1000, {"a"})
            count = b.limit("a", 1000, 0)
            self.assertGreater(count, 0)
            c.commit(step, b, {"a": count}, {"a": 0}, 0, step)
        self.assertEqual(c.begin(2, 0, 1000, {"a"}).limit("a", 1000, 0), 0)
        c.complete(0, None)
        self.assertGreater(c.begin(3, 0, 1000, {"a"}).limit("a", 1000, 0), 0)

    def test_fair_share_leaves_room_for_waiting_prompt(self):
        c = AdaptivePrefillController(target_ms=10, token_ms=0.1)
        b = c.begin(0, 0, 1000, {"long", "short"})
        n = b.limit("long", 1000, 0)
        b.admit("long", n, 0)
        self.assertEqual(n, 50)
        self.assertEqual(b.limit("short", 16, 0), 16)


if __name__ == "__main__":
    unittest.main()
