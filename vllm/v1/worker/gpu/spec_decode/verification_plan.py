# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified verification layout & 3-state proposal planning contracts.

Separates two orthogonal per-step concepts:
  1. `VerifyLayout` (`V_t`): how the CURRENT step's target forward, attention,
     KV cache writes, rejection sampling, and estimator grading execute.
  2. `ProposalMode` (`P_t`): what the NEXT step's drafter produces
     (`SKIP`, `CHAIN`, or `TREE`).

A host-side `ProposalSlotLedger` tracks per-slot proposal ownership
`(generation, producer_round, kind, valid_width)` so deferred scheduling or
mode transitions can never mix Tree and Chain drafts in one verification step
or reinterpret tree nodes as a linear causal chain.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar

import numpy as np

import vllm.envs as envs

# Bitmasks for DP mode legality negotiation over the existing int32 all-reduce.
MODE_BIT_SKIP = 1 << 0
MODE_BIT_CHAIN = 1 << 1
MODE_BIT_TREE = 1 << 2
ALL_MODES_MASK = MODE_BIT_SKIP | MODE_BIT_CHAIN | MODE_BIT_TREE

# Default stability controls for adaptive skip hysteresis and probe backoff.
BPS_DENOMINATOR = 10_000
DEFAULT_SWITCH_HYSTERESIS_BPS = 200  # 2.00% (1.02x)
DEFAULT_SWITCH_ENTER_STREAK = 3
DEFAULT_PROBE_INTERVAL_MIN = 32
DEFAULT_PROBE_INTERVAL_MAX = 256
DEFAULT_PROBE_WARMUP_STEPS = 2


def encode_nonneg_f32_bits(value: float) -> int:
    """Encode a finite nonnegative float as a nonnegative signed int32 bitmask.

    IEEE-754 binary32 values in `[0.0, +FLT_MAX]` have sign bit 0, so their raw
    32-bit patterns lie in `[0, 0x7f7fffff]` and pass losslessly through a
    single-writer int32 DP all-reduce column without quantization or overflow.
    """
    if not math.isfinite(value) or value <= 0.0:
        return 0
    clamped = min(float(value), float(np.finfo(np.float32).max))
    return int(struct.unpack("<i", struct.pack("<f", clamped))[0])


def decode_nonneg_f32_bits(bits: int) -> float:
    """Decode a nonnegative signed int32 IEEE-754 binary32 bit pattern."""
    raw = int(bits)
    if raw <= 0:
        return 0.0
    val = float(struct.unpack("<f", struct.pack("<i", raw))[0])
    return val if math.isfinite(val) and val > 0.0 else 0.0


class ProposalMode(IntEnum):
    """Batch-wide proposal mode produced at the end of step `t`."""

    SKIP = 0
    CHAIN = 1
    TREE = 2

    @property
    def bit(self) -> int:
        return 1 << int(self)


class VerifyLayout(IntEnum):
    """Physical verification layout executed during step `t`."""

    ORDINARY_ZERO = 0
    ORDINARY_CHAIN = 1
    TREE = 2


@dataclass(frozen=True, slots=True)
class StepVerificationPlan:
    """Immutable per-step execution plan shared across execute_model/sample_tokens."""

    verify_layout: VerifyLayout
    proposal_mode: ProposalMode
    proposal_width: int
    publish_width: int = -1
    producer_round: int = 0
    is_dp_forced_tree_zero: bool = False
    probe_mode: ProposalMode | None = None
    is_probe_verify: bool = False

    @property
    def effective_publish_width(self) -> int:
        return self.proposal_width if self.publish_width < 0 else self.publish_width

    @property
    def run_tree_verify(self) -> bool:
        return self.verify_layout == VerifyLayout.TREE

    @property
    def is_chain_verify(self) -> bool:
        return self.verify_layout == VerifyLayout.ORDINARY_CHAIN

    @property
    def skip_drafts(self) -> bool:
        return self.proposal_mode == ProposalMode.SKIP or self.proposal_width <= 0


def parse_forced_proposal_mode(raw: str | None = None) -> ProposalMode | None:
    """Optional diagnostic/ablation override via `VLLM_SPEC_DECODE_MODE`."""
    if raw is None:
        raw = envs.VLLM_SPEC_DECODE_MODE
    raw = raw.strip().lower()
    if not raw or raw == "auto":
        return None
    mapping = {
        "skip": ProposalMode.SKIP,
        "chain": ProposalMode.CHAIN,
        "tree": ProposalMode.TREE,
    }
    if raw not in mapping:
        raise ValueError(
            f"Invalid VLLM_SPEC_DECODE_MODE={raw!r}; expected one of "
            "'auto', 'tree', 'chain', 'skip'."
        )
    return mapping[raw]


class ProposalSlotLedger:
    """Host-side per-slot ledger tracking pending proposal ownership.

    Invariant:
      Every coordinated serving round publishes at most one batch-wide
      `ProposalMode`. On the next step, only non-prefilling slots whose
      `(producer_round, kind)` match the immediately preceding completed round
      are admitted, guaranteeing homogeneous verification layouts even under
      deferred scheduling, preemption, or slot reuse.
    """

    def __init__(self, max_num_reqs: int, *, strict_round_check: bool = False) -> None:
        self.max_num_reqs = max(1, int(max_num_reqs))
        self.strict_round_check = bool(strict_round_check)
        self.generation = np.zeros(self.max_num_reqs, dtype=np.int64)
        self.producer_round = np.full(self.max_num_reqs, -1, dtype=np.int64)
        self.kind = np.full(self.max_num_reqs, int(ProposalMode.SKIP), dtype=np.int8)
        self.valid_width = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.last_completed_round: int = 0
        self.last_completed_kind: ProposalMode = ProposalMode.SKIP

    def reset_slot(self, req_idx: int) -> None:
        self.generation[req_idx] += 1
        self.producer_round[req_idx] = -1
        self.kind[req_idx] = int(ProposalMode.SKIP)
        self.valid_width[req_idx] = 0

    def invalidate_all(self) -> None:
        self.generation += 1
        self.producer_round.fill(-1)
        self.kind.fill(int(ProposalMode.SKIP))
        self.valid_width.fill(0)
        self.last_completed_kind = ProposalMode.SKIP

    def publish(
        self,
        slots: np.ndarray,
        producer_round: int,
        kind: ProposalMode,
        valid_widths: np.ndarray,
    ) -> None:
        """Record the proposal published at the end of `producer_round`."""
        idx = np.asarray(slots, dtype=np.intp).ravel()
        if idx.size == 0:
            self.last_completed_round = int(producer_round)
            self.last_completed_kind = ProposalMode(kind)
            return
        raw_widths = np.asarray(valid_widths, dtype=np.int32).ravel()
        if raw_widths.size < idx.size:
            raise ValueError(
                f"valid_widths length ({raw_widths.size}) < slots length ({idx.size})."
            )
        widths = np.maximum(0, raw_widths[: idx.size])
        self.last_completed_round = int(producer_round)
        self.last_completed_kind = ProposalMode(kind)
        if kind == ProposalMode.SKIP:
            widths.fill(0)
        self.producer_round[idx] = int(producer_round)
        self.valid_width[idx] = widths
        slot_kinds = np.where(widths > 0, int(kind), int(ProposalMode.SKIP)).astype(
            np.int8
        )
        self.kind[idx] = slot_kinds

    def compute_eligible(
        self,
        slots: np.ndarray,
        raw_scheduled_drafts: np.ndarray,
        is_prefilling: np.ndarray,
        *,
        default_kind: ProposalMode = ProposalMode.TREE,
    ) -> tuple[np.ndarray, VerifyLayout]:
        """Return `(eligible_drafts_per_req, incoming_verify_layout)`.

        When `strict_round_check` is True, only slots stamped in
        `last_completed_round` with `last_completed_kind` are admitted.
        """
        idx = np.asarray(slots, dtype=np.intp)
        raw = np.maximum(0, np.asarray(raw_scheduled_drafts, dtype=np.int32))
        prefill = np.asarray(is_prefilling, dtype=bool)
        if idx.size == 0:
            return np.zeros(0, dtype=np.int32), VerifyLayout.ORDINARY_ZERO

        if not self.strict_round_check and self.last_completed_round == 0:
            eligible = np.where(prefill, 0, raw).astype(np.int32)
            if not np.any(eligible > 0):
                return eligible, VerifyLayout.ORDINARY_ZERO
            layout = (
                VerifyLayout.TREE
                if default_kind == ProposalMode.TREE
                else VerifyLayout.ORDINARY_CHAIN
            )
            return eligible, layout

        active_kind = self.last_completed_kind
        if self.last_completed_round <= 0 or active_kind == ProposalMode.SKIP:
            return np.zeros(idx.size, dtype=np.int32), VerifyLayout.ORDINARY_ZERO

        same_round = self.producer_round[idx] == self.last_completed_round
        same_kind = self.kind[idx] == int(active_kind)
        avail = self.valid_width[idx]
        ok = (~prefill) & same_round & same_kind & (avail > 0) & (raw > 0)
        eligible = np.where(ok, np.minimum(raw, avail), 0).astype(np.int32)
        if not np.any(eligible > 0):
            return eligible, VerifyLayout.ORDINARY_ZERO
        layout = (
            VerifyLayout.TREE
            if active_kind == ProposalMode.TREE
            else VerifyLayout.ORDINARY_CHAIN
        )
        return eligible, layout


@dataclass(frozen=True, slots=True)
class DPModeForecast:
    """Rank-local forecast packet carried in the existing int32 DP all-reduce.

    Expected token yields (`y_*`) and latencies in ms (`w_*`) are packed as
    nonnegative IEEE-754 float32 bit patterns in single-writer int32 columns,
    decoded and compared via exact dyadic rationals (`fractions.Fraction`).
    """

    NUM_WIRE_FIELDS: ClassVar[int] = 9

    is_active_demand: int  # 0 or 1
    legal_mode_mask: int  # bitmask of ProposalMode.bit
    y_skip_bits: int
    y_chain_bits: int
    y_tree_bits: int
    w_skip_bits: int
    w_chain_bits: int
    w_tree_bits: int
    probe_request: int = -1  # -1 none, else ProposalMode value

    def y_for(self, mode: ProposalMode) -> float:
        if mode == ProposalMode.SKIP:
            return decode_nonneg_f32_bits(self.y_skip_bits)
        if mode == ProposalMode.CHAIN:
            return decode_nonneg_f32_bits(self.y_chain_bits)
        return decode_nonneg_f32_bits(self.y_tree_bits)

    def w_for(self, mode: ProposalMode) -> float:
        if mode == ProposalMode.SKIP:
            return decode_nonneg_f32_bits(self.w_skip_bits)
        if mode == ProposalMode.CHAIN:
            return decode_nonneg_f32_bits(self.w_chain_bits)
        return decode_nonneg_f32_bits(self.w_tree_bits)

    def to_int32_tuple(self) -> tuple[int, ...]:
        return (
            int(self.is_active_demand),
            int(self.legal_mode_mask),
            int(self.y_skip_bits),
            int(self.y_chain_bits),
            int(self.y_tree_bits),
            int(self.w_skip_bits),
            int(self.w_chain_bits),
            int(self.w_tree_bits),
            int(self.probe_request),
        )

    @classmethod
    def from_int32_rows(cls, rows: list[list[int]], col: int) -> DPModeForecast:
        return cls(
            is_active_demand=rows[0][col],
            legal_mode_mask=rows[1][col],
            y_skip_bits=rows[2][col],
            y_chain_bits=rows[3][col],
            y_tree_bits=rows[4][col],
            w_skip_bits=rows[5][col],
            w_chain_bits=rows[6][col],
            w_tree_bits=rows[7][col],
            probe_request=rows[8][col],
        )

    @staticmethod
    def encode_y(expected_tokens: float) -> int:
        return encode_nonneg_f32_bits(expected_tokens)

    @staticmethod
    def encode_w(ms: float) -> int:
        return encode_nonneg_f32_bits(ms)

    @classmethod
    def neutral(
        cls,
        *,
        legal_mode_mask: int = ALL_MODES_MASK,
        w_skip_ms: float = 0.0,
        w_chain_ms: float = 0.0,
        w_tree_ms: float = 0.0,
    ) -> DPModeForecast:
        return cls(
            is_active_demand=0,
            legal_mode_mask=int(legal_mode_mask),
            y_skip_bits=0,
            y_chain_bits=0,
            y_tree_bits=0,
            w_skip_bits=cls.encode_w(w_skip_ms),
            w_chain_bits=cls.encode_w(w_chain_ms),
            w_tree_bits=cls.encode_w(w_tree_ms),
            probe_request=-1,
        )


@dataclass(slots=True)
class ModePolicyState:
    """Replicated deterministic hysteresis & exploration state across DP ranks."""

    incumbent: ProposalMode = ProposalMode.TREE
    challenger: ProposalMode | None = None
    challenger_streak: int = 0
    steps_in_incumbent: int = 0
    probe_interval: int = DEFAULT_PROBE_INTERVAL_MIN
    probe_hold_mode: ProposalMode | None = None
    probe_hold_steps: int = 0
    probe_warmup_steps: int = 0
    probe_cursor: int = 0
    cold_probed_mask: int = 0
    serving_round: int = 0
    prev_incumbent: ProposalMode | None = None
    just_probed_mode: ProposalMode | None = None
    just_probed_is_periodic: bool = False

    def reset_for_incumbent(self, mode: ProposalMode) -> None:
        self.prev_incumbent = self.incumbent
        self.incumbent = mode
        self.challenger = None
        self.challenger_streak = 0
        self.steps_in_incumbent = 0
        self.probe_hold_mode = None
        self.probe_hold_steps = 0
        self.just_probed_mode = None
        self.just_probed_is_periodic = False


PROBE_REQUEST_DOMINATED = -2
PROBE_REQUEST_COLD_OFFSET = 16


_W_FALLBACK_DENOM = 1_000_000
_W_FALLBACK_SCALED = 1 << 149


def _f32_bits_to_scaled_int(bits: int) -> int:
    """Convert a nonnegative finite float32 bit pattern to exact `2^-149` units."""
    raw = int(bits)
    if raw <= 0 or raw >= 0x7F800000:
        return 0
    exp = (raw >> 23) & 0xFF
    frac = raw & 0x7FFFFF
    if exp == 0:
        return frac
    return (0x800000 | frac) << (exp - 1)


def _aggregate_group_metrics(
    forecasts: list[DPModeForecast],
    legal_modes: list[ProposalMode],
) -> tuple[dict[ProposalMode, int], dict[ProposalMode, int]]:
    """Aggregate exact integer `Y = sum(active)` and `W = max(all live)` per mode.

    `Y` is represented in exact units of `2^-149`; `W` is represented in exact
    units of `2^-149 / 1_000_000` so the zero-latency fallback `1e-6` is exact
    and cross-products `Y_a * W_b` are bit-identical to `fractions.Fraction`.
    """
    group_y: dict[ProposalMode, int] = {}
    group_w: dict[ProposalMode, int] = {}
    for m in legal_modes:
        y_sum = 0
        w_max_bits = 0
        if m == ProposalMode.SKIP:
            for f in forecasts:
                if f.is_active_demand:
                    y_sum += _f32_bits_to_scaled_int(f.y_skip_bits)
                wb = int(f.w_skip_bits)
                if 0 < wb < 0x7F800000 and wb > w_max_bits:
                    w_max_bits = wb
        elif m == ProposalMode.CHAIN:
            for f in forecasts:
                if f.is_active_demand:
                    y_sum += _f32_bits_to_scaled_int(f.y_chain_bits)
                wb = int(f.w_chain_bits)
                if 0 < wb < 0x7F800000 and wb > w_max_bits:
                    w_max_bits = wb
        else:
            for f in forecasts:
                if f.is_active_demand:
                    y_sum += _f32_bits_to_scaled_int(f.y_tree_bits)
                wb = int(f.w_tree_bits)
                if 0 < wb < 0x7F800000 and wb > w_max_bits:
                    w_max_bits = wb
        group_y[m] = y_sum
        group_w[m] = (
            _f32_bits_to_scaled_int(w_max_bits) * _W_FALLBACK_DENOM
            if w_max_bits > 0
            else _W_FALLBACK_SCALED
        )
    return group_y, group_w


def _fire_exploration_probe(
    policy_state: ModePolicyState,
    probe_target: ProposalMode,
    *,
    advance_backoff: bool = True,
) -> tuple[ProposalMode, ProposalMode]:
    """Commit one pipeline-aware 2-step calibration probe with exponential backoff.

    Round `r` drafts with `probe_target`; round `r+1` (`probe_hold_steps=1`)
    verifies round `r`'s drafts, triggers damped estimator calibration, and
    drafts once more with post-refit predictions before `probe_warmup_steps`
    waits for the landed snapshot.
    """
    policy_state.steps_in_incumbent = 0
    if advance_backoff:
        policy_state.probe_interval = min(
            policy_state.probe_interval * 2, DEFAULT_PROBE_INTERVAL_MAX
        )
    is_skip_probe = probe_target == ProposalMode.SKIP
    policy_state.probe_hold_mode = None if is_skip_probe else probe_target
    policy_state.probe_hold_steps = 0 if is_skip_probe else 1
    policy_state.probe_warmup_steps = DEFAULT_PROBE_WARMUP_STEPS
    policy_state.just_probed_mode = None if is_skip_probe else probe_target
    policy_state.just_probed_is_periodic = (
        False if is_skip_probe else bool(advance_backoff)
    )
    policy_state.challenger = None
    policy_state.challenger_streak = 0
    return probe_target, probe_target


def _decode_mode_probe_request(raw: int) -> tuple[ProposalMode | None, bool]:
    """Decode `(mode, is_bank_cold)` from `DPModeForecast.probe_request`."""
    if raw >= PROBE_REQUEST_COLD_OFFSET:
        base = raw - PROBE_REQUEST_COLD_OFFSET
        if base in (int(ProposalMode.CHAIN), int(ProposalMode.TREE)):
            return ProposalMode(base), True
        return None, False
    if raw in (int(ProposalMode.CHAIN), int(ProposalMode.TREE)):
        return ProposalMode(raw), False
    return None, False


def _maybe_commit_hysteresis_switch(
    policy_state: ModePolicyState,
    best_mode: ProposalMode,
    group_y: dict[ProposalMode, int],
    group_w: dict[ProposalMode, int],
    hysteresis_bps: int,
    enter_streak: int,
    *,
    total_y_skip_scaled: int = 0,
) -> ProposalMode:
    """Confirm mode switch only after clearing hysteresis margin for `enter_streak`."""
    inc = policy_state.incumbent
    just_probed = policy_state.just_probed_mode
    just_probed_is_periodic = policy_state.just_probed_is_periodic
    policy_state.just_probed_mode = None
    policy_state.just_probed_is_periodic = False
    if best_mode == inc:
        policy_state.challenger = None
        policy_state.challenger_streak = 0
        return inc
    # y_best / w_best > (1 + hysteresis_bps / 10000) * y_inc / w_inc
    hyst = max(0, int(hysteresis_bps))
    lhs_hyst = BPS_DENOMINATOR * group_y[best_mode] * group_w[inc]
    rhs_hyst = (BPS_DENOMINATOR + hyst) * group_y[inc] * group_w[best_mode]
    if lhs_hyst > rhs_hyst:
        if policy_state.challenger == best_mode:
            policy_state.challenger_streak += 1
        else:
            policy_state.challenger = best_mode
            policy_state.challenger_streak = 1
        # Right after a freshly landed calibration probe, commit immediately on
        # a decisive margin (> 2x hysteresis) without paying 3 wasted steps.
        # On steady-state periodic probes with tiny batches (`B < 4`), require
        # the full `enter_streak` so single-token variance never causes a 1-step
        # false switch.
        allow_decisive = (
            not just_probed_is_periodic or total_y_skip_scaled >= 4 * _W_FALLBACK_SCALED
        )
        decisive_post_probe = (
            allow_decisive
            and just_probed == best_mode
            and lhs_hyst
            > (BPS_DENOMINATOR + 2 * hyst) * group_y[inc] * group_w[best_mode]
        )
        if decisive_post_probe or policy_state.challenger_streak >= max(
            1, int(enter_streak)
        ):
            # Only treat a rapid bounce (< DEFAULT_PROBE_INTERVAL_MIN steady
            # incumbent steps) as crossover flip-flop oscillation; legitimate
            # workload shifts (e.g. Low-C -> High-C -> Low-C after steady runs)
            # reset probe_interval so future waves still calibrate cleanly.
            was_flip_flop = (
                policy_state.prev_incumbent == best_mode
                and policy_state.steps_in_incumbent < DEFAULT_PROBE_INTERVAL_MIN
            )
            prev_interval = policy_state.probe_interval
            policy_state.reset_for_incumbent(best_mode)
            if was_flip_flop:
                # Dampen A->B->A crossover oscillation instead of resetting to 32.
                policy_state.probe_interval = min(
                    max(prev_interval * 2, DEFAULT_PROBE_INTERVAL_MIN * 2),
                    DEFAULT_PROBE_INTERVAL_MAX,
                )
            else:
                policy_state.probe_interval = DEFAULT_PROBE_INTERVAL_MIN
            return best_mode
    else:
        policy_state.challenger = None
        policy_state.challenger_streak = 0
    return inc


def resolve_dp_mode_consensus(
    forecasts: list[DPModeForecast],
    policy_state: ModePolicyState,
    *,
    unanimous_scheduler_skip: bool = False,
    forced_mode: ProposalMode | None = None,
    hysteresis_bps: int = DEFAULT_SWITCH_HYSTERESIS_BPS,
    enter_streak: int = DEFAULT_SWITCH_ENTER_STREAK,
) -> tuple[ProposalMode, ProposalMode | None]:
    """Deterministically resolve group `ProposalMode` across all live ranks.

    Returns `(agreed_mode, probe_mode_if_exploring)` and updates `policy_state`
    identically on every live rank using exact wide-integer cross-products.
    """
    policy_state.serving_round += 1
    if not forecasts:
        return ProposalMode.SKIP, None

    legal_mask = ALL_MODES_MASK
    for f in forecasts:
        legal_mask &= int(f.legal_mode_mask)
    if legal_mask == 0:
        legal_mask = MODE_BIT_SKIP

    if unanimous_scheduler_skip or not any(f.is_active_demand for f in forecasts):
        policy_state.probe_hold_mode = None
        policy_state.probe_hold_steps = 0
        return ProposalMode.SKIP, None

    if forced_mode is not None and (legal_mask & forced_mode.bit):
        policy_state.incumbent = forced_mode
        policy_state.challenger = None
        policy_state.challenger_streak = 0
        policy_state.probe_hold_mode = None
        policy_state.probe_hold_steps = 0
        return forced_mode, None

    legal_modes = [
        m
        for m in (ProposalMode.TREE, ProposalMode.CHAIN, ProposalMode.SKIP)
        if legal_mask & m.bit
    ]
    if len(legal_modes) == 1:
        only = legal_modes[0]
        policy_state.incumbent = only
        policy_state.challenger = None
        policy_state.challenger_streak = 0
        policy_state.probe_hold_mode = None
        policy_state.probe_hold_steps = 0
        return only, None

    # Ensure incumbent is legal; otherwise adopt the highest-rate legal mode
    # (tie-breaking TREE > CHAIN > SKIP) so stripping a mode such as SKIP never
    # forces a blind jump to an inferior mode.
    group_y: dict[ProposalMode, int] | None = None
    group_w: dict[ProposalMode, int] | None = None
    if policy_state.incumbent not in legal_modes:
        group_y, group_w = _aggregate_group_metrics(forecasts, legal_modes)
        best_legal = legal_modes[0]
        for cand in legal_modes[1:]:
            if (
                group_y[cand] * group_w[best_legal]
                > group_y[best_legal] * group_w[cand]
            ):
                best_legal = cand
        policy_state.reset_for_incumbent(best_legal)

    # Second round of a pipeline-aware calibration probe: hold the probed mode
    # through its verify-grade-refit cycle so post-refit calibrated predictions
    # populate the confidence ring before returning to incumbent comparison.
    # Return `(hold_mode, None)` so `_verify_probe_pending` is NOT re-armed for
    # the post-hold step, and consume one warmup tick so exactly one post-hold
    # round lets the calibrated ring copy land before hysteresis resumes.
    if policy_state.probe_hold_steps > 0:
        hold_mode = policy_state.probe_hold_mode
        if hold_mode is not None and hold_mode in legal_modes:
            policy_state.probe_hold_steps -= 1
            if policy_state.probe_hold_steps <= 0:
                policy_state.probe_hold_mode = None
            if policy_state.probe_warmup_steps > 0:
                policy_state.probe_warmup_steps -= 1
            return hold_mode, None
        policy_state.probe_hold_mode = None
        policy_state.probe_hold_steps = 0

    if group_y is None or group_w is None:
        group_y, group_w = _aggregate_group_metrics(forecasts, legal_modes)

    # Exact integer comparison: mode a beats mode b iff y_a * w_b > y_b * w_a.
    # Tie-break order: incumbent > TREE > CHAIN > SKIP.
    inc = policy_state.incumbent
    best_mode = inc
    for cand in legal_modes:
        if cand == best_mode:
            continue
        if group_y[cand] * group_w[best_mode] > group_y[best_mode] * group_w[cand]:
            best_mode = cand

    # Warmup window right after an exploration probe lets the fresh calibrated
    # snapshot land before re-evaluating hysteresis.
    if policy_state.probe_warmup_steps > 0:
        policy_state.probe_warmup_steps -= 1
        return inc, None

    # Symmetric bidirectional exploration across all legal non-SKIP alternatives:
    # 1) Cold-start calibration probe fires first for any unprobed alternative.
    # 2) Hysteresis switch runs BEFORE steady-state periodic exploration so a
    #    periodic probe never preempts an active streak or imminent switch.
    # 3) Steady-state periodic exploration skips when every active rank reports
    #    that even 100%-acceptance rate_ub cannot beat the incumbent.
    alternatives = [m for m in legal_modes if m != inc and m != ProposalMode.SKIP]
    requested: list[ProposalMode] = []
    if alternatives:
        req_set: set[ProposalMode] = set()
        bank_cold_set: set[ProposalMode] = set()
        for f in forecasts:
            if not f.is_active_demand:
                continue
            req_mode, is_bank_cold = _decode_mode_probe_request(int(f.probe_request))
            if req_mode is not None and req_mode in alternatives:
                req_set.add(req_mode)
                if is_bank_cold:
                    bank_cold_set.add(req_mode)
        requested = sorted(req_set)
        cold_targets = [
            m
            for m in requested
            if (policy_state.cold_probed_mask & m.bit) == 0 or m in bank_cold_set
        ]
        if cold_targets and (
            policy_state.challenger_streak == 0 or best_mode in cold_targets
        ):
            probe_target = cold_targets[0]
            policy_state.cold_probed_mask |= probe_target.bit
            return _fire_exploration_probe(
                policy_state, probe_target, advance_backoff=False
            )

    skip_requested = (
        ProposalMode.SKIP in legal_modes
        and inc != ProposalMode.SKIP
        and any(
            f.is_active_demand and f.probe_request == int(ProposalMode.SKIP)
            for f in forecasts
        )
    )
    if (
        skip_requested
        and (policy_state.cold_probed_mask & ProposalMode.SKIP.bit) == 0
        and (policy_state.challenger_streak == 0 or best_mode == ProposalMode.SKIP)
    ):
        policy_state.cold_probed_mask |= ProposalMode.SKIP.bit
        return _fire_exploration_probe(
            policy_state, ProposalMode.SKIP, advance_backoff=False
        )

    total_y_skip_scaled = sum(
        _f32_bits_to_scaled_int(f.y_skip_bits) for f in forecasts if f.is_active_demand
    )
    agreed = _maybe_commit_hysteresis_switch(
        policy_state,
        best_mode,
        group_y,
        group_w,
        hysteresis_bps,
        enter_streak,
        total_y_skip_scaled=total_y_skip_scaled,
    )
    if agreed != inc:
        return agreed, None

    can_explore_skip = ProposalMode.SKIP in legal_modes and inc != ProposalMode.SKIP
    if (alternatives or can_explore_skip) and policy_state.challenger_streak == 0:
        active_forecasts = [f for f in forecasts if f.is_active_demand]
        all_dominated = bool(active_forecasts) and all(
            int(f.probe_request) == PROBE_REQUEST_DOMINATED for f in active_forecasts
        )
        policy_state.steps_in_incumbent += 1
        if (
            skip_requested
            and policy_state.steps_in_incumbent >= policy_state.probe_interval
        ):
            return _fire_exploration_probe(
                policy_state, ProposalMode.SKIP, advance_backoff=True
            )
        if alternatives:
            eff_interval = (
                DEFAULT_PROBE_INTERVAL_MIN if requested else policy_state.probe_interval
            )
            if not all_dominated and policy_state.steps_in_incumbent >= eff_interval:
                if requested:
                    probe_target = requested[0]
                else:
                    probe_target = alternatives[
                        policy_state.probe_cursor % len(alternatives)
                    ]
                    policy_state.probe_cursor += 1
                return _fire_exploration_probe(policy_state, probe_target)
    elif not alternatives and not can_explore_skip:
        policy_state.steps_in_incumbent = 0

    return agreed, None
