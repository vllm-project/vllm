# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Markov and renewal scheduling policy solver for dual-clock execution.

Selects between GPU-autonomous conditional execution (`WHILE` + `IF` graphs)
and static monolithic periodic macro-graphs over empirically measured local
and global stage latency curves (`StageCostCurve`).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class StageCostCurve:
    """Empirical stage latency table `table_ms[0..max_rows]` in milliseconds."""

    table_ms: tuple[float, ...]

    @property
    def max_rows(self) -> int:
        return len(self.table_ms) - 1

    def cost(self, rows: int) -> float:
        """Return stage latency in ms for `rows` active slots (`0.0` at `rows <= 0`)."""
        if rows <= 0:
            return 0.0
        if rows <= self.max_rows:
            return self.table_ms[rows]
        slope = (self.table_ms[-1] - self.table_ms[max(1, self.max_rows // 2)]) / max(
            1, self.max_rows - max(1, self.max_rows // 2)
        )
        return self.table_ms[-1] + max(0.0, slope) * (rows - self.max_rows)

    @classmethod
    def from_affine(
        cls, delta_ms: float, beta_ms: float, max_rows: int
    ) -> "StageCostCurve":
        """Construct an affine cost curve `delta_ms + beta_ms * rows`."""
        vals = [0.0] + [float(delta_ms + beta_ms * r) for r in range(1, max_rows + 1)]
        return cls(tuple(vals))

    @classmethod
    def from_points(
        cls,
        widths: Sequence[int],
        latencies_ms: Sequence[float],
        max_rows: int,
        bucket_step: bool = False,
    ) -> "StageCostCurve":
        """Build a dense integer table `0..max_rows` from measured `(width, ms)` pairs.

        When `bucket_step` is True, intermediate counts round up to the smallest
        measured
        covering bucket (matching CUDA-graph bucket dispatch); otherwise piecewise-
        linear
        interpolation is used between measured widths and linear least-squares above
        them.
        """
        if len(widths) != len(latencies_ms) or not widths:
            raise ValueError(
                "widths and latencies_ms must be non-empty sequences of equal length"
            )
        pairs = sorted(
            (int(w), float(t)) for w, t in zip(widths, latencies_ms) if int(w) > 0
        )
        ws = np.array([p[0] for p in pairs], dtype=np.float64)
        ts = np.array([p[1] for p in pairs], dtype=np.float64)
        slope = (
            float(np.polyfit(ws[-min(len(ws), 4) :], ts[-min(len(ts), 4) :], 1)[0])
            if len(ws) >= 2
            else 0.0
        )
        slope = max(0.0, slope)

        table = [0.0] * (max_rows + 1)
        for r in range(1, max_rows + 1):
            if r <= ws[-1]:
                if bucket_step:
                    idx = int(np.searchsorted(ws, r, side="left"))
                    table[r] = float(ts[idx])
                else:
                    table[r] = float(np.interp(r, ws, ts))
            else:
                table[r] = float(ts[-1] + slope * (r - ws[-1]))
        return cls(tuple(table))


@dataclass(frozen=True, slots=True)
class SchedulePlan:
    """Stationary performance prediction and chosen knobs for a dual-clock policy."""

    policy: str
    tau: int
    event_cap: int
    threshold_k: int
    monolithic: bool
    bytes_per_sec: float
    ms_per_byte: float
    step_stretch: float
    mean_global_batch: float
    global_fire_rate: float


def _binomial_pmf_matrix(max_n: int, prob: float) -> np.ndarray:
    """Return `pmf[n, k] = P(Binomial(n, prob) == k)` for `0 <= n, k <= max_n`."""
    p = min(max(float(prob), 0.0), 1.0)
    pmf = np.zeros((max_n + 1, max_n + 1), dtype=np.float64)
    pmf[0, 0] = 1.0
    for n in range(1, max_n + 1):
        pmf[n, :n] += (1.0 - p) * pmf[n - 1, :n]
        pmf[n, 1 : n + 1] += p * pmf[n - 1, :n]
    return pmf


def _poisson_binomial_pmf(hit_probs: np.ndarray) -> np.ndarray:
    """Return exact Poisson-Binomial PMF over `hit_probs` in `O(B^2)` time."""
    n = int(hit_probs.shape[0])
    pmf = np.zeros(n + 1, dtype=np.float64)
    pmf[0] = 1.0
    for i in range(n):
        p_i = float(hit_probs[i])
        pmf[1 : i + 2] = pmf[1 : i + 2] * (1.0 - p_i) + pmf[0 : i + 1] * p_i
        pmf[0] *= 1.0 - p_i
    return pmf


def _stationary_distribution(trans: np.ndarray) -> np.ndarray:
    """Compute unique stationary distribution `pi` of an ergodic finite Markov matrix
    `trans`.
    """
    n = trans.shape[0]
    if n == 1:
        return np.ones(1, dtype=np.float64)
    if n > 160:
        # Fast power iteration for large 2D (backlog, age) chains avoids O(N^3) dense
        # solve.
        pi = np.full(n, 1.0 / n, dtype=np.float64)
        for _ in range(120):
            nxt = pi @ trans
            if float(np.abs(nxt - pi).max()) < 1e-11:
                pi = nxt
                break
            pi = nxt
        pi = np.maximum(pi, 0.0)
        total = float(pi.sum())
        return pi / total if total > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)
    a = trans.T - np.eye(n, dtype=np.float64)
    a -= 1e-13 * np.eye(n, dtype=np.float64)
    a[-1, :] = 1.0
    b = np.zeros(n, dtype=np.float64)
    b[-1] = 1.0
    pi = np.linalg.solve(a, b)
    pi = np.maximum(pi, 0.0)
    total = float(pi.sum())
    return pi / total if total > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)


def evaluate_periodic_policy(
    batch_size: int,
    boundary_prob: float,
    tau: int,
    event_cap: int,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    monolithic: bool = True,
    engine_step_ms: float = 0.04,
    gated_sync_ms: float = 0.005,
) -> SchedulePlan:
    """Compute exact stationary metrics of `P(tau, E)` via its `(B + 1)`-state backlog
    chain.
    """
    b = max(1, int(batch_size))
    t = max(1, int(tau))
    cap = max(1, min(int(event_cap), b))
    p = min(max(float(boundary_prob), 1e-6), 1.0 - 1e-6)

    q_stay = (1.0 - p) ** t
    p_hit = 1.0 - q_stay
    mean_pre_bytes = (
        ((1.0 - p) / p - (t * q_stay) / p_hit) if p_hit > 1e-12 else float(t)
    )

    binom = _binomial_pmf_matrix(b, p_hit)
    trans = np.zeros((b + 1, b + 1), dtype=np.float64)
    exp_bytes = np.zeros(b + 1, dtype=np.float64)
    exp_ms = np.zeros(b + 1, dtype=np.float64)
    exp_serviced = np.zeros(b + 1, dtype=np.float64)
    exp_fires = np.zeros(b + 1, dtype=np.float64)

    base_loc_ms = t * loc_curve.cost(b) + engine_step_ms
    mono_glob_ms = glob_curve.cost(cap)

    glob_costs = np.array(
        [0.0] + [glob_curve.cost(r) for r in range(1, cap + 1)], dtype=np.float64
    )
    for q in range(b + 1):
        n_free = b - q
        probs = binom[n_free, : n_free + 1]
        xs = np.arange(n_free + 1, dtype=np.int64)
        us = q + xs
        ys = np.minimum(us, cap)
        q_nexts = us - ys
        np.add.at(trans[q], q_nexts, probs)

        bytes_vec = (n_free - xs) * t + xs * mean_pre_bytes + ys
        exp_bytes[q] = float(probs @ bytes_vec)
        exp_serviced[q] = float(probs @ ys)
        if monolithic:
            exp_ms[q] = base_loc_ms + mono_glob_ms
            exp_fires[q] = 1.0
        else:
            fire_mask = ys > 0
            step_ms_vec = base_loc_ms + gated_sync_ms + glob_costs[ys]
            exp_ms[q] = float(probs @ step_ms_vec)
            exp_fires[q] = float(probs[fire_mask].sum()) if np.any(fire_mask) else 0.0

    pi = _stationary_distribution(trans)
    mean_bytes = max(float(pi @ exp_bytes), 1e-9)
    mean_ms = max(float(pi @ exp_ms), 1e-9)
    mean_serviced = float(pi @ exp_serviced)
    mean_fires = float(pi @ exp_fires)

    ms_per_byte = mean_ms / mean_bytes
    bytes_per_sec = 1000.0 / ms_per_byte
    stretch = (b * t) / mean_bytes
    mean_glob_batch = mean_serviced / max(mean_fires, 1e-9)
    fire_rate = mean_fires / t

    return SchedulePlan(
        policy="periodic",
        tau=t,
        event_cap=cap,
        threshold_k=0,
        monolithic=monolithic,
        bytes_per_sec=bytes_per_sec,
        ms_per_byte=ms_per_byte,
        step_stretch=stretch,
        mean_global_batch=mean_glob_batch,
        global_fire_rate=fire_rate,
    )


def solve_periodic_schedule(
    batch_size: int,
    boundary_prob: float,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    candidate_caps: Sequence[int] | None = None,
    max_tau: int = 8,
    max_stretch: float = 1.35,
    mono_min_batch: int = 4,
    engine_step_ms: float = 0.04,
    gated_sync_ms: float = 0.005,
) -> SchedulePlan:
    """Find optimal `(tau*, E*)` over empirical latency tables under `step_stretch <=
    max_stretch`.
    """
    b = max(1, int(batch_size))
    caps = sorted({min(b, max(1, int(c))) for c in (candidate_caps or range(1, b + 1))})
    if b not in caps:
        caps.append(b)
    allow_mono = b >= mono_min_batch
    modes = (True,) if allow_mono else (False,)

    best: SchedulePlan | None = None
    fallback: SchedulePlan | None = None
    for t in range(1, max(1, int(max_tau)) + 1):
        for cap in caps:
            for mono in modes:
                plan = evaluate_periodic_policy(
                    batch_size=b,
                    boundary_prob=boundary_prob,
                    tau=t,
                    event_cap=cap,
                    loc_curve=loc_curve,
                    glob_curve=glob_curve,
                    monolithic=mono,
                    engine_step_ms=engine_step_ms,
                    gated_sync_ms=gated_sync_ms,
                )
                if fallback is None or (plan.step_stretch, -plan.bytes_per_sec) < (
                    fallback.step_stretch,
                    -fallback.bytes_per_sec,
                ):
                    fallback = plan
                if plan.step_stretch <= max_stretch and (
                    best is None or plan.bytes_per_sec > best.bytes_per_sec
                ):
                    best = plan
    assert fallback is not None
    return best if best is not None else fallback


def evaluate_threshold_policy(
    batch_size: int,
    boundary_prob: float,
    threshold_k: int,
    max_staleness: int,
    event_cap: int,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    sync_ms: float = 0.0,
    engine_step_ms: float = 0.04,
    cond_kernel_ms: float = 0.005,
    fused_while: bool = False,
    shrink_local: bool = False,
    _binom: np.ndarray | None = None,
) -> SchedulePlan:
    """Compute exact stationary metrics of zero-sync threshold/conditional `(K, age_max,
    E)`.

    When `fused_while` is True, models CUDA 13 `WHILE`+`IF` conditional macro-graphs
    where
    `engine_step_ms` is amortized once per Global fire and each local tick pays only
    `loc_curve.cost(rows) + cond_kernel_ms` (zero host sync). Otherwise models 1-tick
    zero-sync (`sync_ms=0.0`) or host-synced thresholding paying `engine_step_ms +
    sync_ms`
    on every local tick.
    """
    b = max(1, int(batch_size))
    k_thr = max(1, min(int(threshold_k), b))
    t_max = max(1, int(max_staleness))
    cap = max(1, min(int(event_cap), b))
    p = min(max(float(boundary_prob), 1e-6), 1.0 - 1e-6)
    pol_name = "conditional" if fused_while else "threshold"
    tick_overhead = cond_kernel_ms if fused_while else (engine_step_ms + sync_ms)
    fire_overhead = engine_step_ms if fused_while else 0.0

    binom = _binom if _binom is not None else _binomial_pmf_matrix(b, p)
    if cap >= b:
        glob_costs = np.array(
            [0.0] + [glob_curve.cost(r) for r in range(1, b + 1)], dtype=np.float64
        )
        mass = np.zeros(k_thr, dtype=np.float64)
        mass[0] = 1.0
        tot_ticks = 0.0
        tot_bytes = 0.0
        tot_ms = 0.0
        tot_serviced = 0.0
        tot_fires = 0.0

        for step_age in range(t_max + 1):
            next_mass = np.zeros(k_thr, dtype=np.float64)
            q_range = (0,) if step_age == 0 else range(1, k_thr)
            for q in q_range:
                m_q = float(mass[q])
                if m_q == 0.0:
                    continue
                tot_ticks += m_q
                n_free = b - q
                loc_rows = n_free if shrink_local else b
                base_ms = loc_curve.cost(loc_rows) + tick_overhead
                probs = binom[n_free, : n_free + 1]
                xs = np.arange(n_free + 1, dtype=np.int64)
                us = q + xs
                if q > 0 and step_age >= t_max:
                    fire = us > 0
                else:
                    fire = (us > 0) & ((us >= k_thr) | (us == b))

                ys = np.where(fire, us, 0)
                emitted = (n_free - xs) + ys
                step_ms_vec = base_ms + np.where(
                    fire, glob_costs[ys] + fire_overhead, 0.0
                )

                tot_bytes += m_q * float(probs @ emitted)
                tot_ms += m_q * float(probs @ step_ms_vec)
                if np.any(fire):
                    f_probs = probs[fire]
                    tot_serviced += m_q * float(f_probs @ ys[fire])
                    tot_fires += m_q * float(f_probs.sum())

                cont = (~fire) & (us > 0)
                if np.any(cont):
                    np.add.at(next_mass, us[cont], m_q * probs[cont])
            mass = next_mass
            if float(mass.sum()) == 0.0:
                break

        mean_bytes = max(tot_bytes / max(tot_ticks, 1e-12), 1e-9)
        mean_ms = max(tot_ms / max(tot_ticks, 1e-12), 1e-9)
        mean_serviced = tot_serviced / max(tot_ticks, 1e-12)
        mean_fires = tot_fires / max(tot_ticks, 1e-12)
        ms_per_byte = mean_ms / mean_bytes
        return SchedulePlan(
            policy=pol_name,
            tau=1,
            event_cap=cap,
            threshold_k=k_thr,
            monolithic=fused_while,
            bytes_per_sec=1000.0 / ms_per_byte,
            ms_per_byte=ms_per_byte,
            step_stretch=b / mean_bytes,
            mean_global_batch=mean_serviced / max(mean_fires, 1e-9),
            global_fire_rate=mean_fires,
        )

    glob_costs = np.array(
        [0.0] + [glob_curve.cost(r) + fire_overhead for r in range(1, cap + 1)],
        dtype=np.float64,
    )
    max_q = b
    n_states = 1 + max_q * t_max
    trans = np.zeros((n_states, n_states), dtype=np.float64)
    exp_bytes = np.zeros(n_states, dtype=np.float64)
    exp_ms = np.zeros(n_states, dtype=np.float64)
    exp_serviced = np.zeros(n_states, dtype=np.float64)
    exp_fires = np.zeros(n_states, dtype=np.float64)

    for idx in range(n_states):
        if idx == 0:
            q, age = 0, 0
        else:
            q = (idx - 1) // t_max + 1
            age = (idx - 1) % t_max + 1
        n_free = b - q
        loc_rows = n_free if shrink_local else b
        base_ms = loc_curve.cost(loc_rows) + tick_overhead
        probs = binom[n_free, : n_free + 1]
        xs = np.arange(n_free + 1, dtype=np.int64)
        us = q + xs
        if q > 0 and age >= t_max:
            fire = us > 0
        else:
            fire = (us > 0) & ((us >= k_thr) | (us == b))
        ys = np.where(fire, np.minimum(us, cap), 0)
        q_nexts = us - ys
        age_nexts = np.where(
            q_nexts == 0,
            0,
            np.where(q > ys, min(t_max, age + 1), 1),
        )
        nxts = np.where(q_nexts == 0, 0, (q_nexts - 1) * t_max + age_nexts)
        np.add.at(trans[idx], nxts, probs)

        emitted = (n_free - xs) + ys
        exp_bytes[idx] = float(probs @ emitted)
        exp_ms[idx] = base_ms + float(probs @ glob_costs[ys])
        if np.any(fire):
            f_probs = probs[fire]
            exp_serviced[idx] = float(f_probs @ ys[fire])
            exp_fires[idx] = float(f_probs.sum())

    pi = _stationary_distribution(trans)
    mean_bytes = max(float(pi @ exp_bytes), 1e-9)
    mean_ms = max(float(pi @ exp_ms), 1e-9)
    mean_serviced = float(pi @ exp_serviced)
    mean_fires = float(pi @ exp_fires)

    ms_per_byte = mean_ms / mean_bytes
    bytes_per_sec = 1000.0 / ms_per_byte
    stretch = b / mean_bytes
    mean_glob_batch = mean_serviced / max(mean_fires, 1e-9)

    return SchedulePlan(
        policy=pol_name,
        tau=1,
        event_cap=cap,
        threshold_k=k_thr,
        monolithic=fused_while,
        bytes_per_sec=bytes_per_sec,
        ms_per_byte=ms_per_byte,
        step_stretch=stretch,
        mean_global_batch=mean_glob_batch,
        global_fire_rate=mean_fires,
    )


def solve_threshold_schedule(
    batch_size: int,
    boundary_prob: float,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    candidate_caps: Sequence[int] | None = None,
    max_staleness: int = 12,
    max_stretch: float = 1.50,
    sync_ms: float = 0.0,
    engine_step_ms: float = 0.04,
    cond_kernel_ms: float = 0.005,
    fused_while: bool = False,
) -> SchedulePlan:
    """Find optimal `(K*, E*)` maximizing throughput under stretch guard."""
    b = max(1, int(batch_size))
    cand_k = sorted(
        {
            *range(1, min(b, 16) + 1),
            *(
                k
                for k in (20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 192, 256)
                if k <= b
            ),
            b,
        }
    )
    caps = sorted({min(b, max(1, int(c))) for c in (candidate_caps or (b,))})
    if b not in caps:
        caps.append(b)
    binom = _binomial_pmf_matrix(b, boundary_prob)
    best: SchedulePlan | None = None
    fallback: SchedulePlan | None = None
    for cap in caps:
        if cap < b:
            if cap < max(1, b // 2):
                continue
            k_list = sorted({max(1, (3 * cap) // 4), max(1, cap - 4), cap})
            t_eff = min(max_staleness, 6)
        else:
            k_list = cand_k
            t_eff = max_staleness
        for k_thr in k_list:
            if k_thr > cap:
                continue
            plan = evaluate_threshold_policy(
                batch_size=b,
                boundary_prob=boundary_prob,
                threshold_k=k_thr,
                max_staleness=t_eff,
                event_cap=cap,
                loc_curve=loc_curve,
                glob_curve=glob_curve,
                sync_ms=sync_ms,
                engine_step_ms=engine_step_ms,
                cond_kernel_ms=cond_kernel_ms,
                fused_while=fused_while,
                _binom=binom,
            )
            if fallback is None or (plan.step_stretch, -plan.bytes_per_sec) < (
                fallback.step_stretch,
                -fallback.bytes_per_sec,
            ):
                fallback = plan
            if plan.step_stretch <= max_stretch and (
                best is None or plan.bytes_per_sec > best.bytes_per_sec
            ):
                best = plan
    assert fallback is not None
    return best if best is not None else fallback


def solve_conditional_schedule(
    batch_size: int,
    boundary_prob: float,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    candidate_caps: Sequence[int] | None = None,
    max_staleness: int = 12,
    max_stretch: float = 1.40,
    engine_step_ms: float = 0.075,
    cond_kernel_ms: float = 0.012,
) -> SchedulePlan:
    """Find optimal `(K*, E*)` for CUDA `WHILE`+`IF` conditional macro-graphs."""
    return solve_threshold_schedule(
        batch_size=batch_size,
        boundary_prob=boundary_prob,
        loc_curve=loc_curve,
        glob_curve=glob_curve,
        candidate_caps=candidate_caps,
        max_staleness=max_staleness,
        max_stretch=max_stretch,
        sync_ms=0.0,
        engine_step_ms=engine_step_ms,
        cond_kernel_ms=cond_kernel_ms,
        fused_while=True,
    )


def effective_stretch_limit(
    base_max_stretch: float,
    loc_ms: float,
    glob_ms: float,
    *,
    heterogeneous: bool = False,
) -> float:
    """Compute ratio-aware step-stretch ceiling from `glob_ms / loc_ms`."""
    base = max(1.0, float(base_max_stretch))
    ratio = max(1.0, float(glob_ms) / max(float(loc_ms), 1e-6))
    if heterogeneous:
        return min(2.10, max(base, 1.02 + 0.24 * math.sqrt(ratio)))
    return min(2.55, max(base, 1.12 + 0.35 * math.sqrt(ratio)))


def select_execution_plan(
    *,
    num_active: int,
    per_plan: SchedulePlan,
    cond_plan: SchedulePlan,
    p_mean: float = 0.21,
    het_spread: float = 0.0,
    p_shift: float = 0.0,
    batch_changed: bool = False,
    periodic_min_batch: int = 24,
    periodic_max_p: float = 0.38,
    periodic_margin: float = 1.02,
) -> tuple[str, SchedulePlan]:
    """Select between static periodic (`"periodic"`) and GPU-autonomous
    (`"conditional"`).

    Chooses static monolithic periodic execution only when concurrency is large and
    stable,
    per-request hazards are homogeneous and stationary, mean boundary hazard is low
    enough
    to avoid integer-horizon discretization loss (`p_mean <= periodic_max_p`, `tau >=
    2`),
    and periodic throughput exceeds the closed-loop conditional plan by
    `periodic_margin`.
    """
    stationary_homog = (
        int(num_active) >= int(periodic_min_batch)
        and per_plan.monolithic
        and int(per_plan.tau) >= 2
        and not batch_changed
        and float(p_mean) <= float(periodic_max_p)
        and float(het_spread) < 0.10
        and float(p_shift) < 0.05
    )
    if stationary_homog and per_plan.bytes_per_sec >= cond_plan.bytes_per_sec * float(
        periodic_margin
    ):
        return "periodic", per_plan
    return "conditional", cond_plan


def evaluate_heterogeneous_periodic_policy(
    slot_probs: Sequence[float],
    tau: int,
    event_cap: int,
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    monolithic: bool = True,
    engine_step_ms: float = 0.04,
    gated_sync_ms: float = 0.005,
) -> SchedulePlan:
    """Evaluate `P(tau, E)` under heterogeneous per-slot hazards `p_1..p_B`.

    At `event_cap == B` (zero backlog carryover), every slot resets after each macro-
    step and
    exact expected bytes per step equal `sum_i (1 - (1 - p_i)^tau) / p_i` with exact
    Poisson-Binomial hit counts `X ~ PB({1 - (1 - p_i)^tau})`. For `event_cap < B`, the
    exact `B+1`-state backlog chain is driven by the mixture hit distribution and exact
    heterogeneous expected pre-boundary bytes.
    """
    if len(slot_probs) == 0:
        return evaluate_periodic_policy(
            1,
            0.21,
            tau,
            event_cap,
            loc_curve,
            glob_curve,
            monolithic=monolithic,
            engine_step_ms=engine_step_ms,
            gated_sync_ms=gated_sync_ms,
        )
    ps = np.clip(np.asarray(slot_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    b = int(ps.shape[0])
    t = max(1, int(tau))
    cap = max(1, min(int(event_cap), b))

    if float(ps.max() - ps.min()) < 1e-4:
        return evaluate_periodic_policy(
            b,
            float(ps[0]),
            t,
            cap,
            loc_curve,
            glob_curve,
            monolithic=monolithic,
            engine_step_ms=engine_step_ms,
            gated_sync_ms=gated_sync_ms,
        )

    q_stay = (1.0 - ps) ** t
    h_vec = 1.0 - q_stay
    local_bytes_vec = ((1.0 - ps) / ps) * h_vec
    base_loc_ms = t * loc_curve.cost(b) + engine_step_ms
    mono_glob_ms = glob_curve.cost(cap)

    if cap >= b:
        pb_pmf = _poisson_binomial_pmf(h_vec)
        xs = np.arange(b + 1, dtype=np.int64)
        mean_bytes = max(float(np.sum(local_bytes_vec + h_vec)), 1e-9)
        mean_serviced = float(np.sum(h_vec))
        if monolithic:
            mean_ms = max(base_loc_ms + mono_glob_ms, 1e-9)
            mean_fires = 1.0
        else:
            glob_costs = np.array(
                [0.0] + [glob_curve.cost(r) for r in range(1, b + 1)], dtype=np.float64
            )
            mean_ms = max(
                float(pb_pmf @ (base_loc_ms + gated_sync_ms + glob_costs[xs])), 1e-9
            )
            mean_fires = float(1.0 - pb_pmf[0])
    else:
        p_hit_mean = float(h_vec.mean())
        mean_local_per_free = float(local_bytes_vec.mean())
        binom = _binomial_pmf_matrix(b, p_hit_mean)
        trans = np.zeros((b + 1, b + 1), dtype=np.float64)
        exp_bytes = np.zeros(b + 1, dtype=np.float64)
        exp_ms = np.zeros(b + 1, dtype=np.float64)
        exp_serviced = np.zeros(b + 1, dtype=np.float64)
        exp_fires = np.zeros(b + 1, dtype=np.float64)
        glob_costs = np.array(
            [0.0] + [glob_curve.cost(r) for r in range(1, cap + 1)], dtype=np.float64
        )
        pb_full = _poisson_binomial_pmf(h_vec)
        for q in range(b + 1):
            n_free = b - q
            probs = pb_full if q == 0 else binom[n_free, : n_free + 1]
            xs = np.arange(n_free + 1, dtype=np.int64)
            us = q + xs
            ys = np.minimum(us, cap)
            np.add.at(trans[q], us - ys, probs)
            exp_bytes[q] = n_free * mean_local_per_free + float(probs @ ys)
            exp_serviced[q] = float(probs @ ys)
            if monolithic:
                exp_ms[q] = base_loc_ms + mono_glob_ms
                exp_fires[q] = 1.0
            else:
                fire_mask = ys > 0
                exp_ms[q] = float(
                    probs @ (base_loc_ms + gated_sync_ms + glob_costs[ys])
                )
                exp_fires[q] = (
                    float(probs[fire_mask].sum()) if np.any(fire_mask) else 0.0
                )
        pi = _stationary_distribution(trans)
        mean_bytes = max(float(pi @ exp_bytes), 1e-9)
        mean_ms = max(float(pi @ exp_ms), 1e-9)
        mean_serviced = float(pi @ exp_serviced)
        mean_fires = float(pi @ exp_fires)

    ms_per_byte = mean_ms / mean_bytes
    return SchedulePlan(
        policy="periodic",
        tau=t,
        event_cap=cap,
        threshold_k=0,
        monolithic=monolithic,
        bytes_per_sec=1000.0 / ms_per_byte,
        ms_per_byte=ms_per_byte,
        step_stretch=(b * t) / mean_bytes,
        mean_global_batch=mean_serviced / max(mean_fires, 1e-9),
        global_fire_rate=mean_fires / t,
    )


def solve_heterogeneous_periodic_schedule(
    slot_probs: Sequence[float],
    loc_curve: StageCostCurve,
    glob_curve: StageCostCurve,
    *,
    candidate_caps: Sequence[int] | None = None,
    max_tau: int = 8,
    max_stretch: float = 1.35,
    max_tail_stretch: float = 1.45,
    mono_min_batch: int = 4,
    engine_step_ms: float = 0.04,
    gated_sync_ms: float = 0.005,
) -> SchedulePlan:
    """Select optimal `(tau*, E*)` under heterogeneous per-slot hazards."""
    ps = np.clip(np.asarray(slot_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    b = max(1, int(ps.shape[0]))
    p_tail = float(np.quantile(ps, 0.85))
    caps = sorted({min(b, max(1, int(c))) for c in (candidate_caps or range(1, b + 1))})
    if b not in caps:
        caps.append(b)
    allow_mono = b >= mono_min_batch
    modes = (True,) if allow_mono else (False,)

    best: SchedulePlan | None = None
    fallback: SchedulePlan | None = None
    for mono in modes:
        for t in range(1, max(1, int(max_tau)) + 1):
            tail_vel = (1.0 - (1.0 - p_tail) ** t) / p_tail
            tail_stretch = float(t) / max(tail_vel, 1e-9)
            for cap in caps:
                plan = evaluate_heterogeneous_periodic_policy(
                    ps,
                    t,
                    cap,
                    loc_curve,
                    glob_curve,
                    monolithic=mono,
                    engine_step_ms=engine_step_ms,
                    gated_sync_ms=gated_sync_ms,
                )
                if fallback is None or (plan.step_stretch, -plan.bytes_per_sec) < (
                    fallback.step_stretch,
                    -fallback.bytes_per_sec,
                ):
                    fallback = plan
                if (
                    plan.step_stretch <= max_stretch
                    and (t == 1 or tail_stretch <= max_tail_stretch)
                    and (best is None or plan.bytes_per_sec > best.bytes_per_sec)
                ):
                    best = plan
    assert fallback is not None
    return best if best is not None else fallback
