# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.async_utils import StepTimingSample, new_d2h_stream, stream
from vllm.v1.worker.gpu.attn_utils import (
    get_query_lens_mismatch_unsupported_backend,
    get_varlen_cudagraph_unsupported_backend,
)
from vllm.v1.worker.gpu.spec_decode.av_profiler import plan_2d_profile_batches
from vllm.v1.worker.gpu.spec_decode.cost_surface import (
    CostSurface2D,
    CtxWindows,
    _update_kappa_ema,
    _update_kappa_pair_ema,
    build_cost_surface_2d,
    build_cost_tables_from_curves,
    median_curve,
    select_ref_context_len,
)

logger = init_logger(__name__)
_LIVE_EMA_WARMUP_STEPS = 8
_LIVE_TP_SYNC_INTERVAL = 64
_SKIP_DRAFTS_HYSTERESIS = 1.02
_SKIP_DRAFTS_ENTER_STREAK = 3
_SKIP_DRAFTS_PROBE_INTERVAL = 32
_SKIP_DRAFTS_PROBE_INTERVAL_MAX = 256

_SkipDecisionTag = Literal["apply", "noop", "reset_idle", "reset_warmup"]

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.draft_early_exit import DraftEarlyExit
    from vllm.v1.worker.gpu.states import RequestState
    from vllm.v1.worker.utils import AttentionGroup


def resolve_adaptive_cudagraph_mode(
    mode: CUDAGraphMode, *, piecewise_capture_available: bool
) -> CUDAGraphMode:
    """Select a separate decode route for variable-length verification."""
    assert mode.has_full_cudagraphs()
    if mode == CUDAGraphMode.FULL_DECODE_ONLY or not piecewise_capture_available:
        return CUDAGraphMode.FULL_DECODE_ONLY
    return CUDAGraphMode.FULL_AND_PIECEWISE


@triton.jit
def _count_survival_at_least(
    survival_ptr, num_slots, threshold, BLOCK_SIZE: tl.constexpr
):
    count = 0
    for start in range(0, num_slots, BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        bits = tl.load(survival_ptr + offsets, mask=offsets < num_slots, other=-1)
        count += tl.sum((bits >= threshold).to(tl.int32))
    return count


@triton.jit(do_not_specialize=["num_reqs", "draft_budget", "tie_offset"])
def _assign_draft_token_budget_kernel(
    confidence_probs_ptr,
    confidence_probs_stride,
    idx_mapping_ptr,
    capacities_ptr,
    survival_ptr,
    num_reqs,
    draft_budget,
    tie_offset,
    NUM_STEPS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Non-negative float bits order like values; ineligible slots store -1.
    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
        req_state_idx = tl.load(idx_mapping_ptr + reqs, mask=mask, other=0)
        capacity = tl.load(capacities_ptr + reqs, mask=mask, other=0)
        survival = tl.full([BLOCK_REQS], 1.0, tl.float32)
        for step in tl.static_range(NUM_STEPS):
            prob = tl.load(
                confidence_probs_ptr + req_state_idx * confidence_probs_stride + step,
                mask=mask,
                other=0.0,
            )
            prob = tl.where(
                (prob > 0.0) & (prob < float("inf")), tl.minimum(prob, 1.0), 0.0
            )
            survival = survival * prob + 0.0
            bits = tl.where(step < capacity, survival.to(tl.int32, bitcast=True), -1)
            tl.store(survival_ptr + reqs * NUM_STEPS + step, bits, mask=mask)
    tl.debug_barrier()

    num_slots = num_reqs * NUM_STEPS
    lo, hi = 0, 0x7F800000
    while lo < hi:
        mid = lo + (hi - lo + 1) // 2
        if (
            _count_survival_at_least(survival_ptr, num_slots, mid, BLOCK_SIZE)
            >= draft_budget
        ):
            lo = mid
        else:
            hi = mid - 1
    ties_left = draft_budget - _count_survival_at_least(
        survival_ptr, num_slots, lo + 1, BLOCK_SIZE
    )

    for start in range(0, num_reqs, BLOCK_REQS):
        pos = start + tl.arange(0, BLOCK_REQS)
        mask = pos < num_reqs
        reqs = (pos + tie_offset) % num_reqs
        num_above = tl.zeros([BLOCK_REQS], tl.int32)
        num_tied = tl.zeros([BLOCK_REQS], tl.int32)
        for step in tl.static_range(NUM_STEPS):
            bits = tl.load(survival_ptr + reqs * NUM_STEPS + step, mask=mask, other=-1)
            num_above += (bits > lo).to(tl.int32)
            num_tied += (bits == lo).to(tl.int32)
        tied_before = tl.cumsum(num_tied, axis=0) - num_tied
        num_taken = tl.minimum(num_tied, tl.maximum(ties_left - tied_before, 0))
        tl.store(capacities_ptr + reqs, num_above + num_taken, mask=mask)
        ties_left -= tl.sum(num_tied)


def assign_draft_token_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
    survival: torch.Tensor,
    *,
    tie_offset: int = 0,
) -> None:
    """Admit the globally best `draft_budget` draft slots by survival in place."""
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs <= 0:
        return
    _assign_draft_token_budget_kernel[(1,)](
        confidence_probs,
        confidence_probs.stride(0),
        idx_mapping,
        capacities,
        survival,
        num_reqs,
        draft_budget,
        int(tie_offset) % num_reqs,
        NUM_STEPS=confidence_probs.shape[1],
        BLOCK_REQS=256,
        BLOCK_SIZE=1024,
        num_warps=8,
    )


@dataclass(slots=True)
class _LiveTimingSlot:
    """One non-blocking same-stream timing slot for online EMA calibration."""

    verify_start: torch.Event
    verify_end: torch.Event
    draft_start: torch.Event
    draft_end: torch.Event
    pred_verify_ms: float = 0.0
    pred_verify_base_ms: float = 0.0
    pred_verify_ctx_ms: float = 0.0
    pred_draft_ms: float = 0.0
    pred_draft_base_ms: float = 0.0
    pred_draft_ctx_ms: float = 0.0
    skipped_drafts: bool = False
    verify_recorded: bool = False
    armed: bool = False

    @classmethod
    def create(cls, device: torch.device) -> "_LiveTimingSlot":
        return cls(*(torch.Event(enable_timing=True, device=device) for _ in range(4)))


class UndraftedConfidence:
    """Empirical-Bayes confidence estimates for positions skipped by early exit."""

    PRIOR_COUNT = 20.0
    MAX_COUNT = 500.0
    MAX_POPULATION_COUNT = 10_000.0

    def __init__(self, max_num_reqs: int, num_steps: int):
        self.sums = np.zeros((max_num_reqs, num_steps))
        self.counts = np.zeros((max_num_reqs, num_steps))
        self.population_sums = np.zeros(num_steps)
        self.population_counts = np.zeros(num_steps)

    def update(
        self, confidences: np.ndarray, num_drafted: np.ndarray, slots: np.ndarray
    ) -> None:
        if len(slots) == 0:
            return
        drafted = np.arange(self.sums.shape[1]) < num_drafted[slots][:, None]
        observed = np.where(drafted, confidences[slots], 0.0)
        self.sums[slots] += observed
        self.counts[slots] += drafted
        self.population_sums += observed.sum(axis=0)
        self.population_counts += drafted.sum(axis=0)
        _rescale_counts(self.sums, self.counts, self.MAX_COUNT)
        _rescale_counts(
            self.population_sums, self.population_counts, self.MAX_POPULATION_COUNT
        )

    def reset(self, slot: int) -> None:
        self.sums[slot] = 0.0
        self.counts[slot] = 0.0

    def mean(self, slots: np.ndarray) -> np.ndarray:
        population = (self.population_sums + 0.5) / (self.population_counts + 1.0)
        return (self.sums[slots] + self.PRIOR_COUNT * population) / (
            self.counts[slots] + self.PRIOR_COUNT
        )


def _rescale_counts(sums: np.ndarray, counts: np.ndarray, limit: float) -> None:
    over = counts > limit
    scale = limit / counts[over]
    sums[over] *= scale
    counts[over] *= scale


def fill_undrafted(
    confidences: np.ndarray, num_drafted: np.ndarray, estimates: np.ndarray
) -> np.ndarray:
    """Replace positions at or past `num_drafted` in `confidences` with `estimates`."""
    undrafted = np.arange(confidences.shape[1]) >= num_drafted[:, None]
    return np.where(undrafted, estimates, confidences)


def _non_draft_scheduled_tokens(input_batch: "InputBatch") -> np.ndarray:
    drafts = getattr(input_batch, "num_draft_tokens_per_req", None)
    if drafts is not None:
        return input_batch.num_scheduled_tokens - drafts
    return input_batch.num_scheduled_tokens


def _select_optimal_budget(
    num_sampling_reqs: int,
    cum_gain: np.ndarray,
    verify_ms: np.ndarray,
    draft_ms: float,
    *,
    hurdle_rate: float = 0.0,
) -> tuple[int, float]:
    """Maximize whole-batch tokens/ms, or Dinkelbach net gain when `hurdle_rate > 0`."""
    if hurdle_rate > 0.0:
        marginal_ms = np.maximum(0.0, verify_ms - verify_ms[0])
        idx = int(np.argmax((cum_gain - cum_gain[0]) - hurdle_rate * marginal_ms))
        return idx, hurdle_rate
    rates = (num_sampling_reqs + cum_gain) / (draft_ms + verify_ms)
    idx = int(np.argmax(rates))
    return idx, float(rates[idx])


class _BatchDraftBudget(NamedTuple):
    eligible_drafts: np.ndarray
    num_non_draft_tokens: np.ndarray
    draft_budget: int
    raw_total_drafts: int
    uniform_probe_one: bool = False
    early_exit_budget: int = 0
    draft_cum_gain: np.ndarray | None = None
    num_sampling_requests: int = 0
    ctx_lens_np: np.ndarray | None = None
    is_mixed_prefill: bool = False
    mixed_hurdle_rate: float = 0.0


@dataclass(slots=True)
class AdmittedDraftCounts:
    """Per-request admitted draft counts, either already on host or in flight."""

    _cpu: torch.Tensor | None = None
    _event: torch.Event | None = None
    _ready_np: np.ndarray | None = None

    @classmethod
    def from_cpu(cls, counts: np.ndarray) -> "AdmittedDraftCounts":
        return cls(_ready_np=counts)

    def wait(self) -> np.ndarray:
        if self._ready_np is not None:
            return self._ready_np
        assert self._cpu is not None and self._event is not None
        with gpu_sync_allowed():
            self._event.synchronize()
        return self._cpu.numpy()


class AdaptiveVerificationManager:
    def _init_runtime_state(
        self, *, is_tp_rank_0: bool = True, supports_skip_drafts: bool = False
    ) -> None:
        """Initialize host-side runtime and online-calibration state."""
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        self._cost_surface: CostSurface2D | None = None
        self._cudagraph_limit = 0
        self._capture_sizes: tuple[int, ...] = ()
        self._batch_budget: _BatchDraftBudget | None = None
        self.last_per_req_draft_ub: np.ndarray | None = None
        self._is_tp_rank_0 = is_tp_rank_0
        self.supports_skip_drafts = supports_skip_drafts
        self._kappa_verify = self._kappa_ctx = 1.0
        self._kappa_draft = self._kappa_draft_ctx = 1.0
        self._live_step_count = self._live_sync_step = self._live_slot_idx = 0
        self._live_slots: list[_LiveTimingSlot] = []
        self._active_live_slot: _LiveTimingSlot | None = None
        self._skipping_drafts = self._verify_probe_pending = False
        self._consecutive_skipped_steps = self._consecutive_zero_verify_steps = 0
        self._skip_enter_streak = self._skip_probe_warmup_steps = 0
        self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._mean_survival_ema: np.ndarray | None = None
        self._tie_step = 0
        self._copy_events: list[torch.Event] = []
        self._pending_resets: list[set[int]] = []
        self._stale_synced: list[bool] = []
        self._early_exit: DraftEarlyExit | None = None
        self._early_exit_params_set_this_step = False
        self._draft_stop_threshold = 0.0
        self._undrafted: UndraftedConfidence | None = None
        self._pure_decode_skip_hint: (
            tuple[
                np.ndarray,
                np.ndarray,
                int,
                int,
                np.ndarray,
                tuple[float, float, float, float],
                float,
                float,
            ]
            | None
        ) = None
        self._last_live_cost_hint: (
            tuple[
                int,
                int,
                int,
                np.ndarray,
                float,
                float,
                float,
                float,
                float,
            ]
            | None
        ) = None

    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        copy_admitted_drafts_to_host: bool = False,
        max_concurrent_batches: int = 2,
        supports_skip_drafts: bool = False,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        device = req_states.device
        self._copy_stream = new_d2h_stream(device)
        self.num_bonus_tokens = num_bonus_tokens
        self._max_total_logits = max_total_logits
        self.query_start_loc = query_start_loc
        self._init_runtime_state(
            is_tp_rank_0=get_tp_group().rank_in_group == 0,
            supports_skip_drafts=supports_skip_drafts,
        )
        if self._is_tp_rank_0:
            num_live = max(3, max_concurrent_batches + 2)
            self._live_slots = [_LiveTimingSlot.create(device) for _ in range(num_live)]

        max_num_reqs = req_states.max_num_reqs
        num_steps = self.num_speculative_steps
        self._available_draft_slots = np.full(max_num_reqs, num_steps, dtype=np.int32)
        self._confidence_probs = torch.empty(
            (max_num_reqs, num_steps), dtype=torch.float32, device=device
        )
        self._batch_draft_capacity = torch.empty(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._draft_survival = torch.empty(
            max_num_reqs * num_steps, dtype=torch.int32, device=device
        )
        self._num_non_draft_tokens = torch.empty_like(query_start_loc[:-1])
        self._cu_num_logits = torch.empty_like(query_start_loc)

        self._copy_admitted_drafts_to_host = copy_admitted_drafts_to_host
        if copy_admitted_drafts_to_host:
            self._admitted_drafts_cpu = torch.empty(
                max_num_reqs, dtype=torch.int32, pin_memory=True
            )
            self._admitted_drafts_event = torch.Event(blocking=True, device=device)

        num_slots = max(2, max_concurrent_batches + 1)
        self._stale_confidences = [
            CpuGpuBuffer(max_num_reqs, num_steps, dtype=torch.float32, device=device)
            for _ in range(num_slots)
        ]
        self._copy_events = [
            torch.Event(blocking=True, device=device) for _ in range(num_slots)
        ]
        self._pending_resets: list[set[int]] = [set() for _ in range(num_slots)]
        self._stale_synced = [True] * num_slots
        self._gpu_confidence_observed = np.zeros(max_num_reqs, dtype=np.bool_)
        self._stale_observed = [
            np.zeros(max_num_reqs, dtype=np.bool_) for _ in range(num_slots)
        ]
        self._gpu_valid_steps = np.full(max_num_reqs, num_steps, dtype=np.int32)
        self._stale_valid_steps = [
            np.full(max_num_reqs, num_steps, dtype=np.int32) for _ in range(num_slots)
        ]
        self._stale_idx = 0
        for slot in self._stale_confidences:
            slot.np.fill(1.0)

    def warmup_budget_kernel(self) -> None:
        """JIT the draft-budget kernel so the first binding step doesn't compile."""
        capacities = self._batch_draft_capacity[:1].fill_(self.num_speculative_steps)
        idx_mapping = torch.zeros(1, dtype=torch.int64, device=capacities.device)
        assign_draft_token_budget(
            self._confidence_probs, idx_mapping, capacities, 1, self._draft_survival
        )

    def enable_draft_early_exit(self, early_exit: "DraftEarlyExit") -> None:
        """Wire early-exit stopping parameters and undrafted-slot imputation."""
        self._early_exit = early_exit
        self._early_exit_params_set_this_step = False
        max_num_reqs = self.req_states.max_num_reqs
        self._stale_num_drafted = [
            CpuGpuBuffer(max_num_reqs, dtype=torch.int32, device=self.req_states.device)
            for _ in self._stale_confidences
        ]
        for slot in self._stale_num_drafted:
            slot.np.fill(self.num_speculative_steps)
        self._stale_slots = [
            np.zeros(0, dtype=np.intp) for _ in self._stale_confidences
        ]
        self._undrafted = UndraftedConfidence(max_num_reqs, self.num_speculative_steps)

    def _ensure_stale_synced(self, slot_idx: int) -> None:
        """Lazily wait for an in-flight D2H confidence copy before read/reuse."""
        if slot_idx >= len(self._stale_synced) or self._stale_synced[slot_idx]:
            return
        if not self._copy_events[slot_idx].query():
            with gpu_sync_allowed():
                self._copy_events[slot_idx].synchronize()
        resets = self._pending_resets[slot_idx]
        reset_idx = (
            np.fromiter(resets, dtype=np.intp, count=len(resets)) if resets else None
        )
        if self._undrafted is not None:
            slots = self._stale_slots[slot_idx]
            if len(slots) > 0:
                if reset_idx is not None:
                    slots = slots[~np.isin(slots, reset_idx)]
                self._undrafted.update(
                    self._stale_confidences[slot_idx].np,
                    self._stale_num_drafted[slot_idx].np,
                    slots,
                )
                self._stale_slots[slot_idx] = np.zeros(0, dtype=np.intp)
        if reset_idx is not None:
            self._stale_confidences[slot_idx].np[reset_idx] = 1.0
            if self._undrafted is not None:
                self._stale_num_drafted[slot_idx].np[reset_idx] = (
                    self.num_speculative_steps
                )
            self._stale_observed[slot_idx][reset_idx] = False
            self._stale_valid_steps[slot_idx][reset_idx] = self.num_speculative_steps
            resets.clear()
        self._stale_synced[slot_idx] = True

    def add_request(self, req_idx: int) -> None:
        self._pure_decode_skip_hint = None
        self._last_live_cost_hint = None
        self._gpu_confidence_observed[req_idx] = False
        self._gpu_valid_steps[req_idx] = self.num_speculative_steps
        if self._undrafted is not None:
            self._undrafted.reset(req_idx)
        for i, buf in enumerate(self._stale_confidences):
            if i >= len(self._stale_synced) or self._stale_synced[i]:
                buf.np[req_idx].fill(1.0)
                if self._undrafted is not None:
                    self._stale_num_drafted[i].np[req_idx] = self.num_speculative_steps
                self._stale_observed[i][req_idx] = False
                self._stale_valid_steps[i][req_idx] = self.num_speculative_steps
            else:
                self._pending_resets[i].add(req_idx)
        self._confidence_probs[req_idx].fill_(1.0)
        self._available_draft_slots[req_idx] = self.num_speculative_steps

    def set_draft_availability(self, slots: np.ndarray, num_drafts: int) -> None:
        """Record how many valid drafts were actually populated for `slots`."""
        self._available_draft_slots[slots] = max(0, int(num_drafts))

    def batches_to_profile(
        self, capture_sizes: list[int], **kwargs: Any
    ) -> Iterator[dict[str, int | bool]]:
        """Dummy-run kwargs whose step timings seed the 2D live cost surface."""
        self._capture_sizes = tuple(capture_sizes)
        self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
        return plan_2d_profile_batches(
            self.req_states,
            self.num_speculative_steps,
            self.num_bonus_tokens,
            capture_sizes,
            **kwargs,
        )

    def set_initial_cost_curves(
        self,
        samples: list[StepTimingSample],
        *,
        ctx_windows: CtxWindows = (),
        draft_ctx_windows: CtxWindows = (),
        has_kv_attn: bool = True,
    ) -> None:
        draft_curve: list[tuple[int, float]] = []
        verify_curve: list[tuple[int, float]] = []
        if self._is_tp_rank_0:
            clean = [
                s
                for s in samples
                if np.isfinite(s.forward_ms)
                and s.forward_ms >= 0.0
                and np.isfinite(s.drafter_ms)
                and s.drafter_ms >= 0.0
            ]
            verify_samples = [s for s in clean if not s.skip_drafts] or clean
            ref_ctx = select_ref_context_len(verify_samples)
            draft_curve = median_curve(
                (s.num_reqs, s.drafter_ms)
                for s in clean
                if s.full_cudagraph and s.context_len == ref_ctx and not s.skip_drafts
            ) or median_curve(
                (s.num_reqs, s.drafter_ms)
                for s in verify_samples
                if s.context_len <= ref_ctx and not s.skip_drafts
            )
            verify_curve = median_curve(
                (s.num_target_tokens, s.forward_ms)
                for s in clean
                if not s.skip_drafts
                and (
                    s.context_len == ref_ctx
                    or (not s.full_cudagraph and s.context_len <= ref_ctx)
                )
            )
        self.set_cost_curves(draft_curve, verify_curve)
        if self.cost_tables is not None:
            surface = None
            if self._is_tp_rank_0:
                surface = build_cost_surface_2d(
                    samples,
                    self.cost_tables[0],
                    self.req_states.max_num_reqs,
                    self._cudagraph_limit,
                    ctx_windows=ctx_windows,
                    draft_ctx_windows=draft_ctx_windows,
                    capture_sizes=self._capture_sizes or None,
                    has_kv_attn=has_kv_attn,
                )
            self._cost_surface = get_tp_group().broadcast_object(surface, src=0)

    def set_cost_curves(
        self,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
    ) -> None:
        draft_curve, verify_curve = get_tp_group().broadcast_object(
            (draft_curve, verify_curve), src=0
        )
        if not draft_curve or not verify_curve:
            raise RuntimeError(
                "Adaptive verification could not profile step costs. Pass "
                "`enable_adaptive_verification=false` in the speculative config to "
                "verify a fixed number of drafts instead."
            )
        self._cost_surface = None
        self._pure_decode_skip_hint = None
        self.cost_tables = build_cost_tables_from_curves(
            draft_curve,
            verify_curve,
            self.req_states.max_num_reqs,
            self.req_states.max_num_batched_tokens,
            self._cudagraph_limit,
        )
        logger.debug("DSpark cost tables: %s", self.cost_tables)

    def _poll_live_timing_slot(self, slot: _LiveTimingSlot) -> None:
        """Consume a completed timing slot without blocking the host."""
        if not slot.armed:
            return
        ready = slot.draft_end.query()
        slot.armed = slot.verify_recorded = False
        if not ready:
            return
        actual_v = float(slot.verify_start.elapsed_time(slot.verify_end))
        actual_d = float(slot.draft_start.elapsed_time(slot.draft_end))
        self._live_step_count += 1
        if self._live_step_count <= _LIVE_EMA_WARMUP_STEPS:
            return
        if slot.pred_verify_ctx_ms > 0.0:
            self._kappa_verify, self._kappa_ctx = _update_kappa_pair_ema(
                self._kappa_verify,
                self._kappa_ctx,
                actual_v,
                slot.pred_verify_base_ms,
                slot.pred_verify_ctx_ms,
            )
        else:
            self._kappa_verify = _update_kappa_ema(
                self._kappa_verify, actual_v, slot.pred_verify_ms
            )
        if not slot.skipped_drafts:
            if slot.pred_draft_ctx_ms > 0.0:
                self._kappa_draft, self._kappa_draft_ctx = _update_kappa_pair_ema(
                    self._kappa_draft,
                    self._kappa_draft_ctx,
                    actual_d,
                    slot.pred_draft_base_ms,
                    slot.pred_draft_ctx_ms,
                )
            else:
                self._kappa_draft = _update_kappa_ema(
                    self._kappa_draft, actual_d, slot.pred_draft_ms
                )

    def abort_live_timing(self) -> None:
        """Clear any uncompleted live-timing slot on non-eligible steps."""
        self._active_live_slot = None

    def record_live_verify_start(
        self,
        num_reqs: int,
        num_tokens: int,
        mean_context_len: float = 0.0,
        skipped_drafts: bool = False,
        *,
        context_lens: np.ndarray | None = None,
    ) -> None:
        """Start non-blocking same-stream timing for a real target forward."""
        if self.cost_tables is None or num_reqs <= 0 or num_tokens <= 0:
            self._active_live_slot = None
            return

        # Lockstep counter incremented on all TP ranks before any event query.
        self._live_sync_step += 1
        slot = (
            self._live_slots[self._live_slot_idx]
            if self._is_tp_rank_0 and self._live_slots
            else None
        )
        if slot is not None:
            self._poll_live_timing_slot(slot)
        if self._live_sync_step % _LIVE_TP_SYNC_INTERVAL == 0:
            kv, kc, kd, kdc = get_tp_group().broadcast_object(
                (
                    self._kappa_verify,
                    self._kappa_ctx,
                    self._kappa_draft,
                    self._kappa_draft_ctx,
                ),
                src=0,
            )
            self._kappa_verify, self._kappa_ctx = kv, kc
            self._kappa_draft, self._kappa_draft_ctx = kd, kdc
        if slot is None:
            self._active_live_slot = None
            return

        hint, self._last_live_cost_hint = self._last_live_cost_hint, None
        if (surface := self._cost_surface) is not None:
            if (
                hint is not None
                and hint[0] == num_reqs
                and hint[1] == num_tokens
                and hint[2] == id(surface)
                and context_lens is not None
                and np.array_equal(context_lens, hint[3])
            ):
                v_base, v_ctx, d_base, d_ctx, d_skip = hint[4:]
            else:
                base_arr, ctx_arr = surface.estimate_verify_components(
                    num_reqs, num_tokens, 0, mean_context_len, context_lens=context_lens
                )
                d_base, d_ctx, d_skip = surface.estimate_draft_components(
                    num_reqs, mean_context_len, context_lens=context_lens
                )
                v_base, v_ctx = float(base_arr[0]), float(ctx_arr[0])
            draft_base = d_skip if skipped_drafts else d_base
            draft_ctx = 0.0 if skipped_drafts else d_ctx
        else:
            v_arr, d_act, d_skip = self._estimate_step_costs(
                num_reqs,
                num_tokens,
                0,
                mean_context_len,
                context_lens=context_lens,
                apply_kappa=False,
            )
            v_base, v_ctx = float(v_arr[0]), 0.0
            draft_base, draft_ctx = (d_skip if skipped_drafts else d_act), 0.0

        slot.pred_verify_base_ms, slot.pred_verify_ctx_ms = v_base, v_ctx
        slot.pred_verify_ms = v_base + v_ctx
        slot.pred_draft_base_ms, slot.pred_draft_ctx_ms = draft_base, draft_ctx
        slot.pred_draft_ms = draft_base + draft_ctx
        slot.skipped_drafts = skipped_drafts
        slot.verify_recorded = slot.armed = False
        slot.verify_start.record()
        self._active_live_slot = slot

    def record_live_verify_end(self) -> None:
        if (slot := self._active_live_slot) is not None:
            slot.verify_end.record()
            slot.verify_recorded = True

    def record_live_draft_start(self) -> None:
        if (slot := self._active_live_slot) is not None and slot.verify_recorded:
            slot.draft_start.record()

    def record_live_draft_end(self) -> None:
        slot, self._active_live_slot = self._active_live_slot, None
        if slot is not None and slot.verify_recorded:
            slot.draft_end.record()
            slot.armed = True
            self._live_slot_idx = (self._live_slot_idx + 1) % len(self._live_slots)

    def _estimate_step_costs(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float = 0.0,
        *,
        context_lens: np.ndarray | None = None,
        apply_kappa: bool = True,
        use_cudagraph: bool = True,
    ) -> tuple[np.ndarray, float, float]:
        """Return (verify_ms[0..max_draft_budget], draft_active_ms, draft_skip_ms)."""
        kv = self._kappa_verify if apply_kappa else 1.0
        kc = self._kappa_ctx if apply_kappa else 1.0
        kd = self._kappa_draft if apply_kappa else 1.0
        kdc = self._kappa_draft_ctx if apply_kappa else 1.0
        if (surface := self._cost_surface) is not None:
            verify_ms = surface.estimate_verify_ms(
                num_reqs,
                num_non_draft_tokens,
                max_draft_budget,
                mean_context_len,
                kv,
                kappa_ctx=kc,
                context_lens=context_lens,
                use_cudagraph=use_cudagraph,
            )
            d_act, d_skip = surface.estimate_draft_ms(
                num_reqs,
                mean_context_len,
                kd,
                kappa_draft_ctx=kdc,
                context_lens=context_lens,
            )
            return verify_ms, d_act, d_skip
        assert self.cost_tables is not None
        draft_cost_ms, verify_cost_ms = self.cost_tables
        req_idx = min(num_reqs, len(draft_cost_ms) - 1)
        end = num_non_draft_tokens + max_draft_budget + 1
        return (
            verify_cost_ms[num_non_draft_tokens:end] * kv,
            float(draft_cost_ms[req_idx]) * kd,
            0.0,
        )

    def _reset_skip_state(
        self,
        *,
        warmup: bool = False,
        reset_interval: bool = False,
        verify_probe: bool = False,
    ) -> None:
        self._skipping_drafts = False
        self._consecutive_skipped_steps = self._consecutive_zero_verify_steps = 0
        self._skip_enter_streak = 0
        if reset_interval:
            self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        if warmup:
            self._skip_probe_warmup_steps = max(1, len(self._stale_confidences))
        if verify_probe:
            self._verify_probe_pending = True

    def _slot_valid_steps(self, slots: np.ndarray) -> np.ndarray:
        return self._stale_valid_steps[self._stale_idx][slots]

    def _max_draft_budget(self, num_reqs: int, total_drafts: int) -> int:
        return min(
            total_drafts,
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )

    def _score_draft_survival(
        self,
        slots: np.ndarray,
        row_caps: np.ndarray,
        max_drafts: int,
        *,
        update_ema: bool,
        blend_b1_ema: bool = False,
        obs_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute per-slot survival and return the top `max_drafts` scores."""
        self._ensure_stale_synced(self._stale_idx)
        confs = self._stale_confidences[self._stale_idx].np[slots]
        if self._undrafted is not None:
            confs = fill_undrafted(
                confs,
                self._stale_num_drafted[self._stale_idx].np[slots],
                self._undrafted.mean(slots),
            )
        confs = np.where(
            np.isfinite(confs) & (confs > 0.0), np.minimum(confs, 1.0), 0.0
        )
        col_idx = np.arange(self.num_speculative_steps)[None, :]
        row_mask = col_idx < row_caps[:, None]
        valid_cols = col_idx < self._slot_valid_steps(slots)[:, None]
        valid = row_mask & valid_cols
        obs = (
            self._stale_observed[self._stale_idx][slots]
            if obs_mask is None
            else obs_mask
        )
        survival = np.cumprod(
            np.where(valid_cols, confs, 0.0), axis=1, dtype=np.float32
        )
        num_active = int(np.count_nonzero(row_caps > 0))
        obs_valid = valid & obs[:, None]
        if update_ema and len(slots) > 0 and obs_valid.any():
            col_counts = obs_valid.sum(axis=0)
            col_means = np.where(obs_valid, survival, 0.0).sum(axis=0) / np.maximum(
                col_counts, 1
            )
            ema = self._mean_survival_ema
            self._mean_survival_ema = np.where(
                col_counts > 0,
                col_means if ema is None else 0.75 * ema + 0.25 * col_means,
                1.0 if ema is None else ema,
            ).astype(np.float32)
        if not obs.all() and obs.any():
            imputed = survival[obs].mean(axis=0)
            survival = survival.copy()
            survival[~obs] = np.where(valid_cols[~obs], imputed, 0.0)
        if blend_b1_ema and num_active == 1 and self._mean_survival_ema is not None:
            ema_mono = np.minimum.accumulate(self._mean_survival_ema)
            survival = np.where(
                valid_cols, 0.5 * survival + 0.5 * ema_mono[None, :], 0.0
            ).astype(np.float32)
        if max_drafts <= 0:
            return np.empty(0, dtype=np.float32)
        if num_active == 1:
            return survival[int(np.flatnonzero(row_caps > 0)[0]), :max_drafts]
        return np.sort(survival[row_mask])[::-1][:max_drafts]

    def _refresh_unscheduled_early_exit(
        self, input_batch: "InputBatch", *, skip: bool, num_spec_tokens: int
    ) -> None:
        assert self._early_exit is not None
        eff_steps = (
            0 if skip else min(self.num_speculative_steps, max(0, int(num_spec_tokens)))
        )
        if eff_steps <= 0 or input_batch.num_reqs <= 0:
            self._early_exit.set_stop_params(0.0, 0)
            return
        if input_batch.has_prefill:
            sampling_mask = (
                input_batch.num_computed_tokens_np
                + _non_draft_scheduled_tokens(input_batch)
                >= input_batch.prefill_len_np
            )
            num_sampling_reqs = int(np.count_nonzero(sampling_mask))
        else:
            num_sampling_reqs = input_batch.num_reqs
        self._early_exit.set_stop_params(0.0, num_sampling_reqs * eff_steps)

    def on_step_start(
        self,
        input_batch: "InputBatch",
        batch_desc: "BatchExecutionDescriptor",
        dp_sync_state: "DPSyncState | None",
        *,
        scheduler_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
    ) -> bool:
        """Decide DP=1 adaptive draft bypass and arm live verify timing."""
        early_exit_updated = self._early_exit_params_set_this_step
        self._early_exit_params_set_this_step = False
        av_skip_drafts = (
            dp_sync_state is None
            and self.supports_skip_drafts
            and not scheduler_skip_drafts
            and not input_batch.has_prefill
            and self.should_skip_next_drafts(
                input_batch.num_reqs,
                input_batch.idx_mapping_np,
                input_batch.num_reqs,
                max_steps_per_req=num_spec_tokens_to_schedule,
            )
        )
        self._pure_decode_skip_hint = None
        if self._early_exit is not None and not early_exit_updated:
            self._refresh_unscheduled_early_exit(
                input_batch,
                skip=scheduler_skip_drafts or av_skip_drafts,
                num_spec_tokens=num_spec_tokens_to_schedule,
            )
        if input_batch.has_prefill:
            self.abort_live_timing()
            return av_skip_drafts

        live_num_tokens = (
            max(input_batch.num_tokens, dp_sync_state.max_unpadded_tokens)
            if dp_sync_state is not None
            else input_batch.num_tokens
        )
        dp_ambiguous = dp_sync_state is not None and (
            dp_sync_state.eager
            or dp_sync_state.peer_skewed
            or batch_desc.cg_mode != CUDAGraphMode.FULL
            or (
                self._cost_surface is not None
                and self._cost_surface.has_active_token_cost_in_graph(
                    batch_desc.num_tokens
                )
                and batch_desc.num_tokens > dp_sync_state.max_unpadded_tokens
            )
        )
        can_time = not dp_ambiguous and (
            batch_desc.cg_mode == CUDAGraphMode.FULL
            or (dp_sync_state is None and 0 < self._cudagraph_limit < live_num_tokens)
        )
        if can_time:
            live_num_reqs = (
                max(input_batch.num_reqs, dp_sync_state.num_reqs)
                if dp_sync_state is not None
                and batch_desc.cg_mode != CUDAGraphMode.NONE
                else input_batch.num_reqs
            )
            phys_draft_steps = (
                0
                if (scheduler_skip_drafts or av_skip_drafts)
                else min(
                    self.num_speculative_steps, max(0, int(num_spec_tokens_to_schedule))
                )
            )
            shortened_draft = phys_draft_steps != self.num_speculative_steps
            skipped = (
                (dp_sync_state.skip_drafts or shortened_draft)
                if dp_sync_state is not None
                else (scheduler_skip_drafts or av_skip_drafts or shortened_draft)
            )
            self.record_live_verify_start(
                num_reqs=live_num_reqs,
                num_tokens=live_num_tokens,
                skipped_drafts=skipped,
                context_lens=input_batch.num_computed_tokens_np,
            )
        else:
            self.abort_live_timing()
        return av_skip_drafts

    def on_drafts_proposed(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        num_spec_tokens: int,
    ) -> None:
        """Record draft availability and stage confidence probs after propose()."""
        self.set_draft_availability(input_batch.idx_mapping_np, num_spec_tokens)
        if num_spec_tokens > 0:
            self.record_confidences(
                confidence_probs, input_batch, num_written_steps=num_spec_tokens
            )

    def should_skip_next_drafts(
        self,
        num_reqs: int,
        slots: np.ndarray,
        num_sampling_requests: int,
        *,
        max_steps_per_req: int | None = None,
    ) -> bool:
        """Exact two-branch R0 vs R1* decision for whether to bypass next drafting."""
        eff_steps = (
            self.num_speculative_steps
            if max_steps_per_req is None
            else min(int(max_steps_per_req), self.num_speculative_steps)
        )
        if (
            self.cost_tables is None
            or self._cost_surface is None
            or num_reqs <= 0
            or num_sampling_requests <= 0
            or eff_steps <= 0
        ):
            return False
        if self._skip_probe_warmup_steps > 0:
            self._skip_probe_warmup_steps -= 1
            self._reset_skip_state()
            return False

        skipping, consec = self._skipping_drafts, self._consecutive_skipped_steps
        if skipping and consec >= self._skip_probe_interval:
            self._skip_probe_interval = min(
                self._skip_probe_interval * 2, _SKIP_DRAFTS_PROBE_INTERVAL_MAX
            )
            self._reset_skip_state(warmup=True, verify_probe=True)
            return False

        decision = (
            self._decide_skip_next_drafts_rank0(
                num_reqs, slots, num_sampling_requests, eff_steps, skipping
            )
            if self._is_tp_rank_0
            else None
        )
        synced = get_tp_group().broadcast_object(decision, src=0)
        assert synced is not None
        skip, tag = synced
        if tag == "noop":
            return False
        if tag in ("reset_idle", "reset_warmup"):
            self._reset_skip_state(
                warmup=(tag == "reset_warmup"),
                reset_interval=skipping,
                verify_probe=skipping,
            )
            return False
        if not skip and skipping:
            self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._skipping_drafts = skip
        self._consecutive_skipped_steps = consec + 1 if skip else 0
        return skip

    def _decide_skip_next_drafts_rank0(
        self,
        num_reqs: int,
        slots: np.ndarray,
        num_sampling_requests: int,
        eff_steps: int,
        skipping: bool,
    ) -> tuple[bool, _SkipDecisionTag]:
        """Rank-0 skip evaluation returning `(skip, tag)`."""
        assert self._cost_surface is not None
        hint, self._pure_decode_skip_hint = self._pure_decode_skip_hint, None
        self._ensure_stale_synced(self._stale_idx)
        slot_valid = np.minimum(self._slot_valid_steps(slots), eff_steps)
        if int(slot_valid.max(initial=0)) <= 0:
            return False, "noop"
        obs_mask = self._stale_observed[self._stale_idx][slots]
        num_obs = int(np.count_nonzero(obs_mask))
        if num_obs * 2 < len(slots):
            return False, ("reset_warmup" if skipping and num_obs > 0 else "reset_idle")

        ctx_lens_np = self.req_states.num_computed_tokens_np[slots]
        kappas = (
            self._kappa_verify,
            self._kappa_ctx,
            self._kappa_draft,
            self._kappa_draft_ctx,
        )
        if (
            hint is not None
            and not (num_reqs == 1 and self._mean_survival_ema is not None)
            and num_obs == len(slots)
            and num_reqs == len(slots)
            and num_sampling_requests == len(slots)
            and hint[2] == self._stale_idx
            and hint[3] == id(self._cost_surface)
            and hint[5] == kappas
            and np.array_equal(slots, hint[0])
            and np.array_equal(slot_valid, hint[1])
            and np.array_equal(ctx_lens_np, hint[4])
        ):
            rate_active, rate_bypass = hint[6], hint[7]
        else:
            max_drafts = self._max_draft_budget(num_reqs, int(slot_valid.sum()))
            scores = self._score_draft_survival(
                slots,
                slot_valid,
                max_drafts,
                update_ema=False,
                blend_b1_ema=True,
                obs_mask=obs_mask,
            )
            verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
                num_reqs, num_reqs, max_drafts, context_lens=ctx_lens_np
            )
            rate_bypass = float(num_sampling_requests) / max(
                float(verify_ms[0]) + draft_skip_ms, 1e-6
            )
            rate_active = float(num_sampling_requests) / max(
                float(verify_ms[0]) + draft_active_ms, 1e-6
            )
            if max_drafts > 0:
                exp_acc = float(num_sampling_requests) + np.cumsum(
                    scores, dtype=np.float64
                )
                denom = np.maximum(verify_ms[1:] + draft_active_ms, 1e-6)
                rate_active = max(rate_active, float(np.max(exp_acc / denom)))

        if skipping:
            skip = rate_bypass > rate_active
            self._skip_enter_streak = _SKIP_DRAFTS_ENTER_STREAK if skip else 0
        elif rate_bypass > rate_active * _SKIP_DRAFTS_HYSTERESIS:
            self._skip_enter_streak += 1
            skip = self._skip_enter_streak >= _SKIP_DRAFTS_ENTER_STREAK
        else:
            self._skip_enter_streak, skip = 0, False
        return skip, "apply"

    def record_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        *,
        num_written_steps: int | None = None,
    ) -> None:
        """Publish this step's raw confidences and kick off async D2H copy."""
        self._pure_decode_skip_hint = None
        num_reqs = input_batch.num_reqs
        write_idx = self._stale_idx
        self._ensure_stale_synced(write_idx)
        self._stale_idx = (write_idx + 1) % len(self._stale_confidences)

        self._confidence_probs[input_batch.idx_mapping] = confidence_probs[:num_reqs]
        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._confidence_probs)
        if self._early_exit is not None:
            self._stale_num_drafted[write_idx].gpu.copy_(
                self._early_exit.num_drafted_per_req
            )
            self._stale_slots[write_idx] = input_batch.idx_mapping_np.copy()
        written = (
            self.num_speculative_steps
            if num_written_steps is None
            else max(0, min(int(num_written_steps), self.num_speculative_steps))
        )
        idx_np = input_batch.idx_mapping_np
        self._gpu_valid_steps[idx_np] = written
        self._stale_valid_steps[write_idx][:] = self._gpu_valid_steps
        obs_idx = idx_np[
            input_batch.num_computed_tokens_np
            + _non_draft_scheduled_tokens(input_batch)
            >= input_batch.prefill_len_np
        ]
        self._gpu_confidence_observed[obs_idx] = True
        self._stale_observed[write_idx][:] = self._gpu_confidence_observed

        current_stream = torch.accelerator.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            if self._early_exit is not None:
                self._stale_num_drafted[write_idx].copy_to_cpu()
            self._copy_events[write_idx].record()
        self._stale_synced[write_idx] = False

    def _price_draft_budget_rank0(
        self,
        slots: np.ndarray,
        eligible_drafts: np.ndarray,
        num_non_draft_tokens: np.ndarray,
        ctx_lens_np: np.ndarray,
        is_decode_req: np.ndarray,
        sampling_mask: np.ndarray,
        max_draft_budget: int,
    ) -> tuple[np.ndarray, tuple[int, int, float, float]]:
        """Score survival and select optimal draft and early-exit budgets."""
        num_sampling_reqs = int(np.count_nonzero(sampling_mask))
        scores = self._score_draft_survival(
            slots, eligible_drafts, max_draft_budget, update_ema=True
        )
        draft_cum_gain = np.concatenate(([0.0], np.cumsum(scores, dtype=np.float64)))
        mixed_non_decode_graph = bool(
            np.any(~is_decode_req & ~((num_non_draft_tokens == 1) & (ctx_lens_np > 0)))
        )
        num_non_draft_total = int(num_non_draft_tokens.sum())
        surface = self._cost_surface
        pure_decode = not np.any(~is_decode_req)
        raw_v_base: np.ndarray | None = None
        raw_v_ctx: np.ndarray | None = None
        raw_d_comp: tuple[float, float, float] | None = None
        if surface is not None and pure_decode and not mixed_non_decode_graph:
            raw_v_base, raw_v_ctx = surface.estimate_verify_components(
                len(slots),
                num_non_draft_total,
                max_draft_budget,
                0.0,
                context_lens=ctx_lens_np,
                use_cudagraph=True,
            )
            d_base, d_ctx, d_skip = surface.estimate_draft_components(
                len(slots), 0.0, context_lens=ctx_lens_np
            )
            raw_d_comp = (d_base, d_ctx, d_skip)
            verify_ms = np.maximum(
                raw_v_base * self._kappa_verify + raw_v_ctx * self._kappa_ctx, 1e-6
            )
            draft_active_ms = max(
                d_base * self._kappa_draft + d_ctx * self._kappa_draft_ctx, 1e-6
            )
            draft_skip_ms = max(d_skip * self._kappa_draft, 0.0)
        else:
            verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
                len(slots),
                num_non_draft_total,
                max_draft_budget,
                context_lens=ctx_lens_np,
                use_cudagraph=not mixed_non_decode_graph,
            )
        if np.any(~is_decode_req) and max_draft_budget > 0 and num_sampling_reqs > 0:
            self._pure_decode_skip_hint = None
            self._last_live_cost_hint = None
            dec_ctx = ctx_lens_np[sampling_mask] + np.maximum(
                0, num_non_draft_tokens[sampling_mask] - 1
            )
            dec_verify_ms, dec_draft_ms, _ = self._estimate_step_costs(
                num_sampling_reqs,
                num_sampling_reqs,
                max_draft_budget,
                context_lens=dec_ctx,
                use_cudagraph=True,
            )
            early_exit_budget, step_rate = _select_optimal_budget(
                num_sampling_reqs, draft_cum_gain, dec_verify_ms, dec_draft_ms
            )
            draft_budget, _ = _select_optimal_budget(
                num_sampling_reqs,
                draft_cum_gain,
                verify_ms,
                0.0,
                hurdle_rate=step_rate,
            )
            stop_thresh = float(dec_draft_ms / self.num_speculative_steps * step_rate)
            return draft_cum_gain, (
                draft_budget,
                early_exit_budget,
                stop_thresh,
                step_rate,
            )

        draft_budget, step_rate = _select_optimal_budget(
            num_sampling_reqs, draft_cum_gain, verify_ms, draft_active_ms
        )
        if (
            surface is not None
            and raw_v_base is not None
            and raw_v_ctx is not None
            and raw_d_comp is not None
            and 0 <= draft_budget < len(raw_v_base)
        ):
            self._last_live_cost_hint = (
                len(slots),
                num_non_draft_total + draft_budget,
                id(surface),
                ctx_lens_np.copy(),
                float(raw_v_base[draft_budget]),
                float(raw_v_ctx[draft_budget]),
                raw_d_comp[0],
                raw_d_comp[1],
                raw_d_comp[2],
            )
        else:
            self._last_live_cost_hint = None
        if (
            self._cost_surface is not None
            and not np.any(~is_decode_req)
            and num_sampling_reqs == len(slots)
            and int(num_non_draft_tokens.sum()) == len(slots)
            and int(eligible_drafts.sum()) > 0
        ):
            rate_bypass = float(num_sampling_reqs) / max(
                float(verify_ms[0]) + draft_skip_ms, 1e-6
            )
            self._pure_decode_skip_hint = (
                slots.copy(),
                eligible_drafts.copy(),
                self._stale_idx,
                id(self._cost_surface),
                ctx_lens_np.copy(),
                (
                    self._kappa_verify,
                    self._kappa_ctx,
                    self._kappa_draft,
                    self._kappa_draft_ctx,
                ),
                float(step_rate),
                rate_bypass,
            )
        else:
            self._pure_decode_skip_hint = None
        if int(eligible_drafts.sum()) == 0 and num_sampling_reqs > 0:
            early_exit_budget = num_sampling_reqs * self.num_speculative_steps
            stop_thresh = 0.0
        else:
            early_exit_budget = draft_budget
            stop_thresh = float(
                draft_active_ms / self.num_speculative_steps * step_rate
            )
        return draft_cum_gain, (draft_budget, early_exit_budget, stop_thresh, 0.0)

    def _resolve_budget_and_sync_tp(
        self,
        rank0_pricing: tuple[int, int, float, float] | None,
        *,
        max_draft_budget: int,
        num_draft_reqs: int,
    ) -> tuple[int, int, bool, float]:
        """Apply probe/deadzone overrides on rank 0 and sync across TP."""
        payload: tuple[int, int, float, bool, bool, float] | None = None
        if self._is_tp_rank_0:
            assert rank0_pricing is not None
            db, eb, stop_thresh, hr = rank0_pricing
            up = dp = False
            if self._verify_probe_pending and max_draft_budget > 0:
                if db == 0 and num_draft_reqs > 0:
                    db, up = min(num_draft_reqs, max_draft_budget), True
            elif (
                max_draft_budget > 0
                and db == 0
                and not self._skipping_drafts
                and self._consecutive_zero_verify_steps + 1 >= self._skip_probe_interval
                and num_draft_reqs > 0
            ):
                db = min(num_draft_reqs, max_draft_budget)
                up = dp = True
            payload = (db, max(eb, db) if up else eb, stop_thresh, up, dp, hr)

        if max_draft_budget > 0:
            self._verify_probe_pending = False
        synced = get_tp_group().broadcast_object(payload, src=0)
        assert synced is not None
        db, eb, self._draft_stop_threshold, up, dp, hr = synced
        if dp:
            self._consecutive_zero_verify_steps = 0
            self._skip_probe_interval = min(
                self._skip_probe_interval * 2, _SKIP_DRAFTS_PROBE_INTERVAL_MAX
            )
        elif up:
            self._consecutive_zero_verify_steps = 0
        elif max_draft_budget > 0 and db == 0:
            self._consecutive_zero_verify_steps += 1
        elif db > 0:
            self._consecutive_zero_verify_steps = 0
            if not self._skipping_drafts:
                self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        return db, eb, up, hr

    def get_num_tokens(
        self,
        scheduled_tokens: np.ndarray,
        scheduled_drafts: np.ndarray,
        slots: np.ndarray,
    ) -> int:
        """Token count once the draft budget is trimmed to fit."""
        assert self.cost_tables is not None
        raw_scheduled_drafts = scheduled_drafts
        num_non_draft_tokens = scheduled_tokens - raw_scheduled_drafts
        ctx_lens_np = self.req_states.num_computed_tokens_np[slots]
        prefill_lens_np = self.req_states.prefill_len.np[slots]
        is_decode_req = ctx_lens_np >= prefill_lens_np
        eligible_drafts = np.where(
            is_decode_req,
            np.minimum(raw_scheduled_drafts, self._available_draft_slots[slots]),
            0,
        )
        max_draft_budget = self._max_draft_budget(
            scheduled_tokens.shape[0], int(eligible_drafts.sum())
        )
        sampling_mask = ctx_lens_np + num_non_draft_tokens >= prefill_lens_np
        num_sampling_reqs = int(np.count_nonzero(sampling_mask))

        draft_cum_gain: np.ndarray | None = None
        rank0_pricing: tuple[int, int, float, float] | None = None
        if self._is_tp_rank_0:
            draft_cum_gain, rank0_pricing = self._price_draft_budget_rank0(
                slots,
                eligible_drafts,
                num_non_draft_tokens,
                ctx_lens_np,
                is_decode_req,
                sampling_mask,
                max_draft_budget,
            )

        draft_budget, early_exit_budget, uniform_probe_one, mixed_hurdle_rate = (
            self._resolve_budget_and_sync_tp(
                rank0_pricing,
                max_draft_budget=max_draft_budget,
                num_draft_reqs=int(np.count_nonzero(eligible_drafts > 0)),
            )
        )
        is_mixed = bool(
            np.any(~is_decode_req) and max_draft_budget > 0 and num_sampling_reqs > 0
        )
        self._batch_budget = _BatchDraftBudget(
            eligible_drafts,
            num_non_draft_tokens,
            draft_budget,
            int(raw_scheduled_drafts.sum()),
            uniform_probe_one,
            early_exit_budget,
            draft_cum_gain,
            num_sampling_reqs,
            ctx_lens_np,
            is_mixed,
            mixed_hurdle_rate,
        )
        return int(num_non_draft_tokens.sum()) + draft_budget

    def refill_draft_budget(
        self,
        batch_desc: "BatchExecutionDescriptor",
        dp_sync_state: "DPSyncState | None",
        num_tokens: int,
        *,
        decode_graph_eligible: bool,
    ) -> int:
        """Admit more scheduled drafts within a DP-synced varlen decode graph."""
        batch_budget = self._batch_budget
        if (
            batch_budget is None
            or dp_sync_state is None
            or not decode_graph_eligible
            or batch_desc.cg_mode != CUDAGraphMode.FULL
            or batch_desc.max_query_len is None
            or num_tokens >= batch_desc.num_tokens
        ):
            return num_tokens
        drafts = batch_budget.eligible_drafts
        budget = batch_budget.draft_budget
        num_non_draft_tokens = int(batch_budget.num_non_draft_tokens.sum())
        max_graph_budget = min(
            int(drafts.sum()),
            self._max_total_logits - drafts.shape[0] * self.num_bonus_tokens,
            batch_desc.num_tokens - num_non_draft_tokens,
        )
        if max_graph_budget <= budget:
            return num_tokens
        peer_active = dp_sync_state.max_unpadded_tokens
        has_active_verify = bool(
            self._cost_surface is not None
            and self._cost_surface.has_active_token_cost_in_graph(batch_desc.num_tokens)
            and peer_active > 0
        )
        free_budget = min(
            max_graph_budget, max(budget, peer_active - num_non_draft_tokens)
        )
        if self._cost_surface is None or not has_active_verify:
            new_budget = max_graph_budget
        elif batch_budget.num_sampling_requests <= 0:
            new_budget = free_budget
        else:
            new_budget = 0
            if self._is_tp_rank_0:
                if batch_budget.draft_cum_gain is None:
                    new_budget = free_budget
                else:
                    v_ms, d_ms, _ = self._estimate_step_costs(
                        drafts.shape[0],
                        num_non_draft_tokens,
                        max_graph_budget,
                        context_lens=batch_budget.ctx_lens_np,
                    )
                    gains = batch_budget.draft_cum_gain[budget : max_graph_budget + 1]
                    eff_v = np.maximum(v_ms[budget:], v_ms[free_budget])
                    hr = (
                        batch_budget.mixed_hurdle_rate
                        if batch_budget.is_mixed_prefill
                        else 0.0
                    )
                    n_samp = batch_budget.num_sampling_requests
                    delta, _ = _select_optimal_budget(
                        n_samp, gains, eff_v, d_ms, hurdle_rate=hr
                    )
                    new_budget = budget + delta
            new_budget = get_tp_group().broadcast_object(new_budget, src=0)
        if new_budget > budget:
            self._batch_budget = batch_budget._replace(
                draft_budget=new_budget,
                uniform_probe_one=False,
                early_exit_budget=max(batch_budget.early_exit_budget, new_budget),
            )
            budget = new_budget
        return num_non_draft_tokens + budget

    def get_scheduled_tokens_upper_bound(self) -> np.ndarray:
        """Tight per-request CPU upper bound on tokens executed after reallocation."""
        batch_budget = self._batch_budget
        assert batch_budget is not None
        per_req_cap = (
            min(1, batch_budget.draft_budget)
            if batch_budget.uniform_probe_one
            else batch_budget.draft_budget
        )
        return batch_budget.num_non_draft_tokens + np.minimum(
            batch_budget.eligible_drafts, np.int32(per_req_cap)
        )

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget."""
        batch_budget = self._batch_budget
        assert batch_budget is not None
        eligible_drafts = batch_budget.eligible_drafts
        draft_budget = batch_budget.draft_budget
        num_drafts = int(num_draft_tokens_per_req.sum())
        eligible_total = int(eligible_drafts.sum())
        if draft_budget == num_drafts and eligible_total == num_drafts:
            return num_scheduled_tokens, cu_num_logits_np

        num_non_draft_tokens = num_scheduled_tokens - num_draft_tokens_per_req
        if draft_budget == 0:
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        # Keep raw cu_num_logits_np when draft_budget > 0 for BatchSharder.
        if draft_budget >= eligible_total:
            return num_non_draft_tokens + eligible_drafts, cu_num_logits_np

        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        remaining = draft_budget
        active = np.flatnonzero(eligible_drafts > 0)
        while remaining > 0:
            caps = eligible_drafts[active] - draft_lens_cpu[active]
            share = remaining // len(active)
            if share > 0:
                add = np.minimum(caps, share)
                draft_lens_cpu[active] += add
                remaining -= int(add.sum())
                active = active[caps > add]
            else:
                draft_lens_cpu[active[:remaining]] += 1
                remaining = 0
        return num_non_draft_tokens + draft_lens_cpu, cu_num_logits_np

    def _stage_host_reallocation(
        self, admitted_np: np.ndarray, num_non_draft_tokens: np.ndarray, num_tokens: int
    ) -> None:
        num_reqs = len(admitted_np)
        cu_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
        cu_logits_np[0] = 0
        np.cumsum(admitted_np + self.num_bonus_tokens, out=cu_logits_np[1:])
        async_tensor_h2d(cu_logits_np, out=self._cu_num_logits[: num_reqs + 1])

        qsl_np = np.empty(self.query_start_loc.shape[0], dtype=np.int32)
        qsl_np[0] = 0
        np.cumsum(admitted_np + num_non_draft_tokens, out=qsl_np[1 : num_reqs + 1])
        qsl_np[num_reqs + 1 :] = num_tokens
        async_tensor_h2d(qsl_np, out=self.query_start_loc)

    def _admit_host_drafts(
        self, batch_budget: _BatchDraftBudget, num_reqs: int
    ) -> np.ndarray:
        eligible = batch_budget.eligible_drafts
        budget = batch_budget.draft_budget
        if budget == 0:
            return np.zeros(num_reqs, dtype=np.int32)
        if batch_budget.uniform_probe_one:
            elig_idx = np.flatnonzero(eligible > 0)
            if budget < len(elig_idx):
                start = self._tie_step % len(elig_idx)
                self._tie_step += 1
                elig_idx = np.roll(elig_idx, -start)[:budget]
            admitted = np.zeros(num_reqs, dtype=np.int32)
            admitted[elig_idx] = 1
            return admitted
        if budget >= int(eligible.sum()):
            return eligible
        return np.minimum(eligible, budget)

    def reallocate_drafts(
        self,
        idx_mapping: torch.Tensor,
        *,
        cu_num_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, AdmittedDraftCounts | None]:
        """Rank and admit `draft_budget` slots on device or host."""
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        eligible_drafts = batch_budget.eligible_drafts
        num_non_draft_tokens = batch_budget.num_non_draft_tokens
        draft_budget = batch_budget.draft_budget
        raw_total_drafts = batch_budget.raw_total_drafts
        if self._early_exit is not None:
            self._early_exit.set_stop_params(
                self._draft_stop_threshold, batch_budget.early_exit_budget
            )
            self._early_exit_params_set_this_step = True
        if (
            cu_num_logits is not None
            and draft_budget > 0
            and draft_budget == raw_total_drafts
        ):
            self.last_per_req_draft_ub = eligible_drafts
            return cu_num_logits, self.query_start_loc, draft_budget, None

        num_reqs = idx_mapping.shape[0]
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget
        eligible_total = int(eligible_drafts.sum())
        needs_gpu_ranking = (
            not batch_budget.uniform_probe_one
            and 0 < draft_budget < eligible_total
            and int(np.count_nonzero(eligible_drafts > 0)) > 1
        )
        capacities = self._batch_draft_capacity[:num_reqs]
        if not needs_gpu_ranking:
            admitted_np = self._admit_host_drafts(batch_budget, num_reqs)
            self.last_per_req_draft_ub = admitted_np
            self._stage_host_reallocation(admitted_np, num_non_draft_tokens, num_tokens)
        else:
            self.last_per_req_draft_ub = np.minimum(eligible_drafts, draft_budget)
            async_tensor_h2d(eligible_drafts, out=capacities)
            tie_step = self._tie_step
            self._tie_step = tie_step + 1
            assign_draft_token_budget(
                self._confidence_probs,
                idx_mapping,
                capacities,
                draft_budget,
                self._draft_survival,
                tie_offset=tie_step % max(1, num_reqs),
            )
            get_tp_group().broadcast(capacities, src=0)

            num_non_draft_gpu = self._num_non_draft_tokens[:num_reqs]
            async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_gpu)
            self._cu_num_logits[:1].zero_()
            torch.cumsum(
                capacities + self.num_bonus_tokens,
                dim=0,
                out=self._cu_num_logits[1 : num_reqs + 1],
            )
            self.query_start_loc[:1].zero_()
            torch.cumsum(
                capacities + num_non_draft_gpu,
                dim=0,
                out=self.query_start_loc[1 : num_reqs + 1],
            )
            self.query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        admitted_drafts = None
        if self._copy_admitted_drafts_to_host and draft_budget > 0:
            if needs_gpu_ranking:
                admitted_cpu = self._admitted_drafts_cpu[:num_reqs]
                cur_stream = torch.accelerator.current_stream(self.req_states.device)
                self._copy_stream.wait_stream(cur_stream)
                with stream(self._copy_stream, cur_stream):
                    admitted_cpu.copy_(capacities, non_blocking=True)
                    self._admitted_drafts_event.record()
                admitted_drafts = AdmittedDraftCounts(
                    admitted_cpu, self._admitted_drafts_event
                )
            elif draft_budget < raw_total_drafts:
                admitted_drafts = AdmittedDraftCounts.from_cpu(admitted_np)
        cu_out = self._cu_num_logits[: num_reqs + 1]
        return cu_out, self.query_start_loc, draft_budget, admitted_drafts


def maybe_create_adaptive_verification_manager(
    *,
    enable_adaptive_verification: bool,
    attn_groups: list[list["AttentionGroup"]],
    req_states: "RequestState",
    query_start_loc: torch.Tensor,
    num_bonus_tokens: int,
    max_total_logits: int,
    vllm_config: "VllmConfig",
    target_layer_names: set[str] | None = None,
    additional_attn_cg_support: tuple[AttentionCGSupport, str | None] | None = None,
    copy_admitted_drafts_to_host: bool = False,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    backend = get_query_lens_mismatch_unsupported_backend(
        attn_groups, checked_layer_names=target_layer_names
    )
    if backend is not None:
        raise ValueError(
            "Adaptive verification trims verification requests on device, which"
            f" the {backend} attention backend does not support. Pass "
            "enable_adaptive_verification=false in the speculative config, or "
            "use a backend that does."
        )

    max_query_len = req_states.num_speculative_steps + num_bonus_tokens
    unsupported = get_varlen_cudagraph_unsupported_backend(
        attn_groups, vllm_config, max_query_len, checked_layer_names=target_layer_names
    )
    if unsupported is None and additional_attn_cg_support is not None:
        additional_support, additional_backend = additional_attn_cg_support
        if additional_support != AttentionCGSupport.ALWAYS:
            unsupported = additional_backend, None
    if unsupported is not None:
        backend, bound = unsupported
        allowed = "none" if bound is None else f"at most {bound}"
        raise ValueError(
            "Adaptive verification replays decode cudagraphs whose per-request "
            f"query lengths vary up to {max_query_len}, but {backend} allows "
            f"{allowed}. Pass enable_adaptive_verification=false in the "
            "speculative config, or use a backend that does."
        )

    assert vllm_config.speculative_config is not None
    supports_skip_drafts = (
        vllm_config.speculative_config.speculator_config.supports_skip_drafts
    )
    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        max_concurrent_batches=vllm_config.max_concurrent_batches,
        supports_skip_drafts=supports_skip_drafts,
    )
