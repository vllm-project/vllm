# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import vllm.envs as envs
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.async_utils import StepTimingSample, new_d2h_stream, stream
from vllm.v1.worker.gpu.attn_utils import (
    get_query_lens_mismatch_unsupported_backend,
    get_varlen_cudagraph_unsupported_backend,
)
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
_PROFILE_REPLAYS = 5
_PROFILE_2D_REPLAYS = 3
_LIVE_EMA_WARMUP_STEPS = 8
_LIVE_TP_SYNC_INTERVAL = 64
_SKIP_DRAFTS_HYSTERESIS = 1.02
_SKIP_DRAFTS_ENTER_STREAK = 3
_SKIP_DRAFTS_PROBE_INTERVAL = 32
_SKIP_DRAFTS_PROBE_INTERVAL_MAX = 256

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
    # [max_num_reqs, num_steps]
    confidence_probs_ptr,
    confidence_probs_stride,
    # [num_reqs]
    idx_mapping_ptr,
    # [num_reqs]
    capacities_ptr,
    # [max_num_reqs * num_steps]
    survival_ptr,
    num_reqs,
    draft_budget,
    tie_offset,
    NUM_STEPS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_CUMULATIVE: tl.constexpr = False,
):
    # Survival probabilities are non-negative, so their float bits order like
    # the values; ineligible slots store -1 to rank below every real draft.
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
            # Sanitize non-finite / out-of-range confidences and canonicalize
            # -0.0 -> +0.0 so int32 bit-order binary search stays in [0, 1.0].
            prob = tl.where(
                (prob > 0.0) & (prob < float("inf")), tl.minimum(prob, 1.0), 0.0
            )
            # Tree mode passes pre-multiplied ancestor-closed cumulative
            # arrival probabilities S(u) ordered non-increasingly.
            survival = prob + 0.0 if IS_CUMULATIVE else survival * prob + 0.0
            bits = tl.where(step < capacity, survival.to(tl.int32, bitcast=True), -1)
            tl.store(survival_ptr + reqs * NUM_STEPS + step, bits, mask=mask)
    tl.debug_barrier()

    # Binary search the largest threshold that still admits draft_budget slots.
    num_slots = num_reqs * NUM_STEPS
    lo = 0
    hi = 0x7F800000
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

    # Admit every slot above the threshold and rotate ties fairly across steps.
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
    is_cumulative: bool = False,
    tie_offset: int = 0,
) -> None:
    """Admit the globally best `draft_budget` draft slots, in place.

    Every (request, step) slot is scored by its survival probability, the running
    product of that request's per-position confidences (or directly by
    pre-multiplied monotone cumulative tree arrival probabilities when
    `is_cumulative=True`), and the highest scores win. Survival only decreases
    along each request's physical node order, so the winners always form a
    connected rooted prefix and only per-request counts are needed.

    `capacities` enters holding each request's scheduled draft count (which bounds its
    eligible slots) and leaves holding the admitted count. The caller only calls this
    when `draft_budget < capacities.sum()`, so every winner is a real draft slot.
    `survival` is int32 scratch with room for `num_reqs * num_steps` slots.
    """
    num_reqs = int(idx_mapping.shape[0])
    if num_reqs <= 0:
        return
    num_steps = confidence_probs.shape[1]
    _assign_draft_token_budget_kernel[(1,)](
        confidence_probs,
        confidence_probs.stride(0),
        idx_mapping,
        capacities,
        survival,
        num_reqs,
        draft_budget,
        int(tie_offset) % num_reqs,
        NUM_STEPS=num_steps,
        BLOCK_REQS=256,
        BLOCK_SIZE=1024,
        IS_CUMULATIVE=is_cumulative,
        num_warps=8,
    )


@dataclass(slots=True)
class _LiveTimingSlot:
    """One non-blocking same-stream timing slot for online EMA calibration."""

    verify_start: torch.Event
    verify_end: torch.Event
    commit_start: torch.Event
    commit_end: torch.Event
    draft_start: torch.Event
    draft_end: torch.Event
    actual_commit_tokens_cpu: torch.Tensor
    pred_verify_ms: float = 0.0
    pred_verify_base_ms: float = 0.0
    pred_verify_ctx_ms: float = 0.0
    pred_draft_ms: float = 0.0
    pred_draft_base_ms: float = 0.0
    pred_draft_ctx_ms: float = 0.0
    commit_num_reqs: int = 0
    skipped_drafts: bool = False
    verify_recorded: bool = False
    commit_recorded: bool = False
    armed: bool = False

    @classmethod
    def create(cls, device: torch.device) -> "_LiveTimingSlot":
        def _ev() -> torch.Event:
            return torch.Event(enable_timing=True, device=device)

        return cls(
            verify_start=_ev(),
            verify_end=_ev(),
            commit_start=_ev(),
            commit_end=_ev(),
            draft_start=_ev(),
            draft_end=_ev(),
            actual_commit_tokens_cpu=torch.zeros(
                1,
                dtype=torch.int32,
                pin_memory=current_platform.is_pin_memory_available(),
            ),
        )


class UndraftedConfidence:
    """Per-slot, per-position confidence estimates for positions an early drafting
    stop skipped: the running mean of the slot's confidences at that position over
    the proposals that drafted it, shrunk towards the same mean over all slots."""

    # Pseudo-observations of the population mean each slot starts with.
    PRIOR_COUNT = 20.0
    # Most observations kept per slot and position, and per position over all slots;
    # older ones are scaled down so the means follow recent confidences.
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
        """Folds in one proposal: for each of its slots, the confidences at the
        positions it drafted. `confidences` and `num_drafted` are indexed by slot."""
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
        # A position no slot has drafted yet starts at 0.5.
        population = (self.population_sums + 0.5) / (self.population_counts + 1.0)
        return (self.sums[slots] + self.PRIOR_COUNT * population) / (
            self.counts[slots] + self.PRIOR_COUNT
        )


def _rescale_counts(sums: np.ndarray, counts: np.ndarray, limit: float) -> None:
    """Scales entries with more than `limit` observations down to `limit`, keeping
    their means."""
    over = counts > limit
    scale = limit / counts[over]
    sums[over] *= scale
    counts[over] *= scale


def fill_undrafted(
    confidences: np.ndarray, num_drafted: np.ndarray, estimates: np.ndarray
) -> np.ndarray:
    """`confidences` with each row's positions at or past its draft count replaced
    by `estimates`."""
    undrafted = np.arange(confidences.shape[1]) >= num_drafted[:, None]
    return np.where(undrafted, estimates, confidences)


def _non_draft_scheduled_tokens(input_batch: "InputBatch") -> np.ndarray:
    drafts = getattr(input_batch, "num_draft_tokens_per_req", None)
    if drafts is not None:
        return input_batch.num_scheduled_tokens - drafts
    return input_batch.num_scheduled_tokens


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
    draft_active_ms: float = 0.0
    num_decode_commit_reqs: int = 0
    is_mixed_prefill: bool = False
    mixed_hurdle_rate: float = 0.0
    is_dp_forced_tree_zero: bool = False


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
        self,
        *,
        is_tp_rank_0: bool = True,
        supports_skip_drafts: bool = False,
        is_tree_mode: bool = False,
        dp_size: int = 1,
    ) -> None:
        """Initialize all host-side runtime/calibration fields cleanly."""
        self.is_tree_mode = bool(is_tree_mode)
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        self._cost_surface: CostSurface2D | None = None
        self._cudagraph_limit = 0
        self._capture_sizes: tuple[int, ...] = ()
        self._batch_budget: _BatchDraftBudget | None = None
        self.last_per_req_draft_ub: np.ndarray | None = None
        self._dp_size = max(1, int(dp_size))
        self._is_tp_rank_0 = is_tp_rank_0
        self.supports_skip_drafts = supports_skip_drafts
        self._kappa_verify = 1.0
        self._kappa_ctx = 1.0
        self._kappa_draft = 1.0
        self._kappa_draft_ctx = 1.0
        self._kappa_commit = 1.0
        self._live_step_count = 0
        self._live_sync_step = 0
        self._live_slots: list[_LiveTimingSlot] = []
        self._live_slot_idx = 0
        self._active_live_slot: _LiveTimingSlot | None = None
        self._skipping_drafts = False
        self._consecutive_skipped_steps = 0
        self._consecutive_zero_verify_steps = 0
        self._skip_enter_streak = 0
        self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._skip_probe_warmup_steps = 0
        self._verify_probe_pending = False
        self._mean_survival_ema: np.ndarray | None = None
        self._mean_survival_ema_observed: np.ndarray | None = None
        self._cold_prior: np.ndarray | None = None
        self._cold_prior_gpu: torch.Tensor | None = None
        self._tie_step = 0
        self._available_draft_slots: np.ndarray = np.empty(0, dtype=np.int32)
        self._copy_events: list[torch.Event] | None = None
        self._pending_resets: list[set[int]] = []
        self._stale_synced: list[bool] = []
        self._gpu_confidence_observed: np.ndarray = np.empty(0, dtype=np.bool_)
        self._stale_observed: list[np.ndarray] = []
        self._gpu_valid_steps: np.ndarray = np.empty(0, dtype=np.int32)
        self._stale_valid_steps: list[np.ndarray] = []
        self._early_exit: DraftEarlyExit | None = None
        self._early_exit_params_set_this_step: bool = False
        self._draft_stop_threshold = 0.0
        self._stale_num_drafted: list[CpuGpuBuffer] = []
        self._stale_slots: list[np.ndarray] = []
        self._undrafted: UndraftedConfidence | None = None

    @property
    def pending_draft_budget(self) -> int | None:
        return (
            self._batch_budget.draft_budget if self._batch_budget is not None else None
        )

    @property
    def pending_use_tree_verify(self) -> bool | None:
        if self._batch_budget is None:
            return None
        return bool(
            self.is_tree_mode
            and (
                self._batch_budget.draft_budget > 0
                or self._batch_budget.is_dp_forced_tree_zero
            )
        )

    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        copy_admitted_drafts_to_host: bool = False,
        max_concurrent_batches: int = 2,
        supports_skip_drafts: bool = False,
        is_tree_mode: bool = False,
        dp_size: int = 1,
    ):
        self.req_states = req_states
        self.num_speculative_steps = req_states.num_speculative_steps
        device = req_states.device
        self._copy_stream = new_d2h_stream(device)

        self.num_bonus_tokens = num_bonus_tokens
        # Rejection sampling verifies logits in one contiguous chunk; the
        # chunked path indexes by scheduled (untrimmed) offsets and cannot
        # address the compacted layout, so the budget must fit one chunk.
        self._max_total_logits = max_total_logits
        self.query_start_loc = query_start_loc
        self._init_runtime_state(
            is_tp_rank_0=get_tp_group().rank_in_group == 0,
            supports_skip_drafts=supports_skip_drafts,
            is_tree_mode=is_tree_mode,
            dp_size=dp_size,
        )
        if self.is_tree_mode and self.num_speculative_steps > 0:
            # Tree slots store cumulative arrival probabilities S(u), not all-1.
            self._cold_prior = 0.8 ** np.arange(
                self.num_speculative_steps, dtype=np.float32
            )
            self._cold_prior_gpu = torch.from_numpy(self._cold_prior).to(device)
        if self._is_tp_rank_0:
            self._live_slots = [
                _LiveTimingSlot.create(device)
                for _ in range(max(3, max_concurrent_batches + 2))
            ]
        max_num_reqs = req_states.max_num_reqs
        # Clamps async placeholder drafts against actual populated draft slots.
        self._available_draft_slots = np.full(
            max_num_reqs, self.num_speculative_steps, dtype=np.int32
        )
        self._confidence_probs = torch.empty(
            (max_num_reqs, self.num_speculative_steps),
            dtype=torch.float32,
            device=device,
        )
        self._batch_draft_capacity = torch.empty(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._draft_survival = torch.empty(
            max_num_reqs * self.num_speculative_steps, dtype=torch.int32, device=device
        )
        self._num_non_draft_tokens = torch.empty_like(query_start_loc[:-1])
        self._cu_num_logits = torch.empty_like(query_start_loc)

        # Batch-sharded sampling sizes its all-to-all from host counts, so it
        # needs the admitted split on the host.
        self._copy_admitted_drafts_to_host = copy_admitted_drafts_to_host
        if copy_admitted_drafts_to_host:
            self._admitted_drafts_cpu = torch.empty(
                max_num_reqs, dtype=torch.int32, pin_memory=True
            )
            self._admitted_drafts_event = torch.Event(blocking=True, device=device)

        # Ring of D2H slots (+1 extra so one landed slot is ready without stalling).
        num_slots = max(2, max_concurrent_batches + 1)
        self._stale_confidences = [
            CpuGpuBuffer(
                max_num_reqs,
                self.num_speculative_steps,
                dtype=torch.float32,
                device=device,
            )
            for _ in range(num_slots)
        ]
        self._copy_events = [
            torch.Event(blocking=True, device=device) for _ in range(num_slots)
        ]
        self._pending_resets = [set() for _ in range(num_slots)]
        self._stale_synced = [True] * num_slots
        self._gpu_confidence_observed = np.zeros(max_num_reqs, dtype=np.bool_)
        self._stale_observed = [
            np.zeros(max_num_reqs, dtype=np.bool_) for _ in range(num_slots)
        ]
        self._gpu_valid_steps = np.full(
            max_num_reqs, self.num_speculative_steps, dtype=np.int32
        )
        self._stale_valid_steps = [
            np.full(max_num_reqs, self.num_speculative_steps, dtype=np.int32)
            for _ in range(num_slots)
        ]
        self._stale_idx = 0
        self._early_exit_params_set_this_step = False
        for slot in self._stale_confidences:
            slot.np[:] = self._cold_prior_val()

    def _cold_prior_val(self) -> np.ndarray | float:
        return self._cold_prior if self._cold_prior is not None else 1.0

    def _reset_gpu_confidence_row(self, req_idx: int) -> None:
        if (
            self._cold_prior_gpu is not None
            and self._confidence_probs.device == self._cold_prior_gpu.device
        ):
            self._confidence_probs[req_idx].copy_(self._cold_prior_gpu)
        elif self._cold_prior is not None:
            async_tensor_h2d(self._cold_prior, out=self._confidence_probs[req_idx])
        else:
            self._confidence_probs[req_idx].fill_(1.0)

    def warmup_budget_kernel(self) -> None:
        """JIT the draft-budget kernel so the first binding step doesn't compile."""
        capacities = self._batch_draft_capacity[:1].fill_(self.num_speculative_steps)
        idx_mapping = torch.zeros(1, dtype=torch.int64, device=capacities.device)
        assign_draft_token_budget(
            self._confidence_probs,
            idx_mapping,
            capacities,
            1,
            self._draft_survival,
            is_cumulative=self.is_tree_mode,
        )

    def enable_draft_early_exit(self, early_exit: "DraftEarlyExit") -> None:
        """Serve a drafter that stops early: each step, hand it its stopping
        threshold and the draft budget. Positions a slot did not draft, at or past
        its count in `early_exit.num_drafted_per_req`, hold confidence 0, which
        would hold budgets to the stale proposal's depth, so budgets estimate them
        instead."""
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
        """Lazily wait for an in-flight D2H confidence copy right before read/reuse."""
        if not self._copy_events or (
            self._stale_synced and self._stale_synced[slot_idx]
        ):
            return
        if not self._copy_events[slot_idx].query():
            with gpu_sync_allowed():
                self._copy_events[slot_idx].synchronize()
        resets = self._pending_resets[slot_idx]
        reset_ids = list(resets) if resets else []
        if self._undrafted is not None:
            slots = self._stale_slots[slot_idx]
            if len(slots) > 0:
                # A slot reset since that proposal now belongs to a new request.
                if reset_ids:
                    slots = slots[~np.isin(slots, reset_ids)]
                self._undrafted.update(
                    self._stale_confidences[slot_idx].np,
                    self._stale_num_drafted[slot_idx].np,
                    slots,
                )
                self._stale_slots[slot_idx] = np.zeros(0, dtype=np.intp)
        if reset_ids:
            self._stale_confidences[slot_idx].np[reset_ids] = self._cold_prior_val()
            if self._undrafted is not None:
                self._stale_num_drafted[slot_idx].np[reset_ids] = (
                    self.num_speculative_steps
                )
            self._stale_observed[slot_idx][reset_ids] = False
            self._stale_valid_steps[slot_idx][reset_ids] = self.num_speculative_steps
            resets.clear()
        self._stale_synced[slot_idx] = True

    def add_request(self, req_idx: int) -> None:
        self._gpu_confidence_observed[req_idx] = False
        self._gpu_valid_steps[req_idx] = self.num_speculative_steps
        if self._undrafted is not None:
            self._undrafted.reset(req_idx)
        cold = self._cold_prior_val()
        for i, buf in enumerate(self._stale_confidences):
            if not self._stale_synced or self._stale_synced[i]:
                buf.np[req_idx] = cold
                if self._undrafted is not None:
                    self._stale_num_drafted[i].np[req_idx] = self.num_speculative_steps
                self._stale_observed[i][req_idx] = False
                self._stale_valid_steps[i][req_idx] = self.num_speculative_steps
            else:
                self._pending_resets[i].add(req_idx)
        self._reset_gpu_confidence_row(req_idx)
        self._available_draft_slots[req_idx] = self.num_speculative_steps

    def set_draft_availability(self, slots: np.ndarray, num_drafts: int) -> None:
        """Record how many valid drafts were actually populated for `slots`."""
        self._available_draft_slots[slots] = max(0, int(num_drafts))

    def batches_to_profile(
        self,
        capture_sizes: list[int],
        *,
        max_probe_reqs: int | None = None,
        enable_skip_probes: bool = True,
        committed_kv_blocks: int = 0,
        kv_block_size: int = 16,
        kv_group_capacities: (
            list[tuple[int, int]] | list[tuple[int, int, int]] | None
        ) = None,
        kv_cap_resolver: (
            Callable[[int, int], Sequence[tuple[int, ...]]] | None
        ) = None,
        kv_skip_cap_resolver: (
            Callable[[int, int], Sequence[tuple[int, ...]]] | None
        ) = None,
        max_model_len: int | None = None,
        max_swa_window: int = 0,
        has_full_attn: bool = True,
    ) -> Iterator[dict[str, int | bool]]:
        """Dummy-run kwargs whose step timings seed the 2D live cost surface."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        max_num_reqs = self.req_states.max_num_reqs
        if max_probe_reqs is not None:
            max_num_reqs = min(max_num_reqs, max(1, int(max_probe_reqs)))
        decode_width = self.num_speculative_steps + self.num_bonus_tokens
        eff_max_model_len = int(
            max_model_len
            if max_model_len is not None
            else self.req_states.max_model_len
        )
        if eff_max_model_len > 0:
            decode_width = max(1, min(decode_width, eff_max_model_len))

        l1 = max(
            0,
            min(
                envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN,
                eff_max_model_len - decode_width - 1,
            ),
        )
        page_size = max(1, int(kv_block_size))
        if not self.is_tree_mode:
            l0 = min(64, l1)
        elif l1 > 2 * page_size:
            # Anchor L0 two tokens before a KV page boundary so startup tree
            # commit probes exercise cross-page writes without collapsing l1-l0.
            l0 = max(
                page_size - 2,
                (min(max(64, page_size), l1) // page_size) * page_size - 2,
            )
        else:
            l0 = min(64, l1 // 4)

        from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
            find_max_feasible_ctx,
            visible_kv_pages,
        )

        def _norm_cap(
            c: tuple[int, ...], *, skip_drafts: bool = False
        ) -> tuple[int, int, int, int, int]:
            return (
                int(c[0]),
                max(1, int(c[1])),
                int(c[2]) if len(c) >= 3 else 0,
                max(1, int(c[3])) if len(c) >= 4 else 1,
                0 if skip_drafts else (max(0, int(c[4])) if len(c) >= 5 else 0),
            )

        caps: list[tuple[int, int, int, int, int]] = (
            [_norm_cap(c) for c in kv_group_capacities]
            if kv_group_capacities
            else (
                [(committed_kv_blocks, max(1, kv_block_size), 0, 1, 0)]
                if committed_kv_blocks > 0
                else []
            )
        )

        def _caps_for(
            ctx_len: int, q_len: int, *, skip_drafts: bool = False
        ) -> Sequence[tuple[int, int, int, int, int]]:
            resolver = kv_skip_cap_resolver if skip_drafts else kv_cap_resolver
            if resolver is not None:
                return [
                    _norm_cap(c, skip_drafts=skip_drafts)
                    for c in resolver(ctx_len, q_len)
                ]
            if skip_drafts and kv_cap_resolver is not None:
                return [
                    _norm_cap(c, skip_drafts=True)
                    for c in kv_cap_resolver(ctx_len, q_len)
                ]
            if skip_drafts:
                return [(b, bs, w, dcp, 0) for b, bs, w, dcp, _ in caps]
            return caps

        def _max_query_len(
            num_reqs: int,
            ctx_len: int,
            *,
            cap_to_decode: bool,
            skip_drafts: bool = False,
        ) -> int:
            if num_reqs <= 0:
                return 0
            q_hi = decode_width if cap_to_decode else max_num_tokens
            if eff_max_model_len > 0:
                q_hi = min(q_hi, eff_max_model_len - ctx_len)
            if q_hi <= 0:
                return 0
            if not caps and kv_cap_resolver is None and kv_skip_cap_resolver is None:
                return q_hi

            def _fits(q_cand: int) -> bool:
                for grp_blocks, grp_page_sz, grp_win, grp_dcp, extra_q in _caps_for(
                    ctx_len, q_cand, skip_drafts=skip_drafts
                ):
                    eff_extra = 0 if skip_drafts else extra_q
                    if eff_max_model_len > 0:
                        eff_extra = min(
                            eff_extra, max(0, eff_max_model_len - ctx_len - q_cand)
                        )
                    needed = visible_kv_pages(
                        ctx_len,
                        q_cand + eff_extra,
                        grp_page_sz,
                        grp_win,
                        dcp_size=grp_dcp,
                    )
                    if num_reqs * needed > grp_blocks:
                        return False
                return True

            if _fits(q_hi):
                return q_hi
            lo_q, hi_q = 0, q_hi - 1
            while lo_q < hi_q:
                mid_q = (lo_q + hi_q + 1) // 2
                if _fits(mid_q):
                    lo_q = mid_q
                else:
                    hi_q = mid_q - 1
            return lo_q

        def _legal_graph_intervals(
            ctx_len: int,
        ) -> list[tuple[int, list[tuple[int, int, int]]]]:
            """Legal `(B, lo_T, hi_T)` FULL intervals per capture bucket."""
            out: list[tuple[int, list[tuple[int, int, int]]]] = []
            prev = 0
            for cap in capture_sizes:
                if prev >= max_num_tokens:
                    break
                b_start = (prev + decode_width) // decode_width
                b_end = min(cap, max_num_reqs)
                rows: list[tuple[int, int, int]] = []
                for b in range(b_start, b_end + 1):
                    q = _max_query_len(b, ctx_len, cap_to_decode=True)
                    if q < 1 or (not self.is_tree_mode and q < decode_width):
                        break
                    lo = max(b, prev + 1)
                    hi = min(cap, b * q, max_num_tokens)
                    if lo <= hi:
                        rows.append((b, lo, hi))
                if rows:
                    out.append((cap, rows))
                prev = cap
            return out

        emitted: set[tuple[int, int, int, bool]] = set()

        def _emit_once(
            num_tokens: int,
            num_reqs: int,
            ctx_len: int,
            replays: int = _PROFILE_2D_REPLAYS,
            *,
            allow_skip_drafts: bool = False,
        ) -> Iterator[dict[str, int | bool]]:
            key = (num_tokens, num_reqs, ctx_len, allow_skip_drafts)
            if (
                key in emitted
                or num_reqs < 1
                or num_tokens < num_reqs
                or num_tokens > max_num_tokens
            ):
                return
            is_full = (
                cg_limit > 0
                and num_tokens <= cg_limit
                and num_tokens <= num_reqs * decode_width
            )
            q_staged = (
                decode_width
                if (is_full and not self.is_tree_mode)
                else cdiv(num_tokens, num_reqs)
            )
            q_lim = _max_query_len(
                num_reqs, ctx_len, cap_to_decode=False, skip_drafts=allow_skip_drafts
            )
            if q_staged > q_lim or num_tokens > num_reqs * q_lim:
                return
            emitted.add(key)
            extra = {"allow_skip_drafts": True} if allow_skip_drafts else {}
            for _ in range(replays):
                yield {
                    "num_tokens": num_tokens,
                    "num_reqs": num_reqs,
                    "context_len": ctx_len,
                    **extra,
                }

        self._capture_sizes = tuple(capture_sizes)
        cg_limit = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
        max_decode_tokens = min(max_num_tokens, max_num_reqs * decode_width)
        tail_limit = (
            min(max_num_tokens, max_num_reqs * eff_max_model_len)
            if eff_max_model_len > 0
            else max_num_tokens
        )
        tail_sizes: set[int] = set()
        if size := cg_limit:
            if size + 1 <= tail_limit:
                tail_sizes.add(size + 1)
            if size < max_decode_tokens:
                tail_sizes.add(min(size + size // 2, max_decode_tokens))
            while size < tail_limit:
                nxt = min(size * 2, tail_limit)
                if nxt < tail_limit and tail_limit - nxt < size // 2:
                    nxt = tail_limit
                size = nxt
                tail_sizes.add(size)
            tail_sizes -= set(capture_sizes)

        # 1. Legal FULL-graph decode grid at short anchor L0 (independent of L1).
        for _cap, rows in _legal_graph_intervals(l0):
            widest = max(rows, key=lambda r: r[2] - r[1])
            picked = {rows[0], rows[-1], widest}
            if rows[-1][0] - rows[0][0] >= 4:
                b_mid = math.isqrt(rows[0][0] * rows[-1][0])
                picked.add(min(rows, key=lambda r: abs(r[0] - b_mid)))
            replays = _PROFILE_2D_REPLAYS if len(picked) > 1 else _PROFILE_REPLAYS
            for b, lo, hi in sorted(picked):
                yield from _emit_once(hi, b, l0, replays)
                if lo < hi and b == widest[0]:
                    yield from _emit_once(lo, b, l0, replays)

        # 2. Deliberate Eager anchors at L0: inside-CG over-width + geometric tail.
        if cg_limit > 0:
            b_over_hi = min(max_num_reqs, (cg_limit - 1) // decode_width)
            over_bs = sorted(
                {
                    b
                    for b in (1, b_over_hi)
                    if 1 <= b <= max_num_reqs and b * decode_width < cg_limit
                }
            )
            for b in over_bs:
                for t in sorted({b * decode_width + 1, cg_limit, cg_limit + 1}):
                    if t > b * decode_width:
                        yield from _emit_once(t, b, l0)

        for num_tokens in sorted(tail_sizes):
            b_hi = min(num_tokens, max_num_reqs)
            while b_hi >= 1 and num_tokens > b_hi * _max_query_len(
                b_hi, l0, cap_to_decode=False
            ):
                b_hi -= 1
            if b_hi < 1:
                continue
            if num_tokens <= max_decode_tokens:
                b_lo = min(b_hi, max(1, cdiv(num_tokens, decode_width)))
                tail_reqs = sorted({b_lo, b_hi})
            else:
                tail_reqs = [b_hi]
            for b in tail_reqs:
                yield from _emit_once(num_tokens, b, l0)

        # 3. Bypass draft cost (allow_skip_drafts=True) on log-spaced captured sizes.
        if enable_skip_probes and capture_sizes:
            skip_tokens = sorted(
                {
                    t
                    for t in capture_sizes
                    if t <= max_num_reqs
                    and (t == max_num_reqs or (t & (t - 1)) == 0)
                    and _max_query_len(t, l0, cap_to_decode=True, skip_drafts=True) >= 1
                }
                or {capture_sizes[0]}
            )
            for num_tokens in skip_tokens:
                b_skip = min(num_tokens, max_num_reqs)
                while b_skip >= 1 and (
                    (
                        q_skip := _max_query_len(
                            b_skip, l0, cap_to_decode=True, skip_drafts=True
                        )
                    )
                    < (1 if self.is_tree_mode else decode_width)
                    or num_tokens > b_skip * q_skip
                ):
                    b_skip -= 1
                if b_skip >= 1:
                    yield from _emit_once(
                        num_tokens, b_skip, l0, allow_skip_drafts=True
                    )

        # 4. Matched long-context anchors (optional L_mid for mixed SWA+Full, plus L1).
        if l1 <= l0 or not capture_sizes:
            return

        def _max_reqs_for_ctx(ctx_len: int) -> int:
            cap = max_num_reqs
            for grp_blocks, grp_page_sz, grp_win, grp_dcp, extra_q in _caps_for(
                ctx_len, decode_width
            ):
                eff_extra = (
                    min(extra_q, max(0, eff_max_model_len - ctx_len - decode_width))
                    if eff_max_model_len > 0
                    else extra_q
                )
                blocks_per_req = visible_kv_pages(
                    ctx_len,
                    decode_width + eff_extra,
                    grp_page_sz,
                    grp_win,
                    dcp_size=grp_dcp,
                )
                cap = min(cap, grp_blocks // blocks_per_req)
            return cap

        max_l1_reqs = _max_reqs_for_ctx(l1)
        if max_l1_reqs < 1 and (caps or kv_cap_resolver is not None):
            lo_ctx = max(4 * l0, 512)
            swa_specs = [
                (grp_page_sz * grp_dcp, grp_win, decode_width + extra_q)
                for _, grp_page_sz, grp_win, grp_dcp, extra_q in _caps_for(
                    l1, decode_width
                )
                if grp_win > 0
            ]
            found = find_max_feasible_ctx(
                lo_ctx,
                l1,
                lambda ctx: _max_reqs_for_ctx(ctx) >= 1,
                swa_specs=swa_specs,
            )
            if found is not None:
                l1 = found
                max_l1_reqs = _max_reqs_for_ctx(l1)
        if max_l1_reqs < 1:
            return

        min_post_span = max(256, (max_swa_window - l0) // 2)
        if has_full_attn and max_swa_window > l0 and l1 < 2 * max_swa_window:
            stretched_l1 = min(2 * max_swa_window, eff_max_model_len - decode_width - 1)
            if (
                stretched_l1 > l1
                and stretched_l1 - max_swa_window >= min_post_span
                and _max_reqs_for_ctx(stretched_l1) >= 2
            ):
                l1 = stretched_l1
                max_l1_reqs = _max_reqs_for_ctx(l1)
        l_mid = (
            max_swa_window
            if (
                has_full_attn
                and max_swa_window > l0
                and l1 - max_swa_window >= min_post_span
                and _max_reqs_for_ctx(max_swa_window) >= 1
            )
            else l0
        )

        l1_serial = l1
        cand_serial = min(4 * l1, 32768, eff_max_model_len - decode_width - 1)
        if cand_serial > l1 and _max_reqs_for_ctx(cand_serial) >= 1:
            l1_serial = cand_serial

        l1_graphs = _legal_graph_intervals(l1)
        if not l1_graphs:
            return
        l1_serial_by_cap = (
            {
                c: rows[0]
                for c, rows in _legal_graph_intervals(l1_serial)
                if rows[0][0] == 1
            }
            if l1_serial > l1
            else {}
        )
        if len(l1_graphs) <= 8:
            selected_caps = {c for c, _ in l1_graphs}
        else:
            first_ge_d = next((c for c, _ in l1_graphs if c >= decode_width), 0)
            selected_caps = {
                c
                for c, _ in l1_graphs
                if c <= 4 or c == first_ge_d or (c & (c - 1)) == 0
            }
            above_caps = [c for c, _ in l1_graphs if c > max(4, first_ge_d)]
            if above_caps:
                selected_caps.add(above_caps[0])
                selected_caps.add(above_caps[-1])
                last = above_caps[0]
                for c in above_caps[1:-1]:
                    if c in selected_caps:
                        last = c
                    elif c >= (last * 3) // 2:
                        selected_caps.add(c)
                        last = c

        for cap, rows in l1_graphs:
            if cap not in selected_caps:
                continue
            for b, _lo, hi in sorted({rows[0], rows[-1]}):
                if b == 1 and cap in l1_serial_by_cap:
                    tok_hi = l1_serial_by_cap[cap][2]
                    ctx_hi = l1_serial
                else:
                    tok_hi = hi
                    ctx_hi = l1
                yield from _emit_once(tok_hi, b, l0)
                if l_mid > l0:
                    yield from _emit_once(tok_hi, b, l_mid)
                yield from _emit_once(tok_hi, b, ctx_hi)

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
            verify_samples = [s for s in samples if not s.skip_drafts] or samples
            ref_ctx = select_ref_context_len(verify_samples)
            draft_curve = median_curve(
                (s.num_reqs, s.drafter_ms)
                for s in samples
                if s.full_cudagraph and s.context_len == ref_ctx and not s.skip_drafts
            )
            if not draft_curve:
                draft_curve = median_curve(
                    (s.num_reqs, s.drafter_ms)
                    for s in verify_samples
                    if s.context_len <= ref_ctx and not s.skip_drafts
                )
            verify_curve = median_curve(
                (s.num_target_tokens, s.forward_ms)
                for s in samples
                if (
                    s.context_len == ref_ctx
                    or (not s.full_cudagraph and s.context_len <= ref_ctx)
                )
                and not s.skip_drafts
            )
        self.set_cost_curves(draft_curve, verify_curve)
        if self.cost_tables is not None:
            surface = (
                build_cost_surface_2d(
                    samples,
                    self.cost_tables[0],
                    self.req_states.max_num_reqs,
                    self._cudagraph_limit,
                    ctx_windows=ctx_windows,
                    draft_ctx_windows=draft_ctx_windows,
                    capture_sizes=self._capture_sizes or None,
                    has_kv_attn=has_kv_attn,
                )
                if self._is_tp_rank_0
                else None
            )
            self._cost_surface = get_tp_group().broadcast_object(surface, src=0)

    def set_cost_curves(
        self,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
        kv_cost_ms_per_token: float = 0.0,
    ) -> None:
        del kv_cost_ms_per_token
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
        had_commit = slot.commit_recorded
        ready = slot.draft_end.query()
        slot.armed = False
        slot.verify_recorded = False
        if had_commit:
            slot.commit_recorded = False
        if not ready:
            return
        actual_v = float(slot.verify_start.elapsed_time(slot.verify_end))
        actual_c = (
            float(slot.commit_start.elapsed_time(slot.commit_end))
            if had_commit
            else 0.0
        )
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
        if had_commit and self._cost_surface is not None:
            pred_c = float(
                self._cost_surface.estimate_commit_ms(
                    slot.commit_num_reqs,
                    float(slot.actual_commit_tokens_cpu.item()),
                    kappa_commit=1.0,
                )
            )
            self._kappa_commit = _update_kappa_ema(self._kappa_commit, actual_c, pred_c)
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
        tree_verify: bool | None = None,
    ) -> None:
        """Start non-blocking same-stream timing for a real target forward."""
        if self.cost_tables is None or num_reqs <= 0 or num_tokens <= 0:
            self._active_live_slot = None
            return

        # Deterministic host step counter incremented on all TP ranks before
        # any non-blocking event query to prevent TP broadcast deadlocks.
        sync_step = self._live_sync_step + 1
        self._live_sync_step = sync_step
        slot = (
            self._live_slots[self._live_slot_idx]
            if self._is_tp_rank_0 and self._live_slots
            else None
        )
        if slot is not None:
            self._poll_live_timing_slot(slot)
        if sync_step % _LIVE_TP_SYNC_INTERVAL == 0:
            (
                self._kappa_verify,
                self._kappa_ctx,
                self._kappa_draft,
                self._kappa_draft_ctx,
                self._kappa_commit,
            ) = get_tp_group().broadcast_object(
                (
                    self._kappa_verify,
                    self._kappa_ctx,
                    self._kappa_draft,
                    self._kappa_draft_ctx,
                    self._kappa_commit,
                ),
                src=0,
            )
        if slot is None:
            self._active_live_slot = None
            return

        use_ord_zero = not tree_verify if tree_verify is not None else None
        if (surface := self._cost_surface) is not None:
            base_arr, ctx_arr = surface.estimate_verify_components(
                num_reqs,
                num_tokens,
                0,
                mean_context_len,
                context_lens=context_lens,
                use_ordinary_zero=use_ord_zero,
            )
            draft_base_ms, draft_ctx_ms, draft_skip_ms = (
                surface.estimate_draft_components(
                    num_reqs,
                    mean_context_len,
                    context_lens=context_lens,
                )
            )
            slot.pred_verify_base_ms = float(base_arr[0])
            slot.pred_verify_ctx_ms = float(ctx_arr[0])
            slot.pred_verify_ms = slot.pred_verify_base_ms + slot.pred_verify_ctx_ms
            slot.pred_draft_base_ms = draft_skip_ms if skipped_drafts else draft_base_ms
            slot.pred_draft_ctx_ms = 0.0 if skipped_drafts else draft_ctx_ms
            slot.pred_draft_ms = slot.pred_draft_base_ms + slot.pred_draft_ctx_ms
        else:
            verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
                num_reqs,
                num_tokens,
                0,
                mean_context_len,
                context_lens=context_lens,
                apply_kappa=False,
                use_ordinary_zero=use_ord_zero,
            )
            slot.pred_verify_ms = float(verify_ms[0])
            slot.pred_verify_base_ms = slot.pred_verify_ms
            slot.pred_verify_ctx_ms = 0.0
            slot.pred_draft_ms = draft_skip_ms if skipped_drafts else draft_active_ms
            slot.pred_draft_base_ms = slot.pred_draft_ms
            slot.pred_draft_ctx_ms = 0.0
        slot.commit_num_reqs = 0
        slot.skipped_drafts = skipped_drafts
        slot.verify_recorded = False
        slot.commit_recorded = False
        slot.armed = False
        slot.verify_start.record()
        self._active_live_slot = slot

    def record_live_verify_end(self) -> None:
        slot = self._active_live_slot
        if slot is not None:
            slot.verify_end.record()
            slot.verify_recorded = True

    def record_live_commit_start(self, num_decode_reqs: int) -> None:
        """Start dedicated timing pair for deferred tree KV commit & compaction."""
        slot = self._active_live_slot
        if slot is None or not slot.verify_recorded:
            return
        slot.commit_num_reqs = int(num_decode_reqs)
        slot.commit_start.record()

    def record_live_commit_end(self, commit_path_len: torch.Tensor) -> None:
        slot = self._active_live_slot
        if slot is not None and slot.verify_recorded:
            slot.commit_end.record()
            slot.commit_recorded = True
            # Non-blocking same-stream scalar D2H lands before draft_end,
            # giving _poll_live_timing_slot the exact realized committed token
            # count A even after DP refill or mixed-batch masking.
            realized_a = commit_path_len.sum(dtype=torch.int32).reshape(1)
            slot.actual_commit_tokens_cpu.copy_(realized_a, non_blocking=True)

    def record_live_draft_start(self) -> None:
        slot = self._active_live_slot
        if slot is not None and slot.verify_recorded:
            slot.draft_start.record()

    def record_live_draft_end(self) -> None:
        slot = self._active_live_slot
        self._active_live_slot = None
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
        use_ordinary_zero: bool | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Return (verify_ms[0..max_draft_budget], draft_active_ms, draft_skip_ms)."""
        kappa_v = self._kappa_verify if apply_kappa else 1.0
        kappa_c = self._kappa_ctx if apply_kappa else 1.0
        kappa_d = self._kappa_draft if apply_kappa else 1.0
        kappa_dc = self._kappa_draft_ctx if apply_kappa else 1.0
        if (surface := self._cost_surface) is not None:
            verify_ms = surface.estimate_verify_ms(
                num_reqs,
                num_non_draft_tokens,
                max_draft_budget,
                mean_context_len,
                kappa_verify=kappa_v,
                kappa_ctx=kappa_c,
                context_lens=context_lens,
                use_cudagraph=use_cudagraph,
                use_ordinary_zero=use_ordinary_zero,
            )
            draft_active, draft_skip = surface.estimate_draft_ms(
                num_reqs,
                mean_context_len,
                kappa_draft=kappa_d,
                kappa_draft_ctx=kappa_dc,
                context_lens=context_lens,
            )
            return verify_ms, draft_active, draft_skip
        assert self.cost_tables is not None
        draft_cost_ms, verify_cost_ms = self.cost_tables
        req_idx = min(num_reqs, len(draft_cost_ms) - 1)
        verify_ms = (
            verify_cost_ms[
                num_non_draft_tokens : num_non_draft_tokens + max_draft_budget + 1
            ]
            * kappa_v
        )
        return verify_ms, float(draft_cost_ms[req_idx]) * kappa_d, 0.0

    def _reset_skip_state(
        self,
        *,
        warmup: bool = False,
        reset_interval: bool = False,
        verify_probe: bool = False,
    ) -> None:
        self._skipping_drafts = False
        self._consecutive_skipped_steps = 0
        self._consecutive_zero_verify_steps = 0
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

    def on_step_start(
        self,
        input_batch: "InputBatch",
        batch_desc: "BatchExecutionDescriptor",
        dp_sync_state: "DPSyncState | None",
        *,
        scheduler_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
        tree_verify: bool | None = None,
    ) -> bool:
        """Decide DP=1 adaptive draft bypass and arm live verify timing."""
        early_exit_updated = self._early_exit_params_set_this_step
        self._early_exit_params_set_this_step = False
        av_skip_drafts = False
        if (
            dp_sync_state is None
            and self.supports_skip_drafts
            and not scheduler_skip_drafts
            and not input_batch.has_prefill
        ):
            av_skip_drafts = self.should_skip_next_drafts(
                input_batch.num_reqs,
                input_batch.idx_mapping_np,
                input_batch.num_reqs,
                max_steps_per_req=num_spec_tokens_to_schedule,
            )

        if self._early_exit is not None and not early_exit_updated:
            # No verification drafts were scheduled on this step, so
            # reallocate_drafts() was bypassed; refresh DraftEarlyExit's
            # persistent device params so a fresh prompt or post-skip wakeup
            # never inherits a stale (threshold, 0) budget from an earlier step.
            eff_steps = (
                0
                if (scheduler_skip_drafts or av_skip_drafts)
                else min(
                    self.num_speculative_steps,
                    max(0, int(num_spec_tokens_to_schedule)),
                )
            )
            if eff_steps > 0 and input_batch.num_reqs > 0:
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
            else:
                self._early_exit.set_stop_params(0.0, 0)

        if input_batch.has_prefill:
            self.abort_live_timing()
            return av_skip_drafts

        # Match the startup probe & budget contract: price unpadded active
        # tokens (CostSurface2D applies pad_cost_ratio internally), taking the
        # bottleneck rank's unpadded count when DP barriers are active.
        live_num_tokens = (
            max(input_batch.num_tokens, dp_sync_state.max_unpadded_tokens)
            if dp_sync_state is not None
            else input_batch.num_tokens
        )
        # On DP > 1, require FULL cudagraph mode (guarantees no peer is running
        # mixed prefill/PIECEWISE/eager) and suppress ambiguous underfilled
        # sub-unit-pad-ratio steps where a peer could refill past the pre-sync
        # max_unpadded_tokens without a second collective.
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
        if not dp_ambiguous and (
            batch_desc.cg_mode == CUDAGraphMode.FULL
            or (
                dp_sync_state is None
                and self._cudagraph_limit > 0
                and live_num_tokens > self._cudagraph_limit
            )
        ):
            live_num_reqs = (
                max(input_batch.num_reqs, dp_sync_state.num_reqs)
                if dp_sync_state is not None
                and batch_desc.cg_mode != CUDAGraphMode.NONE
                else input_batch.num_reqs
            )
            shortened_draft = (
                0 <= int(num_spec_tokens_to_schedule) < self.num_speculative_steps
            )
            self.record_live_verify_start(
                num_reqs=live_num_reqs,
                num_tokens=live_num_tokens,
                skipped_drafts=(
                    (dp_sync_state.skip_drafts or shortened_draft)
                    if dp_sync_state is not None
                    else (scheduler_skip_drafts or av_skip_drafts or shortened_draft)
                ),
                context_lens=input_batch.num_computed_tokens_np,
                tree_verify=tree_verify,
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

        skipping = self._skipping_drafts
        consec = self._consecutive_skipped_steps
        if skipping and consec >= self._skip_probe_interval:
            self._skip_probe_interval = min(
                self._skip_probe_interval * 2, _SKIP_DRAFTS_PROBE_INTERVAL_MAX
            )
            self._reset_skip_state(warmup=True, verify_probe=True)
            return False

        # TP rank 0 owns the non-blocking D2H snapshot read and ALL early exits
        # so sibling TP ranks with different copy-event readiness never diverge
        # around the collective broadcast.
        decision = (
            self._decide_skip_next_drafts_rank0(
                num_reqs, slots, num_sampling_requests, eff_steps, skipping
            )
            if self._is_tp_rank_0
            else None
        )
        decision = get_tp_group().broadcast_object(decision, src=0)
        assert decision is not None

        (
            skip,
            enter_streak,
            action,
            reset_warmup,
            reset_interval,
            reset_verify_probe,
        ) = decision
        if action == 1:
            return False
        if action == 2:
            self._reset_skip_state(
                warmup=reset_warmup,
                reset_interval=reset_interval,
                verify_probe=reset_verify_probe,
            )
            return False
        if not skip and skipping:
            self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._skipping_drafts = skip
        self._skip_enter_streak = enter_streak
        self._consecutive_skipped_steps = consec + 1 if skip else 0
        return skip

    def _decide_skip_next_drafts_rank0(
        self,
        num_reqs: int,
        slots: np.ndarray,
        num_sampling_requests: int,
        eff_steps: int,
        skipping: bool,
    ) -> tuple[bool, int, int, bool, bool, bool]:
        """Rank-0 skip evaluation returning `(skip, streak, action, w, r, v)`.

        `action`: 0 = apply skip decision, 1 = no-op False, 2 = reset skip state.
        """
        assert self._cost_surface is not None
        self._ensure_stale_synced(self._stale_idx)
        slot_valid = np.minimum(self._slot_valid_steps(slots), eff_steps)
        max_valid = int(slot_valid.max(initial=0))
        if max_valid <= 0:
            return False, self._skip_enter_streak, 1, False, False, False
        raw_confs = self._stale_confidences[self._stale_idx].np[slots, :max_valid]
        stale_confidences = np.where(
            np.isfinite(raw_confs) & (raw_confs > 0.0),
            np.minimum(raw_confs, 1.0),
            0.0,
        ).astype(np.float32, copy=False)
        if self._undrafted is not None:
            stale_confidences = fill_undrafted(
                stale_confidences,
                self._stale_num_drafted[self._stale_idx].np[slots],
                self._undrafted.mean(slots)[:, :max_valid],
            )
        valid_cols = np.arange(max_valid)[None, :] < slot_valid[:, None]
        stale_confidences = np.where(valid_cols, stale_confidences, 0.0)
        survival = (
            stale_confidences
            if self.is_tree_mode
            else np.cumprod(stale_confidences, axis=1, dtype=np.float32)
        )
        if len(slots) == 1 and self._mean_survival_ema is not None:
            ema = np.minimum.accumulate(self._mean_survival_ema[:max_valid])
            survival = np.where(valid_cols, 0.5 * survival + 0.5 * ema[None, :], 0.0)
        obs_mask = self._stale_observed[self._stale_idx][slots]
        num_obs = int(np.count_nonzero(obs_mask))
        if num_obs * 2 < len(slots):
            return (
                False,
                0,
                2,
                bool(skipping and num_obs > 0),
                bool(skipping),
                bool(skipping),
            )
        if num_obs < len(slots):
            survival = survival.copy()
            survival[~obs_mask] = survival[obs_mask].mean(axis=0)
            survival = np.where(valid_cols, survival, 0.0)
        max_drafts = self._max_draft_budget(num_reqs, int(slot_valid.sum()))
        ctx_lens_np = self.req_states.num_computed_tokens_np[slots]
        verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
            num_reqs, num_reqs, max_drafts, context_lens=ctx_lens_np
        )
        rate_bypass = float(num_sampling_requests) / max(
            float(verify_ms[0]) + draft_skip_ms, 1e-6
        )
        # Include g=0 (active drafter, zero verified drafts) in the Bellman
        # active curve so zero-cost drafters (draft_active == draft_skip) never
        # pay skip hysteresis or probe blackout for zero latency savings.
        rate_active = float(num_sampling_requests) / max(
            float(verify_ms[0]) + draft_active_ms, 1e-6
        )
        if max_drafts > 0:
            if int(np.count_nonzero(slot_valid > 0)) == 1:
                row_idx = int(np.flatnonzero(slot_valid > 0)[0])
                scores = survival[row_idx, :max_drafts]
            else:
                scores = np.sort(survival.ravel())[::-1][:max_drafts]
            expected_active = float(num_sampling_requests) + np.cumsum(
                scores, dtype=np.float64
            )
            commit_active = (
                self._cost_surface.estimate_commit_ms(
                    num_sampling_requests,
                    expected_active,
                    kappa_commit=self._kappa_commit,
                )
                if self.is_tree_mode
                else 0.0
            )
            rate_active = max(
                rate_active,
                float(
                    np.max(
                        expected_active
                        / np.maximum(
                            verify_ms[1:] + commit_active + draft_active_ms, 1e-6
                        )
                    )
                ),
            )

        enter_streak = self._skip_enter_streak
        if skipping:
            skip = rate_bypass > rate_active
            enter_streak = _SKIP_DRAFTS_ENTER_STREAK if skip else 0
        elif rate_bypass > rate_active * _SKIP_DRAFTS_HYSTERESIS:
            enter_streak += 1
            skip = enter_streak >= _SKIP_DRAFTS_ENTER_STREAK
        else:
            enter_streak, skip = 0, False
        return skip, enter_streak, 0, False, False, False

    def record_confidences(
        self,
        confidence_probs: torch.Tensor,
        input_batch: "InputBatch",
        *,
        num_written_steps: int | None = None,
    ) -> None:
        """Publish this step's raw confidences and kick off async D2H copy."""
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
            if self._copy_events is not None:
                self._copy_events[write_idx].record()
        if self._stale_synced:
            self._stale_synced[write_idx] = False

    def get_num_tokens(
        self,
        scheduled_tokens: np.ndarray,
        scheduled_drafts: np.ndarray,
        slots: np.ndarray,
        *,
        decode_graph_eligible: bool | None = None,
    ) -> int:
        """Token count once the draft budget is trimmed to fit."""
        assert self.cost_tables is not None
        num_reqs = scheduled_tokens.shape[0]
        raw_scheduled_drafts = scheduled_drafts
        num_non_draft_tokens = scheduled_tokens - raw_scheduled_drafts
        ctx_lens_np = self.req_states.num_computed_tokens_np[slots]
        prefill_lens_np = self.req_states.prefill_len.np[slots]
        # Only rows that have already finished prefill carry real drafts; any
        # scheduler-padded drafts on prefilling rows (e.g. fresh 1-token
        # prompts) are -1 placeholders that are always rejected and must not
        # compete for verification slots or split CPU/device recurrent groups.
        is_decode_req = ctx_lens_np >= prefill_lens_np
        scheduled_drafts = np.minimum(
            raw_scheduled_drafts, self._available_draft_slots[slots]
        )
        scheduled_drafts = np.where(is_decode_req, scheduled_drafts, 0).astype(
            np.int32, copy=False
        )
        self._ensure_stale_synced(self._stale_idx)
        raw_confs = self._stale_confidences[self._stale_idx].np[slots]
        stale_confidences = np.where(
            np.isfinite(raw_confs) & (raw_confs > 0.0),
            np.minimum(raw_confs, 1.0),
            0.0,
        ).astype(np.float32, copy=False)
        if self._undrafted is not None:
            stale_confidences = fill_undrafted(
                stale_confidences,
                self._stale_num_drafted[self._stale_idx].np[slots],
                self._undrafted.mean(slots),
            )
        slot_valid = self._slot_valid_steps(slots)[:, None]
        col_idx = np.arange(self.num_speculative_steps)[None, :]
        valid_cols = col_idx < slot_valid
        # Dynamic-K transition & cross-batch absence: never read unwritten tail
        # columns from earlier requests into survival scores or the column EMA.
        stale_confidences = np.where(valid_cols, stale_confidences, 0.0)
        survival_probability = (
            stale_confidences
            if self.is_tree_mode
            else np.cumprod(stale_confidences, axis=1, dtype=np.float32)
        )
        valid = col_idx < scheduled_drafts[:, None]
        obs_mask = self._stale_observed[self._stale_idx][slots]
        valid_obs = valid & valid_cols & obs_mask[:, None]
        num_draft_reqs = int(np.count_nonzero(scheduled_drafts > 0))
        if num_reqs > 0 and valid_obs.any():
            col_counts = valid_obs.sum(axis=0)
            col_means = np.where(valid_obs, survival_probability, 0.0).sum(
                axis=0
            ) / np.maximum(col_counts, 1)
            ema = self._mean_survival_ema
            seen = self._mean_survival_ema_observed
            if seen is None:
                has_seen = (
                    np.ones_like(col_counts, dtype=bool)
                    if ema is not None
                    else np.zeros_like(col_counts, dtype=bool)
                )
            else:
                has_seen = seen
            updated_ema = (
                np.where(has_seen, 0.75 * ema + 0.25 * col_means, col_means)
                if ema is not None
                else col_means
            )
            ema = np.where(
                col_counts > 0,
                updated_ema,
                self._cold_prior_val() if ema is None else ema,
            ).astype(np.float32)
            self._mean_survival_ema = ema
            self._mean_survival_ema_observed = has_seen | (col_counts > 0)
        if not obs_mask.all() and obs_mask.any():
            imputed = survival_probability[obs_mask].mean(axis=0)
            survival_probability = survival_probability.copy()
            survival_probability[~obs_mask] = np.where(
                valid_cols[~obs_mask], imputed, 0.0
            )
        if num_draft_reqs == 1 and self._mean_survival_ema is not None:
            # Project only the blended single-row view so a short low-score
            # batch does not permanently crush unobserved tail columns in the
            # stored shared EMA.
            ema_mono = np.minimum.accumulate(self._mean_survival_ema)
            survival_probability = np.where(
                valid_cols,
                0.5 * survival_probability + 0.5 * ema_mono[None, :],
                0.0,
            ).astype(np.float32)
        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
        max_draft_budget = self._max_draft_budget(num_reqs, int(scheduled_drafts.sum()))
        if num_draft_reqs == 1:
            # A single drafting request always verifies its contiguous prefix
            # 0..G-1; score that exact prefix order rather than sorting.
            row_idx = int(np.flatnonzero(scheduled_drafts > 0)[0])
            scores = survival_probability[row_idx, :max_draft_budget]
        else:
            scores = np.sort(survival_probability[valid])[::-1][:max_draft_budget]
        sampling_mask = ctx_lens_np + num_non_draft_tokens >= prefill_lens_np
        num_sampling_requests = int(np.count_nonzero(sampling_mask))
        cum_scores = np.cumsum(scores, dtype=np.float64)
        draft_cum_gain = np.concatenate(([0.0], cum_scores))
        expected_accepted = num_sampling_requests + draft_cum_gain
        has_prefill = bool(np.any(~is_decode_req))
        # Matches model_runner's decode_graph_eligible rule: a mixed batch with
        # any prefill other than a 1-token extension over existing context runs
        # eager/PIECEWISE rather than a FULL decode graph.
        mixed_non_decode_graph = bool(
            np.any(~is_decode_req & ~((num_non_draft_tokens == 1) & (ctx_lens_np > 0)))
        )
        # Under DP>1, decode-graph-eligible batches with drafts vote
        # tree_verify=True to stay in synced FULL tree graphs even when G=0,
        # but only while FULL graphs can cover the G=0 base batch; mixed
        # prefill or larger batches run piecewise/eager ordinary decode at G=0
        # with no tree KV commit.
        if decode_graph_eligible is None:
            decode_graph_eligible = not mixed_non_decode_graph
        cg_limit = (
            self._cost_surface.cudagraph_limit
            if self._cost_surface is not None
            else self._cudagraph_limit
        )
        force_tree_zero = (
            self.is_tree_mode
            and self._dp_size > 1
            and max_draft_budget > 0
            and decode_graph_eligible
            and num_non_draft_tokens_total == num_reqs
            and cg_limit > 0
            and num_non_draft_tokens_total <= cg_limit
        )
        verify_ms, draft_active_ms, _ = self._estimate_step_costs(
            num_reqs,
            num_non_draft_tokens_total,
            max_draft_budget,
            context_lens=ctx_lens_np,
            use_cudagraph=not mixed_non_decode_graph,
            use_ordinary_zero=(False if force_tree_zero else None),
        )
        if has_prefill and max_draft_budget > 0 and num_sampling_requests > 0:
            # Price mixed-batch drafts against the sampling cohort's own optimal
            # pure-decode throughput R* (Dinkelbach opportunity cost), excluding
            # sunk prefill work and non-sampling prefill KV from the hurdle rate
            # and pricing finishing chunks at their post-chunk decode context.
            dec_ctx_lens = ctx_lens_np[sampling_mask] + np.maximum(
                0, num_non_draft_tokens[sampling_mask] - 1
            )
            dec_verify_ms, dec_draft_ms, _ = self._estimate_step_costs(
                num_sampling_requests,
                num_sampling_requests,
                max_draft_budget,
                context_lens=dec_ctx_lens,
                use_cudagraph=True,
                use_ordinary_zero=(False if force_tree_zero else None),
            )
            dec_costs = dec_draft_ms + dec_verify_ms
            marginal_ms = np.maximum(0.0, verify_ms - verify_ms[0])
            if self.is_tree_mode and self._cost_surface is not None:
                num_decode_commit_reqs = int(np.count_nonzero(is_decode_req))
                commit_start = 0 if force_tree_zero else 1
                expected_commit = float(num_decode_commit_reqs) + (
                    draft_cum_gain if force_tree_zero else cum_scores
                )
                commit_arr = np.zeros_like(verify_ms)
                commit_arr[commit_start:] = self._cost_surface.estimate_commit_ms(
                    num_decode_commit_reqs,
                    expected_commit,
                    kappa_commit=self._kappa_commit,
                )
                dec_costs = dec_costs + commit_arr
                marginal_ms = marginal_ms + np.maximum(0.0, commit_arr - commit_arr[0])
            dec_rates = expected_accepted / dec_costs
            early_exit_budget = int(np.argmax(dec_rates))
            step_rate = float(dec_rates[early_exit_budget])
            draft_budget = int(np.argmax(draft_cum_gain - step_rate * marginal_ms))
            draft_stop_threshold = float(
                dec_draft_ms / self.num_speculative_steps * step_rate
            )
        else:
            costs = draft_active_ms + verify_ms
            if (
                self.is_tree_mode
                and max_draft_budget > 0
                and self._cost_surface is not None
            ):
                num_decode_commit_reqs = int(np.count_nonzero(is_decode_req))
                commit_start = 0 if force_tree_zero else 1
                expected_commit = float(num_decode_commit_reqs) + (
                    draft_cum_gain if force_tree_zero else cum_scores
                )
                costs = costs.copy()
                costs[commit_start:] += self._cost_surface.estimate_commit_ms(
                    num_decode_commit_reqs,
                    expected_commit,
                    kappa_commit=self._kappa_commit,
                )
            tokens_per_ms = expected_accepted / costs
            draft_budget = int(np.argmax(tokens_per_ms))
            step_rate = float(tokens_per_ms[draft_budget])
            if int(scheduled_drafts.sum()) == 0 and num_sampling_requests > 0:
                # No eligible verification drafts existed (e.g. a finishing
                # prefill row whose scheduler placeholders were stripped); do
                # not starve the next decode step's draft proposal.
                early_exit_budget = num_sampling_requests * self.num_speculative_steps
                draft_stop_threshold = 0.0
            else:
                early_exit_budget = draft_budget
                # For draft early exit: drafting one more position costs
                # draft_active_ms / k (drafting time taken as linear in
                # positions); it pays off if it adds at least that much time's
                # worth of tokens at this step's expected rate.
                draft_stop_threshold = float(
                    draft_active_ms / self.num_speculative_steps * step_rate
                )
        uniform_probe_one = False
        deadzone_probe = False
        if self._verify_probe_pending and max_draft_budget > 0:
            self._verify_probe_pending = False
            if (
                draft_budget == 0
                and (num_draft_reqs := int(np.count_nonzero(scheduled_drafts > 0))) > 0
            ):
                draft_budget = min(num_draft_reqs, max_draft_budget)
                uniform_probe_one = True
        elif (
            max_draft_budget > 0
            and draft_budget == 0
            and not self._skipping_drafts
            and self._consecutive_zero_verify_steps + 1 >= self._skip_probe_interval
            and (num_draft_reqs := int(np.count_nonzero(scheduled_drafts > 0))) > 0
        ):
            # Break deadzone fixed points (G=0 while skip=False) with a sparse
            # 1-draft/req probe so acceptance observations never stall forever.
            draft_budget = min(num_draft_reqs, max_draft_budget)
            uniform_probe_one = True
            deadzone_probe = True
        if uniform_probe_one:
            early_exit_budget = max(early_exit_budget, draft_budget)
        (
            draft_budget,
            early_exit_budget,
            self._draft_stop_threshold,
            uniform_probe_one,
            deadzone_probe,
        ) = get_tp_group().broadcast_object(
            (
                draft_budget,
                early_exit_budget,
                draft_stop_threshold,
                uniform_probe_one,
                deadzone_probe,
            ),
            src=0,
        )
        if deadzone_probe:
            self._consecutive_zero_verify_steps = 0
            self._skip_probe_interval = min(
                self._skip_probe_interval * 2, _SKIP_DRAFTS_PROBE_INTERVAL_MAX
            )
        elif uniform_probe_one:
            self._consecutive_zero_verify_steps = 0
        elif max_draft_budget > 0 and draft_budget == 0:
            self._consecutive_zero_verify_steps += 1
        elif draft_budget > 0:
            self._consecutive_zero_verify_steps = 0
            if not self._skipping_drafts:
                self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._batch_budget = _BatchDraftBudget(
            eligible_drafts=scheduled_drafts,
            num_non_draft_tokens=num_non_draft_tokens,
            draft_budget=draft_budget,
            raw_total_drafts=int(raw_scheduled_drafts.sum()),
            uniform_probe_one=uniform_probe_one,
            early_exit_budget=early_exit_budget,
            draft_cum_gain=draft_cum_gain,
            num_sampling_requests=num_sampling_requests,
            ctx_lens_np=ctx_lens_np,
            draft_active_ms=draft_active_ms,
            num_decode_commit_reqs=int(np.count_nonzero(is_decode_req)),
            is_mixed_prefill=bool(
                has_prefill and max_draft_budget > 0 and num_sampling_requests > 0
            ),
            mixed_hurdle_rate=(
                step_rate
                if (has_prefill and max_draft_budget > 0 and num_sampling_requests > 0)
                else 0.0
            ),
            is_dp_forced_tree_zero=bool(force_tree_zero and draft_budget == 0),
        )
        return num_non_draft_tokens_total + draft_budget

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
            or (self.is_tree_mode and not batch_desc.tree_verify)
        ):
            return num_tokens
        drafts = batch_budget.eligible_drafts
        non_drafts = batch_budget.num_non_draft_tokens
        budget = batch_budget.draft_budget
        num_non_draft_tokens = int(non_drafts.sum())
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
        commit_reqs = (
            batch_budget.num_decode_commit_reqs
            if batch_budget.num_decode_commit_reqs > 0
            else int(np.count_nonzero(drafts > 0))
        )
        flat_monotone_safe = (
            not has_active_verify
            and not batch_budget.is_mixed_prefill
            and (
                not self.is_tree_mode
                or self._cost_surface is None
                or batch_budget.num_sampling_requests <= commit_reqs
                or self._cost_surface.commit_per_tok_ms <= 0.0
            )
        )
        if self._cost_surface is None or flat_monotone_safe:
            new_budget = max_graph_budget
        elif (
            batch_budget.draft_cum_gain is None
            or batch_budget.num_sampling_requests <= 0
            or len(batch_budget.draft_cum_gain) <= max_graph_budget
        ):
            new_budget = (
                min(max_graph_budget, max(budget, peer_active - num_non_draft_tokens))
                if has_active_verify
                else max_graph_budget
            )
        else:
            # Evaluate the full [budget .. max_graph_budget] interval using the
            # same objective as get_num_tokens (Dinkelbach marginal hurdle for
            # mixed prefill, whole-batch throughput for pure decode). Peer
            # occupancy flattens target verify up to free_budget but never
            # hides per-token tree KV commit cost.
            verify_ms, draft_active_ms, _ = self._estimate_step_costs(
                drafts.shape[0],
                num_non_draft_tokens,
                max_graph_budget,
                context_lens=batch_budget.ctx_lens_np,
                use_cudagraph=True,
                use_ordinary_zero=(False if self.is_tree_mode else None),
            )
            gain_slice = batch_budget.draft_cum_gain[budget : max_graph_budget + 1]
            if has_active_verify:
                free_budget = min(
                    max_graph_budget, max(budget, peer_active - num_non_draft_tokens)
                )
                eff_verify = np.maximum(verify_ms[budget:], verify_ms[free_budget])
            else:
                eff_verify = np.full(
                    len(gain_slice),
                    float(verify_ms[max_graph_budget]),
                    dtype=np.float64,
                )
            commit_arr: np.ndarray | float = (
                self._cost_surface.estimate_commit_ms(
                    commit_reqs,
                    float(commit_reqs) + gain_slice,
                    kappa_commit=self._kappa_commit,
                )
                if self.is_tree_mode
                else 0.0
            )
            if batch_budget.is_mixed_prefill and batch_budget.mixed_hurdle_rate > 0.0:
                marginal_ms = np.maximum(0.0, eff_verify - eff_verify[0])
                if isinstance(commit_arr, np.ndarray):
                    marginal_ms = marginal_ms + np.maximum(
                        0.0, commit_arr - commit_arr[0]
                    )
                obj = (gain_slice - gain_slice[0]) - (
                    batch_budget.mixed_hurdle_rate * marginal_ms
                )
                new_budget = budget + int(np.argmax(obj))
            else:
                eff_draft = (
                    batch_budget.draft_active_ms
                    if batch_budget.draft_active_ms > 0.0
                    else draft_active_ms
                )
                rates = (batch_budget.num_sampling_requests + gain_slice) / (
                    eff_draft + eff_verify + commit_arr
                )
                new_budget = budget + int(np.argmax(rates))
            new_budget = get_tp_group().broadcast_object(new_budget, src=0)
        if new_budget > budget:
            self._batch_budget = batch_budget._replace(
                draft_budget=new_budget,
                uniform_probe_one=False,
                early_exit_budget=max(batch_budget.early_exit_budget, new_budget),
            )
            budget = new_budget
        return num_non_draft_tokens + budget

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compact the CPU batch to the chosen draft budget.

        Returns the compacted per-request token counts and the CPU cu_num_logits_np.
        If the draft budget is 0, we can know cu_num_logits_np exactly, otherwise
        its unchanged/an-upper-bound.
        """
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
            # The draft budget is 0, so we can know cu_num_logits_np exactly. This helps
            # when we would exceed the sampler logit chunk size.
            num_reqs = num_scheduled_tokens.shape[0]
            cu_num_logits_np = (
                np.arange(num_reqs + 1, dtype=cu_num_logits_np.dtype)
                * self.num_bonus_tokens
            )
            return num_non_draft_tokens, cu_num_logits_np

        # Preserve raw scheduled cu_num_logits_np whenever draft_budget > 0:
        # BatchSharder derives per-request logits as
        #   diff(cu_num_logits_np) - raw_drafts + admitted_drafts,
        # so tightening cu_num_logits_np here would double-subtract stripped
        # placeholder drafts and produce negative local logit counts on TP > 1.
        if draft_budget >= eligible_total:
            return num_non_draft_tokens + eligible_drafts, cu_num_logits_np

        # Distribute draft_budget evenly across eligible verification rows
        # without ever assigning drafts to stripped prefill-placeholder rows or
        # exceeding any row's eligible draft cap.
        ver_idx = np.flatnonzero(eligible_drafts > 0)
        draft_lens_cpu = np.zeros_like(num_non_draft_tokens)
        remaining = draft_budget
        active = ver_idx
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

    def reallocate_drafts(
        self,
        idx_mapping: torch.Tensor,
        *,
        cu_num_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, AdmittedDraftCounts | None]:
        """The admitted draft counts are None unless copy_admitted_drafts_to_host
        is set and the budget binds; otherwise the host counts are already exact.
        """
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        eligible_drafts = batch_budget.eligible_drafts
        num_non_draft_tokens = batch_budget.num_non_draft_tokens
        draft_budget = batch_budget.draft_budget
        raw_total_drafts = batch_budget.raw_total_drafts
        if self._early_exit is not None:
            # This step's propose reads them.
            self._early_exit.set_stop_params(
                self._draft_stop_threshold, batch_budget.early_exit_budget
            )
            self._early_exit_params_set_this_step = True
        if (
            cu_num_logits is not None
            and draft_budget > 0
            and draft_budget == raw_total_drafts
        ):
            # Every request kept its exact raw scheduled drafts; prepare_inputs
            # already staged cu_num_logits and self.query_start_loc via H2D.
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
            if draft_budget == 0:
                admitted_np = np.zeros(num_reqs, dtype=np.int32)
            elif batch_budget.uniform_probe_one:
                # Wake probe: guarantee 1 verified draft per eligible request
                # (rotating start index when capped) so stale banks get labels.
                elig_idx = np.flatnonzero(eligible_drafts > 0)
                if draft_budget < len(elig_idx):
                    start = self._tie_step % len(elig_idx)
                    self._tie_step += 1
                    elig_idx = np.roll(elig_idx, -start)[:draft_budget]
                admitted_np = np.zeros(num_reqs, dtype=np.int32)
                admitted_np[elig_idx] = 1
            elif draft_budget >= eligible_total:
                admitted_np = eligible_drafts
            else:
                # Single eligible request: exact budget requires no GPU ranking.
                admitted_np = np.minimum(eligible_drafts, draft_budget)
            self.last_per_req_draft_ub = admitted_np
            cu_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_logits_np[0] = 0
            np.cumsum(admitted_np + self.num_bonus_tokens, out=cu_logits_np[1:])
            async_tensor_h2d(cu_logits_np, out=self._cu_num_logits[: num_reqs + 1])

            qsl_np = np.empty(self.query_start_loc.shape[0], dtype=np.int32)
            qsl_np[0] = 0
            np.cumsum(admitted_np + num_non_draft_tokens, out=qsl_np[1 : num_reqs + 1])
            qsl_np[num_reqs + 1 :] = num_tokens
            async_tensor_h2d(qsl_np, out=self.query_start_loc)
        else:
            self.last_per_req_draft_ub = np.minimum(eligible_drafts, draft_budget)
            # Rank draft slots by survival probability and admit the best prefix.
            # capacities enters holding each request's valid draft count (the
            # kernel uses it to bound eligible slots) and leaves holding the
            # admitted count.
            async_tensor_h2d(eligible_drafts, out=capacities)
            tie_step = self._tie_step
            self._tie_step = tie_step + 1
            assign_draft_token_budget(
                self._confidence_probs,
                idx_mapping,
                capacities,
                draft_budget,
                self._draft_survival,
                is_cumulative=self.is_tree_mode,
                tie_offset=tie_step % max(1, num_reqs),
            )
            # Equal totals alone do not ensure identical request boundaries.
            get_tp_group().broadcast(capacities, src=0)

            num_non_draft_tokens_gpu = self._num_non_draft_tokens[:num_reqs]
            async_tensor_h2d(num_non_draft_tokens, out=num_non_draft_tokens_gpu)
            self._cu_num_logits[:1].zero_()
            torch.cumsum(
                capacities + self.num_bonus_tokens,
                dim=0,
                out=self._cu_num_logits[1 : num_reqs + 1],
            )
            self.query_start_loc[:1].zero_()
            torch.cumsum(
                capacities + num_non_draft_tokens_gpu,
                dim=0,
                out=self.query_start_loc[1 : num_reqs + 1],
            )
            self.query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        admitted_drafts = None
        if self._copy_admitted_drafts_to_host and draft_budget > 0:
            if needs_gpu_ranking:
                admitted_cpu = self._admitted_drafts_cpu[:num_reqs]
                current_stream = torch.accelerator.current_stream(
                    self.req_states.device
                )
                self._copy_stream.wait_stream(current_stream)
                with stream(self._copy_stream, current_stream):
                    admitted_cpu.copy_(capacities, non_blocking=True)
                    self._admitted_drafts_event.record()
                admitted_drafts = AdmittedDraftCounts(
                    admitted_cpu, self._admitted_drafts_event
                )
            elif draft_budget < raw_total_drafts:
                admitted_drafts = AdmittedDraftCounts.from_cpu(admitted_np)
        return (
            self._cu_num_logits[: num_reqs + 1],
            self.query_start_loc,
            draft_budget,
            admitted_drafts,
        )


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
    is_tree_mode: bool = False,
    dp_size: int = 1,
) -> AdaptiveVerificationManager | None:
    if not enable_adaptive_verification:
        return None

    # The selector rejects unsupported backends, but models that
    # hard-wire theirs (e.g. DeepSeek-V4) never go through it.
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

    # The runner's decode_query_len, the width varlen decode graphs capture.
    max_query_len = req_states.num_speculative_steps + num_bonus_tokens
    unsupported: tuple[str | None, int | None] | None = (
        get_varlen_cudagraph_unsupported_backend(
            attn_groups,
            vllm_config,
            max_query_len,
            checked_layer_names=target_layer_names,
        )
    )
    if unsupported is None and additional_attn_cg_support is not None:
        # Groups built outside init_attn_backend report only their support
        # level, and without a bound only ALWAYS replays varlen batches.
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
    supports_skip_drafts = type(
        vllm_config.speculative_config.speculator_config
    ).allow_skip_drafts()
    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        max_concurrent_batches=vllm_config.max_concurrent_batches,
        supports_skip_drafts=supports_skip_drafts,
        is_tree_mode=is_tree_mode,
        dp_size=dp_size,
    )
