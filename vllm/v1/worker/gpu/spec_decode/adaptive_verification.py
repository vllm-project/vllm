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
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.async_utils import StepTimingSample, new_d2h_stream, stream
from vllm.v1.worker.gpu.attn_utils import (
    get_query_lens_mismatch_unsupported_backend,
    get_varlen_cudagraph_unsupported_backend,
)
from vllm.v1.worker.gpu.spec_decode.adaptive_mode_policy import (
    _CF_D0_PRIOR,
    _CF_HAZARD_EPS,
    _CF_HAZARD_PRIOR,
    _CF_LOG_GAMMA_CLAMP,
    _CF_PROB_EPS,
    AsyncChainConfidenceRing,
    AVProbeBatch,
    emit_chain_l0_probes,
    emit_chain_l1_probes,
    estimate_counterfactual_survival,
    fill_undrafted,
    fill_unobserved_survival,
    max_probe_ctx_for_query,
    max_probe_query_len,
    resolve_long_profile_context,
    sanitize_probabilities,
    score_budget_curve,
    select_l1_probe_buckets,
)
from vllm.v1.worker.gpu.spec_decode.cost_surface import (
    CostSurface2D,
    CtxWindows,
    build_cost_surface_2d,
    build_cost_tables_from_curves,
    median_curve,
    select_ref_context_len,
    update_kappa_ema,
    update_kappa_pair_ema,
)
from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    BPS_DENOMINATOR,
    DEFAULT_PROBE_INTERVAL_MAX,
    DEFAULT_PROBE_INTERVAL_MIN,
    DEFAULT_SWITCH_ENTER_STREAK,
    DEFAULT_SWITCH_HYSTERESIS_BPS,
    MODE_BIT_CHAIN,
    MODE_BIT_SKIP,
    MODE_BIT_TREE,
    PROBE_REQUEST_COLD_OFFSET,
    PROBE_REQUEST_DOMINATED,
    DPModeForecast,
    ModePolicyState,
    ProposalMode,
    ProposalSlotLedger,
    StepVerificationPlan,
    VerifyLayout,
    parse_forced_proposal_mode,
    resolve_dp_mode_consensus,
)

logger = init_logger(__name__)
_PROFILE_REPLAYS = 5
_PROFILE_2D_REPLAYS = 3
_LIVE_EMA_WARMUP_STEPS = 8
_LIVE_TP_SYNC_INTERVAL = 64
_SKIP_DRAFTS_HYSTERESIS = 1.0 + DEFAULT_SWITCH_HYSTERESIS_BPS / float(BPS_DENOMINATOR)
_SKIP_DRAFTS_ENTER_STREAK = DEFAULT_SWITCH_ENTER_STREAK
_SKIP_DRAFTS_PROBE_INTERVAL = DEFAULT_PROBE_INTERVAL_MIN
_SKIP_DRAFTS_PROBE_INTERVAL_MAX = DEFAULT_PROBE_INTERVAL_MAX
_COLD_PRIOR_BASE = 0.8
_SURVIVAL_EMA_HALF_SAMPLES = 64.0
_B1_EMA_BLEND_WEIGHT = 0.5
_MAX_MODE_OBS_AGE = 8
_SKIP_TIMING_PROBE_COMPETITIVE_MULT = 1.15
_RATE_EPS = 1e-6
_UNSPECIFIED_BANK_COUNTS: tuple[int, int] = (-1, -1)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator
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
    shortened_draft: bool = False
    verify_recorded: bool = False
    commit_recorded: bool = False
    armed: bool = False
    is_full_cudagraph: bool = True
    verify_layout: VerifyLayout = VerifyLayout.TREE
    proposal_mode: ProposalMode = ProposalMode.TREE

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
    verify_layout: VerifyLayout = VerifyLayout.ORDINARY_ZERO
    incoming_layout: VerifyLayout = VerifyLayout.ORDINARY_ZERO
    is_dp_forced_tree_zero: bool = False
    is_probe_verify: bool = False


class _StepForecastContext(NamedTuple):
    """Shared next-step verify geometry and SKIP baseline for mode forecasting."""

    samp_slots: np.ndarray
    num_reqs: int
    num_sampling_reqs: int
    num_spec_tokens_to_schedule: int
    verify_num_reqs: int
    verify_non_draft: int
    verify_ctx_lens: np.ndarray
    draft_ctx_lens: np.ndarray
    verify_use_cg: bool
    token_budget_cap: int
    v_zero_ms: float
    v_dec_zero_ms: float
    y_skip: float
    w_skip: float
    next_prefill_tree_excess_ms: float = 0.0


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
        supports_chain_mode: bool = False,
        chain_num_drafts: int = 0,
        supports_mixed_prefill_tree_verify: bool = True,
        temperature_np: np.ndarray | None = None,
    ) -> None:
        """Initialize all host-side runtime/calibration fields cleanly."""
        self.is_tree_mode = bool(is_tree_mode)
        self.supports_chain_mode = bool(
            supports_chain_mode and self.is_tree_mode and int(chain_num_drafts) > 0
        )
        self.chain_num_drafts = int(chain_num_drafts) if self.supports_chain_mode else 0
        self.supports_mixed_prefill_tree_verify = bool(
            supports_mixed_prefill_tree_verify
        )
        self._temperature_np: np.ndarray | None = temperature_np
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        self._cost_surface: CostSurface2D | None = None
        self._cudagraph_limit = 0
        self._capture_sizes: tuple[int, ...] = ()
        self._batch_budget: _BatchDraftBudget | None = None
        self.last_per_req_draft_ub: np.ndarray | None = None
        self._dp_size = max(1, int(dp_size))
        self._is_tp_rank_0 = is_tp_rank_0
        self.supports_skip_drafts = supports_skip_drafts
        self.uses_unified_mode_policy = bool(
            self.supports_chain_mode or (supports_skip_drafts and self._dp_size > 1)
        )
        self._forced_proposal_mode: ProposalMode | None = parse_forced_proposal_mode(
            envs.VLLM_SPEC_DECODE_MODE
        )
        if (
            self._forced_proposal_mode is not None
            and (self.engine_legal_mode_mask & self._forced_proposal_mode.bit) == 0
        ):
            raise ValueError(
                f"VLLM_SPEC_DECODE_MODE={self._forced_proposal_mode.name} is not "
                "supported by this model/speculator configuration "
                f"(legal_mode_mask={self.engine_legal_mode_mask:#x})."
            )
        self._mode_policy_state = ModePolicyState(
            incumbent=ProposalMode.TREE if self.is_tree_mode else ProposalMode.CHAIN
        )
        self._slot_ledger = ProposalSlotLedger(
            0, strict_round_check=self.supports_chain_mode
        )
        self._kappa_verify = 1.0
        self._kappa_verify_eager = 1.0
        self._kappa_verify_chain = 1.0
        self._kappa_verify_chain_eager = 1.0
        self._kappa_verify_zero = 1.0
        self._kappa_ctx = 1.0
        self._kappa_ctx_eager = 1.0
        self._kappa_ctx_chain = 1.0
        self._kappa_ctx_chain_eager = 1.0
        self._kappa_draft = 1.0
        self._kappa_draft_chain = 1.0
        self._kappa_draft_ctx = 1.0
        self._kappa_draft_skip = 1.0
        self._kappa_commit = 1.0
        self._tree_full_timed = False
        self._tree_eager_timed = False
        self._chain_full_timed = False
        self._chain_eager_timed = False
        self._zero_full_timed = False
        self._tree_draft_timed = False
        self._chain_draft_timed = False
        self._skip_draft_timed = False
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
        self._pending_probe_mode: ProposalMode | None = None
        self._pending_probe_round: int = 0
        self._probe_awaiting_refit_banks: list[ProposalMode | None] = [None, None]
        self._tree_graded_banks: list[bool] = [False, False]
        self._chain_graded_banks: list[bool] = [False, False]
        self._bank_cold_probed_mask: list[int] = [0, 0]
        self._last_forecast_active_banks: tuple[int, ...] = ()
        self._unrefitted_probe_rounds_by_bank: list[set[int]] = [set(), set()]
        self._last_completed_stale_seq = 0
        self._last_completed_stale_conf: np.ndarray | None = None
        self._last_completed_stale_obs: np.ndarray | None = None
        self._last_completed_stale_obs_round: np.ndarray | None = None
        self._last_completed_stale_num_drafted: np.ndarray | None = None
        self._last_completed_stale_valid_steps: np.ndarray | None = None
        self._mean_survival_ema: np.ndarray | None = None
        self._mean_survival_ema_count: np.ndarray | None = None
        self._mean_survival_ema_seq = 0
        self._mean_survival_ema_stoch: np.ndarray | None = None
        self._mean_survival_ema_stoch_count: np.ndarray | None = None
        self._mean_survival_ema_stoch_seq = 0
        self._chain_mean_survival_ema: np.ndarray | None = None
        self._chain_mean_survival_ema_count: np.ndarray | None = None
        self._chain_mean_survival_ema_seq = 0
        self._chain_mean_survival_ema_stoch: np.ndarray | None = None
        self._chain_mean_survival_ema_stoch_count: np.ndarray | None = None
        self._chain_mean_survival_ema_stoch_seq = 0
        # Per-temperature-bank paired structural counterfactual calibration:
        self._paired_d0_sum: list[float] = [0.0, 0.0]
        self._paired_d0_cnt: list[float] = [0.0, 0.0]
        self._paired_beta_num: list[np.ndarray | None] = [None, None]
        self._paired_beta_den: list[np.ndarray | None] = [None, None]
        self._paired_beta_cnt: list[np.ndarray | None] = [None, None]
        self._paired_last_seqs: tuple[int, int] = (0, 0)
        self._paired_last_pair_round: int = -1
        self._skip_fence_rounds: set[int] = set()
        self._cold_prior: np.ndarray | None = None
        self._cold_prior_gpu: torch.Tensor | None = None
        self._chain_cold_prior: np.ndarray | None = None
        self._chain_cold_prior_gpu: torch.Tensor | None = None
        self._chain_confidence_probs: torch.Tensor | None = None
        self._chain_ring: AsyncChainConfidenceRing | None = None
        self._tie_step = 0
        self._available_draft_slots: np.ndarray = np.empty(0, dtype=np.int32)
        self._copy_events: list[torch.Event] | None = None
        self._pending_resets: list[set[int]] = []
        self._stale_synced: list[bool] = []
        self._stale_write_seq: list[int] = []
        self._stale_seq_counter = 0
        self._gpu_confidence_observed: np.ndarray = np.empty(0, dtype=np.bool_)
        self._stale_observed: list[np.ndarray] = []
        self._gpu_obs_round: np.ndarray = np.empty(0, dtype=np.int64)
        self._stale_obs_round: list[np.ndarray] = []
        self._draft_step_seq = 0
        self._last_tree_draft_round = 0
        self._last_chain_draft_round = 0
        self._gpu_valid_steps: np.ndarray = np.empty(0, dtype=np.int32)
        self._stale_valid_steps: list[np.ndarray] = []
        self._early_exit: DraftEarlyExit | None = None
        self._early_exit_params_set_this_step = False
        self._deferred_early_exit_updated = False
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
        return (
            self._batch_budget.verify_layout == VerifyLayout.TREE
            if self._batch_budget is not None
            else None
        )

    @property
    def pending_verify_layout(self) -> VerifyLayout | None:
        return (
            self._batch_budget.verify_layout if self._batch_budget is not None else None
        )

    @property
    def pending_dp_forced_tree_zero(self) -> bool:
        return (
            self._batch_budget.is_dp_forced_tree_zero
            if self._batch_budget is not None
            else False
        )

    @property
    def pending_is_probe_verify(self) -> bool:
        return (
            self._batch_budget.is_probe_verify
            if self._batch_budget is not None
            else False
        )

    @property
    def _tree_graded(self) -> bool:
        return any(self._tree_graded_banks)

    @_tree_graded.setter
    def _tree_graded(self, value: bool) -> None:
        v = bool(value)
        self._tree_graded_banks = [v, v]

    @property
    def _chain_graded(self) -> bool:
        return any(self._chain_graded_banks)

    @_chain_graded.setter
    def _chain_graded(self, value: bool) -> None:
        v = bool(value)
        self._chain_graded_banks = [v, v]

    def record_mode_graded(
        self,
        verify_layout: VerifyLayout,
        bank_obs_counts: tuple[int, int] | None = _UNSPECIFIED_BANK_COUNTS,
        *,
        is_probe_verify: bool = False,
    ) -> None:
        """Record that a real positive-draft step completed rejection grading."""
        if verify_layout == VerifyLayout.TREE:
            banks = self._tree_graded_banks
            graded_mode = ProposalMode.TREE
        elif verify_layout == VerifyLayout.ORDINARY_CHAIN:
            banks = self._chain_graded_banks
            graded_mode = ProposalMode.CHAIN
        else:
            return
        if bank_obs_counts is None:
            # Ambiguous mixed-temperature admission: neither bank is proven
            # graded, so credit neither bank and retain awaiting-refit flags.
            return
        if bank_obs_counts == _UNSPECIFIED_BANK_COUNTS:
            banks[0] = True
            if is_probe_verify and self._probe_awaiting_refit_banks[0] == graded_mode:
                self._probe_awaiting_refit_banks[0] = None
            return
        for b in (0, 1):
            if bank_obs_counts[b] > 0:
                banks[b] = True
                if (
                    is_probe_verify
                    and self._probe_awaiting_refit_banks[b] == graded_mode
                ):
                    self._probe_awaiting_refit_banks[b] = None

    @property
    def mode_policy_state(self) -> ModePolicyState:
        return self._mode_policy_state

    @property
    def forced_proposal_mode(self) -> ProposalMode | None:
        return self._forced_proposal_mode

    @property
    def engine_legal_mode_mask(self) -> int:
        mask = MODE_BIT_TREE if self.is_tree_mode else MODE_BIT_CHAIN
        # Executable CHAIN legality is decoupled from probe completeness so
        # cross-rank DP mask intersections with decode-only mixed-prefill ranks
        # never collapse to zero; CostSurface2D falls back to shared base costs
        # when dedicated chain probes are absent.
        if self.supports_chain_mode:
            mask |= MODE_BIT_CHAIN
        if self.supports_skip_drafts:
            mask |= MODE_BIT_SKIP
        return mask

    def sync_forced_proposal_mode(self, dp_size: int = 1) -> None:
        """Ensure every TP and DP rank shares one authoritative forced mode."""
        mode = get_tp_group().broadcast_object(self._forced_proposal_mode, src=0)
        if dp_size > 1 and not should_skip_dp_coordination():
            mode = get_dp_group().broadcast_object(mode, src=0)
        if mode != self._forced_proposal_mode:
            logger.warning(
                "Unifying mismatched VLLM_SPEC_DECODE_MODE across ranks to %s.",
                mode.name if mode is not None else "AUTO",
            )
        self._forced_proposal_mode = mode

    def on_dp_reconfigured(self, new_dp_size: int) -> None:
        """Reset distributed policy and ledger state at a drained DP resize."""
        self._dp_size = max(1, int(new_dp_size))
        self.uses_unified_mode_policy = bool(
            self.supports_chain_mode
            or (self.supports_skip_drafts and self._dp_size > 1)
        )
        self._batch_budget = None
        self._slot_ledger.invalidate_all()
        self._mode_policy_state = ModePolicyState(
            incumbent=ProposalMode.TREE if self.is_tree_mode else ProposalMode.CHAIN
        )
        self._verify_probe_pending = False
        self._pending_probe_mode = None
        self._pending_probe_round = 0
        self._probe_awaiting_refit_banks = [None, None]
        self._tree_graded_banks = [False, False]
        self._chain_graded_banks = [False, False]
        self._bank_cold_probed_mask = [0, 0]
        self._last_forecast_active_banks = ()
        self._unrefitted_probe_rounds_by_bank = [set(), set()]
        self._mean_survival_ema_seq = 0
        self._mean_survival_ema_stoch_seq = 0
        self._chain_mean_survival_ema_seq = 0
        self._chain_mean_survival_ema_stoch_seq = 0
        self._deferred_early_exit_updated = False
        self._consecutive_zero_verify_steps = 0
        self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        self._draft_step_seq = 0
        self._last_tree_draft_round = 0
        self._last_chain_draft_round = 0
        self._paired_last_seqs = (0, 0)
        self._paired_last_pair_round = -1
        self._skip_fence_rounds.clear()
        if len(self._gpu_confidence_observed) > 0:
            self._gpu_confidence_observed.fill(False)
        if len(self._gpu_obs_round) > 0:
            self._gpu_obs_round.fill(-1)
        for obs_arr in self._stale_observed:
            obs_arr.fill(False)
        for arr in self._stale_obs_round:
            arr.fill(-1)
        for i in range(len(self._stale_write_seq)):
            self._stale_write_seq[i] = 0
        self._stale_seq_counter = 0
        self._last_completed_stale_seq = 0
        if self._last_completed_stale_obs is not None:
            self._last_completed_stale_obs.fill(False)
        if self._last_completed_stale_obs_round is not None:
            self._last_completed_stale_obs_round.fill(-1)
        if self._chain_ring is not None:
            self._chain_ring.clear_obs_rounds()

    def clear_cost_surface(self) -> None:
        """Drop calibrated cost tables/surface before a coordinated recapture."""
        self.cost_tables = None
        self._cost_surface = None

    def broadcast_cost_surface(
        self, dp_group: "GroupCoordinator", *, src: int = 0
    ) -> None:
        """Synchronize cost tables and 2D cost surface across DP ranks."""
        cost_tables, cost_surface = dp_group.broadcast_object(
            (self.cost_tables, self._cost_surface),
            src=src,
        )
        self.cost_tables = cost_tables
        self._cost_surface = cost_surface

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
        supports_chain_mode: bool = False,
        chain_num_drafts: int = 0,
        supports_mixed_prefill_tree_verify: bool = True,
        temperature_np: np.ndarray | None = None,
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
            supports_chain_mode=supports_chain_mode,
            chain_num_drafts=chain_num_drafts,
            supports_mixed_prefill_tree_verify=supports_mixed_prefill_tree_verify,
            temperature_np=temperature_np,
        )
        if self.is_tree_mode and self.num_speculative_steps > 0:
            # Tree slots store cumulative arrival probabilities S(u) for depth>=1
            # draft nodes (symmetric with chain cold prior starting at 0.8^1).
            self._cold_prior = _COLD_PRIOR_BASE ** np.arange(
                1, self.num_speculative_steps + 1, dtype=np.float32
            )
            self._cold_prior_gpu = torch.from_numpy(self._cold_prior).to(device)
        if self.supports_chain_mode:
            self._chain_cold_prior = _COLD_PRIOR_BASE ** np.arange(
                1, self.chain_num_drafts + 1, dtype=np.float32
            )
            self._chain_cold_prior_gpu = torch.from_numpy(self._chain_cold_prior).to(
                device
            )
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
        self._stale_write_seq = [0] * num_slots
        self._stale_seq_counter = 0
        self._gpu_confidence_observed = np.zeros(max_num_reqs, dtype=np.bool_)
        self._stale_observed = [
            np.zeros(max_num_reqs, dtype=np.bool_) for _ in range(num_slots)
        ]
        self._gpu_obs_round = np.full(max_num_reqs, -1, dtype=np.int64)
        self._stale_obs_round = [
            np.full(max_num_reqs, -1, dtype=np.int64) for _ in range(num_slots)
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
        self._slot_ledger = ProposalSlotLedger(
            max_num_reqs, strict_round_check=self.supports_chain_mode
        )
        if self.supports_chain_mode:
            self._chain_confidence_probs = torch.empty(
                (max_num_reqs, self.chain_num_drafts),
                dtype=torch.float32,
                device=device,
            )
            assert self._chain_cold_prior_gpu is not None
            self._chain_confidence_probs.copy_(self._chain_cold_prior_gpu.unsqueeze(0))
            self._chain_ring = AsyncChainConfidenceRing(
                max_num_reqs,
                self.chain_num_drafts,
                num_slots,
                device,
                self._chain_cold_prior,
            )

    def _cold_prior_val(self) -> np.ndarray:
        if self._cold_prior is not None:
            return self._cold_prior
        return np.ones(self.num_speculative_steps, dtype=np.float32)

    def _reset_gpu_confidence_row(self, req_idx: int) -> None:
        if self._cold_prior_gpu is not None:
            self._confidence_probs[req_idx].copy_(self._cold_prior_gpu)
        else:
            self._confidence_probs[req_idx].fill_(1.0)
        if self._chain_confidence_probs is not None:
            assert self._chain_cold_prior_gpu is not None
            self._chain_confidence_probs[req_idx].copy_(self._chain_cold_prior_gpu)

    def _assign_draft_token_budget(
        self,
        confidence_probs: torch.Tensor,
        idx_mapping: torch.Tensor,
        capacities: torch.Tensor,
        draft_budget: int,
        *,
        is_cumulative: bool,
        tie_offset: int = 0,
    ) -> None:
        """Protected ranking seam used by both warmup and live serving."""
        assign_draft_token_budget(
            confidence_probs,
            idx_mapping,
            capacities,
            draft_budget,
            self._draft_survival,
            is_cumulative=is_cumulative,
            tie_offset=tie_offset,
        )

    def warmup_budget_kernel(self) -> None:
        """JIT the draft-budget kernel so the first binding step doesn't compile."""
        capacities = self._batch_draft_capacity[:1].fill_(self.num_speculative_steps)
        idx_mapping = torch.zeros(1, dtype=torch.int64, device=capacities.device)
        self._assign_draft_token_budget(
            self._confidence_probs,
            idx_mapping,
            capacities,
            1,
            is_cumulative=self.is_tree_mode,
        )
        if self._chain_confidence_probs is not None:
            capacities.fill_(self.chain_num_drafts)
            self._assign_draft_token_budget(
                self._chain_confidence_probs,
                idx_mapping,
                capacities,
                1,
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

    def _finalize_stale_slot(self, slot_idx: int) -> None:
        """Apply deferred resets and publish a landed D2H confidence slot."""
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
            if slot_idx < len(self._stale_obs_round):
                self._stale_obs_round[slot_idx][reset_ids] = -1
            self._stale_valid_steps[slot_idx][reset_ids] = self.num_speculative_steps
            resets.clear()
        self._stale_synced[slot_idx] = True
        if (
            slot_idx < len(self._stale_write_seq)
            and self._stale_write_seq[slot_idx] > self._last_completed_stale_seq
        ):
            self._last_completed_stale_seq = self._stale_write_seq[slot_idx]
            self._last_completed_stale_conf = self._stale_confidences[
                slot_idx
            ].np.copy()
            self._last_completed_stale_obs = self._stale_observed[slot_idx].copy()
            self._last_completed_stale_obs_round = (
                self._stale_obs_round[slot_idx].copy()
                if slot_idx < len(self._stale_obs_round)
                else None
            )
            self._last_completed_stale_num_drafted = (
                self._stale_num_drafted[slot_idx].np.copy()
                if self._undrafted is not None
                else None
            )
            self._last_completed_stale_valid_steps = self._stale_valid_steps[
                slot_idx
            ].copy()

    def _drain_ready_stale_slots(self) -> None:
        """Finalize every completed D2H ring slot without blocking the host."""
        if not self._stale_synced:
            return
        for idx in range(len(self._stale_synced)):
            if not self._stale_synced[idx] and (
                not self._copy_events or self._copy_events[idx].query()
            ):
                self._finalize_stale_slot(idx)

    def _ensure_stale_synced(self, slot_idx: int) -> None:
        """Synchronize one specific ring slot on demand (non-hot-path helper)."""
        if not self._copy_events or (
            self._stale_synced and self._stale_synced[slot_idx]
        ):
            return
        if not self._copy_events[slot_idx].query():
            with gpu_sync_allowed():
                self._copy_events[slot_idx].synchronize()
        self._finalize_stale_slot(slot_idx)

    def _latest_ready_stale_slot(self) -> int | None:
        """Pick the most recently landed Tree stale snapshot without blocking."""
        if (
            not self._stale_write_seq
            or not self._copy_events
            or self._stale_seq_counter == 0
        ):
            return self._stale_idx
        self._drain_ready_stale_slots()
        best_idx = -1
        best_seq = 0
        for idx, seq in enumerate(self._stale_write_seq):
            if seq > best_seq and self._stale_synced[idx]:
                best_idx = idx
                best_seq = seq
        return best_idx if best_idx >= 0 else None

    def _read_stale_tree_snapshot_with_round(
        self, slots: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        int,
    ]:
        """Read `(conf, obs, obs_round, num_drafted, valid_steps, seq)` non-blocking."""
        read_idx = self._latest_ready_stale_slot()
        read_seq = (
            self._stale_write_seq[read_idx]
            if read_idx is not None and read_idx < len(self._stale_write_seq)
            else 0
        )
        if (
            self._last_completed_stale_conf is not None
            and self._last_completed_stale_seq > read_seq
        ):
            assert self._last_completed_stale_obs is not None
            conf = self._last_completed_stale_conf[slots]
            obs = self._last_completed_stale_obs[slots]
            obs_rnd = (
                self._last_completed_stale_obs_round[slots]
                if self._last_completed_stale_obs_round is not None
                else np.full(len(slots), -1, dtype=np.int64)
            )
            nd = (
                self._last_completed_stale_num_drafted[slots]
                if self._last_completed_stale_num_drafted is not None
                else None
            )
            vs = self._last_completed_stale_valid_steps
            return conf, obs, obs_rnd, nd, vs, self._last_completed_stale_seq
        if read_idx is not None:
            conf = self._stale_confidences[read_idx].np[slots]
            obs = self._stale_observed[read_idx][slots]
            obs_rnd = (
                self._stale_obs_round[read_idx][slots]
                if read_idx < len(self._stale_obs_round)
                else np.full(len(slots), -1, dtype=np.int64)
            )
            nd = (
                self._stale_num_drafted[read_idx].np[slots]
                if self._undrafted is not None
                else None
            )
            vs = self._stale_valid_steps[read_idx]
            return conf, obs, obs_rnd, nd, vs, read_seq
        if self._last_completed_stale_conf is not None:
            assert self._last_completed_stale_obs is not None
            conf = self._last_completed_stale_conf[slots]
            obs = self._last_completed_stale_obs[slots]
            obs_rnd = (
                self._last_completed_stale_obs_round[slots]
                if self._last_completed_stale_obs_round is not None
                else np.full(len(slots), -1, dtype=np.int64)
            )
            nd = (
                self._last_completed_stale_num_drafted[slots]
                if self._last_completed_stale_num_drafted is not None
                else None
            )
            vs = self._last_completed_stale_valid_steps
            return conf, obs, obs_rnd, nd, vs, self._last_completed_stale_seq
        # No completed async copy yet: return cold-prior snapshot with zero sync.
        cold = self._cold_prior_val()
        conf = np.broadcast_to(
            cold[None, :], (len(slots), self.num_speculative_steps)
        ).copy()
        obs = np.zeros(len(slots), dtype=np.bool_)
        obs_rnd = np.full(len(slots), -1, dtype=np.int64)
        nd = (
            np.full(len(slots), self.num_speculative_steps, dtype=np.int32)
            if self._undrafted is not None
            else None
        )
        return conf, obs, obs_rnd, nd, None, 0

    def _read_stale_tree_snapshot_with_seq(
        self, slots: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        int,
    ]:
        """Non-blocking read of `(conf, obs, num_drafted, valid_steps, seq)`."""
        conf, obs, _, nd, vs, seq = self._read_stale_tree_snapshot_with_round(slots)
        return conf, obs, nd, vs, seq

    def _read_stale_chain_snapshot_with_round(
        self, slots: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Non-blocking read of `(chain_conf[B, width], obs[B], obs_round[B], seq)`."""
        assert self._chain_ring is not None
        return self._chain_ring.read_snapshot_with_round(slots, width)

    def _read_stale_chain_snapshot(
        self, slots: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Non-blocking read of `(chain_conf[B, width], chain_obs[B])`."""
        conf, obs, _, _ = self._read_stale_chain_snapshot_with_round(slots, width)
        return conf, obs

    def remove_request(self, req_idx: int) -> None:
        """Invalidate per-slot proposal ownership on finish or preemption."""
        self._slot_ledger.reset_slot(req_idx)

    def add_request(self, req_idx: int) -> None:
        self._slot_ledger.reset_slot(req_idx)
        self._gpu_confidence_observed[req_idx] = False
        if len(self._gpu_obs_round) > req_idx:
            self._gpu_obs_round[req_idx] = -1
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
                if i < len(self._stale_obs_round):
                    self._stale_obs_round[i][req_idx] = -1
                self._stale_valid_steps[i][req_idx] = self.num_speculative_steps
            else:
                self._pending_resets[i].add(req_idx)
        if self._last_completed_stale_conf is not None:
            assert self._last_completed_stale_obs is not None
            assert self._last_completed_stale_valid_steps is not None
            self._last_completed_stale_conf[req_idx] = cold
            self._last_completed_stale_obs[req_idx] = False
            if self._last_completed_stale_obs_round is not None:
                self._last_completed_stale_obs_round[req_idx] = -1
            if self._last_completed_stale_num_drafted is not None:
                self._last_completed_stale_num_drafted[req_idx] = (
                    self.num_speculative_steps
                )
            self._last_completed_stale_valid_steps[req_idx] = self.num_speculative_steps
        if self._chain_ring is not None:
            self._chain_ring.reset_slot(req_idx)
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
        enable_chain_probes: bool | None = None,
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
    ) -> Iterator[AVProbeBatch]:
        """Dummy-run kwargs whose step timings seed the 2D live cost surface."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        max_num_reqs = self.req_states.max_num_reqs
        if max_probe_reqs is not None:
            max_num_reqs = min(max_num_reqs, max(1, int(max_probe_reqs)))
        decode_width = self.num_speculative_steps + self.num_bonus_tokens
        do_chain_probes = (
            self.supports_chain_mode
            if enable_chain_probes is None
            else bool(enable_chain_probes and self.supports_chain_mode)
        )
        eff_max_model_len = (
            int(max_model_len)
            if max_model_len is not None
            else self.req_states.max_model_len
        )
        if eff_max_model_len is not None and eff_max_model_len > 0:
            decode_width = max(1, min(decode_width, int(eff_max_model_len)))

        l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
        if eff_max_model_len is not None:
            l1 = max(0, min(l1, eff_max_model_len - decode_width - 1))
        page_size = max(1, int(kv_block_size))
        l0_chain = min(64, l1)
        if not self.is_tree_mode:
            l0 = l0_chain
        elif l1 > 2 * page_size:
            # Anchor L0 two tokens before a KV page boundary so startup tree
            # commit probes exercise cross-page writes without collapsing l1-l0.
            l0 = max(
                page_size - 2,
                (min(max(64, page_size), l1) // page_size) * page_size - 2,
            )
        else:
            l0 = min(64, l1 // 4)

        caps: list[tuple[int, int, int]] = (
            [
                (int(c[0]), max(1, int(c[1])), int(c[2]) if len(c) >= 3 else 0)
                for c in kv_group_capacities
            ]
            if kv_group_capacities
            else (
                [(committed_kv_blocks, max(1, kv_block_size), 0)]
                if committed_kv_blocks > 0
                else []
            )
        )

        def _max_query_len(
            num_reqs: int,
            ctx_len: int,
            *,
            cap_to_decode: bool,
            width: int = decode_width,
            skip_drafts: bool = False,
        ) -> int:
            return max_probe_query_len(
                num_reqs,
                ctx_len,
                cap_to_decode=cap_to_decode,
                width=width,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
                kv_cap_resolver=(
                    (kv_skip_cap_resolver or kv_cap_resolver)
                    if skip_drafts
                    else kv_cap_resolver
                ),
                skip_drafts=skip_drafts,
            )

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

        emitted: set[tuple[int, int, int, bool, bool | None, ProposalMode | None]] = (
            set()
        )

        def _emit_once(
            num_tokens: int,
            num_reqs: int,
            ctx_len: int,
            replays: int = _PROFILE_2D_REPLAYS,
            *,
            allow_skip_drafts: bool = False,
            probe_tree_verify: bool | None = None,
            probe_proposal_mode: ProposalMode | None = None,
        ) -> Iterator[AVProbeBatch]:
            key = (
                num_tokens,
                num_reqs,
                ctx_len,
                allow_skip_drafts,
                probe_tree_verify,
                probe_proposal_mode,
            )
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
            batch: AVProbeBatch = {
                "num_tokens": num_tokens,
                "num_reqs": num_reqs,
                "context_len": ctx_len,
            }
            if allow_skip_drafts:
                batch["allow_skip_drafts"] = True
            if probe_tree_verify is not None:
                batch["probe_tree_verify"] = bool(probe_tree_verify)
            if probe_proposal_mode is not None:
                batch["probe_proposal_mode"] = probe_proposal_mode
            elif do_chain_probes:
                batch["probe_proposal_mode"] = (
                    ProposalMode.SKIP if allow_skip_drafts else ProposalMode.TREE
                )
            for _ in range(replays):
                yield batch.copy()

        self._capture_sizes = tuple(capture_sizes)
        cg_limit = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
        max_decode_tokens = min(max_num_tokens, max_num_reqs * decode_width)
        tail_limit = (
            min(max_num_tokens, max_num_reqs * eff_max_model_len)
            if eff_max_model_len is not None and eff_max_model_len > 0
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
                b_replays = _PROFILE_REPLAYS if b == 1 else replays
                yield from _emit_once(hi, b, l0, b_replays)
                if lo < hi and b == widest[0]:
                    yield from _emit_once(lo, b, l0, b_replays)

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

        tree_cross_bs: list[int] = []
        if cg_limit > 0 and decode_width >= 2:
            b_pow = 2
            while b_pow <= max_num_reqs:
                q_lim = _max_query_len(b_pow, l0, cap_to_decode=True)
                if b_pow < cg_limit < min(b_pow * q_lim, max_num_tokens):
                    tree_cross_bs.append(b_pow)
                b_pow *= 2
        near_tail_ts = (
            {cg_limit + 1, min(cg_limit + cg_limit // 2, max_decode_tokens)}
            if cg_limit > 0
            else set()
        )
        for num_tokens in sorted(tail_sizes):
            b_hi = min(
                num_tokens - 1
                if (self.is_tree_mode and num_tokens > 1)
                else num_tokens,
                max_num_reqs,
            )
            while b_hi >= 1 and num_tokens > b_hi * _max_query_len(
                b_hi, l0, cap_to_decode=False
            ):
                b_hi -= 1
            if b_hi < 1:
                continue
            if num_tokens <= max_decode_tokens:
                b_lo = min(b_hi, max(1, cdiv(num_tokens, decode_width)))
                cand_bs = {b_lo, b_hi}
                if num_tokens in near_tail_ts:
                    for b in tree_cross_bs:
                        if b <= b_hi and num_tokens <= b * _max_query_len(
                            b, l0, cap_to_decode=True
                        ):
                            cand_bs.add(b)
                tail_reqs = sorted(cand_bs)
            else:
                tail_reqs = [b_hi]
            for b in tail_reqs:
                yield from _emit_once(num_tokens, b, l0)

        # 2b. Matched eager B=1 prefill pair (TREE vs ORDINARY) to measure
        # Triton-vs-native multi-token prefill attention overhead on the live GPU.
        if (
            self.is_tree_mode
            and self.supports_mixed_prefill_tree_verify
            and cg_limit > 0
        ):
            t_pref = min(
                tail_limit,
                max(cg_limit + 1, 4 * cg_limit),
                _max_query_len(1, l0, cap_to_decode=False),
            )
            if t_pref > max(decode_width, cg_limit):
                yield from _emit_once(t_pref, 1, l0, probe_tree_verify=True)
                yield from _emit_once(t_pref, 1, l0, probe_tree_verify=False)

        # 3. Bypass draft cost (allow_skip_drafts=True) on log-spaced sizes.
        l0_skip = l0_chain if do_chain_probes else l0
        if enable_skip_probes and capture_sizes:
            skip_tokens = sorted(
                {
                    t
                    for t in capture_sizes
                    if t <= max_num_reqs
                    and (t == max_num_reqs or (t & (t - 1)) == 0)
                    and _max_query_len(t, l0_skip, cap_to_decode=True, skip_drafts=True)
                    >= 1
                }
                | (
                    {max_num_reqs}
                    if max_num_reqs <= max_num_tokens
                    and _max_query_len(
                        max_num_reqs, l0_skip, cap_to_decode=True, skip_drafts=True
                    )
                    >= 1
                    else set()
                )
                or {capture_sizes[0]}
            )
            for num_tokens in skip_tokens:
                b_skip = min(num_tokens, max_num_reqs)
                while b_skip >= 1 and (
                    (
                        q_skip := _max_query_len(
                            b_skip, l0_skip, cap_to_decode=True, skip_drafts=True
                        )
                    )
                    < (1 if self.is_tree_mode else decode_width)
                    or num_tokens > b_skip * q_skip
                ):
                    b_skip -= 1
                if b_skip >= 1:
                    yield from _emit_once(
                        num_tokens,
                        b_skip,
                        l0_skip,
                        allow_skip_drafts=True,
                        probe_tree_verify=False if do_chain_probes else None,
                        probe_proposal_mode=(
                            ProposalMode.SKIP if do_chain_probes else None
                        ),
                    )

        # 3b. Factorized ordinary-chain verify + chain draft probes for dual
        # `{Tree, Chain, Skip}` speculators.
        chain_width = self.chain_num_drafts + self.num_bonus_tokens
        if do_chain_probes:
            yield from emit_chain_l0_probes(
                max_num_reqs=max_num_reqs,
                max_num_tokens=max_num_tokens,
                chain_width=chain_width,
                l0=l0_chain,
                cg_limit=cg_limit,
                capture_sizes=capture_sizes,
                replays=_PROFILE_2D_REPLAYS,
                max_query_len_fn=lambda b, c: _max_query_len(
                    b, c, cap_to_decode=True, width=chain_width
                ),
                emit_once=_emit_once,
            )

        # 4. Matched long-context anchors (optional L_mid for mixed SWA+Full, plus L1).
        if not capture_sizes:
            return

        if (
            l1 > l0
            and (
                tree_ctx := resolve_long_profile_context(
                    width=decode_width,
                    base_l1=l1,
                    anchor_l0=l0,
                    max_num_reqs=max_num_reqs,
                    max_num_tokens=max_num_tokens,
                    eff_max_model_len=eff_max_model_len,
                    caps=caps,
                    max_swa_window=max_swa_window,
                    has_full_attn=has_full_attn,
                    require_full_width=True,
                    kv_cap_resolver=kv_cap_resolver,
                )
            )
            is not None
        ):
            t_l1, t_l_mid, t_l1_serial = tree_ctx
            l1_graphs = _legal_graph_intervals(t_l1)
            if l1_graphs:
                l1_serial_by_cap = (
                    {
                        c: rows[0]
                        for c, rows in _legal_graph_intervals(t_l1_serial)
                        if rows[0][0] == 1
                    }
                    if t_l1_serial > t_l1
                    else {}
                )
                selected_caps = select_l1_probe_buckets(l1_graphs, decode_width)
                for cap, rows in l1_graphs:
                    if cap not in selected_caps:
                        continue
                    for b, _lo, hi in sorted({rows[0], rows[-1]}):
                        if b == 1 and cap in l1_serial_by_cap:
                            tok_hi = l1_serial_by_cap[cap][2]
                            ctx_hi = t_l1_serial
                        else:
                            tok_hi = hi
                            ctx_hi = t_l1
                        yield from _emit_once(tok_hi, b, l0)
                        if t_l_mid > l0:
                            yield from _emit_once(tok_hi, b, t_l_mid)
                        yield from _emit_once(tok_hi, b, ctx_hi)
            # Matched non-FULL (eager) long-context pairs for TREE verify at the
            # first beyond-graph decode anchor so `eager_ctx_slope` is identified.
            t_eager = cg_limit + 1
            if self.is_tree_mode and cg_limit > 0 and t_eager <= max_decode_tokens:
                b_hi = min(t_eager - 1 if t_eager > 1 else t_eager, max_num_reqs)
                while b_hi >= 1 and t_eager > b_hi * _max_query_len(
                    b_hi, l0, cap_to_decode=True
                ):
                    b_hi -= 1
                if b_hi >= 1:
                    b_lo = min(b_hi, max(1, cdiv(t_eager, decode_width)))
                    min_ctx_hi = min(t_l1, max(l0 + 512, t_l1 // 4))
                    for b in sorted({b_lo, b_hi}):
                        q_req = cdiv(t_eager, b)
                        ctx_hi = min(
                            t_l1,
                            max_probe_ctx_for_query(
                                b,
                                q_req,
                                t_l1,
                                eff_max_model_len=eff_max_model_len,
                                caps=caps,
                                kv_cap_resolver=kv_cap_resolver,
                            ),
                        )
                        if ctx_hi < min_ctx_hi:
                            continue
                        yield from _emit_once(t_eager, b, l0)
                        if t_l_mid > l0 and t_l_mid < ctx_hi:
                            yield from _emit_once(t_eager, b, t_l_mid)
                        yield from _emit_once(t_eager, b, ctx_hi)

        if do_chain_probes:
            raw_l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
            chain_ctx = resolve_long_profile_context(
                width=chain_width,
                base_l1=raw_l1,
                anchor_l0=l0_chain,
                max_num_reqs=max_num_reqs,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
                max_swa_window=max_swa_window,
                has_full_attn=has_full_attn,
                require_full_width=False,
                kv_cap_resolver=kv_cap_resolver,
            )
            if chain_ctx is not None:
                c_l1, c_l_mid, c_l1_serial = chain_ctx
                yield from emit_chain_l1_probes(
                    max_num_reqs=max_num_reqs,
                    max_num_tokens=max_num_tokens,
                    chain_width=chain_width,
                    l0=l0_chain,
                    l_mid=c_l_mid,
                    l1=c_l1,
                    l1_serial=c_l1_serial,
                    capture_sizes=capture_sizes,
                    replays=_PROFILE_2D_REPLAYS,
                    max_query_len_fn=lambda b, c: _max_query_len(
                        b, c, cap_to_decode=True, width=chain_width
                    ),
                    emit_once=_emit_once,
                    cg_limit=cg_limit,
                    max_ctx_len_fn=lambda b, q: max_probe_ctx_for_query(
                        b,
                        q,
                        c_l1,
                        eff_max_model_len=eff_max_model_len,
                        caps=caps,
                        kv_cap_resolver=kv_cap_resolver,
                    ),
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
            has_tree_samples = any(s.tree_verify and not s.skip_drafts for s in samples)
            verify_samples = [
                s
                for s in samples
                if not s.skip_drafts
                and not (
                    has_tree_samples and s.proposal_mode == int(ProposalMode.CHAIN)
                )
            ] or samples
            ref_ctx = select_ref_context_len(verify_samples)
            draft_curve = median_curve(
                (s.num_reqs, s.drafter_ms)
                for s in verify_samples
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
                for s in verify_samples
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
        if self._dp_size > 1 and not should_skip_dp_coordination():
            # Agree on one fitted cost surface and pad_cost_ratio across all
            # DP ranks once at startup so DP refill/timing never diverge.
            self.broadcast_cost_surface(get_dp_group(), src=0)
        self.sync_forced_proposal_mode(dp_size=self._dp_size)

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
        slot_v_layout = slot.verify_layout
        slot_p_mode = slot.proposal_mode
        is_full_cg = slot.is_full_cudagraph
        # Seed any first-timed kappa from its inherited sibling/regime drift so
        # `False -> True` never introduces a cold-1.0 step discontinuity.
        kv_s, kc_s, kve_s, kce_s, kd_s, _, kds_s = self._resolve_kappas(
            slot_v_layout, slot_p_mode, True
        )
        is_chain_verify = (
            self.supports_chain_mode and slot_v_layout == VerifyLayout.ORDINARY_CHAIN
        )
        is_zero_verify = (
            self.supports_chain_mode and slot_v_layout == VerifyLayout.ORDINARY_ZERO
        )
        if is_zero_verify or is_chain_verify:
            if is_full_cg:
                if not (self._chain_full_timed or self._zero_full_timed):
                    self._kappa_ctx_chain = kc_s
                if is_zero_verify:
                    first_zero = not self._zero_full_timed
                    if first_zero:
                        self._kappa_verify_zero = kv_s
                    self._zero_full_timed = True
                    self._kappa_verify_zero, self._kappa_ctx_chain = (
                        self._update_verify_kappa(
                            self._kappa_verify_zero,
                            self._kappa_ctx_chain,
                            actual_v,
                            slot,
                            alpha=0.5 if first_zero else None,
                        )
                    )
                else:
                    if not self._chain_full_timed:
                        self._kappa_verify_chain = kv_s
                    self._chain_full_timed = True
                    self._kappa_verify_chain, self._kappa_ctx_chain = (
                        self._update_verify_kappa(
                            self._kappa_verify_chain,
                            self._kappa_ctx_chain,
                            actual_v,
                            slot,
                        )
                    )
            else:
                if not self._chain_eager_timed:
                    self._kappa_verify_chain_eager = kve_s
                    self._kappa_ctx_chain_eager = kce_s
                self._chain_eager_timed = True
                self._kappa_verify_chain_eager, self._kappa_ctx_chain_eager = (
                    self._update_verify_kappa(
                        self._kappa_verify_chain_eager,
                        self._kappa_ctx_chain_eager,
                        actual_v,
                        slot,
                    )
                )
        elif is_full_cg:
            if not self._tree_full_timed:
                self._kappa_verify = kv_s
                self._kappa_ctx = kc_s
            self._tree_full_timed = True
            self._kappa_verify, self._kappa_ctx = self._update_verify_kappa(
                self._kappa_verify, self._kappa_ctx, actual_v, slot
            )
        else:
            if not self._tree_eager_timed:
                self._kappa_verify_eager = kve_s
                self._kappa_ctx_eager = kce_s
            self._tree_eager_timed = True
            self._kappa_verify_eager, self._kappa_ctx_eager = self._update_verify_kappa(
                self._kappa_verify_eager, self._kappa_ctx_eager, actual_v, slot
            )
        if had_commit and self._cost_surface is not None:
            pred_c = float(
                self._cost_surface.estimate_commit_ms(
                    slot.commit_num_reqs,
                    float(slot.actual_commit_tokens_cpu.item()),
                    kappa_commit=1.0,
                )
            )
            self._kappa_commit = update_kappa_ema(self._kappa_commit, actual_c, pred_c)
        if slot.shortened_draft:
            # Positive-width shortened draft timing matches neither full nor SKIP cost.
            pass
        elif (
            slot_p_mode == ProposalMode.SKIP
            and self._cost_surface is not None
            and self._cost_surface.has_skip_draft_probes
            and slot.pred_draft_ms > 0.0
        ):
            first_skip_d = not self._skip_draft_timed
            if first_skip_d:
                self._kappa_draft_skip = kds_s
            self._skip_draft_timed = True
            self._kappa_draft_skip = (
                update_kappa_ema(
                    self._kappa_draft_skip, actual_d, slot.pred_draft_ms, alpha=0.5
                )
                if first_skip_d
                else update_kappa_ema(
                    self._kappa_draft_skip, actual_d, slot.pred_draft_ms
                )
            )
        elif (
            self.supports_chain_mode
            and slot_p_mode == ProposalMode.CHAIN
            and not slot.skipped_drafts
        ):
            if not self._chain_draft_timed:
                self._kappa_draft_chain = kd_s
            self._chain_draft_timed = True
            self._kappa_draft_chain, self._kappa_draft_ctx = self._update_draft_kappa(
                self._kappa_draft_chain, self._kappa_draft_ctx, actual_d, slot
            )
        elif not slot.skipped_drafts:
            if not self._tree_draft_timed:
                self._kappa_draft = kd_s
            self._tree_draft_timed = True
            self._kappa_draft, self._kappa_draft_ctx = self._update_draft_kappa(
                self._kappa_draft, self._kappa_draft_ctx, actual_d, slot
            )

    @staticmethod
    def _update_draft_kappa(
        base_k: float,
        ctx_k: float,
        actual_d: float,
        slot: _LiveTimingSlot,
    ) -> tuple[float, float]:
        """Update base/context draft kappa EMA pair from one timing slot."""
        if slot.pred_draft_ctx_ms > 0.0:
            return update_kappa_pair_ema(
                base_k,
                ctx_k,
                actual_d,
                slot.pred_draft_base_ms,
                slot.pred_draft_ctx_ms,
            )
        return update_kappa_ema(base_k, actual_d, slot.pred_draft_ms), ctx_k

    @staticmethod
    def _update_verify_kappa(
        base_k: float,
        ctx_k: float,
        actual_v: float,
        slot: _LiveTimingSlot,
        *,
        alpha: float | None = None,
    ) -> tuple[float, float]:
        """Update base/context verify kappa EMA pair from one timing slot."""
        if slot.pred_verify_ctx_ms > 0.0:
            if alpha is not None:
                return update_kappa_pair_ema(
                    base_k,
                    ctx_k,
                    actual_v,
                    slot.pred_verify_base_ms,
                    slot.pred_verify_ctx_ms,
                    alpha=alpha,
                )
            return update_kappa_pair_ema(
                base_k,
                ctx_k,
                actual_v,
                slot.pred_verify_base_ms,
                slot.pred_verify_ctx_ms,
            )
        if alpha is not None:
            return (
                update_kappa_ema(base_k, actual_v, slot.pred_verify_ms, alpha=alpha),
                ctx_k,
            )
        return update_kappa_ema(base_k, actual_v, slot.pred_verify_ms), ctx_k

    def _resolve_verify_layout(
        self,
        verify_layout: VerifyLayout | None,
        tree_verify: bool | None,
    ) -> VerifyLayout:
        if verify_layout is not None:
            return verify_layout
        if tree_verify is True:
            return VerifyLayout.TREE
        if tree_verify is False:
            return VerifyLayout.ORDINARY_ZERO
        return VerifyLayout.TREE if self.is_tree_mode else VerifyLayout.ORDINARY_CHAIN

    def _resolve_proposal_mode(
        self,
        proposal_mode: ProposalMode | None,
        skipped_drafts: bool,
    ) -> ProposalMode:
        if proposal_mode is not None:
            return proposal_mode
        if skipped_drafts:
            return ProposalMode.SKIP
        return ProposalMode.TREE if self.is_tree_mode else ProposalMode.CHAIN

    def _resolve_kappas(
        self,
        eff_layout: VerifyLayout,
        eff_prop: ProposalMode,
        apply_kappa: bool,
    ) -> tuple[float, float, float, float, float, float, float]:
        if not apply_kappa:
            return 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0

        # Unvisited sibling modes inherit observed live drift from the visited
        # regime so an inactive mode never stays frozen at 1.0 while the active
        # mode absorbs shared runtime overhead (sampler + memory contention).
        def _first_timed(
            pairs: tuple[tuple[bool, float], ...], default: float
        ) -> float:
            for timed, val in pairs:
                if timed:
                    return val
            return default

        chain_or_zero_timed = self._chain_full_timed or self._zero_full_timed
        chain_v_full = _first_timed(
            (
                (self._chain_full_timed, self._kappa_verify_chain),
                (self._zero_full_timed, self._kappa_verify_zero),
                (self._tree_full_timed, self._kappa_verify),
                (self._chain_eager_timed, self._kappa_verify_chain_eager),
                (self._tree_eager_timed, self._kappa_verify_eager),
            ),
            self._kappa_verify_chain,
        )
        chain_c_full = _first_timed(
            (
                (chain_or_zero_timed, self._kappa_ctx_chain),
                (self._tree_full_timed, self._kappa_ctx),
                (self._chain_eager_timed, self._kappa_ctx_chain_eager),
                (self._tree_eager_timed, self._kappa_ctx_eager),
            ),
            self._kappa_ctx_chain,
        )
        chain_v_eager = _first_timed(
            (
                (self._chain_eager_timed, self._kappa_verify_chain_eager),
                (self._tree_eager_timed, self._kappa_verify_eager),
            ),
            chain_v_full,
        )
        chain_c_eager = _first_timed(
            (
                (self._chain_eager_timed, self._kappa_ctx_chain_eager),
                (self._tree_eager_timed, self._kappa_ctx_eager),
            ),
            chain_c_full,
        )
        tree_v_full = _first_timed(
            (
                (self._tree_full_timed, self._kappa_verify),
                (self._chain_full_timed, self._kappa_verify_chain),
                (self._zero_full_timed, self._kappa_verify_zero),
                (self._tree_eager_timed, self._kappa_verify_eager),
                (self._chain_eager_timed, self._kappa_verify_chain_eager),
            ),
            self._kappa_verify,
        )
        tree_c_full = _first_timed(
            (
                (self._tree_full_timed, self._kappa_ctx),
                (chain_or_zero_timed, self._kappa_ctx_chain),
                (self._tree_eager_timed, self._kappa_ctx_eager),
                (self._chain_eager_timed, self._kappa_ctx_chain_eager),
            ),
            self._kappa_ctx,
        )
        tree_v_eager = _first_timed(
            (
                (self._tree_eager_timed, self._kappa_verify_eager),
                (self._chain_eager_timed, self._kappa_verify_chain_eager),
            ),
            tree_v_full,
        )
        tree_c_eager = _first_timed(
            (
                (self._tree_eager_timed, self._kappa_ctx_eager),
                (self._chain_eager_timed, self._kappa_ctx_chain_eager),
            ),
            tree_c_full,
        )
        # Do not let untimed 1-token SKIP (`ORDINARY_ZERO`) inherit an inflated
        # multi-token/eager verify or draft kappa > 1.0 before SKIP is timed.
        zero_v_full = (
            self._kappa_verify_zero if self._zero_full_timed else min(1.0, chain_v_full)
        )
        if self.supports_chain_mode and eff_layout == VerifyLayout.ORDINARY_ZERO:
            kappa_v = zero_v_full
            kappa_c = chain_c_full
            kappa_v_eager = chain_v_eager
            kappa_c_eager = chain_c_eager
        elif self.supports_chain_mode and eff_layout == VerifyLayout.ORDINARY_CHAIN:
            kappa_v = chain_v_full
            kappa_c = chain_c_full
            kappa_v_eager = chain_v_eager
            kappa_c_eager = chain_c_eager
        else:
            kappa_v = tree_v_full
            kappa_c = tree_c_full
            kappa_v_eager = tree_v_eager
            kappa_c_eager = tree_c_eager
        if self.supports_chain_mode and eff_prop == ProposalMode.CHAIN:
            kappa_d = (
                self._kappa_draft_chain
                if (self._chain_draft_timed or not self._tree_draft_timed)
                else self._kappa_draft
            )
        else:
            kappa_d = (
                self._kappa_draft
                if (self._tree_draft_timed or not self._chain_draft_timed)
                else self._kappa_draft_chain
            )
        kappa_d_skip = (
            self._kappa_draft_skip
            if self._skip_draft_timed
            else min(
                1.0,
                self._kappa_draft_chain
                if self._chain_draft_timed
                else (
                    self._kappa_draft
                    if self._tree_draft_timed
                    else self._kappa_draft_skip
                ),
            )
        )
        return (
            kappa_v,
            kappa_c,
            kappa_v_eager,
            kappa_c_eager,
            kappa_d,
            self._kappa_draft_ctx,
            kappa_d_skip,
        )

    def _prepare_tree_survival_with_round(
        self,
        slots: np.ndarray,
        *,
        max_steps: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
        """Read and clean tree survival snapshot with per-slot obs_round and seq."""
        raw_tree, obs_opt, obs_rnd, nd_opt, vs_entry, snap_seq = (
            self._read_stale_tree_snapshot_with_round(slots)
        )
        eff_cap = (
            self.num_speculative_steps
            if max_steps is None
            else min(int(max_steps), self.num_speculative_steps)
        )
        if vs_entry is None:
            slot_valid = np.full(len(slots), eff_cap, dtype=np.int32)
        else:
            slot_valid = np.minimum(vs_entry[slots], eff_cap)
        width = (
            self.num_speculative_steps
            if max_steps is None
            else int(slot_valid.max(initial=0))
        )
        if width <= 0:
            return (
                np.zeros((len(slots), 0), dtype=np.float32),
                obs_opt,
                obs_rnd,
                slot_valid,
                nd_opt,
                snap_seq,
            )
        clean = sanitize_probabilities(raw_tree[:, :width])
        if self._undrafted is not None and nd_opt is not None:
            clean = fill_undrafted(
                clean, nd_opt, self._undrafted.mean(slots)[:, :width]
            )
        valid_cols = np.arange(width)[None, :] < slot_valid[:, None]
        clean = np.where(valid_cols, clean, 0.0)
        surv = (
            clean if self.is_tree_mode else np.cumprod(clean, axis=1, dtype=np.float32)
        )
        return surv, obs_opt, obs_rnd, slot_valid, nd_opt, snap_seq

    def _prepare_tree_survival(
        self,
        slots: np.ndarray,
        *,
        max_steps: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Read and clean the tree survival snapshot for `slots`."""
        surv, obs_opt, _, slot_valid, nd_opt, _ = (
            self._prepare_tree_survival_with_round(slots, max_steps=max_steps)
        )
        return surv, obs_opt, slot_valid, nd_opt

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
        shortened_draft: bool = False,
        context_lens: np.ndarray | None = None,
        draft_context_lens: np.ndarray | None = None,
        tree_verify: bool | None = None,
        verify_layout: VerifyLayout | None = None,
        proposal_mode: ProposalMode | None = None,
        is_full_cudagraph: bool = True,
        defer_proposal_plan: bool = False,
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
                self._kappa_verify_eager,
                self._kappa_verify_chain,
                self._kappa_verify_chain_eager,
                self._kappa_verify_zero,
                self._kappa_ctx,
                self._kappa_ctx_eager,
                self._kappa_ctx_chain,
                self._kappa_ctx_chain_eager,
                self._kappa_draft,
                self._kappa_draft_chain,
                self._kappa_draft_ctx,
                self._kappa_draft_skip,
                self._kappa_commit,
                self._tree_full_timed,
                self._tree_eager_timed,
                self._chain_full_timed,
                self._chain_eager_timed,
                self._zero_full_timed,
                self._tree_draft_timed,
                self._chain_draft_timed,
                self._skip_draft_timed,
            ) = get_tp_group().broadcast_object(
                (
                    self._kappa_verify,
                    self._kappa_verify_eager,
                    self._kappa_verify_chain,
                    self._kappa_verify_chain_eager,
                    self._kappa_verify_zero,
                    self._kappa_ctx,
                    self._kappa_ctx_eager,
                    self._kappa_ctx_chain,
                    self._kappa_ctx_chain_eager,
                    self._kappa_draft,
                    self._kappa_draft_chain,
                    self._kappa_draft_ctx,
                    self._kappa_draft_skip,
                    self._kappa_commit,
                    self._tree_full_timed,
                    self._tree_eager_timed,
                    self._chain_full_timed,
                    self._chain_eager_timed,
                    self._zero_full_timed,
                    self._tree_draft_timed,
                    self._chain_draft_timed,
                    self._skip_draft_timed,
                ),
                src=0,
            )
        if slot is None:
            self._active_live_slot = None
            return

        eff_layout = self._resolve_verify_layout(verify_layout, tree_verify)
        eff_prop_mode = self._resolve_proposal_mode(proposal_mode, skipped_drafts)
        use_ord_zero = not tree_verify if tree_verify is not None else None
        d_ctx = context_lens if draft_context_lens is None else draft_context_lens
        if (surface := self._cost_surface) is not None:
            base_arr, ctx_arr = surface.estimate_verify_components_for_layout(
                num_reqs,
                num_tokens,
                0,
                mean_context_len,
                verify_layout=eff_layout,
                context_lens=context_lens,
                use_cudagraph=is_full_cudagraph,
                use_ordinary_zero=use_ord_zero,
            )
            slot.pred_verify_base_ms = float(base_arr[0])
            slot.pred_verify_ctx_ms = float(ctx_arr[0])
            slot.pred_verify_ms = slot.pred_verify_base_ms + slot.pred_verify_ctx_ms
            if defer_proposal_plan:
                slot.pred_draft_base_ms = 0.0
                slot.pred_draft_ctx_ms = 0.0
                slot.pred_draft_ms = 0.0
            else:
                d_base, d_ctx_ms = surface.estimate_draft_components_for_mode(
                    num_reqs,
                    mean_context_len,
                    proposal_mode=eff_prop_mode,
                    context_lens=d_ctx,
                )
                slot.pred_draft_base_ms = d_base
                slot.pred_draft_ctx_ms = d_ctx_ms
                slot.pred_draft_ms = d_base + d_ctx_ms
        else:
            verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
                num_reqs,
                num_tokens,
                0,
                mean_context_len,
                context_lens=context_lens,
                draft_context_lens=d_ctx,
                apply_kappa=False,
                use_cudagraph=is_full_cudagraph,
                use_ordinary_zero=use_ord_zero,
            )
            slot.pred_verify_ms = float(verify_ms[0])
            slot.pred_verify_base_ms = slot.pred_verify_ms
            slot.pred_verify_ctx_ms = 0.0
            slot.pred_draft_ms = (
                0.0
                if defer_proposal_plan
                else (draft_skip_ms if skipped_drafts else draft_active_ms)
            )
            slot.pred_draft_base_ms = slot.pred_draft_ms
            slot.pred_draft_ctx_ms = 0.0
        slot.commit_num_reqs = 0
        slot.skipped_drafts = skipped_drafts
        slot.shortened_draft = bool(shortened_draft)
        slot.is_full_cudagraph = is_full_cudagraph
        slot.verify_layout = eff_layout
        slot.proposal_mode = eff_prop_mode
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

    def _refresh_early_exit_params(
        self,
        input_batch: "InputBatch",
        *,
        scheduler_skip_drafts: bool,
        av_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
    ) -> None:
        """Refresh persistent `DraftEarlyExit` device stop params when bypassed."""
        assert self._early_exit is not None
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

    def bind_live_proposal_plan(
        self,
        verification_plan: StepVerificationPlan,
        *,
        input_batch: "InputBatch",
        scheduler_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
    ) -> None:
        """Bind a deferred DP=1 proposal plan to early-exit and live timing."""
        early_exit_updated = self._deferred_early_exit_updated
        self._deferred_early_exit_updated = False
        av_skip_drafts = verification_plan.skip_drafts and not scheduler_skip_drafts
        if self._early_exit is not None and not early_exit_updated:
            self._refresh_early_exit_params(
                input_batch,
                scheduler_skip_drafts=scheduler_skip_drafts,
                av_skip_drafts=av_skip_drafts,
                num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            )

        slot = self._active_live_slot
        if slot is None:
            return
        eff_prop_mode = verification_plan.proposal_mode
        full_mode_steps = (
            self.chain_num_drafts
            if (eff_prop_mode == ProposalMode.CHAIN and self.supports_chain_mode)
            else self.num_speculative_steps
        )
        shortened_draft = (
            eff_prop_mode != ProposalMode.SKIP
            and 0 <= int(num_spec_tokens_to_schedule) < full_mode_steps
        )
        slot.proposal_mode = eff_prop_mode
        slot.skipped_drafts = verification_plan.skip_drafts
        slot.shortened_draft = shortened_draft
        if (surface := self._cost_surface) is not None:
            num_non_draft = _non_draft_scheduled_tokens(input_batch)
            draft_ctx_lens = input_batch.num_computed_tokens_np + num_non_draft
            d_base, d_ctx_ms = surface.estimate_draft_components_for_mode(
                input_batch.num_reqs,
                0.0,
                proposal_mode=eff_prop_mode,
                context_lens=draft_ctx_lens,
            )
            slot.pred_draft_base_ms = d_base
            slot.pred_draft_ctx_ms = d_ctx_ms
            slot.pred_draft_ms = d_base + d_ctx_ms
        elif self.cost_tables is not None:
            draft_cost_ms = self.cost_tables[0]
            req_idx = min(input_batch.num_reqs, len(draft_cost_ms) - 1)
            slot.pred_draft_ms = (
                0.0 if verification_plan.skip_drafts else float(draft_cost_ms[req_idx])
            )
            slot.pred_draft_base_ms = slot.pred_draft_ms
            slot.pred_draft_ctx_ms = 0.0

    def _estimate_step_costs(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float = 0.0,
        *,
        context_lens: np.ndarray | None = None,
        draft_num_reqs: int | None = None,
        draft_context_lens: np.ndarray | None = None,
        apply_kappa: bool = True,
        use_cudagraph: bool = True,
        use_ordinary_zero: bool | None = None,
        verify_layout: VerifyLayout | None = None,
        proposal_mode: ProposalMode | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Return (verify_ms[0..max_draft_budget], draft_active_ms, draft_skip_ms)."""
        eff_layout = self._resolve_verify_layout(verify_layout, None)
        eff_prop = self._resolve_proposal_mode(proposal_mode, False)
        (
            kappa_v,
            kappa_c,
            kappa_v_eager,
            kappa_c_eager,
            kappa_d,
            kappa_dc,
            kappa_skip,
        ) = self._resolve_kappas(eff_layout, eff_prop, apply_kappa)
        d_reqs = num_reqs if draft_num_reqs is None else draft_num_reqs
        d_ctx = context_lens if draft_context_lens is None else draft_context_lens
        if (surface := self._cost_surface) is not None:
            verify_ms = surface.estimate_verify_ms_for_layout(
                num_reqs,
                num_non_draft_tokens,
                max_draft_budget,
                mean_context_len,
                verify_layout=eff_layout,
                kappa_verify=kappa_v,
                kappa_ctx=kappa_c,
                kappa_verify_eager=kappa_v_eager,
                kappa_ctx_eager=kappa_c_eager,
                context_lens=context_lens,
                use_cudagraph=use_cudagraph,
                use_ordinary_zero=use_ordinary_zero,
            )
            if (
                self.supports_chain_mode
                and use_ordinary_zero is not False
                and eff_layout != VerifyLayout.ORDINARY_ZERO
                and len(verify_ms) > 0
            ):
                k_z_v, k_z_c, k_z_ve, k_z_ce, _, _, _ = self._resolve_kappas(
                    VerifyLayout.ORDINARY_ZERO, eff_prop, apply_kappa
                )
                v0 = surface.estimate_verify_ms_for_layout(
                    num_reqs,
                    num_non_draft_tokens,
                    0,
                    mean_context_len,
                    verify_layout=VerifyLayout.ORDINARY_ZERO,
                    kappa_verify=k_z_v,
                    kappa_ctx=k_z_c,
                    kappa_verify_eager=k_z_ve,
                    kappa_ctx_eager=k_z_ce,
                    context_lens=context_lens,
                    use_cudagraph=use_cudagraph,
                    use_ordinary_zero=True,
                )
                verify_ms = verify_ms.copy()
                verify_ms[0] = float(v0[0])
            draft_active = surface.estimate_draft_ms_for_mode(
                d_reqs,
                mean_context_len,
                proposal_mode=eff_prop,
                kappa_draft=kappa_d,
                kappa_draft_ctx=kappa_dc,
                context_lens=d_ctx,
            )
            draft_skip = surface.estimate_draft_ms_for_mode(
                d_reqs,
                mean_context_len,
                proposal_mode=ProposalMode.SKIP,
                kappa_draft=kappa_skip,
                context_lens=d_ctx,
            )
            return verify_ms, draft_active, draft_skip
        assert self.cost_tables is not None
        draft_cost_ms, verify_cost_ms = self.cost_tables
        req_idx = min(d_reqs, len(draft_cost_ms) - 1)
        verify_ms = (
            verify_cost_ms[
                num_non_draft_tokens : num_non_draft_tokens + max_draft_budget + 1
            ]
            * kappa_v
        )
        return verify_ms, float(draft_cost_ms[req_idx]) * kappa_d, 0.0

    def _slot_temp_banks(self, slots: np.ndarray) -> np.ndarray | None:
        """Return bool mask (`True` = stochastic `T > 0`, `False` = greedy `T == 0`)."""
        if self._temperature_np is None or len(slots) == 0:
            return None
        return self._temperature_np[slots] > 0.0

    def _mode_ema_for_bank(
        self, mode: ProposalMode, *, stoch: bool
    ) -> np.ndarray | None:
        if mode == ProposalMode.CHAIN and self.supports_chain_mode:
            return (
                self._chain_mean_survival_ema_stoch
                if stoch
                else self._chain_mean_survival_ema
            )
        return self._mean_survival_ema_stoch if stoch else self._mean_survival_ema

    def _record_skip_pairing_fence(self) -> None:
        """Mark a non-draft/idle gap at the current `_draft_step_seq`."""
        cur = self._draft_step_seq
        self._paired_last_pair_round = max(self._paired_last_pair_round, cur)
        if cur >= 0:
            self._skip_fence_rounds.add(cur)
            if len(self._skip_fence_rounds) > 16:
                min_keep = cur - 16
                self._skip_fence_rounds = {
                    r for r in self._skip_fence_rounds if r >= min_keep
                }

    def _is_adjacent_without_skip(
        self,
        src_rnd: np.ndarray,
        dst_rnd: np.ndarray,
        slots: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return rows within 1 draft step with no SKIP gap or unrefitted probe."""
        adj = (src_rnd >= 0) & (dst_rnd >= 0) & (np.abs(src_rnd - dst_rnd) <= 1)
        if self._skip_fence_rounds and bool(np.any(adj)):
            diff_step = src_rnd != dst_rnd
            pair_min = np.minimum(src_rnd, dst_rnd)
            fenced = np.isin(pair_min, list(self._skip_fence_rounds))
            adj = adj & ~(diff_step & fenced)
        if any(self._unrefitted_probe_rounds_by_bank) and bool(np.any(adj)):
            stoch_mask = self._slot_temp_banks(slots) if slots is not None else None
            if stoch_mask is None:
                all_unrefit = list(
                    self._unrefitted_probe_rounds_by_bank[0]
                    | self._unrefitted_probe_rounds_by_bank[1]
                )
                adj = (
                    adj
                    & ~np.isin(src_rnd, all_unrefit)
                    & ~np.isin(dst_rnd, all_unrefit)
                )
            else:
                for bank, sel_b in ((0, ~stoch_mask), (1, stoch_mask)):
                    rounds_b = self._unrefitted_probe_rounds_by_bank[bank]
                    if rounds_b and bool(np.any(adj & sel_b)):
                        ulist = list(rounds_b)
                        bad_b = sel_b & (
                            np.isin(src_rnd, ulist) | np.isin(dst_rnd, ulist)
                        )
                        adj = adj & ~bad_b
        return adj

    def _transfer_dispersion_per_bank(
        self,
        src: np.ndarray,
        cur: np.ndarray,
        replace_mask: np.ndarray,
        slots: np.ndarray,
    ) -> np.ndarray:
        """Per-bank mean-preserving dispersion restricted to replaceable rows."""
        if not bool(np.any(replace_mask)):
            return cur
        stoch_mask = self._slot_temp_banks(slots)
        if stoch_mask is None:
            bank_masks: tuple[np.ndarray, ...] = (replace_mask,)
        else:
            bank_masks = (replace_mask & ~stoch_mask, replace_mask & stoch_mask)
        out: np.ndarray | None = None
        for sel in bank_masks:
            if int(np.count_nonzero(sel)) <= 1:
                continue
            if out is None:
                out = cur.copy()
            out[sel] = self._transfer_dispersion_mean_preserving(src[sel], cur[sel])
        return cur if out is None else out

    def _uncalibrated_cf_mask(self, slots: np.ndarray) -> np.ndarray:
        """Return bool mask of `slots` whose temperature bank lacks paired stats."""
        has_b0 = self._paired_d0_cnt[0] > 0.0 and self._paired_beta_num[0] is not None
        has_b1 = self._paired_d0_cnt[1] > 0.0 and self._paired_beta_num[1] is not None
        stoch_mask = self._slot_temp_banks(slots)
        if stoch_mask is None:
            return np.full(len(slots), not has_b0, dtype=np.bool_)
        return np.where(stoch_mask, not has_b1, not has_b0)

    def _is_obs_fresh(self, obs_mask: np.ndarray, obs_round: np.ndarray) -> np.ndarray:
        """Mask out slot snapshots older than the active-draft freshness window."""
        max_age = max(4, len(self._stale_confidences) + 1)
        cur_round = (
            self._draft_step_seq
            if self._draft_step_seq > 0
            else max(
                self._mode_policy_state.serving_round,
                self._slot_ledger.last_completed_round,
            )
        )
        age = cur_round - obs_round
        return obs_mask & ((obs_round < 0) | ((age >= 0) & (age <= max_age)))

    def _update_paired_counterfactual_stats(
        self,
        slots: np.ndarray,
        tree_raw: np.ndarray,
        tree_fresh: np.ndarray,
        tree_round: np.ndarray,
        tree_seq: int,
        chain_raw: np.ndarray,
        chain_fresh: np.ndarray,
        chain_round: np.ndarray,
        chain_seq: int,
        *,
        tree_valid_steps: np.ndarray | None = None,
    ) -> None:
        """Update per-bank `(d0, beta)` from overlapping fresh `(TREE, CHAIN)` rows."""
        if (
            not self.supports_chain_mode
            or len(slots) == 0
            or (tree_seq == 0 and chain_seq == 0)
            or (tree_seq, chain_seq) == self._paired_last_seqs
        ):
            return
        # Pair only disjoint back-to-back steps across a probe or mode switch so
        # no probe snapshot (e.g. C11 in T10 -> C11 -> T12) is ever reused.
        pair_min = np.minimum(tree_round, chain_round)
        pair_max = np.maximum(tree_round, chain_round)
        both = (
            tree_fresh
            & chain_fresh
            & (tree_round >= 0)
            & (chain_round >= 0)
            & (np.abs(tree_round - chain_round) <= 1)
            & (pair_min > self._paired_last_pair_round)
        )
        stoch_mask = self._slot_temp_banks(slots)
        if any(self._unrefitted_probe_rounds_by_bank) and bool(np.any(both)):
            if stoch_mask is None:
                rounds_0 = self._unrefitted_probe_rounds_by_bank[0]
                if rounds_0:
                    ulist = list(rounds_0)
                    both = (
                        both
                        & ~np.isin(tree_round, ulist)
                        & ~np.isin(chain_round, ulist)
                    )
            else:
                for bank, sel_b in ((0, ~stoch_mask), (1, stoch_mask)):
                    rounds_b = self._unrefitted_probe_rounds_by_bank[bank]
                    if rounds_b and bool(np.any(both & sel_b)):
                        ulist = list(rounds_b)
                        bad_b = sel_b & (
                            np.isin(tree_round, ulist) | np.isin(chain_round, ulist)
                        )
                        both = both & ~bad_b
        if not np.any(both):
            return
        self._paired_last_seqs = (tree_seq, chain_seq)
        self._paired_last_pair_round = int(pair_max[both].max())
        full_k_t = self.num_speculative_steps
        k_t_in = min(tree_raw.shape[1], full_k_t)
        k_c = chain_raw.shape[1]
        if full_k_t <= 0 or k_t_in <= 0 or k_c <= 0:
            return
        slot_valid = (
            np.minimum(tree_valid_steps[slots], k_t_in)
            if tree_valid_steps is not None
            else np.full(len(slots), k_t_in, dtype=np.int32)
        )
        col_idx = np.arange(full_k_t)[None, :]
        for bank in (0, 1):
            if stoch_mask is None:
                if bank == 1:
                    continue
                sel = both
            else:
                sel = both & (stoch_mask if bank == 1 else ~stoch_mask)
            n = int(np.count_nonzero(sel))
            if n <= 0:
                continue
            t_rows = np.zeros((n, full_k_t), dtype=np.float64)
            t_rows[:, :k_t_in] = tree_raw[sel, :k_t_in]
            c_rows = chain_raw[sel].astype(np.float64, copy=False)
            valid_t = col_idx < slot_valid[sel, None]
            has_col0 = valid_t[:, 0]
            n0 = int(np.count_nonzero(has_col0))
            if n0 > 0:
                decay0 = math.exp(-float(n0) / _SURVIVAL_EMA_HALF_SAMPLES)
                t0 = np.clip(t_rows[has_col0, 0], _CF_PROB_EPS, 1.0 - _CF_PROB_EPS)
                c0 = np.clip(c_rows[has_col0, 0], _CF_PROB_EPS, 1.0 - _CF_PROB_EPS)
                d0_rows = np.log(c0 / (1.0 - c0)) - np.log(t0 / (1.0 - t0))
                self._paired_d0_sum[bank] = self._paired_d0_sum[bank] * decay0 + float(
                    d0_rows.sum()
                )
                self._paired_d0_cnt[bank] = self._paired_d0_cnt[bank] * decay0 + float(
                    n0
                )

            num_add = np.zeros(full_k_t, dtype=np.float64)
            den_add = np.zeros(full_k_t, dtype=np.float64)
            col_counts = np.zeros(full_k_t, dtype=np.float64)
            overlap_w = min(k_c, full_k_t)
            if overlap_w > 1:
                t_ov = t_rows[:, 1:overlap_w]
                c_ov = c_rows[:, 1:overlap_w]
                valid_ov = valid_t[:, 1:overlap_w] & (t_ov > 0.0) & (c_ov > 0.0)
                h_t = -np.log(np.clip(t_ov, _CF_HAZARD_EPS, 1.0 - _CF_HAZARD_EPS))
                h_c = -np.log(np.clip(c_ov, _CF_HAZARD_EPS, 1.0 - _CF_HAZARD_EPS))
                num_add[1:overlap_w] = np.where(valid_ov, h_t, 0.0).sum(axis=0)
                den_add[1:overlap_w] = np.where(valid_ov, h_c, 0.0).sum(axis=0)
                col_counts[1:overlap_w] = valid_ov.sum(axis=0).astype(np.float64)
            if full_k_t > overlap_w:
                pos_root = (t_rows[:, 0] > 0.0) & (c_rows[:, 0] > 0.0)
                t0_safe = np.maximum(t_rows[:, 0], _CF_PROB_EPS)
                valid_tail = valid_t[:, overlap_w:] & pos_root[:, None]
                qt_tail = np.clip(t_rows[:, overlap_w:] / t0_safe[:, None], 0.0, 1.0)
                num_add[overlap_w:] = np.where(valid_tail, qt_tail, 0.0).sum(axis=0)
                den_add[overlap_w:] = valid_tail.sum(axis=0).astype(np.float64)
                col_counts[overlap_w:] = valid_tail.sum(axis=0).astype(np.float64)
            col_decay = np.exp(-col_counts / _SURVIVAL_EMA_HALF_SAMPLES)
            prev_num = self._paired_beta_num[bank]
            prev_den = self._paired_beta_den[bank]
            prev_cnt = self._paired_beta_cnt[bank]
            if (
                prev_num is None
                or prev_den is None
                or prev_cnt is None
                or len(prev_num) != full_k_t
            ):
                self._paired_beta_num[bank] = num_add
                self._paired_beta_den[bank] = den_add
                self._paired_beta_cnt[bank] = col_counts
            else:
                self._paired_beta_num[bank] = prev_num * col_decay + num_add
                self._paired_beta_den[bank] = prev_den * col_decay + den_add
                self._paired_beta_cnt[bank] = prev_cnt * col_decay + col_counts

    def _estimate_paired_counterfactual(
        self,
        slots: np.ndarray,
        obs_surv: np.ndarray,
        target_width: int,
        *,
        to_tree: bool,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Apply strictly bank-isolated paired counterfactual transfer.

        Returns `(cf_matrix, applied_mask)` where `applied_mask[i]` is True iff
        row `i`'s own temperature bank has paired `(d0, log_gamma/r)` stats.
        """
        has_b0 = self._paired_d0_cnt[0] > 0.0 and self._paired_beta_num[0] is not None
        has_b1 = self._paired_d0_cnt[1] > 0.0 and self._paired_beta_num[1] is not None
        if not has_b0 and not has_b1:
            return None

        ov_w = max(1, int(self.chain_num_drafts))

        def _bank_params(bank: int) -> tuple[float, np.ndarray]:
            num = self._paired_beta_num[bank]
            den = self._paired_beta_den[bank]
            cnt = self._paired_beta_cnt[bank]
            assert num is not None and den is not None and cnt is not None
            d0 = self._paired_d0_sum[bank] / (self._paired_d0_cnt[bank] + _CF_D0_PRIOR)
            beta = np.zeros_like(num)
            ov_end = min(ov_w, len(beta))
            if ov_end > 1:
                ratio = np.clip(
                    (num[1:ov_end] + _CF_HAZARD_PRIOR)
                    / (den[1:ov_end] + _CF_HAZARD_PRIOR),
                    0.25,
                    4.0,
                )
                shrink = cnt[1:ov_end] / (cnt[1:ov_end] + 1.0)
                beta[1:ov_end] = np.clip(
                    -np.log(ratio) * shrink,
                    -_CF_LOG_GAMMA_CLAMP,
                    _CF_LOG_GAMMA_CLAMP,
                )
            if len(beta) > ov_end:
                raw_r = np.where(
                    den[ov_end:] > 0.0,
                    num[ov_end:] / (den[ov_end:] + _CF_HAZARD_PRIOR),
                    0.0,
                )
                shrink_t = cnt[ov_end:] / (cnt[ov_end:] + 1.0)
                beta[ov_end:] = np.clip(raw_r * shrink_t, 0.0, 1.0)
            return d0, beta

        stoch_mask = self._slot_temp_banks(slots)
        if stoch_mask is None or not bool(np.any(stoch_mask)):
            if not has_b0:
                return None
            d0, beta = _bank_params(0)
            cf = estimate_counterfactual_survival(
                obs_surv,
                target_width,
                to_tree=to_tree,
                d0=d0,
                beta=beta,
                overlap_width=ov_w,
            )
            return cf, np.ones(len(slots), dtype=np.bool_)
        if bool(np.all(stoch_mask)):
            if not has_b1:
                return None
            d0, beta = _bank_params(1)
            cf = estimate_counterfactual_survival(
                obs_surv,
                target_width,
                to_tree=to_tree,
                d0=d0,
                beta=beta,
                overlap_width=ov_w,
            )
            return cf, np.ones(len(slots), dtype=np.bool_)
        out = np.zeros((len(slots), target_width), dtype=np.float32)
        applied = np.zeros(len(slots), dtype=np.bool_)
        for bank, has_b, sel in (
            (0, has_b0, ~stoch_mask),
            (1, has_b1, stoch_mask),
        ):
            if not has_b or not bool(np.any(sel)):
                continue
            d0, beta = _bank_params(bank)
            out[sel] = estimate_counterfactual_survival(
                obs_surv[sel],
                target_width,
                to_tree=to_tree,
                d0=d0,
                beta=beta,
                overlap_width=ov_w,
            )
            applied[sel] = True
        if not bool(np.any(applied)):
            return None
        return out, applied

    def _fill_and_blend_bank_aware(
        self,
        raw: np.ndarray,
        eff_obs: np.ndarray,
        slots: np.ndarray,
        mode: ProposalMode,
        cold_prior: np.ndarray,
        *,
        valid_cols: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        """Fill unobserved rows and blend B=1 using temperature-bank EMAs."""
        stoch_mask = self._slot_temp_banks(slots)
        is_mixed = (
            stoch_mask is not None
            and bool(np.any(stoch_mask))
            and not bool(np.all(stoch_mask))
        )
        if not is_mixed:
            is_stoch = stoch_mask is not None and bool(stoch_mask[0])
            ema = self._mode_ema_for_bank(mode, stoch=is_stoch)
            surv, num_obs = fill_unobserved_survival(
                raw, eff_obs, ema, cold_prior, valid_cols=valid_cols, monotone=True
            )
            if valid_cols is not None:
                surv = np.where(valid_cols, surv, 0.0)
            if len(slots) == 1 and ema is not None:
                ema_mono = np.minimum.accumulate(ema[: surv.shape[1]])
                blended = (
                    _B1_EMA_BLEND_WEIGHT * surv
                    + (1.0 - _B1_EMA_BLEND_WEIGHT) * ema_mono[None, :]
                )
                surv = (
                    np.where(valid_cols, blended, 0.0)
                    if valid_cols is not None
                    else blended
                ).astype(np.float32)
            return surv, num_obs
        assert stoch_mask is not None
        out = np.empty_like(raw, dtype=np.float32)
        total_obs = 0
        for is_stoch, sel in ((False, ~stoch_mask), (True, stoch_mask)):
            ema = self._mode_ema_for_bank(mode, stoch=is_stoch)
            vc_sub = valid_cols[sel] if valid_cols is not None else None
            sub_surv, sub_obs = fill_unobserved_survival(
                raw[sel],
                eff_obs[sel],
                ema,
                cold_prior,
                valid_cols=vc_sub,
                monotone=True,
            )
            if vc_sub is not None:
                sub_surv = np.where(vc_sub, sub_surv, 0.0)
            out[sel] = sub_surv
            total_obs += sub_obs
        return out, total_obs

    def _is_mode_snapshot_stale(self, mode: ProposalMode) -> bool:
        """Return whether `mode` has not drafted within `_MAX_MODE_OBS_AGE`."""
        if not self.supports_chain_mode or self._draft_step_seq <= 0:
            return False
        last_rnd = (
            self._last_chain_draft_round
            if mode == ProposalMode.CHAIN
            else self._last_tree_draft_round
        )
        return (self._draft_step_seq - last_rnd) > _MAX_MODE_OBS_AGE

    def _fold_mode_bank_ema(
        self,
        *,
        is_chain: bool,
        slots: np.ndarray,
        survival: np.ndarray,
        valid_obs: np.ndarray,
        snap_seq: int,
        cold_prior: np.ndarray,
    ) -> None:
        """Fold fresh observed survival rows into per-bank mode EMA(s)."""
        stoch_mask = self._slot_temp_banks(slots)
        if stoch_mask is None or not bool(np.any(stoch_mask)):
            banks: tuple[tuple[bool, np.ndarray | None], ...] = ((False, None),)
        elif bool(np.all(stoch_mask)):
            banks = ((True, None),)
        else:
            banks = ((False, ~stoch_mask), (True, stoch_mask))
        for is_stoch, sel in banks:
            sub_surv = survival if sel is None else survival[sel]
            sub_obs = valid_obs if sel is None else valid_obs[sel]
            if not sub_obs.any():
                continue
            if is_chain:
                if is_stoch:
                    ema, cnt, seq = (
                        self._chain_mean_survival_ema_stoch,
                        self._chain_mean_survival_ema_stoch_count,
                        self._chain_mean_survival_ema_stoch_seq,
                    )
                else:
                    ema, cnt, seq = (
                        self._chain_mean_survival_ema,
                        self._chain_mean_survival_ema_count,
                        self._chain_mean_survival_ema_seq,
                    )
            elif is_stoch:
                ema, cnt, seq = (
                    self._mean_survival_ema_stoch,
                    self._mean_survival_ema_stoch_count,
                    self._mean_survival_ema_stoch_seq,
                )
            else:
                ema, cnt, seq = (
                    self._mean_survival_ema,
                    self._mean_survival_ema_count,
                    self._mean_survival_ema_seq,
                )
            if snap_seq <= seq:
                continue
            new_ema, new_cnt, new_seq = self._fold_survival_ema(
                sub_surv, sub_obs, ema, cnt, seq, snap_seq, cold_prior
            )
            if is_chain:
                if is_stoch:
                    self._chain_mean_survival_ema_stoch = new_ema
                    self._chain_mean_survival_ema_stoch_count = new_cnt
                    self._chain_mean_survival_ema_stoch_seq = new_seq
                else:
                    self._chain_mean_survival_ema = new_ema
                    self._chain_mean_survival_ema_count = new_cnt
                    self._chain_mean_survival_ema_seq = new_seq
            elif is_stoch:
                self._mean_survival_ema_stoch = new_ema
                self._mean_survival_ema_stoch_count = new_cnt
                self._mean_survival_ema_stoch_seq = new_seq
            else:
                self._mean_survival_ema = new_ema
                self._mean_survival_ema_count = new_cnt
                self._mean_survival_ema_seq = new_seq

    def _get_mode_survival_matrix(
        self,
        slots: np.ndarray,
        mode: ProposalMode,
        width: int,
        *,
        mode_stale: bool = False,
        require_fresh: bool = False,
        chain_snapshot: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None,
        tree_snapshot: (
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                int,
            ]
            | None
        ) = None,
    ) -> tuple[np.ndarray, int]:
        """Return `(survival[B, width], num_observed_slots)` matching
        admission's masking, unobserved imputation, and B=1 EMA blending,
        folding any newly completed async D2H snapshot into the mode EMA."""
        if width <= 0 or len(slots) == 0:
            return np.zeros((len(slots), max(0, width)), dtype=np.float32), 0
        if mode == ProposalMode.CHAIN and self.supports_chain_mode:
            raw_src, obs_mask, obs_round, snap_seq = (
                chain_snapshot
                if chain_snapshot is not None
                else self._read_stale_chain_snapshot_with_round(slots, width)
            )
            raw = sanitize_probabilities(raw_src)
            c_cold = (
                self._chain_cold_prior
                if self._chain_cold_prior is not None
                else _COLD_PRIOR_BASE ** np.arange(1, width + 1, dtype=np.float32)
            )
            eff_obs = (
                np.zeros(len(slots), dtype=np.bool_)
                if mode_stale
                else (
                    self._is_obs_fresh(obs_mask, obs_round)
                    if require_fresh
                    else obs_mask
                )
            )
            if not mode_stale and width == self.chain_num_drafts and eff_obs.any():
                self._fold_mode_bank_ema(
                    is_chain=True,
                    slots=slots,
                    survival=raw,
                    valid_obs=np.broadcast_to(eff_obs[:, None], raw.shape),
                    snap_seq=snap_seq,
                    cold_prior=c_cold,
                )
            return self._fill_and_blend_bank_aware(
                raw, eff_obs, slots, ProposalMode.CHAIN, c_cold
            )

        raw_tree, obs_opt, obs_round, nd_opt, vs_entry, snap_seq = (
            tree_snapshot
            if tree_snapshot is not None
            else self._read_stale_tree_snapshot_with_round(slots)
        )
        eff_cap = min(int(width), self.num_speculative_steps)
        if vs_entry is None:
            slot_valid = np.full(len(slots), eff_cap, dtype=np.int32)
        else:
            slot_valid = np.minimum(vs_entry[slots], eff_cap)
        eff_w = int(slot_valid.max(initial=0))
        eff_obs = (
            np.zeros(len(slots), dtype=np.bool_)
            if mode_stale
            else (self._is_obs_fresh(obs_opt, obs_round) if require_fresh else obs_opt)
        )
        if eff_w <= 0:
            return np.zeros((len(slots), width), dtype=np.float32), int(
                np.count_nonzero(eff_obs)
            )
        clean = sanitize_probabilities(raw_tree[:, :eff_w])
        if self._undrafted is not None and nd_opt is not None:
            clean = fill_undrafted(
                clean, nd_opt, self._undrafted.mean(slots)[:, :eff_w]
            )
        valid_cols = np.arange(eff_w)[None, :] < slot_valid[:, None]
        clean = np.where(valid_cols, clean, 0.0)
        surv = (
            clean if self.is_tree_mode else np.cumprod(clean, axis=1, dtype=np.float32)
        )
        if not mode_stale and eff_w == self.num_speculative_steps and eff_obs.any():
            self._fold_mode_bank_ema(
                is_chain=False,
                slots=slots,
                survival=surv,
                valid_obs=valid_cols & eff_obs[:, None],
                snap_seq=snap_seq,
                cold_prior=self._cold_prior_val(),
            )
        surv, num_obs = self._fill_and_blend_bank_aware(
            surv,
            eff_obs,
            slots,
            ProposalMode.TREE,
            self._cold_prior_val(),
            valid_cols=valid_cols,
        )
        if eff_w < width:
            padded = np.zeros((len(slots), width), dtype=np.float32)
            padded[:, :eff_w] = surv
            surv = padded
        return surv, num_obs

    def on_dp_idle_round_completed(
        self,
        agreed_mode: ProposalMode,
        serving_round: int,
    ) -> None:
        """Advance slot-ledger round on an idle dummy DP rank without stamping slots."""
        self._slot_ledger.publish(
            np.empty(0, dtype=np.intp),
            int(serving_round),
            agreed_mode,
            np.empty(0, dtype=np.int32),
        )
        if self.supports_chain_mode:
            self._probe_awaiting_refit_banks = [None, None]
            self._record_skip_pairing_fence()

    def make_idle_dp_forecast(self) -> DPModeForecast:
        """Neutral forecast packet emitted by an idle dummy DP rank."""
        return DPModeForecast.neutral(legal_mode_mask=self.engine_legal_mode_mask)

    def resolve_verify_layout_and_query_cap(
        self,
        max_query_len: int | None,
        *,
        num_bonus: int,
        chain_num_drafts: int,
    ) -> tuple[bool, int | None] | None:
        """Resolve `(use_tree_verify, capped_max_query_len)` from pending layout."""
        pending_layout = self.pending_verify_layout
        if pending_layout is None:
            return None
        use_tree_verify = pending_layout == VerifyLayout.TREE
        if max_query_len is not None:
            if pending_layout == VerifyLayout.ORDINARY_ZERO:
                max_query_len = min(max_query_len, num_bonus)
            elif pending_layout == VerifyLayout.ORDINARY_CHAIN and chain_num_drafts > 0:
                max_query_len = min(max_query_len, num_bonus + chain_num_drafts)
        return use_tree_verify, max_query_len

    def _resolve_forecast_legal_mask(
        self,
        num_reqs: int,
        num_non_draft_tokens: np.ndarray,
        ctx_lens_np: np.ndarray,
        prefill_lens_np: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, int]:
        """Compute `(legal_mask, draft_ctx_lens, sampling_mask, num_sampling_reqs)`."""
        legal_mask = self.engine_legal_mode_mask
        draft_ctx_lens = (
            ctx_lens_np + num_non_draft_tokens
            if num_reqs > 0
            else np.empty(0, dtype=np.int64)
        )
        sampling_mask = (
            draft_ctx_lens >= prefill_lens_np
            if num_reqs > 0
            else np.empty(0, dtype=bool)
        )
        # Disallow TREE proposals when the next step cannot execute tree
        # verification on decode-only tree backends with continuing chunked
        # prefills. Apply BEFORE early neutral returns so DP mask intersection
        # stays non-empty across heterogeneous ranks.
        tree_disallowed = (
            num_reqs > 0
            and not self.supports_mixed_prefill_tree_verify
            and bool(np.any(~sampling_mask))
        )
        if tree_disallowed:
            legal_mask &= ~MODE_BIT_TREE
            if self.supports_chain_mode:
                legal_mask |= MODE_BIT_CHAIN
            elif legal_mask == 0 and self.supports_skip_drafts:
                legal_mask |= MODE_BIT_SKIP
        return (
            legal_mask,
            draft_ctx_lens,
            sampling_mask,
            int(np.count_nonzero(sampling_mask)),
        )

    def _make_prefill_only_forecast(
        self,
        num_reqs: int,
        draft_ctx_lens: np.ndarray,
        legal_mask: int,
    ) -> tuple[int, ...]:
        """Forecast packet for a continuing prefill-only rank (`Y=0`, real draft W)."""
        if (surface := self._cost_surface) is not None:
            _, _, _, _, k_d_tree, k_dc, k_skip = self._resolve_kappas(
                VerifyLayout.TREE, ProposalMode.TREE, True
            )
            _, _, _, _, k_d_chain, _, _ = self._resolve_kappas(
                VerifyLayout.ORDINARY_CHAIN, ProposalMode.CHAIN, True
            )
            d_tree = surface.estimate_draft_ms_for_mode(
                num_reqs,
                0.0,
                proposal_mode=ProposalMode.TREE,
                kappa_draft=k_d_tree,
                kappa_draft_ctx=k_dc,
                context_lens=draft_ctx_lens,
            )
            d_skip = surface.estimate_draft_ms_for_mode(
                num_reqs,
                0.0,
                proposal_mode=ProposalMode.SKIP,
                kappa_draft=k_skip,
                context_lens=draft_ctx_lens,
            )
            d_chain = (
                surface.estimate_draft_ms_for_mode(
                    num_reqs,
                    0.0,
                    proposal_mode=ProposalMode.CHAIN,
                    kappa_draft=k_d_chain,
                    kappa_draft_ctx=k_dc,
                    context_lens=draft_ctx_lens,
                )
                if (legal_mask & MODE_BIT_CHAIN)
                else d_skip
            )
        else:
            _, d_tree, d_skip = self._estimate_step_costs(
                num_reqs,
                num_reqs,
                0,
                context_lens=draft_ctx_lens,
                draft_num_reqs=num_reqs,
                draft_context_lens=draft_ctx_lens,
                verify_layout=VerifyLayout.ORDINARY_ZERO,
                proposal_mode=ProposalMode.TREE,
            )
            if legal_mask & MODE_BIT_CHAIN:
                _, d_chain, _ = self._estimate_step_costs(
                    num_reqs,
                    num_reqs,
                    0,
                    context_lens=draft_ctx_lens,
                    draft_num_reqs=num_reqs,
                    draft_context_lens=draft_ctx_lens,
                    verify_layout=VerifyLayout.ORDINARY_CHAIN,
                    proposal_mode=ProposalMode.CHAIN,
                )
            else:
                d_chain = d_skip
        return DPModeForecast.neutral(
            legal_mode_mask=legal_mask,
            w_skip_ms=max(d_skip, _RATE_EPS),
            w_chain_ms=max(d_chain, _RATE_EPS),
            w_tree_ms=max(d_tree, _RATE_EPS),
        ).to_int32_tuple()

    def _build_forecast_context(
        self,
        *,
        num_reqs: int,
        slots: np.ndarray,
        num_non_draft_tokens: np.ndarray,
        ctx_lens_np: np.ndarray,
        prefill_lens_np: np.ndarray,
        draft_ctx_lens: np.ndarray,
        sampling_mask: np.ndarray,
        num_sampling_reqs: int,
        num_spec_tokens_to_schedule: int,
    ) -> _StepForecastContext:
        """Build next-step verify geometry and SKIP baseline latency."""
        samp_slots = slots[sampling_mask]
        next_ctx_lens = ctx_lens_np[sampling_mask] + np.maximum(
            0, num_non_draft_tokens[sampling_mask] - 1
        )
        rem_prefill = np.maximum(0, prefill_lens_np - draft_ctx_lens)
        next_mixed_non_decode = bool(
            np.any((rem_prefill > 1) | ((rem_prefill == 1) & (draft_ctx_lens == 0)))
        )
        max_batched = self.req_states.max_num_batched_tokens
        if next_mixed_non_decode:
            verify_num_reqs = num_reqs
            base_sampling_toks = num_sampling_reqs * self.num_bonus_tokens
            next_prefill_toks = min(
                int(rem_prefill.sum()), max(0, max_batched - base_sampling_toks)
            )
            verify_non_draft = base_sampling_toks + next_prefill_toks
            verify_ctx_lens = draft_ctx_lens
            verify_use_cg = False
        else:
            verify_num_reqs = num_sampling_reqs
            verify_non_draft = num_sampling_reqs * self.num_bonus_tokens
            verify_ctx_lens = next_ctx_lens
            verify_use_cg = True
        token_budget_cap = max(0, max_batched - verify_non_draft)
        v_zero_arr, _, d_skip_ms = self._estimate_step_costs(
            verify_num_reqs,
            verify_non_draft,
            0,
            context_lens=verify_ctx_lens,
            draft_num_reqs=num_reqs,
            draft_context_lens=draft_ctx_lens,
            use_cudagraph=verify_use_cg,
            use_ordinary_zero=True,
            verify_layout=VerifyLayout.ORDINARY_ZERO,
            proposal_mode=ProposalMode.SKIP,
        )
        v_zero_ms = float(v_zero_arr[0])
        if verify_use_cg or self._dp_size > 1:
            # Keep full rank latency on DP > 1 so group_w = max_r W_r still
            # reflects a mixed-prefill straggler rank.
            v_dec_zero_ms = v_zero_ms
        else:
            # On DP=1, strip sunk prefill latency from mode comparison so
            # SKIP/CHAIN/TREE compare on pure-decode baseline + marginal verify.
            v_dec_arr, _, _ = self._estimate_step_costs(
                num_sampling_reqs,
                num_sampling_reqs * self.num_bonus_tokens,
                0,
                context_lens=next_ctx_lens,
                draft_num_reqs=num_reqs,
                draft_context_lens=draft_ctx_lens,
                use_cudagraph=True,
                use_ordinary_zero=True,
                verify_layout=VerifyLayout.ORDINARY_ZERO,
                proposal_mode=ProposalMode.SKIP,
            )
            v_dec_zero_ms = float(v_dec_arr[0])
        y_skip = float(num_sampling_reqs)
        w_skip = max(v_dec_zero_ms + d_skip_ms, _RATE_EPS)
        next_prefill_tree_excess_ms = 0.0
        if (
            next_mixed_non_decode
            and (surface := self._cost_surface) is not None
            and surface.prefill_tree_excess_per_pair_ms > 0.0
            and next_prefill_toks > 0
        ):
            rem_left = next_prefill_toks
            next_pref_q = np.zeros(num_reqs, dtype=np.int64)
            for i in range(num_reqs):
                r_i = int(rem_prefill[i])
                if r_i > 1 and rem_left > 0:
                    take = min(r_i, rem_left)
                    next_pref_q[i] = take
                    rem_left -= take
                    if rem_left <= 0:
                        break
            next_prefill_tree_excess_ms = surface.estimate_prefill_tree_excess_ms(
                next_pref_q, draft_ctx_lens
            )
        return _StepForecastContext(
            samp_slots=samp_slots,
            num_reqs=num_reqs,
            num_sampling_reqs=num_sampling_reqs,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            verify_num_reqs=verify_num_reqs,
            verify_non_draft=verify_non_draft,
            verify_ctx_lens=verify_ctx_lens,
            draft_ctx_lens=draft_ctx_lens,
            verify_use_cg=verify_use_cg,
            token_budget_cap=token_budget_cap,
            v_zero_ms=v_zero_ms,
            v_dec_zero_ms=v_dec_zero_ms,
            y_skip=y_skip,
            w_skip=w_skip,
            next_prefill_tree_excess_ms=next_prefill_tree_excess_ms,
        )

    @staticmethod
    def _transfer_dispersion_mean_preserving(
        obs_surv: np.ndarray,
        unobs_surv: np.ndarray,
    ) -> np.ndarray:
        """Transfer observed per-request difficulty ranking onto an unobserved
        sibling's column means without altering column sums or handicapping
        the observed mode against SKIP."""
        if obs_surv.shape[0] <= 1 or obs_surv.shape[1] == 0 or unobs_surv.shape[1] == 0:
            return unobs_surv
        row_mean = obs_surv.mean(axis=1)
        z = row_mean - float(row_mean.mean())
        max_pos = float(np.max(z))
        max_neg = float(np.max(-z))
        if max_pos <= 1e-7 or max_neg <= 1e-7:
            return unobs_surv
        col_means = unobs_surv.mean(axis=0)
        alpha = np.minimum(
            1.0,
            np.minimum((1.0 - col_means) / max_pos, col_means / max_neg),
        )
        alpha = np.maximum(0.0, alpha)
        return np.clip(
            col_means[None, :] + z[:, None] * alpha[None, :], 0.0, 1.0
        ).astype(np.float32)

    def _score_forecast_mode(
        self,
        proposal_mode: ProposalMode,
        ctx: _StepForecastContext,
        *,
        compute_rate_ub: bool,
        surv_override: tuple[np.ndarray, int] | None = None,
    ) -> tuple[float, float, float, int, int]:
        """Score one active mode (`CHAIN` or `TREE`) for `prepare_mode_forecast`."""
        is_chain = proposal_mode == ProposalMode.CHAIN
        k_max = (
            (
                self.chain_num_drafts
                if self.supports_chain_mode
                else self.num_speculative_steps
            )
            if is_chain
            else self.num_speculative_steps
        )
        k_eff = min(k_max, int(ctx.num_spec_tokens_to_schedule))
        if surv_override is not None:
            surv, obs = surv_override
        else:
            surv, obs = self._get_mode_survival_matrix(
                ctx.samp_slots, proposal_mode, k_eff
            )
        max_g = min(
            self._max_draft_budget(ctx.verify_num_reqs, ctx.num_sampling_reqs * k_eff),
            ctx.token_budget_cap,
        )
        surface = self._cost_surface
        if max_g > 0:
            force_tree_zero = self._should_force_tree_zero(
                is_tree_verify=not is_chain,
                max_draft_budget=max_g,
                decode_graph_eligible=ctx.verify_use_cg,
                num_non_draft_tokens=ctx.verify_non_draft,
                num_reqs=ctx.verify_num_reqs,
            )
            eff_layout = VerifyLayout.ORDINARY_CHAIN if is_chain else VerifyLayout.TREE
            v_ms, d_ms, _ = self._estimate_step_costs(
                ctx.verify_num_reqs,
                ctx.verify_non_draft,
                max_g,
                context_lens=ctx.verify_ctx_lens,
                draft_num_reqs=ctx.num_reqs,
                draft_context_lens=ctx.draft_ctx_lens,
                use_cudagraph=ctx.verify_use_cg,
                use_ordinary_zero=(True if is_chain else not force_tree_zero),
                verify_layout=eff_layout,
                proposal_mode=proposal_mode,
            )
            if (
                not is_chain
                and not ctx.verify_use_cg
                and not force_tree_zero
                and ctx.next_prefill_tree_excess_ms > 0.0
            ):
                v_ms = v_ms.copy()
                v_ms[1:] += ctx.next_prefill_tree_excess_ms
            if ctx.verify_use_cg or self._dp_size > 1:
                v_score_ms = v_ms.copy() if force_tree_zero else v_ms
                if force_tree_zero and surface is not None:
                    v_score_ms[0] += float(
                        surface.estimate_commit_ms(
                            ctx.num_sampling_reqs,
                            float(ctx.num_sampling_reqs),
                            kappa_commit=self._kappa_commit,
                        )
                    )
            else:
                sunk_prefill_ms = max(0.0, ctx.v_zero_ms - ctx.v_dec_zero_ms)
                v_floor = ctx.v_dec_zero_ms + np.maximum(0.0, v_ms - v_ms[0])
                v_score_ms = np.maximum(v_ms - sunk_prefill_ms, v_floor)
                v_score_ms[0] = ctx.v_dec_zero_ms
            commit_fn = (
                (
                    lambda exp_y, _s=surface: _s.estimate_commit_ms(
                        ctx.num_sampling_reqs,
                        exp_y,
                        kappa_commit=self._kappa_commit,
                    )
                )
                if (not is_chain and surface is not None)
                else None
            )
            y_mode, w_mode, rate_ub = score_budget_curve(
                surv,
                ctx.num_sampling_reqs,
                max_g,
                v_score_ms,
                d_ms,
                commit_fn=commit_fn,
                compute_rate_ub=self._dp_size == 1 and compute_rate_ub,
            )
            return y_mode, w_mode, rate_ub, obs, max_g

        # Zero verify budget still yields bonus tokens and pays this mode's
        # draft latency if peers select it.
        if surface is not None:
            _, _, _, _, k_d_mode, k_dc_mode, _ = self._resolve_kappas(
                VerifyLayout.ORDINARY_CHAIN if is_chain else VerifyLayout.TREE,
                proposal_mode,
                True,
            )
            d_ms = surface.estimate_draft_ms_for_mode(
                ctx.num_reqs,
                0.0,
                proposal_mode=proposal_mode,
                kappa_draft=k_d_mode,
                kappa_draft_ctx=k_dc_mode,
                context_lens=ctx.draft_ctx_lens,
            )
        else:
            _, d_ms, _ = self._estimate_step_costs(
                ctx.verify_num_reqs,
                ctx.verify_non_draft,
                0,
                context_lens=ctx.verify_ctx_lens,
                draft_num_reqs=ctx.num_reqs,
                draft_context_lens=ctx.draft_ctx_lens,
                use_cudagraph=ctx.verify_use_cg,
                use_ordinary_zero=True,
                verify_layout=VerifyLayout.ORDINARY_ZERO,
                proposal_mode=proposal_mode,
            )
        return ctx.y_skip, max(ctx.v_dec_zero_ms + d_ms, _RATE_EPS), 0.0, obs, 0

    def _select_cold_start_probe_mode(
        self,
        *,
        legal_mask: int,
        need_cold_chain_probe: bool,
        need_cold_tree_probe: bool,
        need_cold_skip_probe: bool = False,
        inc_mode: ProposalMode = ProposalMode.TREE,
        max_chain_g: int,
        max_tree_g: int,
        y_chain: float,
        w_chain: float,
        y_tree: float,
        w_tree: float,
        y_skip: float = 0.0,
        w_skip: float = 0.0,
        max_chain_rate_ub: float,
        max_tree_rate_ub: float,
    ) -> int:
        """Select a bounded cold-start calibration probe mode, or `-1`."""
        hyst_mult = _SKIP_DRAFTS_HYSTERESIS
        if (
            need_cold_chain_probe
            and (legal_mask & MODE_BIT_CHAIN)
            and max_chain_g > 0
            and w_tree > 0.0
            and y_tree > 0.0
            and (
                self._dp_size > 1
                or (
                    max_chain_rate_ub > 0.0
                    and max_chain_rate_ub > hyst_mult * (y_tree / w_tree)
                )
            )
        ):
            return int(ProposalMode.CHAIN)
        if (
            need_cold_tree_probe
            and (legal_mask & MODE_BIT_TREE)
            and max_tree_g > 0
            and w_chain > 0.0
            and y_chain > 0.0
            and (
                self._dp_size > 1
                or (
                    max_tree_rate_ub > 0.0
                    and max_tree_rate_ub > hyst_mult * (y_chain / w_chain)
                )
            )
        ):
            return int(ProposalMode.TREE)
        if need_cold_skip_probe and (legal_mask & MODE_BIT_SKIP) and w_skip > 0.0:
            inc_rate = (
                (y_tree / w_tree)
                if inc_mode == ProposalMode.TREE and w_tree > 0.0
                else ((y_chain / w_chain) if w_chain > 0.0 else 0.0)
            )
            r_skip = y_skip / w_skip
            if inc_rate <= 0.0 or (
                r_skip * _SKIP_TIMING_PROBE_COMPETITIVE_MULT >= inc_rate
            ):
                return int(ProposalMode.SKIP)
        return -1

    def prepare_mode_forecast(
        self,
        num_reqs: int,
        slots: np.ndarray,
        num_non_draft_tokens: np.ndarray,
        ctx_lens_np: np.ndarray,
        prefill_lens_np: np.ndarray,
        *,
        scheduler_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
    ) -> DPModeForecast:
        """Compute rank-local integer `(Y, W)` forecast for `{SKIP, CHAIN, TREE}`."""
        self._last_forecast_active_banks = ()
        legal_mask, draft_ctx_lens, sampling_mask, num_sampling_reqs = (
            self._resolve_forecast_legal_mask(
                num_reqs,
                num_non_draft_tokens,
                ctx_lens_np,
                prefill_lens_np,
            )
        )
        if (
            (self._cost_surface is None and self.cost_tables is None)
            or num_reqs <= 0
            or (
                num_sampling_reqs > 0
                and (scheduler_skip_drafts or num_spec_tokens_to_schedule <= 0)
            )
        ):
            return DPModeForecast.neutral(legal_mode_mask=legal_mask)

        # Avoid redundant host computation on TP > 1: TP rank 0 solves and
        # broadcasts one compact 9-int tuple to sibling TP ranks.
        tp_group = get_tp_group()
        tp_world_size = tp_group.world_size
        if tp_world_size > 1 and tp_group.rank_in_group != 0:
            return DPModeForecast(*tp_group.broadcast_object(None, src=0))

        def _finish(pkt: tuple[int, ...]) -> DPModeForecast:
            if tp_world_size > 1:
                pkt = tp_group.broadcast_object(pkt, src=0)
            return DPModeForecast(*pkt)

        if num_sampling_reqs <= 0:
            return _finish(
                self._make_prefill_only_forecast(num_reqs, draft_ctx_lens, legal_mask)
            )

        # Bypass counterfactual scoring for a legal forced DP=1 mode while
        # preserving legality checks and policy-ledger round advancement.
        if (
            self._dp_size == 1
            and self._forced_proposal_mode is not None
            and (legal_mask & self._forced_proposal_mode.bit)
        ):
            w_one = DPModeForecast.encode_w(1.0)
            return _finish((1, legal_mask, 0, 0, 0, w_one, w_one, w_one, -1))

        # Never choose automatic SKIP when skip draft costs were not profiled,
        # unless SKIP is the sole remaining executable mode.
        surface = self._cost_surface
        if (
            self._forced_proposal_mode != ProposalMode.SKIP
            and (surface is None or not surface.has_skip_draft_probes)
            and (legal_mask & ~MODE_BIT_SKIP) != 0
        ):
            legal_mask &= ~MODE_BIT_SKIP

        # 1) SKIP baseline + shared next-step verify geometry
        ctx = self._build_forecast_context(
            num_reqs=num_reqs,
            slots=slots,
            num_non_draft_tokens=num_non_draft_tokens,
            ctx_lens_np=ctx_lens_np,
            prefill_lens_np=prefill_lens_np,
            draft_ctx_lens=draft_ctx_lens,
            sampling_mask=sampling_mask,
            num_sampling_reqs=num_sampling_reqs,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
        )

        # 2) CHAIN and 3) TREE — read survival snapshots first so mismatched
        # observation coverage (varlen request churn) compares both modes on a
        # matched mean-profile information basis without Jensen selection bias.
        inc_mode = self._mode_policy_state.incumbent
        stoch_mask = self._slot_temp_banks(ctx.samp_slots)
        if stoch_mask is None or not bool(np.any(stoch_mask)):
            active_banks: tuple[int, ...] = (0,)
        elif bool(np.all(stoch_mask)):
            active_banks = (1,)
        else:
            active_banks = (0, 1)
        self._last_forecast_active_banks = active_banks
        need_cold_chain_probe = (
            self.supports_chain_mode
            and inc_mode == ProposalMode.TREE
            and any(
                not self._chain_graded_banks[b]
                and (self._bank_cold_probed_mask[b] & MODE_BIT_CHAIN) == 0
                for b in active_banks
            )
        )
        need_cold_tree_probe = (
            self.supports_chain_mode
            and inc_mode == ProposalMode.CHAIN
            and any(
                not self._tree_graded_banks[b]
                and (self._bank_cold_probed_mask[b] & MODE_BIT_TREE) == 0
                for b in active_banks
            )
        )
        chain_legal = bool(legal_mask & MODE_BIT_CHAIN)
        tree_legal = bool(legal_mask & MODE_BIT_TREE)
        k_chain_eff = min(
            self.chain_num_drafts
            if self.supports_chain_mode
            else self.num_speculative_steps,
            int(ctx.num_spec_tokens_to_schedule),
        )
        k_tree_eff = min(
            self.num_speculative_steps, int(ctx.num_spec_tokens_to_schedule)
        )
        chain_stale = self._is_mode_snapshot_stale(ProposalMode.CHAIN)
        tree_stale = self._is_mode_snapshot_stale(ProposalMode.TREE)
        raw_tree_obs = 0
        raw_chain_obs = 0
        eff_t_fresh: np.ndarray | None = None
        eff_c_fresh: np.ndarray | None = None
        t_rnd_arr: np.ndarray | None = None
        c_rnd_arr: np.ndarray | None = None
        tree_snap = None
        chain_snap = None
        if self.supports_chain_mode:
            tree_snap = self._read_stale_tree_snapshot_with_round(ctx.samp_slots)
            t_raw, t_obs, t_rnd, _, t_vs, t_seq = tree_snap
            c_raw, c_obs, c_rnd, c_seq = self._read_stale_chain_snapshot_with_round(
                ctx.samp_slots, self.chain_num_drafts
            )
            chain_snap = (c_raw[:, :k_chain_eff], c_obs, c_rnd, c_seq)
            t_rnd_arr = t_rnd
            c_rnd_arr = c_rnd
            raw_tree_obs = int(np.count_nonzero(t_obs))
            raw_chain_obs = int(np.count_nonzero(c_obs))
            t_fresh = self._is_obs_fresh(t_obs, t_rnd)
            c_fresh = self._is_obs_fresh(c_obs, c_rnd)
            eff_t_fresh = np.zeros_like(t_fresh) if tree_stale else t_fresh
            eff_c_fresh = np.zeros_like(c_fresh) if chain_stale else c_fresh
            if self.num_speculative_steps > 0 and self.chain_num_drafts > 0:
                self._update_paired_counterfactual_stats(
                    ctx.samp_slots,
                    sanitize_probabilities(t_raw),
                    t_fresh,
                    t_rnd,
                    t_seq,
                    sanitize_probabilities(c_raw),
                    c_fresh,
                    c_rnd,
                    c_seq,
                    tree_valid_steps=t_vs,
                )
        chain_surv_obs = (
            self._get_mode_survival_matrix(
                ctx.samp_slots,
                ProposalMode.CHAIN,
                k_chain_eff,
                mode_stale=chain_stale,
                require_fresh=self.supports_chain_mode,
                chain_snapshot=chain_snap,
            )
            if chain_legal
            else None
        )
        tree_surv_obs = (
            self._get_mode_survival_matrix(
                ctx.samp_slots,
                ProposalMode.TREE,
                k_tree_eff,
                mode_stale=tree_stale,
                require_fresh=self.supports_chain_mode,
                tree_snapshot=tree_snap,
            )
            if tree_legal
            else None
        )
        chain_well_obs = (
            chain_surv_obs is not None and chain_surv_obs[1] * 2 >= num_sampling_reqs
        )
        tree_well_obs = (
            tree_surv_obs is not None and tree_surv_obs[1] * 2 >= num_sampling_reqs
        )
        if chain_surv_obs is not None and tree_surv_obs is not None:
            # Always evaluate the inactive mode counterfactually from live
            # active-mode rows once paired calibration is populated; never pit
            # a live incumbent row against an out-of-phase frozen probe, never
            # overwrite a live fresh inactive-mode row from an unobserved
            # active-mode row, and preserve adjacent (|Δrnd| <= 1) probe rows
            # only on multi-request batches (`B >= 4`) where single-token noise
            # averages out.
            def _replaceable_mask(
                src_fresh: np.ndarray | None,
                dst_fresh: np.ndarray | None,
                src_rnd: np.ndarray | None,
                dst_rnd: np.ndarray | None,
            ) -> np.ndarray:
                use_cf = np.ones(num_sampling_reqs, dtype=np.bool_)
                if src_fresh is not None and dst_fresh is not None:
                    keep_dst = dst_fresh & ~src_fresh
                    if (
                        src_rnd is not None
                        and dst_rnd is not None
                        and num_sampling_reqs >= 4
                    ):
                        adj = self._is_adjacent_without_skip(
                            src_rnd, dst_rnd, slots=ctx.samp_slots
                        )
                        keep_dst = keep_dst | (dst_fresh & adj)
                    use_cf = use_cf & ~keep_dst
                return use_cf

            def _project_inactive(
                src_surv: np.ndarray,
                dst_surv: np.ndarray,
                target_width: int,
                *,
                to_tree: bool,
                src_fresh: np.ndarray | None,
                dst_fresh: np.ndarray | None,
                src_rnd: np.ndarray | None,
                dst_rnd: np.ndarray | None,
                dst_well_obs: bool,
            ) -> np.ndarray:
                base_rep = _replaceable_mask(src_fresh, dst_fresh, src_rnd, dst_rnd)
                out = dst_surv
                applied = np.zeros(num_sampling_reqs, dtype=np.bool_)
                cf_res = self._estimate_paired_counterfactual(
                    ctx.samp_slots, src_surv, target_width, to_tree=to_tree
                )
                if cf_res is not None:
                    cf_mat, cf_applied = cf_res
                    use_cf = base_rep & cf_applied
                    if bool(np.all(use_cf)):
                        return cf_mat
                    if bool(np.any(use_cf)):
                        out = np.where(use_cf[:, None], cf_mat, out)
                    applied = cf_applied
                if num_sampling_reqs > 1:
                    disp_rep = base_rep & ~applied
                    if dst_well_obs:
                        disp_rep = (
                            disp_rep & ~dst_fresh
                            if dst_fresh is not None
                            else np.zeros(num_sampling_reqs, dtype=np.bool_)
                        )
                    if bool(np.any(disp_rep)):
                        out = self._transfer_dispersion_per_bank(
                            src_surv, out, disp_rep, ctx.samp_slots
                        )
                return out

            project_to_chain = tree_well_obs and (
                inc_mode == ProposalMode.TREE or not chain_well_obs
            )
            project_to_tree = (
                not project_to_chain
                and chain_well_obs
                and (inc_mode == ProposalMode.CHAIN or not tree_well_obs)
            )
            if project_to_chain:
                chain_surv_obs = (
                    _project_inactive(
                        tree_surv_obs[0],
                        chain_surv_obs[0],
                        k_chain_eff,
                        to_tree=False,
                        src_fresh=eff_t_fresh,
                        dst_fresh=eff_c_fresh,
                        src_rnd=t_rnd_arr,
                        dst_rnd=c_rnd_arr,
                        dst_well_obs=chain_well_obs,
                    ),
                    chain_surv_obs[1],
                )
            elif project_to_tree:
                tree_surv_obs = (
                    _project_inactive(
                        chain_surv_obs[0],
                        tree_surv_obs[0],
                        k_tree_eff,
                        to_tree=True,
                        src_fresh=eff_c_fresh,
                        dst_fresh=eff_t_fresh,
                        src_rnd=c_rnd_arr,
                        dst_rnd=t_rnd_arr,
                        dst_well_obs=tree_well_obs,
                    ),
                    tree_surv_obs[1],
                )

        y_chain, w_chain, max_chain_rate_ub, chain_obs, max_chain_g = (
            self._score_forecast_mode(
                ProposalMode.CHAIN,
                ctx,
                compute_rate_ub=(inc_mode != ProposalMode.CHAIN),
                surv_override=chain_surv_obs,
            )
            if chain_legal
            else (0.0, ctx.w_skip, 0.0, 0, 0)
        )
        y_tree, w_tree, max_tree_rate_ub, tree_obs, max_tree_g = (
            self._score_forecast_mode(
                ProposalMode.TREE,
                ctx,
                compute_rate_ub=(inc_mode != ProposalMode.TREE),
                surv_override=tree_surv_obs,
            )
            if tree_legal
            else (0.0, ctx.w_skip, 0.0, 0, 0)
        )

        # Do not skip cold prompts before at least one active mode has observed
        # acceptance data (unless explicitly forced via VLLM_SPEC_DECODE_MODE
        # or SKIP is the sole remaining executable mode). Use ever-observed
        # slot coverage so freshness expiration never evicts an active SKIP.
        ever_obs = (
            max(raw_tree_obs, raw_chain_obs, tree_obs, chain_obs)
            if self.supports_chain_mode
            else max(tree_obs, chain_obs)
        )
        if (
            self._forced_proposal_mode != ProposalMode.SKIP
            and ever_obs * 2 < num_sampling_reqs
            and (legal_mask & ~MODE_BIT_SKIP) != 0
        ):
            legal_mask &= ~MODE_BIT_SKIP

        has_skip_draft_probes = bool(
            self._cost_surface is not None and self._cost_surface.has_skip_draft_probes
        )
        skip_probe_ready = (
            (self._mode_policy_state.cold_probed_mask & MODE_BIT_SKIP) == 0
            or self._mode_policy_state.steps_in_incumbent + 1
            >= self._mode_policy_state.probe_interval
        )
        need_cold_skip_probe = (
            self.supports_chain_mode
            and inc_mode != ProposalMode.SKIP
            and skip_probe_ready
            and not (
                self._zero_full_timed
                and (self._skip_draft_timed or not has_skip_draft_probes)
            )
            and self._live_step_count > _LIVE_EMA_WARMUP_STEPS
            and ctx.verify_use_cg
            and (
                self._cudagraph_limit <= 0
                or ctx.verify_non_draft <= self._cudagraph_limit
            )
        )
        probe_req = self._select_cold_start_probe_mode(
            legal_mask=legal_mask,
            need_cold_chain_probe=need_cold_chain_probe,
            need_cold_tree_probe=need_cold_tree_probe,
            need_cold_skip_probe=need_cold_skip_probe,
            inc_mode=inc_mode,
            max_chain_g=max_chain_g,
            max_tree_g=max_tree_g,
            y_chain=y_chain,
            w_chain=w_chain,
            y_tree=y_tree,
            w_tree=w_tree,
            y_skip=ctx.y_skip,
            w_skip=ctx.w_skip,
            max_chain_rate_ub=max_chain_rate_ub,
            max_tree_rate_ub=max_tree_rate_ub,
        )
        if (
            probe_req == int(ProposalMode.CHAIN)
            and need_cold_chain_probe
            and (self._mode_policy_state.cold_probed_mask & MODE_BIT_CHAIN) != 0
        ):
            probe_req = PROBE_REQUEST_COLD_OFFSET + int(ProposalMode.CHAIN)
        elif (
            probe_req == int(ProposalMode.TREE)
            and need_cold_tree_probe
            and (self._mode_policy_state.cold_probed_mask & MODE_BIT_TREE) != 0
        ):
            probe_req = PROBE_REQUEST_COLD_OFFSET + int(ProposalMode.TREE)
        # Gate futile steady-state periodic probes: if every legal non-SKIP
        # alternative's 100%-acceptance rate_ub cannot clear hysteresis against
        # the incumbent, emit PROBE_REQUEST_DOMINATED to skip wasted probe steps.
        if probe_req == -1:
            inc_rate = (
                (y_tree / w_tree)
                if inc_mode == ProposalMode.TREE and w_tree > 0.0
                else (
                    (y_chain / w_chain)
                    if inc_mode == ProposalMode.CHAIN and w_chain > 0.0
                    else (ctx.y_skip / ctx.w_skip if ctx.w_skip > 0.0 else 0.0)
                )
            )
            alt_ubs: list[float] = []
            if chain_legal and inc_mode != ProposalMode.CHAIN:
                alt_ubs.append(max_chain_rate_ub)
            if tree_legal and inc_mode != ProposalMode.TREE:
                alt_ubs.append(max_tree_rate_ub)
            if (
                self._dp_size == 1
                and alt_ubs
                and inc_rate > 0.0
                and max(alt_ubs) <= _SKIP_DRAFTS_HYSTERESIS * inc_rate
            ):
                probe_req = PROBE_REQUEST_DOMINATED
            elif num_sampling_reqs > 1 and self.supports_chain_mode:
                uncal_mask = self._uncalibrated_cf_mask(ctx.samp_slots)
                if bool(uncal_mask.any()):
                    uncal_slots = ctx.samp_slots[uncal_mask]
                    # When a brand-new multi-request batch arrives in a bank
                    # without paired counterfactual calibration yet and zero
                    # uncalibrated slots ever observed in the alternative mode,
                    # request a refresh so backed-off B=1 probe intervals do
                    # not starve calibration (even inside a mixed batch).
                    if (
                        inc_mode == ProposalMode.TREE
                        and chain_legal
                        and max_chain_g > 0
                        and self._chain_graded
                        and (
                            eff_c_fresh is None
                            or not bool(eff_c_fresh[uncal_mask].any())
                        )
                        and tree_obs * 2 >= num_sampling_reqs
                        and self._chain_ring is not None
                        and not bool(self._chain_ring.gpu_observed[uncal_slots].any())
                        and y_chain * w_tree
                        <= _SKIP_DRAFTS_HYSTERESIS * y_tree * w_chain
                        and (
                            self._dp_size > 1
                            or max_chain_rate_ub > _SKIP_DRAFTS_HYSTERESIS * inc_rate
                        )
                    ):
                        probe_req = int(ProposalMode.CHAIN)
                    elif (
                        inc_mode == ProposalMode.CHAIN
                        and tree_legal
                        and max_tree_g > 0
                        and self._tree_graded
                        and (
                            eff_t_fresh is None
                            or not bool(eff_t_fresh[uncal_mask].any())
                        )
                        and chain_obs * 2 >= num_sampling_reqs
                        and not bool(self._gpu_confidence_observed[uncal_slots].any())
                        and y_tree * w_chain
                        <= _SKIP_DRAFTS_HYSTERESIS * y_chain * w_tree
                        and (
                            self._dp_size > 1
                            or max_tree_rate_ub > _SKIP_DRAFTS_HYSTERESIS * inc_rate
                        )
                    ):
                        probe_req = int(ProposalMode.TREE)
        return _finish(
            (
                1,
                legal_mask,
                DPModeForecast.encode_y(ctx.y_skip),
                DPModeForecast.encode_y(y_chain),
                DPModeForecast.encode_y(y_tree),
                DPModeForecast.encode_w(ctx.w_skip),
                DPModeForecast.encode_w(w_chain),
                DPModeForecast.encode_w(w_tree),
                probe_req,
            )
        )

    def resolve_and_build_step_plan(
        self,
        *,
        local_forecast: DPModeForecast | None,
        dp_sync_state: "DPSyncState | None",
        scheduler_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
        verify_layout: VerifyLayout | None = None,
        is_dp_forced_tree_zero: bool | None = None,
        is_probe_verify: bool | None = None,
    ) -> StepVerificationPlan:
        """Resolve DP or local mode consensus and build the step plan."""
        if dp_sync_state is not None and dp_sync_state.agreed_proposal_mode is not None:
            agreed_mode = dp_sync_state.agreed_proposal_mode
            probe_mode = dp_sync_state.agreed_probe_mode
            serving_round = dp_sync_state.serving_round
        else:
            assert local_forecast is not None
            agreed_mode, probe_mode, serving_round = self.resolve_local_mode(
                local_forecast,
                scheduler_skip_drafts=scheduler_skip_drafts,
            )
        return self.build_step_verification_plan(
            agreed_mode=agreed_mode,
            probe_mode=probe_mode,
            serving_round=serving_round,
            local_skip_drafts=scheduler_skip_drafts,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            verify_layout=verify_layout,
            is_dp_forced_tree_zero=is_dp_forced_tree_zero,
            is_probe_verify=is_probe_verify,
        )

    def resolve_local_mode(
        self,
        forecast: DPModeForecast,
        *,
        scheduler_skip_drafts: bool = False,
    ) -> tuple[ProposalMode, ProposalMode | None, int]:
        """Run the identical consensus policy locally for `DP=1`."""
        agreed, probe = resolve_dp_mode_consensus(
            [forecast],
            self._mode_policy_state,
            unanimous_scheduler_skip=scheduler_skip_drafts,
            forced_mode=self._forced_proposal_mode,
        )
        return agreed, probe, self._mode_policy_state.serving_round

    def build_step_verification_plan(
        self,
        *,
        agreed_mode: ProposalMode,
        probe_mode: ProposalMode | None,
        serving_round: int,
        local_skip_drafts: bool,
        num_spec_tokens_to_schedule: int,
        verify_layout: VerifyLayout | None = None,
        is_dp_forced_tree_zero: bool | None = None,
        is_probe_verify: bool | None = None,
    ) -> StepVerificationPlan:
        """Commit immutable `(V_t, P_t, proposal_width, publish_width)`.

        `agreed_mode` is authoritative for executing the physical drafter
        forward across DP ranks (so a locally skippable prefill rank never
        abandons a collective-bearing draft forward), while `publish_width`
        suppresses local draft publication when `local_skip_drafts` is True.
        """
        budget = self._batch_budget
        resolved_layout = (
            verify_layout
            if verify_layout is not None
            else (
                budget.verify_layout
                if budget is not None
                else VerifyLayout.ORDINARY_ZERO
            )
        )
        resolved_forced_tree_zero = (
            bool(is_dp_forced_tree_zero)
            if is_dp_forced_tree_zero is not None
            else (budget.is_dp_forced_tree_zero if budget is not None else False)
        )
        resolved_probe_verify = (
            bool(is_probe_verify)
            if is_probe_verify is not None
            else (budget.is_probe_verify if budget is not None else False)
        )
        req_sched_width = max(0, int(num_spec_tokens_to_schedule))
        if agreed_mode == ProposalMode.SKIP or (
            self._dp_size == 1 and req_sched_width == 0
        ):
            eff_mode = ProposalMode.SKIP
            proposal_width = 0
            publish_width = 0
        elif agreed_mode == ProposalMode.CHAIN and self.supports_chain_mode:
            eff_mode = ProposalMode.CHAIN
            proposal_width = (
                min(self.chain_num_drafts, req_sched_width)
                if req_sched_width > 0
                else self.chain_num_drafts
            )
            publish_width = (
                0 if (local_skip_drafts or req_sched_width == 0) else proposal_width
            )
        else:
            eff_mode = agreed_mode
            proposal_width = (
                min(self.num_speculative_steps, req_sched_width)
                if req_sched_width > 0
                else self.num_speculative_steps
            )
            publish_width = (
                0 if (local_skip_drafts or req_sched_width == 0) else proposal_width
            )
        if probe_mode is not None and publish_width > 0:
            self._verify_probe_pending = True
            self._pending_probe_mode = probe_mode
            self._pending_probe_round = int(serving_round)
            if probe_mode in (ProposalMode.CHAIN, ProposalMode.TREE):
                # Mark BOTH banks awaiting refit so a bank joining mid-probe on
                # the hold step cannot pair unrefitted predictions if only the
                # other bank was graded on step 1.
                self._probe_awaiting_refit_banks = [probe_mode, probe_mode]
                for bank in self._last_forecast_active_banks:
                    self._bank_cold_probed_mask[bank] |= probe_mode.bit
        if self.supports_chain_mode and publish_width == 0:
            self._probe_awaiting_refit_banks = [None, None]
            self._record_skip_pairing_fence()
        return StepVerificationPlan(
            verify_layout=resolved_layout,
            proposal_mode=eff_mode,
            proposal_width=proposal_width,
            publish_width=publish_width,
            producer_round=int(serving_round),
            is_dp_forced_tree_zero=resolved_forced_tree_zero,
            probe_mode=probe_mode,
            is_probe_verify=resolved_probe_verify,
        )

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
        verification_plan: StepVerificationPlan | None = None,
        verify_layout: VerifyLayout | None = None,
        defer_proposal_plan: bool = False,
    ) -> bool:
        """Decide DP=1 adaptive draft bypass and arm live verify timing."""
        early_exit_updated = self._early_exit_params_set_this_step
        self._early_exit_params_set_this_step = False
        av_skip_drafts = False
        if defer_proposal_plan:
            self._deferred_early_exit_updated = early_exit_updated
        elif verification_plan is not None:
            av_skip_drafts = verification_plan.skip_drafts and not scheduler_skip_drafts
        elif (
            dp_sync_state is None
            and self.supports_skip_drafts
            and not scheduler_skip_drafts
        ):
            sampling_mask = (
                input_batch.num_computed_tokens_np
                + _non_draft_scheduled_tokens(input_batch)
                >= input_batch.prefill_len_np
            )
            num_sampling_reqs = int(np.count_nonzero(sampling_mask))
            if num_sampling_reqs > 0:
                if input_batch.has_prefill:
                    slots = input_batch.idx_mapping_np[sampling_mask]
                    skip_num_reqs = num_sampling_reqs
                    skip_ctx_lens: np.ndarray | None = np.maximum(
                        input_batch.num_computed_tokens_np,
                        input_batch.prefill_len_np,
                    )[sampling_mask]
                else:
                    slots = input_batch.idx_mapping_np
                    skip_num_reqs = input_batch.num_reqs
                    skip_ctx_lens = None
                av_skip_drafts = self.should_skip_next_drafts(
                    skip_num_reqs,
                    slots,
                    num_sampling_reqs,
                    max_steps_per_req=num_spec_tokens_to_schedule,
                    context_lens=skip_ctx_lens,
                )

        if (
            not defer_proposal_plan
            and self._early_exit is not None
            and not early_exit_updated
        ):
            # No verification drafts were scheduled on this step, so
            # reallocate_drafts() was bypassed; refresh DraftEarlyExit's
            # persistent device params so a fresh prompt or post-skip wakeup
            # never inherits a stale (threshold, 0) budget from an earlier step.
            self._refresh_early_exit_params(
                input_batch,
                scheduler_skip_drafts=scheduler_skip_drafts,
                av_skip_drafts=av_skip_drafts,
                num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            )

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
        plan_layout = (
            verification_plan.verify_layout
            if verification_plan is not None
            else verify_layout
        )
        eff_live_layout = self._resolve_verify_layout(plan_layout, tree_verify)
        is_full_cg = batch_desc.cg_mode == CUDAGraphMode.FULL
        dp_ambiguous = dp_sync_state is not None and (
            dp_sync_state.eager
            or dp_sync_state.peer_skewed
            or not is_full_cg
            or (self.is_tree_mode and dp_sync_state.tree_verify is None)
            or (
                eff_live_layout == VerifyLayout.ORDINARY_ZERO
                and dp_sync_state.max_unpadded_tokens > input_batch.num_tokens
            )
            or (
                self._cost_surface is not None
                and self._cost_surface.has_active_token_cost_in_graph(
                    batch_desc.num_tokens, verify_layout=eff_live_layout
                )
                and batch_desc.num_tokens > dp_sync_state.max_unpadded_tokens
            )
        )
        if not dp_ambiguous and (
            is_full_cg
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
            plan_prop_mode = (
                verification_plan.proposal_mode
                if verification_plan is not None
                else None
            )
            full_mode_steps = (
                self.chain_num_drafts
                if (plan_prop_mode == ProposalMode.CHAIN and self.supports_chain_mode)
                else self.num_speculative_steps
            )
            eff_skipped = (
                verification_plan.skip_drafts
                if verification_plan is not None
                else (
                    dp_sync_state.skip_drafts
                    if dp_sync_state is not None
                    else (
                        scheduler_skip_drafts
                        or av_skip_drafts
                        or int(num_spec_tokens_to_schedule) <= 0
                    )
                )
            )
            shortened_draft = (
                not eff_skipped
                and plan_prop_mode != ProposalMode.SKIP
                and 0 < int(num_spec_tokens_to_schedule) < full_mode_steps
            )
            self.record_live_verify_start(
                num_reqs=live_num_reqs,
                num_tokens=live_num_tokens,
                skipped_drafts=eff_skipped,
                shortened_draft=shortened_draft,
                context_lens=input_batch.num_computed_tokens_np,
                draft_context_lens=(
                    input_batch.num_computed_tokens_np + self.num_bonus_tokens
                ),
                tree_verify=tree_verify,
                verify_layout=plan_layout,
                proposal_mode=plan_prop_mode,
                is_full_cudagraph=is_full_cg,
                defer_proposal_plan=defer_proposal_plan,
            )
        else:
            self.abort_live_timing()
        return av_skip_drafts

    def on_drafts_proposed(
        self,
        confidence_probs: torch.Tensor | None,
        input_batch: "InputBatch",
        num_spec_tokens: int,
        *,
        proposal_mode: ProposalMode | None = None,
        producer_round: int | None = None,
    ) -> None:
        """Record draft availability, slot ledger ownership, and confidence probs."""
        eff_mode = (
            proposal_mode
            if proposal_mode is not None
            else (
                ProposalMode.SKIP
                if num_spec_tokens <= 0
                else (ProposalMode.TREE if self.is_tree_mode else ProposalMode.CHAIN)
            )
        )
        eff_width = (
            0
            if eff_mode == ProposalMode.SKIP
            else (
                min(int(num_spec_tokens), self.chain_num_drafts)
                if (eff_mode == ProposalMode.CHAIN and self.supports_chain_mode)
                else max(0, int(num_spec_tokens))
            )
        )
        slots_np = input_batch.idx_mapping_np
        rnd = (
            int(producer_round)
            if producer_round is not None and producer_round > 0
            else self._slot_ledger.last_completed_round + 1
        )
        self._slot_ledger.publish(
            slots_np,
            rnd,
            eff_mode,
            np.full(len(slots_np), eff_width, dtype=np.int32),
        )
        self.set_draft_availability(slots_np, eff_width)
        if eff_width > 0:
            assert confidence_probs is not None
            self._draft_step_seq += 1
            if self.supports_chain_mode:
                for b in (0, 1):
                    await_m = self._probe_awaiting_refit_banks[b]
                    if await_m is None:
                        continue
                    if eff_mode == await_m:
                        self._unrefitted_probe_rounds_by_bank[b].add(
                            self._draft_step_seq
                        )
                        if len(self._unrefitted_probe_rounds_by_bank[b]) > 16:
                            min_keep = self._draft_step_seq - 16
                            self._unrefitted_probe_rounds_by_bank[b] = {
                                r
                                for r in self._unrefitted_probe_rounds_by_bank[b]
                                if r >= min_keep
                            }
                    else:
                        self._probe_awaiting_refit_banks[b] = None
            if eff_mode == ProposalMode.CHAIN and self.supports_chain_mode:
                self._last_chain_draft_round = self._draft_step_seq
            else:
                self._last_tree_draft_round = self._draft_step_seq
            self.record_confidences(
                confidence_probs,
                input_batch,
                num_written_steps=eff_width,
                proposal_mode=eff_mode,
                serving_round=self._draft_step_seq,
            )
        elif self.supports_chain_mode:
            # Non-draft (SKIP) steps barrier pre-SKIP snapshots from ever
            # pairing as adjacent with post-SKIP snapshots.
            self._probe_awaiting_refit_banks = [None, None]
            self._record_skip_pairing_fence()

    def should_skip_next_drafts(
        self,
        num_reqs: int,
        slots: np.ndarray,
        num_sampling_requests: int,
        *,
        max_steps_per_req: int | None = None,
        context_lens: np.ndarray | None = None,
    ) -> bool:
        """Exact two-branch R0 vs R1* decision for whether to bypass next drafting."""
        if self._forced_proposal_mode == ProposalMode.SKIP:
            return True
        if self._forced_proposal_mode in (ProposalMode.CHAIN, ProposalMode.TREE):
            return False
        eff_steps = (
            self.num_speculative_steps
            if max_steps_per_req is None
            else min(int(max_steps_per_req), self.num_speculative_steps)
        )
        if (
            self.cost_tables is None
            or self._cost_surface is None
            or not self._cost_surface.has_skip_draft_probes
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
                num_reqs,
                slots,
                num_sampling_requests,
                eff_steps,
                skipping,
                context_lens=context_lens,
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
        *,
        context_lens: np.ndarray | None = None,
    ) -> tuple[bool, int, int, bool, bool, bool]:
        """Rank-0 skip evaluation returning `(skip, streak, action, w, r, v)`.

        `action`: 0 = apply skip decision, 1 = no-op False, 2 = reset skip state.
        """
        assert self._cost_surface is not None
        survival, obs_mask, slot_valid, _ = self._prepare_tree_survival(
            slots, max_steps=eff_steps
        )
        max_valid = survival.shape[1]
        if max_valid <= 0:
            return False, self._skip_enter_streak, 1, False, False, False
        valid_cols = np.arange(max_valid)[None, :] < slot_valid[:, None]
        if len(slots) == 1:
            stoch_mask = self._slot_temp_banks(slots)
            ema_src = self._mode_ema_for_bank(
                ProposalMode.TREE,
                stoch=bool(stoch_mask is not None and stoch_mask[0]),
            )
            if ema_src is not None:
                ema = np.minimum.accumulate(ema_src[:max_valid])
                survival = np.where(
                    valid_cols,
                    _B1_EMA_BLEND_WEIGHT * survival
                    + (1.0 - _B1_EMA_BLEND_WEIGHT) * ema[None, :],
                    0.0,
                )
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
        ctx_lens_np = (
            context_lens
            if context_lens is not None
            else self.req_states.num_computed_tokens_np[slots]
        )
        verify_ms, draft_active_ms, draft_skip_ms = self._estimate_step_costs(
            num_reqs, num_reqs, max_drafts, context_lens=ctx_lens_np
        )
        rate_bypass = float(num_sampling_requests) / max(
            float(verify_ms[0]) + draft_skip_ms, _RATE_EPS
        )
        if max_drafts > 0:
            if int(np.count_nonzero(slot_valid > 0)) == 1:
                row_idx = int(np.flatnonzero(slot_valid > 0)[0])
                surv_view = survival[row_idx : row_idx + 1]
            else:
                surv_view = survival
            surface = self._cost_surface
            commit_fn = (
                (
                    lambda exp_y, _s=surface: _s.estimate_commit_ms(
                        num_sampling_requests,
                        exp_y,
                        kappa_commit=self._kappa_commit,
                    )
                )
                if self.is_tree_mode
                else None
            )
            best_y, best_w, _ = score_budget_curve(
                surv_view,
                num_sampling_requests,
                max_drafts,
                verify_ms,
                draft_active_ms,
                commit_fn=commit_fn,
            )
            rate_active = best_y / best_w
        else:
            rate_active = float(num_sampling_requests) / max(
                float(verify_ms[0]) + draft_active_ms, _RATE_EPS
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
        proposal_mode: ProposalMode | None = None,
        serving_round: int | None = None,
    ) -> None:
        """Publish this step's raw confidences and kick off async D2H copy."""
        num_reqs = input_batch.num_reqs
        idx_np = input_batch.idx_mapping_np
        obs_idx = idx_np[
            input_batch.num_computed_tokens_np
            + _non_draft_scheduled_tokens(input_batch)
            >= input_batch.prefill_len_np
        ]
        eff_round = (
            int(serving_round)
            if serving_round is not None
            else (self._draft_step_seq if self._draft_step_seq > 0 else -1)
        )

        if self.supports_chain_mode and proposal_mode == ProposalMode.CHAIN:
            assert self._chain_ring is not None
            assert self._chain_confidence_probs is not None
            k_chain = self.chain_num_drafts
            self._chain_confidence_probs[input_batch.idx_mapping] = confidence_probs[
                :num_reqs, :k_chain
            ]
            self._chain_ring.record(
                self._chain_confidence_probs,
                obs_idx,
                self._copy_stream,
                self.req_states.device,
                serving_round=eff_round,
            )
            return

        self._confidence_probs[input_batch.idx_mapping] = confidence_probs[:num_reqs]
        written = (
            self.num_speculative_steps
            if num_written_steps is None
            else max(0, min(int(num_written_steps), self.num_speculative_steps))
        )

        n_slots = len(self._stale_confidences)
        write_idx = -1
        for off in range(n_slots):
            cand = (self._stale_idx + off) % n_slots
            if not self._stale_synced or self._stale_synced[cand]:
                write_idx = cand
                break
            if not self._copy_events or self._copy_events[cand].query():
                self._finalize_stale_slot(cand)
                write_idx = cand
                break
        if write_idx < 0:
            # All ring slots are still in flight on the copy stream; skip this
            # advisory host copy instead of stalling the host on GPU work, and
            # leave observed markers unchanged until a copy is scheduled.
            # Keep round/width metadata current for already-observed rows whose
            # GPU tensor was just overwritten so a later copy never carries
            # stale round stamps.
            if len(idx_np) > 0:
                already_idx = idx_np[self._gpu_confidence_observed[idx_np]]
                if len(already_idx) > 0:
                    self._gpu_valid_steps[already_idx] = written
            if eff_round >= 0 and len(self._gpu_obs_round) > 0 and len(obs_idx) > 0:
                already_obs = obs_idx[self._gpu_confidence_observed[obs_idx]]
                if len(already_obs) > 0:
                    self._gpu_obs_round[already_obs] = eff_round
            return
        self._gpu_valid_steps[idx_np] = written
        self._gpu_confidence_observed[obs_idx] = True
        if eff_round >= 0 and len(self._gpu_obs_round) > 0:
            self._gpu_obs_round[obs_idx] = eff_round
        self._stale_idx = (write_idx + 1) % n_slots

        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._confidence_probs)
        if self._early_exit is not None:
            self._stale_num_drafted[write_idx].gpu.copy_(
                self._early_exit.num_drafted_per_req
            )
            self._stale_slots[write_idx] = idx_np.copy()
        self._stale_valid_steps[write_idx][:] = self._gpu_valid_steps
        self._stale_observed[write_idx][:] = self._gpu_confidence_observed
        if write_idx < len(self._stale_obs_round) and len(self._gpu_obs_round) > 0:
            self._stale_obs_round[write_idx][:] = self._gpu_obs_round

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
        self._stale_seq_counter += 1
        if write_idx < len(self._stale_write_seq):
            self._stale_write_seq[write_idx] = self._stale_seq_counter

    @staticmethod
    def _fold_survival_ema(
        survival: np.ndarray,
        valid_obs: np.ndarray,
        ema: np.ndarray | None,
        ema_count: np.ndarray | None,
        last_ema_seq: int,
        snap_seq: int,
        cold_prior: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None, int]:
        """Fold fresh observed survival rows into a sample-count-weighted EMA."""
        is_fresh = snap_seq == 0 or snap_seq > last_ema_seq
        if not (is_fresh and survival.shape[0] > 0 and valid_obs.any()):
            return ema, ema_count, last_ema_seq
        col_counts = valid_obs.sum(axis=0).astype(np.float64)
        col_sums = np.where(valid_obs, survival, 0.0).sum(axis=0, dtype=np.float64)
        if ema is None or ema_count is None:
            new_count = col_counts
            new_ema = np.where(
                col_counts > 0.0,
                col_sums / np.maximum(col_counts, 1.0),
                cold_prior,
            )
        else:
            # Sample-count exponential forgetting prevents a few draining B=1
            # straggler steps from erasing a large-batch population average
            # while still adapting immediately when a fresh large batch lands.
            decay = np.exp(-col_counts / _SURVIVAL_EMA_HALF_SAMPLES)
            decayed_n = ema_count * decay
            new_count = decayed_n + col_counts
            new_ema = np.where(
                col_counts > 0.0,
                (decayed_n * ema.astype(np.float64) + col_sums)
                / np.maximum(new_count, 1.0),
                ema.astype(np.float64),
            )
        return (
            new_ema.astype(np.float32),
            new_count,
            max(last_ema_seq, snap_seq),
        )

    def _update_survival_ema_and_blend(
        self,
        survival: np.ndarray,
        valid_obs: np.ndarray,
        valid_cols: np.ndarray,
        num_draft_reqs: int,
        ema: np.ndarray | None,
        ema_count: np.ndarray | None,
        last_ema_seq: int,
        snap_seq: int,
        cold_prior: np.ndarray,
        obs_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int]:
        """Update sample-count-weighted survival EMA, fill unobserved, blend B=1."""
        ema, ema_count, last_ema_seq = self._fold_survival_ema(
            survival,
            valid_obs,
            ema,
            ema_count,
            last_ema_seq,
            snap_seq,
            cold_prior,
        )
        # Replace unobserved rows whenever real observations, a calibrated EMA,
        # or a recorded ring snapshot (`snap_seq > 0`) exist; skip when
        # `snap_seq == 0` with no observations/EMA (fresh buffer already holds
        # cold prior in serving, and preserves direct test buffers).
        if (
            obs_mask is not None
            and survival.shape[0] > 0
            and (obs_mask.any() or ema is not None or snap_seq > 0)
        ):
            survival, _ = fill_unobserved_survival(
                survival,
                obs_mask,
                ema,
                cold_prior,
                valid_cols=valid_cols,
                monotone=True,
            )
            survival = np.where(valid_cols, survival, 0.0)
        if num_draft_reqs == 1 and ema is not None:
            # Project only the blended single-row view so a short low-score
            # batch does not permanently crush unobserved tail columns in the
            # stored shared EMA.
            ema_mono = np.minimum.accumulate(ema)
            survival = np.where(
                valid_cols,
                _B1_EMA_BLEND_WEIGHT * survival
                + (1.0 - _B1_EMA_BLEND_WEIGHT) * ema_mono[None, :],
                0.0,
            )
        return survival, ema, ema_count, last_ema_seq

    def _resolve_eligible_drafts_and_layout(
        self,
        slots: np.ndarray,
        raw_scheduled_drafts: np.ndarray,
        is_decode_req: np.ndarray,
    ) -> tuple[np.ndarray, VerifyLayout]:
        """Resolve per-request eligible draft counts and incoming verify layout."""
        if self.supports_chain_mode:
            scheduled_drafts, incoming_layout = self._slot_ledger.compute_eligible(
                slots,
                raw_scheduled_drafts,
                ~is_decode_req,
                default_kind=ProposalMode.TREE,
            )
        else:
            scheduled_drafts = np.minimum(
                raw_scheduled_drafts, self._available_draft_slots[slots]
            )
            scheduled_drafts = np.where(is_decode_req, scheduled_drafts, 0).astype(
                np.int32, copy=False
            )
            if int(scheduled_drafts.sum()) > 0:
                incoming_layout = (
                    VerifyLayout.TREE
                    if self.is_tree_mode
                    else VerifyLayout.ORDINARY_CHAIN
                )
            else:
                incoming_layout = VerifyLayout.ORDINARY_ZERO

        if (
            incoming_layout == VerifyLayout.TREE
            and not self.supports_mixed_prefill_tree_verify
            and bool(np.any(~is_decode_req))
        ):
            # Arrival-edge safety: cannot verify branching tree drafts alongside
            # unsupported mixed prefills; strip safely to ORDINARY_ZERO while
            # forecast routes subsequent steps to legal ORDINARY_CHAIN / SKIP.
            scheduled_drafts = np.zeros_like(scheduled_drafts)
            incoming_layout = VerifyLayout.ORDINARY_ZERO
        elif incoming_layout == VerifyLayout.ORDINARY_CHAIN:
            # Cap linear/fallback chain drafts by deterministic remaining output
            # tokens (never applied to branching TREE width, where total nodes
            # exceed tree depth).
            min_out_arr = getattr(self.req_states, "min_num_output_tokens", None)
            max_seq_arr = getattr(self.req_states, "max_seq_len", None)
            prompt_len_buf = getattr(self.req_states, "prompt_len", None)
            if (
                min_out_arr is not None
                and max_seq_arr is not None
                and prompt_len_buf is not None
            ):
                max_tokens = max_seq_arr[slots] - prompt_len_buf.np[slots]
                remaining_output = np.maximum(0, max_tokens - min_out_arr[slots])
                max_useful_drafts = np.maximum(
                    0, remaining_output - self.num_bonus_tokens
                )
                scheduled_drafts = np.minimum(
                    scheduled_drafts, max_useful_drafts
                ).astype(np.int32, copy=False)
                if int(scheduled_drafts.sum()) == 0:
                    incoming_layout = VerifyLayout.ORDINARY_ZERO
        return scheduled_drafts, incoming_layout

    def _update_mode_bank_ema(
        self,
        *,
        is_chain: bool,
        is_stoch: bool,
        survival: np.ndarray,
        valid_obs: np.ndarray,
        valid_cols: np.ndarray,
        num_draft_reqs: int,
        snap_seq: int,
        cold_prior: np.ndarray,
        obs_mask: np.ndarray,
    ) -> np.ndarray:
        """Update one `(mode, temp_bank)` survival EMA and return filled matrix."""
        if is_chain:
            if is_stoch:
                ema, cnt, seq = (
                    self._chain_mean_survival_ema_stoch,
                    self._chain_mean_survival_ema_stoch_count,
                    self._chain_mean_survival_ema_stoch_seq,
                )
            else:
                ema, cnt, seq = (
                    self._chain_mean_survival_ema,
                    self._chain_mean_survival_ema_count,
                    self._chain_mean_survival_ema_seq,
                )
        elif is_stoch:
            ema, cnt, seq = (
                self._mean_survival_ema_stoch,
                self._mean_survival_ema_stoch_count,
                self._mean_survival_ema_stoch_seq,
            )
        else:
            ema, cnt, seq = (
                self._mean_survival_ema,
                self._mean_survival_ema_count,
                self._mean_survival_ema_seq,
            )
        out, new_ema, new_cnt, new_seq = self._update_survival_ema_and_blend(
            survival,
            valid_obs,
            valid_cols,
            num_draft_reqs,
            ema,
            cnt,
            seq,
            snap_seq,
            cold_prior,
            obs_mask=obs_mask,
        )
        if is_chain:
            if is_stoch:
                self._chain_mean_survival_ema_stoch = new_ema
                self._chain_mean_survival_ema_stoch_count = new_cnt
                self._chain_mean_survival_ema_stoch_seq = new_seq
            else:
                self._chain_mean_survival_ema = new_ema
                self._chain_mean_survival_ema_count = new_cnt
                self._chain_mean_survival_ema_seq = new_seq
        elif is_stoch:
            self._mean_survival_ema_stoch = new_ema
            self._mean_survival_ema_stoch_count = new_cnt
            self._mean_survival_ema_stoch_seq = new_seq
        else:
            self._mean_survival_ema = new_ema
            self._mean_survival_ema_count = new_cnt
            self._mean_survival_ema_seq = new_seq
        return out

    def _load_and_update_survival_matrix(
        self,
        slots: np.ndarray,
        scheduled_drafts: np.ndarray,
        *,
        is_chain_step: bool,
        is_decode_req: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Read stale CHAIN/TREE survival scores, update mode EMA, return mask."""
        num_reqs = scheduled_drafts.shape[0]
        num_draft_reqs = int(np.count_nonzero(scheduled_drafts > 0))
        stoch_mask = self._slot_temp_banks(slots)
        is_mixed_bank = (
            stoch_mask is not None
            and bool(np.any(stoch_mask))
            and not bool(np.all(stoch_mask))
        )
        if is_chain_step:
            k_chain = self.chain_num_drafts
            chain_raw, chain_obs, chain_rnd, snap_seq = (
                self._read_stale_chain_snapshot_with_round(slots, k_chain)
            )
            stale_confidences = sanitize_probabilities(chain_raw)
            col_idx = np.arange(k_chain)[None, :]
            valid_cols = np.ones((num_reqs, k_chain), dtype=bool)
            valid = col_idx < scheduled_drafts[:, None]
            # Fold the full newly-landed CHAIN snapshot for all fresh decode rows
            # (matching forecast's sampling-cohort eligibility even when
            # remaining-output caps narrow or zero `scheduled_drafts`), while
            # excluding non-decode prefill and stale rows from EMA and imputation.
            decode_mask = (
                (scheduled_drafts > 0) if is_decode_req is None else is_decode_req
            )
            eff_chain_obs = self._is_obs_fresh(chain_obs, chain_rnd) & decode_mask
            ema_obs = eff_chain_obs[:, None] & valid_cols
            assert self._chain_cold_prior is not None
            c_cold = self._chain_cold_prior
            if not is_mixed_bank:
                is_stoch = stoch_mask is not None and bool(stoch_mask[0])
                survival_probability = self._update_mode_bank_ema(
                    is_chain=True,
                    is_stoch=is_stoch,
                    survival=stale_confidences,
                    valid_obs=ema_obs,
                    valid_cols=valid_cols,
                    num_draft_reqs=num_draft_reqs,
                    snap_seq=snap_seq,
                    cold_prior=c_cold,
                    obs_mask=eff_chain_obs,
                )
            else:
                assert stoch_mask is not None
                survival_probability = np.empty_like(stale_confidences)
                for is_stoch, sel in ((False, ~stoch_mask), (True, stoch_mask)):
                    survival_probability[sel] = self._update_mode_bank_ema(
                        is_chain=True,
                        is_stoch=is_stoch,
                        survival=stale_confidences[sel],
                        valid_obs=ema_obs[sel],
                        valid_cols=valid_cols[sel],
                        num_draft_reqs=num_draft_reqs,
                        snap_seq=snap_seq,
                        cold_prior=c_cold,
                        obs_mask=eff_chain_obs[sel],
                    )
            return survival_probability, valid, num_draft_reqs

        survival_probability, tree_obs, tree_rnd, slot_valid_1d, _, snap_seq = (
            self._prepare_tree_survival_with_round(slots)
        )
        col_idx = np.arange(self.num_speculative_steps)[None, :]
        valid_cols = col_idx < slot_valid_1d[:, None]
        valid = col_idx < scheduled_drafts[:, None]
        fresh_tree_obs = (
            self._is_obs_fresh(tree_obs, tree_rnd)
            if self.supports_chain_mode
            else tree_obs
        )
        eff_tree_obs = fresh_tree_obs & (scheduled_drafts > 0)
        ema_obs = valid & valid_cols & eff_tree_obs[:, None]
        if not is_mixed_bank:
            is_stoch = stoch_mask is not None and bool(stoch_mask[0])
            survival_probability = self._update_mode_bank_ema(
                is_chain=False,
                is_stoch=is_stoch,
                survival=survival_probability,
                valid_obs=ema_obs,
                valid_cols=valid_cols,
                num_draft_reqs=num_draft_reqs,
                snap_seq=snap_seq,
                cold_prior=self._cold_prior_val(),
                obs_mask=eff_tree_obs,
            )
        else:
            assert stoch_mask is not None
            out_surv = np.empty_like(survival_probability)
            for is_stoch, sel in ((False, ~stoch_mask), (True, stoch_mask)):
                out_surv[sel] = self._update_mode_bank_ema(
                    is_chain=False,
                    is_stoch=is_stoch,
                    survival=survival_probability[sel],
                    valid_obs=ema_obs[sel],
                    valid_cols=valid_cols[sel],
                    num_draft_reqs=num_draft_reqs,
                    snap_seq=snap_seq,
                    cold_prior=self._cold_prior_val(),
                    obs_mask=eff_tree_obs[sel],
                )
            survival_probability = out_surv
        return survival_probability, valid, num_draft_reqs

    def _should_force_tree_zero(
        self,
        *,
        is_tree_verify: bool,
        max_draft_budget: int,
        decode_graph_eligible: bool,
        num_non_draft_tokens: int,
        num_reqs: int,
    ) -> bool:
        """Return whether a zero-draft TREE budget must stay on the TREE FULL
        graph (with deferred root commit) to preserve DP collective lockstep."""
        cg_limit = (
            self._cost_surface.cudagraph_limit
            if self._cost_surface is not None
            else self._cudagraph_limit
        )
        return (
            is_tree_verify
            and self._dp_size > 1
            and max_draft_budget > 0
            and decode_graph_eligible
            and num_non_draft_tokens == num_reqs
            and cg_limit > 0
            and num_non_draft_tokens <= cg_limit
        )

    def _compute_tree_commit_costs(
        self,
        size: int,
        *,
        num_decode_commit_reqs: int,
        force_tree_zero: bool,
        draft_cum_gain: np.ndarray,
        cum_scores: np.ndarray,
    ) -> np.ndarray:
        """Estimate per-budget TREE KV commit latency array."""
        assert self._cost_surface is not None
        commit_start = 0 if force_tree_zero else 1
        expected_commit = float(num_decode_commit_reqs) + (
            draft_cum_gain if force_tree_zero else cum_scores
        )
        commit_arr = np.zeros(size, dtype=np.float64)
        commit_arr[commit_start:] = self._cost_surface.estimate_commit_ms(
            num_decode_commit_reqs,
            expected_commit,
            kappa_commit=self._kappa_commit,
        )
        return commit_arr

    def _select_step_draft_budget(
        self,
        *,
        has_prefill: bool,
        max_draft_budget: int,
        num_sampling_requests: int,
        scheduled_drafts_sum: int,
        sampling_mask: np.ndarray,
        ctx_lens_np: np.ndarray,
        num_non_draft_tokens: np.ndarray,
        verify_ms: np.ndarray,
        draft_active_ms: float,
        expected_accepted: np.ndarray,
        draft_cum_gain: np.ndarray,
        cum_scores: np.ndarray,
        is_tree_verify_step: bool,
        force_tree_zero: bool,
        num_decode_commit_reqs: int,
        incoming_layout: VerifyLayout,
        eff_prop_for_cost: ProposalMode,
    ) -> tuple[int, int, float, float]:
        """Optimize step draft budget for mixed-prefill or pure-decode batches."""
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
                verify_layout=incoming_layout,
                proposal_mode=eff_prop_for_cost,
            )
            dec_costs = dec_draft_ms + dec_verify_ms
            marginal_ms = np.maximum(0.0, verify_ms - verify_ms[0])
            if is_tree_verify_step and self._cost_surface is not None:
                commit_arr = self._compute_tree_commit_costs(
                    verify_ms.shape[0],
                    num_decode_commit_reqs=num_decode_commit_reqs,
                    force_tree_zero=force_tree_zero,
                    draft_cum_gain=draft_cum_gain,
                    cum_scores=cum_scores,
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
            return draft_budget, early_exit_budget, step_rate, draft_stop_threshold

        costs = draft_active_ms + verify_ms
        if (
            is_tree_verify_step
            and max_draft_budget > 0
            and self._cost_surface is not None
        ):
            costs = costs + self._compute_tree_commit_costs(
                verify_ms.shape[0],
                num_decode_commit_reqs=num_decode_commit_reqs,
                force_tree_zero=force_tree_zero,
                draft_cum_gain=draft_cum_gain,
                cum_scores=cum_scores,
            )
        tokens_per_ms = expected_accepted / costs
        draft_budget = int(np.argmax(tokens_per_ms))
        step_rate = float(tokens_per_ms[draft_budget])
        if scheduled_drafts_sum == 0 and num_sampling_requests > 0:
            # No eligible verification drafts existed (e.g. a finishing prefill
            # row whose scheduler placeholders were stripped); do not starve
            # the next decode step's draft proposal.
            early_exit_budget = num_sampling_requests * self.num_speculative_steps
            draft_stop_threshold = 0.0
        else:
            early_exit_budget = draft_budget
            # For draft early exit: drafting one more position costs
            # draft_active_ms / k (drafting time taken as linear in positions);
            # it pays off if it adds at least that much time's worth of tokens
            # at this step's expected rate.
            draft_stop_threshold = float(
                draft_active_ms / self.num_speculative_steps * step_rate
            )
        return draft_budget, early_exit_budget, step_rate, draft_stop_threshold

    def _apply_verify_probe_and_update_backoff(
        self,
        *,
        draft_budget: int,
        early_exit_budget: int,
        draft_stop_threshold: float,
        max_draft_budget: int,
        num_draft_reqs: int,
        incoming_layout: VerifyLayout,
    ) -> tuple[int, int, bool, bool]:
        """Apply calibration/deadzone probes, TP-broadcast, and update backoff."""
        uniform_probe_one = False
        deadzone_probe = False
        is_probe_verify = False
        is_currently_skipping = (
            self._mode_policy_state.incumbent == ProposalMode.SKIP
            if self.uses_unified_mode_policy
            else self._skipping_drafts
        )
        if self._verify_probe_pending and max_draft_budget > 0:
            probe_matches = True
            pending_mode = self._pending_probe_mode
            if pending_mode is not None:
                expected_layout = (
                    VerifyLayout.TREE
                    if pending_mode == ProposalMode.TREE
                    else VerifyLayout.ORDINARY_CHAIN
                )
                probe_matches = (
                    incoming_layout == expected_layout
                    and self._slot_ledger.last_completed_round
                    == self._pending_probe_round
                )
            self._verify_probe_pending = False
            self._pending_probe_mode = None
            self._pending_probe_round = 0
            if probe_matches:
                is_probe_verify = True
            if probe_matches and draft_budget == 0 and num_draft_reqs > 0:
                draft_budget = min(num_draft_reqs, max_draft_budget)
                uniform_probe_one = True
        if (
            not is_probe_verify
            and max_draft_budget > 0
            and draft_budget == 0
            and not is_currently_skipping
            and self._consecutive_zero_verify_steps + 1 >= self._skip_probe_interval
            and num_draft_reqs > 0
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
            is_probe_verify,
        ) = get_tp_group().broadcast_object(
            (
                draft_budget,
                early_exit_budget,
                draft_stop_threshold,
                uniform_probe_one,
                deadzone_probe,
                is_probe_verify,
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
            if not is_currently_skipping:
                self._skip_probe_interval = _SKIP_DRAFTS_PROBE_INTERVAL
        return draft_budget, early_exit_budget, uniform_probe_one, is_probe_verify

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
        scheduled_drafts, incoming_layout = self._resolve_eligible_drafts_and_layout(
            slots,
            raw_scheduled_drafts,
            is_decode_req,
        )
        is_chain_step = (
            self.supports_chain_mode and incoming_layout == VerifyLayout.ORDINARY_CHAIN
        )
        survival_probability, valid, num_draft_reqs = (
            self._load_and_update_survival_matrix(
                slots,
                scheduled_drafts,
                is_chain_step=is_chain_step,
                is_decode_req=is_decode_req,
            )
        )
        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
        scheduled_drafts_sum = int(scheduled_drafts.sum())
        max_draft_budget = self._max_draft_budget(num_reqs, scheduled_drafts_sum)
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
        if decode_graph_eligible is None:
            decode_graph_eligible = not mixed_non_decode_graph
        is_tree_verify_step = incoming_layout == VerifyLayout.TREE
        force_tree_zero = self._should_force_tree_zero(
            is_tree_verify=is_tree_verify_step,
            max_draft_budget=max_draft_budget,
            decode_graph_eligible=decode_graph_eligible,
            num_non_draft_tokens=num_non_draft_tokens_total,
            num_reqs=num_reqs,
        )
        eff_prop_for_cost = ProposalMode.CHAIN if is_chain_step else ProposalMode.TREE
        # For mixed-prefill ORDINARY_CHAIN batches, both G=0 and G>0 execute
        # identical ordinary attention over the shared prefill work, so G=0 must
        # share the ORDINARY_CHAIN scale to keep `verify_ms - verify_ms[0]`
        # strictly marginal (free of common-work repricing).
        suppress_ordinary_zero = force_tree_zero or (is_chain_step and has_prefill)
        verify_ms, draft_active_ms, _ = self._estimate_step_costs(
            num_reqs,
            num_non_draft_tokens_total,
            max_draft_budget,
            context_lens=ctx_lens_np,
            use_cudagraph=not mixed_non_decode_graph,
            use_ordinary_zero=(False if suppress_ordinary_zero else None),
            verify_layout=incoming_layout,
            proposal_mode=eff_prop_for_cost,
        )
        if (
            has_prefill
            and is_tree_verify_step
            and not force_tree_zero
            and max_draft_budget > 0
            and self._cost_surface is not None
        ):
            pref_excess = self._cost_surface.estimate_prefill_tree_excess_ms(
                num_non_draft_tokens, ctx_lens_np
            )
            if pref_excess > 0.0:
                verify_ms = verify_ms.copy()
                verify_ms[1:] += pref_excess
        num_decode_commit_reqs = int(np.count_nonzero(is_decode_req))
        draft_budget, early_exit_budget, step_rate, draft_stop_threshold = (
            self._select_step_draft_budget(
                has_prefill=has_prefill,
                max_draft_budget=max_draft_budget,
                num_sampling_requests=num_sampling_requests,
                scheduled_drafts_sum=scheduled_drafts_sum,
                sampling_mask=sampling_mask,
                ctx_lens_np=ctx_lens_np,
                num_non_draft_tokens=num_non_draft_tokens,
                verify_ms=verify_ms,
                draft_active_ms=draft_active_ms,
                expected_accepted=expected_accepted,
                draft_cum_gain=draft_cum_gain,
                cum_scores=cum_scores,
                is_tree_verify_step=is_tree_verify_step,
                force_tree_zero=force_tree_zero,
                num_decode_commit_reqs=num_decode_commit_reqs,
                incoming_layout=incoming_layout,
                eff_prop_for_cost=eff_prop_for_cost,
            )
        )
        draft_budget, early_exit_budget, uniform_probe_one, is_probe_verify = (
            self._apply_verify_probe_and_update_backoff(
                draft_budget=draft_budget,
                early_exit_budget=early_exit_budget,
                draft_stop_threshold=draft_stop_threshold,
                max_draft_budget=max_draft_budget,
                num_draft_reqs=num_draft_reqs,
                incoming_layout=incoming_layout,
            )
        )
        if draft_budget > 0:
            resolved_verify_layout = incoming_layout
            resolved_forced_tree_zero = False
        elif force_tree_zero:
            resolved_verify_layout = VerifyLayout.TREE
            resolved_forced_tree_zero = True
        else:
            resolved_verify_layout = VerifyLayout.ORDINARY_ZERO
            resolved_forced_tree_zero = False
        is_mixed_prefill = bool(
            has_prefill and max_draft_budget > 0 and num_sampling_requests > 0
        )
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
            num_decode_commit_reqs=num_decode_commit_reqs,
            is_mixed_prefill=is_mixed_prefill,
            mixed_hurdle_rate=step_rate if is_mixed_prefill else 0.0,
            verify_layout=resolved_verify_layout,
            incoming_layout=incoming_layout,
            is_dp_forced_tree_zero=resolved_forced_tree_zero,
            is_probe_verify=is_probe_verify and draft_budget > 0,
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
            or batch_budget.incoming_layout == VerifyLayout.ORDINARY_ZERO
            or batch_desc.tree_verify
            != (batch_budget.incoming_layout == VerifyLayout.TREE)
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
        incoming = batch_budget.incoming_layout
        is_tree_refill = incoming == VerifyLayout.TREE
        peer_active = dp_sync_state.max_unpadded_tokens
        has_active_verify = bool(
            self._cost_surface is not None
            and self._cost_surface.has_active_token_cost_in_graph(
                batch_desc.num_tokens, verify_layout=incoming
            )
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
                not is_tree_refill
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
                use_ordinary_zero=(
                    False
                    if (
                        is_tree_refill
                        or (
                            batch_budget.is_mixed_prefill
                            and incoming == VerifyLayout.ORDINARY_CHAIN
                        )
                    )
                    else None
                ),
                verify_layout=incoming,
                proposal_mode=(
                    ProposalMode.TREE if is_tree_refill else ProposalMode.CHAIN
                ),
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
            commit_arr: np.ndarray | None = (
                self._cost_surface.estimate_commit_ms(
                    commit_reqs,
                    float(commit_reqs) + gain_slice,
                    kappa_commit=self._kappa_commit,
                )
                if is_tree_refill
                else None
            )
            if batch_budget.is_mixed_prefill and batch_budget.mixed_hurdle_rate > 0.0:
                marginal_ms = np.maximum(0.0, eff_verify - eff_verify[0])
                if commit_arr is not None:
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
                total_cost = eff_draft + eff_verify
                if commit_arr is not None:
                    total_cost = total_cost + commit_arr
                rates = (batch_budget.num_sampling_requests + gain_slice) / total_cost
                new_budget = budget + int(np.argmax(rates))
            new_budget = get_tp_group().broadcast_object(new_budget, src=0)
        if new_budget > budget:
            self._batch_budget = batch_budget._replace(
                draft_budget=new_budget,
                uniform_probe_one=False,
                early_exit_budget=max(batch_budget.early_exit_budget, new_budget),
                verify_layout=incoming,
                is_dp_forced_tree_zero=False,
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
            rank_confs = (
                self._chain_confidence_probs
                if (
                    batch_budget.incoming_layout == VerifyLayout.ORDINARY_CHAIN
                    and self._chain_confidence_probs is not None
                )
                else self._confidence_probs
            )
            # Dual-mode drafters pre-multiply CHAIN conditional confidences into
            # cumulative survival (`_cumulative_product_last_dim`) to match
            # TREE arrival probabilities, so `is_cumulative=self.is_tree_mode`
            # applies identically to both buffers.
            self._assign_draft_token_budget(
                rank_confs,
                idx_mapping,
                capacities,
                draft_budget,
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
    supports_chain_mode: bool = False,
    chain_num_drafts: int = 0,
    supports_mixed_prefill_tree_verify: bool = True,
    temperature_np: np.ndarray | None = None,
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

    spec_cfg = vllm_config.speculative_config
    assert spec_cfg is not None
    supports_skip_drafts = type(spec_cfg.speculator_config).allow_skip_drafts()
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
        supports_chain_mode=supports_chain_mode,
        chain_num_drafts=chain_num_drafts,
        supports_mixed_prefill_tree_verify=supports_mixed_prefill_tree_verify,
        temperature_np=temperature_np,
    )
