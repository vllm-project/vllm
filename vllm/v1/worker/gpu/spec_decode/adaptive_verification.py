# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adaptive verification for DSpark speculative decoding."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

import vllm.envs as envs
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

logger = init_logger(__name__)
_PROFILE_REPLAYS = 5
# Profile each size at the configured context and at this fraction of it, so
# the fit can separate the KV-read cost from the rest of the forward.
_PROFILE_SHORT_CONTEXT_FRACTION = 8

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


@triton.jit(do_not_specialize=["num_reqs", "draft_budget"])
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
    NUM_STEPS: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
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
            prob = tl.where(
                (prob > 0.0) & (prob < float("inf")), tl.minimum(prob, 1.0), 0.0
            )
            survival = survival * prob + 0.0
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

    # Admit every slot above the threshold and hand out ties in request order.
    for start in range(0, num_reqs, BLOCK_REQS):
        reqs = start + tl.arange(0, BLOCK_REQS)
        mask = reqs < num_reqs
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
) -> None:
    """Admit the globally best `draft_budget` draft slots, in place.

    Every (request, step) slot is scored by its survival probability, the running
    product of that request's per-position confidences, and the highest scores win.
    Survival only decreases along a request, so the winners are always a prefix of
    each request's steps and only per-request counts are needed.

    `capacities` enters holding each request's scheduled draft count (which bounds its
    eligible slots) and leaves holding the admitted count. The caller only calls this
    when `draft_budget < capacities.sum()`, so every winner is a real draft slot.
    `survival` is int32 scratch with room for `num_reqs * num_steps` slots.
    """
    num_steps = confidence_probs.shape[1]
    _assign_draft_token_budget_kernel[(1,)](
        confidence_probs,
        confidence_probs.stride(0),
        idx_mapping,
        capacities,
        survival,
        idx_mapping.shape[0],
        draft_budget,
        NUM_STEPS=num_steps,
        BLOCK_REQS=256,
        BLOCK_SIZE=1024,
        num_warps=8,
    )


def fit_verify_cost_model(
    samples: Iterable[StepTimingSample],
) -> tuple[list[tuple[int, float]], float]:
    """Fit `forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens`.

    Attention reads every request's KV, so a step's cost depends on the batch's
    total KV as well as its token count. Fitting both keeps the per-token slope
    from absorbing the KV that more profiled requests bring along, which a
    larger draft budget does not.

    Returns:
        The `(num_target_tokens, dense_ms)` curve and `kv_ms` per KV token.

    """
    by_size: defaultdict[int, defaultdict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for s in samples:
        by_size[s.num_target_tokens][s.num_kv_tokens].append(s.forward_ms)
    slopes = []
    for by_kv in by_size.values():
        if len(by_kv) < 2:
            continue
        lo, hi = min(by_kv), max(by_kv)
        slopes.append(
            (float(np.median(by_kv[hi])) - float(np.median(by_kv[lo]))) / (hi - lo)
        )
    kv_ms = max(float(np.median(slopes)), 0.0) if slopes else 0.0
    dense_curve = []
    for size, by_kv in sorted(by_size.items()):
        dense_ms = [ms - kv_ms * kv for kv, mss in by_kv.items() for ms in mss]
        dense_curve.append((size, float(np.median(dense_ms))))
    return dense_curve, kv_ms


def build_cost_tables_from_curves(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build cost tables: graph-padded below the capture limit, smooth above.

    Args:
        draft_curve: (size, cost) samples for the draft model.
        verify_curve: (size, cost) samples for the verify model.
        max_num_reqs: Largest request count to build a table for.
        max_batch_tokens: Largest token count to build a table for.
        cudagraph_limit: Largest cudagraph-captured size. At or below it,
            execution pads up to the next captured size, so cost is a step
            function. Above it there is no padding, so cost is continuous.

    """

    def build_table(limit: int, curve: list[tuple[int, float]]) -> np.ndarray:
        xs, ys = np.asarray(curve, dtype=np.float64).T
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1)
        # Execution pads to the next captured size, so cost is a step
        # function of the padded size: smooth interpolation would invent
        # marginal per-token costs that don't exist within a pad bucket.
        idx = np.searchsorted(xs, values, side="left")
        result = ys[np.minimum(idx, len(xs) - 1)]
        # Past the capture limit nothing pads, so cost really is continuous in
        # size; snapping to the next profiled point overestimates badly when
        # the profiled points are far apart. Interpolate only between points
        # that are themselves past the limit: crossing the limit loses
        # cudagraphs entirely, which is a genuine discontinuity, so the first
        # point above it must not be blended with the last one below.
        if cudagraph_limit:
            smooth = values > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                result[smooth] = np.interp(values[smooth], xs[above], ys[above])
        if len(xs) > 1:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    draft_table = np.maximum(build_table(max_num_reqs, draft_curve), 0.0)
    verify_table = np.maximum(build_table(max_batch_tokens, verify_curve), 1e-6)
    return draft_table, verify_table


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


class _BatchDraftBudget(NamedTuple):
    eligible_drafts: np.ndarray
    num_non_draft_tokens: np.ndarray
    draft_budget: int
    raw_total_drafts: int


class AdmittedDraftCounts:
    """Per-request admitted draft counts, either already on host or in flight."""

    def __init__(
        self,
        cpu: torch.Tensor | None = None,
        event: torch.Event | None = None,
        *,
        ready_np: np.ndarray | None = None,
    ):
        self._cpu = cpu
        self._event = event
        self._ready_np = ready_np

    @classmethod
    def from_cpu(cls, counts: np.ndarray) -> "AdmittedDraftCounts":
        return cls(ready_np=counts)

    def wait(self) -> np.ndarray:
        if self._ready_np is not None:
            return self._ready_np
        assert self._cpu is not None and self._event is not None
        with gpu_sync_allowed():
            self._event.synchronize()
        return self._cpu.numpy()


class AdaptiveVerificationManager:
    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        copy_admitted_drafts_to_host: bool = False,
        max_concurrent_batches: int = 2,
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
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        # Verify cost per KV token read, on top of the verify cost table.
        self.kv_cost_ms_per_token = 0.0
        # Largest cudagraph-captured token count; above it nothing pads.
        self._cudagraph_limit = 0
        self._batch_budget: _BatchDraftBudget | None = None
        max_num_reqs = req_states.max_num_reqs
        # Current per-slot confidences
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

        # With draft early exit (see enable_draft_early_exit): the drafter's
        # state, which takes the stopping threshold and the draft budget each step
        # and holds each slot's draft count; and per D2H slot, the draft counts and
        # the slots of the proposal it holds.
        self._early_exit: DraftEarlyExit | None = None
        self._draft_stop_threshold = 0.0
        self._stale_num_drafted: list[CpuGpuBuffer] = []
        self._stale_slots: list[np.ndarray] = []
        self._undrafted: UndraftedConfidence | None = None

        # Batch-sharded sampling sizes its all-to-all from host counts, so it
        # needs the admitted split on the host.
        self._copy_admitted_drafts_to_host = copy_admitted_drafts_to_host
        if copy_admitted_drafts_to_host:
            self._admitted_drafts_cpu = torch.empty(
                max_num_reqs, dtype=torch.int32, pin_memory=True
            )
            self._admitted_drafts_event = torch.Event(blocking=True, device=device)

        # A ring of D2H slots, one per in-flight step, preserves stale inputs for
        # budget selection; budgets read the oldest, so its copy rarely blocks.
        num_slots = max(2, max_concurrent_batches)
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
        # Per slot, rows of requests added since its last copy was issued.
        self._pending_resets: list[list[int]] = [[] for _ in range(num_slots)]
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
        """Serve a drafter that stops early: each step, hand it its stopping
        threshold and the draft budget. Positions a slot did not draft, at or past
        its count in `early_exit.num_drafted_per_req`, hold confidence 0, which
        would hold budgets to the stale proposal's depth, so budgets estimate them
        instead."""
        self._early_exit = early_exit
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

    def add_request(self, req_idx: int) -> None:
        self._stale_confidences[self._stale_idx].np[req_idx].fill(1.0)
        if self._undrafted is not None:
            self._stale_num_drafted[self._stale_idx].np[req_idx] = (
                self.num_speculative_steps
            )
            self._undrafted.reset(req_idx)
        for i, resets in enumerate(self._pending_resets):
            if i != self._stale_idx:
                resets.append(req_idx)
        self._confidence_probs[req_idx].fill_(1.0)

    def batches_to_profile(self, capture_sizes: list[int]) -> Iterator[dict[str, int]]:
        """Dummy-run kwargs whose step timings seed the cost tables.

        Run these inside StepTimingCollector.collect(), then hand the block's
        timings to set_initial_cost_curves."""
        max_num_tokens = self.req_states.max_num_batched_tokens
        size = self._cudagraph_limit = capture_sizes[-1] if capture_sizes else 0
        # Also profile beyond the capture limit: real steps run there
        # (piecewise/eager) and linear extrapolation badly underestimates
        # them. These runs double as JIT warmup for the piecewise shapes.
        tail_sizes: set[int] = set()
        if size:
            tail_sizes.add(min(size + size // 2, max_num_tokens))
            while size < max_num_tokens:
                size = min(size * 2, max_num_tokens)
                tail_sizes.add(size)
            tail_sizes -= set(capture_sizes)
        # The fewest requests that carry num_tokens, as when a decode batch
        # verifies every draft: more requests would fold their KV reads into
        # the per-token cost. Two context lengths separate the two costs.
        long_context = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
        contexts = (long_context // _PROFILE_SHORT_CONTEXT_FRACTION, long_context)
        query_len = 1 + self.num_speculative_steps
        for num_tokens in capture_sizes + sorted(tail_sizes):
            num_reqs = min(-(-num_tokens // query_len), self.req_states.max_num_reqs)
            for context_len in contexts:
                for _ in range(_PROFILE_REPLAYS):
                    yield {
                        "num_tokens": num_tokens,
                        "num_reqs": num_reqs,
                        "context_len": context_len,
                    }

    def set_initial_cost_curves(self, samples: list[StepTimingSample]) -> None:
        def median_curve(
            points: Iterable[tuple[int, float]],
        ) -> list[tuple[int, float]]:
            grouped: defaultdict[int, list[float]] = defaultdict(list)
            for key, value in points:
                grouped[key].append(value)
            return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]

        # Draft curve: eager-target steps inflate drafter timings (the CPU is
        # still launching kernels, opening gaps between the drafter's events),
        # and request counts — unlike token counts — collide across execution
        # modes, so only graph-replay samples may price the draft curve.
        draft_curve = median_curve(
            (s.num_reqs, s.drafter_ms) for s in samples if s.full_cudagraph
        )
        verify_curve, kv_cost_ms_per_token = fit_verify_cost_model(samples)
        self.set_cost_curves(draft_curve, verify_curve, kv_cost_ms_per_token)

    def set_cost_curves(
        self,
        draft_curve: list[tuple[int, float]],
        verify_curve: list[tuple[int, float]],
        kv_cost_ms_per_token: float = 0.0,
    ) -> None:
        draft_curve, verify_curve, kv_cost_ms_per_token = (
            get_tp_group().broadcast_object(
                (draft_curve, verify_curve, kv_cost_ms_per_token), src=0
            )
        )
        if not draft_curve or not verify_curve:
            raise RuntimeError(
                "Adaptive verification could not profile step costs. Pass "
                "`enable_adaptive_verification=false` in the speculative config to "
                "verify a fixed number of drafts instead."
            )
        self.cost_tables = build_cost_tables_from_curves(
            draft_curve,
            verify_curve,
            self.req_states.max_num_reqs,
            self.req_states.max_num_batched_tokens,
            self._cudagraph_limit,
        )
        self.kv_cost_ms_per_token = kv_cost_ms_per_token
        logger.debug(
            "DSpark cost tables: %s, verify cost per KV token: %.3g ms",
            self.cost_tables,
            kv_cost_ms_per_token,
        )

    def record_confidences(
        self, confidence_probs: torch.Tensor, input_batch: "InputBatch"
    ) -> None:
        """Publish this step's raw confidences for the ranking kernel and start
        copying them to the CPU, where a later step's budget reads them."""
        num_reqs = input_batch.num_reqs
        ready_idx = (self._stale_idx + 1) % len(self._stale_confidences)
        with gpu_sync_allowed():
            self._copy_events[ready_idx].synchronize()
        resets = self._pending_resets[ready_idx]
        if self._undrafted is not None:
            # A slot reset since that proposal now belongs to a new request.
            slots = self._stale_slots[ready_idx]
            slots = slots[~np.isin(slots, resets)]
            self._undrafted.update(
                self._stale_confidences[ready_idx].np,
                self._stale_num_drafted[ready_idx].np,
                slots,
            )
        if resets:
            self._stale_confidences[ready_idx].np[resets] = 1.0
            if self._undrafted is not None:
                self._stale_num_drafted[ready_idx].np[resets] = (
                    self.num_speculative_steps
                )
            resets.clear()
        # The oldest step's copy has landed: budgets read it, this step
        # overwrites the slot they were reading before.
        self._stale_idx, write_idx = ready_idx, self._stale_idx

        self._confidence_probs[input_batch.idx_mapping] = confidence_probs[:num_reqs]
        write_slot = self._stale_confidences[write_idx]
        write_slot.gpu.copy_(self._confidence_probs)
        if self._early_exit is not None:
            self._stale_num_drafted[write_idx].gpu.copy_(
                self._early_exit.num_drafted_per_req
            )
            self._stale_slots[write_idx] = input_batch.idx_mapping_np.copy()

        current_stream = torch.accelerator.current_stream(self.req_states.device)
        self._copy_stream.wait_stream(current_stream)
        with stream(self._copy_stream, current_stream):
            write_slot.copy_to_cpu()
            if self._early_exit is not None:
                self._stale_num_drafted[write_idx].copy_to_cpu()
            self._copy_events[write_idx].record()

    def get_num_tokens(
        self,
        scheduled_tokens: np.ndarray,
        scheduled_drafts: np.ndarray,
        slots: np.ndarray,
    ) -> int:
        """Token count once the draft budget is trimmed to fit.

        Stashes the chosen budget in `_batch_budget` for the compaction and
        reallocation that follow in the same batch order.
        """
        assert self.cost_tables is not None
        num_reqs = scheduled_tokens.shape[0]
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        # Cap per-request verifiable drafts for linear speculative chains by
        # the deterministic remaining max_tokens upper bound (minus the
        # guaranteed bonus token(s) produced this step). Keeps
        # scheduled_drafts intact for non-draft token accounting and
        # scheduler rollback. Note: branching tree verification requires
        # bounding useful depth rather than total node count, so this
        # scalar cap applies only to linear chains.
        ctx_lens_np = self.req_states.num_computed_tokens_np[slots]
        prefill_lens_np = self.req_states.prefill_len.np[slots]
        # Only rows that have already finished prefill carry real drafts;
        # scheduler-padded drafts on prefilling rows (e.g. fresh 1-token
        # prompts padded for FULL CUDA graphs) are -1 placeholders that are
        # always rejected and must never enter the cross-request draft budget.
        is_decode_req = ctx_lens_np >= prefill_lens_np
        max_tokens = (
            self.req_states.max_seq_len[slots] - self.req_states.prompt_len.np[slots]
        )
        remaining_output = np.maximum(
            0, max_tokens - self.req_states.min_num_output_tokens[slots]
        )
        max_useful_drafts = np.maximum(0, remaining_output - self.num_bonus_tokens)
        eligible_drafts = np.where(
            is_decode_req, np.minimum(scheduled_drafts, max_useful_drafts), 0
        ).astype(np.int32, copy=False)
        stale_confidences = self._stale_confidences[self._stale_idx].np[slots]
        if self._undrafted is not None:
            stale_confidences = fill_undrafted(
                stale_confidences,
                self._stale_num_drafted[self._stale_idx].np[slots],
                self._undrafted.mean(slots),
            )
        clean_confidences = np.where(
            np.isfinite(stale_confidences) & (stale_confidences > 0.0),
            np.minimum(stale_confidences, 1.0),
            0.0,
        )
        survival_probability = np.cumprod(clean_confidences.astype(np.float64), axis=1)
        steps = np.arange(self.num_speculative_steps)
        valid = steps[None, :] < eligible_drafts[:, None]
        scores = np.sort(survival_probability[valid])[::-1]
        num_non_draft_tokens_total = int(num_non_draft_tokens.sum())
        max_draft_budget = min(
            int(eligible_drafts.sum()),
            max(0, self._max_total_logits - num_reqs * self.num_bonus_tokens),
        )
        scores = scores[:max_draft_budget]
        draft_cost_ms, verify_cost_ms = self.cost_tables
        num_kv_tokens = (
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
        )
        num_sampling_requests = np.count_nonzero(
            num_kv_tokens >= self.req_states.prefill_len.np[slots]
        )
        num_tokens_to_estimated_accepted_tokens = np.concatenate(
            ([num_sampling_requests], num_sampling_requests + np.cumsum(scores))
        )
        costs = (
            draft_cost_ms[num_reqs]
            + self.kv_cost_ms_per_token * float(num_kv_tokens.sum())
            + verify_cost_ms[
                num_non_draft_tokens_total : num_non_draft_tokens_total
                + max_draft_budget
                + 1
            ]
        )
        tokens_per_ms = num_tokens_to_estimated_accepted_tokens / costs
        draft_budget = int(np.argmax(tokens_per_ms))
        # For draft early exit: drafting one more position costs draft_cost_ms / k
        # (drafting time taken as linear in positions); it pays off if it adds at
        # least that much time's worth of tokens at this step's expected rate.
        draft_stop_threshold = float(
            draft_cost_ms[num_reqs]
            / self.num_speculative_steps
            * tokens_per_ms[draft_budget]
        )
        # Rank-local confidences must not select different TP execution sizes
        # (nor, with draft early exit, different draft lengths).
        draft_budget, self._draft_stop_threshold = get_tp_group().broadcast_object(
            (draft_budget, draft_stop_threshold), src=0
        )
        self._batch_budget = _BatchDraftBudget(
            eligible_drafts=eligible_drafts,
            num_non_draft_tokens=num_non_draft_tokens,
            draft_budget=draft_budget,
            raw_total_drafts=int(scheduled_drafts.sum()),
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
        ):
            return num_tokens
        drafts = batch_budget.eligible_drafts
        non_drafts = batch_budget.num_non_draft_tokens
        budget = batch_budget.draft_budget
        num_non_draft_tokens = int(non_drafts.sum())
        budget_limit = min(
            int(drafts.sum()),
            self._max_total_logits - drafts.shape[0] * self.num_bonus_tokens,
            batch_desc.num_tokens - num_non_draft_tokens,
        )
        if budget_limit > budget:
            self._batch_budget = batch_budget._replace(draft_budget=budget_limit)
            budget = budget_limit
        return num_non_draft_tokens + budget

    def get_scheduled_tokens_upper_bound(self) -> np.ndarray:
        """Tight per-request CPU upper bound on tokens executed after reallocation."""
        batch_budget = self._batch_budget
        assert batch_budget is not None
        return batch_budget.num_non_draft_tokens + np.minimum(
            batch_budget.eligible_drafts, np.int32(batch_budget.draft_budget)
        )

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
        draft_budget = batch_budget.draft_budget
        eligible_drafts = batch_budget.eligible_drafts
        eligible_total = int(eligible_drafts.sum())
        num_drafts = int(num_draft_tokens_per_req.sum())
        if draft_budget == num_drafts:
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
        # so tightening cu_num_logits_np here would double-subtract capped
        # drafts and produce negative local logit counts on TP > 1.
        if draft_budget >= eligible_total:
            return num_non_draft_tokens + eligible_drafts, cu_num_logits_np

        # Distribute draft_budget evenly across eligible verification rows
        # without assigning drafts to capped-to-0 rows or exceeding any row cap.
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
        self, idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, AdmittedDraftCounts | None]:
        """The admitted draft counts are None unless copy_admitted_drafts_to_host
        is set and the budget binds; otherwise the host counts are already exact.
        """
        batch_budget, self._batch_budget = self._batch_budget, None
        assert batch_budget is not None
        eligible_drafts = batch_budget.eligible_drafts
        num_non_draft_tokens = batch_budget.num_non_draft_tokens
        draft_budget = batch_budget.draft_budget
        num_reqs = idx_mapping.shape[0]
        num_tokens = int(num_non_draft_tokens.sum()) + draft_budget
        if self._early_exit is not None:
            # This step's propose reads them.
            self._early_exit.set_stop_params(self._draft_stop_threshold, draft_budget)

        # Rank draft slots by survival probability and admit the best prefix.
        # capacities enters holding each request's valid draft count (the kernel
        # uses it to bound eligible slots) and leaves holding the admitted count.
        capacities = self._batch_draft_capacity[:num_reqs]
        eligible_total = int(eligible_drafts.sum())
        needs_gpu_ranking = 0 < draft_budget < eligible_total
        if draft_budget == 0:
            capacities.zero_()
        else:
            async_tensor_h2d(eligible_drafts, out=capacities)
            if needs_gpu_ranking:
                assign_draft_token_budget(
                    self._confidence_probs,
                    idx_mapping,
                    capacities,
                    draft_budget,
                    self._draft_survival,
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
            elif draft_budget < batch_budget.raw_total_drafts:
                # Every eligible draft was admitted without GPU ranking, so the
                # host already knows the exact per-request admitted counts.
                admitted_drafts = AdmittedDraftCounts.from_cpu(eligible_drafts)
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

    return AdaptiveVerificationManager(
        req_states,
        query_start_loc,
        num_bonus_tokens,
        max_total_logits=max_total_logits,
        copy_admitted_drafts_to_host=copy_admitted_drafts_to_host,
        max_concurrent_batches=vllm_config.max_concurrent_batches,
    )
