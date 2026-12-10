# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import deque
from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton


@dataclass
class ExpertLoadModelState:
    storage: torch.Tensor
    current_buffer: torch.Tensor
    current: torch.Tensor
    history_storage: torch.Tensor | None
    history_buffer: torch.Tensor | None
    history: torch.Tensor | None
    active_width: int


class ExpertLoadState:
    """Own expert-load pass counters and their shared rolling history."""

    def __init__(
        self,
        device: torch.device,
        history_size: int,
        *,
        policy_window_size: int = 0,
        trace_window_size: int = 0,
    ):
        self.device = device
        self.history_size = history_size
        self.history_step = 0
        self.policy_window_size = policy_window_size
        self.trace_window_size = trace_window_size
        assert history_size >= policy_window_size + trace_window_size
        self.scheduler_step = 0
        self._policy_rows: deque[int] = deque()
        self._trace_rows: deque[tuple[int, int]] = deque()
        self._policy_claims: set[int] = set()
        self._trace_claims: set[int] = set()
        # EPLB retains its last N recorded samples. Traces expire by scheduler
        # step. A dummy step can advance rearrangement without adding a policy
        # sample, leaving older policy rows live. The shared ring can interleave
        # these rows with trace-only rows, so a trailing slice is insufficient.
        self.policy_eligibility = (
            torch.zeros(history_size, dtype=torch.bool)
            if policy_window_size and history_size > policy_window_size
            else None
        )
        self.models: list[ExpertLoadModelState] = []

    def add_model(
        self,
        num_layers: int,
        active_width: int,
        capacity: int | None = None,
        *,
        separate_history: bool = False,
    ) -> ExpertLoadModelState:
        capacity = capacity or active_width
        assert active_width <= capacity
        combined_history = capacity == active_width and not separate_history
        current_size = num_layers * capacity
        history_size = self.history_size * num_layers * active_width
        storage = torch.zeros(
            current_size + (history_size if combined_history else 0),
            dtype=torch.int32,
            device=self.device,
        )
        current_buffer = storage[:current_size].view(num_layers, capacity)
        if not self.history_size:
            history_storage = None
        elif combined_history:
            history_storage = storage[current_size:]
        else:
            history_storage = torch.zeros(
                history_size, dtype=torch.int32, device=self.device
            )
        history_buffer = (
            history_storage.view(self.history_size, num_layers, active_width)
            if history_storage is not None
            else None
        )
        model_state = ExpertLoadModelState(
            storage=storage,
            current_buffer=current_buffer,
            current=current_buffer[:, :active_width],
            history_storage=history_storage,
            history_buffer=history_buffer,
            history=history_buffer,
            active_width=active_width,
        )
        self.models.append(model_state)
        return model_state

    def set_active_width(
        self,
        model_state: ExpertLoadModelState,
        width: int,
        *,
        preserve_history: bool = False,
    ) -> None:
        assert width <= model_state.current_buffer.shape[1]
        model_state.current = model_state.current_buffer[:, :width]
        if width != model_state.active_width and self.history_size:
            history_storage = torch.zeros(
                self.history_size * model_state.current_buffer.shape[0] * width,
                dtype=torch.int32,
                device=self.device,
            )
            history_buffer = history_storage.view(
                self.history_size, model_state.current_buffer.shape[0], width
            )
            if preserve_history and model_state.history_buffer is not None:
                retained_width = min(model_state.active_width, width)
                history_buffer[:, :, :retained_width].copy_(
                    model_state.history_buffer[:, :, :retained_width]
                )
            if model_state.history_storage is not None:
                model_state.history_storage.zero_()
            model_state.history_storage = history_storage
            model_state.history_buffer = history_buffer
        model_state.history = model_state.history_buffer
        model_state.active_width = width

    def advance_step(self) -> None:
        self.scheduler_step += 1
        if not self.trace_window_size:
            return
        first_retained_step = self.scheduler_step - self.trace_window_size + 1
        while self._trace_rows and self._trace_rows[0][0] < first_retained_step:
            _, row = self._trace_rows.popleft()
            self._trace_claims.remove(row)

    def commit_step(
        self,
        *,
        policy_record: bool,
        trace_record: bool,
        clear_current: bool,
    ) -> int | None:
        row = None
        if (policy_record or trace_record) and self.history_size:
            policy_capacity = min(self.policy_window_size, self.history_size)
            while (
                policy_record
                and policy_capacity
                and len(self._policy_rows) >= (policy_capacity)
            ):
                expired_row = self._policy_rows.popleft()
                self._policy_claims.remove(expired_row)
                if self.policy_eligibility is not None:
                    self.policy_eligibility[expired_row] = False
            candidate = self.history_step
            if (
                candidate not in self._policy_claims
                and candidate not in self._trace_claims
            ):
                row = candidate
            else:
                row = next(
                    (
                        (candidate + offset) % self.history_size
                        for offset in range(1, self.history_size)
                        if (candidate + offset) % self.history_size
                        not in self._policy_claims
                        and (candidate + offset) % self.history_size
                        not in self._trace_claims
                    ),
                    None,
                )
            if row is None:
                raise RuntimeError("Expert-load history has no reclaimable slot")
            for model_state in self.models:
                assert model_state.history is not None
                model_state.history[row].copy_(model_state.current)
            if self.policy_eligibility is not None:
                self.policy_eligibility[row] = policy_record
            if policy_record and self.policy_window_size:
                self._policy_rows.append(row)
                self._policy_claims.add(row)
            if trace_record and self.trace_window_size:
                self._trace_rows.append((self.scheduler_step, row))
                self._trace_claims.add(row)
            self.history_step = (row + 1) % self.history_size
        if clear_current:
            self.clear_current()
        return row

    def clear_current(self) -> None:
        for model_state in self.models:
            model_state.current.zero_()

    def clear_model_current(self, model_state: ExpertLoadModelState) -> None:
        model_state.current.zero_()

    def reset(self, *, preserve_policy_history: bool = False) -> None:
        if preserve_policy_history:
            for model_state in self.models:
                model_state.current_buffer.zero_()
            trace_only_rows = self._trace_claims - self._policy_claims
            for model_state in self.models:
                for row in trace_only_rows:
                    assert model_state.history is not None
                    model_state.history[row].zero_()
            if self.policy_eligibility is not None:
                for row in trace_only_rows:
                    self.policy_eligibility[row] = False
            self.scheduler_step = 0
            self._trace_rows.clear()
            self._trace_claims.clear()
            return
        for model_state in self.models:
            model_state.storage.zero_()
            if (
                model_state.history_storage is not None
                and model_state.history_storage.untyped_storage().data_ptr()
                != model_state.storage.data_ptr()
            ):
                model_state.history_storage.zero_()
        if self.policy_eligibility is not None:
            self.policy_eligibility.zero_()
        self.history_step = 0
        self.scheduler_step = 0
        self._policy_rows.clear()
        self._trace_rows.clear()
        self._policy_claims.clear()
        self._trace_claims.clear()


def _is_capturing_or_compiling() -> bool:
    return (
        torch.compiler.is_compiling()
        or torch.accelerator.current_stream().is_capturing()
    )


@triton.jit
def record_physical_expert_load(
    expert_ids,
    token_ids,
    mask,
    counts,
    num_valid_tokens,
    global_to_physical,
    START,
    END,
    TOKEN_OFFSET,
    HAS_MAP: tl.constexpr,
    NUM_LOGICAL_EXPERTS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    num_valid = tl.load(num_valid_tokens)
    if NUM_LOGICAL_EXPERTS >= 0:
        logical_id_valid = expert_ids < NUM_LOGICAL_EXPERTS
    else:
        logical_id_valid = expert_ids < NUM_EXPERTS
    logical_valid = (
        mask
        & (token_ids >= START)
        & (token_ids < END)
        & (token_ids - START + TOKEN_OFFSET < num_valid)
        & (expert_ids >= 0)
        & logical_id_valid
    )
    if HAS_MAP:
        safe_ids = tl.where(logical_valid, expert_ids, 0).to(tl.int32)
        physical_ids = tl.load(
            global_to_physical + safe_ids, mask=logical_valid, other=-1
        )
    else:
        physical_ids = expert_ids
    valid = logical_valid & (physical_ids >= 0) & (physical_ids < NUM_EXPERTS)
    # Aggregate within the CTA before atomics, especially for skewed decode.
    # Triton 3.7.1 can wrap out-of-range inputs into valid bins: exclude lanes
    # with an explicit mask, not an out-of-range sentinel value.
    histogram = tl.histogram(physical_ids.to(tl.int32), NUM_BINS, mask=valid)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(
        counts + bins,
        histogram.to(counts.dtype.element_ty),
        mask=(bins < NUM_EXPERTS) & (histogram != 0),
        sem="relaxed",
    )


@triton.jit(do_not_specialize=["NUM_TOKENS", "START", "END", "TOKEN_OFFSET"])
def _record_expert_load(
    ids,
    counts,
    num_valid_tokens,
    global_to_physical,
    NUM_TOKENS,
    TOP_K: tl.constexpr,
    STRIDE_TOKEN: tl.constexpr,
    STRIDE_EXPERT: tl.constexpr,
    START,
    END,
    TOKEN_OFFSET,
    NUM_EXPERTS: tl.constexpr,
    NUM_BINS: tl.constexpr,
    HAS_MAP: tl.constexpr = False,
    NUM_LOGICAL_EXPERTS: tl.constexpr = -1,
    BLOCK_SIZE: tl.constexpr = 256,
    record_enabled=None,
    HAS_GATE: tl.constexpr = False,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tokens = offsets // TOP_K
    mask = tokens < NUM_TOKENS
    if HAS_GATE:
        mask = mask & tl.load(record_enabled)
    experts = tl.load(
        ids + tokens * STRIDE_TOKEN + (offsets % TOP_K) * STRIDE_EXPERT,
        mask=mask,
        other=-1,
    )
    record_physical_expert_load(
        experts,
        tokens,
        mask,
        counts,
        num_valid_tokens,
        global_to_physical,
        START,
        END,
        TOKEN_OFFSET,
        HAS_MAP,
        NUM_LOGICAL_EXPERTS,
        NUM_EXPERTS,
        NUM_BINS,
    )


@triton.jit
def finish_expert_load_iteration(
    counts,
    summary,
    trace,
    SIZE: tl.constexpr,
    TRACE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LATEST: tl.constexpr = False,
    CLEAR_COUNTS: tl.constexpr = True,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < SIZE
    values = tl.load(counts + offsets, mask=mask, other=0)
    old = tl.load(summary + offsets, mask=mask, other=0)
    values = values.to(summary.dtype.element_ty)
    tl.store(summary + offsets, values if LATEST else old + values, mask=mask)
    if TRACE:
        tl.store(trace + offsets, values.to(trace.dtype.element_ty), mask=mask)
    if CLEAR_COUNTS:
        tl.store(counts + offsets, 0, mask=mask)


@triton.jit(do_not_specialize=["num_steps", "start_row"])
def copy_expert_load_trace_window(
    history,
    trace,
    num_steps,
    start_row,
    NUM_VALUES: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_steps * NUM_VALUES
    rows = offsets // NUM_VALUES
    values = offsets % NUM_VALUES
    source_rows = (start_row + rows) % WINDOW_SIZE
    counts = tl.load(history + source_rows * NUM_VALUES + values, mask=mask, other=0)
    tl.store(trace + offsets, counts, mask=mask)


def owned_token_span(
    num_rows: int,
    dp_rank: int,
    tp_rank: int,
    sp_size: int,
    naive_dispatch: bool,
    dp_sizes: list[int] | None,
    shard_sizes: list[int] | None,
    *,
    pcp_rank: int = 0,
    pcp_size: int = 1,
    ubatch_token_offset: int = 0,
) -> tuple[int, int, int]:
    """Return router row bounds and the corresponding local token offset.

    Replicated routing is reported on TP rank zero only. Gathered DP/PCP
    routing selects the source PCP chunk, including its SP shards. DCP copies
    contribute their physical assignments. The ubatch offset maps current DBO
    rows back to the full batch's valid-token count.
    """
    if naive_dispatch:
        if dp_sizes is None:
            if sp_size != 1 or pcp_size != 1:
                raise ValueError("Expert-load SP dispatch requires DP metadata")
            return (0, num_rows, ubatch_token_offset) if tp_rank == 0 else (0, 0, 0)
        if not dp_sizes:
            raise ValueError("Expert-load dispatch metadata has no DP shards")
        sizes = shard_sizes if shard_sizes is not None else dp_sizes
        if sum(sizes) != num_rows:
            raise ValueError("Expert-load routing rows do not match dispatch metadata")
        if len(sizes) % len(dp_sizes):
            raise ValueError("Expert-load dispatch metadata has an invalid shard count")
        shards_per_dp = len(sizes) // len(dp_sizes)
        if pcp_size > 1:
            if pcp_rank >= pcp_size or shards_per_dp % pcp_size:
                raise ValueError("Expert-load PCP dispatch metadata is inconsistent")
            shards_per_pcp = shards_per_dp // pcp_size
            if shards_per_pcp != sp_size:
                raise ValueError("Expert-load PCP dispatch metadata is inconsistent")
            if tp_rank != 0:
                return 0, 0, 0
            first_shard = dp_rank * shards_per_dp + pcp_rank * shards_per_pcp
            start = sum(sizes[:first_shard])
            end = sum(sizes[: first_shard + shards_per_pcp])
            return start, end, ubatch_token_offset
        if tp_rank != 0:
            return 0, 0, 0
        start = sum(sizes[: dp_rank * shards_per_dp])
        return start, start + dp_sizes[dp_rank], ubatch_token_offset
    if sp_size > 1:
        return 0, num_rows, tp_rank * num_rows + ubatch_token_offset
    return (0, num_rows, ubatch_token_offset) if tp_rank == 0 else (0, 0, 0)


@dataclass
class ExpertLoadLayer:
    counts: torch.Tensor
    num_valid_tokens: torch.Tensor
    dp_rank: int
    tp_rank: int
    sp_size: int
    naive_dispatch: bool
    global_to_physical: torch.Tensor | None = None
    record_enabled: torch.Tensor | None = None
    recording_enabled: bool = True
    pcp_rank: int = 0
    pcp_size: int = 1
    top_k: int = 1

    def token_span(self, topk_ids: torch.Tensor) -> tuple[int, int, int]:
        from vllm.forward_context import get_forward_context
        from vllm.v1.worker.ubatching import dbo_current_ubatch_token_offset

        metadata = get_forward_context().dp_metadata if self.naive_dispatch else None
        return owned_token_span(
            topk_ids.shape[0],
            self.dp_rank,
            self.tp_rank,
            self.sp_size,
            self.naive_dispatch,
            metadata.num_tokens_across_dp_list if metadata else None,
            metadata.local_sizes if metadata else None,
            pcp_rank=self.pcp_rank,
            pcp_size=self.pcp_size,
            ubatch_token_offset=dbo_current_ubatch_token_offset(),
        )

    def _record(
        self, topk_ids: torch.Tensor, start: int, end: int, offset: int
    ) -> None:
        _record_expert_load[(triton.cdiv(topk_ids.numel(), 256),)](
            topk_ids,
            self.counts,
            self.num_valid_tokens,
            self.global_to_physical,
            topk_ids.shape[0],
            topk_ids.shape[1],
            topk_ids.stride(0),
            topk_ids.stride(1),
            start,
            end,
            offset,
            self.counts.numel(),
            triton.next_power_of_2(self.counts.numel()),
            HAS_MAP=self.global_to_physical is not None,
            NUM_LOGICAL_EXPERTS=(
                self.global_to_physical.numel()
                if self.global_to_physical is not None
                else self.counts.numel()
            ),
            BLOCK_SIZE=256,
            record_enabled=self.record_enabled,
            HAS_GATE=self.record_enabled is not None,
        )

    def warmup(self) -> None:
        for dtype in (torch.int32, torch.int64):
            topk_ids = torch.zeros(
                (1, self.top_k), dtype=dtype, device=self.counts.device
            )
            self._record(topk_ids, 0, 1, 0)

    def record(self, topk_ids: torch.Tensor) -> None:
        if topk_ids.numel() == 0:
            return
        if not self.recording_enabled and not _is_capturing_or_compiling():
            return
        start, end, offset = self.token_span(topk_ids)
        self._record(topk_ids, start, end, offset)
