# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side execution metadata observation for GPU Model Runner V2.

Observers register once per worker or runner to receive per-dispatch metadata
for both target and speculative draft model passes, as well as speculative
verification and proposal lifecycle events.

Runtime contract:
* Disabled by default: when no observer is registered (or observation is
  suppressed for warmup/profiling/capture), callers check a single boolean
  flag (`enabled`) and perform no tensor copies, host transfers,
  synchronizations, or event allocations.
* All tensor fields in event metadata are borrowed, read-only views into
  runner/speculator buffers. Consumers that retain values past the callback
  must copy them before buffers are reused.
* Fused CUDA graph replays (e.g. fused multi-step draft decode or FULL
  multi-module MTP) cannot invoke Python hooks for internal steps; they report
  a single outer `forward_begin` dispatch with `draft_step=None` and
  `num_draft_steps` documenting the fused step count.
"""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.config.compilation import CUDAGraphMode

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

ExecutionEventKind = Literal["forward_begin", "verification_end", "proposal_end"]
ModelRole = Literal["target", "draft"]
ExecutionPhase = Literal[
    "target",
    "draft_prefill",
    "draft_decode",
    "draft_decode_fused",
    "draft_multi_step",
    "draft_query",
    "draft_extract_hidden_states",
]


@dataclass(frozen=True, slots=True)
class ForwardBeginMetadata:
    """Metadata for a single target or draft model forward dispatch.

    All tensor fields are borrowed, read-only views into runner or speculator
    buffers. For fused CUDA graphs covering multiple internal draft steps,
    `draft_step` is `None` and `num_draft_steps` records the step bound
    covered by the outer dispatch.
    """

    model_role: ModelRole
    mode: CUDAGraphMode
    phase: ExecutionPhase
    speculative_method: str | None
    draft_step: int | None
    num_reqs: int
    valid_rows: int
    total_rows: int
    request_ids: tuple[str, ...] | None
    input_ids: torch.Tensor | None
    inputs_embeds: torch.Tensor | None
    positions: torch.Tensor | None
    seq_lens: torch.Tensor | None
    query_offsets: torch.Tensor | None
    is_padding: torch.Tensor | None = None
    num_draft_steps: int | None = None


@dataclass(frozen=True, slots=True)
class VerificationEndMetadata:
    """Metadata emitted after target verification of an earlier proposal.

    Bonus-token semantics:
        `num_sampled` is MRV2's native per-request count of accepted tokens
        **including** the bonus/correction token sampled by the target model
        (`0` for non-final chunked-prefill rows; otherwise
        `accepted_draft_tokens + num_bonus_tokens`).
        `num_rejected` is MRV2's native per-request count of rejected draft
        tokens (`num_logits - num_sampled`; `0` for chunked-prefill rows).
        `acceptance_counts` aliases `num_sampled` directly without copying
        or launching a kernel; check `includes_bonus_token` and
        `num_bonus_tokens` to derive draft-only acceptance counts.
    """

    proposal_id: int | None
    request_proposal_ids: tuple[int | None, ...]
    request_ids: tuple[str, ...]
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    num_bonus_tokens: int
    includes_bonus_token: bool = True
    num_draft_tokens_per_req: tuple[int, ...] | None = None
    speculative_method: str | None = None

    @property
    def acceptance_counts(self) -> torch.Tensor:
        """Native per-request acceptance count tensor (includes bonus token)."""
        return self.num_sampled


@dataclass(frozen=True, slots=True)
class ProposalEndMetadata:
    """Metadata emitted once new speculative candidates are ready.

    `draft_tokens` is a borrowed `[num_reqs, num_spec_tokens]` view of the
    newly proposed candidate token IDs. `num_draft_tokens_per_req` holds
    per-request candidate lengths (a tuple of ints when uniform, or a borrowed
    tensor when variable such as early-exit, ngram, or suffix drafting).
    `tree_layout` is reserved for tree-based speculators (`None` for
    linear chains).
    """

    proposal_id: int
    request_ids: tuple[str, ...]
    draft_tokens: torch.Tensor
    num_draft_tokens_per_req: torch.Tensor | tuple[int, ...] | None = None
    tree_layout: Any | None = None
    speculative_method: str | None = None


ExecutionMetadata = ForwardBeginMetadata | VerificationEndMetadata | ProposalEndMetadata


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """Single observation event with a worker-local monotonic execution ID."""

    kind: ExecutionEventKind
    execution_id: int
    metadata: ExecutionMetadata


ExecutionObserver = Callable[[ExecutionEvent], None]


class ExecutionObserverHandle:
    """Removable handle returned by `register_execution_observer`."""

    __slots__ = ("_manager", "_token")

    def __init__(self, manager: "ExecutionObserverManager", token: int) -> None:
        self._manager: ExecutionObserverManager | None = manager
        self._token = token

    @property
    def active(self) -> bool:
        return self._manager is not None and self._token in self._manager._entries

    def remove(self) -> bool:
        """Unregister this observer. Idempotent; returns True if removed."""
        manager = self._manager
        if manager is None:
            return False
        self._manager = None
        return manager._remove_token(self._token)

    def __enter__(self) -> "ExecutionObserverHandle":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()


class ExecutionObserverManager:
    """Per-worker observer registry and event dispatcher.

    Hot-path callers should guard on the plain boolean attribute `enabled`
    before preparing arguments or invoking any `emit_*` method.
    """

    __slots__ = (
        "enabled",
        "has_pending_proposals",
        "_entries",
        "_observers",
        "_next_token",
        "_next_execution_id",
        "_next_proposal_id",
        "_suppress_depth",
        "_pending_proposal_id_by_req",
    )

    def __init__(self) -> None:
        self.enabled: bool = False
        self.has_pending_proposals: bool = False
        self._entries: dict[int, ExecutionObserver] = {}
        self._observers: tuple[ExecutionObserver, ...] = ()
        self._next_token: int = 0
        self._next_execution_id: int = 0
        self._next_proposal_id: int = 0
        self._suppress_depth: int = 0
        self._pending_proposal_id_by_req: dict[str, int] = {}

    def _refresh_enabled(self) -> None:
        self.enabled = bool(self._entries) and self._suppress_depth == 0

    def register(self, observer: ExecutionObserver) -> ExecutionObserverHandle:
        if not callable(observer):
            raise TypeError(
                f"Execution observer must be callable, got {type(observer).__name__}."
            )
        self._next_token += 1
        token = self._next_token
        self._entries[token] = observer
        self._observers = tuple(self._entries.values())
        self._refresh_enabled()
        return ExecutionObserverHandle(self, token)

    def _remove_token(self, token: int) -> bool:
        if token not in self._entries:
            return False
        del self._entries[token]
        self._observers = tuple(self._entries.values())
        self._refresh_enabled()
        return True

    def unregister(
        self, observer_or_handle: ExecutionObserver | ExecutionObserverHandle
    ) -> bool:
        if isinstance(observer_or_handle, ExecutionObserverHandle):
            return observer_or_handle.remove()
        tokens = [
            token for token, fn in self._entries.items() if fn == observer_or_handle
        ]
        if not tokens:
            return False
        for token in tokens:
            del self._entries[token]
        self._observers = tuple(self._entries.values())
        self._refresh_enabled()
        return True

    def clear(self) -> None:
        self._entries.clear()
        self._observers = ()
        self._pending_proposal_id_by_req.clear()
        self.has_pending_proposals = False
        self._refresh_enabled()

    @contextmanager
    def suppress(self) -> Generator[None]:
        """Temporarily suppress event emission (e.g. warmup, profiling, capture)."""
        self._suppress_depth += 1
        self.enabled = False
        try:
            yield
        finally:
            self._suppress_depth -= 1
            self._refresh_enabled()

    def on_request_removed(self, req_id: str) -> None:
        if self._pending_proposal_id_by_req.pop(req_id, None) is not None:
            self.has_pending_proposals = bool(self._pending_proposal_id_by_req)

    def _emit(self, kind: ExecutionEventKind, metadata: ExecutionMetadata) -> None:
        if not self.enabled:
            return
        self._next_execution_id += 1
        event = ExecutionEvent(
            kind=kind,
            execution_id=self._next_execution_id,
            metadata=metadata,
        )
        # Iterate over an immutable snapshot so callbacks may register or
        # unregister observers safely without mutating the active loop.
        for observer in self._observers:
            observer(event)

    def emit_forward_begin(
        self,
        *,
        model_role: ModelRole,
        mode: CUDAGraphMode,
        phase: ExecutionPhase,
        speculative_method: str | None,
        draft_step: int | None,
        num_reqs: int,
        valid_rows: int,
        total_rows: int,
        request_ids: tuple[str, ...] | None,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        positions: torch.Tensor | None,
        seq_lens: torch.Tensor | None,
        query_offsets: torch.Tensor | None,
        is_padding: torch.Tensor | None = None,
        num_draft_steps: int | None = None,
    ) -> None:
        if not self.enabled:
            return
        self._emit(
            "forward_begin",
            ForwardBeginMetadata(
                model_role=model_role,
                mode=mode,
                phase=phase,
                speculative_method=speculative_method,
                draft_step=draft_step,
                num_reqs=num_reqs,
                valid_rows=valid_rows,
                total_rows=total_rows,
                request_ids=request_ids,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                positions=positions,
                seq_lens=seq_lens,
                query_offsets=query_offsets,
                is_padding=is_padding,
                num_draft_steps=num_draft_steps,
            ),
        )

    def emit_target_forward_begin(
        self,
        *,
        input_batch: "InputBatch",
        model_inputs: dict[str, Any],
        mode: CUDAGraphMode,
        speculative_method: str | None,
    ) -> None:
        if not self.enabled:
            return
        self.emit_forward_begin(
            model_role="target",
            mode=mode,
            phase="target",
            speculative_method=speculative_method,
            draft_step=None,
            num_reqs=input_batch.num_reqs,
            valid_rows=input_batch.num_tokens,
            total_rows=input_batch.num_tokens_after_padding,
            request_ids=tuple(input_batch.req_ids),
            input_ids=model_inputs.get("input_ids"),
            inputs_embeds=model_inputs.get("inputs_embeds"),
            positions=model_inputs.get("positions"),
            seq_lens=input_batch.seq_lens,
            query_offsets=input_batch.query_start_loc,
            is_padding=input_batch.is_padding,
        )

    def emit_verification_end(
        self,
        *,
        input_batch: "InputBatch",
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        num_bonus_tokens: int,
        speculative_method: str | None,
    ) -> None:
        if not self.enabled:
            return
        request_ids = tuple(input_batch.req_ids)
        drafts_np = input_batch.num_draft_tokens_per_req
        num_draft_tokens_per_req = (
            tuple(int(n) for n in drafts_np) if drafts_np is not None else None
        )
        pending = self._pending_proposal_id_by_req
        req_proposal_ids: list[int | None] = []
        for idx, req_id in enumerate(request_ids):
            has_drafts = (
                num_draft_tokens_per_req is None or num_draft_tokens_per_req[idx] > 0
            )
            req_proposal_ids.append(pending.pop(req_id, None) if has_drafts else None)
        self.has_pending_proposals = bool(pending)

        unique_ids = {pid for pid in req_proposal_ids if pid is not None}
        proposal_id = next(iter(unique_ids)) if len(unique_ids) == 1 else None
        self._emit(
            "verification_end",
            VerificationEndMetadata(
                proposal_id=proposal_id,
                request_proposal_ids=tuple(req_proposal_ids),
                request_ids=request_ids,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                num_bonus_tokens=num_bonus_tokens,
                includes_bonus_token=True,
                num_draft_tokens_per_req=num_draft_tokens_per_req,
                speculative_method=speculative_method,
            ),
        )

    def emit_proposal_end(
        self,
        *,
        input_batch: "InputBatch",
        draft_tokens: torch.Tensor,
        num_drafted_per_req: torch.Tensor | None,
        speculative_method: str | None,
        tree_layout: Any | None = None,
    ) -> None:
        if not self.enabled:
            return
        self._next_proposal_id += 1
        proposal_id = self._next_proposal_id
        request_ids = tuple(input_batch.req_ids)
        for req_id in request_ids:
            self._pending_proposal_id_by_req[req_id] = proposal_id
        self.has_pending_proposals = bool(self._pending_proposal_id_by_req)

        if num_drafted_per_req is not None:
            per_req_lengths: torch.Tensor | tuple[int, ...] = num_drafted_per_req[
                input_batch.idx_mapping
            ]
        else:
            width = int(draft_tokens.shape[1]) if draft_tokens.ndim > 1 else 0
            per_req_lengths = (width,) * len(request_ids)

        self._emit(
            "proposal_end",
            ProposalEndMetadata(
                proposal_id=proposal_id,
                request_ids=request_ids,
                draft_tokens=draft_tokens,
                num_draft_tokens_per_req=per_req_lengths,
                tree_layout=tree_layout,
                speculative_method=speculative_method,
            ),
        )


class _NullExecutionObserver:
    """Stateless disabled sentinel for partially initialized runner instances."""

    __slots__ = ()

    enabled: bool = False
    has_pending_proposals: bool = False

    def suppress(self) -> AbstractContextManager[None]:
        return nullcontext()

    def on_request_removed(self, req_id: str) -> None:
        return None

    def clear(self) -> None:
        return None


NULL_EXECUTION_OBSERVER: Any = _NullExecutionObserver()
