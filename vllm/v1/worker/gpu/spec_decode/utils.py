# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.async_utils import async_copy_to_np, new_d2h_stream, stream
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer
from vllm.v1.worker.gpu.input_batch import InputBatch


def max_num_tokens_after_draft_slots(
    max_num_tokens: int, num_reqs: int, max_num_new_slots_per_req: int
) -> int:
    """Return the input-token budget after reserving each request's draft slots."""
    return max_num_tokens - num_reqs * max_num_new_slots_per_req


def get_drafter_hidden_states(
    model: torch.nn.Module, hidden_states: torch.Tensor
) -> torch.Tensor:
    """Hidden states fed to the drafter.

    Targets such as DeepSeek V4 expose the pre-hc_head residual through
    get_mtp_target_hidden_states(). The buffer is sized at
    max_num_batched_tokens and only allocated for drafters that consume
    target hidden states, so None means "use the regular hidden states".
    """
    get_target_hidden_states = getattr(model, "get_mtp_target_hidden_states", None)
    if get_target_hidden_states is None:
        return hidden_states
    target_hidden_states = get_target_hidden_states()
    if target_hidden_states is None:
        return hidden_states
    return target_hidden_states[: hidden_states.shape[0]]


@triton.jit(do_not_specialize=["num_spec_tokens"])
def _commit_drafts_kernel(
    drafts_ptr,
    idx_mapping_ptr,
    draft_state_ptr,
    host_ptr,
    num_spec_tokens,
    DRAFT_ROW_STRIDE: tl.constexpr,
    DRAFT_COL_STRIDE: tl.constexpr,
    STATE_ROW_STRIDE: tl.constexpr,
    HOST_ROW_STRIDE: tl.constexpr,
    NUM_COLS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_COLS)
    active = cols < num_spec_tokens
    drafts = tl.load(
        drafts_ptr + row * DRAFT_ROW_STRIDE + cols * DRAFT_COL_STRIDE,
        mask=active,
        other=-1,
    )
    state_row = tl.load(idx_mapping_ptr + row)
    tl.store(
        draft_state_ptr + state_row * STATE_ROW_STRIDE + cols,
        drafts,
        mask=cols < NUM_COLS,
    )
    tl.store(host_ptr + row * HOST_ROW_STRIDE + cols, drafts, mask=active)


@dataclass(slots=True)
class _PendingCopy:
    # Cleared once synchronized, to skip redundant driver calls.
    event: torch.Event | None

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()
            self.event = None


@dataclass(slots=True)
class _HostRows:
    # One host row per request of the slot's current generation. Cleared once
    # the rows are materialized as lists; replaced by a snapshot when the slot
    # is recycled before the scheduler fetched them.
    rows: np.ndarray | None
    as_lists: list[list[int]] | None = None


@dataclass(slots=True)
class _UvaDraftSlot:
    buf: UvaBuffer
    event: torch.Event
    copy: _PendingCopy
    rows: _HostRows | None = None


class DraftTokensHandler:
    def __init__(self, device: torch.device | None = None, num_uva_slots: int = 3):
        self.device = device
        self._use_uva = is_uva_available() and current_platform.is_cuda_alike()
        self.copy_stream: torch.Stream | None = (
            None if self._use_uva else new_d2h_stream(device)
        )
        self._num_uva_slots = max(2, num_uva_slots)
        self._uva_slots: list[_UvaDraftSlot] = []
        self._uva_idx = 0

        # Latest drafts per live request: a row of a host buffer with its
        # copy's event (synced in get_draft_tokens), a materialized list, or
        # just the draft width when the scheduler doesn't need the token ids.
        self._draft_tokens_by_req: dict[
            str, tuple[_HostRows, int, _PendingCopy] | list[int] | int
        ] = {}
        # Requests whose drafts the scheduler will fetch for the latest step's
        # structured-output grammar bitmask; None means all requests.
        self._spec_decode_req_ids: Iterable[str] | None = None

    def _next_uva_slot(self, num_reqs: int, num_cols: int) -> _UvaDraftSlot:
        cap_reqs = 1 << (num_reqs - 1).bit_length()
        # Keep the row width exact: power-of-two padding would make every
        # [:, :num_cols] slice non-contiguous and prevent a vectorized copy.
        cap_cols = num_cols
        if not self._uva_slots:
            self._uva_slots = [
                _UvaDraftSlot(
                    buf=UvaBuffer((cap_reqs, cap_cols), dtype=torch.int32),
                    event=torch.Event(blocking=True, device=self.device),
                    copy=_PendingCopy(None),
                )
                for _ in range(self._num_uva_slots)
            ]

        slot = self._uva_slots[self._uva_idx]
        self._uva_idx = (self._uva_idx + 1) % len(self._uva_slots)
        slot.copy.wait()
        # Detach rows the scheduler never fetched (e.g. PP-paused) from the
        # host buffer that is about to be overwritten. In the common case
        # get_draft_tokens() already materialized them.
        if slot.rows is not None and slot.rows.rows is not None:
            slot.rows.rows = slot.rows.rows.copy()
        slot.rows = None

        cur_reqs, cur_cols = slot.buf.cpu.shape
        if num_reqs > cur_reqs or num_cols > cur_cols:
            slot.buf = UvaBuffer(
                (max(cur_reqs, cap_reqs), max(cur_cols, cap_cols)),
                dtype=torch.int32,
            )
        return slot

    def _publish_uva_drafts(
        self,
        slot: _UvaDraftSlot,
        req_ids: list[str],
        num_reqs: int,
        num_cols: int,
    ) -> None:
        slot.event.record(torch.accelerator.current_stream(self.device))
        slot.copy = _PendingCopy(slot.event)
        rows = _HostRows(slot.buf.np[:num_reqs, :num_cols])
        slot.rows = rows
        for idx, req_id in enumerate(req_ids):
            self._draft_tokens_by_req[req_id] = (rows, idx, slot.copy)

    def try_commit_drafts(
        self,
        input_batch: InputBatch,
        draft_tokens: torch.Tensor,
        draft_state: torch.Tensor,
        num_spec_tokens: int,
    ) -> bool:
        """Commit a structured batch's full-width proposal to request state and UVA."""
        num_reqs = input_batch.num_reqs
        num_cols = draft_state.shape[1]
        if (
            not self._use_uva
            or not HAS_TRITON
            or draft_tokens.device.type == "cpu"
            or num_reqs == 0
            or not 0 < num_spec_tokens <= num_cols
            or draft_tokens.shape != (num_reqs, num_cols)
        ):
            return False

        slot = self._next_uva_slot(num_reqs, num_spec_tokens)
        host = slot.buf.uva()
        _commit_drafts_kernel[(num_reqs,)](
            draft_tokens,
            input_batch.idx_mapping,
            draft_state,
            host,
            num_spec_tokens,
            DRAFT_ROW_STRIDE=draft_tokens.stride(0),
            DRAFT_COL_STRIDE=draft_tokens.stride(1),
            STATE_ROW_STRIDE=draft_state.stride(0),
            HOST_ROW_STRIDE=host.stride(0),
            NUM_COLS=num_cols,
            BLOCK_COLS=triton.next_power_of_2(num_cols),
            num_warps=1,
        )
        self._publish_uva_drafts(slot, input_batch.req_ids, num_reqs, num_spec_tokens)
        return True

    def begin_step(self, scheduler_output: SchedulerOutput) -> None:
        # get_draft_tokens is only called for the most recently executed
        # scheduler output.
        self._spec_decode_req_ids = (
            scheduler_output.scheduled_spec_decode_tokens.keys()
            if scheduler_output.has_structured_output_spec_decode
            else None
        )

    def set_draft_tokens(
        self, input_batch: InputBatch, draft_tokens: torch.Tensor
    ) -> None:
        if not input_batch.has_structured_output_reqs:
            # No draft token validation needs to be performed by
            # the scheduler for this batch. Record draft token widths only.
            num_draft_tokens = draft_tokens.shape[1]
            for req_id in input_batch.req_ids:
                self._draft_tokens_by_req[req_id] = num_draft_tokens
            return

        if self._use_uva and draft_tokens.device.type != "cpu":
            num_reqs, num_cols = draft_tokens.shape
            if num_reqs == 0 or num_cols == 0:
                for req_id in input_batch.req_ids:
                    self._draft_tokens_by_req[req_id] = []
                return

            slot = self._next_uva_slot(num_reqs, num_cols)
            # Copy directly into the UVA-mapped pinned host buffer on the
            # current stream, avoiding copy_stream and cross-stream waits.
            slot.buf.uva()[:num_reqs, :num_cols].copy_(draft_tokens)
            self._publish_uva_drafts(slot, input_batch.req_ids, num_reqs, num_cols)
            return

        # For spec decoding + structured outputs, we must transfer the
        # draft tokens back to the scheduler for grammar validation.
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        if self.copy_stream is None:
            self.copy_stream = new_d2h_stream(self.device)
        copy_event = torch.Event(blocking=True)
        current_stream = torch.accelerator.current_stream(self.device)
        self.copy_stream.wait_stream(current_stream)
        with stream(self.copy_stream, current_stream):
            draft_tokens_np = async_copy_to_np(draft_tokens)
            # draft_tokens is a temporary allocation on the main stream and read here on
            # copy_stream; without record_stream, the caching allocator may reuse its
            # memory before the async copy executes.
            draft_tokens.record_stream(self.copy_stream)
            copy_event.record()

        copy = _PendingCopy(copy_event)
        rows = _HostRows(draft_tokens_np)
        for idx, req_id in enumerate(input_batch.req_ids):
            self._draft_tokens_by_req[req_id] = (rows, idx, copy)

    def discard(self, req_id: str) -> None:
        self._draft_tokens_by_req.pop(req_id, None)

    def get_draft_tokens(self) -> DraftTokenIds | None:
        """Return the latest drafts needed for the current step's grammar bitmask.
        Requests without retained drafts are omitted.
        """
        drafts_by_req = self._draft_tokens_by_req
        req_ids = self._spec_decode_req_ids
        if req_ids is None:
            out_req_ids = list(drafts_by_req)
        else:
            out_req_ids = [req_id for req_id in req_ids if req_id in drafts_by_req]
        draft_token_ids: list[list[int]] = []
        for req_id in out_req_ids:
            drafts = drafts_by_req[req_id]
            if isinstance(drafts, int):
                # Construct placeholders from draft token width.
                draft_token_ids.append([-1] * drafts)
            elif isinstance(drafts, list):
                # Return a fresh copy so in-place scheduler mutations (e.g.
                # truncation or padding under single-process execution) cannot
                # corrupt retained drafts.
                draft_token_ids.append(drafts.copy())
            else:
                rows, idx, copy = drafts
                copy.wait()
                if rows.as_lists is None:
                    assert rows.rows is not None
                    # Convert the whole batch in one C-level call, then drop
                    # the reference to the live host buffer.
                    rows.as_lists = rows.rows.tolist()
                    rows.rows = None
                # The scheduler mutates returned lists in place.
                draft_token_ids.append(rows.as_lists[idx].copy())

        return DraftTokenIds(out_req_ids, draft_token_ids)


def get_parallel_drafting_token_id(hf_config) -> int:
    """Resolve the mask token id used for parallel drafting slots.

    Checks (in order): `dflash_config.mask_token_id`, top-level `mask_token_id`,
    `dspark_noise_token_id`, `pard_token`, `ptd_token_id`. Raises ValueError if
    none are present.
    """
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    if "mask_token_id" in dflash_config:
        return int(dflash_config["mask_token_id"])
    if getattr(hf_config, "mask_token_id", None) is not None:
        return int(hf_config.mask_token_id)
    if hasattr(hf_config, "dspark_noise_token_id"):
        return int(hf_config.dspark_noise_token_id)
    if hasattr(hf_config, "pard_token"):
        return int(hf_config.pard_token)
    if hasattr(hf_config, "ptd_token_id"):
        return int(hf_config.ptd_token_id)
    raise ValueError(
        "Model config must specify `dflash_config.mask_token_id`,"
        " `mask_token_id`, `dspark_noise_token_id`, `pard_token`, or"
        " `ptd_token_id` for parallel drafting."
    )
