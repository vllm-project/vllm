# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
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


@dataclass(slots=True)
class _PendingCopy:
    # Cleared once synchronized, to skip redundant driver calls.
    event: torch.Event | None

    def wait(self) -> None:
        if self.event is not None:
            self.event.synchronize()
            self.event = None


@triton.jit
def _write_draft_tokens_uva_kernel(
    src_ptr,
    src_stride,
    dst_ptr,
    dst_stride,
    num_cols,
    BLOCK_COLS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_COLS)
    mask = offs < num_cols
    vals = tl.load(src_ptr + row * src_stride + offs, mask=mask)
    tl.store(dst_ptr + row * dst_stride + offs, vals.to(tl.int32), mask=mask)


class _UvaDraftSlot:
    """One reusable UVA-mapped pinned host buffer slot for draft token writeback."""

    def __init__(
        self,
        max_reqs: int,
        max_cols: int,
        device: torch.device | None,
    ):
        self.max_reqs = max_reqs
        self.max_cols = max_cols
        self.buf = UvaBuffer((max_reqs, max_cols), dtype=torch.int32)
        self.event = torch.Event(blocking=True, device=device)
        self.copy = _PendingCopy(None)
        self.live_reqs: set[str] = set()


class DraftTokensHandler:
    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.copy_stream = new_d2h_stream(device)
        self._use_uva = is_uva_available() and current_platform.is_cuda_alike()
        self._uva_slots: list[_UvaDraftSlot] = []
        self._uva_next_idx = 0
        self._req_to_uva_slot: dict[str, _UvaDraftSlot] = {}

        # Latest drafts per live request: a row view into an async-copied
        # pinned array with its copy's event (synced in get_draft_tokens), or
        # just the draft width when the scheduler doesn't need the token ids.
        self._draft_tokens_by_req: dict[str, tuple[np.ndarray, _PendingCopy] | int] = {}
        # Requests whose drafts the scheduler will fetch for the latest step's
        # structured-output grammar bitmask; None means all requests.
        self._spec_decode_req_ids: Iterable[str] | None = None

    def _detach_req(self, req_id: str) -> None:
        slot = self._req_to_uva_slot.pop(req_id, None)
        if slot is not None:
            slot.live_reqs.discard(req_id)

    def _acquire_uva_slot(self, num_reqs: int, num_cols: int) -> _UvaDraftSlot:
        num_slots = len(self._uva_slots)
        # Pass 1: reuse a free slot whose previous GPU write has already retired.
        for offset in range(num_slots):
            idx = (self._uva_next_idx + offset) % num_slots
            slot = self._uva_slots[idx]
            if (
                not slot.live_reqs
                and slot.max_reqs >= num_reqs
                and slot.max_cols >= num_cols
                and slot.event.query()
            ):
                self._uva_next_idx = (idx + 1) % num_slots
                return slot

        # Pass 2: reclaim a completed slot whose remaining live requests were
        # paused across steps (e.g., under PP) by snapshotting their tiny rows.
        for offset in range(num_slots):
            idx = (self._uva_next_idx + offset) % num_slots
            slot = self._uva_slots[idx]
            if (
                slot.max_reqs >= num_reqs
                and slot.max_cols >= num_cols
                and slot.event.query()
            ):
                for rid in list(slot.live_reqs):
                    entry = self._draft_tokens_by_req.get(rid)
                    if isinstance(entry, tuple):
                        self._draft_tokens_by_req[rid] = (
                            entry[0].copy(),
                            _PendingCopy(None),
                        )
                    self._req_to_uva_slot.pop(rid, None)
                slot.live_reqs.clear()
                self._uva_next_idx = (idx + 1) % num_slots
                return slot

        # Allow lazy ring growth up to 3 slots so pipelined async decode steps
        # do not stall waiting on a single slot's in-flight GPU write.
        if num_slots >= 3:
            for offset in range(num_slots):
                idx = (self._uva_next_idx + offset) % num_slots
                slot = self._uva_slots[idx]
                if (
                    not slot.live_reqs
                    and slot.max_reqs >= num_reqs
                    and slot.max_cols >= num_cols
                ):
                    slot.event.synchronize()
                    self._uva_next_idx = (idx + 1) % num_slots
                    return slot

        cap_reqs = max(num_reqs, *(s.max_reqs for s in self._uva_slots), 0)
        cap_cols = max(num_cols, *(s.max_cols for s in self._uva_slots), 0)
        slot = _UvaDraftSlot(cap_reqs, cap_cols, self.device)
        self._uva_slots.append(slot)
        self._uva_next_idx = 0
        return slot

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
                self._detach_req(req_id)
                self._draft_tokens_by_req[req_id] = num_draft_tokens
            return

        for req_id in input_batch.req_ids:
            self._detach_req(req_id)

        if self._use_uva and draft_tokens.device.type != "cpu":
            num_reqs, num_cols = draft_tokens.shape
            if num_reqs == 0 or num_cols == 0:
                empty = np.empty(0, dtype=np.int32)
                done = _PendingCopy(None)
                for req_id in input_batch.req_ids:
                    self._draft_tokens_by_req[req_id] = (empty, done)
                return

            if draft_tokens.stride(1) != 1:
                draft_tokens = draft_tokens.contiguous()
            slot = self._acquire_uva_slot(num_reqs, num_cols)
            uva_dst = slot.buf.uva()
            _write_draft_tokens_uva_kernel[(num_reqs,)](
                draft_tokens,
                draft_tokens.stride(0),
                uva_dst,
                uva_dst.stride(0),
                num_cols,
                BLOCK_COLS=max(16, triton.next_power_of_2(num_cols)),
                num_warps=1,
            )
            current_stream = torch.accelerator.current_stream(self.device)
            slot.event.record(current_stream)
            slot.copy = _PendingCopy(slot.event)
            for req_id, row in zip(
                input_batch.req_ids, slot.buf.np[:num_reqs, :num_cols]
            ):
                self._draft_tokens_by_req[req_id] = (row, slot.copy)
                slot.live_reqs.add(req_id)
                self._req_to_uva_slot[req_id] = slot
            return

        # For spec decoding + structured outputs, we must transfer the
        # draft tokens back to the scheduler for grammar validation.
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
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
        for req_id, row in zip(input_batch.req_ids, draft_tokens_np):
            self._draft_tokens_by_req[req_id] = (row, copy)

    def discard(self, req_id: str) -> None:
        self._detach_req(req_id)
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
            else:
                ids, copy = drafts
                copy.wait()
                # Convert numpy view to list.
                draft_token_ids.append(ids.tolist())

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
