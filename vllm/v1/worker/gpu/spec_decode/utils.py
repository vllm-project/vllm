# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.triton_utils import tl, triton
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu.async_utils import async_copy_to_np, new_d2h_stream, stream
from vllm.v1.worker.gpu.input_batch import InputBatch


def max_num_tokens_after_draft_slots(
    max_num_tokens: int, num_reqs: int, max_num_new_slots_per_req: int
) -> int:
    """Return the input-token budget after reserving each request's draft slots."""
    return max_num_tokens - num_reqs * max_num_new_slots_per_req


def get_draft_vllm_config(vllm_config: VllmConfig) -> VllmConfig:
    """The target's config with the parallelism of the draft's own layers."""
    spec = vllm_config.speculative_config
    assert spec is not None
    vllm_config = copy.copy(vllm_config)
    parallel_config = copy.copy(vllm_config.parallel_config)
    parallel_config.prefill_context_parallel_group_sizes = {}
    parallel_config.decode_context_parallel_group_sizes = {}
    if spec.draft_decode_context_parallel_size:
        parallel_config.decode_context_parallel_size = (
            spec.draft_decode_context_parallel_size
        )
    # Only MLA drafts with DCP inherit the target's TP group sizes.
    uses_dcp = parallel_config.decode_context_parallel_size > 1
    if not (uses_dcp and spec.draft_model_config.use_mla):
        parallel_config.tensor_parallel_group_sizes = {}
    vllm_config.parallel_config = parallel_config
    return vllm_config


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


class DraftTokensHandler:
    def __init__(self, device: torch.device | None = None):
        self.device = device
        self.copy_stream = new_d2h_stream(device)

        # Latest drafts per live request: a row view into an async-copied
        # pinned array with its copy's event (synced in get_draft_tokens), or
        # just the draft width when the scheduler doesn't need the token ids.
        self._draft_tokens_by_req: dict[str, tuple[np.ndarray, _PendingCopy] | int] = {}
        # Requests whose drafts the scheduler will fetch for the latest step's
        # structured-output grammar bitmask; None means all requests.
        self._spec_decode_req_ids: Iterable[str] | None = None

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


def get_num_drafted_and_verified(
    draft_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled: torch.Tensor,
    num_bonus_tokens: int,
    num_drafted_per_req: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drafted and verified draft tokens per request (int64). `draft_tokens`
    is a contiguous [slots, steps] tensor; -1 marks a slot without a draft.
    `num_drafted_per_req` (`BaseSpeculator.num_drafted_per_req`) caps the
    drafted count; a slot past the drafts still counts if verification
    accepted it."""
    num_reqs = idx_mapping.shape[0]
    num_drafted = torch.empty(num_reqs, dtype=torch.int64, device=draft_tokens.device)
    num_verified = torch.empty_like(num_drafted)
    if num_reqs == 0:
        return num_drafted, num_verified
    _drafted_verified_kernel[(num_reqs,)](
        num_drafted,
        num_verified,
        draft_tokens,
        draft_tokens.stride(0),
        draft_tokens.shape[0],
        draft_tokens.shape[1],
        idx_mapping,
        cu_num_logits,
        num_sampled,
        num_bonus_tokens,
        draft_tokens if num_drafted_per_req is None else num_drafted_per_req,
        HAS_NUM_DRAFTED=num_drafted_per_req is not None,
        BLOCK=triton.next_power_of_2(draft_tokens.shape[1]),
        num_warps=1,
    )
    return num_drafted, num_verified


@triton.jit
def _drafted_verified_kernel(
    num_drafted_ptr,
    num_verified_ptr,
    draft_ptr,
    draft_stride,
    num_slots,
    num_steps,
    idx_mapping_ptr,
    cu_ptr,
    num_sampled_ptr,
    num_bonus,
    num_drafted_per_req_ptr,
    HAS_NUM_DRAFTED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    q = tl.program_id(0)
    slot = tl.load(idx_mapping_ptr + q).to(tl.int64)
    slot = tl.where(slot < 0, slot + num_slots, slot)  # as tensor indexing
    k = tl.arange(0, BLOCK)
    d = tl.load(draft_ptr + slot * draft_stride + k, mask=k < num_steps, other=-1)
    drafted = tl.sum((d != -1).to(tl.int64), axis=0)
    if HAS_NUM_DRAFTED:
        accepted = tl.load(num_sampled_ptr + q).to(tl.int64) - num_bonus
        cap = tl.load(num_drafted_per_req_ptr + slot).to(tl.int64)
        drafted = tl.minimum(drafted, tl.maximum(cap, accepted))
    in_fwd = (tl.load(cu_ptr + q + 1) - tl.load(cu_ptr + q) - num_bonus).to(tl.int64)
    tl.store(num_drafted_ptr + q, drafted)
    tl.store(num_verified_ptr + q, tl.minimum(in_fwd, drafted))
