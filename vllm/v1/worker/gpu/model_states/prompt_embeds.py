# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque

import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_pin_memory_available, is_uva_available
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.input_batch import InputBatch

TOKEN_BLOCK = 16


class PromptEmbedsState:
    """State for user-provided prompt embeddings.

    Embeddings stay in pinned host memory that the GPU reads through UVA (or
    are copied to the GPU without UVA). A per-request pointer table lets a
    single triton kernel overlay all scheduled prompt-embeds rows onto
    `inputs_embeds` each step, with no python loops or per-request H2D copies.

    `free_after_prefill` drops a request's embeddings once its prompt is
    computed. It must not be set when recomputing failed KV loads, which can
    roll a running request back into its prompt.
    """

    def __init__(
        self,
        max_num_reqs: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
        free_after_prefill: bool,
    ):
        self.hidden_size = hidden_size
        self.free_after_prefill = free_after_prefill
        self.dtype = dtype
        self.device = device

        # UVA is also reported as available on CPU, which cannot pin memory.
        self.use_uva = (
            device.type != "cpu" and is_pin_memory_available() and is_uva_available()
        )
        # req_id -> (embeds, is_token_ids mask or None). Holds the references
        # that keep the pointer table below valid.
        self.tensors: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}
        # The pinned host allocator doesn't see the kernel's reads, so removed
        # tensors are kept until the last kernel that may read them is done.
        self.last_apply_event: torch.Event | None = None
        self.pending_free: deque[tuple[torch.Event, tuple]] = deque()

        # Indexed by req_state index. Stale entries after removal are
        # harmless: add_request rewrites all fields for every index it claims.
        self.embeds_ptrs = UvaBackedTensor(max_num_reqs, dtype=torch.uint64)
        self.mask_ptrs = UvaBackedTensor(max_num_reqs, dtype=torch.uint64)
        self.embeds_lens = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self._embeds_ptrs_gpu = torch.zeros(
            max_num_reqs, dtype=torch.uint64, device=device
        )
        self._mask_ptrs_gpu = torch.zeros(
            max_num_reqs, dtype=torch.uint64, device=device
        )
        self._embeds_lens_gpu = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )
        self._dirty = False

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self.remove_request(new_req_data.req_id)
        prompt_embeds = new_req_data.prompt_embeds
        if prompt_embeds is None or len(prompt_embeds) == 0:
            if self.embeds_lens.np[req_index] != 0:
                self.embeds_lens.np[req_index] = 0
                self._dirty = True
            return

        embeds = self._device_readable(prompt_embeds, self.dtype)
        is_token_ids = new_req_data.prompt_is_token_ids
        mask = None
        if is_token_ids is not None:
            mask = self._device_readable(torch.tensor(is_token_ids), torch.uint8)
        self.tensors[new_req_data.req_id] = (embeds, mask)
        # Pointers to where prompt position 0 would be: the kernel reads only
        # positions from num_computed_tokens on, none below the offset.
        offset = new_req_data.prompt_embeds_offset
        row_bytes = embeds.stride(0) * embeds.element_size()
        self.embeds_ptrs.np[req_index] = embeds.data_ptr() - offset * row_bytes
        self.mask_ptrs.np[req_index] = 0 if mask is None else mask.data_ptr() - offset
        self.embeds_lens.np[req_index] = offset + embeds.shape[0]
        self._dirty = True

    def _device_readable(self, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if not self.use_uva:
            return async_tensor_h2d(x, device=self.device, dtype=dtype).contiguous()
        if not (x.is_pinned() and x.dtype == dtype and x.is_contiguous()):
            x = torch.empty(x.shape, dtype=dtype, pin_memory=True).copy_(x)
        return current_platform.get_accelerator_view_from_cpu_tensor(x)

    def _drain_pending_free(self) -> None:
        while self.pending_free and self.pending_free[0][0].query():
            self.pending_free.popleft()

    def remove_request(self, req_id: str) -> None:
        self._drain_pending_free()
        tensors = self.tensors.pop(req_id, None)
        event = self.last_apply_event
        if tensors is not None and event is not None and not event.query():
            self.pending_free.append((event, tensors))

    def apply_staged_writes(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        # The stream orders table updates after any queued draft overlay.
        self._embeds_ptrs_gpu.copy_(self.embeds_ptrs.copy_to_uva(), non_blocking=True)
        self._mask_ptrs_gpu.copy_(self.mask_ptrs.copy_to_uva(), non_blocking=True)
        self._embeds_lens_gpu.copy_(self.embeds_lens.copy_to_uva(), non_blocking=True)

    def apply(
        self,
        input_batch: InputBatch,
        inputs_embeds: torch.Tensor,
        draft_lookahead: int = 0,
        defer_free: bool = False,
    ) -> None:
        """Overlay prompt embeddings onto `inputs_embeds` for the batch."""
        self._drain_pending_free()
        if not self.tensors or input_batch.num_tokens == 0:
            return
        # The kernel reinterprets raw source pointers as inputs_embeds' dtype.
        assert inputs_embeds.dtype == self.dtype
        assert inputs_embeds.shape[-1] == self.hidden_size
        num_reqs = input_batch.num_reqs
        max_query_len = int(input_batch.num_scheduled_tokens.max())
        grid = (num_reqs, triton.cdiv(max_query_len, TOKEN_BLOCK))
        _apply_prompt_embeds_kernel[grid](
            inputs_embeds,
            inputs_embeds.stride(0),
            self._embeds_ptrs_gpu,
            self._mask_ptrs_gpu,
            self._embeds_lens_gpu,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.seq_lens,
            self.hidden_size,
            draft_lookahead=draft_lookahead,
            TOKEN_BLOCK=TOKEN_BLOCK,
            BLOCK_SIZE=1024,
        )
        self.last_apply_event = torch.Event()
        self.last_apply_event.record()
        if self.free_after_prefill and not defer_free:
            self.free_finished_prefills(input_batch)

    def free_finished_prefills(self, input_batch: InputBatch) -> None:
        if not self.free_after_prefill or not self.tensors:
            return
        num_reqs = input_batch.num_reqs
        idx_mapping = input_batch.idx_mapping_np[:num_reqs]
        ends = (
            input_batch.num_computed_tokens_np[:num_reqs]
            + input_batch.num_scheduled_tokens[:num_reqs]
        )
        embeds_lens = self.embeds_lens.np[idx_mapping]
        for i in np.flatnonzero((embeds_lens > 0) & (ends >= embeds_lens)):
            self.remove_request(input_batch.req_ids[i])
            self.embeds_lens.np[idx_mapping[i]] = 0
            self._dirty = True


@triton.jit
def _apply_prompt_embeds_kernel(
    inputs_embeds_ptr,
    inputs_embeds_stride,
    embeds_ptrs_ptr,  # uint64 [max_num_reqs], device-readable pointers
    mask_ptrs_ptr,  # uint64 [max_num_reqs], 0 = no is-token-ids mask
    embeds_lens_ptr,  # int32 [max_num_reqs], prompt-embeds end position
    idx_mapping_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    hidden_size: tl.constexpr,
    draft_lookahead: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    embeds_len = tl.load(embeds_lens_ptr + req_state_idx)
    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + batch_idx)
    start_pos = seq_len - query_len + draft_lookahead
    if start_pos >= embeds_len:
        return
    num_rows = tl.minimum(query_len, embeds_len - start_pos)

    t_start = tl.program_id(1) * TOKEN_BLOCK
    if t_start >= num_rows:
        return

    src_ptr = tl.load(embeds_ptrs_ptr + req_state_idx).to(
        tl.pointer_type(inputs_embeds_ptr.dtype.element_ty)
    )
    mask_int = tl.load(mask_ptrs_ptr + req_state_idx)
    mask_ptr = mask_int.to(tl.pointer_type(tl.int8))

    for t_offset in tl.static_range(TOKEN_BLOCK):
        t = t_start + t_offset
        if t < num_rows:
            src_row = (start_pos + t).to(tl.int64)
            is_token_id = 0
            if mask_int != 0:
                is_token_id = tl.load(mask_ptr + src_row).to(tl.int32)
            if is_token_id == 0:
                dst_row = (query_start + t).to(tl.int64)
                for h in tl.range(0, hidden_size, BLOCK_SIZE):
                    offs = h + tl.arange(0, BLOCK_SIZE)
                    h_mask = offs < hidden_size
                    row = tl.load(src_ptr + src_row * hidden_size + offs, mask=h_mask)
                    tl.store(
                        inputs_embeds_ptr + dst_row * inputs_embeds_stride + offs,
                        row,
                        mask=h_mask,
                    )
