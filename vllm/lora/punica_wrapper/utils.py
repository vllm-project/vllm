# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

if TYPE_CHECKING:
    # avoid circuit import
    from vllm.lora.layers import LoRAMapping

_LORA_MAPPING_BLOCK_SIZE = 256


def compute_meta(
    token_lora_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, bool]:
    """Get the information required for the sgmv kernel. With the  features:
    1. If consecutive requests in the batch use the same LoRA, this function
    will combine them into a single request, improving sgmv kernel inference
    performance.
    2. At the beginning of each prefill stage inference, recalculations are
    needed based on the input, but only once.
    """
    lora_indices_tensor, seq_length_tensor = torch.unique_consecutive(
        token_lora_tensor, return_counts=True
    )
    cum_result = torch.cumsum(seq_length_tensor, dim=0)
    b_seq_start_tensor = torch.zeros_like(seq_length_tensor)
    b_seq_start_tensor[1:].copy_(cum_result[:-1])
    max_length = seq_length_tensor.max().item()
    token_nums = seq_length_tensor.sum().item()
    batch_size = lora_indices_tensor.size(0)
    no_lora = False
    # -1 means no lora should be applied. Use `no_lora` to determine whether
    # the current step requires LoRA. If LoRA is not needed, the prefill stage
    # does not need to launch the triton kernel, which can improve performance
    if batch_size == 1 and lora_indices_tensor == -1:
        no_lora = True
    return (
        b_seq_start_tensor,
        seq_length_tensor,
        lora_indices_tensor,
        batch_size,
        max_length,
        token_nums,
        no_lora,
    )


def _map_lora_ids(
    mapping: "LoRAMapping",
    lora_index_to_id: list[int | None],
) -> tuple[list[int], list[int]]:
    lora_id_to_index = {
        lora_id: index
        for index, lora_id in enumerate(lora_index_to_id)
        if lora_id is not None
    }
    lora_indices = [lora_id_to_index[x] if x > 0 else -1 for x in mapping.index_mapping]
    prompt_mapping = [
        lora_id_to_index[x] if x > 0 else -1 for x in mapping.prompt_mapping
    ]
    return lora_indices, prompt_mapping


def convert_mapping(
    mapping: "LoRAMapping",
    lora_index_to_id: list[int | None],
    max_loras: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Converts LoRAMapping to index tensors.

    Args:
        mapping: LoRAMapping mapping rows in a batch to LoRA ids.
        lora_index_to_id: List mapping LoRA ids to LoRA indices.
        max_loras: Maximum number of LoRAs.
        device: Device the returned index tensors are created on.

    Returns:
        A tuple of tensors:
            base_indices: Tensor of shape [batch_size] mapping batch rows to
                LoRA indices.
            sampler_indices: Tensor of shape [batch_size] mapping requests to
                LoRA indices for sampler. For generation, this will be the
                same as base_indices. For prefill, this will map requests
                to LoRA indices.
            sampler_indices_padded: Tensor of shape [batch_size] mapping
                requests to LoRA indices for sampler with padding.
                Same as sampler_indices, but -1 is replaced with
                max_loras.
            embeddings_indices: Tensor of shape [batch_size] mapping
                rows in a batch to LoRA indices, with 0 for rows without LoRA.
            indices_len: List of lengths of the above tensors. It contains
                (base_indices, sampler_indices, sampler_indices_padded,
                embeddings_indices).

    """
    lora_indices, prompt_mapping = _map_lora_ids(mapping, lora_index_to_id)

    base_indices = async_tensor_h2d(lora_indices, device=device, dtype=torch.long)
    sampler_indices = async_tensor_h2d(prompt_mapping, device=device, dtype=torch.long)

    # Unmapped tokens (-1) map to slot 0 for embeddings_indices.
    embeddings_indices = base_indices.clamp_min(0)

    # Unmapped prompts (-1) map to max_loras - 1 in sampler_indices_padded.
    num_prompts = len(prompt_mapping)
    sampler_indices_padded = torch.where(
        sampler_indices == -1, max_loras - 1, sampler_indices
    )
    sampler_indices_padded = (
        torch.arange(0, num_prompts, device=device, dtype=torch.long)
        + sampler_indices_padded * num_prompts
    )

    indices_len = [
        len(lora_indices),
        num_prompts,
        num_prompts,
        len(lora_indices),
    ]
    return (
        base_indices,
        sampler_indices,
        sampler_indices_padded,
        embeddings_indices,
        indices_len,
    )


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=["num_tokens", "num_prompts", "max_loras"],
        do_not_specialize_on_alignment=[
            "token_lora_ptr",
            "embeddings_ptr",
            "sampler_ptr",
            "sampler_padded_ptr",
        ],
    )
    def _update_lora_mapping_kernel(
        src_ptr,
        token_lora_ptr,
        embeddings_ptr,
        sampler_ptr,
        sampler_padded_ptr,
        num_tokens,
        num_prompts,
        max_loras,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

        token_mask = offsets < num_tokens
        base_idx = tl.load(src_ptr + offsets, mask=token_mask, other=0)
        tl.store(token_lora_ptr + offsets, base_idx, mask=token_mask)
        tl.store(embeddings_ptr + offsets, tl.maximum(base_idx, 0), mask=token_mask)

        prompt_mask = offsets < num_prompts
        sampler_idx = tl.load(src_ptr + num_tokens + offsets, mask=prompt_mask, other=0)
        tl.store(sampler_ptr + offsets, sampler_idx, mask=prompt_mask)
        padded_lora = tl.where(sampler_idx == -1, max_loras - 1, sampler_idx)
        padded_idx = offsets.to(tl.int64) + padded_lora * num_prompts
        tl.store(sampler_padded_ptr + offsets, padded_idx, mask=prompt_mask)


class LoRAMappingUvaUploader:
    """Uploads LoRA mapping metadata via a UVA ring buffer and fused kernel.

    Avoids the H2D copy engine so small LoRA mapping updates do not stall
    behind large KV-cache restore transfers queued on another stream.
    """

    def __init__(
        self,
        max_num_batched_tokens: int,
        device: torch.device,
        max_concurrency: int = 4,
    ) -> None:
        device = torch.device(device)
        self.device = device
        device_idx = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        with torch.accelerator.device_index(device_idx):
            self._pool = UvaBufferPool(
                size=max(max_num_batched_tokens * 2, 1),
                dtype=torch.int64,
                max_concurrency=max_concurrency,
            )
        self._events: list[torch.cuda.Event | None] = [
            None
        ] * self._pool.max_concurrency
        self._slot = 0

    def update(
        self,
        mapping: "LoRAMapping",
        lora_index_to_id: list[int | None],
        max_loras: int,
        token_lora_indices: torch.Tensor,
        embeddings_indices: torch.Tensor,
        sampler_indices: torch.Tensor,
        sampler_indices_padded: torch.Tensor,
    ) -> list[int]:
        lora_indices, prompt_mapping = _map_lora_ids(mapping, lora_index_to_id)
        num_tokens = len(lora_indices)
        num_prompts = len(prompt_mapping)
        if num_tokens == 0 and num_prompts == 0:
            return [0, 0, 0, 0]

        assert token_lora_indices.is_contiguous()
        assert embeddings_indices.is_contiguous()
        assert sampler_indices.is_contiguous()
        assert sampler_indices_padded.is_contiguous()
        assert token_lora_indices.numel() >= num_tokens
        assert embeddings_indices.numel() >= num_tokens
        assert sampler_indices.numel() >= num_prompts
        assert sampler_indices_padded.numel() >= num_prompts

        slot = self._slot
        event = self._events[slot]
        if event is not None and not event.query():
            event.synchronize()

        with torch.accelerator.device_index(token_lora_indices.device.index):
            src_uva = self._pool.copy_to_uva(lora_indices + prompt_mapping)
            num_elems = max(num_tokens, num_prompts)
            grid = (triton.cdiv(num_elems, _LORA_MAPPING_BLOCK_SIZE),)
            _update_lora_mapping_kernel[grid](
                src_uva,
                token_lora_indices,
                embeddings_indices,
                sampler_indices,
                sampler_indices_padded,
                num_tokens,
                num_prompts,
                max_loras,
                BLOCK_SIZE=_LORA_MAPPING_BLOCK_SIZE,
            )
            if event is None:
                event = torch.cuda.Event()
                self._events[slot] = event
            event.record()

        self._slot = (slot + 1) % len(self._events)
        return [num_tokens, num_prompts, num_prompts, num_tokens]
