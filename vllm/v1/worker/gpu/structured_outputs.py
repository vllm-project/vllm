# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer
from vllm.v1.worker.gpu.input_batch import InputBatch

# Crossover threshold measured on H200 PCIe Gen5: for up to 64 bitmask rows
# (~1 MiB at 128k vocab), direct UVA reads eliminate H2D DMA + dual cross-stream
# wait overhead and reduce step latency. Above 64 rows, dedicated H2D DMA copy
# engine bandwidth outperforms SM-issued PCIe reads inside the Triton kernel.
_MAX_UVA_NUM_MASKS = 64


class _UvaGrammarSlot:
    """One ring slot of UVA-mapped pinned host buffers for zero-copy grammar
    bitmask reads by `_apply_grammar_bitmask_kernel`."""

    def __init__(
        self,
        max_num_logits: int,
        bitmask_cols: int,
        device: torch.device,
    ):
        self.bitmask = UvaBuffer((max_num_logits, bitmask_cols), dtype=torch.int32)
        self.logits_indices = UvaBuffer(max_num_logits, dtype=torch.int32)
        self.event = torch.Event(blocking=True, device=device)


class StructuredOutputsWorker:
    def __init__(
        self,
        max_num_logits: int,
        vocab_size: int,
        device: torch.device,
        mask_stride: int,
        num_uva_slots: int = 3,
    ):
        self.max_num_logits = max_num_logits
        self.bitmask_cols = cdiv(vocab_size, 32)
        self.device = device
        self.mask_stride = mask_stride
        self._num_uva_slots = max(2, num_uva_slots)
        self._uva_max_num_masks = min(max_num_logits, _MAX_UVA_NUM_MASKS)
        self._use_uva = is_uva_available() and current_platform.is_cuda_alike()
        # Lazily allocate UVA pinned ring buffers on first structured-output
        # request so workloads without grammar constraints pay zero host memory.
        self._uva_slots: list[_UvaGrammarSlot] = []
        self._uva_next_idx = 0

        # Non-UVA fallback buffers (e.g. Confidential Computing or oversized
        # batches); kept lazy when UVA is enabled to avoid unused VRAM.
        self.logits_indices: torch.Tensor | None = None
        self.grammar_bitmask: torch.Tensor | None = None
        self.copy_stream: torch.Stream | None = None
        if not self._use_uva:
            self._init_h2d_buffers()

    def _init_h2d_buffers(self) -> None:
        if self.logits_indices is None:
            self.logits_indices = torch.zeros(
                self.max_num_logits, dtype=torch.int32, device=self.device
            )
            self.grammar_bitmask = torch.zeros(
                (self.max_num_logits, self.bitmask_cols),
                dtype=torch.int32,
                device=self.device,
            )
            self.copy_stream = torch.Stream(self.device)

    def _acquire_uva_slot(self) -> _UvaGrammarSlot:
        if not self._uva_slots:
            self._uva_slots = [
                _UvaGrammarSlot(self._uva_max_num_masks, self.bitmask_cols, self.device)
                for _ in range(self._num_uva_slots)
            ]
        slot = self._uva_slots[self._uva_next_idx]
        self._uva_next_idx = (self._uva_next_idx + 1) % len(self._uva_slots)
        if not slot.event.query():
            slot.event.synchronize()
        return slot

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
    ) -> None:
        if not grammar_req_ids:
            return

        # Each grammar request owns `mask_stride` bitmask rows. Key them by
        # (request, position); the kernel skips positions beyond the device
        # cu_num_logits, which adaptive verification may trim.
        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        mapping = [
            req_id_to_idx[req_id] * self.mask_stride + position
            for req_id in grammar_req_ids
            for position in range(self.mask_stride)
        ]

        num_masks = grammar_bitmask.shape[0]
        assert num_masks == len(mapping)
        vocab_size = logits.shape[-1]
        grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))

        if (
            self._use_uva
            and num_masks <= self._uva_max_num_masks
            and grammar_bitmask.shape[1] == self.bitmask_cols
        ):
            slot = self._acquire_uva_slot()
            np.copyto(slot.bitmask.np[:num_masks], grammar_bitmask)
            slot.logits_indices.np[:num_masks] = mapping
            bitmask_uva = slot.bitmask.uva()
            _apply_grammar_bitmask_kernel[grid](
                logits,
                logits.stride(0),
                slot.logits_indices.uva(),
                input_batch.cu_num_logits,
                bitmask_uva,
                bitmask_uva.stride(0),
                vocab_size,
                MASK_STRIDE=self.mask_stride,
            )
            slot.event.record(torch.accelerator.current_stream(self.device))
            return

        self._init_h2d_buffers()
        assert (
            self.copy_stream is not None
            and self.grammar_bitmask is not None
            and self.logits_indices is not None
        )

        # Asynchronously copy the bitmask and mapping to GPU.
        current_stream = torch.accelerator.current_stream(self.device)
        use_preallocated = (
            num_masks <= self.max_num_logits
            and grammar_bitmask.shape[1] == self.bitmask_cols
        )
        with stream(self.copy_stream, current_stream):
            if use_preallocated:
                bitmask = async_tensor_h2d(
                    grammar_bitmask, out=self.grammar_bitmask[:num_masks]
                )
                logits_indices_cpu = torch.tensor(
                    mapping, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
                )
                logits_indices = self.logits_indices[: len(mapping)].copy_(
                    logits_indices_cpu, non_blocking=True
                )
            else:
                bitmask = async_tensor_h2d(
                    grammar_bitmask, device=self.device, dtype=torch.int32
                )
                logits_indices = async_tensor_h2d(
                    mapping, device=self.device, dtype=torch.int32
                )

        # Ensure all async copies are complete before launching the kernel.
        current_stream.wait_stream(self.copy_stream)

        _apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            MASK_STRIDE=self.mask_stride,
        )
        if not use_preallocated:
            bitmask.record_stream(current_stream)
            logits_indices.record_stream(current_stream)

        # Ensure the copy stream waits for the device tensors to finish being used
        # before it re-uses or deallocates them
        self.copy_stream.wait_stream(current_stream)


# Adapted from
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py
@triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    # Load the bitmask.
    block_id = tl.program_id(1)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < bitmask_stride,
    )
    # Unpack the bitmask.
    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)

    # Apply the bitmask to the logits.
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )
