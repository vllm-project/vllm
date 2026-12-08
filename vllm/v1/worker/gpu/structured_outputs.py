# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


class StructuredOutputsWorker:
    def __init__(
        self,
        max_num_logits: int,
        vocab_size: int,
        device: torch.device,
        mask_stride: int,
    ):
        # The kernel reads each bitmask word once, so it reads them over UVA.
        # Start at one row: the pools grow to the largest batch actually seen.
        self.logits_indices = UvaBufferPool(1, torch.int32)
        self.grammar_bitmask = UvaBufferPool((1, cdiv(vocab_size, 32)), torch.int32)
        self.mask_stride = mask_stride
        # DO NOT MERGE: unused, keeps the device allocations from before #71717.
        self._old_logits_indices = torch.zeros(
            max_num_logits, dtype=torch.int32, device=device
        )
        self._old_grammar_bitmask = torch.zeros(
            (max_num_logits, cdiv(vocab_size, 32)), dtype=torch.int32, device=device
        )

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
        logits_indices = self.logits_indices.copy_to_uva(mapping)
        bitmask = self.grammar_bitmask.copy_to_uva(grammar_bitmask)
        # DO NOT MERGE: compare with the address in a GPU memory access fault.
        logger.warning_once(
            "grammar bitmask: logits=%#x+%d logits_indices=%#x+%d bitmask=%#x+%d "
            "cu_num_logits=%#x num_masks=%d logits_shape=%s old_buffers=%#x,%#x",
            logits.data_ptr(),
            logits.numel() * logits.element_size(),
            logits_indices.data_ptr(),
            logits_indices.numel() * logits_indices.element_size(),
            bitmask.data_ptr(),
            bitmask.numel() * bitmask.element_size(),
            input_batch.cu_num_logits.data_ptr(),
            num_masks,
            tuple(logits.shape),
            self._old_logits_indices.data_ptr(),
            self._old_grammar_bitmask.data_ptr(),
        )
        # DO NOT MERGE: check what the GPU reads over UVA and where it writes.
        if not getattr(self, "_uva_checked", False):
            self._uva_checked = True
            seen_indices = logits_indices.clone().cpu()
            seen_bitmask = bitmask.clone().cpu()
            cu_num_logits = input_batch.cu_num_logits.cpu()
            expected = torch.tensor(mapping, dtype=torch.int32)
            req_idx = expected // self.mask_stride
            rows = cu_num_logits[req_idx.long()] + expected % self.mask_stride
            logger.warning(
                "grammar UVA check: indices_mismatch=%d bitmask_mismatch=%d "
                "rows=[%d, %d] logits_rows=%d cu_num_logits_len=%d",
                int((seen_indices != expected).sum()),
                int((seen_bitmask != torch.from_numpy(grammar_bitmask)).sum()),
                int(rows.min()),
                int(rows.max()),
                logits.shape[0],
                cu_num_logits.numel(),
            )

        vocab_size = logits.shape[-1]
        grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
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
