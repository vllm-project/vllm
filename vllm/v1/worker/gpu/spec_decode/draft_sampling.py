# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample import topk_topp_triton
from vllm.v1.worker.gpu.sample.states import SamplingStates
from vllm.v1.worker.gpu.sample.topk_topp_sampler import apply_top_k_top_p


class DraftSamplingMask:
    """Compute the top-k and top-p cut on draft-temperature-scaled logits.

    Set excluded pre-temperature logits to -inf for both sampling and caching.
    """

    def __init__(
        self,
        max_num_reqs: int,
        vocab_size: int,
        target_vocab_size: int,
        device: torch.device,
    ):
        # Keep these addresses stable across CUDA graph replays.
        self.top_k = torch.full(
            (max_num_reqs,), vocab_size, dtype=torch.int32, device=device
        )
        self.top_p = torch.ones(max_num_reqs, dtype=torch.float32, device=device)
        self.target_vocab_size = target_vocab_size
        # Include the filter's scratch memory in profiling and warmup.
        self.enabled = True
        self.graph_workspaces: dict[int, dict[str, torch.Tensor]] = {}
        topk_topp_triton.reserve_workspace(device, max_num_reqs, vocab_size)

    def prepare(self, sampling_states: SamplingStates, req_indices: np.ndarray) -> None:
        """Refresh request slots before each proposal."""
        self.enabled = bool(
            np.any(
                (sampling_states.draft_temperature.np[req_indices] != 0)
                & (
                    (
                        sampling_states.top_k.np[req_indices]
                        != sampling_states.vocab_size
                    )
                    | (sampling_states.top_p.np[req_indices] < 1.0)
                )
            )
        )
        # The sampler rotates its UVA buffers between steps.
        self.top_k.copy_(sampling_states.top_k.gpu, non_blocking=True)
        self.top_p.copy_(sampling_states.top_p.gpu, non_blocking=True)

    def apply(
        self,
        logits: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
    ) -> None:
        capturing = current_platform.is_current_stream_capturing()
        if not (self.enabled or capturing):
            return

        num_rows, vocab_size = logits.shape
        if not topk_topp_triton.is_supported(vocab_size):
            return
        if capturing:
            # Other sampler calls can grow the shared workspace after capture.
            workspace = topk_topp_triton.buffers(
                logits.device, min(num_rows, topk_topp_triton.MAX_ROWS), vocab_size
            )
            self.graph_workspaces[id(workspace)] = workspace

        scaled = torch.empty_like(
            logits, dtype=torch.float32, memory_format=torch.contiguous_format
        )
        row_k = self.top_k.new_empty(num_rows)
        row_p = self.top_p.new_empty(num_rows)
        grid = (num_rows, triton.cdiv(vocab_size, 4096))
        args = (
            idx_mapping,
            temperature,
            self.top_k,
            self.top_p,
            row_k,
            row_p,
            vocab_size,
            self.target_vocab_size,
            *logits.stride(),
        )
        _draft_mask_kernel[grid](
            logits, scaled, *args, BLOCK_SIZE=4096, WRITE_MASK=False
        )
        scaled = apply_top_k_top_p(scaled, row_k, row_p)
        _draft_mask_kernel[grid](
            logits, scaled, *args, BLOCK_SIZE=4096, WRITE_MASK=True
        )


@triton.jit
def _draft_mask_kernel(
    logits,
    scaled,
    idx_mapping,
    temperature,
    top_k,
    top_p,
    row_k,
    row_p,
    vocab_size,
    target_vocab_size,
    row_stride,
    vocab_stride,
    BLOCK_SIZE: tl.constexpr,
    WRITE_MASK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    req = tl.load(idx_mapping + row)
    temp = tl.load(temperature + req, mask=req >= 0, other=0.0)
    k = tl.load(top_k + req, mask=temp != 0.0, other=target_vocab_size)
    k = tl.where(k >= target_vocab_size, vocab_size, k)
    p = tl.load(top_p + req, mask=temp != 0.0, other=1.0)
    if not WRITE_MASK and block == 0:
        tl.store(row_k + row, k)
        tl.store(row_p + row, p)

    # The Triton filter leaves skipped rows untouched, so they need no logit I/O.
    if (k < vocab_size) | (p < 1.0):
        cols = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        valid = cols < vocab_size
        logits_ptr = logits + row * row_stride + cols * vocab_stride
        scaled_ptr = scaled + row * vocab_size + cols
        if WRITE_MASK:
            value = tl.load(scaled_ptr, mask=valid, other=0.0)
            tl.store(logits_ptr, -float("inf"), mask=valid & (value == -float("inf")))
        else:
            value = tl.load(logits_ptr, mask=valid, other=0.0).to(tl.float32)
            tl.store(scaled_ptr, value / temp, mask=valid)
