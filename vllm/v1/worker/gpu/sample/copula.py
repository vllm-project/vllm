# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-side multi-lane independent sampling for Copula (`copula_mode="independent"`)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.gumbel import (
    _gumbel_combine_kernel,
    gumbel_noised_argmax,
)

_DRAW_CHUNK_SIZE = 32


@dataclass(slots=True)
class CopulaBatchPlan:
    batch_indices: list[int]
    req_indices: list[int]
    draw_offsets: list[int]
    follower_seeds: np.ndarray
    max_draws_per_req: int


@dataclass(slots=True)
class CopulaSamplerOutput:
    req_batch_indices: list[int]
    draw_offsets: list[int]
    sampled_token_ids: torch.Tensor


class CopulaSamplerState:
    """Tracks per-request follower seed lists on the GPU worker."""

    def __init__(self) -> None:
        self._req_follower_seeds: dict[int, np.ndarray] = {}

    def set_follower_seeds(self, req_idx: int, seeds: list[int]) -> None:
        if not seeds:
            self._req_follower_seeds.pop(req_idx, None)
        else:
            self._req_follower_seeds[req_idx] = np.asarray(seeds, dtype=np.int64)

    def remove_request(self, req_idx: int) -> None:
        if self._req_follower_seeds:
            self._req_follower_seeds.pop(req_idx, None)

    def has_active_requests(self, idx_mapping_np: np.ndarray) -> bool:
        active = self._req_follower_seeds
        return bool(active) and any(int(i) in active for i in idx_mapping_np)

    def prepare_batch(self, idx_mapping_np: np.ndarray) -> CopulaBatchPlan | None:
        active = self._req_follower_seeds
        if not active:
            return None

        batch_indices: list[int] = []
        req_indices: list[int] = []
        draw_offsets = [0]
        seed_chunks: list[np.ndarray] = []
        max_draws = 0
        for batch_idx, req_idx_raw in enumerate(idx_mapping_np):
            req_idx = int(req_idx_raw)
            if (seeds := active.get(req_idx)) is None:
                continue
            batch_indices.append(batch_idx)
            req_indices.append(req_idx)
            seed_chunks.append(seeds)
            draw_offsets.append(draw_offsets[-1] + len(seeds))
            max_draws = max(max_draws, len(seeds))

        if not batch_indices:
            return None
        follower_seeds = (
            seed_chunks[0] if len(seed_chunks) == 1 else np.concatenate(seed_chunks)
        )
        return CopulaBatchPlan(
            batch_indices, req_indices, draw_offsets, follower_seeds, max_draws
        )

    def sample(
        self,
        processed_logits: torch.Tensor,
        plan: CopulaBatchPlan,
        temperature: torch.Tensor,
        pos: torch.Tensor,
        *,
        use_fp64: bool = False,
    ) -> CopulaSamplerOutput:
        sampled = gumbel_multi_sample(
            processed_logits, plan, temperature, pos, use_fp64=use_fp64
        )
        return CopulaSamplerOutput(plan.batch_indices, plan.draw_offsets, sampled)


@triton.jit
def _copula_gumbel_sample_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    logits_ptr,
    logits_stride,
    row_indices_ptr,
    req_indices_ptr,
    draw_offsets_ptr,
    follower_seeds_ptr,
    pos_ptr,
    temp_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    DRAW_CHUNK: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    chunk_idx = tl.program_id(2)

    start = tl.load(draw_offsets_ptr + m)
    end = tl.load(draw_offsets_ptr + m + 1)
    chunk_start = start + chunk_idx * DRAW_CHUNK
    if chunk_start >= end:
        return
    chunk_end = tl.minimum(chunk_start + DRAW_CHUNK, end)

    row = tl.load(row_indices_ptr + m).to(tl.int64)
    req_state_idx = tl.load(req_indices_ptr + m).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    pos = tl.load(pos_ptr + row)

    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(
        logits_ptr + row * logits_stride + block, mask=mask, other=float("-inf")
    ).to(tl.float32)

    for d in range(chunk_start, chunk_end):
        d64 = tl.cast(d, tl.int64)
        seed = tl.load(follower_seeds_ptr + d64)
        value, idx = gumbel_noised_argmax(
            logits,
            block,
            mask,
            seed,
            pos,
            temp,
            IS_DRAFTING=False,
            USE_FP64=USE_FP64,
            APPLY_TEMPERATURE=False,
        )
        token_id = block_idx * BLOCK_SIZE + idx
        tl.store(local_argmax_ptr + d64 * local_argmax_stride + block_idx, token_id)
        tl.store(local_max_ptr + d64 * local_max_stride + block_idx, value)


def gumbel_multi_sample(
    processed_logits: torch.Tensor,
    plan: CopulaBatchPlan,
    temperature: torch.Tensor,
    pos: torch.Tensor,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Draw independent Gumbel-max samples for all planned follower lanes."""
    device = processed_logits.device
    vocab_size = processed_logits.shape[1]
    total_draws = plan.draw_offsets[-1]
    block_size = 1024
    num_blocks = triton.cdiv(vocab_size, block_size)

    local_argmax = processed_logits.new_empty(
        total_draws, num_blocks, dtype=torch.int64
    )
    local_max = processed_logits.new_empty(
        total_draws, num_blocks, dtype=torch.float64 if use_fp64 else torch.float32
    )
    _copula_gumbel_sample_kernel[
        (
            len(plan.batch_indices),
            num_blocks,
            triton.cdiv(plan.max_draws_per_req, _DRAW_CHUNK_SIZE),
        )
    ](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        processed_logits,
        processed_logits.stride(0),
        async_tensor_h2d(plan.batch_indices, device=device, dtype=torch.int32),
        async_tensor_h2d(plan.req_indices, device=device, dtype=torch.int32),
        async_tensor_h2d(plan.draw_offsets, device=device, dtype=torch.int32),
        async_tensor_h2d(plan.follower_seeds, device=device, dtype=torch.int64),
        pos.contiguous(),
        temperature,
        vocab_size,
        BLOCK_SIZE=block_size,
        DRAW_CHUNK=_DRAW_CHUNK_SIZE,
        USE_FP64=use_fp64,
    )

    sampled = processed_logits.new_empty(total_draws, dtype=torch.int64)
    _gumbel_combine_kernel[(total_draws,)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        sampled,
        num_blocks,
        PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
    )
    return sampled
