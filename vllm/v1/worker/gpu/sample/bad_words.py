# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class BadWordsState(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        max_num_reqs = req_states.max_num_reqs
        device = req_states.device

        max_total_tokens = envs.VLLM_MAX_BAD_WORDS_TOTAL_TOKENS
        max_num_bad_words = envs.VLLM_MAX_NUM_BAD_WORDS
        # flattened bad word tokens: [max_num_reqs, VLLM_MAX_BAD_WORDS_TOTAL_TOKENS]
        self.bad_word_token_ids = StagedWriteTensor(
            (max_num_reqs, max_total_tokens), dtype=torch.int32, device=device
        )
        # cumulative offsets of bad words: [max_num_reqs, VLLM_MAX_NUM_BAD_WORDS + 1]
        self.bad_word_offsets = StagedWriteTensor(
            (max_num_reqs, max_num_bad_words + 1), dtype=torch.int32, device=device
        )
        # number of bad words per request
        self.num_bad_words = UvaBackedTensor(max_num_reqs, dtype=torch.int32)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        bad_words_token_ids = sampling_params.bad_words_token_ids
        if not bad_words_token_ids:
            self.num_bad_words.np[req_idx] = 0
            return False

        num_bad_words = len(bad_words_token_ids)
        max_num_bad_words = envs.VLLM_MAX_NUM_BAD_WORDS
        if num_bad_words > max_num_bad_words:
            raise ValueError(
                f"Too many bad words: {num_bad_words}. "
                f"The max number is {max_num_bad_words}."
            )

        # Flatten bad words and compute offsets
        flattened_tokens: list[int] = []
        offsets: list[int] = [0]
        for bad_word in bad_words_token_ids:
            flattened_tokens.extend(bad_word)
            offsets.append(len(flattened_tokens))

        max_total_tokens = envs.VLLM_MAX_BAD_WORDS_TOTAL_TOKENS
        if len(flattened_tokens) > max_total_tokens:
            raise ValueError(
                f"Too many total bad word tokens: {len(flattened_tokens)}. "
                f"The max is {max_total_tokens}."
            )

        # Stage writes
        self.bad_word_token_ids.stage_write(req_idx, 0, flattened_tokens)
        self.bad_word_offsets.stage_write(req_idx, 0, offsets)
        self.num_bad_words.np[req_idx] = num_bad_words
        return True

    def apply_staged_writes(self) -> None:
        self.num_bad_words.copy_to_uva()
        self.bad_word_token_ids.apply_write()
        self.bad_word_offsets.apply_write()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        max_num_bad_words = int(self.num_bad_words.np[ctx.idx_mapping_np].max())
        if max_num_bad_words == 0:
            # No request uses bad words. Skip the kernel launch.
            return logits

        apply_bad_words(
            logits,
            ctx.expanded_idx_mapping,
            self.bad_word_token_ids.gpu,
            self.bad_word_offsets.gpu,
            self.num_bad_words.gpu,
            self.req_states.all_token_ids.gpu,
            self.req_states.prompt_len.gpu,
            self.req_states.total_len.gpu,
            ctx.input_ids,
            ctx.expanded_local_pos,
            max_num_bad_words,
        )
        return logits


@triton.jit
def _bad_words_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    bad_word_token_ids_ptr,
    bad_word_token_ids_stride,
    bad_word_offsets_ptr,
    bad_word_offsets_stride,
    num_bad_words_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    input_ids_ptr,
    expanded_local_pos_ptr,
    BLOCK_WORDS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    word_start = tl.program_id(1) * BLOCK_WORDS

    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    num_bad_words = tl.load(num_bad_words_ptr + req_state_idx)

    if word_start >= num_bad_words:
        return

    pos = tl.load(expanded_local_pos_ptr + token_idx)

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    total_len = tl.load(total_len_ptr + req_state_idx)
    output_len = total_len - prompt_len
    effective_len = output_len + pos

    bd_offsets_base = bad_word_offsets_ptr + req_state_idx * bad_word_offsets_stride
    bd_tokens_base = bad_word_token_ids_ptr + req_state_idx * bad_word_token_ids_stride
    output_base = all_token_ids_ptr + req_state_idx * all_token_ids_stride + prompt_len

    word = word_start + tl.arange(0, BLOCK_WORDS)
    valid = word < num_bad_words
    start = tl.load(bd_offsets_base + word, mask=valid, other=0)
    end = tl.load(bd_offsets_base + word + 1, mask=valid, other=0)
    prefix_len = end - start - 1
    match = valid & (prefix_len <= effective_len)

    # All words compare against the same suffix of the generated history.
    distance = 0
    while tl.max(tl.where(match, prefix_len, 0), axis=0) > distance:
        steps = distance + tl.arange(0, BLOCK_TOKENS)
        actual_pos = effective_len - 1 - steps
        committed = (actual_pos >= 0) & (actual_pos < output_len)
        actual = tl.load(output_base + actual_pos, mask=committed, other=0)
        draft = tl.load(
            input_ids_ptr + token_idx - steps,
            mask=actual_pos >= output_len,
            other=0,
        )
        actual = tl.where(committed, actual, draft)
        pending = match[:, None] & (steps[None, :] < prefix_len[:, None])
        expected = tl.load(
            bd_tokens_base + end[:, None] - 2 - steps[None, :],
            mask=pending,
            other=0,
        )
        mismatch = pending & (expected != actual[None, :])
        match &= tl.max(mismatch.to(tl.int32), axis=1) == 0
        distance += BLOCK_TOKENS

    last_token = tl.load(bd_tokens_base + end - 1, mask=match, other=0)
    tl.store(
        logits_ptr + token_idx * logits_stride + last_token, -float("inf"), mask=match
    )


def apply_bad_words(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    bad_word_token_ids: torch.Tensor,
    bad_word_offsets: torch.Tensor,
    num_bad_words: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    input_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    max_num_bad_words: int,
) -> None:
    num_tokens = logits.shape[0]
    block_words = min(triton.next_power_of_2(max_num_bad_words), 128)
    _bad_words_kernel[(num_tokens, triton.cdiv(max_num_bad_words, block_words))](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        bad_word_token_ids,
        bad_word_token_ids.stride(0),
        bad_word_offsets,
        bad_word_offsets.stride(0),
        num_bad_words,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        input_ids,
        expanded_local_pos,
        BLOCK_WORDS=block_words,
        BLOCK_TOKENS=8,
        num_warps=4,
    )
