# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

if TYPE_CHECKING:
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.dp_utils import DPSyncState
    from vllm.v1.worker.gpu.states import RequestState


@triton.jit(do_not_specialize=["L"])
def _ngram_scan_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]  batch_idx -> req_state_idx
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    scratch_ptr,  # *int64  [B, scratch_stride]  (output)
    scratch_stride,
    L,  # int64 scalar (= max_model_len)
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    # Candidate match end positions lie in [MIN_N - 1, seq_len - 2].
    eligible_row = (num_sampled > 0) & (seq_len > MIN_N)

    scratch_off = b * scratch_stride + blk

    # Ineligible rows, and blocks fully past the last candidate match end
    # position, write 0 and exit.
    if not (eligible_row & (blk * BLOCK_L <= seq_len - 2)):
        tl.store(scratch_ptr + scratch_off, tl.zeros((), tl.int64))
        return

    row_off = req_state_idx * token_ids_stride

    # Match right-to-left from the end of the suffix (end_pos = pos + n - 1).
    # Any length-n match extends a length-(n-1) match at the same end_pos, so
    # this reduces O(MAX_N^2) loads to O(MAX_N) worst-case and ~1-2 loads in
    # practice via block-wide early exit once no lane matches.
    end_pos = blk * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
    match = end_pos <= seq_len - 2

    suf_val = tl.load(token_ids_ptr + row_off + seq_len - 1).to(tl.int32)
    tok = tl.load(
        token_ids_ptr + row_off + end_pos,
        mask=match,
        other=0,
    ).to(tl.int32)
    match = match & (tok == suf_val)
    match_len = match.to(tl.int64)

    k = 1
    while (k < MAX_N) and (tl.max(match.to(tl.int32), axis=0) != 0):
        tail_pos = seq_len - 1 - k
        src_pos = end_pos - k
        can_check = match & (src_pos >= 0) & (tail_pos >= 0)
        suf_val = tl.load(
            token_ids_ptr + row_off + tail_pos,
            mask=tail_pos >= 0,
            other=-1,
        ).to(tl.int32)
        tok = tl.load(
            token_ids_ptr + row_off + src_pos,
            mask=can_check,
            other=0,
        ).to(tl.int32)
        match = can_check & (tok == suf_val)
        match_len = tl.where(match, tl.cast(k + 1, tl.int64), match_len)
        k += 1

    # Pack (n, pos) so a single max yields longest-n, rightmost-pos.
    pos = end_pos - match_len + 1
    best_score = tl.where(match_len >= MIN_N, match_len * Lp1 + pos + 1, 0)
    block_best = tl.max(best_score, axis=0)
    tl.store(scratch_ptr + scratch_off, block_best)


@triton.jit(do_not_specialize=["L", "N_BLOCKS"])
def _ngram_finalize_kernel(
    token_ids_ptr,  # *int32  [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,  # *int64  [B]
    total_len_ptr,  # *int32  [max_num_reqs]
    num_sampled_ptr,  # *int32  [B]
    last_sampled_ptr,  # *int64  [max_num_reqs]
    scratch_ptr,  # *int64  [B, scratch_stride]
    scratch_stride,
    drafts_ptr,  # *int64  [B, K]  (output)
    L,
    N_BLOCKS,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    Lp1 = tl.cast(L, tl.int64) + 1
    NB = tl.cast(N_BLOCKS, tl.int64)

    req_state_idx = tl.load(idx_mapping_ptr + b).to(tl.int64)

    score = tl.zeros((), dtype=tl.int64)
    nb_iota = tl.arange(0, REDUCE_BLOCK).to(tl.int64)
    for off in range(0, N_BLOCKS, REDUCE_BLOCK):
        idx = off + nb_iota
        block_scores = tl.load(
            scratch_ptr + b * scratch_stride + idx,
            mask=idx < NB,
            other=0,
        )
        score = tl.maximum(score, tl.max(block_scores, axis=0))

    seq_len = tl.load(total_len_ptr + req_state_idx).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    last_tok = tl.load(last_sampled_ptr + req_state_idx)

    has_match = score > 0
    s1 = score - 1
    best_n = tl.where(has_match, s1 // Lp1, tl.zeros_like(s1))
    best_pos = tl.where(has_match, s1 - best_n * Lp1, tl.zeros_like(s1))
    draft_start = tl.where(has_match, best_pos + best_n, tl.zeros_like(s1))

    tokens_avail = tl.maximum(seq_len - draft_start, 0)
    write_ok = (num_sampled > 0) & has_match

    row_off = req_state_idx * token_ids_stride
    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_in_range = k_iota < K
    gather_idx = tl.minimum(draft_start + k_iota, tl.cast(L, tl.int64) - 1)
    slot_valid = (k_iota < tokens_avail) & write_ok & k_in_range
    gathered = tl.load(
        token_ids_ptr + row_off + gather_idx,
        mask=slot_valid,
        other=0,
    ).to(tl.int64)
    # Invalid slots fall back to the last sampled token; they are verified as
    # ordinary (rejectable) drafts, so the fill value only affects efficiency.
    out = tl.where(slot_valid, gathered, last_tok)
    tl.store(drafts_ptr + b * K + k_iota, out, mask=k_in_range)


class NgramGPUSpeculator(BaseSpeculator):
    """V2-compatible GPU n-gram speculator."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState,
    ):
        if not HAS_TRITON:
            raise RuntimeError("ngram_gpu speculative decoding requires Triton.")
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.prompt_lookup_min is not None, (
            "prompt_lookup_min must be configured for ngram_gpu"
        )
        assert spec.prompt_lookup_max is not None, (
            "prompt_lookup_max must be configured for ngram_gpu"
        )
        assert 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max

        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.speculative_config = spec
        self.num_speculative_steps: int = spec.num_speculative_tokens

        self.min_n: int = spec.prompt_lookup_min
        self.max_n: int = spec.prompt_lookup_max

        self.max_num_reqs: int = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len: int = vllm_config.model_config.max_model_len

        L = self.max_model_len
        if L >= 1024:
            self.block_l = 256
        elif L >= 256:
            self.block_l = 128
        elif L >= 64:
            self.block_l = 64
        else:
            self.block_l = max(16, triton.next_power_of_2(max(L, 1)))
        self.n_blocks = triton.cdiv(L, self.block_l)
        self.reduce_block = min(256, max(16, triton.next_power_of_2(self.n_blocks)))

        self.scratch = torch.zeros(
            (self.max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )
        # Batch-ordered draft output, scattered into RequestState.draft_tokens
        # by the model runner (same contract as the model-based speculators).
        self.drafts = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        del cudagraph_mode

    def capture(self) -> None:
        return None

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: DPSyncState | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if dummy_run or num_reqs == 0:
            return self.drafts[:num_reqs]

        req_states = self.req_states
        token_ids = req_states.all_token_ids.gpu
        idx_mapping = input_batch.idx_mapping

        # Bound the scan grid to the batch's CPU sequence-length upper bound so
        # short/medium sequences do not launch full max_model_len grids.
        # After post_update, total_len <= seq_lens_cpu_upper_bound + 1, so the
        # rightmost candidate end_pos (total_len - 2) is < seq_lens_cpu_upper_bound.
        seq_lens_ub = getattr(input_batch, "seq_lens_cpu_upper_bound", None)
        if seq_lens_ub is not None:
            max_cand_len = int(seq_lens_ub[:num_reqs].max())
            prefill_len_np = getattr(input_batch, "prefill_len_np", None)
            if prefill_len_np is not None:
                max_cand_len = max(max_cand_len, int(prefill_len_np[:num_reqs].max()))
            active_blocks = min(
                self.n_blocks, max(1, triton.cdiv(max_cand_len, self.block_l))
            )
        else:
            active_blocks = self.n_blocks

        _ngram_scan_kernel[(num_reqs, active_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.max_model_len,
            self.min_n,
            self.max_n,
            self.block_l,
            num_warps=4,
            num_stages=2,
        )

        _ngram_finalize_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            req_states.total_len.gpu,
            num_sampled,
            last_sampled.view(-1),
            self.scratch,
            self.scratch.stride(0),
            self.drafts,
            self.max_model_len,
            active_blocks,
            self.num_speculative_steps,
            max(1, triton.next_power_of_2(self.num_speculative_steps)),
            self.reduce_block,
            num_warps=2,
            num_stages=1,
        )
        return self.drafts[:num_reqs]
