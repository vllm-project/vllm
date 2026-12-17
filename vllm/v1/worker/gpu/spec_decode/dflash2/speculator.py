# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.watermarking.spec_decode import DraftWatermarker
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.sample.sampler import Sampler


@triton.jit
def _nucleus_keep(scores, valid, temperature, top_p, BLOCK_K: tl.constexpr):
    """Keep mask of the top_p nucleus of softmax(scores / temperature).

    The nucleus is taken over the top-k selector candidates: that set is the
    support of the cached draft distribution, so the sampled and the cached q
    agree. It is computed inside the walk because the candidate row depends on
    the token chosen at the previous step, which the host-side
    ``apply_top_k_top_p`` over ``[rows, vocab]`` logits cannot see within the
    drafter's CUDA graph.

    A candidate is kept iff the probability mass strictly ahead of it, in
    descending order with ties broken by the lower index, is below top_p. The
    top candidate is always kept and the kept set is the smallest prefix whose
    mass reaches top_p.
    """
    t = tl.where(temperature > 0.0, temperature, 1.0)
    x = tl.where(valid, scores / t, float("-inf"))
    e = tl.where(valid, tl.exp(x - tl.max(x, axis=0)), 0.0)
    prob = e / tl.sum(e, axis=0)
    idx = tl.arange(0, BLOCK_K)
    p_i = prob[:, None]
    p_j = prob[None, :]
    ahead = (p_j > p_i) | ((p_j == p_i) & (idx[None, :] < idx[:, None]))
    mass_ahead = tl.sum(tl.where(ahead, p_j, 0.0), axis=1)
    return valid & (mass_ahead < top_p)


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    top_p_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    APPLY_TOP_P: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    if APPLY_TOP_P:
        top_p = tl.load(top_p_ptr + req_state, mask=valid, other=1.0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
        if APPLY_TOP_P:
            # Sample from, and cache, the nucleus the target verifies against.
            keep = _nucleus_keep(scores, mask & valid, temperature, top_p, BLOCK_K)
            use_top_p = (temperature != 0.0) & (top_p > 0.0) & (top_p < 1.0)
            scores = tl.where(use_top_p, tl.where(keep, scores, float("-inf")), scores)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        # sample_pos is the predicted token's position P. Sampling keys a draw
        # by the position before the sampled token, P-1.
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        _, index = gumbel_noised_argmax(
            scores,
            candidates,
            mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )

        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    cache_base = (row * num_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = (
        draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    )
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class CandidateSampler:
    """The shared DFlash2/LiLiCorr candidate walk and realized proposal cache."""

    def __init__(
        self, max_num_reqs: int, num_steps: int, top_k: int, device: torch.device
    ):
        self.num_steps = num_steps
        self.top_k = top_k
        self.scores = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.cached_candidate_ids = torch.zeros(
            self.scores.shape, dtype=torch.int64, device=device
        )

    def sample(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
        draft_watermarker: DraftWatermarker | None = None,
        top_p: torch.Tensor | None = None,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        if draft_logits is not None and draft_watermarker is not None:
            assert top_p is None, (
                "match_draft_top_p is not supported with draft watermarking"
            )
            draft_watermarker.sample_candidates(
                candidate_ids,
                scores.contiguous(),
                idx_mapping,
                temperature,
                seeds,
                sample_pos,
                draft_tokens,
                self.scores,
                use_fp64=use_fp64,
            )
        else:
            _selector_walk_kernel[(num_reqs,)](
                scores.contiguous(),
                candidate_ids,
                sample_pos,
                idx_mapping,
                temperature,
                top_p,
                seeds,
                draft_tokens,
                self.scores,
                num_steps=self.num_steps,
                top_k=self.top_k,
                BLOCK_K=triton.next_power_of_2(self.top_k),
                SAMPLE_PROBABILISTIC=draft_logits is not None,
                USE_FP64=use_fp64,
                APPLY_TOP_P=top_p is not None and draft_logits is not None,
                num_warps=1,
            )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )

    def _cache_draft_logits(
        self,
        candidate_ids: torch.Tensor,
        num_sample: int,
        idx_mapping: torch.Tensor,
        draft_logits: DraftLogitsCache,
    ) -> None:
        block_k = triton.next_power_of_2(self.top_k)
        _cache_draft_logits_kernel[(num_sample,)](
            draft_logits.values,
            self.cached_candidate_ids,
            candidate_ids,
            self.scores,
            idx_mapping,
            draft_logits.row_mapping,
            draft_logits.values.stride(0),
            draft_logits.values.stride(1),
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )


class DFlash2Speculator(DFlashSpeculator):
    _speculator_name = "DFlash2"
    _candidate_top_k_key = "selector_top_k"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_config = self.draft_model_config.hf_config.dflash_config
        self.top_k = int(draft_config[self._candidate_top_k_key])
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )
        self.top_p: torch.Tensor | None = None
        if self.speculative_config.match_draft_top_p:
            # Static buffer read by the drafter's CUDA graph; 1.0 masks nothing.
            self.top_p = torch.ones(
                self.max_num_reqs, dtype=torch.float32, device=device
            )

    def prepare_propose(
        self,
        input_batch: InputBatch,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        sampler: "Sampler",
    ) -> None:
        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)
        if self.top_p is not None:
            # Request-state indexed, like the temperature the walk reads.
            self.top_p.copy_(sampler.sampling_states.top_p.gpu)

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
            self.draft_watermarker,
            self.top_p,
        )
        if self.enable_adaptive_verification:
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _prepare_candidates(self, model_output, num_reqs):
        num_sample = num_reqs * self.num_speculative_steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(
            num_reqs, self.num_speculative_steps, -1
        )
        candidate_ids, unary_logits = self.model.compute_candidates(
            self.to_head_dtype(hidden_states.flatten(0, 1))
        )
        candidate_ids = candidate_ids.view(
            num_reqs, self.num_speculative_steps, self.top_k
        )
        scores = self._score_candidates(
            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states
        )
        return candidate_ids, scores

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs = candidate_ids.shape[0]
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        return self.model.model.candidate_selector(
            candidate_ids, unary_logits, hidden_states, anchor_token_ids
        )
