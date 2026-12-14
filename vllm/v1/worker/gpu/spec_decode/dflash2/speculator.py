# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.watermarking.spec_decode import DraftWatermarker
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)


@triton.jit
def _selector_walk_kernel(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float64 if USE_FP64 else tl.float32)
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
def _fused_score_walk_kernel(
    predecessor_ptr,
    successor_ptr,
    candidate_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    anchor_stride,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """Fuse DFlash2 edge scoring and sequential walk without materializing
    the [B, K, TOP_K, TOP_K] edge matrix."""
    row = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    k_mask = k < TOP_K

    req_state = tl.load(req_state_ptr + row * NUM_STEPS)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)

    prev_token = tl.load(anchor_ptr + row * anchor_stride, mask=valid, other=0).to(
        tl.int64
    )
    prev_token = tl.minimum(tl.maximum(0, prev_token), vocab_size - 1)

    if SINGLE_TILE:
        r = tl.arange(0, BLOCK_R)
        r_mask = r < RANK
        flat0 = row * NUM_STEPS
        cand = tl.load(
            candidate_ptr + flat0 * TOP_K + k,
            mask=k_mask & valid,
            other=0,
        ).to(tl.int64)
        succ = tl.load(
            successor_ptr + cand[:, None] * RANK + r[None, :],
            mask=k_mask[:, None] & r_mask[None, :] & valid,
            other=0.0,
        )

    for step in tl.static_range(NUM_STEPS):
        flat = row * NUM_STEPS + step
        cand_base = flat * TOP_K
        unary = tl.load(
            unary_ptr + cand_base + k,
            mask=k_mask & valid,
            other=0.0,
        ).to(tl.float32)

        if SINGLE_TILE:
            hidden = tl.load(
                hidden_ptr + flat * RANK + r,
                mask=r_mask & valid,
                other=0.0,
            )
            pred = tl.load(
                predecessor_ptr + prev_token * RANK + r,
                mask=r_mask & valid,
                other=0.0,
            )
            ctx = pred.to(tl.float32) * hidden.to(tl.float32)
            edges = tl.sum(ctx[None, :] * succ.to(tl.float32), axis=1)
            if step + 1 < NUM_STEPS:
                next_cand = tl.load(
                    candidate_ptr + (flat + 1) * TOP_K + k,
                    mask=k_mask & valid,
                    other=0,
                ).to(tl.int64)
                next_succ = tl.load(
                    successor_ptr + next_cand[:, None] * RANK + r[None, :],
                    mask=k_mask[:, None] & r_mask[None, :] & valid,
                    other=0.0,
                )
        else:
            cand = tl.load(
                candidate_ptr + cand_base + k,
                mask=k_mask & valid,
                other=0,
            ).to(tl.int64)
            edges = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for r_start in tl.static_range(0, RANK, BLOCK_R):
                r_tile = r_start + tl.arange(0, BLOCK_R)
                r_tile_mask = r_tile < RANK
                hidden = tl.load(
                    hidden_ptr + flat * RANK + r_tile,
                    mask=r_tile_mask & valid,
                    other=0.0,
                )
                pred = tl.load(
                    predecessor_ptr + prev_token * RANK + r_tile,
                    mask=r_tile_mask & valid,
                    other=0.0,
                )
                ctx = pred.to(tl.float32) * hidden.to(tl.float32)
                succ_tile = tl.load(
                    successor_ptr + cand[:, None] * RANK + r_tile[None, :],
                    mask=k_mask[:, None] & r_tile_mask[None, :] & valid,
                    other=0.0,
                )
                edges += tl.sum(ctx[None, :] * succ_tile.to(tl.float32), axis=1)

        scores_f32 = tl.where(k_mask & valid, unary + edges, float("-inf"))
        scores_sample = scores_f32.to(tl.float64 if USE_FP64 else tl.float32)

        sample_pos = tl.load(sample_pos_ptr + flat, mask=valid, other=0) - 1
        _, index = gumbel_noised_argmax(
            scores_sample,
            cand,
            k_mask & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature if SAMPLE_PROBABILISTIC else 0.0,
            IS_DRAFTING=True,
            USE_FP64=USE_FP64,
        )
        tl.store(
            realized_scores_ptr + cand_base + k,
            scores_f32,
            mask=k_mask & valid,
        )
        token = tl.sum(tl.where(k == index, cand, tl.zeros_like(cand)), axis=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        prev_token = tl.minimum(tl.maximum(0, token), vocab_size - 1)

        if SINGLE_TILE:
            if step + 1 < NUM_STEPS:
                cand = next_cand
                succ = next_succ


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
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        if draft_logits is not None and draft_watermarker is not None:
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
                seeds,
                draft_tokens,
                self.scores,
                num_steps=self.num_steps,
                top_k=self.top_k,
                BLOCK_K=triton.next_power_of_2(self.top_k),
                SAMPLE_PROBABILISTIC=draft_logits is not None,
                USE_FP64=use_fp64,
                num_warps=1,
            )

        if draft_logits is not None:
            self._cache_draft_logits(
                candidate_ids,
                num_reqs * self.num_steps,
                idx_mapping,
                draft_logits,
            )

    def sample_fused(
        self,
        predecessor_table: torch.Tensor,
        successor_table: torch.Tensor,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        projected_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        num_reqs: int,
        sample_pos: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_tokens: torch.Tensor,
        draft_logits: DraftLogitsCache | None,
        use_fp64: bool,
    ) -> None:
        if num_reqs == 0 or self.num_steps == 0:
            return
        predecessor_table = predecessor_table.contiguous()
        successor_table = successor_table.contiguous()
        candidate_ids = candidate_ids.contiguous()
        unary_logits = unary_logits.contiguous()
        projected_hidden = projected_hidden.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        vocab_size, rank = predecessor_table.shape
        block_k = triton.next_power_of_2(self.top_k)
        block_r = min(256, max(16, triton.next_power_of_2(rank)))
        _fused_score_walk_kernel[(num_reqs,)](
            predecessor_table,
            successor_table,
            candidate_ids,
            unary_logits,
            projected_hidden,
            anchor_token_ids,
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            anchor_token_ids.stride(0),
            vocab_size,
            NUM_STEPS=self.num_steps,
            TOP_K=self.top_k,
            RANK=rank,
            BLOCK_K=block_k,
            BLOCK_R=block_r,
            SINGLE_TILE=rank <= block_r,
            SAMPLE_PROBABILISTIC=draft_logits is not None,
            USE_FP64=use_fp64,
            num_warps=4,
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
        # Keep the two-stage (B*K,) grid for small batches where it fills more SMs.
        self._fused_walk_min_reqs = max(32, 4 * self.num_speculative_steps)

    def _get_fused_selector(self, num_reqs: int):
        if (
            type(self) is not DFlash2Speculator
            or self.draft_tokens.device.type != "cuda"
            or num_reqs < self._fused_walk_min_reqs
            or (self.draft_logits is not None and self.draft_watermarker is not None)
        ):
            return None
        inner = getattr(self.model, "model", None)
        selector = getattr(inner, "candidate_selector", None)
        if selector is None or not all(
            hasattr(selector, attr)
            for attr in (
                "predecessor_codebook",
                "successor_codebook",
                "hidden_projection",
            )
        ):
            return None
        return selector

    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:
        # fp32 so the walk and the rejection that checks it read the same
        # distribution; -inf because the cache kernel writes only the K
        # candidates.
        return torch.float32, -float("inf")

    def _extract_candidates(
        self, model_output: torch.Tensor, num_reqs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return candidate_ids, unary_logits.view_as(candidate_ids), hidden_states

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
        selector = self._get_fused_selector(num_reqs)
        if selector is not None:
            candidate_ids, unary_logits, hidden_states = self._extract_candidates(
                model_output, num_reqs
            )
            anchor_token_ids = self.input_buffers.input_ids[
                : num_reqs * self.num_query_per_req : self.num_query_per_req
            ]
            self.candidate_sampler.sample_fused(
                selector.predecessor_codebook,
                selector.successor_codebook,
                candidate_ids,
                unary_logits,
                selector.hidden_projection(hidden_states),
                anchor_token_ids,
                num_reqs,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                self.draft_tokens,
                self.draft_logits,
                self.use_fp64_gumbel,
            )
        else:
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
            )
        if self.enable_adaptive_verification:
            num_sample = num_reqs * self.num_speculative_steps
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )

    def _prepare_candidates(self, model_output, num_reqs):
        candidate_ids, unary_logits, hidden_states = self._extract_candidates(
            model_output, num_reqs
        )
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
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
