# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.watermarking.spec_decode import DraftWatermarker
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_builder import CalibratedTreeBuilder
from vllm.v1.worker.gpu.spec_decode.dflash2.tree_commit import (
    PagedKVCommit,
    compact_tree_taps_and_positions,
    restore_chain_positions,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)

logger = init_logger(__name__)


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
        spec_cfg = getattr(self, "speculative_config", None)
        beta0 = getattr(spec_cfg, "dflash2_beta0", None)
        beta_deep = getattr(spec_cfg, "dflash2_beta_deep", None)
        self.beta0 = 1.0 if beta0 is None else float(beta0)
        self.beta_deep = 1.0 if beta_deep is None else float(beta_deep)
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, self.num_speculative_steps, self.top_k, device
        )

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
            candidate_ids,
            unary_logits,
            hidden_states,
            anchor_token_ids,
            beta0=self.beta0,
            beta_deep=self.beta_deep,
        )


class DFlash2TreeSpeculator(DFlash2Speculator):
    """Calibrated DFlash-2 best-first tree speculator (Tree-16 by default)."""

    _speculator_name = "DFlash2Tree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        spec_cfg = getattr(self, "speculative_config", None)
        beta0 = getattr(spec_cfg, "dflash2_beta0", None)
        beta_deep = getattr(spec_cfg, "dflash2_beta_deep", None)
        tau = getattr(spec_cfg, "dflash2_tau", None)
        gamma = getattr(spec_cfg, "dflash2_gamma", None)
        self.beta0 = 0.5 if beta0 is None else float(beta0)
        self.beta_deep = 0.5 if beta_deep is None else float(beta_deep)
        self.tau = 1.5 if tau is None else float(tau)
        self.gamma = 1.0 if gamma is None else float(gamma)
        if self.use_draft_logits:
            logger.warning_once(
                "DFlash2Tree verifies trees by target sample-and-match and "
                "ignores draft logits; disabling draft logits caching."
            )
            self.use_draft_logits = False
        tree_size = self.num_speculative_steps + 1
        self.chain_parents = torch.arange(
            -1, tree_size - 1, dtype=torch.int32, device=device
        )
        self.spec_tree_parents = self.chain_parents.expand(
            self.max_num_reqs, -1
        ).contiguous()
        self.tree_builder = CalibratedTreeBuilder(
            self.max_num_reqs,
            self.num_speculative_steps,
            self.top_k,
            self.vocab_size,
            device,
        )
        self.target_layers: dict[str, nn.Module] = {}
        self.kv_commit: PagedKVCommit | None = None

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        self.spec_tree_parents[req_index] = self.chain_parents

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        all_attn_layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        self.target_layers = {
            name: layer
            for name, layer in all_attn_layers.items()
            if name not in self.draft_attn_layer_names
        }

    def _bind_commits(self) -> None:
        caches: list[torch.Tensor] = []
        slot_mappings: list[torch.Tensor] = []
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            for name in group.layer_names:
                layer = self.target_layers.get(name)
                if layer is None:
                    continue
                if isinstance(group.kv_cache_specs[name], AttentionSpec):
                    if getattr(layer, "kv_sharing_target_layer_name", None):
                        continue
                    caches.append(layer.kv_cache)
                    slot_mappings.append(self.block_tables.slot_mappings[gid])
                else:
                    raise ValueError(
                        f"DFlash2Tree has no tree commit for layer {name} "
                        f"({type(group.kv_cache_specs[name]).__name__})."
                    )
        self.kv_commit = PagedKVCommit(
            caches, slot_mappings, self.num_speculative_steps + 1
        )

    def commit_spec_tree(
        self, input_batch: InputBatch, num_sampled: torch.Tensor
    ) -> None:
        if self.kv_commit is None:
            self._bind_commits()
        assert self.kv_commit is not None
        path = input_batch.spec_tree_path
        if path is not None:
            self.kv_commit(
                path, num_sampled, input_batch.query_start_loc, input_batch.num_reqs
            )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        *args: Any,
        dummy_run: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not dummy_run:
            path = input_batch.spec_tree_path
            if path is not None:
                taps = aux_hidden_states if aux_hidden_states else [last_hidden_states]
                compact_tree_taps_and_positions(
                    taps,
                    input_batch.positions,
                    path,
                    num_sampled,
                    input_batch.query_start_loc,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                )
            elif input_batch.num_draft_tokens > 0:
                restore_chain_positions(
                    input_batch.positions,
                    input_batch.query_start_loc,
                    input_batch.cu_num_logits,
                    input_batch.num_reqs,
                    self.num_speculative_steps + 1,
                )
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            *args,
            dummy_run=dummy_run,
            **kwargs,
        )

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
        anchor_token_ids = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        self.tree_builder.build(
            candidate_ids,
            scores,
            anchor_token_ids,
            self.sample_idx_mapping,
            self.draft_tokens,
            self.spec_tree_parents,
            num_reqs=num_reqs,
            tau=self.tau,
            gamma=self.gamma,
        )
