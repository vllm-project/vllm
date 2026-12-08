# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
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
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = sample_pos.contiguous()
        idx_mapping = idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        _selector_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos,
            idx_mapping,
            temperature,
            seeds,
            draft_tokens,
            self.scores,
            num_steps=self.num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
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
            hidden_states.flatten(0, 1)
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


class DFlash2TreeSpeculator(DFlash2Speculator):
    """Build a dynamic DDTree from one DFlash2 block.

    q38 r20: DFlash2 + DDTree (speculative_token_tree = "dynamic:N:D[:W]", D <=
    block_size - 1). One drafter pass over the bonus token + D mask positions gives the
    per-position top-K candidates and the selector's edge scores; tree_dyn.ddtree_build
    turns them into the dynamic-tree candidate workspace (children of a node = the KC
    most probable next-position candidates given the node's candidate, Q38_DDTREE_KC,
    default 4; W nodes expanded per depth) and dyn_select takes the N most probable
    nodes as the verify tree (draft tokens in depth-first pre-order plus the request's
    topology rows, which the runner gathers into the next verify). The context rows are
    all V verify rows of a request (the runner has moved the accepted path to the first
    rows, so the drafter sees a chain); greedy only.
    """

    _speculator_name = "DFlash2-DDTree"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        import os

        from vllm.v1.worker.gpu.spec_decode import tree_dyn
        from vllm.v1.worker.gpu.spec_decode.tree import parse_tree_spec

        tree = parse_tree_spec(vllm_config.speculative_config.speculative_token_tree)
        assert getattr(tree, "is_dynamic", False)
        super().__init__(
            vllm_config, device
        )  # buffers for N = num_speculative_steps draft tokens
        draft_config = self.draft_model_config.hf_config.dflash_config
        block = int(draft_config.get("block_size", 8))
        depth = tree.max_depth
        if depth > block - 1:
            raise ValueError(
                f"DDTree depth {depth} exceeds the DFlash2 block "
                f"({block} positions incl. the anchor)"
            )
        self.tree_nodes = tree.num_nodes - 1
        self._ctx_per_req = (
            tree.num_nodes
        )  # context rows: every verify row of a request
        # the drafter's query: the bonus token + depth mask positions
        self.num_speculative_steps = depth
        self.num_query_per_req = 1 + depth
        self.sample_col = torch.arange(depth, dtype=torch.int32, device=device).repeat(
            self.max_num_reqs
        )
        self.candidate_sampler = CandidateSampler(
            self.max_num_reqs, depth, self.top_k, device
        )
        kc = min(self.top_k, int(os.environ.get("Q38_DDTREE_KC", "4")))
        self.dd_ws = tree_dyn.DynamicTreeWorkspace(
            self.max_num_reqs,
            tree.num_nodes,
            depth,
            tree.width,
            kc,
            1,
            self.dtype,
            device,
        )
        self.dd_cand = torch.zeros(
            self.max_num_reqs, depth, self.top_k, dtype=torch.int64, device=device
        )
        import os

        from vllm.v1.worker.gpu.spec_decode.dflash2.native_ddtree import NativeDDTree

        self.native_ddtree = (
            None
            if os.getenv("Q38_HYBRID_DDTREE") == "1"
            else NativeDDTree.for_model(self.dd_ws, self.dd_cand)
        )
        self.dd_score = torch.zeros(
            self.max_num_reqs,
            depth,
            self.top_k,
            self.top_k,
            dtype=torch.float32,
            device=device,
        )
        self.dd_cix = torch.zeros(
            self.max_num_reqs, self.dd_ws.m, dtype=torch.int32, device=device
        )
        from vllm.v1.worker.gpu.spec_decode.dflash2.fused_ddtree import FusedV8Tree
        from vllm.v1.worker.gpu.spec_decode.dflash2.hybrid_ddtree import HybridV8Tree

        self.fused_ddtree = FusedV8Tree.for_model(
            self.dd_ws, self.dd_cand, self.dd_score, self.dd_cix
        )
        self.hybrid_ddtree = HybridV8Tree.for_model(
            self.dd_ws, self.dd_cand, self.dd_score, self.dd_cix
        )
        from vllm.v1.worker.gpu.spec_decode.dflash2.v16_device_ddtree import (
            DeviceGuardV16,
        )

        self.v16_device_ddtree = DeviceGuardV16.for_model(
            self.dd_ws, self.dd_cand, self.dd_score, self.dd_cix
        )
        self.tree_topo_req = getattr(
            self, "tree_topo_req", None
        )  # the runner's per-request topology rows

    def _num_graph_context_tokens(self, num_reqs: int) -> int:
        return min(
            num_reqs * getattr(self, "_ctx_per_req", self.num_speculative_steps + 1),
            self.max_num_tokens,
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
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(last_hidden_states, num_reqs)
        self.dd_cand[:num_reqs].copy_(candidate_ids)
        self.dd_score[:num_reqs].copy_(scores)

    @torch.inference_mode()
    def propose(self, input_batch, *args, **kwargs) -> torch.Tensor:
        from vllm.v1.worker.gpu.spec_decode import tree_dyn

        out = super().propose(input_batch, *args, **kwargs)
        if (
            kwargs.get("dummy_run", False)
            or kwargs.get("num_speculative_tokens") == 0
            or self.context_kv_only
            or self.tree_topo_req is None
        ):
            # The parent may have stored only context KV. No fresh scores exist.
            return out
        num_reqs = input_batch.num_reqs
        if self.fused_ddtree is not None and self.fused_ddtree.try_build(
            num_reqs,
            self.dd_cand,
            self.dd_score,
            input_batch.idx_mapping,
            self.tree_topo_req,
            self.draft_tokens,
        ):
            return self.draft_tokens[:num_reqs]
        if self.v16_device_ddtree is not None and self.v16_device_ddtree.try_build(
            num_reqs,
            self.dd_cand,
            self.dd_score,
            input_batch.idx_mapping,
            self.tree_topo_req,
            self.draft_tokens,
        ):
            return self.draft_tokens[:num_reqs]
        if self.hybrid_ddtree is not None and self.hybrid_ddtree.try_build(
            num_reqs,
            self.dd_cand,
            self.dd_score,
            input_batch.idx_mapping,
            self.tree_topo_req,
            self.draft_tokens,
        ):
            return self.draft_tokens[:num_reqs]
        if self.native_ddtree is not None and self.native_ddtree.try_build(
            num_reqs,
            self.dd_cand,
            self.dd_score,
            input_batch.idx_mapping,
            self.tree_topo_req,
            self.draft_tokens,
        ):
            return self.draft_tokens[:num_reqs]
        tree_dyn.ddtree_build(
            self.dd_ws,
            num_reqs,
            self.dd_cand,
            self.dd_score,
            input_batch.idx_mapping,
            self.dd_cix,
        )
        tree_dyn.dyn_select(self.dd_ws, num_reqs, self.tree_topo_req, self.draft_tokens)
        return self.draft_tokens[:num_reqs]
