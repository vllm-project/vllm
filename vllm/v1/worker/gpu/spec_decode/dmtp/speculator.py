# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP speculator: native MTP proposes T1; DFlash2 proposes T2..T7.

Per round, after the target verifies [A, T1..T7]:
1. The native MTP layer consumes the target rows (final hidden at i, token at
   i + 1) and writes its KV to blocks owned by the KV cache manager, at the
   target rows' slots. The row for the last accepted position yields h_MTP
   and the native T1 proposal.
2. The inherited DFlash path stores the target's context features as draft
   KV and lays out [A, MASK x 7] per request. Slot 1 is replaced by T1, whose
   embedding gets the learned h_MTP residual.
3. One bidirectional draft pass. The DFlash2 candidate selector scores
   the six continuation positions with T1 as the first predecessor.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import (
    build_slot_mappings_by_layer,
    init_attn_backend,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
    CandidateSampler,
    DFlash2Speculator,
)
from vllm.v1.worker.gpu.spec_decode.dmtp.config import (
    DMTP_BLOCK_SIZE,
    DMTP_NUM_SPECULATIVE_TOKENS,
    DMTPSpeculatorConfig,
)
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP
from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


@triton.jit
def _greedy_selector_walk_kernel(
    candidate_ids,
    scores,
    output,
    output_stride: tl.constexpr,
    STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    req = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    previous = 0
    for step in tl.static_range(STEPS):
        row = req * STEPS + step
        edges = tl.load(
            scores + (row * TOP_K + previous) * TOP_K + offsets,
            mask=offsets < TOP_K,
            other=-float("inf"),
        )
        previous = tl.argmax(edges, axis=0, tie_break_left=True)
        token = tl.load(candidate_ids + row * TOP_K + previous)
        tl.store(output + req * output_stride + step, token)


def greedy_selector_walk(
    candidate_ids: torch.Tensor,
    scores: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Follow each step's best edge from the previous step's chosen candidate.

    candidate_ids: [R, S, K]; scores: [R, S, K(predecessor), K(successor)].
    """
    num_reqs, num_steps, top_k = candidate_ids.shape
    if out is None:
        out = candidate_ids.new_empty((num_reqs, num_steps))
    if candidate_ids.is_cuda:
        _greedy_selector_walk_kernel[(num_reqs,)](
            candidate_ids.contiguous(),
            scores.contiguous(),
            out,
            out.stride(0),
            STEPS=num_steps,
            TOP_K=top_k,
            BLOCK_K=triton.next_power_of_2(top_k),
            num_warps=1,
        )
        return out
    batch = torch.arange(num_reqs, device=candidate_ids.device)
    previous = torch.zeros_like(batch)
    tokens = []
    for step in range(num_steps):
        previous = scores[batch, step, previous].argmax(dim=-1)
        tokens.append(candidate_ids[batch, step, previous])
    out.copy_(torch.stack(tokens, dim=1))
    return out


class DMTPSpeculator(DFlash2Speculator):
    _speculator_name = "DMTP"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        if (
            vllm_config.kv_transfer_config is not None
            or vllm_config.attention_config.hisparse_config is not None
        ):
            raise ValueError("DMTP does not support KV transfer or HiSparse.")
        super().__init__(vllm_config, device)
        if self.num_speculative_steps != DMTP_NUM_SPECULATIVE_TOKENS:
            raise ValueError("DMTP requires num_speculative_tokens=7.")
        if self.dp_size > 1 or self.dcp_size > 1:
            raise ValueError("DMTP does not support data/context parallelism yet.")
        # One T1 / h_MTP per draft block; sized for padded graph batches too.
        num_blocks = max(self.max_num_reqs, self.max_num_tokens // DMTP_BLOCK_SIZE)
        self._t1 = torch.zeros(num_blocks, dtype=torch.int64, device=device)
        self._t1_hidden = torch.zeros(
            num_blocks, self.hidden_size, dtype=self.dtype, device=device
        )
        self.native_mtp: NativeMTP | None = None
        self.native_attn_groups: list[list[AttentionGroup]] = []
        self.t1_sampler = (
            CandidateSampler(self.max_num_reqs, 1, self.top_k, device)
            if self.use_draft_logits
            else None
        )
        config = self.speculative_config.speculator_config
        assert isinstance(config, DMTPSpeculatorConfig)
        self.first_score_slot = config.suffix_score_start

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        # Built here, before load_model collects the draft attention layers, so
        # the KV cache manager allocates the native layer's KV cache.
        language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        self.native_mtp = NativeMTP.from_target(
            self.vllm_config,
            language_model.model.embed_tokens,
            self.device,
            self.max_num_reqs,
            self.max_num_tokens,
        )
        return model

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        assert self.native_mtp is not None
        # The DFlash2 path (context KV, query slots, graphs) covers only the
        # block drafter's layers; the native layer gets its own groups.
        self.draft_attn_layer_names -= self.native_mtp.attn_layer_names
        logger.info(
            "DMTP native MTP attention %s uses the shared KV cache.",
            sorted(self.native_mtp.attn_layer_names),
        )

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        assert self.native_mtp is not None
        # A causal layer like the target's, so it is built from the target
        # config rather than the drafter's (non-causal) attn_vllm_config.
        self.native_attn_groups, _, _ = init_attn_backend(
            kv_cache_config,
            self.vllm_config,
            self.device,
            active_layer_names=self.native_mtp.attn_layer_names,
            kernel_block_sizes=kernel_block_sizes,
        )

    def _native_t1(self, num_reqs: int, hidden: torch.Tensor) -> None:
        self._t1_hidden[:num_reqs] = hidden
        if self.t1_sampler is None:
            self._t1[:num_reqs] = self.model.logits_processor.get_top_tokens(
                self.model.lm_head, hidden
            ).view(-1)

    def _sample_t1(self, num_reqs: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.t1_sampler is not None
        candidate_ids, logits = self.model.compute_candidates(
            self._t1_hidden[:num_reqs]
        )
        candidate_ids = candidate_ids.unsqueeze(1)
        # Every predecessor row has the same distribution for native T1.
        scores = logits[:, None, None, :].expand(-1, 1, self.top_k, -1)
        first_pos = self.sample_pos.view(-1, self.num_speculative_steps)[:num_reqs, 0]
        first_req = self.sample_idx_mapping.view(-1, self.num_speculative_steps)[
            :num_reqs, 0
        ]
        self.t1_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            first_pos.contiguous(),
            first_req.contiguous(),
            self.temperature,
            self.seeds,
            self._t1[:num_reqs].view(-1, 1),
            self.draft_logits,
            self.use_fp64_gumbel,
            cache_logits=False,
        )
        return candidate_ids, scores

    def _advance_native(
        self,
        input_batch: InputBatch,
        last_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        native = self.native_mtp
        assert native is not None
        num_reqs, num_tokens = input_batch.num_reqs, input_batch.num_tokens
        native.prepare(
            input_batch.input_ids,
            input_batch.positions,
            last_hidden_states,
            input_batch.query_start_loc,
            input_batch.idx_mapping,
            num_reqs,
            num_tokens,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
        )
        # Native row j sits at target row j's position, so the target batch's
        # query layout, block tables and slot mappings drive the native layer.
        # Read before DFlash2 overwrites the shared slot mappings.
        block_tables = tuple(
            block_table[:num_reqs]
            for block_table in self.block_tables.input_block_tables
        )
        slot_mappings = self.block_tables.slot_mappings[:, :num_tokens]
        attn_metadata = self.model_state.prepare_attn(
            input_batch,
            CUDAGraphMode.NONE,
            block_tables,
            slot_mappings,
            self.native_attn_groups,
            self.kv_cache_config,
        )
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
            slot_mapping=build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            ),
            is_padding=input_batch.is_padding[:num_tokens],
        ):
            hidden = native.forward(num_reqs, num_tokens)
        self._native_t1(num_reqs, hidden)

    def _profile_native(self, num_tokens: int) -> None:
        """Run the native layer once at the profiled token count so its
        activations are counted (attention is skipped; no KV is written)."""
        native = self.native_mtp
        assert native is not None
        num_tokens = min(num_tokens, self.max_num_tokens)
        num_reqs = min(num_tokens, self.max_num_reqs)
        native.last_indices[:num_reqs] = native.token_indices[:num_reqs]
        with set_forward_context(None, self.vllm_config, num_tokens=num_tokens):
            hidden = native.forward(num_reqs, num_tokens)
        self._native_t1(num_reqs, hidden)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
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
        if not dummy_run:
            self._advance_native(
                input_batch,
                last_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
            )
        elif is_profile or skip_attn_for_dummy_run:
            self._profile_native(input_batch.num_tokens)
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state,
            dummy_run,
            skip_attn_for_dummy_run,
            mm_inputs,
            is_profile,
            num_speculative_tokens,
        )

    @torch.inference_mode()
    def _run_model(
        self,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        # Every block is [A, MASK x 7] from prepare_dflash_inputs; DMTP feeds
        # [A, T1, MASK x 6]. T1 and h_MTP live in fixed buffers, so this is
        # also valid inside the captured FULL graph.
        input_ids = self.input_buffers.input_ids[:num_tokens]
        num_blocks = num_tokens // DMTP_BLOCK_SIZE
        input_ids.view(num_blocks, DMTP_BLOCK_SIZE)[:, 1] = self._t1[:num_blocks]
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
            is_padding=self.input_buffers.is_padding[:num_tokens],
        ):
            inputs_embeds = self.model.embed_dmtp_inputs(
                input_ids, self._t1_hidden[:num_blocks]
            )
            return self.model(
                input_ids=input_ids,
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=inputs_embeds,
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
        t1_lattice = self._sample_t1(num_reqs) if self.t1_sampler is not None else None
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        # Fill-in drafts score slots 2–7. Qwen4's next-token draft scores
        # slots 1–6, beginning at the conditioned native token.
        num_steps = DMTP_NUM_SPECULATIVE_TOKENS - 1
        suffix = hidden.view(-1, DMTP_BLOCK_SIZE, self.hidden_size)[
            :num_reqs, self.first_score_slot : self.first_score_slot + num_steps
        ].contiguous()
        candidate_ids, unary_logits = self.model.compute_candidates(
            suffix.view(-1, self.hidden_size)
        )
        candidate_ids = candidate_ids.view(num_reqs, num_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        t1 = self._t1[:num_reqs]
        # T1 is the first predecessor of the selector walk.
        scores = self.model.model.candidate_selector(
            candidate_ids, unary_logits, suffix, t1
        )
        if t1_lattice is not None:
            t1_candidates, t1_scores = t1_lattice
            # The first selector draw is deterministic for the request's seed,
            # position and step. Replaying it reproduces the already-conditioned
            # T1, and the same sampler writes the realized sparse proposal logits
            # for all seven steps for the normal rejection sampler.
            self.candidate_sampler.sample(
                torch.cat((t1_candidates, candidate_ids), dim=1),
                torch.cat((t1_scores, scores), dim=1),
                num_reqs,
                self.sample_pos,
                self.sample_idx_mapping,
                self.temperature,
                self.seeds,
                self.draft_tokens,
                self.draft_logits,
                self.use_fp64_gumbel,
            )
            return
        self.draft_tokens[:num_reqs, 0] = t1
        greedy_selector_walk(candidate_ids, scores, self.draft_tokens[:num_reqs, 1:])
