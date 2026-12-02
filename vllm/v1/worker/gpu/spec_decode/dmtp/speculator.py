# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP speculator: native MTP proposes T1; DFlash2 proposes T2..T7.

Per round, after the target verifies [A, T1..T7]:
1. The native MTP layer consumes the accepted target rows (final hidden at i,
   token at i + 1) and writes them to its private KV. The row for the last
   accepted position yields T1 (greedy) and h_MTP.
2. The inherited DFlash path stores the target's context features as draft
   KV and lays out [A, MASK x 7] per request. Slot 1 is replaced by T1, whose
   embedding gets the learned h_MTP residual.
3. One bidirectional draft pass; slots 2..7 are scored by the DFlash2
   candidate selector with T1 as the first predecessor, and walked greedily.
"""

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.dmtp.config import (
    DMTP_BLOCK_SIZE,
    DMTP_NUM_SPECULATIVE_TOKENS,
)
from vllm.v1.worker.gpu.spec_decode.dmtp.native_mtp import NativeMTP

logger = init_logger(__name__)

# Draft slots: 0 = anchor A, 1 = T1 (native MTP), 2.. = DFlash2 proposals.
_FIRST_DFLASH_SLOT = 2


def greedy_selector_walk(
    candidate_ids: torch.Tensor, scores: torch.Tensor
) -> torch.Tensor:
    """Follow each step's best edge from the previous step's chosen candidate.

    candidate_ids: [R, S, K]; scores: [R, S, K(predecessor), K(successor)].
    """
    num_reqs, num_steps, _ = candidate_ids.shape
    batch = torch.arange(num_reqs, device=candidate_ids.device)
    previous = torch.zeros_like(batch)
    tokens = []
    for step in range(num_steps):
        previous = scores[batch, step, previous].argmax(dim=-1)
        tokens.append(candidate_ids[batch, step, previous])
    return torch.stack(tokens, dim=1)


class DMTPSpeculator(DFlash2Speculator):
    _speculator_name = "DMTP"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        if self.num_speculative_steps != DMTP_NUM_SPECULATIVE_TOKENS:
            raise ValueError("DMTP requires num_speculative_tokens=7.")
        if vllm_config.cache_config.enable_prefix_caching:
            # Cached prefixes skip the target forward, so the native MTP cache
            # would miss their rows.
            raise ValueError("DMTP requires --no-enable-prefix-caching.")
        if vllm_config.scheduler_config.async_scheduling:
            raise ValueError("DMTP requires --no-async-scheduling.")
        if self.dp_size > 1 or self.dcp_size > 1:
            raise ValueError("DMTP does not support data/context parallelism yet.")
        # One T1 / h_MTP per draft block; sized for padded graph batches too.
        num_blocks = max(self.max_num_reqs, self.max_num_tokens // DMTP_BLOCK_SIZE)
        self._t1 = torch.zeros(num_blocks, dtype=torch.int64, device=device)
        self._t1_hidden = torch.zeros(
            num_blocks, self.hidden_size, dtype=self.dtype, device=device
        )
        self.native_mtp: NativeMTP | None = None

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        self.native_mtp = NativeMTP.from_target(
            self.vllm_config, self.device, self.max_num_reqs, self.max_num_tokens
        )
        logger.info(
            "DMTP native MTP loaded (private KV %.1f MiB).",
            self.native_mtp.kv_bytes / 2**20,
        )

    def _native_t1(self, num_reqs: int, hidden: torch.Tensor) -> None:
        self._t1_hidden[:num_reqs] = hidden
        self._t1[:num_reqs] = self.model.logits_processor.get_top_tokens(
            self.model.lm_head, hidden
        ).view(-1)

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
        max_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())
        hidden = native.forward(
            num_reqs, num_tokens, max_query_len, self.model.model.embed_input_ids
        )
        self._native_t1(num_reqs, hidden)

    def _profile_native(self, num_tokens: int) -> None:
        """Run the native layer once at the profiled token count so its
        activations are counted (no KV is written)."""
        native = self.native_mtp
        assert native is not None
        num_tokens = min(num_tokens, self.max_num_tokens)
        num_reqs, num_tokens = native.prepare_dummy(num_tokens)
        hidden = native.forward(
            num_reqs,
            num_tokens,
            min(num_tokens, native.max_seq_len),
            self.model.model.embed_input_ids,
        )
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
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        # Slot s predicts the token at slot s; only slots 2..7 are scored.
        suffix = hidden.view(-1, DMTP_BLOCK_SIZE, self.hidden_size)[
            :num_reqs, _FIRST_DFLASH_SLOT:
        ].contiguous()
        num_steps = DMTP_BLOCK_SIZE - _FIRST_DFLASH_SLOT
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
        self.draft_tokens[:num_reqs, 0] = t1
        self.draft_tokens[:num_reqs, 1:] = greedy_selector_walk(candidate_ids, scores)
