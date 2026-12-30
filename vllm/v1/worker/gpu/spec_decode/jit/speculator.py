# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.dp_utils import DPSyncState
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.jit.config import JITSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.jit.regression import OnlineKernelRidge
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator


class JITSpeculator(BaseSpeculator):
    """Just-in-time feature regression with chain verification."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        spec = vllm_config.speculative_config
        assert spec is not None
        config = vllm_config.model_config
        if (
            vllm_config.parallel_config.world_size != 1
            or vllm_config.lora_config is not None
            or config.supports_multimodal_inputs
            or config.enable_prompt_embeds
        ):
            raise ValueError(
                "JIT requires a single-rank model without LoRA or prompt embeddings"
            )
        self.steps = spec.num_speculative_tokens
        jit_config = spec.speculator_config
        assert isinstance(jit_config, JITSpeculatorConfig)
        self.budget = jit_config.budget
        # Reserve all persistent state before the runner sizes the KV cache.
        self.fits = [
            OnlineKernelRidge(self.budget, config.get_hidden_size(), device)
            for _ in range(vllm_config.scheduler_config.max_num_seqs)
        ]
        self.parents: dict[int, torch.Tensor] = {}
        self.chunks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def bind_target_model(self, target_model: nn.Module) -> None:
        if callable(getattr(target_model, "get_mtp_target_hidden_states", None)):
            raise ValueError(
                "JIT requires the target LM head input as its hidden state"
            )
        self.target = target_model

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        pass

    def capture(self) -> None:
        pass

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self.parents.pop(req_index, None)
        self.chunks.pop(req_index, None)

    def reset_state(self) -> None:
        self.parents.clear()
        self.chunks.clear()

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
        drafts = last_sampled.new_zeros((input_batch.num_reqs, self.steps))
        if dummy_run:
            return drafts
        active = []
        for i, slot in enumerate(input_batch.idx_mapping_np[: input_batch.num_reqs]):
            start, end = input_batch.query_start_loc_np[i : i + 2]
            hidden = last_hidden_states[start:end]
            ids = input_batch.input_ids[start:end]
            fit = self.fits[slot]
            if slot not in self.parents:
                # Never keep a view into the runner's reusable input buffers.
                tail = self.budget // 2 + 1
                hidden, ids = hidden[-tail:], ids[-tail:]
                if slot in self.chunks:
                    prev_h, prev_ids = self.chunks.pop(slot)
                    hidden = torch.cat((prev_h, hidden))[-tail:]
                    ids = torch.cat((prev_ids, ids))[-tail:]
                if (
                    input_batch.num_computed_prefill_tokens_np[i] + end - start
                    < input_batch.prefill_len_np[i]
                ):
                    self.chunks[slot] = hidden.clone(), ids.clone()
                    continue
                fit.fit(hidden, self.target.embed_input_ids(ids))
                self.parents[slot] = hidden[-1:].clone()
            else:
                # All verified edges have exact target features, even past
                # the first rejection. Only the accepted path seeds the next draft.
                parents = torch.cat((self.parents[slot], hidden[:-1]))
                z = fit.features(parents, self.target.embed_input_ids(ids))
                last = len(ids) - 1 - num_rejected[i : i + 1]
                accepted = torch.arange(len(ids), device=ids.device) <= last
                fit.update(z, hidden, accepted)
                self.parents[slot] = hidden.index_select(0, last)
            active.append((i, slot))

        if active:
            hidden = torch.cat([self.parents[slot] for _, slot in active])
            tokens = torch.cat([last_sampled[slot] for _, slot in active])
            depth = (
                self.steps if num_speculative_tokens is None else num_speculative_tokens
            )
            columns = []
            for _ in range(depth):
                embeds = self.target.embed_input_ids(tokens)
                hidden = torch.cat(
                    [
                        self.fits[slot].predict(hidden[j : j + 1], embeds[j : j + 1])
                        for j, (_, slot) in enumerate(active)
                    ]
                )
                tokens = self.target.compute_logits(hidden).argmax(dim=-1)
                columns.append(tokens)
            if columns:
                proposals = torch.stack(columns, dim=1)
                for j, (i, _) in enumerate(active):
                    drafts[i, :depth] = proposals[j]
        return drafts
