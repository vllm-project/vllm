# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables, make_slot_mappings
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.spec_decode.autoregressive.cudagraph_utils import (
    SpeculatorCudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)
from vllm.v1.worker.utils import AttentionGroup, get_uniform_decode_token_count


class StandaloneARSpeculator(AutoRegressiveSpeculator):
    """Standalone autoregressive (AR) drafting with a separate smaller LM.

    Unlike Eagle, the draft model runs fully independently of the target model.
    Step 0 builds an expanded buffer (accepted + correction token + rejected
    slots) via a Triton kernel; steps 1..k-1 are single-token decode steps.
    """

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        # draft_max_seq_len is read by the parent's attention metadata builder.
        # Standalone AR drafting doesn't do per-batch adjustment; cap at max.
        self.draft_max_seq_len = self.max_model_len

        # GPU-side arange for decode query_start_loc initialisation.
        self.arange_gpu = torch.arange(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        _expanded_max = self.max_num_tokens + self.max_num_reqs
        self.expanded_input_ids = torch.zeros(
            _expanded_max, dtype=torch.int32, device=device
        )
        self.expanded_positions = torch.zeros(
            _expanded_max, dtype=torch.int64, device=device
        )
        self.expanded_slot_mappings: torch.Tensor
        self.supports_mm_inputs = False
        # Per-request checkpoint buffers for recurrent (Mamba / GDN / ShortConv)
        # draft layers so speculative decode steps 1..k-1 can be rolled back
        # before the next verification round's step-0 prefill.
        self._mamba_draft_layer_groups: list[tuple[int, list[Any]]] = []
        self._mamba_draft_checkpoints: list[
            tuple[int, list[torch.Tensor], list[torch.Tensor]]
        ] | None = None
        self._has_mamba_state = False
        self._draft_attn_disable_spec_decode = False
        self._mamba_has_checkpoint = torch.zeros(
            self.max_num_reqs, dtype=torch.bool, device=device
        )

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # The expanded prefill adds a correction token to each request.
        self.prefill_cudagraph_manager = SpeculatorCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            self.vllm_config.get_decode_cudagraph_query_lens(
                self.vllm_config.uniform_decode_query_len + 1
            ),
            varlen_decode=self.enable_adaptive_verification,
        )
        super().init_cudagraph_manager(cudagraph_mode)

    @property
    def attn_vllm_config(self) -> VllmConfig:
        base_cfg = (
            self._draft_vllm_config
            if self.speculative_config.kv_cache_dtype is not None
            else self.vllm_config
        )
        if self._draft_attn_disable_spec_decode:
            # A standalone recurrent draft model does not run target-side
            # speculative verification; keeping speculative_config=None ensures
            # Mamba/GDN attention backends treat multi-token step-0 advances as
            # normal chunked prefills instead of multi-column spec-verify steps.
            return replace(base_cfg, speculative_config=None)
        return base_cfg

    def set_attn(
        self,
        model_state: ModelState,
        kv_cache_config: KVCacheConfig,
        block_tables: BlockTables,
        target_input_buffers: InputBuffers,
        target_attn_groups: list[list[AttentionGroup]],
        kernel_block_sizes: list[int],
    ) -> None:
        self._draft_attn_disable_spec_decode = any(
            isinstance(spec, MambaSpec) and layer_name in self.draft_attn_layer_names
            for group in kv_cache_config.kv_cache_groups
            for layer_name, spec in group.kv_cache_specs.items()
        )
        super().set_attn(
            model_state,
            kv_cache_config,
            block_tables,
            target_input_buffers,
            target_attn_groups,
            kernel_block_sizes,
        )
        self.expanded_slot_mappings = make_slot_mappings(
            block_tables.num_kv_cache_groups,
            self.max_num_tokens + self.max_num_reqs,
            self.device,
        )
        self._init_mamba_draft_checkpoints(kv_cache_config)

    def _init_mamba_draft_checkpoints(
        self, kv_cache_config: KVCacheConfig
    ) -> None:
        self._mamba_draft_layer_groups = []
        self._mamba_draft_checkpoints = None
        self._has_mamba_state = False
        self._mamba_has_checkpoint.zero_()
        static_ctx = self.vllm_config.compilation_config.static_forward_context
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            layers: list[Any] = []
            for layer_name, spec in group.kv_cache_specs.items():
                if not isinstance(spec, MambaSpec):
                    continue
                if layer_name not in self.draft_attn_layer_names:
                    continue
                layer = static_ctx.get(layer_name)
                if layer is not None:
                    layers.append(layer)
            if layers:
                self._mamba_draft_layer_groups.append((group_id, layers))
        self._has_mamba_state = bool(self._mamba_draft_layer_groups)

    def _ensure_mamba_draft_checkpoints(
        self,
    ) -> list[tuple[int, list[torch.Tensor], list[torch.Tensor]]]:
        if self._mamba_draft_checkpoints is not None:
            return self._mamba_draft_checkpoints
        resolved: list[tuple[int, list[torch.Tensor], list[torch.Tensor]]] = []
        for group_id, layers in self._mamba_draft_layer_groups:
            state_tensors: list[torch.Tensor] = []
            ckpt_tensors: list[torch.Tensor] = []
            for layer in layers:
                if not getattr(layer, "kv_cache", None):
                    continue
                layer_cache = layer.kv_cache[0]
                tensors = (
                    layer_cache
                    if isinstance(layer_cache, (tuple, list))
                    else (layer_cache,)
                )
                for state_t in tensors:
                    if not isinstance(state_t, torch.Tensor) or state_t.numel() == 0:
                        continue
                    state_tensors.append(state_t)
                    ckpt_tensors.append(
                        torch.empty(
                            (self.max_num_reqs, *state_t.shape[1:]),
                            dtype=state_t.dtype,
                            device=self.device,
                        )
                    )
            if state_tensors:
                resolved.append((group_id, state_tensors, ckpt_tensors))
        self._mamba_draft_checkpoints = resolved
        return resolved

    def _restore_mamba_checkpoints(
        self, req_state_indices: torch.Tensor, is_continuation: torch.Tensor
    ) -> None:
        active = is_continuation & (req_state_indices >= 0)
        if not bool(active.any()):
            return
        active_req_idx = req_state_indices[active].long()
        assert self.block_tables is not None
        for group_id, state_tensors, ckpt_tensors in (
            self._ensure_mamba_draft_checkpoints()
        ):
            block_ids = self.block_tables.block_tables[group_id].gpu[
                active_req_idx, 0
            ].long()
            valid_blk = block_ids >= 0
            if not bool(valid_blk.any()):
                continue
            dst_blocks = block_ids[valid_blk]
            src_reqs = active_req_idx[valid_blk]
            for state_t, ckpt_t in zip(state_tensors, ckpt_tensors):
                state_t[dst_blocks] = ckpt_t[src_reqs]

    def _save_mamba_checkpoints(self, req_state_indices: torch.Tensor) -> None:
        active = req_state_indices >= 0
        if not bool(active.any()):
            return
        active_req_idx = req_state_indices[active].long()
        assert self.block_tables is not None
        for group_id, state_tensors, ckpt_tensors in (
            self._ensure_mamba_draft_checkpoints()
        ):
            block_ids = self.block_tables.block_tables[group_id].gpu[
                active_req_idx, 0
            ].long()
            valid_blk = block_ids >= 0
            if not bool(valid_blk.any()):
                continue
            src_blocks = block_ids[valid_blk]
            dst_reqs = active_req_idx[valid_blk]
            for state_t, ckpt_t in zip(state_tensors, ckpt_tensors):
                ckpt_t[dst_reqs] = state_t[src_blocks]
        self._mamba_has_checkpoint[active_req_idx] = True

    def _prepare_mamba_prefill_inputs(
        self,
        input_batch: InputBatch,
        last_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        is_continuation: torch.Tensor,
    ) -> tuple[int, np.ndarray]:
        """Build compact step-0 inputs for recurrent draft models.

        For continuation requests, skips the already-consumed previous
        correction token at offset 0 and omits trailing rejected padding slots
        so recurrent layers advance strictly over [accepted_drafts..., correction].
        """
        num_reqs = input_batch.num_reqs
        qsl_cpu = input_batch.query_start_loc_np[: num_reqs + 1]
        num_rejected_cpu = num_rejected[:num_reqs].cpu().numpy()
        is_cont_cpu = is_continuation[:num_reqs].cpu().numpy()
        seq_lens_cpu = input_batch.seq_lens[:num_reqs].cpu().numpy()
        req_state_idx = input_batch.idx_mapping[:num_reqs]
        corrections = last_sampled[req_state_idx.clamp(min=0)].to(torch.int32)

        out_qsl_cpu = np.zeros(num_reqs + 1, dtype=np.int32)
        last_tok_indices = []
        new_seq_lens = []
        cursor = 0
        for i in range(num_reqs):
            q_start = int(qsl_cpu[i])
            q_len = int(qsl_cpu[i + 1]) - q_start
            rej = int(num_rejected_cpu[i])
            num_valid = max(1, q_len - rej)
            if bool(is_cont_cpu[i]):
                # Token at q_start was already consumed as the previous round's
                # correction token; feed accepted drafts [1:num_valid] + new correction.
                n_copy = num_valid - 1
                src_start = q_start + 1
            else:
                n_copy = num_valid
                src_start = q_start
            out_len = n_copy + 1
            if n_copy > 0:
                self.expanded_input_ids[cursor : cursor + n_copy].copy_(
                    input_batch.input_ids[src_start : src_start + n_copy]
                )
                self.expanded_positions[cursor : cursor + n_copy].copy_(
                    input_batch.positions[src_start : src_start + n_copy]
                )
                last_pos = self.expanded_positions[cursor + n_copy - 1]
                corr_pos = torch.clamp(last_pos + 1, max=self.max_model_len - 1)
            else:
                # Continuation with all drafts rejected: only the new correction
                # token is fed at position(prev_correction) + 1.
                corr_pos = torch.clamp(
                    input_batch.positions[q_start] + 1, max=self.max_model_len - 1
                )
            self.expanded_input_ids[cursor + n_copy] = corrections[i]
            self.expanded_positions[cursor + n_copy] = corr_pos
            last_tok_indices.append(cursor + n_copy)
            new_seq_lens.append(min(int(seq_lens_cpu[i]) - rej + 1, self.max_model_len))
            cursor += out_len
            out_qsl_cpu[i + 1] = cursor

        self.input_buffers.query_start_loc[: num_reqs + 1].copy_(
            torch.from_numpy(out_qsl_cpu).to(self.device)
        )
        self.input_buffers.query_start_loc[num_reqs + 1 :].fill_(cursor)
        self.input_buffers.seq_lens[:num_reqs].copy_(
            torch.tensor(new_seq_lens, dtype=torch.int32, device=self.device)
        )
        self.input_buffers.seq_lens[num_reqs:].zero_()
        self.last_token_indices[:num_reqs].copy_(
            torch.tensor(last_tok_indices, dtype=torch.int64, device=self.device)
        )
        self.last_token_indices[num_reqs:].zero_()
        return cursor, out_qsl_cpu

    def _prefill_capture_slot_mappings(self) -> torch.Tensor:
        return self.expanded_slot_mappings

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        spec = self.speculative_config
        assert spec is not None
        draft_vllm_config = replace(
            spec.apply_draft_overrides(self.vllm_config),
            model_config=self.draft_model_config,
            quant_config=None,
            parallel_config=replace(
                spec.draft_parallel_config,
                rank=self.vllm_config.parallel_config.rank,
            ),
        )
        draft_vllm_config.parallel_config.data_parallel_index = (
            self.vllm_config.parallel_config.data_parallel_index
        )
        self._draft_vllm_config = draft_vllm_config
        with set_model_tag("draft_model"):
            return get_model(
                vllm_config=draft_vllm_config,
                prefix="draft_model",
                load_config=get_draft_load_config(draft_vllm_config),
            )

    @torch.inference_mode()
    def _run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        cudagraph_manager: SpeculatorCudaGraphManager | None = None,
    ) -> torch.Tensor:
        num_tokens = input_ids.shape[0]
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
        ):
            model_inputs = dict(input_ids=input_ids, positions=positions)
            if cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
                assert cudagraph_manager is not None
                hidden_states = cudagraph_manager.run_pw_graph(self.model, model_inputs)
            else:
                hidden_states = self.model(**model_inputs)  # type: ignore[misc]
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        return hidden_states

    def _accepted_last_indices(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        qsl = input_batch.query_start_loc
        adjusted_lens = qsl[1 : num_reqs + 1] - qsl[:num_reqs] - num_rejected[:num_reqs]
        return qsl[:num_reqs] + adjusted_lens - 1

    def _sample_prefill_drafts(
        self, hidden_states: torch.Tensor, positions: torch.Tensor, num_reqs: int
    ) -> None:
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            hidden_states[self.last_token_indices[:num_reqs]],
            positions[self.last_token_indices[:num_reqs]],
            self.idx_mapping[:num_reqs],
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        assert self.prefill_cudagraph_manager is not None
        hidden_states = self._run_model(
            self.expanded_input_ids[:num_tokens],
            self.expanded_positions[:num_tokens],
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            self.prefill_cudagraph_manager,
        )
        self._sample_prefill_drafts(hidden_states, self.expanded_positions, num_reqs)

    def _prepare_decode_inputs(
        self,
        input_batch: InputBatch,
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: BatchExecutionDescriptor,
    ) -> None:
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        if skip_attn:
            last_positions = input_batch.positions[
                self._accepted_last_indices(input_batch, num_rejected, num_reqs)
            ]
        else:
            last_positions = self.expanded_positions[self.last_token_indices[:num_reqs]]

        self.input_buffers.input_ids[:num_reqs_padded].copy_(
            self.draft_tokens[:num_reqs_padded, 0].int()
        )
        self.input_buffers.positions[:num_reqs].copy_(
            torch.clamp(last_positions + 1, max=self.max_model_len - 1)
        )
        # The expanded prefill includes the correction token, then decode
        # advances once before its first forward.
        self.input_buffers.seq_lens[:num_reqs].copy_(
            torch.clamp(
                input_batch.seq_lens[:num_reqs] - num_rejected[:num_reqs].int() + 2,
                max=self.max_model_len,
            )
        )

        if num_reqs_padded > num_reqs:
            self.input_buffers.seq_lens[num_reqs:num_reqs_padded].zero_()
        query_start_loc = self.input_buffers.query_start_loc[: num_reqs_padded + 1]
        query_start_loc[: num_reqs + 1].copy_(self.arange_gpu[: num_reqs + 1])
        if num_reqs_padded > num_reqs:
            query_start_loc[num_reqs + 1 :].fill_(num_reqs)

    def supports_batch_sharded_draft_logits(self) -> bool:
        # Every draft logits write goes through sample_draft.
        return True

    def _decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode,
        num_speculative_steps: int,
    ) -> None:
        hidden_states = self._run_model(
            self.input_buffers.input_ids[:num_tokens_padded],
            self.input_buffers.positions[:num_tokens_padded],
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            self.decode_cudagraph_manager,
        )
        draft_tokens = self.sample_draft(
            hidden_states[:num_reqs],
            self.input_buffers.positions[:num_reqs],
            self.idx_mapping[:num_reqs],
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )

        self.draft_tokens[:num_reqs].scatter_(
            1,
            self.current_draft_step.expand(num_reqs, 1),
            draft_tokens.unsqueeze(1),
        )
        self.input_buffers.input_ids[:num_reqs].copy_(draft_tokens.int())
        # Device-side limit: graph replays see an auto-fit reduction, no host sync.
        torch.clamp(
            self.input_buffers.positions[:num_reqs] + 1,
            max=self.max_model_len_gpu - 1,
            out=self.input_buffers.positions[:num_reqs],
        )
        torch.clamp(
            self.input_buffers.seq_lens[:num_reqs] + 1,
            max=self.max_model_len_gpu,
            out=self.input_buffers.seq_lens[:num_reqs],
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,  # unused
        aux_hidden_states: list[torch.Tensor] | None,  # unused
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
        assert self.model is not None

        num_reqs = input_batch.num_reqs
        if num_speculative_tokens is None:
            num_speculative_tokens = self.num_speculative_steps
        skip_attn = dummy_run and skip_attn_for_dummy_run
        num_tokens_across_dp = (
            dp_sync_state.num_tokens_across_dp if dp_sync_state is not None else None
        )
        # The expanded prefill adds a correction token to each request.
        draft_seq_lens_cpu_upper_bound = (
            input_batch.seq_lens_cpu_upper_bound[:num_reqs] + 1
        )
        # Copy per-request temperature/seeds/idx_mapping into pre-allocated
        # buffers so sample_draft can read them without extra slicing.
        self._copy_request_inputs(
            num_reqs,
            input_batch.idx_mapping,
            temperature,
            seeds,
            dummy_run=dummy_run,
        )
        self.current_draft_step.zero_()

        if skip_attn:
            src_tokens = input_batch.num_tokens
            self.last_token_indices[:num_reqs] = self._accepted_last_indices(
                input_batch, num_rejected, num_reqs
            )
            hidden_states = self._run_model(
                input_batch.input_ids[:src_tokens],
                input_batch.positions[:src_tokens],
                None,
                None,
                num_tokens_across_dp,
            )
            self._sample_prefill_drafts(hidden_states, input_batch.positions, num_reqs)
        else:
            use_mamba_rollback = self._has_mamba_state and not dummy_run
            if use_mamba_rollback:
                req_state_idx = input_batch.idx_mapping[:num_reqs]
                qsl_gpu = input_batch.query_start_loc[: num_reqs + 1]
                q_lens_gpu = qsl_gpu[1:] - qsl_gpu[:-1]
                valid_req = req_state_idx >= 0
                is_first_chunk = input_batch.seq_lens[:num_reqs] <= q_lens_gpu
                new_reqs = valid_req & is_first_chunk
                if bool(new_reqs.any()):
                    self._mamba_has_checkpoint[req_state_idx[new_reqs].long()] = False
                is_continuation = torch.zeros(
                    num_reqs, dtype=torch.bool, device=self.device
                )
                if bool(valid_req.any()):
                    is_continuation[valid_req] = (~is_first_chunk[valid_req]) & (
                        self._mamba_has_checkpoint[req_state_idx[valid_req].long()]
                    )
                self._restore_mamba_checkpoints(req_state_idx, is_continuation)
                total_expanded, query_start_loc_cpu = (
                    self._prepare_mamba_prefill_inputs(
                        input_batch=input_batch,
                        last_sampled=last_sampled,
                        num_rejected=num_rejected,
                        is_continuation=is_continuation,
                    )
                )
                uniform_token_count = None
            else:
                total_expanded = prepare_prefill_inputs(
                    input_buffers=self.input_buffers,
                    input_batch=input_batch,
                    last_sampled=last_sampled,
                    num_rejected=num_rejected,
                    expanded_input_ids=self.expanded_input_ids,
                    expanded_positions=self.expanded_positions,
                    last_token_indices=self.last_token_indices,
                    max_num_reqs=self.max_num_reqs,
                    max_model_len=self.max_model_len,
                )
                max_query_len = int(input_batch.num_scheduled_tokens.max())
                uniform_token_count = get_uniform_decode_token_count(
                    num_reqs,
                    total_expanded,
                    max_query_len + 1,
                    input_batch.decode_graph_eligible,
                )
                query_start_loc_cpu = (
                    input_batch.query_start_loc_np[: num_reqs + 1]
                    + self.arange_np[: num_reqs + 1]
                )
            # Standalone AR prefill adds a correction-token slot per request,
            # so it needs a separate DP sync for the expanded batch.
            prefill_batch_desc, prefill_batch_sync = dispatch_cg_and_sync_dp(
                self.prefill_cudagraph_manager,
                num_reqs,
                total_expanded,
                uniform_token_count=uniform_token_count,
                dp_size=self.dp_size,
                dp_rank=self.dp_rank,
                need_eager=is_profile or use_mamba_rollback,
            )
            num_tokens_across_dp = (
                prefill_batch_sync.num_tokens_across_dp
                if prefill_batch_sync is not None
                else None
            )

            block_tables = self.block_tables
            assert block_tables is not None
            num_tokens = prefill_batch_desc.num_tokens
            num_reqs_padded = prefill_batch_desc.num_reqs or num_reqs

            slot_mappings = block_tables.compute_slot_mappings(
                self.idx_mapping[:num_reqs_padded],
                self.input_buffers.query_start_loc[: num_reqs_padded + 1],
                self.expanded_positions[:num_tokens],
                num_tokens,
                out=self.expanded_slot_mappings,
            )
            prefill_attn_md = self._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=prefill_batch_desc,
                query_start_loc_np=query_start_loc_cpu,
                seq_lens_cpu_upper_bound=draft_seq_lens_cpu_upper_bound,
                step=0,
                slot_mappings=slot_mappings,
            )
            kv_cache_config = self.kv_cache_config
            assert kv_cache_config is not None
            prefill_slot_maps_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            if prefill_batch_desc.cg_mode == CUDAGraphMode.FULL:
                assert self.prefill_cudagraph_manager is not None
                self.prefill_cudagraph_manager.run_fullgraph(prefill_batch_desc)
            else:
                self._prefill(
                    prefill_batch_desc.num_reqs or num_reqs,
                    prefill_batch_desc.num_tokens,
                    prefill_attn_md,
                    prefill_slot_maps_by_layer,
                    num_tokens_across_dp,
                    prefill_batch_desc.cg_mode,
                )
            if use_mamba_rollback:
                self._save_mamba_checkpoints(req_state_idx)
        if num_speculative_tokens <= 1:
            if num_speculative_tokens == 0:
                self.draft_tokens[:num_reqs].fill_(-1)
                return self.draft_tokens[:num_reqs]
            return self.draft_tokens[:num_reqs, :1]

        self._run_multi_step_decode(
            input_batch,
            num_rejected,
            num_reqs,
            skip_attn,
            dp_sync_state,
            draft_seq_lens_cpu_upper_bound,
            is_profile,
            num_speculative_tokens,
        )

        return self.draft_tokens[:num_reqs]


@triton.jit
def _prepare_prefill_inputs_kernel(
    target_input_ids_ptr,  # [src_tokens] int32
    target_positions_ptr,  # [src_tokens] int64
    last_sampled_ptr,  # [max_num_reqs] int32
    idx_mapping_ptr,  # [num_reqs] int64
    out_input_ids_ptr,  # [src_tokens + num_reqs] int32
    out_positions_ptr,  # [src_tokens + num_reqs] int64
    last_token_indices_ptr,  # [max_num_reqs] int64
    out_query_start_loc_ptr,  # [max_num_reqs + 1] int32
    out_seq_lens_ptr,  # [max_num_reqs] int32
    query_start_loc_ptr,  # [num_reqs + 1] int32
    seq_lens_ptr,  # [num_reqs] int32
    num_rejected_ptr,  # [num_reqs] int32
    max_num_reqs,
    max_model_len,
    BLOCK_SIZE: tl.constexpr,
):
    """Per-request step-0 input preparation for the standalone AR speculator.

    Output layout for request i (out_start = query_start_loc[i] + i):
        [out_start,              out_start + num_valid)      accepted tokens
        [out_start + num_valid]                              correction token
        (out_start + num_valid, out_start + total_out)      rejected slots

    where num_valid  = query_lens[i] - num_rejected[i]
          total_out  = query_lens[i] + 1
    """
    req_idx = tl.program_id(0)
    num_reqs = tl.num_programs(0)

    req_state_idx = tl.load(idx_mapping_ptr + req_idx)

    q_start = tl.load(query_start_loc_ptr + req_idx)
    q_next = tl.load(query_start_loc_ptr + req_idx + 1)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    num_rejected = tl.load(num_rejected_ptr + req_idx)

    num_valid = q_next - q_start - num_rejected
    correction_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
    start_pos = tl.load(target_positions_ptr + q_start)
    out_start = q_start + req_idx
    total_out = q_next - q_start + 1

    for i in range(0, total_out, BLOCK_SIZE):
        j = i + tl.arange(0, BLOCK_SIZE)
        in_bounds = j < total_out

        is_valid = j < num_valid
        is_correction = j == num_valid
        src_idx = q_start + j
        token_ids = tl.load(target_input_ids_ptr + src_idx, mask=is_valid, other=0)
        positions = tl.minimum(start_pos + j, max_model_len - 1)
        token_ids = tl.where(is_correction, correction_token, token_ids)

        out_idx = out_start + j
        tl.store(out_input_ids_ptr + out_idx, token_ids, mask=in_bounds)
        tl.store(out_positions_ptr + out_idx, positions, mask=in_bounds)

    tl.store(last_token_indices_ptr + req_idx, out_start + num_valid)
    tl.store(out_query_start_loc_ptr + req_idx, out_start)
    # seqlen_k for the expanded prefill attention:
    #   pre_existing = seq_len - query_len (draft KV before this round)
    #   expanded_query_len = query_len + 1 (adds correction token)
    #   seqlen_k = pre_existing + expanded_query_len = seq_len + 1
    # num_rejected does NOT change seqlen_k — the expanded query always has
    # query_len+1 slots. Rejected positions write temporary KV entries that
    # are overwritten with valid tokens in a later round.
    new_seq_len = tl.minimum(seq_len + 1, max_model_len)
    tl.store(out_seq_lens_ptr + req_idx, new_seq_len)

    if req_idx == num_reqs - 1:
        total_expanded = out_start + total_out
        tl.store(out_query_start_loc_ptr + num_reqs, total_expanded)
        for i in range(num_reqs + 1, max_num_reqs + 1, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block <= max_num_reqs
            tl.store(out_query_start_loc_ptr + block, total_expanded, mask=mask)
        for i in range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(out_seq_lens_ptr + block, 0, mask=mask)
            tl.store(last_token_indices_ptr + block, 0, mask=mask)


def prepare_prefill_inputs(
    input_buffers: InputBuffers,
    input_batch: InputBatch,
    last_sampled: torch.Tensor,  # [max_num_reqs] int64
    num_rejected: torch.Tensor,  # [num_reqs]     int64
    expanded_input_ids: torch.Tensor,  # [max_tokens + max_reqs] int32
    expanded_positions: torch.Tensor,  # [max_tokens + max_reqs] int64
    last_token_indices: torch.Tensor,  # [max_num_reqs] int64
    max_num_reqs: int,
    max_model_len: int,
) -> int:
    """Call _prepare_prefill_inputs_kernel and return total_expanded tokens.

    Side-effects (kernel writes):
      - expanded_input_ids, expanded_positions
      - last_token_indices
      - input_buffers.query_start_loc  (expanded: original[i] + i)
      - input_buffers.seq_lens         (= target_seq_lens - num_rejected + 1)
    """
    num_reqs = input_batch.num_reqs
    src_tokens = input_batch.num_tokens
    qsl_np = input_batch.query_start_loc_np
    query_lens = qsl_np[1 : num_reqs + 1] - qsl_np[:num_reqs]
    max_total_out = int(query_lens.max()) + 2  # +1 correction, +1 alignment
    BLOCK_SIZE = min(512, next_power_of_2(max_total_out))

    _prepare_prefill_inputs_kernel[(num_reqs,)](
        input_batch.input_ids,
        input_batch.positions,
        last_sampled.int(),
        input_batch.idx_mapping,
        expanded_input_ids,
        expanded_positions,
        last_token_indices,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        input_batch.query_start_loc,
        input_batch.seq_lens,
        num_rejected.int(),
        max_num_reqs,
        max_model_len,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return src_tokens + num_reqs
