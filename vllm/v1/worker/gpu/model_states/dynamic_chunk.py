# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM V1 ModelState and sampler for dual-clock dynamic-chunking models."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.dynamic_chunk.config import DynamicChunkConfig
from vllm.v1.worker.gpu.dynamic_chunk.executor import DualClockExecutor
from vllm.v1.worker.gpu.dynamic_chunk.protocol import DualClockModel
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.interface import (
    ModelSpecificAttnMetadata,
    ModelState,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

MAX_MACRO_OUT_WIDTH = 16
_NO_PENALTIES_STATE = SimpleNamespace(output_bin_counts=None)


class DynamicChunkSampler:
    """Zero-sync sampler reading multi-byte GPU outputs from `DualClockExecutor`."""

    def __init__(self, state: "DynamicChunkModelState", base_sampler: Any) -> None:
        self.state = state
        self.penalties_state = _NO_PENALTIES_STATE
        self.compute_nans = False
        self._base_sampler = base_sampler

    def add_request(self, req_index: int, sampling_params: Any) -> None:
        self._base_sampler.add_request(req_index, sampling_params)

    def remove_request(self, req_index: int) -> None:
        if hasattr(self._base_sampler, "remove_request"):
            self._base_sampler.remove_request(req_index)

    def apply_staged_writes(self) -> None:
        self._base_sampler.apply_staged_writes()

    def get_logprobs_dims(self, idx_mapping_np: np.ndarray) -> tuple[int, int]:
        del idx_mapping_np
        return (0, 0)

    def profile_run(self, hidden_states: torch.Tensor) -> None:
        del hidden_states

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        del logits
        n = input_batch.num_reqs
        return SamplerOutput(
            sampled_token_ids=self.state.step_sampled_tokens[:n],
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=self.state.step_num_sampled[:n],
            num_rejected=self.state.step_num_rejected[:n],
            sampling_mask_tensors=None,
        )


class DynamicChunkModelState(ModelState):
    """V1 `ModelState` driving `DualClockExecutor` for dynamic-chunking models."""

    num_new_sampled_tokens_per_step: int = 1

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.dc_config = DynamicChunkConfig.from_vllm_config(vllm_config)
        self.dual_model: DualClockModel = model  # type: ignore[assignment]
        self.executor = DualClockExecutor(
            vllm_config=vllm_config,
            model=self.dual_model,
            cfg=self.dc_config,
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_out_width=MAX_MACRO_OUT_WIDTH,
            device=device,
        )
        self._req_id_to_index: dict[str, int] = {}
        self._req_temp: dict[int, float] = {}
        self._attn_groups_ref: list[list[AttentionGroup]] | None = None
        self._block_tables_ref: BlockTables | None = None
        self._kv_cache_config_ref: KVCacheConfig | None = None
        self._attn_layers: list[Any] = []
        self._attn_layer_names: list[str] = []
        self._attn_builders: list[Any] = []
        self._layer_kv_group_ids: list[int] = []
        self._initial_num_blocks: int = 0
        self._bound_num_blocks: int = 0
        self._is_real_batch: bool = False
        self._kv_ready: bool = False
        self._kv_extended: bool = False

        self._out_ring_depth = 4
        self._out_ring_idx = 0
        self._ring_sampled_tokens = torch.full(
            (self._out_ring_depth, self.max_num_reqs, MAX_MACRO_OUT_WIDTH),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._ring_num_sampled = torch.zeros(
            (self._out_ring_depth, self.max_num_reqs), dtype=torch.int32, device=device
        )
        self._ring_num_rejected = torch.zeros(
            (self._out_ring_depth, self.max_num_reqs), dtype=torch.int32, device=device
        )
        self._ring_committed_chunks = torch.zeros(
            (self._out_ring_depth, self.max_num_reqs), dtype=torch.int32, device=device
        )
        self.step_sampled_tokens = self._ring_sampled_tokens[0]
        self.step_num_sampled = self._ring_num_sampled[0]
        self.step_num_rejected = self._ring_num_rejected[0]
        self.step_committed_chunks = self._ring_committed_chunks[0]
        self._dummy_hidden = torch.zeros(
            (max(self.max_num_tokens, self.max_num_reqs, 1), 1),
            dtype=self.dtype,
            device=device,
        )
        self._dec_rows_gpu = torch.zeros(
            (self.max_num_reqs,), dtype=torch.long, device=device
        )

    def get_supported_generation_tasks(self) -> tuple[Any, ...]:
        return ("generate",)

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        return AttentionCGSupport.NEVER, "dynamic_chunk_inner_cudagraph"

    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        return DynamicChunkSampler(self, sampler), None

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        del sampler, hidden_states
        # Reserve headroom during profile_run for the inner CUDA graph pool.
        if self.executor.is_moe_model:
            reserve_bytes = int(2.0 * 1024**3)
        elif self.dual_model.num_global_layers >= 24:
            reserve_bytes = int(1.5 * 1024**3)
        else:
            reserve_bytes = int(0.8 * 1024**3)
        _ = torch.empty((reserve_bytes,), dtype=torch.uint8, device=self.device)
        return True

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        self._req_id_to_index[new_req_data.req_id] = req_index
        sp = new_req_data.sampling_params
        temp = 0.0 if (sp is None or sp.temperature < 1e-5) else float(sp.temperature)
        ign_eos = bool(sp is not None and sp.ignore_eos)
        self._req_temp[req_index] = temp
        self.executor.reset_request_slot(req_index, temp, ignore_eos=ign_eos)

    def remove_request(self, req_id: str) -> None:
        idx = self._req_id_to_index.pop(req_id, None)
        if idx is not None:
            self._req_temp.pop(idx, None)
            self.executor.reset_request_slot(idx, 0.0)

    def on_kv_cache_extended(self) -> None:
        """Finalize KV cache bindings after extensible KV cache commits."""
        self._kv_extended = True
        self.ensure_kv_finalized()

    @torch.inference_mode()
    def ensure_kv_finalized(self) -> None:
        """Bind final KV cache views and capture inner CUDA graphs once."""
        if (
            self._kv_cache_config_ref is None
            or self._block_tables_ref is None
            or not self._attn_layers
        ):
            return
        if (
            self.vllm_config.cache_config.enable_extensible_kv_cache
            and not self._kv_extended
        ):
            return
        final_blocks = int(self._kv_cache_config_ref.num_blocks)
        min_ready_blocks = max(2, len(self._kv_cache_config_ref.kv_cache_groups))
        if final_blocks <= min_ready_blocks:
            return
        if self._kv_ready and self._bound_num_blocks == final_blocks:
            return

        kv_caches = [
            layer.kv_cache[0] if isinstance(layer.kv_cache, list) else layer.kv_cache
            for layer in self._attn_layers
        ]
        src_bts = [bt.gpu for bt in self._block_tables_ref.block_tables]
        block_sizes = [int(bs) for bs in self._block_tables_ref.block_sizes]
        self.executor.bind_kv_cache(
            kv_caches=kv_caches,
            attn_layers=self._attn_layers,
            attn_builders=self._attn_builders,
            src_block_tables=src_bts,
            group_block_sizes=block_sizes,
            layer_kv_group_ids=self._layer_kv_group_ids,
            num_gpu_blocks=final_blocks,
        )
        self._bound_num_blocks = final_blocks
        self._kv_ready = True
        self.executor.calibrate_and_capture(
            use_cudagraphs=not self.model_config.enforce_eager
        )

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        self._kv_cache_config_ref = kv_cache_config
        self._block_tables_ref = block_tables
        layers_dict = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
        )
        ordered_names = sorted(
            layers_dict.keys(),
            key=lambda name: int(
                next(part for part in reversed(name.split(".")) if part.isdigit())
            ),
        )
        attn_layers = [layers_dict[name] for name in ordered_names]

        name_to_gid: dict[str, int] = {}
        for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
            for lname in grp.layer_names:
                name_to_gid[lname] = gid
        layer_gids = [name_to_gid.get(name, 0) for name in ordered_names]
        num_groups = max(1, len(kv_cache_config.kv_cache_groups))

        builders: list[Any] = []
        for gid in range(num_groups):
            if (
                self._attn_groups_ref is not None
                and gid < len(self._attn_groups_ref)
                and self._attn_groups_ref[gid]
            ):
                builders.append(self._attn_groups_ref[gid][0].get_metadata_builder(0))
            else:
                grp_layer_idx = next(
                    (i for i, g in enumerate(layer_gids) if g == gid), 0
                )
                grp_names = [
                    n for n, g in zip(ordered_names, layer_gids) if g == gid
                ] or ordered_names
                attn_cls = attn_layers[grp_layer_idx].get_attn_backend()
                spec = (
                    attn_layers[grp_layer_idx]
                    .get_kv_cache_config(self.vllm_config)
                    .spec
                )
                builders.append(
                    attn_cls.get_builder_cls()(
                        spec, grp_names, self.vllm_config, self.device
                    )
                )

        self._attn_layers = attn_layers
        self._attn_layer_names = ordered_names
        self._attn_builders = builders
        self._layer_kv_group_ids = layer_gids
        self._initial_num_blocks = int(kv_cache_config.num_blocks)
        self._kv_ready = False
        self._kv_extended = False
        self._bound_num_blocks = 0

        if (
            not self.vllm_config.cache_config.enable_extensible_kv_cache
            and kv_cache_config.num_blocks > 2
        ):
            self.ensure_kv_finalized()

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        del input_batch, block_tables, kv_cache_config, num_computed_tokens
        self._is_real_batch = True

    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        del scheduled_encoder_inputs, input_batch, req_states
        return None

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        del num_reqs
        return {"inputs_embeds": self._dummy_hidden[: max(1, num_tokens)]}

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        del (
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        self._attn_groups_ref = attn_groups
        return {}

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, Any]:
        is_real = self._is_real_batch
        self._is_real_batch = False

        r_slot = self._out_ring_idx
        self._out_ring_idx = (r_slot + 1) & (self._out_ring_depth - 1)
        self.step_sampled_tokens = self._ring_sampled_tokens[r_slot]
        self.step_num_sampled = self._ring_num_sampled[r_slot]
        self.step_num_rejected = self._ring_num_rejected[r_slot]
        self.step_committed_chunks = self._ring_committed_chunks[r_slot]

        if not self._kv_ready and is_real:
            self.ensure_kv_finalized()

        if not self._kv_ready:
            n_w = input_batch.num_reqs
            if n_w > 0:
                self.step_sampled_tokens[:n_w].fill_(-1)
                self.step_sampled_tokens[:n_w, 0].zero_()
                self.step_num_sampled[:n_w].fill_(1)
                self.step_num_rejected[:n_w].zero_()
            return {}

        if not is_real or input_batch.num_reqs == 0:
            if self.executor.needs_dp_moe_sync:
                self.executor.run_prefill_batch([], [], [], [], [])
                self.executor.execute_decode_batch(
                    [], self.step_sampled_tokens[:1], self.step_num_sampled[:1], []
                )
            return {
                "inputs_embeds": self._dummy_hidden[
                    : max(1, input_batch.num_tokens_after_padding)
                ]
            }

        n_reqs = input_batch.num_reqs
        slots_np = input_batch.idx_mapping_np[:n_reqs]

        self.step_sampled_tokens[:n_reqs].fill_(-1)
        self.step_num_sampled[:n_reqs].zero_()
        self.step_num_rejected[:n_reqs].zero_()

        prefill_rows: list[int] = []
        prefill_slots: list[int] = []
        prefill_slices: list[torch.Tensor] = []
        prefill_first: list[bool] = []
        prefill_last: list[bool] = []
        prefill_temps: list[float] = []

        if not input_batch.has_prefill:
            decode_slots: list[int] = slots_np.tolist()
            decode_rows: list[int] = list(range(n_reqs))
        else:
            decode_rows = []
            decode_slots = []
            num_sched_np = input_batch.num_scheduled_tokens[:n_reqs]
            q_starts_np = input_batch.query_start_loc_np[: n_reqs + 1]
            num_comp_np = req_states.num_computed_tokens_np[slots_np]
            prompt_len_np = req_states.prompt_len.np[slots_np]
            for r in range(n_reqs):
                slot = int(slots_np[r])
                comp = int(num_comp_np[r])
                plen = int(prompt_len_np[r])
                sched = int(num_sched_np[r])
                q0 = int(q_starts_np[r])
                q1 = int(q_starts_np[r + 1])

                if comp < plen:
                    prefill_rows.append(r)
                    prefill_slots.append(slot)
                    prefill_slices.append(input_batch.input_ids[q0:q1])
                    prefill_first.append(comp == 0)
                    prefill_last.append(comp + sched >= plen)
                    prefill_temps.append(self._req_temp.get(slot, 0.0))
                else:
                    decode_rows.append(r)
                    decode_slots.append(slot)

        if prefill_slots or self.executor.needs_dp_moe_sync:
            _, first_toks = self.executor.run_prefill_batch(
                slot_ids=prefill_slots,
                byte_slices=prefill_slices,
                is_first_slices=prefill_first,
                is_last_slices=prefill_last,
                temperatures=prefill_temps,
            )
            for row_idx, is_last, tok_val in zip(
                prefill_rows, prefill_last, first_toks
            ):
                if is_last and tok_val >= 0:
                    self.step_sampled_tokens[row_idx, 0].fill_(int(tok_val))
                    self.step_num_sampled[row_idx].fill_(1)
                self.step_num_rejected[row_idx].zero_()

        if decode_slots or self.executor.needs_dp_moe_sync:
            self.executor.execute_decode_batch(
                decode_req_indices=decode_slots,
                out_tokens_gpu=self.step_sampled_tokens[:n_reqs],
                out_counts_gpu=self.step_num_sampled[:n_reqs],
                decode_batch_rows=decode_rows,
            )
            if decode_rows:
                n_dec = len(decode_rows)
                if n_dec == n_reqs:
                    q_lens = (
                        input_batch.query_start_loc[1 : n_reqs + 1]
                        - input_batch.query_start_loc[:n_reqs]
                    )
                    self.step_num_rejected[:n_reqs].copy_(
                        q_lens - self.step_num_sampled[:n_reqs]
                    )
                else:
                    dec_rows_t = self.executor._stage_i64(
                        decode_rows, self._dec_rows_gpu
                    )
                    q_lens = (
                        input_batch.query_start_loc[dec_rows_t + 1]
                        - input_batch.query_start_loc[dec_rows_t]
                    )
                    rej = q_lens - self.step_num_sampled[dec_rows_t]
                    self.step_num_rejected.index_copy_(0, dec_rows_t, rej)

        batch_slots_gpu = input_batch.idx_mapping[:n_reqs].clamp(min=0).long()
        self.step_committed_chunks[:n_reqs].copy_(
            self.executor.chunk_lens[batch_slots_gpu]
        )

        return {
            "inputs_embeds": self._dummy_hidden[
                : max(1, input_batch.num_tokens_after_padding)
            ]
        }
