# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional Ministral backbone for NemotronForDecision checkpoints, and
its packed read: FlashAttention over the sequences of `nemotron_packed_layout`
and the model state that feeds it. A block-causal checkpoint reads over the
KV cache instead, in the attention sequences of `nemotron_block_causal`."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from vllm.model_executor.models.mistral import MistralAttention
from vllm.model_executor.models.nemotron_block_causal import (
    BlockCausalSpec,
    BlockLayout,
    request_layout,
    split_segments,
)
from vllm.model_executor.models.nemotron_packed_layout import (
    MAX_KEY_ROWS,
    cannot_pack,
    packed_sequences,
    segment_lengths,
    segment_positions,
    sequence_groups,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends import flash_attn
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.encoder_only import EncoderOnlyModelState
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.states import RequestState


@dataclass(slots=True)
class PackedAttention:
    """One attention call of a step that holds packed reads: consecutive
    sequences, each with its own keys."""

    rows: slice
    """The call's query rows."""
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    kv_rows: torch.Tensor
    """The key and value rows of every sequence, one sequence after another."""
    max_seqlen_q: int
    max_seqlen_k: int


def packed_attention(
    query_start_loc: list[int],
    layouts: list[list[int] | None],
    device: torch.device,
    max_key_rows: int = MAX_KEY_ROWS,
) -> list[PackedAttention]:
    """The attention calls of a step: all its sequences, in as many calls as
    `max_key_rows` asks for."""
    q_lens, k_lens, kv_rows = packed_sequences(query_start_loc, layouts)
    q_ends = np.cumsum([0, *q_lens])
    k_ends = np.cumsum([0, *k_lens])
    calls = []
    for first, last in sequence_groups(k_lens, max_key_rows):
        calls.append(
            PackedAttention(
                rows=slice(int(q_ends[first]), int(q_ends[last])),
                cu_seqlens_q=_cu_seqlens(q_lens[first:last], device),
                cu_seqlens_k=_cu_seqlens(k_lens[first:last], device),
                kv_rows=async_tensor_h2d(kv_rows[k_ends[first] : k_ends[last]], device),
                max_seqlen_q=max(q_lens[first:last]),
                max_seqlen_k=max(k_lens[first:last]),
            )
        )
    return calls


def _cu_seqlens(lens: list[int], device: torch.device) -> torch.Tensor:
    return async_tensor_h2d(np.cumsum([0, *lens], dtype=np.int32), device)


class NemotronPackedReadImpl(FlashAttentionImpl):
    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        packed: list[PackedAttention] | None = getattr(attn_metadata, "packed", None)
        if packed is None:
            return super()._forward_encoder_attention(
                query, key, value, output, attn_metadata, layer
            )
        assert self.vllm_flash_attn_version is not None
        # The call of the base class, with each sequence's own keys.
        for call in packed:
            descale_shape = (call.cu_seqlens_q.shape[0] - 1, self.num_kv_heads)
            flash_attn.flash_attn_varlen_func(
                q=query[call.rows],
                k=key.index_select(0, call.kv_rows),
                v=value.index_select(0, call.kv_rows),
                out=output[call.rows],
                cu_seqlens_q=call.cu_seqlens_q,
                cu_seqlens_k=call.cu_seqlens_k,
                max_seqlen_q=call.max_seqlen_q,
                max_seqlen_k=call.max_seqlen_k,
                softmax_scale=self.scale,
                causal=False,
                alibi_slopes=self.alibi_slopes,
                window_size=None,
                softcap=self.logits_soft_cap,
                fa_version=self.vllm_flash_attn_version,
                q_descale=layer._q_scale.expand(descale_shape)  # type: ignore[operator]
                if self.supports_quant_query_input
                else None,
                k_descale=layer._k_scale.expand(descale_shape),  # type: ignore[operator]
                v_descale=layer._v_scale.expand(descale_shape),  # type: ignore[operator]
                num_splits=1 if self.batch_invariant_enabled else 0,
                s_aux=self.sinks,
            )
        return output


class NemotronPackedReadBackend(FlashAttentionBackend):
    """FlashAttention whose encoder attention also runs packed reads."""

    @staticmethod
    def get_impl_cls() -> type[FlashAttentionImpl]:
        return NemotronPackedReadImpl


class NemotronPackedReadModelState(EncoderOnlyModelState):
    """Encoder-only state that also runs packed reads: restarts each
    question's positions and gives the attention its sequences."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # req_id -> segment lengths and the position of every prompt token
        self.layouts: dict[str, tuple[list[int], torch.Tensor]] = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        lengths = segment_lengths(
            new_req_data.sampling_params, new_req_data.prompt_token_ids
        )
        if lengths is not None:
            self.layouts[new_req_data.req_id] = (lengths, segment_positions(lengths))

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.layouts.pop(req_id, None)

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        support, backend = super().get_additional_cg_support()
        if support == AttentionCGSupport.ALWAYS:
            # A full graph replays the sequences of its capture.
            return AttentionCGSupport.UNIFORM_BATCH, NemotronPackedReadBackend.__name__
        return support, backend

    def _scheduled_layouts(
        self, input_batch: InputBatch
    ) -> list[tuple[list[int], torch.Tensor] | None] | None:
        """The layout of each request of the step that runs a whole packed
        prompt; None when the step has no such request."""
        if not self.layouts:
            return None
        layouts = [
            layout
            if (layout := self.layouts.get(req_id)) is not None
            and input_batch.num_computed_tokens_np[i] == 0
            and input_batch.num_scheduled_tokens[i] == len(layout[1])
            else None
            for i, req_id in enumerate(input_batch.req_ids)
        ]
        return layouts if any(layout is not None for layout in layouts) else None

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        layouts = self._scheduled_layouts(input_batch)
        if layouts is not None:
            # In place: CUDA graphs replay the address of the runner's buffer.
            for start, layout in zip(input_batch.query_start_loc_np, layouts):
                if layout is not None:
                    positions = layout[1]
                    async_tensor_h2d(
                        positions,
                        out=input_batch.positions[start : start + len(positions)],
                    )
        return model_inputs

    def _build_encoder_attn_metadata(
        self, input_batch: InputBatch, cudagraph_mode: CUDAGraphMode, for_capture: bool
    ) -> dict[str, Any]:
        attn_metadata = super()._build_encoder_attn_metadata(
            input_batch, cudagraph_mode, for_capture
        )
        layouts = None if for_capture else self._scheduled_layouts(input_batch)
        if layouts is None:
            return attn_metadata
        assert cudagraph_mode != CUDAGraphMode.FULL, "a packed read in a full graph"
        packed = packed_attention(
            input_batch.query_start_loc_np[: input_batch.num_reqs + 1].tolist(),
            [None if layout is None else layout[0] for layout in layouts],
            self.device,
        )
        for metadata in attn_metadata.values():
            metadata.packed = packed
        return attn_metadata


class NemotronBlockCausalModelState(DefaultModelState):
    """Block-causal reads over the KV cache: one non-causal attention
    sequence per block of a prefill chunk, whose keys end with its block."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        spec = BlockCausalSpec.from_config(self.model_config.hf_config)
        assert spec is not None
        self.block_causal = spec
        # req_index -> the layout of its prompt
        self.layouts: dict[int, BlockLayout] = {}
        self.req_indices: dict[str, int] = {}

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        assert new_req_data.prompt_token_ids is not None
        self.req_indices[new_req_data.req_id] = req_index
        self.layouts[req_index] = request_layout(
            self.block_causal, new_req_data.prompt_token_ids
        )

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        if (req_index := self.req_indices.pop(req_id, None)) is not None:
            self.layouts.pop(req_index, None)

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        # The sequences of a prefill step vary; a step of one token per
        # request reads the same with or without a causal mask.
        return (
            AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
            NemotronBlockCausalModelState.__name__,
        )

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: Any,
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: Any = None,
    ) -> dict[str, Any]:
        if for_capture or cudagraph_mode == CUDAGraphMode.FULL:
            # One token per request (get_additional_cg_support).
            return super().prepare_attn(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture=for_capture,
                ubatch_idx=ubatch_idx,
                model_specific_attn_metadata=model_specific_attn_metadata,
            )
        num_reqs = input_batch.num_reqs
        segments = split_segments(
            input_batch.query_start_loc_np[: num_reqs + 1],
            input_batch.num_computed_prefill_tokens_np[:num_reqs],
            [self.layouts.get(int(i)) for i in input_batch.idx_mapping_np[:num_reqs]],
        )
        rows = np.asarray(segments.rows, dtype=np.intp)
        query_start_loc = np.asarray(segments.query_start_loc, dtype=np.int32)
        seq_lens = np.asarray(segments.seq_lens, dtype=np.int32)
        rows_gpu = async_tensor_h2d(rows, self.device)
        return build_attn_metadata(
            attn_groups=attn_groups,
            num_reqs=len(rows),
            num_tokens=input_batch.num_tokens,
            query_start_loc_gpu=async_tensor_h2d(query_start_loc, self.device),
            query_start_loc_cpu=torch.from_numpy(query_start_loc),
            max_query_len=int(np.diff(query_start_loc).max()),
            seq_lens=async_tensor_h2d(seq_lens, self.device),
            max_seq_len=int(seq_lens.max()),
            block_tables=tuple(
                table.index_select(0, rows_gpu) for table in block_tables
            ),
            slot_mappings=slot_mappings,
            kv_cache_config=kv_cache_config,
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens),
            positions=input_batch.positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np[rows]),
            causal=False,
            req_idx=input_batch.idx_mapping_np[rows],
            ubatch_idx=ubatch_idx,
        )


class NemotronDecisionAttention(MistralAttention):
    def _get_llama_4_attn_scale(self, positions: torch.Tensor) -> torch.Tensor:
        # Ministral3 rounds the scale to the query dtype before multiplying.
        return super()._get_llama_4_attn_scale(positions).to(self.rotary_emb.dtype)


class NemotronPackedReadAttention(NemotronDecisionAttention):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("attn_type") == AttentionType.ENCODER_ONLY:
            kwargs["attn_backend"] = NemotronPackedReadBackend
        super().__init__(**kwargs)


class NemotronDecisionDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Without packed reads the layer has the backend the selector chooses.
        packs = cannot_pack(vllm_config) is None
        super().__init__(
            vllm_config,
            prefix=prefix,
            attn_layer_type=(
                NemotronPackedReadAttention if packs else NemotronDecisionAttention
            ),
        )


class NemotronForDecision(LlamaForCausalLM):
    """Score the final prompt position with the checkpoint's vocabulary head."""

    hf_to_vllm_mapper = LlamaModel.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_prefix={"encoder.": "model.", "diffusion_head.": "lm_head."}
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=NemotronDecisionDecoderLayer,
        )
        if BlockCausalSpec.from_config(vllm_config.model_config.hf_config):
            self.get_model_state_cls = self._block_causal_model_state_cls
        elif cannot_pack(vllm_config) is None:
            # Otherwise the model runner resolves the stock encoder-only state.
            self.get_model_state_cls = self._packed_read_model_state_cls

    @staticmethod
    def _packed_read_model_state_cls() -> type[ModelState]:
        return NemotronPackedReadModelState

    @staticmethod
    def _block_causal_model_state_cls() -> type[ModelState]:
        return NemotronBlockCausalModelState

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
