# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bidirectional Ministral backbone for NemotronForDecision checkpoints, and
its packed read: FlashAttention over the sequences of `nemotron_packed_layout`
and the model state that feeds it. With `decision_sparse_read`, the later
layers of a long read run over the rows of `nemotron_sparse_read`."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from vllm.model_executor.models.mistral import MistralAttention
from vllm.model_executor.models.nemotron_packed_layout import (
    MAX_KEY_ROWS,
    cannot_pack,
    packed_sequences,
    segment_lengths,
    segment_positions,
    sequence_groups,
)
from vllm.model_executor.models.nemotron_sparse_read import (
    SparsePlan,
    SparseReadBatch,
    SparseReadSpec,
    attention_mass,
    sparse_plan,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.sequence import IntermediateTensors
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.v1.attention.backends import flash_attn
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
)
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.worker.gpu.input_batch import InputBatch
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
        return packed_flash_attention(self, layer, query, key, value, output, packed)


def packed_flash_attention(
    impl: FlashAttentionImpl,
    layer: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    packed: list[PackedAttention],
) -> torch.Tensor:
    """The encoder attention call of `impl`, with each sequence's own keys."""
    assert impl.vllm_flash_attn_version is not None
    for call in packed:
        descale_shape = (call.cu_seqlens_q.shape[0] - 1, impl.num_kv_heads)
        flash_attn.flash_attn_varlen_func(
            q=query[call.rows],
            k=key.index_select(0, call.kv_rows),
            v=value.index_select(0, call.kv_rows),
            out=output[call.rows],
            cu_seqlens_q=call.cu_seqlens_q,
            cu_seqlens_k=call.cu_seqlens_k,
            max_seqlen_q=call.max_seqlen_q,
            max_seqlen_k=call.max_seqlen_k,
            softmax_scale=impl.scale,
            causal=False,
            alibi_slopes=impl.alibi_slopes,
            window_size=None,
            softcap=impl.logits_soft_cap,
            fa_version=impl.vllm_flash_attn_version,
            q_descale=layer._q_scale.expand(descale_shape)  # type: ignore[operator]
            if impl.supports_quant_query_input
            else None,
            k_descale=layer._k_scale.expand(descale_shape),  # type: ignore[operator]
            v_descale=layer._v_scale.expand(descale_shape),  # type: ignore[operator]
            num_splits=1 if impl.batch_invariant_enabled else 0,
            s_aux=impl.sinks,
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


class NemotronSparseReadModelState(EncoderOnlyModelState):
    """Encoder-only state that also runs sparse reads: plans each long prompt
    when it is added, and gives the attention metadata of a step the plans of
    its requests."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        spec = SparseReadSpec.from_config(self.model_config.hf_config)
        assert spec is not None
        self.sparse_read = spec
        self.sparse_plans: dict[str, SparsePlan] = {}

    def _sparse_plan(self, new_req_data: NewRequestData) -> SparsePlan | None:
        assert new_req_data.prompt_token_ids is not None
        return sparse_plan(
            self.sparse_read,
            new_req_data.prompt_token_ids,
            params=new_req_data.sampling_params,
        )

    def _packed_lengths(self, input_batch: InputBatch) -> list[list[int] | None]:
        return [None] * input_batch.num_reqs

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        if (plan := self._sparse_plan(new_req_data)) is not None:
            self.sparse_plans[new_req_data.req_id] = plan

    def remove_request(self, req_id: str) -> None:
        super().remove_request(req_id)
        self.sparse_plans.pop(req_id, None)

    def _build_encoder_attn_metadata(
        self, input_batch: InputBatch, cudagraph_mode: CUDAGraphMode, for_capture: bool
    ) -> dict[str, Any]:
        attn_metadata = super()._build_encoder_attn_metadata(
            input_batch, cudagraph_mode, for_capture
        )
        # A full CUDA graph replays the dense read; a piecewise step calls the
        # model, whose sparse layers then run eagerly.
        if for_capture or cudagraph_mode == CUDAGraphMode.FULL or not self.sparse_plans:
            return attn_metadata
        plans = [
            plan
            if (plan := self.sparse_plans.get(req_id)) is not None
            and input_batch.num_computed_tokens_np[i] == 0
            and input_batch.num_scheduled_tokens[i] == plan.num_tokens
            else None
            for i, req_id in enumerate(input_batch.req_ids)
        ]
        if any(plan is not None for plan in plans):
            batch = SparseReadBatch(
                input_batch.query_start_loc_np[: input_batch.num_reqs + 1].tolist(),
                plans,
                self._packed_lengths(input_batch),
            )
            for metadata in attn_metadata.values():
                metadata.sparse_read = batch
        return attn_metadata


class NemotronPackedSparseReadModelState(
    NemotronSparseReadModelState, NemotronPackedReadModelState
):
    """Packed reads and sparse reads: a packed read ranks its shared tokens."""

    def _sparse_plan(self, new_req_data: NewRequestData) -> SparsePlan | None:
        layout = self.layouts.get(new_req_data.req_id)
        assert new_req_data.prompt_token_ids is not None
        return sparse_plan(
            self.sparse_read,
            new_req_data.prompt_token_ids,
            None if layout is None else layout[0],
            new_req_data.sampling_params,
        )

    def _packed_lengths(self, input_batch: InputBatch) -> list[list[int] | None]:
        layouts = self._scheduled_layouts(input_batch)
        if layouts is None:
            return [None] * input_batch.num_reqs
        return [None if layout is None else layout[0] for layout in layouts]


class NemotronDecisionAttention(MistralAttention):
    def _get_llama_4_attn_scale(self, positions: torch.Tensor) -> torch.Tensor:
        # Ministral3 rounds the scale to the query dtype before multiplying.
        return super()._get_llama_4_attn_scale(positions).to(self.rotary_emb.dtype)

    def query_key_value(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The query, key and value rows that `forward` attends with."""
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        if self.do_llama_4_scaling:
            attn_scale = self._get_llama_4_attn_scale(positions)
            q = (q * attn_scale).to(q.dtype)
        return q, k, v

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        q, k, v = self.query_key_value(positions, hidden_states)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output


class NemotronPackedReadAttention(NemotronDecisionAttention):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("attn_type") == AttentionType.ENCODER_ONLY:
            kwargs["attn_backend"] = NemotronPackedReadBackend
        super().__init__(**kwargs)


class NemotronSparseReadAttention(NemotronDecisionAttention):
    def __init__(self, **kwargs: Any) -> None:
        if kwargs.get("attn_type") == AttentionType.ENCODER_ONLY:
            kwargs["attn_backend"] = FlashAttentionBackend
        super().__init__(**kwargs)


class NemotronDecisionDecoderLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Without packed or sparse reads the layer has the backend the
        # selector chooses.
        if cannot_pack(vllm_config) is None:
            attention = NemotronPackedReadAttention
        elif SparseReadSpec.from_config(vllm_config.model_config.hf_config):
            attention = NemotronSparseReadAttention
        else:
            attention = NemotronDecisionAttention
        super().__init__(vllm_config, prefix=prefix, attn_layer_type=attention)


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
        self.sparse_read = SparseReadSpec.from_config(
            vllm_config.model_config.hf_config
        )
        packs = cannot_pack(vllm_config) is None
        if self.sparse_read is not None:
            self.get_model_state_cls = (
                self._packed_sparse_read_model_state_cls
                if packs
                else self._sparse_read_model_state_cls
            )
        elif packs:
            # Otherwise the model runner resolves the stock encoder-only state.
            self.get_model_state_cls = self._packed_read_model_state_cls

    @staticmethod
    def _packed_read_model_state_cls() -> type[ModelState]:
        return NemotronPackedReadModelState

    @staticmethod
    def _sparse_read_model_state_cls() -> type[ModelState]:
        return NemotronSparseReadModelState

    @staticmethod
    def _packed_sparse_read_model_state_cls() -> type[ModelState]:
        return NemotronPackedSparseReadModelState

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        batch = None
        if (
            self.sparse_read is not None
            and input_ids is not None
            and is_forward_context_available()
        ):
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata, dict):
                layer_name = self.model.layers[0].self_attn.attn.layer_name
                metadata = attn_metadata.get(layer_name)
                batch = getattr(metadata, "sparse_read", None)
        if batch is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        return self._sparse_forward(self.sparse_read, input_ids, positions, batch)

    def _sparse_forward(
        self,
        spec: SparseReadSpec,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        batch: SparseReadBatch,
    ) -> torch.Tensor:
        """The forward of a step with sparse reads: hidden states of the rows
        they keep (every row of a dense read), and zeros elsewhere."""
        model, device = self.model, input_ids.device
        hidden_states, residual = model.embed_input_ids(input_ids), None
        for layer in model.layers[: spec.layer]:
            hidden_states, residual = layer(positions, hidden_states, residual)
        # The last layer over every row keeps its queries and keys to rank.
        layer = model.layers[spec.layer]
        attention = layer.self_attn
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
        query, key, value = attention.query_key_value(positions, hidden_states)
        hidden_states, _ = attention.o_proj(attention.attn(query, key, value))
        hidden_states, residual = layer.post_attention_layernorm(
            hidden_states, residual
        )
        hidden_states = layer.mlp(hidden_states)
        impl = attention.attn.impl
        query = query.view(-1, impl.num_heads, impl.head_size)

        rows, starts, lengths = [], [0], []
        for start, end, plan, packed in zip(
            batch.query_start_loc, batch.query_start_loc[1:], batch.plans, batch.lengths
        ):
            if plan is None:
                rows.append(torch.arange(start, end, device=device))
                starts.append(starts[-1] + end - start)
                lengths.append(packed)
                continue
            mass = attention_mass(
                query[start + plan.queries : end],
                key[start : start + plan.keys],
                plan.lo,
                plan.hi,
                impl.num_kv_heads,
                impl.scale,
            )
            top = torch.topk(mass, plan.top, sorted=False).indices.sort().values
            rows += [
                torch.arange(start, start + plan.lo, device=device),
                top + (start + plan.lo),
                torch.arange(start + plan.hi, end, device=device),
            ]
            starts.append(starts[-1] + plan.num_rows)
            lengths.append(plan.kept_lengths())
        del query, key, value
        kept = torch.cat(rows)
        hidden_states = hidden_states.index_select(0, kept)
        residual = residual.index_select(0, kept)
        positions = positions.index_select(0, kept)
        calls = packed_attention(starts, lengths, device)
        num_rows = kept.shape[0]
        for layer in model.layers[spec.layer + 1 :]:
            attention = layer.self_attn
            impl = attention.attn.impl
            hidden_states, residual = layer.input_layernorm(hidden_states, residual)
            query, key, value = attention.query_key_value(positions, hidden_states)
            output = torch.empty(
                (num_rows, impl.num_heads, impl.head_size),
                dtype=query.dtype,
                device=device,
            )
            packed_flash_attention(
                impl,
                attention.attn,
                query.view(num_rows, impl.num_heads, impl.head_size),
                key.view(num_rows, impl.num_kv_heads, impl.head_size),
                value.view(num_rows, impl.num_kv_heads, impl.head_size),
                output,
                calls,
            )
            hidden_states, _ = attention.o_proj(output.view(num_rows, -1))
            hidden_states, residual = layer.post_attention_layernorm(
                hidden_states, residual
            )
            hidden_states = layer.mlp(hidden_states)
        hidden_states, _ = model.norm(hidden_states, residual)
        full = hidden_states.new_zeros((input_ids.shape[0], hidden_states.shape[-1]))
        return full.index_copy_(0, kept, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
