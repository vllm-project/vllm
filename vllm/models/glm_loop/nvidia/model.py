# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 on the CUDA DSA backbone.

The dedicated GLM-5.4 config hook expands the layer count to
`P + K * L + C` effective slots.

* Later-cycle slots share the paired cycle-0 slot's weight-holding submodules
  and keep their own MLA attention layer, so each slot has its own KV cache
  while weight loading and quantization run once per physical layer.
* Later-cycle slots join the paired cycle-0 sparse-MLA index group, which is
  how they reuse its Top-K; the forward itself carries no Top-K state.
* The forward only adds region boundaries, where the residual stream is
  materialized and loop cycles are blended.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import regex as re
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.fused_embed_norm import (
    fused_embed_norm,
    has_full_vocab_on_rank,
    make_input_embedding,
)
from vllm.model_executor.layers.fused_moe import RoutedScaleMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    extract_layer_index,
    make_layers,
)
from vllm.models.deepseek_v32.nvidia.model import (
    DeepseekV32DecoderLayer,
    DeepseekV32Model,
)
from vllm.models.glm_loop.common.layout import (
    GlmLoopLayout,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
)
from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales, use_mxfp8_weights
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroup,
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from .attention import (
    GlmLoopAttention,
    GlmLoopLaterCycleAttention,
    GlmLoopStepCache,
)
from .ep_mega_moe import ep_mega_moe_enabled, install_ep_mega_moe, stock_moe_backend
from .moe import (
    install_decode_moe,
    install_mega_moe,
    route_padding_rows,
    shared_expert_gemv,
)
from .ops import gemv
from .pipeline import (
    PipelineCut,
    PipelineRelay,
    empty_topk,
    plan_pipeline_cuts,
    source_layer_name,
    topk_anchor,
)
from .specialized_decode.boundary import (
    Boundaries,
    active,
    attention_output,
    final_norm,
    install_moe,
    layer_input,
    publish_attention_output,
    region_input,
    run_mlp,
)
from .specialized_decode.config import specialized_decode_config

if TYPE_CHECKING:
    from vllm.models.deepseek_v32.nvidia.glm53_decode import GlmMoeDsaForCausalLM
    from vllm.multimodal.inputs import MultiModalFeatureSpec
else:
    from vllm.models.deepseek_v32 import GlmMoeDsaForCausalLM


class GlmLoopTextMRoPE(SupportsMRoPE):
    """Text-only GLM-5.4: all three MRoPE axes are the token index."""

    supports_linear_text_mrope = True

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list["MultiModalFeatureSpec"],
    ) -> tuple[torch.Tensor, int]:
        assert not mm_features, "GLM Loop text models do not encode images"
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.repeat(3, 1), 0


# The previous layer's output when it already went through this layer's input
# RMSNorm (the decode MoE's fused reduce-scatter applies it).
_normed: list[torch.Tensor | None] = [None]


def _decoder_forward(
    self: DeepseekV32DecoderLayer,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    attn_in: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`DeepseekV32DecoderLayer.forward`, except that a DP + EP MoE at
    decode sizes takes the post-attention add + RMSNorm into its router
    prologue."""
    if self.use_sequence_parallel:
        return DeepseekV32DecoderLayer.forward(
            self, positions, hidden_states, residual, attn_in
        )
    if residual is None:
        residual = hidden_states
        hidden_states = (
            attn_in if attn_in is not None else self.input_layernorm(hidden_states)
        )
    elif _normed[0] is not hidden_states:
        if getattr(self, "_prev_mlp_reduced", False):
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            hidden_states, residual = layer_input(
                hidden_states, residual, self.input_layernorm
            )
    _normed[0] = None
    publish_attention_output(self, hidden_states.shape[0])
    hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
    fused = getattr(self.mlp, "_glm_loop_decode_norm", None)
    out = (
        fused(
            hidden_states,
            residual,
            self.post_attention_layernorm,
            getattr(self, "_glm_loop_next_norm", None),
        )
        if fused is not None
        else None
    )
    if out is not None:
        hidden_states, residual, normed = out
        if normed:
            _normed[0] = hidden_states
        return hidden_states, residual
    hidden_states, residual = attention_output(self, hidden_states, residual)
    return run_mlp(self, hidden_states), residual


class GlmLoopDecoderLayer(DeepseekV32DecoderLayer):
    forward = _decoder_forward

    def __init__(
        self,
        vllm_config,
        prefix,
        topk_indices_buffer,
        index_group_builder,
        config=None,
        attention_cls: type[GlmLoopAttention] = GlmLoopAttention,
    ):
        nn.Module.__init__(self)
        if config is None:
            config = vllm_config.model_config.hf_config
        self.hidden_size = config.hidden_size
        self.layer_idx = extract_layer_index(prefix)
        self.use_mha = False
        self.use_sequence_parallel = False
        self.routed_scaling_factor = config.routed_scaling_factor
        self.self_attn = attention_cls(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        if self.layer_idx >= config.first_k_dense_replace:
            with stock_moe_backend(vllm_config):
                self.mlp = DeepseekV2MoE(
                    config=config,
                    parallel_config=vllm_config.parallel_config,
                    quant_config=vllm_config.quant_config,
                    reduce_results=False,
                    prefix=f"{prefix}.mlp",
                    routed_scale_mode=RoutedScaleMode.ROUTER,
                )
            moe_config = self.mlp.experts.moe_config
            moe_config.skip_final_all_reduce = (
                not moe_config.moe_parallel_config.use_all2all_kernels
            )
            self.mlp_output_reduced = not moe_config.skip_final_all_reduce
            if envs.VLLM_BATCH_INVARIANT:
                # These pick their kernels by the step's token count.
                pass
            elif moe_config.skip_final_all_reduce:
                install_mega_moe(self.mlp)
                if specialized_decode_config(vllm_config) is not None:
                    install_moe(self.mlp)
            elif ep_mega_moe_enabled(vllm_config):
                install_ep_mega_moe(self.mlp, vllm_config, f"{prefix}.mlp")
            elif self.mlp.ep_size > 1:
                route_padding_rows(self.mlp)
                shared_expert_gemv(self.mlp)
                if self.mlp.tp_size == 1:
                    install_decode_moe(self.mlp)
        else:
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
            )
            self.mlp_output_reduced = False
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )


class GlmLoopLaterCycleDecoderLayer(DeepseekV32DecoderLayer):
    """Decoder slot for loop cycles >= 1.

    Builds only its own MLA attention layer and takes the norms, projections
    and MoE of the paired cycle-0 layer as shared module objects, and runs
    the cycle-0 layer's forward.
    """

    forward = _decoder_forward

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        source: DeepseekV32DecoderLayer,
        topk_indices_buffer: torch.Tensor,
        index_group_builder: SparseMLAIndexGroupBuilder,
        window: int,
    ) -> None:
        # The parent constructor would allocate a MoE the source already owns.
        nn.Module.__init__(self)
        self.hidden_size = source.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[-1])
        self.use_mha = False
        self.use_sequence_parallel = source.use_sequence_parallel
        self.routed_scaling_factor = source.routed_scaling_factor

        config: Any = vllm_config.model_config.hf_config
        attn = GlmLoopLaterCycleAttention(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
            index_group_builder=index_group_builder,
        )
        attn.share_glm_loop_source(source.self_attn, window)
        self.self_attn = attn
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        self.mlp = source.mlp
        self.mlp_output_reduced = getattr(source, "mlp_output_reduced", False)


class _GlmLoopSlotBuilder:
    """Builds effective slots in order and assigns their Top-K index groups.

    The index group builder attaches each non-indexer layer to its
    `current_group`, so steering it per slot expresses the loop schedule:
    later cycles join the paired cycle-0 group, and the coda resumes the chain
    cycle 0 ended with.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        layout: GlmLoopLayout,
        shared_buffer: torch.Tensor,
        index_group_builder: SparseMLAIndexGroupBuilder,
    ) -> None:
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.layout = layout
        self.pattern: str = config.index_topk_pattern
        self.window: int = config.loop_swa_window
        self.shared_buffer = shared_buffer
        self.index_group_builder = index_group_builder
        self.alias_sources = dict(layout.alias_pairs)
        self.sources: dict[int, DeepseekV32DecoderLayer] = {}
        self.slot_groups: dict[
            int, tuple[SparseMLAIndexGroup | None, torch.Tensor]
        ] = {}
        self.current_buffer = shared_buffer
        # Later-cycle slots whose cycle-0 pair is on an earlier pipeline stage,
        # and the Top-K buffer each received cycle-0 anchor fills.
        self.remote_sources: dict[int, int] = {}
        self.received_topk: dict[int, torch.Tensor] = {}
        self._remote_groups: dict[int, SparseMLAIndexGroup | None] = {}

    def build(self, prefix: str) -> DeepseekV32DecoderLayer:
        layout = self.layout
        builder = self.index_group_builder
        slot = int(prefix.rsplit(".", 1)[-1])

        if slot in self.alias_sources and self.alias_sources[slot] not in self.sources:
            return self._build_remote_later_cycle(prefix, slot)
        if slot in self.alias_sources:
            src_slot = self.alias_sources[slot]
            group, buffer = self.slot_groups[src_slot]
            builder.current_group = group
            return GlmLoopLaterCycleDecoderLayer(
                self.vllm_config,
                prefix,
                self.sources[src_slot],
                buffer,
                builder,
                self.window,
            )

        if (
            slot == layout.first_coda_slot
            and layout.first_loop_end - 1 in self.slot_groups
        ):
            builder.current_group, self.current_buffer = self.slot_groups[
                layout.first_loop_end - 1
            ]

        buffer = self.current_buffer
        is_anchor = self.pattern[slot] == "F"
        if is_anchor:
            # The next cycle-0 anchor would overwrite a shared buffer before
            # the later cycles (or the large-prefill re-conversion) read it.
            buffer = (
                torch.empty_like(self.shared_buffer)
                if layout.is_cycle0_slot(slot)
                else self.shared_buffer
            )
            builder.logical_topk_indices = buffer
        layer = GlmLoopDecoderLayer(
            vllm_config=self.vllm_config,
            prefix=prefix,
            topk_indices_buffer=buffer,
            index_group_builder=builder,
        )
        builder.logical_topk_indices = self.shared_buffer
        self.current_buffer = buffer

        if layout.is_cycle0_slot(slot):
            self.sources[slot] = layer
            self.slot_groups[slot] = (builder.current_group, buffer)
        return layer

    def _build_remote_later_cycle(
        self, prefix: str, slot: int
    ) -> DeepseekV32DecoderLayer:
        """A later-cycle slot whose cycle-0 pair runs on an earlier stage.

        It holds its own copy of the shared weights and reads the cycle-0 KV
        from the replica registered under the pair's layer name. Slots that
        reuse one cycle-0 anchor's Top-K form one group around the buffer the
        pipeline relay fills.
        """
        builder = self.index_group_builder
        source = self.alias_sources[slot]
        anchor = topk_anchor(self.layout, self.pattern, source)
        if anchor not in self.received_topk:
            buffer = self.shared_buffer
            self.received_topk[anchor] = empty_topk(
                buffer.shape[0], buffer.shape[1], buffer.device
            )
            self._remote_groups[anchor] = None
        buffer = self.received_topk[anchor]
        builder.current_group = self._remote_groups[anchor]
        builder.logical_topk_indices = buffer
        layer = GlmLoopDecoderLayer(
            vllm_config=self.vllm_config,
            prefix=prefix,
            topk_indices_buffer=buffer,
            index_group_builder=builder,
            attention_cls=GlmLoopLaterCycleAttention,
        )
        builder.logical_topk_indices = self.shared_buffer
        self._remote_groups[anchor] = builder.current_group
        attn = cast(GlmLoopLaterCycleAttention, layer.self_attn)
        attn.bind_glm_loop_source(
            source_layer_name(attn.layer_name, source), self.window
        )
        self.remote_sources[slot] = source
        return layer


@dataclass
class _GlmLoopState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


_query_buffers: dict[tuple[int, ...], torch.Tensor] = {}


def _padded_query_buffer(vllm_config: VllmConfig, config) -> torch.Tensor:
    """Head-padded MLA query for every batch size, shared by the model and its
    MTP drafter (which run one after the other).

    Only the real heads are written per step, so the padding stays zero. It
    replaces the zero-padded query the FP8 kernel would allocate per call.
    """
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.v1.attention.backends.mla.flashmla_sparse import (
        MIN_HEADS_FOR_BF16_PREFILL,
        FlashMLASparseImpl,
    )

    heads = config.num_attention_heads // get_tensor_model_parallel_world_size()
    rows = vllm_config.compilation_config.max_cudagraph_capture_size or 0
    # Eager prefill reads it too, unless enough heads keep it graph-only.
    if heads < MIN_HEADS_FOR_BF16_PREFILL:
        rows = max(rows, vllm_config.scheduler_config.max_num_batched_tokens)
    shape = (
        rows,
        FlashMLASparseImpl._compute_fp8_decode_padded_heads(heads),
        config.kv_lora_rank + config.qk_rope_head_dim,
    )
    if shape not in _query_buffers:
        _query_buffers[shape] = torch.zeros(
            shape, dtype=torch.bfloat16, device=current_platform.device_type
        )
    return _query_buffers[shape]


class GlmLoopModel(DeepseekV32Model):
    loop_damp_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # DeepseekV32Model.__init__ builds its layers inline; this mirrors it
        # with a per-slot builder. SP is rejected at config time.
        nn.Module.__init__(self)
        use_mxfp8_weights(vllm_config.quant_config)
        config = vllm_config.model_config.hf_config
        layout = resolve_glm_loop_layout(config)
        self.config = config
        self.loop_layout = layout
        self.device = current_platform.device_type
        self.vocab_size = config.vocab_size
        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        index_group_builder = SparseMLAIndexGroupBuilder(
            self.topk_indices_buffer,
            get_sparse_mla_index_group_max_rows(vllm_config),
        )
        pp = get_pp_group()
        self.pp_first, self.pp_last = pp.is_first_rank, pp.is_last_rank
        if self.pp_first:
            self.embed_tokens = make_input_embedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.embed_tokens",
                tie_word_embeddings=getattr(config, "tie_word_embeddings", False),
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.replicated_embed = self.pp_first and has_full_vocab_on_rank(
            self.embed_tokens
        )

        cuts: tuple[PipelineCut, ...] = ()
        if pp.world_size > 1:
            stage_ranges = [
                get_pp_indices(config.num_hidden_layers, rank, pp.world_size)
                for rank in range(pp.world_size)
            ]
            cuts = plan_pipeline_cuts(layout, config.index_topk_pattern, stage_ranges)
        incoming = cuts[pp.rank_in_group - 1] if not self.pp_first else None
        outgoing = cuts[pp.rank_in_group] if not self.pp_last else None

        slot_builder = _GlmLoopSlotBuilder(
            vllm_config, layout, self.topk_indices_buffer, index_group_builder
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, slot_builder.build, prefix=f"{prefix}.layers"
        )
        self.remote_sources = slot_builder.remote_sources
        layer_names = {
            source: source_layer_name(self.layers[slot].self_attn.layer_name, source)
            for slot, source in self.remote_sources.items()
        }
        if outgoing is not None:
            layer_names.update(
                (slot, self.layers[slot].self_attn.layer_name)
                for slot in outgoing.kv_slots
            )
        self.relay = PipelineRelay(vllm_config, incoming, outgoing, layer_names)
        self._received_topk = slot_builder.received_topk
        sent_anchors = outgoing.topk_anchors if outgoing is not None else ()
        self._sent_topk = {
            anchor: slot_builder.slot_groups[anchor][1] for anchor in sent_anchors
        }
        if incoming is not None:
            replica_template = {
                source: self.layers[slot].self_attn.layer_name
                for slot, source in self.remote_sources.items()
            }
            for source, replica in self.relay.replicas.items():
                replica.bind_template(
                    vllm_config.compilation_config.static_forward_context[
                        replica_template[source]
                    ],
                    leader=config.index_topk_pattern[source] == "F",
                )
        step_cache = GlmLoopStepCache(_padded_query_buffer(vllm_config, config))
        for layer in self.layers:
            if isinstance(getattr(layer, "self_attn", None), GlmLoopAttention):
                layer.self_attn.loop_step_cache = step_cache
                layer.self_attn.init_fused_prologue()

        if self.pp_last:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.aux_hidden_state_layers = tuple[int, ...]()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )

        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles)
        )
        decode = specialized_decode_config(vllm_config)
        self.decode_boundaries = Boundaries(config, decode) if decode else None
        self._region_betas: torch.Tensor | None = None

    def _bind_next_norms(self) -> None:
        """Hand each slot's MoE the norm after it. A decode MoE may apply the
        next slot's input RMSNorm, except where a region boundary transforms
        the stream in between, and leave its output open for that norm's fused
        boundary. The MoE right before an aux hidden state tap gets no norm and
        finalizes its output, as `_stream` reads the stream there; at a region
        boundary the region entry materializes the stream before the tap."""
        # Plain references, not submodules: a registered alias would come first
        # in named_parameters() and hide the norm's name from a later update.
        aux = set(self.aux_hidden_state_layers)
        for slot in range(self.start_layer, self.end_layer - 1):
            nxt = self.layers[slot + 1]
            if slot + 1 not in self.loop_layout.region_boundaries:
                self.layers[slot].__dict__["_glm_loop_next_norm"] = (
                    None if slot + 1 in aux else nxt.input_layernorm
                )
                nxt._prev_mlp_reduced = getattr(
                    self.layers[slot], "mlp_output_reduced", False
                )
            else:
                # Only the specialized decode's fused region entry.
                self.layers[slot].__dict__["_glm_loop_region_norm"] = (
                    nxt.input_layernorm
                )
        if self.loop_layout.coda_layers and self.pp_last:
            # Aux id `effective_layers` is the final norm's input.
            effective = self.loop_layout.effective_layers
            last = self.layers[effective - 1]
            last.__dict__["_glm_loop_region_norm"] = (
                None if effective in aux else self.norm
            )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        attn_in = None
        if not self.pp_first:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            self.relay.receive(intermediate_tensors.tensors, self._received_topk)
        elif inputs_embeds is not None:
            hidden_states = inputs_embeds
        elif self.replicated_embed:
            assert input_ids is not None
            first_layer = cast(DeepseekV32DecoderLayer, self.layers[0])
            hidden_states, attn_in = fused_embed_norm(
                input_ids,
                cast(torch.Tensor, self.embed_tokens.weight),
                chain_weight=cast(torch.Tensor, first_layer.input_layernorm.weight),
                eps=self.config.rms_norm_eps,
            )
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)
        residual: torch.Tensor | None = None

        layout = self.loop_layout
        if not getattr(self, "_next_norms_bound", False):
            self._bind_next_norms()
            self._next_norms_bound = True
        if self.decode_boundaries is not None:
            self.decode_boundaries.build()
        state = _GlmLoopState()
        mlp_reduced = False
        aux_layers = self.aux_hidden_state_layers
        aux_hidden_states: list[torch.Tensor] = []
        for slot in range(self.start_layer, self.end_layer):
            if slot in layout.region_boundaries:
                hidden_states, residual, attn_in = self._enter_region(
                    slot, hidden_states, residual, state, mlp_reduced
                )
            if slot in aux_layers:
                aux_hidden_states.append(
                    self._stream(hidden_states, residual, mlp_reduced)
                )
            layer = self.layers[slot]
            hidden_states, residual = layer(positions, hidden_states, residual, attn_in)
            mlp_reduced = getattr(layer, "mlp_output_reduced", False)
            attn_in = None
        if not self.pp_last:
            # Stages start at region boundaries; hand over the committed stream.
            tensors = {
                "hidden_states": self._leave_region(
                    self.end_layer, hidden_states, residual, state, mlp_reduced
                )
            }
            self.relay.send(tensors, self._sent_topk)
            return IntermediateTensors(tensors)
        if layout.coda_layers == 0:
            hidden_states, residual, _ = self._enter_region(
                layout.first_coda_slot, hidden_states, residual, state, mlp_reduced
            )
        if self.end_layer in aux_layers:
            aux_hidden_states.append(self._stream(hidden_states, residual, mlp_reduced))

        if residual is None:
            out = cast(torch.Tensor, self.norm(hidden_states))
        elif mlp_reduced:
            out = cast(torch.Tensor, self.norm(hidden_states, residual)[0])
        else:
            out = final_norm(hidden_states, residual, self.norm)
        if aux_hidden_states:
            return out, aux_hidden_states  # type: ignore[return-value]
        return out

    def _stream(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        mlp_reduced: bool,
    ) -> torch.Tensor:
        """The residual stream that enters the next slot (or the final norm),
        as a new tensor: the next layer may update its inputs in place. Aux
        hidden state id i is this stream at slot i, so at a region boundary it
        is the committed (post-beta) stream; id `effective_layers` is the input
        of the final norm."""
        if residual is None:
            return hidden_states.clone()
        if _normed[0] is hidden_states:
            # A decode-sized MoE already added it into `residual` and applied
            # the next slot's input norm to `hidden_states`.
            return residual.clone()
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(
                "GLM Loop aux hidden state: the layer before the tap left its "
                f"MoE output open ({type(hidden_states).__name__}); "
                "_bind_next_norms should have kept it finalized"
            )
        if not mlp_reduced:
            # Layer outputs are left un-reduced for the next fused norm.
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states + residual

    def _enter_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: _GlmLoopState,
        mlp_reduced: bool = False,
    ) -> tuple[torch.Tensor, None, torch.Tensor | None]:
        """Materialize the residual stream and transition into `slot`.

        A commit uses the beta saved when the previous cycle was entered. The
        next layer restarts from `residual=None`, with its input RMSNorm
        already applied (the third output) where the specialized decode's
        boundary fuses the transition.
        """
        layout = self.loop_layout
        instance = active()
        norm = self.layers[slot].input_layernorm if slot < len(self.layers) else None
        if (
            residual is not None
            and not mlp_reduced
            and instance is not None
            and norm is not None
            and instance.supports(residual.shape[0])
            and norm.variance_epsilon == instance.eps
        ):
            region = layout.region_boundaries.index(slot)
            if self._region_betas is None:
                self._region_betas = torch.empty(
                    len(layout.region_boundaries) + 1,
                    instance.capacity,
                    dtype=torch.bfloat16,
                    device=residual.device,
                )
            cycle = layout.cycle_index(slot) if slot < layout.first_coda_slot else -1
            stream, normed, cycle_input, beta = region_input(
                hidden_states,
                residual,
                norm,
                self._region_betas[region : region + 2],
                state.cycle_input,
                state.beta if cycle != 0 else None,
                self.loop_damp_gates[cycle] if cycle >= 0 else None,
            )
            if cycle >= 0:
                state.cycle_input, state.beta = cycle_input, beta
            return stream, None, normed
        hidden_states = self._leave_region(
            slot, hidden_states, residual, state, mlp_reduced
        )
        if slot >= layout.first_coda_slot:
            return hidden_states, None, None

        cycle = layout.cycle_index(slot)
        state.beta = compute_glm_loop_damp_beta(
            self.loop_damp_gates[cycle], hidden_states
        )
        # The next layer may update its residual in place; retain the cycle input.
        state.cycle_input = hidden_states
        hidden_states = hidden_states.clone()
        return hidden_states, None, None

    def _leave_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: _GlmLoopState,
        mlp_reduced: bool = False,
    ) -> torch.Tensor:
        """Materialize the stream before region boundary `slot` and commit the
        cycle it ends. A stage that starts at `slot` receives the result; the
        cycle state stays with the stage that entered the cycle."""
        if residual is not None:
            if mlp_reduced:
                hidden_states = hidden_states + residual
            else:
                # Layer outputs are left un-reduced for the next fused norm.
                hidden_states = (
                    tensor_model_parallel_all_reduce(hidden_states) + residual
                )
        ends_cycle = (
            slot >= self.loop_layout.first_coda_slot
            or self.loop_layout.cycle_index(slot) > 0
        )
        if ends_cycle and state.cycle_input is not None:
            hidden_states = self._commit_cycle(hidden_states, state)
        return hidden_states

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        tensors = {
            "hidden_states": torch.zeros(
                (batch_size, self.config.hidden_size), dtype=dtype, device=device
            ),
            **self.relay.empty_tensors(
                self.relay.incoming, batch_size, self.config.index_topk, device
            ),
        }
        return IntermediateTensors(tensors)

    def _commit_cycle(
        self, cycle_output: torch.Tensor, state: _GlmLoopState
    ) -> torch.Tensor:
        cycle_input = cast(torch.Tensor, state.cycle_input)
        beta = cast(torch.Tensor, state.beta)
        return cycle_input + beta * (cycle_output - cycle_input)


def _copy_to_remote_slots(
    weights: Iterable[tuple[str, torch.Tensor]], remote_sources: dict[int, int]
) -> Iterable[tuple[str, torch.Tensor]]:
    """Also load each cycle-0 layer's weights into the later-cycle slots that
    hold their own copy on a later pipeline stage (not the indexer, which
    later cycles do not run)."""
    targets: dict[int, list[int]] = {}
    for slot, source in remote_sources.items():
        targets.setdefault(source, []).append(slot)
    for name, tensor in weights:
        yield name, tensor
        match = _SLOT_RE.match(name)
        if match is None or ".self_attn.indexer." in name:
            continue
        for slot in targets.get(int(match.group(2)), ()):
            yield f"{match.group(1)}{slot}{match.group(3)}", tensor


_SLOT_RE = re.compile(r"^(.*\.layers\.)(\d+)(\..*)$")


class GlmLoopForCausalLM(GlmMoeDsaForCausalLM, GlmLoopTextMRoPE):
    model_cls = GlmLoopModel

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Aux hidden state ids are effective slots, 0 to `effective_layers`
        (the final norm's input): the looped region counts once per cycle.
        The forward returns them in slot order, so they must be ascending."""
        model = cast(GlmLoopModel, self.model)
        effective = model.loop_layout.effective_layers
        if list(layers) != sorted(set(layers)) or not all(
            0 <= i <= effective for i in layers
        ):
            raise ValueError(
                f"aux hidden state layers must be ascending ids in 0..{effective}, "
                f"got {layers}"
            )
        super().set_aux_hidden_state_layers(layers)
        # The MoEs before the taps finalize their outputs (`_bind_next_norms`).
        model._next_norms_bound = False

    def set_moe_parameters(self):
        self.num_expert_groups = self.config.n_group
        # Later-cycle slots share the cycle-0 MoE modules; count each once.
        self.moe_mlp_layers = list(
            {
                id(layer.mlp): layer.mlp
                for layer in self.model.layers
                if isinstance(getattr(layer, "mlp", None), DeepseekV2MoE)
            }.values()
        )
        # The MegaMoE experts replace the routed experts at load.
        self.moe_layers = [
            cast(Any, getattr(mlp, "_glm_loop_ep_mega", mlp.experts))
            for mlp in self.moe_mlp_layers
        ]
        self.extract_moe_parameters(self.moe_mlp_layers[-1])
        self.num_moe_layers = len(self.moe_layers)

    def process_weights_after_loading(self) -> None:
        """After every module's own, on cold start and after every update."""
        # A dummy load delivers nothing; the first real update is checked.
        loaded = self.__dict__.pop("_glm_loop_loaded", None)
        if loaded is not None:
            layout = cast(GlmLoopModel, self.model).loop_layout
            check_glm_loop_gate_weights(layout, loaded)
        gemv.process_weights_after_loading(self)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        model = cast(GlmLoopModel, self.model)
        layout = model.loop_layout
        # Remap first: the DSA loader filters MTP layers by num_hidden_layers,
        # which is already expanded.
        remapped = (
            (new_name, tensor)
            for name, tensor in remap_mxfp8_scales(weights, self.quant_config)
            if (new_name := remap_glm_loop_weight_name(name, layout)) is not None
        )
        try:
            loaded = super().load_weights(
                _copy_to_remote_slots(remapped, model.remote_sources)
            )
        except BaseException:
            # a failed load must not lend its names to the next one
            self.__dict__.pop("_glm_loop_loaded", None)
            raise
        # A load or a weight update can arrive in several calls (bucketed
        # transfers): the damp gates are checked once, after the last.
        self.__dict__.setdefault("_glm_loop_loaded", set()).update(loaded)
        return loaded
