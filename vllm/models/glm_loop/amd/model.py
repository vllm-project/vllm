# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 on the ROCm DSA backbone."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.fused_moe import RoutedScaleMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.model_executor.models.utils import (
    extract_layer_index,
    get_fused_shared_expert_layers,
    make_empty_intermediate_tensors_factory,
    make_layers,
)
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm
from vllm.models.deepseek_v32.amd.model import (
    DeepseekV32DecoderLayer,
    DeepseekV32ForCausalLM,
    DeepseekV32Model,
)
from vllm.models.glm_loop.common.layout import (
    GlmLoopLayout,
    check_glm_loop_gate_weights,
    compute_glm_loop_damp_beta,
    remap_glm_loop_weight_name,
    resolve_glm_loop_layout,
)
from vllm.models.glm_loop.common.mrope import GlmLoopTextMRoPE
from vllm.models.glm_loop.common.mxfp8 import remap_mxfp8_scales
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .attention import (
    GlmLoopROCmAttention,
    GlmLoopROCmLaterCycleAttention,
    GlmLoopROCmStepCache,
)
from .specialized_decode import DecodeConfig, specialized_decode_config

if TYPE_CHECKING:
    from .specialized_decode.decode import SpecializedDecode


class GlmLoopROCmDecoderLayer(DeepseekV32DecoderLayer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        config=None,
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        nn.Module.__init__(self)

        if config is None:
            config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        parallel_config = vllm_config.parallel_config

        self.hidden_size = config.hidden_size
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx
        self.use_mha = False

        self.self_attn = GlmLoopROCmAttention(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
        )

        self.zero_mlp_output = False
        if (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % moe_layer_freq == 0
        ):
            self.mlp = DeepseekV2MoE(
                config=config,
                parallel_config=parallel_config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                routed_scale_mode=RoutedScaleMode.ROUTER,
            )
            moe_cfg = self.mlp.experts.moe_config
            pc = moe_cfg.moe_parallel_config
            if pc.use_mori_epv1_kernels or pc.use_mori_epv2_kernels:
                self.zero_mlp_output = get_tensor_model_parallel_rank() > 0
            else:
                moe_cfg.skip_final_all_reduce = True
        else:
            self.mlp = DeepseekV2MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                reduce_results=False,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)


class GlmLoopROCmLaterCycleDecoderLayer(DeepseekV32DecoderLayer):
    """Decoder slot for loop cycles >= 1 on ROCm.

    Owns only its own MLA attention layer (and KV cache) and shares the norms,
    MLA projections, and MoE module objects of the paired cycle-0 slot.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        source: GlmLoopROCmDecoderLayer,
        topk_indices_buffer: torch.Tensor,
        window: int,
    ) -> None:
        nn.Module.__init__(self)
        self.hidden_size = source.hidden_size
        self.layer_idx = extract_layer_index(prefix)
        self.use_mha = False
        self.zero_mlp_output = source.zero_mlp_output
        self.routed_scaling_factor = source.routed_scaling_factor

        config: Any = vllm_config.model_config.hf_config
        attn = GlmLoopROCmLaterCycleAttention(
            vllm_config=vllm_config,
            config=config,
            prefix=f"{prefix}.self_attn",
            topk_indices_buffer=topk_indices_buffer,
        )
        attn.share_glm_loop_source(source.self_attn, window)
        self.self_attn = attn
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm
        self.mlp = source.mlp


class _GlmLoopROCmSlotBuilder:
    """Builds effective slots in order and assigns per-anchor Top-K buffers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layout: GlmLoopLayout,
        shared_buffer: torch.Tensor,
    ) -> None:
        config = vllm_config.model_config.hf_config
        self.vllm_config = vllm_config
        self.layout = layout
        self.pattern: str = config.index_topk_pattern
        self.window: int = config.loop_swa_window
        self.shared_buffer = shared_buffer
        self.alias_sources = dict(layout.alias_pairs)
        self.sources: dict[int, GlmLoopROCmDecoderLayer] = {}
        self.slot_buffers: dict[int, torch.Tensor] = {}
        self.current_buffer = shared_buffer

    def build(self, prefix: str) -> DeepseekV32DecoderLayer:
        layout = self.layout
        slot = extract_layer_index(prefix)

        if slot in self.alias_sources:
            src_slot = self.alias_sources[slot]
            return GlmLoopROCmLaterCycleDecoderLayer(
                self.vllm_config,
                prefix,
                self.sources[src_slot],
                self.slot_buffers[src_slot],
                self.window,
            )

        if (
            slot == layout.first_coda_slot
            and layout.first_loop_end - 1 in self.slot_buffers
        ):
            self.current_buffer = self.slot_buffers[layout.first_loop_end - 1]

        buffer = self.current_buffer
        is_anchor = self.pattern[slot] == "F"
        if is_anchor:
            # Give every cycle-0 anchor its own logical Top-K buffer so later
            # cycle-0 anchors do not overwrite it before later cycles read it.
            buffer = (
                torch.empty_like(self.shared_buffer)
                if layout.is_cycle0_slot(slot)
                else self.shared_buffer
            )
        layer = GlmLoopROCmDecoderLayer(
            vllm_config=self.vllm_config,
            prefix=prefix,
            topk_indices_buffer=buffer,
        )
        self.current_buffer = buffer
        if layout.is_cycle0_slot(slot):
            self.sources[slot] = layer
            self.slot_buffers[slot] = buffer
        return layer


@dataclass
class _GlmLoopState:
    cycle_input: torch.Tensor | None = None
    beta: torch.Tensor | None = None


class GlmLoopROCmModel(DeepseekV32Model):
    loop_damp_gates: nn.ModuleList

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        # Before any weight is allocated: an unsupported deployment that asked for
        # the specialized decode fails here.
        self.specialized_decode_config: DecodeConfig | None = specialized_decode_config(
            vllm_config
        )
        self.specialized_decode: SpecializedDecode | None = None

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        layout = resolve_glm_loop_layout(config)
        self.config = config
        self.loop_layout = layout
        self.device = current_platform.device_type
        self.vocab_size = config.vocab_size
        self.is_v32 = True

        self.topk_indices_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        slot_builder = _GlmLoopROCmSlotBuilder(
            vllm_config, layout, self.topk_indices_buffer
        )
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            slot_builder.build,
            prefix=f"{prefix}.layers",
        )

        step_cache = GlmLoopROCmStepCache()
        for layer in self.layers:
            if isinstance(getattr(layer, "self_attn", None), GlmLoopROCmAttention):
                layer.self_attn.loop_step_cache = step_cache

        self.fused_shared_expert_layers = get_fused_shared_expert_layers(
            self,
            DeepseekV2MoE,
            enable_eplb=vllm_config.parallel_config.enable_eplb,
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size
        )
        self.aux_hidden_state_layers = tuple[int, ...]()
        self.num_redundant_experts = (
            vllm_config.parallel_config.eplb_config.num_redundant_experts
        )
        self.loop_damp_gates = nn.ModuleList(
            nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles)
        )

    def build_specialized_decode(self) -> "SpecializedDecode":
        from .specialized_decode.attention import AttentionLaunch
        from .specialized_decode.decode import SpecializedDecode
        from .specialized_decode.ffn import FfnLaunch

        config = self.specialized_decode_config
        assert config is not None
        self.specialized_decode = SpecializedDecode(
            self.layers, config, AttentionLaunch, FfnLaunch if config.ffn else None
        )
        return self.specialized_decode

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_input_ids(input_ids)
        residual: torch.Tensor | None = None

        decode = self.specialized_decode
        step = (
            decode.plan(positions, hidden_states.shape[0])
            if decode is not None
            else None
        )
        layout = self.loop_layout
        state = _GlmLoopState()
        aux_layers = self.aux_hidden_state_layers
        aux_hidden_states: list[torch.Tensor] = []
        for slot in range(self.start_layer, self.end_layer):
            if slot in layout.region_boundaries:
                hidden_states, residual = self._enter_region(
                    slot, hidden_states, residual, state
                )
            if slot in aux_layers:
                aux_hidden_states.append(self._stream(hidden_states, residual))
            if step is not None:
                hidden_states, residual = step.layer(
                    slot, positions, hidden_states, residual
                )
            else:
                hidden_states, residual = self.layers[slot](
                    positions, hidden_states, residual
                )

        if layout.coda_layers == 0:
            hidden_states, residual = self._enter_region(
                layout.first_coda_slot, hidden_states, residual, state
            )
        if self.end_layer in aux_layers:
            aux_hidden_states.append(self._stream(hidden_states, residual))

        if residual is None:
            out = cast(torch.Tensor, self.norm(hidden_states))
        else:
            out, _ = fused_allreduce_rms_norm(hidden_states, residual, self.norm)
        if decode is not None:
            decode.after_step()
        if aux_hidden_states:
            return out, aux_hidden_states  # type: ignore[return-value]
        return out

    def _stream(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> torch.Tensor:
        """Residual stream entering the next slot (or the final norm), as a
        fresh tensor. Layer outputs are left un-reduced for the next fused norm,
        so reduce them here before adding the residual."""
        if residual is None:
            return hidden_states.clone()
        return tensor_model_parallel_all_reduce(hidden_states) + residual

    def _enter_region(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        state: _GlmLoopState,
    ) -> tuple[torch.Tensor, None]:
        if residual is not None:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states) + residual
        layout = self.loop_layout
        ends_cycle = slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0
        if ends_cycle and state.cycle_input is not None:
            cycle_input = state.cycle_input
            beta = cast(torch.Tensor, state.beta)
            hidden_states = cycle_input + beta * (hidden_states - cycle_input)

        if slot >= layout.first_coda_slot:
            state.cycle_input = None
            state.beta = None
            return hidden_states, None

        cycle = layout.cycle_index(slot)
        state.beta = compute_glm_loop_damp_beta(
            self.loop_damp_gates[cycle], hidden_states
        )
        # Retain an unaliased copy of the cycle input before the next layer
        # consumes hidden_states as its residual stream.
        state.cycle_input = hidden_states
        return hidden_states.clone(), None


class GlmLoopForCausalLM(DeepseekV32ForCausalLM, GlmLoopTextMRoPE):
    model_cls = GlmLoopROCmModel

    def get_model_state_cls(self):
        from .model_state import GlmLoopModelState

        return GlmLoopModelState

    def set_moe_parameters(self):
        self.num_expert_groups = getattr(self.config, "n_group", 1)
        # Later-cycle slots alias cycle-0 MoE modules; count each once.
        self.moe_mlp_layers = list(
            {
                id(layer.mlp): layer.mlp
                for layer in self.model.layers
                if isinstance(getattr(layer, "mlp", None), DeepseekV2MoE)
            }.values()
        )
        self.moe_layers = [mlp.experts for mlp in self.moe_mlp_layers]
        if self.moe_mlp_layers:
            self.extract_moe_parameters(self.moe_mlp_layers[-1])
        self.num_moe_layers = len(self.moe_layers)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # Effective slot ids, 0 to `effective_layers` (the final norm's input).
        effective = cast(GlmLoopROCmModel, self.model).loop_layout.effective_layers
        if list(layers) != sorted(set(layers)) or not all(
            0 <= i <= effective for i in layers
        ):
            raise ValueError(
                f"aux hidden state layers must be ascending ids in 0..{effective}, "
                f"got {layers}"
            )
        super().set_aux_hidden_state_layers(layers)

    def process_weights_after_loading(self) -> None:
        loaded = self.__dict__.pop("_glm_loop_loaded", None)
        if loaded is not None:
            layout = cast(GlmLoopROCmModel, self.model).loop_layout
            check_glm_loop_gate_weights(layout, loaded)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        layout = cast(GlmLoopROCmModel, self.model).loop_layout
        remapped = (
            (new_name, tensor)
            for name, tensor in remap_mxfp8_scales(weights, self.quant_config)
            if (new_name := remap_glm_loop_weight_name(name, layout)) is not None
        )
        try:
            loaded = super().load_weights(remapped)
        except BaseException:
            self.__dict__.pop("_glm_loop_loaded", None)
            raise
        self.__dict__.setdefault("_glm_loop_loaded", set()).update(loaded)
        return loaded
