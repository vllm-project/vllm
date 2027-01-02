# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM implementation for BailingMoeV3ForCausalLM.

The HuggingFace reference model mixes MLA full-attention layers with Kimi
Delta Attention linear layers and Bailing MoE blocks.  This file keeps the V3
module/weight names aligned with the reference implementation while reusing
vLLM's parallel linear layers, MLA kernel, KDA kernel and fused MoE loader.
"""

from collections.abc import Iterable

import torch
import torch.nn as nn
from transformers.configuration_utils import PreTrainedConfig

from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.activation import SiluAndMul, SwigluStepAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    WeightsMapper,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import (
    SparseMLAIndexGroupBuilder,
    get_sparse_mla_index_group_max_rows,
)

from .attention import BailingMoeV3MLAAttention
from .kda import BailingMoeV3KimiDeltaAttention, get_kda_head_dim
from .quantization import (
    _configure_ling_fp8_quant_config,
    _get_block_fp8_mlp_padded_intermediate_size,
)
from .weights import load_bailing_weights, make_expert_mapping, merge_ling_mla_weights


def _get_kda_state_shape_for_config(
    vllm_config: VllmConfig,
) -> tuple[tuple[int, int], tuple[int, int, int]]:
    config = vllm_config.model_config.hf_config
    num_spec = (
        vllm_config.speculative_config.num_speculative_tokens
        if vllm_config.speculative_config
        else 0
    )
    shapes = MambaStateShapeCalculator.kda_state_shape(
        vllm_config.parallel_config.tensor_parallel_size,
        config.num_attention_heads,
        get_kda_head_dim(config),
        conv_kernel_size=config.short_conv_kernel_size,
        num_spec=num_spec,
    )

    return shapes


def _get_layer_swiglu_limit(limit_list: list | None, layer_idx: int) -> float | None:
    if limit_list is None or layer_idx >= len(limit_list):
        return None
    limit = limit_list[layer_idx]
    if limit in (None, 0):
        return None
    return float(limit)


class BailingMoeV3MLP(nn.Module):
    def __init__(
        self,
        intermediate_size: int,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        swiglu_limit: float | None = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=config.use_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=config.use_bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = (
            SwigluStepAndMul(limit=swiglu_limit) if swiglu_limit else SiluAndMul()
        )

    def forward(self, x):
        x, _ = self.gate_up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class BailingMoeV3MoE(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.routed_scaling_factor = getattr(config, "routed_scaling_factor", 1.0)
        self.gate = GateLinear(
            config.hidden_size,
            config.num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        self.gate.expert_bias = nn.Parameter(
            torch.empty((config.num_experts,), dtype=torch.float32)
        )
        self.expert_swiglu_limit = _get_layer_swiglu_limit(
            getattr(config, "expert_swiglu_limit_list", None), layer_id
        )
        self.share_expert_swiglu_limit = _get_layer_swiglu_limit(
            getattr(config, "share_expert_swiglu_limit_list", None), layer_id
        )
        shared_intermediate = (
            config.moe_shared_expert_intermediate_size * config.num_shared_experts
        )
        self.shared_experts = BailingMoeV3MLP(
            intermediate_size=_get_block_fp8_mlp_padded_intermediate_size(
                quant_config, shared_intermediate, f"{prefix}.shared_experts"
            ),
            config=config,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
            swiglu_limit=self.share_expert_swiglu_limit,
        )
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=self.num_experts,
            top_k=self.top_k,
            hidden_size=self.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=quant_config,
            activation=(
                "swiglustep" if self.expert_swiglu_limit is not None else "silu"
            ),
            swiglu_limit=self.expert_swiglu_limit,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            routed_scaling_factor=self.routed_scaling_factor,
            e_score_correction_bias=self.gate.expert_bias,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            use_grouped_topk=True,
            router_logits_dtype=torch.float32,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.contiguous().view(-1, hidden_size)
        router_logits, _ = self.gate(hidden_states)
        hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=router_logits
        )
        return hidden_states.view(num_tokens, hidden_size)


class BailingMoeV3DecoderLayer(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        quant_config: QuantizationConfig | None = None,
        layer_id: int = 0,
        prefix: str = "layer",
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        num_speculative_tokens: int = 0,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder=None,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.is_kda_layer = config.layer_types[layer_id] == "linear_attention"
        if self.is_kda_layer:
            self.self_attn = BailingMoeV3KimiDeltaAttention(
                config,
                quant_config=quant_config,
                layer_id=layer_id,
                prefix=f"{prefix}.self_attn",
                model_config=model_config,
                cache_config=cache_config,
                num_speculative_tokens=num_speculative_tokens,
            )
        else:
            self.self_attn = BailingMoeV3MLAAttention(
                config,
                quant_config=quant_config,
                layer_id=layer_id,
                prefix=f"{prefix}.self_attn",
                cache_config=cache_config,
                topk_indices_buffer=topk_indices_buffer,
                index_group_builder=index_group_builder,
            )

        if config.num_experts is not None and layer_id >= config.first_k_dense_replace:
            self.mlp = BailingMoeV3MoE(
                config,
                quant_config=quant_config,
                layer_id=layer_id,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = BailingMoeV3MLP(
                intermediate_size=config.intermediate_size,
                config=config,
                quant_config=quant_config,
                reduce_results=True,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        if self.is_kda_layer:
            attn_output = torch.zeros_like(hidden_states)
            self.self_attn(hidden_states, positions, attn_output)
        else:
            attn_output = self.self_attn(hidden_states, positions)

        hidden_states, residual = self.post_attention_layernorm(attn_output, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class BailingMoeV3Model(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config
        cache_config = vllm_config.cache_config
        num_speculative_tokens = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )

        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_dim = config.hidden_size
        self.num_layers = config.num_hidden_layers

        if get_pp_group().is_first_rank:
            self.word_embeddings = VocabParallelEmbedding(
                self.vocab_size,
                self.embed_dim,
                org_num_embeddings=self.vocab_size,
            )
        else:
            self.word_embeddings = PPMissingLayer()

        self.topk_indices_buffer = None
        index_group_builder = None
        if getattr(config, "index_topk", None) is not None:
            ratio = getattr(config, "index_compress_ratio", 1)
            width = (config.index_topk + ratio - 1 + 127) // 128 * 128
            self.topk_indices_buffer = torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                width,
                dtype=torch.int32,
                device=current_platform.device_type,
            )
            index_group_builder = SparseMLAIndexGroupBuilder(
                self.topk_indices_buffer,
                max_decode_rows=get_sparse_mla_index_group_max_rows(vllm_config),
            )

        def layer_fn(prefix: str):
            layer_idx = int(prefix.split(".")[-1])
            return BailingMoeV3DecoderLayer(
                config=config,
                quant_config=quant_config,
                layer_id=layer_idx,
                prefix=prefix,
                model_config=model_config,
                cache_config=cache_config,
                num_speculative_tokens=num_speculative_tokens,
                topk_indices_buffer=self.topk_indices_buffer,
                index_group_builder=index_group_builder,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            self.num_layers, layer_fn, prefix=f"{prefix}.layers"
        )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()

    @property
    def embed_tokens(self) -> nn.Module:
        return self.word_embeddings

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.word_embeddings(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                self.word_embeddings(input_ids)
                if inputs_embeds is None
                else inputs_embeds
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states: list[torch.Tensor] = []
        self._maybe_add_hidden_state(
            aux_hidden_states, self.start_layer, hidden_states, residual
        )
        for layer_idx in range(self.start_layer, self.end_layer):
            hidden_states, residual = self.layers[layer_idx](
                hidden_states, positions, residual
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            output = {"hidden_states": hidden_states, "residual": residual}
            if aux_hidden_states:
                output.update(self.pack_local_aux_hidden_states(aux_hidden_states))
            return IntermediateTensors(output)
        if residual is not None:
            hidden_states, _ = self.norm(hidden_states, residual)
        else:
            hidden_states = self.norm(hidden_states)
        if self.aux_hidden_state_layers:
            return hidden_states, aux_hidden_states
        return hidden_states

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return make_expert_mapping(self, self.config.num_experts)


class BailingMoeV3ForCausalLM(
    nn.Module, HasInnerState, IsHybrid, SupportsPP, SupportsEagle3
):
    hf_to_vllm_mapper = WeightsMapper(
        weights_transforms=[merge_ling_mla_weights],
        orig_to_new_substr={".attention.": ".self_attn."},
        orig_to_new_prefix={"attention.": "self_attn."},
    )

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "qkvb_proj": ["q_proj", "k_proj", "v_proj", "b_proj"],
        "conv1d": ["q_conv1d", "k_conv1d", "v_conv1d"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        _configure_ling_fp8_quant_config(quant_config, config)
        self.config = config
        self.quant_config = quant_config
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.model = BailingMoeV3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            self.logits_processor = LogitsProcessor(config.vocab_size)
        else:
            self.lm_head = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        return _get_kda_state_shape_for_config(vllm_config)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return load_bailing_weights(self, weights, is_mtp=False)
