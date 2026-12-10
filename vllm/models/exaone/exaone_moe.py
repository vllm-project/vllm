# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K-EXAONE: pre-norm decoder mixing dense and sparse (MoE) MLP layers."""

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.utils import extract_layer_index

from .base import ExaoneDecoderLayer, ExaoneForCausalLMBase, ExaoneModel
from .config import get_swiglu_limit, is_sparse_mlp_layer
from .layers import ExaoneAttention, ExaoneGatedMLP


class ExaoneMoeSparseMLP(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        swiglu_limit: float | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        self.gate = GateLinear(
            config.hidden_size, config.num_experts, prefix=f"{prefix}.gate"
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(config.num_experts, dtype=torch.float32)
        )

        self.shared_experts: ExaoneGatedMLP | None = None
        num_shared_experts = getattr(config, "num_shared_experts", 0)
        if num_shared_experts > 0:
            self.shared_experts = ExaoneGatedMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe_intermediate_size * num_shared_experts,
                hidden_act=config.hidden_act,
                swiglu_limit=swiglu_limit,
                reduce_results=False,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
            )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            gate=self.gate,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            activation="silu",
            swiglu_limit=swiglu_limit,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            scoring_func="sigmoid",
            routed_scaling_factor=config.routed_scaling_factor,
            e_score_correction_bias=self.e_score_correction_bias,
            prefix=f"{prefix}.experts",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, orig_shape[-1])
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router_logits=hidden_states
        )
        return final_hidden_states.view(orig_shape)


class ExaoneMoeDecoderLayer(ExaoneDecoderLayer):
    pre_norm = True

    def __init__(
        self,
        config: PreTrainedConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        is_mtp: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        layer_idx = extract_layer_index(prefix)
        self.self_attn = ExaoneAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            is_mtp=is_mtp,
            prefix=f"{prefix}.self_attn",
        )

        swiglu_limit = get_swiglu_limit(config, layer_idx)
        self.mlp: ExaoneMoeSparseMLP | ExaoneGatedMLP
        if is_sparse_mlp_layer(config, layer_idx, is_mtp=is_mtp):
            self.mlp = ExaoneMoeSparseMLP(
                config=config,
                swiglu_limit=swiglu_limit,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = ExaoneGatedMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                bias=getattr(config, "mlp_bias", False),
                swiglu_limit=swiglu_limit,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


@support_torch_compile
class ExaoneMoeModel(ExaoneModel):
    decoder_layer_cls = ExaoneMoeDecoderLayer


class ExaoneMoeForCausalLM(ExaoneForCausalLMBase):
    model_cls = ExaoneMoeModel
    # Extra tensors in GPTQ / ModelOpt checkpoints.
    ignore_unexpected_suffixes = tuple(
        sep + name
        for name in ("bias", "k_scale", "v_scale", "weight_scale", "input_scale")
        for sep in "._"
    )
