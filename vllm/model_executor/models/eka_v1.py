# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Eka-V1: a hybrid of Mamba2 (`M`), latent MoE (`E`) and MLA
attention (`*`) layers, ordered by `hybrid_override_pattern`."""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ParallelConfig, VllmConfig
from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_mixer2 import (
    MambaMixer2,
    Mixer2RMSNormGated,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.common import yarn_get_mscale
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    MixtureOfExperts,
    SupportsPP,
    SupportsQuant,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

# Megatron hard-codes this for the Mamba gated norm; other norms use the config.
MAMBA_GATED_NORM_EPS = 1e-5
MAMBA_CONV_KERNEL = 4


class EkaMixer2RMSNormGated(Mixer2RMSNormGated):
    """Grouped gated RMSNorm dispatching to Triton `rms_norm_gated` for `n_groups > 1`.

    Requires every TP rank to own whole groups. Stock `Mixer2RMSNormGated`
    falls back to `forward_native` on CUDA whenever `n_groups != 1`.
    """

    def __init__(
        self,
        full_hidden_size: int,
        full_n_groups: int,
        use_rms_norm: bool = True,
        eps: float = 1e-6,
    ) -> None:
        if not use_rms_norm:
            raise ValueError("EkaMixer2RMSNormGated requires use_rms_norm=True")
        if full_n_groups <= 0 or full_hidden_size % full_n_groups != 0:
            raise ValueError(
                f"full_hidden_size ({full_hidden_size}) must be divisible by "
                f"positive full_n_groups ({full_n_groups})"
            )
        super().__init__(
            full_hidden_size=full_hidden_size,
            full_n_groups=full_n_groups,
            use_rms_norm=use_rms_norm,
            eps=eps,
        )
        if self.n_groups % self.tp_size != 0:
            raise ValueError(
                f"Eka gated norm requires tensor_parallel_size ({self.tp_size}) "
                f"to divide mamba_num_groups ({self.n_groups})"
            )

    @classmethod
    def enabled(cls) -> bool:
        # Runs inside the opaque mamba_mixer2 op, so forward_native is never compiled.
        return True

    def forward_native(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float() * nn.functional.silu(gate.float())
        *prefix_dims, hidden_dim = x.shape
        x = x.view(*prefix_dims, hidden_dim // self.group_size, self.group_size)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = x.view(*prefix_dims, hidden_dim)
        return (self.weight.float() * x).to(input_dtype)

    def forward_cuda(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm_gated(
            x,
            self.weight,
            bias=None,
            z=gate,
            eps=self.variance_epsilon,
            group_size=self.group_size,
            norm_before_gate=False,
        )


class EkaV1MambaDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = MambaMixer2(
            hidden_size=config.hidden_size,
            ssm_state_size=config.mamba_state_dim,
            conv_kernel_size=MAMBA_CONV_KERNEL,
            intermediate_size=intermediate_size,
            use_conv_bias=True,
            use_bias=False,
            n_groups=config.mamba_num_groups,
            num_heads=config.mamba_num_heads,
            head_dim=config.mamba_head_dim,
            rms_norm_eps=MAMBA_GATED_NORM_EPS,
            activation="silu",
            model_config=vllm_config.model_config,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mixer",
        )
        self.mixer.norm = EkaMixer2RMSNormGated(
            intermediate_size,
            config.mamba_num_groups,
            use_rms_norm=True,
            eps=MAMBA_GATED_NORM_EPS,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(hidden_states), residual


class EkaV1SharedExpertMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, x, self.down_proj)
        x, _ = self.down_proj(x)
        return x


class _LatentProjThenNorm(nn.Module):
    def __init__(self, proj: nn.Module, norm: nn.Module) -> None:
        super().__init__()
        # A tuple, so the modules stay registered (and loaded) under EkaV1MoE.
        self._mods = (proj, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj, norm = self._mods
        return norm(proj(x)[0])


class _LatentNormThenProj(nn.Module):
    def __init__(self, norm: nn.Module, proj: nn.Module) -> None:
        super().__init__()
        self._mods = (norm, proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm, proj = self._mods
        return proj(norm(x))[0]


class EkaV1MoE(nn.Module):
    def __init__(
        self,
        config,
        parallel_config: ParallelConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if parallel_config.use_sequence_parallel_moe:
            raise NotImplementedError("EkaV1MoE does not support sequence-parallel MoE")
        if config.scoring_func != "sigmoid":
            raise ValueError(
                f"Eka MoE expects scoring_func='sigmoid', got {config.scoring_func!r}"
            )
        if config.topk_method != "noaux_tc":
            raise ValueError(
                f"Eka MoE expects topk_method='noaux_tc', got {config.topk_method!r}"
            )
        if config.n_group < 1 or config.topk_group < 1:
            raise ValueError(
                "Eka MoE expects positive n_group and topk_group, "
                f"got n_group={config.n_group}, topk_group={config.topk_group}"
            )
        latent_size = config.moe_latent_size

        ep_size = get_ep_group().world_size
        self.enable_eplb = parallel_config.enable_eplb
        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // ep_size

        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        # Must stay fp32: the biases are about 38.0 and collapse to one value in bf16.
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )

        self.shared_experts = (
            EkaV1SharedExpertMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
            )
            if config.n_shared_experts
            else None
        )

        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.fc1_latent_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=config.routed_scaling_factor,
            activation="silu",
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            routed_input_transform=_LatentProjThenNorm(
                self.fc1_latent_proj, self.fc1_latent_norm
            ),
            routed_output_transform=_LatentNormThenProj(
                self.fc2_latent_norm, self.fc2_latent_proj
            ),
            router_logits_dtype=self.gate.out_dtype,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits, _ = self.gate(hidden_states)
        return self.experts(hidden_states=hidden_states, router_logits=router_logits)


class EkaV1MoEDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = EkaV1MoE(
            config,
            parallel_config=vllm_config.parallel_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mixer",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(hidden_states), residual


def _deepseek_yarn_rope_parameters(config) -> dict:
    rs = config.rope_parameters
    rope_type = rs.get("rope_type", rs.get("type"))
    if rope_type != "yarn":
        raise ValueError(f"Eka MLA expects yarn RoPE, got {rope_type!r}")
    rope_cache_len = int(rs["original_max_position_embeddings"] * rs["factor"])
    if rope_cache_len < config.max_position_embeddings:
        raise ValueError(
            f"YaRN cache length ({rope_cache_len}) is smaller than "
            f"max_position_embeddings ({config.max_position_embeddings})"
        )
    return {
        "rope_type": "deepseek_yarn",
        "rope_theta": rs["rope_theta"],
        "factor": rs["factor"],
        "original_max_position_embeddings": rs["original_max_position_embeddings"],
        "beta_fast": rs.get("beta_fast", 32),
        "beta_slow": rs.get("beta_slow", 1),
        "mscale": rs.get("mscale", 1),
        "mscale_all_dim": rs.get("mscale_all_dim", 0),
    }


class EkaV1MLAAttention(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if getattr(config, "rotary_interleaved", False):
            raise ValueError("Eka MLA does not support rotary_interleaved=True")
        if getattr(config, "value_residual_subtraction", False):
            raise ValueError("Value residual subtraction (VRS) is not implemented")
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        if self.q_lora_rank is None:
            raise ValueError("Eka MLA requires q_lora_rank to be set")

        tp_size = get_tensor_model_parallel_world_size()
        if num_heads % tp_size != 0:
            raise ValueError(
                f"num_attention_heads ({num_heads}) must be divisible by "
                f"tensor_parallel_size ({tp_size})"
            )
        num_local_heads = num_heads // tp_size

        self.fused_qkv_a_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            bias=False,
            quant_config=quant_config,
            disable_tp=True,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        # HF uses the class default eps here, not config.rms_norm_eps.
        self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=1e-6)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        rope_parameters = _deepseek_yarn_rope_parameters(config)
        self.rotary_emb = get_rope(
            self.qk_rope_head_dim,
            max_position=config.max_position_embeddings,
            is_neox_style=False,
            rope_parameters=rope_parameters,
        )

        scaling = qk_head_dim**-0.5
        if rope_parameters["mscale_all_dim"]:
            mscale = yarn_get_mscale(
                rope_parameters["factor"], float(rope_parameters["mscale_all_dim"])
            )
            scaling = scaling * mscale * mscale

        self.mla_attn = MultiHeadLatentAttentionWrapper(
            hidden_size,
            num_local_heads,
            scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            MLAModules(
                kv_a_layernorm=self.kv_a_layernorm,
                kv_b_proj=self.kv_b_proj,
                rotary_emb=self.rotary_emb,
                o_proj=self.o_proj,
                fused_qkv_a_proj=self.fused_qkv_a_proj,
                kv_a_proj_with_mqa=None,
                q_a_layernorm=self.q_a_layernorm,
                q_b_proj=self.q_b_proj,
                q_proj=None,
                indexer=None,
                is_sparse=False,
                topk_indices_buffer=None,
            ),
            cache_config,
            quant_config,
            prefix,
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


class EkaV1AttentionDecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = EkaV1MLAAttention(
            config,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.mixer",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(positions, hidden_states), residual


LAYER_TYPES: dict[str, type[nn.Module]] = {
    "M": EkaV1MambaDecoderLayer,
    "E": EkaV1MoEDecoderLayer,
    "*": EkaV1AttentionDecoderLayer,
}


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class EkaV1Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config

        pattern = config.hybrid_override_pattern
        if len(pattern) != config.num_hidden_layers:
            raise ValueError(
                f"hybrid_override_pattern has {len(pattern)} slots, "
                f"num_hidden_layers is {config.num_hidden_layers}"
            )
        unsupported = set(pattern) - set(LAYER_TYPES)
        if unsupported:
            raise ValueError(f"Unsupported Eka layer types: {sorted(unsupported)}")

        if (
            get_pp_group().is_first_rank
            or (config.tie_word_embeddings and get_pp_group().is_last_rank)
            or spec_decode_needs_target_embed(vllm_config)
        ):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        def get_layer(prefix: str) -> nn.Module:
            layer_cls = LAYER_TYPES[pattern[extract_layer_index(prefix)]]
            return layer_cls(vllm_config=vllm_config, prefix=prefix)

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(pattern), get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        if get_pp_group().is_last_rank:
            self.norm_f = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm_f = PPMissingLayer()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions=positions, hidden_states=hidden_states, residual=residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm_f(hidden_states, residual)
        return hidden_states


class EkaV1ForCausalLM(
    nn.Module,
    HasInnerState,
    IsHybrid,
    SupportsPP,
    MixtureOfExperts,
    SupportsQuant,
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "mtp.": None,
            "model.embedding.word_embeddings": "model.embed_tokens",
            "model.decoder.final_norm": "model.norm_f",
            "output_layer": "lm_head",
            "model.decoder.layers.": "model.layers.",
        },
        orig_to_new_substr={
            # Mamba: fused pre-norm weight is the decoder layer norm; loader
            # transforms A_log -> -exp(A_log.float()).
            ".mixer.in_proj.layer_norm_weight": ".norm.weight",
            ".mixer.A_log": ".mixer.A",
            # MoE
            ".pre_mlp_layernorm": ".norm",
            ".mlp.router": ".mixer.gate",
            ".mlp.": ".mixer.",
            ".linear_fc1.gate_proj": ".gate_proj",
            ".linear_fc1.up_proj": ".up_proj",
            ".linear_fc2": ".down_proj",
            # MLA
            ".input_layernorm": ".norm",
            ".self_attention.q_layernorm": ".mixer.q_a_layernorm",
            ".self_attention.kv_layernorm": ".mixer.kv_a_layernorm",
            ".self_attention.linear_q_up_proj": ".mixer.q_b_proj",
            ".self_attention.linear_kv_up_proj": ".mixer.kv_b_proj",
            ".self_attention.linear_proj": ".mixer.o_proj",
            ".self_attention.": ".mixer.",
        },
        orig_to_new_stacked={
            ".mixer.in_proj.weight.z": (".mixer.in_proj.weight", 0),
            ".mixer.in_proj.weight.x": (".mixer.in_proj.weight", 1),
            ".mixer.in_proj.weight.B": (".mixer.in_proj.weight", 2),
            ".mixer.in_proj.weight.C": (".mixer.in_proj.weight", 3),
            ".mixer.in_proj.weight.dt": (".mixer.in_proj.weight", 4),
            ".mixer.conv1d.weight.x": (".mixer.conv1d.weight", 0),
            ".mixer.conv1d.weight.B": (".mixer.conv1d.weight", 1),
            ".mixer.conv1d.weight.C": (".mixer.conv1d.weight", 2),
            ".mixer.conv1d.bias.x": (".mixer.conv1d.bias", 0),
            ".mixer.conv1d.bias.B": (".mixer.conv1d.bias", 1),
            ".mixer.conv1d.bias.C": (".mixer.conv1d.bias", 2),
            ".shared_experts.gate_proj": (".shared_experts.gate_up_proj", 0),
            ".shared_experts.up_proj": (".shared_experts.gate_up_proj", 1),
            ".mixer.linear_q_down_proj": (".mixer.fused_qkv_a_proj", 0),
            ".mixer.linear_kv_down_proj": (".mixer.fused_qkv_a_proj", 1),
        },
    )
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["linear_q_down_proj", "linear_kv_down_proj"],
    }

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        cache_config = vllm_config.cache_config
        if cache_config.use_replayssm:
            raise NotImplementedError("Eka-V1 does not support ReplaySSM")
        return MambaStateDtypeCalculator.mamba2_state_dtype(
            vllm_config.model_config.dtype,
            cache_config.mamba_cache_dtype,
            cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> MambaStateShapes:
        hf_config = vllm_config.model_config.hf_config
        return MambaStateShapeCalculator.mamba2_state_shape(
            intermediate_size=hf_config.mamba_num_heads * hf_config.mamba_head_dim,
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            n_groups=hf_config.mamba_num_groups,
            num_heads=hf_config.mamba_num_heads,
            head_dim=hf_config.mamba_head_dim,
            state_size=hf_config.mamba_state_dim,
            conv_kernel=MAMBA_CONV_KERNEL,
            num_spec=vllm_config.num_speculative_tokens,
            mamba_ssm_cache_dtype=vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.model = EkaV1Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        self.expert_weights = []
        self.moe_mlp_layers: list[EkaV1MoE] = [
            layer.mixer
            for layer in self.model.layers
            if isinstance(layer, EkaV1MoEDecoderLayer)
        ]
        self.moe_layers = [moe.experts for moe in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = config.n_group
        if self.moe_mlp_layers:
            example_moe = self.moe_mlp_layers[-1]
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.n_shared_experts
            self.num_redundant_experts = example_moe.n_redundant_experts
        else:
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        if self.num_local_physical_experts != num_local_physical_experts:
            raise ValueError(
                "Expected num_local_physical_experts="
                f"{self.num_local_physical_experts}, "
                f"got {num_local_physical_experts}"
            )
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for moe in self.moe_mlp_layers:
            moe.n_local_physical_experts = num_local_physical_experts
            moe.n_physical_experts = num_physical_experts
            moe.n_redundant_experts = self.num_redundant_experts
            moe.experts.update_expert_map()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
