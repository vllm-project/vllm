# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Mistral 4 language model (Hugging Face checkpoint format)."""

from collections.abc import Iterable, Iterator

import torch

from vllm.config import VllmConfig
from vllm.model_executor.models.deepseek_v2 import (
    DeepseekV2ForCausalLM,
    DeepseekV2Model,
)

# `attention_factor` value that keeps DeepseekV2Attention logits unscaled.
UNSCALED_ATTENTION_LOGITS = 1.0


def prepare_mistral4_config(vllm_config: VllmConfig) -> None:
    """Adapt Mistral4 HF text config fields to the shared DeepSeek MLA model."""
    config = vllm_config.model_config.hf_config

    if not getattr(config, "rope_interleave", True):
        raise NotImplementedError(
            "Mistral 4 currently requires rope_interleave=True in vLLM."
        )
    if getattr(config, "n_group", 1) != 1 or getattr(config, "topk_group", 1) != 1:
        raise NotImplementedError(
            "Mistral 4 grouped expert routing with n_group/topk_group "
            "other than 1 is not yet supported."
        )

    rope_parameters = dict(config.rope_parameters)
    config.rope_parameters = rope_parameters

    # Mistral4Config defines partial_rotary_factor=0.5 relative to the 128-dim
    # QK head, while DeepseekV2MLAAttention passes qk_rope_head_dim=64 directly
    # to get_rope(). Keeping 0.5 would rotate only 32 dimensions.
    rope_parameters["partial_rotary_factor"] = 1.0

    # DeepseekV2Attention uses "deepseek_llama_scaling" (unscaled logits) when
    # attention_factor == 1.0 and "deepseek_yarn" (mscale_all_dim**2 scaling)
    # otherwise. Mistral 4 keeps attention logits unscaled (apply_scale=false).
    if rope_parameters.get("rope_type", "default") != "default":
        rope_parameters["attention_factor"] = UNSCALED_ATTENTION_LOGITS

    if (
        not hasattr(config, "llama_4_scaling")
        and "original_max_position_embeddings" in rope_parameters
        and "llama_4_scaling_beta" in rope_parameters
    ):
        config.llama_4_scaling = {
            "original_max_position_embeddings": rope_parameters[
                "original_max_position_embeddings"
            ],
            "beta": rope_parameters["llama_4_scaling_beta"],
        }


def _validate_expert_leading_dim(
    name: str,
    tensor: torch.Tensor,
    num_experts: int,
    *,
    expected_ndim: int | None = None,
) -> None:
    if (
        tensor.ndim == 0
        or (expected_ndim is not None and tensor.ndim != expected_ndim)
        or tensor.shape[0] != num_experts
    ):
        raise ValueError(
            "Unexpected packed Mistral 4 expert tensor shape: "
            f"name={name}, shape={tuple(tensor.shape)}, "
            f"num_experts={num_experts}"
        )


def unpack_mistral4_expert_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    num_experts: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Unpack Mistral 4 packed 3D MoE weights and FP8 scales for DeepSeek MoE."""
    gate_up_suffix = ".experts.gate_up_proj"
    down_suffix = ".experts.down_proj"
    gate_up_scale_inv_suffix = ".experts.gate_up_proj_scale_inv"
    down_scale_inv_suffix = ".experts.down_proj_scale_inv"
    gate_up_act_scale_suffix = ".experts.gate_up_proj_activation_scale"
    down_act_scale_suffix = ".experts.down_proj_activation_scale"

    for name, loaded_weight in weights:
        if name.endswith(gate_up_suffix):
            _validate_expert_leading_dim(
                name, loaded_weight, num_experts, expected_ndim=3
            )
            if loaded_weight.shape[1] % 2:
                raise ValueError(
                    "Mistral 4 packed gate/up dimension must be even: "
                    f"name={name}, shape={tuple(loaded_weight.shape)}"
                )
            prefix = name[: -len(gate_up_suffix)]
            gate_weights, up_weights = loaded_weight.chunk(2, dim=1)
            for expert_id in range(num_experts):
                expert_prefix = f"{prefix}.experts.{expert_id}"
                yield f"{expert_prefix}.gate_proj.weight", gate_weights[expert_id]
                yield f"{expert_prefix}.up_proj.weight", up_weights[expert_id]
            continue

        if name.endswith(down_suffix):
            _validate_expert_leading_dim(
                name, loaded_weight, num_experts, expected_ndim=3
            )
            prefix = name[: -len(down_suffix)]
            for expert_id in range(num_experts):
                yield (
                    f"{prefix}.experts.{expert_id}.down_proj.weight",
                    loaded_weight[expert_id],
                )
            continue

        if name.endswith(gate_up_scale_inv_suffix):
            _validate_expert_leading_dim(name, loaded_weight, num_experts)
            prefix = name[: -len(gate_up_scale_inv_suffix)]
            if loaded_weight[0].numel() == 1:
                for expert_id in range(num_experts):
                    scale = loaded_weight[expert_id].reshape(())
                    expert_prefix = f"{prefix}.experts.{expert_id}"
                    yield f"{expert_prefix}.gate_proj.weight_scale", scale
                    yield f"{expert_prefix}.up_proj.weight_scale", scale
            else:
                _validate_expert_leading_dim(
                    name, loaded_weight, num_experts, expected_ndim=3
                )
                if loaded_weight.shape[1] % 2:
                    raise ValueError(
                        "Mistral 4 packed gate/up block scale dimension must be even: "
                        f"name={name}, shape={tuple(loaded_weight.shape)}"
                    )
                gate_scales, up_scales = loaded_weight.chunk(2, dim=1)
                for expert_id in range(num_experts):
                    expert_prefix = f"{prefix}.experts.{expert_id}"
                    yield (
                        f"{expert_prefix}.gate_proj.weight_scale_inv",
                        gate_scales[expert_id],
                    )
                    yield (
                        f"{expert_prefix}.up_proj.weight_scale_inv",
                        up_scales[expert_id],
                    )
            continue

        if name.endswith(down_scale_inv_suffix):
            _validate_expert_leading_dim(name, loaded_weight, num_experts)
            prefix = name[: -len(down_scale_inv_suffix)]
            if loaded_weight[0].numel() == 1:
                for expert_id in range(num_experts):
                    yield (
                        f"{prefix}.experts.{expert_id}.down_proj.weight_scale",
                        loaded_weight[expert_id].reshape(()),
                    )
            else:
                for expert_id in range(num_experts):
                    yield (
                        f"{prefix}.experts.{expert_id}.down_proj.weight_scale_inv",
                        loaded_weight[expert_id],
                    )
            continue

        if name.endswith(gate_up_act_scale_suffix):
            _validate_expert_leading_dim(name, loaded_weight, num_experts)
            if loaded_weight[0].numel() != 1:
                raise ValueError(
                    "Mistral 4 packed activation scale must be scalar per expert: "
                    f"name={name}, shape={tuple(loaded_weight.shape)}"
                )
            prefix = name[: -len(gate_up_act_scale_suffix)]
            for expert_id in range(num_experts):
                scale = loaded_weight[expert_id].reshape(())
                expert_prefix = f"{prefix}.experts.{expert_id}"
                yield f"{expert_prefix}.gate_proj.input_scale", scale
                yield f"{expert_prefix}.up_proj.input_scale", scale
            continue

        if name.endswith(down_act_scale_suffix):
            _validate_expert_leading_dim(name, loaded_weight, num_experts)
            if loaded_weight[0].numel() != 1:
                raise ValueError(
                    "Mistral 4 packed activation scale must be scalar per expert: "
                    f"name={name}, shape={tuple(loaded_weight.shape)}"
                )
            prefix = name[: -len(down_act_scale_suffix)]
            for expert_id in range(num_experts):
                yield (
                    f"{prefix}.experts.{expert_id}.down_proj.input_scale",
                    loaded_weight[expert_id].reshape(()),
                )
            continue

        yield name, loaded_weight


class Mistral4Model(DeepseekV2Model):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        prepare_mistral4_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = unpack_mistral4_expert_weights(
            weights,
            num_experts=self.config.n_routed_experts,
        )
        return super().load_weights(weights)


class Mistral4ForCausalLM(DeepseekV2ForCausalLM):
    model_cls = Mistral4Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        prepare_mistral4_config(vllm_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
