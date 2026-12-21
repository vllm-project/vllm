# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model constraints for sharding decoder projections across DP ranks."""

from typing import TYPE_CHECKING

from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.config.parallel import ParallelGroup
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def validate_projection_tp(config: "VllmConfig") -> None:
    """Reject a configured projection if the selected model cannot execute it."""
    model = config.model_config
    assert model is not None
    native = current_platform.get_native_projection_tp_groups()
    sizes = {
        ParallelGroup(k): size
        for k, size in config.parallel_config.tensor_parallel_group_sizes.items()
        if size > 1 and not ParallelGroup(k).is_vocab and k not in native
    }
    if not sizes:
        return
    text = model.hf_text_config
    kind = text.model_type
    is_glm5 = kind in ("glm5_next", "glm5_next_text")
    is_v4 = kind in ("deepseek_v4", "deepseek_v41")
    is_kimi = (
        model.hf_config.model_type in ("kimi_k31", "kimi_k3") or kind == "kimi_linear"
    )
    qkv = sizes.get(ParallelGroup.QKV_IPROJ, 1)
    gate = sizes.get(ParallelGroup.G_PROJ, 1)
    output = sizes.get(ParallelGroup.O_PROJ, 1)
    mlp = sizes.get(ParallelGroup.MLP, 1)
    shared = sizes.get(ParallelGroup.SHARED_EXPERT, 1)

    if config.kernel_config.monokernel or (
        isinstance(config.additional_config, dict)
        and config.additional_config.get("decode_backend") == "latency_specialized"
    ):
        raise ValueError("Specialized decode bypasses DP projection collectives.")

    if model.using_transformers_backend():
        raise ValueError("DP projections require a native vLLM model implementation.")
    if not (is_kimi or is_glm5 or is_v4) and kind not in (
        "deepseek",
        "deepseek_v2",
        "deepseek_v3",
        "deepseek_v32",
        "glm_moe_dsa",
        "glm4_moe",
        "glm4_moe_lite",
        "qwen3_moe",
        "qwen3_next",
        "qwen3_5_moe_text",
    ):
        raise ValueError(f"DP projection sharding is not implemented for {kind}.")

    if output > 1:
        if is_v4:
            if not current_platform.is_cuda() or text.o_groups % output:
                raise ValueError(
                    "Grouped tp.o_proj requires CUDA and must divide o_groups."
                )
        else:
            head_dim = (
                getattr(text, "v_head_dim", None)
                or getattr(text, "head_dim", None)
                or text.hidden_size // text.num_attention_heads
            )
            widths = [text.num_attention_heads * head_dim]
            if is_glm5:
                widths.append(text.linear_num_heads * text.linear_head_dim)
            elif is_kimi and (text.linear_attn_config or {}).get("kda_layers"):
                kda_config = text.linear_attn_config
                widths.append(kda_config["num_heads"] * kda_config["head_dim"])
            elif kind in ("qwen3_next", "qwen3_5_moe_text"):
                widths.append(text.linear_num_value_heads * text.linear_value_head_dim)
            if any(width % output for width in widths):
                raise ValueError("tp.o_proj must divide each attention output width.")

    if mlp > 1:
        if is_glm5:
            dense = "dense" in text.mlp_layer_types
        elif kind.startswith("qwen"):
            dense = kind != "qwen3_5_moe_text" and (
                bool(getattr(text, "mlp_only_layers", None))
                or getattr(text, "decoder_sparse_step", 1) > 1
            )
        else:
            dense = (
                getattr(text, "first_k_dense_replace", 0) > 0
                or getattr(text, "moe_layer_freq", 1) > 1
            )
        if not dense:
            raise ValueError("tp.mlp requires at least one dense decoder MLP.")
        if text.intermediate_size % mlp:
            raise ValueError("tp.mlp must divide the dense intermediate size.")

    if shared > 1:
        if is_v4 and current_platform.is_rocm():
            raise ValueError("ROCm V4 shared-expert fusion bypasses tp.shared_expert.")
        if config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS:
            raise ValueError("tp.shared_expert requires a non-fused shared MLP.")
        width = getattr(text, "shared_expert_intermediate_size", 0)
        if not width:
            count = getattr(text, "n_shared_experts", None) or getattr(
                text, "num_shared_experts", 0
            )
            width = (count or 0) * (getattr(text, "moe_intermediate_size", 0) or 0)
        if not width or width % shared:
            raise ValueError(
                "tp.shared_expert must divide a non-empty shared intermediate size."
            )

    if qkv == gate == 1:
        return
    if is_glm5:
        if (
            "linear_attention" not in text.layer_types
            or text.linear_num_heads % qkv
            or text.linear_num_heads % gate
        ):
            raise ValueError(
                "tp.qkv_iproj and tp.g_proj must divide the GLM KDA head count."
            )
    elif is_kimi:
        linear = text.linear_attn_config or {}
        kda = bool(linear.get("kda_layers"))
        if qkv > 1 and not kda:
            raise ValueError("tp.qkv_iproj requires Kimi KDA layers.")
        if kda and (
            linear["num_heads"] % qkv
            or linear["num_heads"] % gate
            or (linear.get("use_full_rank_gate") and max(qkv, gate) % min(qkv, gate))
        ):
            raise ValueError(
                "tp.qkv_iproj and tp.g_proj must divide the Kimi KDA head count. "
                "A fused full-rank gate requires nested group sizes."
            )
        if gate > 1 and (
            (not kda and not text.mla_use_output_gate)
            or (text.mla_use_output_gate and text.num_attention_heads % gate)
        ):
            raise ValueError(
                "tp.g_proj must divide the Kimi attention gate head count."
            )
    else:
        raise ValueError("tp.qkv_iproj and tp.g_proj require GLM-5-Next or Kimi.")
