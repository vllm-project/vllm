# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Side-effect-free configuration for Qwen3 ROCm specialized decode."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.platforms import current_platform


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    qk_norm: bool = True
    # Historical qualification: 33 original prompt tokens plus one decode.
    min_seq_len: int = 34
    int8_weights: bool = False
    full_decode_graph: bool = False


DECODE_CONFIG = DecodeConfig()


def _on_gfx1151() -> bool:
    from vllm.platforms.rocm import on_gfx1151

    return on_gfx1151()


def specialized_decode_config(vllm_config: VllmConfig) -> DecodeConfig | None:
    extra = getattr(vllm_config, "additional_config", {})
    precision = (
        extra.get("qwen3_monokernel_weight_dtype") if isinstance(extra, dict) else None
    )
    if not vllm_config.kernel_config.monokernel:
        if precision is not None:
            raise ValueError("qwen3_monokernel_weight_dtype requires --monokernel")
        return None
    if precision not in (None, "bf16", "int8"):
        raise ValueError("qwen3_monokernel_weight_dtype must be bf16 or int8")

    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    scheduler = vllm_config.scheduler_config
    offload = getattr(vllm_config, "offload_config", None)
    config = model.hf_config.get_text_config()
    decode_config = DECODE_CONFIG
    reasons: list[str] = []

    if not current_platform.is_rocm():
        reasons.append("requires ROCm")
    elif not _on_gfx1151():
        reasons.append("requires gfx1151")

    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    attention = getattr(vllm_config, "attention_config", None)
    if attention is not None:
        backend = attention.backend_per_kind.get("full_attention", attention.backend)
        if backend not in (
            None,
            AttentionBackendEnum.ROCM_ATTN,
            AttentionBackendEnum.ROCM_RDNA_ATTN,
        ):
            reasons.append("requires ROCM_RDNA_ATTN or ROCM_ATTN")

    exact_model_requirements = {
        "hidden_size": decode_config.hidden_size,
        "intermediate_size": decode_config.intermediate_size,
        "num_hidden_layers": decode_config.num_hidden_layers,
        "num_attention_heads": decode_config.num_attention_heads,
        "num_key_value_heads": decode_config.num_key_value_heads,
    }
    for name, expected in exact_model_requirements.items():
        if getattr(config, name, None) != expected:
            reasons.append(f"requires {name}={expected}")

    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    if head_dim != decode_config.head_dim:
        reasons.append(f"requires head_dim={decode_config.head_dim}")

    if parallel.tensor_parallel_size != 1:
        reasons.append("requires tensor parallel size 1")
    if parallel.pipeline_parallel_size != 1:
        reasons.append("requires pipeline parallel size 1")
    if parallel.data_parallel_size != 1:
        reasons.append("requires data parallel size 1")
    if parallel.decode_context_parallel_size != 1:
        reasons.append("requires decode context parallel size 1")
    if parallel.prefill_context_parallel_size != 1:
        reasons.append("requires prefill context parallel size 1")
    if parallel.use_ubatching or parallel.enable_dbo:
        reasons.append("does not support DBO or ubatching")
    if parallel.enable_expert_parallel or parallel.enable_eplb:
        reasons.append("does not support expert parallelism or EPLB")
    if scheduler.async_scheduling and (
        scheduler.max_num_seqs != 1 or getattr(model, "enforce_eager", False)
    ):
        reasons.append("async scheduling requires single-request graph decode")

    if model.dtype != torch.bfloat16:
        reasons.append("requires BF16 weights and activations")
    full_decode_graph = not getattr(model, "enforce_eager", False)
    if full_decode_graph:
        compilation = getattr(vllm_config, "compilation_config", None)
        if getattr(model, "enable_prompt_embeds", False):
            reasons.append("graph replay does not support prompt embeddings")
        decode_only = (
            compilation is not None
            and compilation.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            and compilation.mode == CompilationMode.NONE
            and scheduler.max_num_seqs == 1
        )
        full_and_piecewise = (
            compilation is not None
            and compilation.cudagraph_mode == CUDAGraphMode.FULL_AND_PIECEWISE
            and compilation.mode == CompilationMode.VLLM_COMPILE
        )
        if (
            not (decode_only or full_and_piecewise)
            or compilation is None
            or compilation.decode_cudagraph_capture_request_sizes != [1]
        ):
            reasons.append(
                "requires eager execution, uncompiled FULL_DECODE_ONLY with one "
                "sequence, or compiled FULL_AND_PIECEWISE. Decode graph request "
                "size must be 1"
            )
    if vllm_config.quant_config is not None:
        reasons.append("does not support quantized weights")
    if cache.cache_dtype not in ("auto", "bfloat16"):
        reasons.append("requires BF16 KV cache")
    if getattr(cache, "enable_prefix_caching", False):
        reasons.append("does not support prefix caching")
    if bool(getattr(cache, "enable_extensible_kv_cache", False)):
        reasons.append("does not support extensible KV cache")
    if bool(getattr(cache, "kv_offloading_size", 0)):
        reasons.append("does not support KV offloading")
    if getattr(cache, "use_replayssm", False) or getattr(
        cache, "kv_sharing_fast_prefill", False
    ):
        reasons.append("does not support alternate KV execution paths")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        reasons.append("does not support KV transfer or rebinding")
    if getattr(getattr(vllm_config, "aux_output_config", None), "enabled", False):
        reasons.append("does not support auxiliary outputs")
    if getattr(vllm_config, "ec_transfer_config", None) is not None:
        reasons.append("does not support EC transfer")
    if getattr(vllm_config, "weight_transfer_config", None) is not None:
        reasons.append("does not support external weight transfer")
    if offload is not None:
        if getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0) > 0:
            reasons.append("does not support weight offloading")
        if getattr(getattr(offload, "prefetch", None), "offload_group_size", 0) > 0:
            reasons.append("does not support weight offloading")
    if vllm_config.speculative_config is not None:
        reasons.append("does not support speculative decoding")
    if vllm_config.lora_config is not None:
        reasons.append("does not support LoRA")
    if model.enable_sleep_mode:
        reasons.append("does not support sleep mode")

    if getattr(config, "qk_norm", True) is not decode_config.qk_norm:
        reasons.append("requires qk_norm=True")
    if getattr(config, "attention_bias", False):
        reasons.append("requires bias-free attention projections")
    if getattr(config, "hidden_act", None) != "silu":
        reasons.append("requires SiLU activation")
    if getattr(config, "is_causal", True) is not True:
        reasons.append("requires causal attention")
    if getattr(config, "use_sliding_window", False):
        reasons.append("does not support sliding-window attention")

    if reasons:
        raise ValueError(
            "Qwen3 RDNA dense specialized decode unsupported: " + "; ".join(reasons)
        )
    return replace(
        decode_config,
        full_decode_graph=full_decode_graph,
        int8_weights=precision == "int8",
    )
