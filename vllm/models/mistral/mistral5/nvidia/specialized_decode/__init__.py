# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral 5 NemoChonk specialized decode on NVIDIA Blackwell: executors that run the
FULL-graph speculative decode steps of the target and its MTP draft as a chain of
replaceable stages. Every other step runs the stock forward. `stages.py` defines what
plugs in, `policy.py` when it runs.

On by default for the deployments it was measured on; every other one runs the stock
decode. In `additional_config`, `"decode_backend": "stock"` turns it off, and
`"latency_specialized"` or a `"policy"` requires it: an unsupported deployment raises.
"""

from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedConfig

import vllm.envs as envs
from vllm.config import CompilationMode, CUDAGraphMode, VllmConfig
from vllm.config.compilation import (
    decode_cudagraph_capture_grid,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl

from .policy import DEFAULT, Policy

logger = init_logger(__name__)

NUM_SPECULATIVE_TOKENS = 3
MAX_REQUESTS = 16
TP_SIZE = {"nano": 1, "flash": 4}

_COMMON_GEOMETRY = {
    "head_dim": 256,
    "num_key_value_heads": 1,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 3,
    "num_residual_streams": 3,
    "index_topk": 2048,
    "index_head_dim": 128,
    "dsa_fp8_indexer": True,
    "n_routed_experts": 512,
    "num_experts_per_tok": 10,
    "n_shared_experts": 1,
    "n_group": 1,
    "scoring_func": "sigmoid",
    "use_load_balancing_bias": True,
    "activation_tanh_clamp_scale": 16.0,
}
GEOMETRY: dict[str, dict[str, Any]] = {
    "nano": _COMMON_GEOMETRY
    | {
        "hidden_size": 3072,
        "intermediate_size": 12288,
        "num_attention_heads": 16,
        "linear_num_key_heads": 24,
        "linear_decay_lower_bound": None,
        "index_n_heads": 4,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 768,
        "router_bias_space": "score",
    },
    "flash": _COMMON_GEOMETRY
    | {
        "hidden_size": 5632,
        "intermediate_size": 22528,
        "num_attention_heads": 32,
        "linear_num_key_heads": 40,
        "linear_decay_lower_bound": -20.0,
        "index_n_heads": 8,
        "moe_intermediate_size": 7168,
        "moe_latent_size": 1536,
        "router_bias_space": "logit",
    },
}


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    model: str  # "nano" or "flash"
    tp_size: int
    q: int  # verify tokens per request, 1 + K
    requests: tuple[int, ...]  # the captured request counts up to MAX_REQUESTS
    policy: Policy


def _model(config: PreTrainedConfig) -> tuple[str, list[str]]:
    """The closest supported model and the config's differences from it."""
    differences = {
        model: [
            f"{name}={expected}"
            for name, expected in geometry.items()
            if getattr(config, name, None) != expected
        ]
        for model, geometry in GEOMETRY.items()
    }
    model = min(differences, key=lambda name: len(differences[name]))
    return model, differences[model]


def unsupported(vllm_config: VllmConfig, *, default: bool = False) -> list[str]:
    """What this deployment lacks for the specialized decode; empty if it can run.
    `default`: to run it unasked, which takes what it was measured with."""
    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    cache = vllm_config.cache_config
    compilation = vllm_config.compilation_config
    cudagraph_mode = compilation.cudagraph_mode
    model, differences = _model(vllm_config.model_config.hf_text_config)
    draft_config = spec.draft_model_config if spec is not None else None
    gpus = (100,) if default else (100, 103)
    requirements = {
        f"an {' or '.join(f'SM{sm}' for sm in gpus)} GPU": (
            current_platform.is_cuda()
            and any(current_platform.is_device_capability(sm) for sm in gpus)
        ),
        "no FlashInfer autotuning": not (
            default and vllm_config.kernel_config.enable_flashinfer_autotune
        ),
        "CuTe DSL": has_cutedsl(),
        f"the NemoChonk {model} geometry ({', '.join(differences)})": not differences,
        f"tensor parallel size {TP_SIZE[model]} for {model}": (
            parallel.tensor_parallel_size == TP_SIZE[model]
        ),
        "the custom all-reduce (no --disable-custom-all-reduce)": (
            parallel.tensor_parallel_size == 1 or not parallel.disable_custom_all_reduce
        ),
        "no other parallelism, EPLB or micro-batching": (
            parallel.pipeline_parallel_size == 1
            and parallel.data_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and not parallel.enable_expert_parallel
            and not parallel.enable_eplb
            and not parallel.use_ubatching
        ),
        f"a one-layer MoE MTP with num_speculative_tokens={NUM_SPECULATIVE_TOKENS}, no "
        "adaptive verification, early exit or a dynamic schedule": (
            spec is not None
            and spec.method == "mtp"
            and spec.num_speculative_tokens == NUM_SPECULATIVE_TOKENS
            and not spec.enable_adaptive_verification
            and not spec.draft_early_exit
            and not spec.uses_dynamic_speculative_decoding()
            and draft_config is not None
            and getattr(draft_config.hf_text_config, "ffn_layer_types", None) == ["moe"]
        ),
        f"BF16 with the {model} checkpoint's quantization": (
            vllm_config.model_config.dtype == torch.bfloat16
            and vllm_config.model_config.quantization == "mistral5"
            and getattr(vllm_config.quant_config, "mxfp8_linears", None)
            == (model == "nano")
        ),
        "an fp8_ds_mla KV cache in every layer": (
            cache.cache_dtype == "fp8_ds_mla" and not cache.kv_cache_dtype_skip_layers
        ),
        "FULL CUDA graphs for decode batches only (FULL_AND_PIECEWISE or "
        "FULL_DECODE_ONLY)": cudagraph_mode
        in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY)
        # `vllm bench forward` captures its own graphs.
        or (cudagraph_mode == CUDAGraphMode.NONE and not default),
        "no torch.compile": compilation.mode == CompilationMode.NONE,
        "no sleep mode, weight updates, LoRA, KV transfer or batch invariance": (
            not vllm_config.model_config.enable_sleep_mode
            and vllm_config.weight_transfer_config is None
            and vllm_config.lora_config is None
            and vllm_config.kv_transfer_config is None
            and not envs.VLLM_BATCH_INVARIANT
        ),
        # A peer would read weights where they were before `Stage.prepare` moved them.
        "no ModelExpress": vllm_config.load_config.load_format != "modelexpress",
    }
    return [need for need, ok in requirements.items() if not ok]


def specialized_decode_config(vllm_config: VllmConfig) -> DecodeConfig | None:
    """The settings, or None for the stock decode."""
    extra = vllm_config.additional_config
    extra = extra if isinstance(extra, dict) else {}
    backend = extra.get("decode_backend", "auto")
    if backend not in ("auto", "stock", "latency_specialized"):
        raise ValueError(
            "Supported decode_backend values are auto/stock/latency_specialized"
        )
    if backend == "stock":
        return None
    policy = extra.get("policy", {})
    if not isinstance(policy, dict):
        raise ValueError(f"The specialized decode policy {policy!r} is not a dict")
    default = backend == "auto" and not policy
    if missing := unsupported(vllm_config, default=default):
        needs = f"The Mistral 5 specialized decode needs {'; '.join(missing)}."
        if not default:
            raise ValueError(needs)
        logger.info_once("Running the stock decode. %s", needs)
        return None

    model, _ = _model(vllm_config.model_config.hf_text_config)
    q = vllm_config.uniform_decode_query_len
    max_num_seqs = vllm_config.scheduler_config.max_num_seqs
    compilation = vllm_config.compilation_config
    if compilation.cudagraph_mode == CUDAGraphMode.NONE:
        requests = decode_cudagraph_capture_grid(min(max_num_seqs, MAX_REQUESTS))
    else:
        shapes = decode_cudagraph_capture_shapes(
            compilation.decode_cudagraph_capture_request_sizes or (),
            {q: max_num_seqs},
            decode_cudagraph_capture_max_tokens(compilation),
        )
        requests = [n for n, _ in shapes if n <= MAX_REQUESTS]
    if compilation.cudagraph_mode == CUDAGraphMode.NONE or not requests:
        logger.warning_once(
            "Specialized decode runs in CUDA graphs of up to %d requests, but the "
            "engine captures none here: it serves every step with the stock decode.",
            MAX_REQUESTS,
        )
    return DecodeConfig(
        model=model,
        tp_size=vllm_config.parallel_config.tensor_parallel_size,
        q=q,
        requests=tuple(requests),
        policy=Policy(policy, DEFAULT[model]),
    )
