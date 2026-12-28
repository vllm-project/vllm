# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import getpass
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import torch
from pydantic import ConfigDict, Field, model_validator

import vllm.envs as envs
from vllm.logger import enable_trace_function_call, init_logger
from vllm.platforms import current_platform
from vllm.transformers_utils.runai_utils import is_runai_obj_uri
from vllm.utils import random_uuid
from vllm.utils.math_utils import cdiv

from .attention import AttentionConfig, HiSparseConfig
from .aux_output import AuxOutputConfig
from .cache import QUANTIZED_MAMBA_SSM_DTYPES, CacheConfig
from .compilation import (
    CompilationConfig,
    CompilationMode,
    CUDAGraphCaptureDefaults,
    CUDAGraphMode,
    decode_cudagraph_capture_shapes,
    validate_cudagraph_capture_grid,
)
from .device import DeviceConfig
from .diffusion import DiffusionConfig
from .ec_events import ECEventsConfig
from .ec_manager_config import EncoderCacheManagerConfig
from .ec_transfer import ECTransferConfig
from .engram import EngramConfig, is_ple_engram_model, model_has_engram_layers
from .fault_tolerance import warn_ft_config_conflicts
from .kernel import NATIVE_MEGA_MOE_BACKENDS, PASSTHROUGH_ALL2ALL_BACKEND, KernelConfig
from .kv_events import KVEventsConfig
from .kv_transfer import KVCacheAccess, KVTransferConfig, hisparse_host_pool_gib
from .load import LoadConfig
from .logging import LoggingConfig
from .lora import LoRAConfig
from .mamba import (
    MambaBackendEnum,
    MambaConfig,
    decode_backend_ssm_dtypes,
    prefill_backend_ssm_dtypes,
)
from .model import ModelConfig
from .model_share import ModelShareConfig
from .observability import ObservabilityConfig
from .offload import OffloadConfig
from .parallel import ALL2ALL_TIMEOUT_BACKENDS, ParallelConfig
from .profiler import ProfilerConfig
from .reasoning import ReasoningConfig
from .scheduler import SchedulerConfig
from .speculative import SpeculativeConfig, build_dynamic_sd_schedule_lookup
from .structured_outputs import StructuredOutputsConfig
from .utils import (
    CompileFactors,
    SupportsCompileFactors,
    assert_runtime_defaults_resolved,
    config,
    get_field,
    is_runtime_default,
    replace,
)
from .watchdog_config import WatchdogConfig
from .watermarking import WatermarkConfig, warn_watermarking_override
from .weight_transfer import WeightTransferConfig

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
    from vllm.sampling_params import BeamSearchParams, SamplingParams
    from vllm.v1.kv_cache_interface import KVCacheGroup
else:
    PreTrainedConfig = Any

    QuantizationConfig = Any

    KVCacheGroup = Any

logger = init_logger(__name__)

_QWEN3_5_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MTP",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeMTP",
    }
)

_QWEN4_EXP_ARCHITECTURES = frozenset(
    {
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpMTP",
        "Clef2ForJointSchema",
    }
)

DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset(
    {
        "AliceAIForCausalLM",
        "BailingMoeV3ForCausalLM",
        "BailingMoeV3MTPModel",
        "BailingMoeV3VLForConditionalGeneration",
        "BeamForCausalLM",
        "DeepseekV32MTPModel",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForConditionalGeneration",
        "DeepSeekV4MTPModel",
        "DeepseekV41ForCausalLM",
        "Dots3NoteForCausalLM",
        "Dots3NoteMTPModel",
        "ErgoForCausalLM",
        "Glm5NextForCausalLM",
        "Glm5NextForConditionalGeneration",
        "Glm5NextMTPModel",
        "GlmMoeDsaForCausalLM",
        "HYV4ForCausalLM",
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
        "HYV4MTPModel",
        "HYV4DFlyModel",
        "InklingForCausalLM",
        "InklingForConditionalGeneration",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK3MTPModel",
        "KimiK31ForConditionalGeneration",
        "KimiLinearForCausalLM",
        "MiniCPM5MoEForCausalLM",
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
        "MistralLarge4ForCausalLM",
        "Mistral5ForCausalLM",
        "Mistral5ForConditionalGeneration",
        "Mistral5MTP",
        "MuseGlimmerForCausalLM",
        "MuseGlimmerForConditionalGeneration",
        "MuseSparkForCausalLM",
        "MuseSparkForConditionalGeneration",
        "Step5ForCausalLM",
        "Step5ForConditionalGeneration",
        *_QWEN4_EXP_ARCHITECTURES,
    }
)


@lru_cache
def default_breakable_cudagraph_architectures() -> frozenset[str]:
    """Architectures defaulting to breakable CUDA graphs on this platform."""
    if current_platform.is_rocm():
        # Breakable CUDA graphs currently regress performance on ROCm for
        # models that can use torch.compile piecewise graphs instead. Do not
        # opt those in by default. Users can still force them with
        # VLLM_USE_BREAKABLE_CUDAGRAPH=1.
        #
        # DeepseekV41ForCausalLM cannot torch.compile, and the ROCm sparse
        # SWA backend only reports AttentionCGSupport.UNIFORM_BATCH. Default
        # FULL_AND_PIECEWISE then dies at capture unless breakable CUDA
        # graphs are on. Enable this architecture so the published AMD
        # recipe can start.
        # HYV4 also runs without torch.compile, preserving runtime-shape
        # kernel selection during graph capture.
        # Qwen3.5 and Qwen4Exp run eager models under vllm/models/*/amd.
        # GLM DSA benefits from breakable CUDA graphs on ROCm.
        return (
            frozenset(
                {
                    "BailingMoeV3ForCausalLM",
                    "BailingMoeV3MTPModel",
                    "BailingMoeV3VLForConditionalGeneration",
                    "DeepseekV41ForCausalLM",
                    "HYV4ForCausalLM",
                    "HYV4VLForConditionalGeneration",
                    "HYV4MTPModel",
                    "GlmMoeDsaForCausalLM",
                    "DeepseekV32MTPModel",
                    "MuseGlimmerForCausalLM",
                    "MuseGlimmerForConditionalGeneration",
                }
            )
            | _QWEN3_5_ARCHITECTURES
            | _QWEN4_EXP_ARCHITECTURES
        )
    if current_platform.is_cuda():
        # Qwen3.5 migrates to breakable CUDA graphs on NVIDIA and ROCm;
        # other platforms keep the torch.compile path.
        return DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES | _QWEN3_5_ARCHITECTURES
    if current_platform.is_xpu():
        return DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES | _QWEN3_5_ARCHITECTURES
    if current_platform.is_cpu():
        return frozenset()
    return DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES


class OptimizationLevel(IntEnum):
    """Optimization level enum."""

    O0 = 0
    """O0 : No optimization. no compilation, no cudagraphs, no other
    optimization, just starting up immediately"""
    O1 = 1
    """O1: Quick optimizations. Dynamo+Inductor compilation and Piecewise
    cudagraphs"""
    O2 = 2
    """O2: Full optimizations. -O1 as well as Full and Piecewise cudagraphs."""
    O3 = 3
    """O3: Currently the same as -O2s."""


PerformanceMode = Literal["balanced", "interactivity", "throughput"]

IS_QUANTIZED = False
# The optimizations that depend on these properties currently set to False
# in all cases.
# if model_config is not None:
#     IS_QUANTIZED = lambda c: c.model_config.is_quantized()
# See https://github.com/vllm-project/vllm/issues/25689.


def enable_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either RMS norm or quant FP8 custom op is active;
    otherwise Inductor handles fusion."""
    return (
        cfg.compilation_config.is_custom_op_enabled("rms_norm")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or cfg.kernel_config.ir_op_priority.rms_norm[0] != "native"
    )


def enable_act_fusion(cfg: "VllmConfig") -> bool:
    """Enable if either SiLU+Mul or quant FP8 custom op is active;
    otherwise Inductor handles fusion.
    Also enable for FP4 models as FP4 quant is always custom so Inductor cannot fuse it.
    """
    return (
        cfg.compilation_config.is_custom_op_enabled("silu_and_mul")
        or cfg.compilation_config.is_custom_op_enabled("quant_fp8")
        or (cfg.model_config is not None and cfg.model_config.is_nvfp4_quantized())
    )


def enable_allreduce_rms_fusion(cfg: "VllmConfig") -> bool:
    """Enable if TP > 1 and Hopper/Blackwell and flashinfer installed."""
    from vllm.utils.flashinfer import has_flashinfer

    # The fused all-reduce + RMSNorm path is not batch-invariant
    if envs.VLLM_BATCH_INVARIANT:
        return False

    if current_platform.is_rocm():
        from vllm._aiter_ops import rocm_aiter_ops

        return (
            rocm_aiter_ops.is_enabled() and cfg.parallel_config.tensor_parallel_size > 1
        )

    return (
        cfg.parallel_config.tensor_parallel_size > 1
        and current_platform.is_cuda()
        and has_flashinfer()
        and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
        )
    )


def enable_rope_kvcache_fusion(cfg: "VllmConfig") -> bool:
    """Enable if the RoPE custom op or another RoPE fusion is requested and
    use_inductor_graph_partition is enabled.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    return (
        rocm_aiter_ops.is_enabled()
        and cfg.compilation_config.uses_rope_kernel()
        and (
            cfg.compilation_config.use_inductor_graph_partition
            or not cfg.compilation_config.splitting_ops_contain_kv_cache_update()
        )
    )


def enable_rope_kvcache_mla_fusion(cfg: "VllmConfig") -> bool:
    """Enable if use_inductor_graph_partition is enabled."""
    return (
        cfg.compilation_config.use_inductor_graph_partition
        or not cfg.compilation_config.splitting_ops_contain_kv_cache_update()
    )


def enable_norm_pad_fusion(cfg: "VllmConfig") -> bool:
    """Enable if using AITER RMSNorm and hidden size is 2880 i.e. gpt-oss."""
    return (
        cfg.kernel_config.ir_op_priority.fused_add_rms_norm[0] == "aiter"
        and cfg.model_config is not None
        and cfg.model_config.get_hidden_size() == 2880
    )


def enable_mla_dual_rms_norm_fusion(cfg: "VllmConfig") -> bool:
    """Enable MLA dual RMS norm fusion on ROCm with AITER."""
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.is_enabled()


def enable_qk_norm_rope_kvcache(cfg: "VllmConfig") -> bool:
    """Enable fused QK-norm + RoPE/MRoPE + KV cache update with AITER."""
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_enabled():
        return False
    cc = cfg.compilation_config
    # Any RoPE fusion opt-in implies the RoPE kernel path. MRoPE still needs the
    # RoPE custom op (added after defaults), so respect an explicit disable.
    return cc.uses_rope_kernel() and "-rotary_embedding" not in cc.custom_ops


OPTIMIZATION_LEVEL_00 = {
    "compilation_config": {
        "pass_config": {
            "fuse_norm_quant": False,
            "fuse_act_quant": False,
            "fuse_allreduce_rms": False,
            "fuse_attn_quant": False,
            "fuse_act_padding": False,
            "fuse_mla_dual_rms_norm": False,
            "fuse_rope_kvcache": False,
            "fuse_qk_norm_rope_kvcache": False,
            "enable_qk_norm_rope_fusion": False,
            "fuse_rope_kvcache_cat_mla": False,
        },
        "cudagraph_mode": CUDAGraphMode.NONE,
        "use_inductor_graph_partition": False,
    },
    "kernel_config": {
        "enable_flashinfer_autotune": False,
        "enable_triton_autotune": False,
    },
}
OPTIMIZATION_LEVEL_01 = {
    "compilation_config": {
        "pass_config": {
            "fuse_norm_quant": enable_norm_fusion,
            "fuse_act_quant": enable_act_fusion,
            "fuse_allreduce_rms": False,
            "fuse_attn_quant": False,
            "fuse_act_padding": enable_norm_pad_fusion,
            "fuse_mla_dual_rms_norm": enable_mla_dual_rms_norm_fusion,
            "fuse_rope_kvcache": False,
            "fuse_qk_norm_rope_kvcache": False,
            "enable_qk_norm_rope_fusion": False,
            "fuse_rope_kvcache_cat_mla": False,
        },
        "cudagraph_mode": CUDAGraphMode.PIECEWISE,
        "use_inductor_graph_partition": False,
    },
    "kernel_config": {
        "enable_flashinfer_autotune": True,
        "enable_triton_autotune": False,
    },
}
OPTIMIZATION_LEVEL_02 = {
    "compilation_config": {
        "pass_config": {
            "fuse_norm_quant": enable_norm_fusion,
            "fuse_act_quant": enable_act_fusion,
            "fuse_allreduce_rms": enable_allreduce_rms_fusion,
            "fuse_attn_quant": IS_QUANTIZED,
            "fuse_act_padding": enable_norm_pad_fusion,
            "fuse_mla_dual_rms_norm": enable_mla_dual_rms_norm_fusion,
            "fuse_rope_kvcache": enable_rope_kvcache_fusion,
            "fuse_qk_norm_rope_kvcache": enable_qk_norm_rope_kvcache,
            "enable_qk_norm_rope_fusion": False,
            "fuse_rope_kvcache_cat_mla": enable_rope_kvcache_mla_fusion,
        },
        "cudagraph_mode": CUDAGraphMode.FULL_AND_PIECEWISE,
        "use_inductor_graph_partition": False,
    },
    "kernel_config": {
        "enable_flashinfer_autotune": True,
        "enable_triton_autotune": False,
    },
}
OPTIMIZATION_LEVEL_03 = {
    "compilation_config": {
        "pass_config": {
            "fuse_norm_quant": enable_norm_fusion,
            "fuse_act_quant": enable_act_fusion,
            "fuse_allreduce_rms": enable_allreduce_rms_fusion,
            "fuse_attn_quant": IS_QUANTIZED,
            "fuse_act_padding": enable_norm_pad_fusion,
            "fuse_mla_dual_rms_norm": enable_mla_dual_rms_norm_fusion,
            "fuse_rope_kvcache": enable_rope_kvcache_fusion,
            "fuse_qk_norm_rope_kvcache": enable_qk_norm_rope_kvcache,
            "enable_qk_norm_rope_fusion": False,
            "fuse_rope_kvcache_cat_mla": enable_rope_kvcache_mla_fusion,
        },
        "cudagraph_mode": CUDAGraphMode.FULL_AND_PIECEWISE,
        "use_inductor_graph_partition": False,
    },
    "kernel_config": {
        "enable_flashinfer_autotune": True,
        "enable_triton_autotune": False,
    },
}

OPTIMIZATION_LEVEL_TO_CONFIG = {
    OptimizationLevel.O0: OPTIMIZATION_LEVEL_00,
    OptimizationLevel.O1: OPTIMIZATION_LEVEL_01,
    OptimizationLevel.O2: OPTIMIZATION_LEVEL_02,
    OptimizationLevel.O3: OPTIMIZATION_LEVEL_03,
}


# top_k values the pinned FlashInfer NVLinkOneSidedAlltoAll accepts.
_ONE_SIDED_SUPPORTED_TOP_K = frozenset({1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 22})


def _has_heterogeneous_moe_layers(model_config: "ModelConfig") -> bool:
    """Whether MoE layers differ in num_experts or top_k (per-layer block_configs)."""
    block_configs = getattr(model_config.hf_text_config, "block_configs", None)
    if not block_configs:
        return False

    def field(block: Any, name: str) -> Any:
        if isinstance(block, dict):
            return block.get(name)
        return getattr(block, name, None)

    shapes = {
        (field(block, "n_routed_experts"), field(block, "num_experts_per_tok"))
        for block in block_configs
        if field(block, "block_type") == "moe"
    }
    return len(shapes) > 1


def _one_sided_model_unsupported_reason(model_config: "ModelConfig") -> str | None:
    """Why a model's MoE layers cannot use flashinfer_nvlink_one_sided."""
    # One shared communication object serves every MoE layer, so all of them
    # must have the same num_experts and top_k (e.g. Nemotron Puzzle varies them
    # per layer).
    if _has_heterogeneous_moe_layers(model_config):
        return "MoE layers with different num_experts or top_k"
    top_k = model_config.get_num_experts_per_tok()
    if top_k and top_k not in _ONE_SIDED_SUPPORTED_TOP_K:
        return f"top_k={top_k}"
    # One-sided dispatch carries BF16/FP16, NVFP4 or 128x128 block FP8.
    quantization = model_config.quantization
    if quantization is None:
        if model_config.dtype in (torch.bfloat16, torch.float16):
            return None
        return f"dtype={model_config.dtype}"
    if quantization == "modelopt_fp4":
        return None
    quant_cfg = model_config.model_arch_config.quantization_config or {}
    if quantization == "fp8" and quant_cfg.get("weight_block_size") == [128, 128]:
        return None
    return f"quantization={quantization!r}"


def _resolved_decode_cudagraph_token_cap(
    compilation_config: CompilationConfig, fallback: int = 0
) -> int:
    """Effective decode token ceiling frozen before prefill-grid union."""
    resolved = compilation_config.resolved_decode_cudagraph_token_limit
    if resolved is not None:
        return int(resolved)
    return int(
        compilation_config.max_decode_cudagraph_capture_tokens
        or compilation_config.max_cudagraph_capture_size
        or fallback
    )


@config(config=ConfigDict(arbitrary_types_allowed=True))
class VllmConfig:
    """Dataclass which contains all vllm-related configuration. This
    simplifies passing around the distinct configurations in the codebase.
    """

    # TODO: use default_factory once default constructing ModelConfig doesn't
    # try to download a model
    model_config: ModelConfig = None  # type: ignore[assignment]
    """Model configuration."""
    cache_config: CacheConfig = Field(default_factory=CacheConfig)
    """Cache configuration."""
    parallel_config: ParallelConfig = Field(default_factory=ParallelConfig)
    """Parallel configuration."""
    scheduler_config: SchedulerConfig = Field(
        default_factory=SchedulerConfig.default_factory,
    )
    """Scheduler configuration."""
    device_config: DeviceConfig = Field(default_factory=DeviceConfig)
    """Device configuration."""
    load_config: LoadConfig = Field(default_factory=LoadConfig)
    """Load configuration."""
    offload_config: OffloadConfig = Field(default_factory=OffloadConfig)
    """Model weight offloading configuration."""
    attention_config: AttentionConfig = Field(default_factory=AttentionConfig)
    """Attention configuration."""
    aux_output_config: AuxOutputConfig = Field(default_factory=AuxOutputConfig)
    """Execution auxiliary output configuration."""
    engram_config: EngramConfig | None = None
    """N-gram embedding storage and sharding settings."""
    mamba_config: MambaConfig = Field(default_factory=MambaConfig)
    """Mamba configuration."""
    kernel_config: KernelConfig = Field(default_factory=KernelConfig)
    """Kernel configuration."""
    lora_config: LoRAConfig | None = None
    """LoRA configuration."""
    speculative_config: SpeculativeConfig | None = None
    """Speculative decoding configuration."""
    num_hash_lookahead_tokens: int = Field(default=0, init=False)
    """Tokens after each block that its hash covers; 0 unless draft KV reads ahead."""
    watermark_config: WatermarkConfig | None = None
    """Text watermarking configuration."""
    diffusion_config: DiffusionConfig | None = None
    """Diffusion LLM (dLLM) configuration."""

    structured_outputs_config: StructuredOutputsConfig = Field(
        default_factory=StructuredOutputsConfig
    )
    """Structured outputs configuration."""
    observability_config: ObservabilityConfig = Field(
        default_factory=ObservabilityConfig
    )
    """Observability configuration."""
    logging_config: LoggingConfig = Field(default_factory=LoggingConfig)
    """Logging configuration."""
    quant_config: QuantizationConfig | None = None
    """Quantization configuration."""
    compilation_config: CompilationConfig = Field(default_factory=CompilationConfig)
    """`torch.compile` and cudagraph capture configuration for the model.

    As a shorthand, one can append compilation arguments via
    -cc.parameter=argument such as `-cc.mode=3` (same as `-cc='{"mode":3}'`).

    You can specify the full compilation config like so:
    `{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8]}`
    """
    profiler_config: ProfilerConfig = Field(default_factory=ProfilerConfig)
    """Profiling configuration."""
    kv_transfer_config: KVTransferConfig | None = None
    """The configurations for distributed KV cache transfer."""
    kv_events_config: KVEventsConfig | None = None
    """The configurations for event publishing."""
    ec_events_config: ECEventsConfig | None = None
    """The configurations for encoder cache event publishing."""
    ec_transfer_config: ECTransferConfig | None = None
    """The configurations for distributed EC cache transfer."""
    ec_manager_config: EncoderCacheManagerConfig = Field(
        default_factory=EncoderCacheManagerConfig
    )
    """The configurations for custom encoder cache manager."""
    reasoning_config: ReasoningConfig | None = None
    """The configurations for reasoning model."""
    # some opaque config, only used to provide additional information
    # for the hash computation, mainly used for testing, debugging or out of
    # tree config registration.
    additional_config: dict | SupportsCompileFactors = Field(default_factory=dict)
    """Additional config for specified platform. Different platforms may
    support different configs. Make sure the configs are valid for the platform
    you are using. Contents must be hashable."""
    instance_id: str = ""
    """The ID of the vLLM instance."""
    optimization_level: OptimizationLevel = OptimizationLevel.O2
    """The optimization level. These levels trade startup time cost for
    performance, with -O0 having the best startup time and -O3 having the best
    performance. -O2 is used by default. See OptimizationLevel for full
    description."""

    performance_mode: PerformanceMode = "balanced"
    """Performance mode for runtime behavior, 'balanced' is the default.
    'interactivity' favors low end-to-end per-request latency at small batch
    sizes (fine-grained CUDA graphs, latency-oriented kernels).
    'throughput' favors aggregate tokens/sec at high concurrency (larger CUDA
    graphs, more aggressive batching, throughput-oriented kernels)."""

    model_share_config: ModelShareConfig | None = None
    """Configuration for copying weights from live peer vLLM engines."""

    weight_transfer_config: WeightTransferConfig | None = None
    """The configurations for weight transfer during RL training."""

    watchdog_config: WatchdogConfig = Field(default_factory=WatchdogConfig)
    """Configuration for the stack-dump watchdog."""

    shutdown_timeout: int = Field(default=0, ge=0)
    """Shutdown grace period for in-flight requests. Shutdown will be delayed for
    up to this amount of time to allow already-running requests to complete. Any
    remaining requests are aborted once the timeout is reached. The process can
    take several more seconds to exit, so set any external kill timeout (such as
    Kubernetes `terminationGracePeriodSeconds`) at least 10 seconds higher.
    """

    def compile_factors(self, include_version: bool = True) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config,
        ensure that it is included in the factors list if
        it affects the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.

        Args:
            include_version: Include the vLLM version in the hash.

        """

        def get_factors(config_obj: SupportsCompileFactors | None) -> CompileFactors:
            return {} if config_obj is None else config_obj.compile_factors()

        factors: CompileFactors = {
            "model": get_factors(self.model_config),
            "cache": get_factors(self.cache_config),
            "parallel": get_factors(self.parallel_config),
            "scheduler": get_factors(self.scheduler_config),
            "device": get_factors(self.device_config),
            "load": get_factors(self.load_config),
            "offload": get_factors(self.offload_config),
            "attention": get_factors(self.attention_config),
            "engram": get_factors(self.engram_config),
            "lora": get_factors(self.lora_config),
            "speculative": get_factors(self.speculative_config),
            "structured_outputs": get_factors(self.structured_outputs_config),
            "profiler": get_factors(self.profiler_config),
            "observability": get_factors(self.observability_config),
            "compilation": get_factors(self.compilation_config),
            "kernel": (
                self.kernel_config.compile_factors(include_ir_impls=False)
                if self.kernel_config is not None
                and self.compilation_config is not None
                and self.compilation_config.mode == CompilationMode.NONE
                else get_factors(self.kernel_config)
            ),
            "kv_transfer": get_factors(self.kv_transfer_config),
            "ec_transfer": get_factors(self.ec_transfer_config),
            "aux_output": get_factors(self.aux_output_config),
        }
        if include_version:
            from vllm import __version__

            factors["version"] = __version__
        if isinstance(self.additional_config, SupportsCompileFactors):
            factors["additional"] = self.additional_config.compile_factors()
        elif self.additional_config:
            factors["additional"] = self.additional_config
        return factors

    @property
    def is_mm_encoder_only(self) -> bool:
        mm_config = (
            self.model_config.multimodal_config
            if self.model_config is not None
            else None
        )
        return bool(mm_config and mm_config.mm_encoder_only)

    @property
    def gpu_iteration_timing(self) -> bool:
        """Whether the output worker times logged iterations with CUDA events.
        Otherwise they are logged without an elapsed time."""
        # TODO: Drop this gate. Untimed iterations could be handled without the
        # config knowing which frontend, executor and engine process are in use.
        parallel_config = self.parallel_config
        # With more API servers the frontend does not log iteration details.
        frontend_logs = (
            self.observability_config.enable_logging_iteration_details
            and parallel_config._api_process_count == 1
        )
        # The worker ends a timed iteration in sample_tokens.
        worker_returns_records = (
            self.model_config is not None
            and self.model_config.runner_type == "generate"
            and not self.is_mm_encoder_only
            and parallel_config.distributed_executor_backend in ("uni", "mp")
            # Only EngineCoreProc publishes the records a dummy batch returns.
            and envs.VLLM_ENABLE_V1_MULTIPROCESSING
        )
        worker_times = self.device_config.device_type == "cuda"
        return frontend_logs and worker_returns_records and worker_times

    @property
    def max_concurrent_batches(self) -> int:
        # PP requires PP-size concurrent batches to fill the pipeline.
        # Async scheduling requires 2 concurrent batches to overlap.
        pp_size = self.parallel_config.pipeline_parallel_size
        if self.scheduler_config.async_scheduling:
            return pp_size + self.scheduler_config.async_scheduling_depth - 1
        return pp_size

    @property
    def max_in_flight_tokens(self) -> int:
        # Upper bound on tokens that are scheduled but not yet settled (freed):
        # every concurrent batch may hold up to a full `max_num_batched_tokens`.
        # Recycling-aware KV cache specs (sliding-window, chunked-local) reserve
        # for this because out-of-window blocks are freed on the processed-token
        # basis, so in-flight steps transiently keep their blocks.
        return (
            self.max_concurrent_batches * self.scheduler_config.max_num_batched_tokens
        )

    @property
    def use_flashinfer_replayssm(self) -> bool:
        return (
            self.cache_config.use_replayssm
            and self.mamba_config.backend == MambaBackendEnum.FLASHINFER
        )

    @property
    def use_replayssm_trackers(self) -> bool:
        """Mamba2 ReplaySSM whose rings follow the runner-committed trackers."""
        return (
            self.cache_config.use_replayssm
            and not self.cache_config.use_kda_recoverssm
            and (self.use_flashinfer_replayssm or self.num_speculative_tokens > 0)
        )

    @property
    def num_speculative_tokens(self) -> int:
        if (
            self.speculative_config is not None
            and self.speculative_config.num_speculative_tokens is not None
        ):
            return self.speculative_config.num_speculative_tokens
        if (
            self.diffusion_config is not None
            and self.diffusion_config.canvas_length is not None
        ):
            return self.diffusion_config.canvas_length
        return 0

    @property
    def num_spec_tokens_for_verification(self) -> int:
        """Draft positions reserved in the target model's state and CUDA graphs."""
        speculative_config = self.speculative_config
        if (
            speculative_config is not None
            and speculative_config.prefill_skip_draft_verification
        ):
            return 0
        return self.num_speculative_tokens

    @property
    def num_scheduled_spec_tokens(self) -> int:
        """Draft tokens the speculator requests and the target can verify."""
        speculative_config = self.speculative_config
        if speculative_config is None:
            return self.num_speculative_tokens
        return min(
            self.num_spec_tokens_for_verification,
            speculative_config.speculator_config.num_scheduled_spec_tokens,
        )

    @property
    def num_lookahead_tokens(self) -> int:
        """KV slots to reserve past the tokens the target model is scheduled for.

        The drafter writes KV for positions beyond the target model's query
        range, so every component that reserves blocks must add this margin:
        the scheduler through `allocate_slots`, and the worker warmup, which
        builds its own `SchedulerOutput`s. Consumers must read this property
        rather than re-deriving their own per-method lookahead, so the
        scheduler and warmup cannot drift apart.
        """
        speculative_config = self.speculative_config
        if speculative_config is None:
            return 0
        return speculative_config.speculator_config.num_lookahead_tokens

    @property
    def num_prefill_lookahead_tokens(self) -> int:
        """Prefill tokens past the computed range that the drafter reads.

        Mid-prefill the drafter consumes tokens the target model has not been
        scheduled for yet, so every component that has to keep them available
        must apply this margin: the scheduler, which never ends a chunk within
        it and shifts encoder scheduling by it, and the components that read
        `num_reprefillable_tokens`. Consumers must read this property rather
        than re-deriving their own per-method lookahead, so those components
        cannot drift apart.
        """
        speculative_config = self.speculative_config
        if speculative_config is None:
            return 0
        return speculative_config.speculator_config.num_prefill_lookahead_tokens

    @property
    def num_reprefillable_tokens(self) -> int:
        """Trailing computed tokens whose drafter KV is not final yet: of the
        `num_prefill_lookahead_tokens` read past the prompt end, only the first
        is sampled, so the rest are rewritten later."""
        return max(0, self.num_prefill_lookahead_tokens - 1)

    def _resolve_num_hash_lookahead_tokens(self) -> int:
        """Resolve the hash lookahead after the relevant configs are finalized."""
        if self.speculative_config is None:
            return 0
        if (
            self.kv_transfer_config is None
            and not self.cache_config.enable_prefix_caching
        ):
            return 0
        return self.speculative_config.speculator_config.num_hash_lookahead_tokens

    @property
    def uniform_decode_query_len(self) -> int:
        """Query length of every request in a uniform decode batch.

        A decode step submits one query for the newly sampled token plus one
        for each draft token, so the widest uniform decode batch the scheduler
        can build is `max_num_seqs * uniform_decode_query_len` tokens. Anything
        that has to cover a decode batch reads this, so the sizing rule cannot
        drift between the places that apply it.

        This deliberately does not derive from the KV slots a drafter reserves
        past the target's query range, which is a *reservation* contract rather
        than a query-length one. The two do not differ by a constant: DFlash
        reserves `num_speculative_tokens + 1` slots yet still verifies `1 +
        num_speculative_tokens` queries, while EAGLE reserves
        `num_speculative_tokens` and verifies the same `1 + n`. Deriving one
        from the other would under-size EAGLE by a full request width, which is
        the failure this property exists to prevent.
        """
        return 1 + self.num_spec_tokens_for_verification

    def get_decode_cudagraph_query_lens(self, decode_query_len: int) -> dict[int, int]:
        """Map each uniform decode query length of a target-shaped runner, whose
        widest is `decode_query_len`, to the most requests its batches have.

        Dynamic speculative decoding drafts as many tokens as its schedule gives
        the batch size, so a query length only runs up to the largest batch size
        that drafts its number of tokens.
        """
        max_num_seqs = self.scheduler_config.max_num_seqs
        speculative_config = self.speculative_config
        num_new_sampled_tokens = decode_query_len - self.num_speculative_tokens
        if (
            speculative_config is None
            or not speculative_config.uses_dynamic_speculative_decoding()
            or num_new_sampled_tokens <= 0
        ):
            return {decode_query_len: max_num_seqs}
        dense_schedule = build_dynamic_sd_schedule_lookup(
            speculative_config.num_speculative_tokens_per_batch_size,
            vllm_max_batch_size=max_num_seqs,
            vllm_num_speculative_tokens=self.num_speculative_tokens,
        )
        # By ascending batch size, so each query length keeps its widest batch.
        return {
            k + num_new_sampled_tokens: batch_size
            for batch_size, k in enumerate(dense_schedule)
            if batch_size > 0
        }

    def get_draft_decode_cudagraph_request_sizes(self) -> list[int]:
        """Request counts of the FULL graphs of one-token draft decodes (see
        `SpeculatorConfig.one_token_draft_decodes`): the request-count grid up
        to `max_num_seqs`. The target's decode cap can be far lower: off SM100
        its default is 512 / (1 + K) requests, 64 at K=7. Above it the K - 1
        draft steps would run eagerly and pay their host launch time on every
        step, while their graphs are small. Empty without such steps or decode
        graphs."""
        speculative_config = self.speculative_config
        sizes = self.compilation_config.decode_cudagraph_capture_request_sizes
        if (
            not sizes
            or speculative_config is None
            or self.num_speculative_tokens < 2
            or not speculative_config.speculator_config.one_token_draft_decodes
        ):
            return []
        max_requests = self.scheduler_config.max_num_seqs
        return validate_cudagraph_capture_grid(
            current_platform.get_decode_cudagraph_capture_grid(max_requests),
            max_requests,
        )

    def get_multitoken_draft_decode_cudagraph_request_sizes(
        self, draft_query_len: int
    ) -> list[int]:
        """Request counts of FULL graphs for multi-token parallel drafters
        (DFlash / DSpark) whose physical query width `draft_query_len` can be
        much smaller than target `1 + N_tree`.

        Deriving the drafter's request grid from its own `draft_query_len`
        prevents wide tree target capacities (`1 + N_tree`) from truncating
        the drafter's FULL graph request coverage below high-concurrency `B`
        (e.g., `B=64` with `Qd=5/7` fits 512/640 tokens even when target
        `R_cfg = floor(512/16) = 32`). Respects explicit user request caps.
        """
        sizes = self.compilation_config.decode_cudagraph_capture_request_sizes
        has_explicit_cap = bool(self.compilation_config.has_explicit_decode_request_cap)
        if draft_query_len <= 0 or (not sizes and has_explicit_cap):
            return []
        # Bound drafter decode graphs by the frozen decode token budget
        # (independent of prefill-only overrides) and max_num_batched_tokens.
        decode_tok_cap = _resolved_decode_cudagraph_token_cap(self.compilation_config)
        max_tokens = min(
            decode_tok_cap,
            int(self.scheduler_config.max_num_batched_tokens),
        )
        if max_tokens <= 0:
            return []
        max_draft_reqs = min(
            int(self.scheduler_config.max_num_seqs),
            max_tokens // int(draft_query_len),
        )
        if max_draft_reqs < 1:
            return []
        if has_explicit_cap:
            return [r for r in (sizes or ()) if 1 <= r <= max_draft_reqs]
        if sizes and max_draft_reqs <= max(sizes):
            return [r for r in sizes if 1 <= r <= max_draft_reqs]
        grid = current_platform.get_decode_cudagraph_capture_grid(max_draft_reqs)
        valid = [r for r in grid if r * draft_query_len <= max_tokens]
        if not valid:
            return [r for r in (sizes or ()) if 1 <= r <= max_draft_reqs]
        return validate_cudagraph_capture_grid(valid, max_draft_reqs)

    def get_varlen_decode_cudagraph_token_sizes(
        self, decode_query_len: int
    ) -> list[int]:
        """Token counts of the FULL decode graphs for adaptive verification,
        whose decode batches mix query lengths up to `decode_query_len`.

        When the user did not set an explicit request cap, honor the frozen
        decode token budget directly so sparse legacy request grids (e.g.
        `floor(640 / 13) * 13 = 637`, stride-16 `48 * 13 = 624`, or
        `40 * 13 = 520`) do not silently shrink varlen decode graph coverage,
        and independent prefill-only overrides cannot inflate it.
        """
        max_requests = self.compilation_config.max_decode_cudagraph_capture_requests
        assert max_requests is not None
        if self.compilation_config.has_explicit_decode_request_cap:
            if max_requests <= 0:
                return []
            req_tokens = max_requests * decode_query_len
            resolved = self.compilation_config.resolved_decode_cudagraph_token_limit
            tok_cap = (
                int(resolved)
                if resolved is not None
                else int(
                    self.compilation_config.max_decode_cudagraph_capture_tokens
                    or req_tokens
                )
            )
            max_tokens = min(
                req_tokens,
                self.scheduler_config.max_num_batched_tokens,
                tok_cap,
            )
        else:
            tok_budget = _resolved_decode_cudagraph_token_cap(
                self.compilation_config, fallback=max_requests * decode_query_len
            )
            max_tokens = min(
                self.scheduler_config.max_num_seqs * decode_query_len,
                self.scheduler_config.max_num_batched_tokens,
                tok_budget,
            )
        if max_tokens <= 0:
            return []
        return validate_cudagraph_capture_grid(
            current_platform.get_varlen_decode_cudagraph_capture_grid(
                max_tokens, self.performance_mode == "interactivity"
            ),
            max_tokens,
        )

    @property
    def use_cumem_cudagraph_pool(self) -> bool:
        """Whether CUDA graphs go to the cuMem pool that sleep offloads."""
        model_config = self.model_config
        return (
            model_config is not None
            and model_config.sleep_mode_offload_cudagraph
            and model_config.enable_sleep_mode
            and model_config.sleep_mode_backend == "cumem"
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and current_platform.is_cuda_alike()
        )

    def _uses_breakable_cudagraph_by_default(self) -> bool:
        model_config = self.model_config
        if model_config is None:
            return False

        architectures = set(model_config.architectures)
        # Multimodal wrappers (e.g. Pixtral) may host a breakable text model.
        text_config = getattr(model_config, "hf_text_config", None)
        architectures.update(getattr(text_config, "architectures", None) or ())
        return bool(architectures & default_breakable_cudagraph_architectures())

    def _uses_breakable_cudagraph_for_batch_invariance(self) -> bool:
        """Avoid freezing runtime-M tile lookup in compiled forward (#54243).

        Breakable graphs look up bf16, unquantized qkv/o/gate_up/down tiles by
        runtime M at capture: tuned tiles on every family, and on Hopper also the
        generic fallback, so every eligible Hopper model can use it. lm_head runs
        outside compiled forward and does not benefit.
        gpt-oss MXFP4 quantizes only MoE experts; its dense Linear layers stay
        bf16. Plain "mxfp4" is excluded: as an online shorthand it also
        quantizes Linear layers. An online quantization_config that quantizes
        Linear layers (linear or targets) is excluded; a moe-only one is not."""
        from vllm.model_executor.determinism import batch_invariant_configs as bi

        model = self.model_config
        if (
            not envs.VLLM_BATCH_INVARIANT
            or model is None
            or model.enforce_eager
            or model.dtype != torch.bfloat16
            or model.quantization not in (None, "gpt_oss_mxfp4")
            or not current_platform.is_cuda()
        ):
            return False
        quant_cfg = getattr(model, "quantization_config", None)
        if isinstance(quant_cfg, dict):
            linear, targets = quant_cfg.get("linear"), quant_cfg.get("targets")
        else:
            linear = getattr(quant_cfg, "linear", None)
            targets = getattr(quant_cfg, "targets", None)
        if linear is not None or targets:
            return False
        family = bi._get_tuned_matmul_arch_family(
            current_platform.get_device_capability()
        )
        if family is None or family not in bi._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS:
            return False
        table = bi._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS[family]
        if family == "hopper":
            return True
        parallel = self.parallel_config
        tp = parallel.tensor_parallel_size
        hidden = model.get_hidden_size()
        head = model.get_head_size()
        heads = model.get_num_attention_heads(parallel)
        kv_heads = model.get_num_kv_heads(parallel)
        shapes = [((heads + 2 * kv_heads) * head, hidden), (hidden, heads * head)]
        intermediate = getattr(model.hf_text_config, "intermediate_size", None)
        # Per-layer sizes (e.g. Gemma3n) are not modeled.
        if isinstance(intermediate, int):
            shapes += [(2 * intermediate // tp, hidden), (hidden, intermediate // tp)]
        return any(shape in table for shape in shapes)

    def _maybe_enable_breakable_cudagraph(self) -> bool:
        if "VLLM_USE_BREAKABLE_CUDAGRAPH" in os.environ:
            enabled = envs.VLLM_USE_BREAKABLE_CUDAGRAPH
        elif self._uses_breakable_cudagraph_by_default():
            enabled = True
            logger.info_once(
                "Auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. "
                "Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out."
            )
        elif (
            envs.VLLM_BATCH_INVARIANT
            and self._uses_breakable_cudagraph_for_batch_invariance()
        ):
            enabled = True
            logger.info_once(
                "VLLM_BATCH_INVARIANT=1: auto-enabling VLLM_USE_BREAKABLE_CUDAGRAPH=1. "
                "Set VLLM_USE_BREAKABLE_CUDAGRAPH=0 to opt out."
            )
        else:
            enabled = False

        self.compilation_config.use_breakable_cudagraph = enabled
        if enabled:
            self.compilation_config.mode = CompilationMode.NONE
        return enabled

    @property
    def needs_dp_coordinator(self) -> bool:
        """Determine if the DPCoordinator process is needed.

        The DPCoordinator is needed in two cases:
        1. For MoE models with DP > 1: to handle wave coordination
           (even in external LB mode, since wave coordination runs in the coordinator)
        2. For non-MoE models in internal/hybrid LB mode: to collect and publish
           queue stats for load balancing across DP ranks

        Returns:
            True if DPCoordinator process is needed, False otherwise.

        """
        # For non-MoE models, only need coordinator in internal/hybrid LB mode
        # (for stats collection).
        return self.parallel_config.data_parallel_size > 1 and (
            self.model_config is None
            or self.model_config.is_moe
            or not self.parallel_config.data_parallel_external_lb
        )

    def enable_trace_function_call_for_thread(self) -> None:
        """Set up function tracing for the current thread,
        if enabled via the `VLLM_TRACE_FUNCTION` environment variable.
        """
        if envs.VLLM_TRACE_FUNCTION:
            tmp_dir = tempfile.gettempdir()
            # add username to tmp_dir to avoid permission issues
            tmp_dir = os.path.join(tmp_dir, getpass.getuser())
            filename = (
                f"VLLM_TRACE_FUNCTION_for_process_{os.getpid()}"
                f"_thread_{threading.get_ident()}_at_{datetime.now()}.log"
            ).replace(" ", "_")
            log_path = os.path.join(
                tmp_dir,
                "vllm",
                f"vllm-instance-{self.instance_id}",
                filename,
            )
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            enable_trace_function_call(log_path)

    @staticmethod
    def _get_quantization_config(
        model_config: ModelConfig, load_config: LoadConfig
    ) -> QuantizationConfig | None:
        """Get the quantization config."""
        if model_config.quantization is not None:
            from vllm.model_executor.model_loader.weight_utils import get_quant_config

            quant_config = get_quant_config(model_config, load_config)
            capability_tuple = current_platform.get_device_capability()

            if capability_tuple is not None:
                capability = capability_tuple.to_int()
                if capability < quant_config.get_min_capability():
                    raise ValueError(
                        f"The quantization method {model_config.quantization} "
                        "is not supported for the current GPU. Minimum "
                        f"capability: {quant_config.get_min_capability()}. "
                        f"Current capability: {capability}."
                    )
            supported_dtypes = quant_config.get_supported_act_dtypes()
            if model_config.dtype not in supported_dtypes:
                raise ValueError(
                    f"{model_config.dtype} is not supported for quantization "
                    f"method {model_config.quantization}. Supported dtypes: "
                    f"{supported_dtypes}"
                )
            quant_config.maybe_update_config(
                model_config.model,
                hf_config=model_config.hf_config,
                revision=model_config.revision,
            )
            return quant_config
        return None

    @staticmethod
    def get_quantization_config(
        model_config: ModelConfig, load_config: LoadConfig
    ) -> QuantizationConfig | None:
        import copy

        # For some reason, the _ version of this modifies the model_config
        # object, so using deepcopy to avoid this problem.
        return VllmConfig._get_quantization_config(
            copy.deepcopy(model_config), load_config
        )

    def with_hf_config(
        self,
        hf_config: PreTrainedConfig,
        architectures: list[str] | None = None,
    ) -> "VllmConfig":
        if architectures is not None:
            hf_config = copy.deepcopy(hf_config)
            hf_config.architectures = architectures
        elif hf_config.architectures is None:
            from transformers.models.auto.modeling_auto import (
                MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
            )

            if hf_config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
                hf_config = copy.deepcopy(hf_config)
                hf_config.architectures = [
                    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[hf_config.model_type]
                ]

        model_config = copy.deepcopy(self.model_config)

        # In Transformers v5, tie_word_embeddings belongs to the config of the class
        # that can see both layers to be tied. For example:
        #
        # SomeVLModel:
        #   self.language_model = SomeLanguageModel(SomeVLTextConfig)
        #   self.vision_model = SomeVisionModel(SomeVLVisionConfig)
        #
        # SomeVLModelForMultimodalLM:
        #   self.model = SomeVLModel(SomeVLConfig)
        #   self.lm_head = nn.Linear()
        #
        # Therefore, tie_word_embeddings is defined in SomeVLConfig and is not present
        # in SomeVLTextConfig*. In vLLM, the lm_head belongs to the language_model, so
        # we must ensure that tie_word_embeddings is set in the language_model's config.
        #
        # *For some models, SomeVLTextConfig may also have a tie_word_embeddings field.
        # This is only the case if SomeVLTextConfig is also used for a text only version
        # of the same model. For example:
        #
        # SomeVLModelForCausalLM:
        #   self.model = SomeLanguageModel(SomeVLTextConfig)
        #   self.lm_head = nn.Linear()
        #
        # Therefore, the presence of tie_word_embeddings in SomeVLTextConfig cannot
        # be used as a signal for whether tie_word_embeddings should be copied from
        # hf_config to the language_model config.
        if model_config.is_multimodal_model and hasattr(
            model_config.hf_config, "tie_word_embeddings"
        ):
            tie_word_embeddings = model_config.hf_config.tie_word_embeddings
            hf_config.get_text_config().tie_word_embeddings = tie_word_embeddings

        model_config.hf_config = hf_config
        model_config.model_arch_config = model_config.get_model_arch_config()
        model_config.is_submodel_config = True

        return replace(self, model_config=model_config)

    def _set_config_default(self, config_obj: Any, key: str, value: Any) -> None:
        """Set config attribute to default if not already set by user.

        Args:
            config_obj: Configuration object to update.
            key: Attribute name.
            value: Default value (static or callable).

        """
        if is_runtime_default(getattr(config_obj, key)):
            # Some config values are known before initialization and are
            # hard coded.
            # Other values depend on the user given configuration, so they are
            # implemented with lambda functions and decided at run time.
            setattr(config_obj, key, value(self) if callable(value) else value)

    def _apply_optimization_level_defaults(self, defaults: dict[str, Any]) -> None:
        """Apply optimization level defaults using self as root.

        Recursively applies values from defaults into nested config objects.
        Only fields present in defaults are overwritten.

        If the user configuration does not specify a value for a default field
        and if the default field is still None after all user selections are
        applied, then default values will be applied to the field. User specified
        fields will not be overridden by the default.

        Args:
            defaults: Dictionary of default values to apply.

        """

        def apply_recursive(config_obj: Any, config_defaults: dict[str, Any]) -> None:
            """Recursively apply defaults to config_obj, using self as root."""
            for key, value in config_defaults.items():
                if not hasattr(config_obj, key):
                    continue

                current = getattr(config_obj, key)
                if isinstance(value, dict) and is_dataclass(current):
                    apply_recursive(current, value)
                else:
                    self._set_config_default(config_obj, key, value)

        apply_recursive(self, defaults)

    def _one_sided_all2all_unsupported_reason(self) -> str | None:
        """Why the deployment cannot use flashinfer_nvlink_one_sided, if it can't."""
        if self.lora_config is not None:
            return "LoRA"
        # Experts picked with --moe-backend decide on their own whether they
        # take one-sided dispatch, and most (triton, deep_gemm, cutlass,
        # emulation, ...) reject it, so any explicit choice keeps the old
        # allgather_reducescatter default.
        moe_backend = self.kernel_config.moe_backend
        if moe_backend != "auto":
            return f"moe_backend={moe_backend!r}"
        # No kernel is both batch invariant and one-sided compatible.
        if envs.VLLM_BATCH_INVARIANT:
            return "VLLM_BATCH_INVARIANT=1"
        model_config = self.model_config
        if model_config is None:
            return None
        if reason := _one_sided_model_unsupported_reason(model_config):
            return reason
        # A separate MoE draft model builds its MoE layers on the same
        # communication object, so it has to fit it and match the target.
        spec = self.speculative_config
        draft = spec.draft_model_config if spec is not None else None
        if spec is not None and draft is not None and draft.is_moe:
            if spec.moe_backend not in (None, "auto"):
                return f"draft moe_backend={spec.moe_backend!r}"
            if reason := _one_sided_model_unsupported_reason(draft):
                return f"draft model {reason}"
            if model_config.is_moe and (
                draft.get_num_experts(),
                draft.get_num_experts_per_tok(),
            ) != (
                model_config.get_num_experts(),
                model_config.get_num_experts_per_tok(),
            ):
                return "a draft model with different num_experts or top_k"
        return None

    def _maybe_fall_back_from_auto_one_sided_all2all(self) -> None:
        """Keep the "auto" all2all default to models one-sided supports."""
        parallel_config = self.parallel_config
        if (
            not parallel_config._all2all_backend_auto_one_sided
            or parallel_config.all2all_backend != "flashinfer_nvlink_one_sided"
        ):
            return
        reason = self._one_sided_all2all_unsupported_reason()
        if reason is None:
            return
        logger.info_once(
            "all2all_backend='auto': using 'allgather_reducescatter' instead of "
            "'flashinfer_nvlink_one_sided', which does not support %s.",
            reason,
        )
        parallel_config.all2all_backend = "allgather_reducescatter"

    def _sync_draft_all2all_backend(self) -> None:
        """Make the draft follow the target's final all2all backend.

        The draft's ParallelConfig is built before this config, so it holds the
        target's backend from before any fallback, while both share one EP
        communicator.
        """
        spec = self.speculative_config
        draft = spec.draft_parallel_config if spec is not None else None
        if (
            draft is not None
            and draft is not self.parallel_config
            and draft.enable_expert_parallel
        ):
            draft.all2all_backend = self.parallel_config.all2all_backend

    def _maybe_disable_dynamic_sd_for_data_parallel(self) -> None:
        speculative_config = self.speculative_config
        if (
            speculative_config is None
            or not speculative_config.uses_dynamic_speculative_decoding()
            or self.parallel_config.data_parallel_size <= 1
            # Non-MoE DP ranks run as independent engines with no DP
            # collectives, so each rank can pick its own K.
            or (self.model_config is not None and not self.model_config.is_moe)
        ):
            return

        logger.warning_once(
            "Dynamic speculative decoding is not supported with data "
            "parallelism for MoE models because data-parallel ranks can select "
            "different speculative-token counts, causing DP divergence and "
            "deadlocks. Disabling num_speculative_tokens_per_batch_size and "
            "falling back to static num_speculative_tokens=%d.",
            speculative_config.num_speculative_tokens,
        )
        speculative_config.num_speculative_tokens_per_batch_size = None

    def _normalize_piecewise_cudagraph_mode(
        self, *, breakable_cudagraph_enabled: bool
    ) -> None:
        compilation_config = self.compilation_config
        if (
            compilation_config.cudagraph_mode.requires_piecewise_compilation()
            and compilation_config.mode != CompilationMode.VLLM_COMPILE
            and not breakable_cudagraph_enabled
        ):
            fallback_mode = compilation_config.cudagraph_mode.without_piecewise()
            logger.info_once(
                "Cudagraph mode %s is not compatible with compilation mode %s. "
                "Overriding to %s.",
                compilation_config.cudagraph_mode,
                compilation_config.mode,
                fallback_mode,
            )
            compilation_config.cudagraph_mode = fallback_mode
            if fallback_mode == CUDAGraphMode.NONE:
                compilation_config.max_cudagraph_capture_size = 0
                compilation_config.cudagraph_capture_sizes = []

    def _post_init_kv_transfer_config(self) -> None:
        """Update KVTransferConfig based on top-level configs in VllmConfig.

        Right now, this function reads the offloading settings from
        CacheConfig and configures the KVTransferConfig accordingly.
        """
        # KV offloading is only activated when kv_offloading_size is set.
        if (kv_offloading_size := self.cache_config.kv_offloading_size) is None:
            return

        kv_offloading_backend = self.cache_config.kv_offloading_backend

        # If no KVTransferConfig is provided, create a default one.
        if self.kv_transfer_config is None:
            self.kv_transfer_config = KVTransferConfig()

        if kv_offloading_backend == "native":
            if envs.VLLM_USE_SIMPLE_KV_OFFLOAD:
                config_connector = "SimpleCPUOffloadConnector"
            else:
                config_connector = "OffloadingConnector"
            self.kv_transfer_config.kv_connector = config_connector
            self.kv_transfer_config.kv_connector_extra_config.update(
                {"cpu_bytes_to_use": kv_offloading_size * (1 << 30)}
            )
        elif kv_offloading_backend == "lmcache":
            # Default to LMCache multi-process (MP) mode. The actual KV
            # storage capacity is managed by the standalone LMCache server
            # process, so ``kv_offloading_size`` is not propagated here.
            # ``LMCacheMPConnector`` falls back to ``tcp://localhost:5555``
            # when host/port are not provided via extra_config.
            self.kv_transfer_config.kv_connector = "LMCacheMPConnector"

        # This is the same for all backends
        self.kv_transfer_config.kv_role = "kv_both"

    def _build_hisparse_kv_transfer_config(self) -> None:
        """Add HiSparse's connectors for `hisparse_config.auto_total_host_mem_gib`, with
        an indexer offload tier sharing the budget under prefix caching, next
        to any other connector (e.g. P/D) the user configured."""
        hisparse_config = self.attention_config.hisparse_config
        if hisparse_config is None or hisparse_config.auto_total_host_mem_gib is None:
            return
        if self.cache_config.kv_offloading_size is not None:
            raise ValueError(
                "hisparse_config.auto_total_host_mem_gib cannot be combined with "
                "--kv-offloading-size."
            )
        kv_transfer_config = self.kv_transfer_config
        if (
            hisparse_host_pool_gib(kv_transfer_config)
            == hisparse_config.auto_total_host_mem_gib
        ):
            return
        if kv_transfer_config is not None and any(
            kv_transfer_config.has_connector(name)
            for name in (
                "HiSparseConnector",
                "OffloadingConnector",
                "MooncakeStoreConnector",
            )
        ):
            raise ValueError(
                "hisparse_config.auto_total_host_mem_gib adds HiSparse's connectors "
                "itself; remove HiSparseConnector and KV offloading connectors "
                "from --kv-transfer-config, or configure them there without "
                "hisparse_config.auto_total_host_mem_gib."
            )
        connectors: list[dict[str, Any]] = [
            {
                "kv_connector": "HiSparseConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "host_pool_gib": hisparse_config.auto_total_host_mem_gib
                },
            }
        ]
        if self.cache_config.enable_prefix_caching:
            connectors.append(
                {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}
            )
        if kv_transfer_config is None:
            self.kv_transfer_config = KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"connectors": connectors},
            )
            return
        if kv_transfer_config.kv_connector == "MultiConnector":
            kv_transfer_config.kv_connector_extra_config["connectors"].extend(
                connectors
            )
            return
        user_connector = {
            f.name: getattr(kv_transfer_config, f.name)
            for f in fields(kv_transfer_config)
            if f.name != "engine_id"
        }
        kv_transfer_config.kv_connector = "MultiConnector"
        kv_transfer_config.kv_connector_module_path = None
        kv_transfer_config.kv_connector_extra_config = {
            "connectors": [user_connector, *connectors]
        }

    def _verify_aux_output_compatibility(self) -> None:
        """Reject configurations unsupported by enabled auxiliary outputs."""
        if not self.aux_output_config.enabled:
            return
        if self.model_config.runner_type == "draft":
            self.aux_output_config = AuxOutputConfig()
            return
        if self.model_config.runner_type != "generate":
            raise ValueError("AuxOutput Connector only supports generate runners.")
        if (
            self.aux_output_config.enable_return_routed_experts
            and not self.model_config.is_moe
        ):
            raise ValueError("AuxOutput Connector only supports MoE models.")
        if not self.cache_config.enable_prefix_caching:
            raise ValueError("AuxOutput Connector requires prefix caching.")
        if self.speculative_config is not None:
            if self.speculative_config.enable_adaptive_verification:
                raise ValueError(
                    "AuxOutput Connector is incompatible with "
                    "adaptive speculative verification."
                )
            if self.speculative_config.tree_num_drafts is not None:
                raise ValueError(
                    "AuxOutput Connector is incompatible with "
                    "tree speculative verification."
                )
        if (
            self.aux_output_config.enable_return_routed_experts
            and self.parallel_config.pipeline_parallel_size > 1
        ):
            raise ValueError(
                "--enable-return-routed-experts is incompatible with "
                "pipeline parallelism (PP > 1)."
            )
        if (
            self.aux_output_config.intermediate_hidden_state_layers
            and self.parallel_config.pipeline_parallel_size > 1
        ):
            raise ValueError(
                "Nonnegative hidden_state_layer_ids are incompatible with "
                "pipeline parallelism (PP > 1)."
            )
        # DCP shards only the KV cache: every DCP rank routes the full batch, and
        # rows are keyed by logical token position and DCP-scaled block hashes.
        # PCP shards the tokens themselves, which capture cannot restore.
        if self.parallel_config.prefill_context_parallel_size > 1:
            raise ValueError(
                "AuxOutput Connector is incompatible with "
                "prefill context parallelism (PCP > 1): auxiliary capture "
                "does not gather PCP-sharded token rows."
            )

    def _verify_direct_reload_compat(self) -> None:
        """Reject configurations that direct weight reload cannot support."""
        transfer = self.weight_transfer_config
        backend = transfer.backend if transfer is not None else None
        needs_direct = backend in ("sharded_rdt", "sharded_nixl")
        mode = envs.VLLM_RELOAD_MODE
        if needs_direct and mode == "layerwise":
            raise ValueError(
                f"The {backend} weight-transfer backend requires direct "
                "reload (VLLM_RELOAD_MODE=auto or direct)."
            )
        # imported only when needed: it loads the model loaders
        if mode != "direct" and not needs_direct:
            return
        from vllm.model_executor.model_loader.reload.direct import (
            direct_reload_refusal,
        )

        reason = direct_reload_refusal(self)
        if reason and needs_direct:
            raise ValueError(
                f"The {backend} weight-transfer backend requires direct "
                f"reload, which does not support {reason}."
            )
        if reason:
            raise ValueError(
                f"Direct reload does not support {reason}. Use "
                "VLLM_RELOAD_MODE=auto or layerwise."
            )

    def _verify_kv_transfer_compat(self) -> None:
        """Reject configurations that silently corrupt KV transfers."""
        if (
            self.kv_transfer_config is None
            or self.kv_transfer_config.kv_connector is None
        ):
            return

        if self.model_config is not None and self.model_config.enable_sleep_mode:
            # Lazy import to avoid circular dependencies
            from vllm.distributed.kv_transfer.kv_connector.factory import (
                KVConnectorFactory,
            )

            connector_cls = KVConnectorFactory.get_connector_class(
                self.kv_transfer_config
            )
            if not connector_cls.supports_sleep_mode(self.kv_transfer_config):
                raise ValueError(
                    f"{self.kv_transfer_config.kv_connector} does not support "
                    "sleep mode."
                )

        # PyTorch's expandable_segments allocator uses CUDA VMM, which can
        # remap a virtual address range to different physical pages over the
        # engine's lifetime. KV connectors that pin KV cache memory (e.g.
        # NixlConnector via ibv_reg_mr, MooncakeConnector) end up with their
        # registrations pointing at stale physical pages after any remap,
        # producing RDMA failures like IBV_WC_REM_ACCESS_ERR /
        # NIXL_ERR_REMOTE_DISCONNECT at the first inter-node KV transfer.
        # We can't enumerate every in-tree and out-of-tree connector that
        # pins memory, so we conservatively reject the combination whenever
        # any KV connector is configured.
        #
        # CuMem allocator is exempt: CuMemAllocator.use_memory_pool toggles
        # expandable_segments off around its pool (see #40812), so the KV
        # cache allocated within that context lands on stable physical pages
        # even when the env var is set.
        if "expandable_segments:True" not in os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", ""
        ):
            return
        if self.model_config is not None and (self.model_config.enable_cumem_allocator):
            return

        raise ValueError(
            f"KV connector {self.kv_transfer_config.kv_connector} is "
            "incompatible with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
            "unless enable_cumem_allocator is also enabled. PyTorch's CUDA VMM "
            "allocator can remap KV cache virtual addresses to different "
            "physical pages, invalidating any pinned/registered KV memory "
            "(e.g. IB memory regions registered by NIXL or Mooncake). Either "
            "unset expandable_segments:True or enable the cumem allocator "
            "(sleep mode does this automatically and also "
            "routes KV allocations through CuMemAllocator's pool, where "
            "expandable_segments is automatically disabled)."
        )

    def _verify_sampling_replay_config(self) -> None:
        model_config = self.model_config
        if model_config is None or not model_config.return_sampling_mask:
            return
        speculative_config = self.speculative_config
        if speculative_config is not None:
            if speculative_config.enable_adaptive_verification:
                raise ValueError(
                    "sampling distribution replay with speculative decoding "
                    "requires fixed verification boundaries; disable "
                    "adaptive verification"
                )
            if speculative_config.tree_num_drafts is not None:
                raise ValueError(
                    "sampling distribution replay with speculative decoding "
                    "requires fixed linear verification; disable tree verification"
                )
        if model_config.is_diffusion:
            raise ValueError(
                "sampling distribution replay does not support diffusion models"
            )
        if model_config.logits_processors:
            raise ValueError(
                "sampling distribution replay does not support custom logits processors"
            )
        if model_config.logprobs_mode != "processed_logprobs":
            raise ValueError(
                "sampling distribution replay requires "
                "logprobs_mode='processed_logprobs' so that returned logprobs "
                "are normalized over the same nucleus as the sampling mask"
            )

    def _verify_trace_replay_config(self) -> None:
        model_config = self.model_config
        if model_config is None or not model_config.enable_trace_replay:
            return

    def _verify_prefill_hold(self) -> None:
        # Only the DP engine core feeds the hold; anywhere else it never holds.
        if not self.scheduler_config.enable_prefill_hold:
            return
        if self.parallel_config.data_parallel_size == 1 or (
            self.model_config is not None and not self.model_config.is_moe
        ):
            raise ValueError(
                "enable_prefill_hold requires data parallelism "
                "(data_parallel_size > 1) on a MoE model."
            )
        if self.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "enable_prefill_hold cannot be combined with "
                "pipeline_parallel_size > 1."
            )
        kv_transfer_config = self.kv_transfer_config
        if kv_transfer_config is not None and (
            kv_transfer_config.is_kv_producer != kv_transfer_config.is_kv_consumer
        ):
            logger.warning(
                "enable_prefill_hold has no effect on a prefill-only or "
                "decode-only instance: it holds prefills only while they would "
                "stall running decodes."
            )

    def _check_supports_watermarking(
        self,
        config: "SamplingParams | BeamSearchParams | None" = None,
        *,
        custom_sampler: bool = False,
    ) -> bool:
        watermark_config = getattr(self, "watermark_config", None)
        if watermark_config is None:
            if config is not None and config.watermarking is True:
                logger.warning_once(
                    "Watermarking is enabled for this request, but the engine has no "
                    "watermark configuration. This and subsequent requests will run "
                    "without watermarking.",
                    scope="global",
                )
            return False
        if self.speculative_config is not None:
            speculative_config = self.speculative_config
            probabilistic_drafts = (
                speculative_config.draft_sample_method == "probabilistic"
            )
            if speculative_config.rejection_sample_method != "standard":
                raise ValueError(
                    "Speculative decoding with watermarking requires "
                    "rejection_sample_method='standard'."
                )
            if not speculative_config.speculator_config.supports_watermarking:
                raise ValueError(
                    "Watermarking supports only dflash (including DFlash2), dspark, "
                    "eagle, eagle3 and mtp speculative decoding, and not LiLiCorr "
                    "or DSpine drafters yet."
                )
            if (
                probabilistic_drafts
                and not watermark_config.allow_target_only_watermarking
                and not watermark_config.supports_speculative_decoding
            ):
                raise ValueError(
                    f"The '{watermark_config.algorithm}' watermarking algorithm "
                    "does not support speculative decoding with probabilistic "
                    "drafts. Use draft_sample_method='greedy', or set "
                    "allow_target_only_watermarking=true to leave draft tokens "
                    "unwatermarked."
                )
            if (
                probabilistic_drafts
                and watermark_config.allow_target_only_watermarking
                and not watermark_config.supports_speculative_decoding
            ):
                logger.warning_once(
                    "Target-only watermarking leaves accepted draft tokens "
                    "unwatermarked, weakening detectability in proportion to the "
                    "share of output tokens supplied by accepted drafts.",
                    scope="global",
                )
            if (
                probabilistic_drafts
                and watermark_config.algorithm == "dual_key_gumbel"
                and watermark_config.alpha
                != get_field(WatermarkConfig, "alpha").default
            ):
                logger.warning_once(
                    "Speculative decoding selects the watermark key by token role: "
                    "draft tokens use key A, recovery and bonus tokens use key B. "
                    "The configured alpha=%s is not used.",
                    watermark_config.alpha,
                    scope="global",
                )
        if custom_sampler:
            raise ValueError(
                "Model-specific custom samplers are not supported with watermarking."
            )
        if config is None:
            return True
        if config.watermarking is False and not watermark_config.enforce:
            return False

        from vllm.sampling_params import BeamSearchParams, SamplingParams

        if isinstance(config, BeamSearchParams):
            logger.warning_once(
                "Watermarking is enabled, but beam search cannot be watermarked. "
                "This and subsequent beam search requests will run without "
                "watermarking.",
                scope="global",
            )
            return False
        if not isinstance(config, SamplingParams):
            raise TypeError(f"Unsupported watermarking config: {type(config).__name__}")
        if config.trace_decode_token_ids is not None:
            logger.warning_once(
                "Watermarking is enabled, but trace replay cannot be watermarked. "
                "This and subsequent trace replay requests will run without "
                "watermarking.",
                scope="global",
            )
            return False
        if config.temperature == 0:
            logger.warning_once(
                "Watermarking is enabled, but greedy decoding "
                "(temperature=0) cannot be watermarked. This and subsequent "
                "greedy requests will use ordinary greedy sampling.",
                scope="global",
            )
            return False
        if config.watermarking is False:
            warn_watermarking_override()
        return True

    def _resolve_and_verify_engram_config(self) -> None:
        """Resolve defaults and validate n-gram embedding settings."""
        model_config = self.model_config
        speculative_config = self.speculative_config
        # Draft configs inherit the target's communication groups and settings.
        # Validate the target because the draft may disable n-gram embeddings.
        if (
            speculative_config is not None
            and model_config is speculative_config.draft_model_config
        ):
            model_config = speculative_config.target_model_config
        if (
            model_config is not None
            and model_config.architecture
            in (
                "DeepseekV41ForCausalLM",
                "HYV4FlashForCausalLM",
                "HYV4FlashVLForConditionalGeneration",
            )
            and getattr(model_config.hf_text_config, "engram_layer_ids", None)
            and self.parallel_config.use_ubatching
        ):
            raise ValueError(
                f"{model_config.architecture} Engram does not support DBO or "
                "microbatching. "
                "Disable --enable-dbo and set --ubatch-size to 0."
            )
        if self.engram_config is None:
            if not model_has_engram_layers(model_config):
                return
            self.engram_config = EngramConfig()
        self.engram_config.verify_model_config(model_config)
        self.engram_config.resolve_dp_shared_memory(self.parallel_config, model_config)
        self.engram_config.verify_parallel_config(self.parallel_config)
        if self.engram_config.peer_group_size and is_ple_engram_model(model_config):
            if self.parallel_config.use_ubatching:
                raise ValueError(
                    "Qwen4Exp Engram pool does not support DBO or microbatching"
                )
            if self.load_config.load_format in ("ipc_cache", "sharded_state"):
                raise ValueError(
                    "Qwen4Exp Engram pool does not support "
                    f"{self.load_config.load_format} loading. Use a full checkpoint."
                )
            if self.weight_transfer_config:
                raise ValueError(
                    "Qwen4Exp Engram pool does not support weight transfer"
                )
        logger.info_once("Resolved Engram configuration: %s", str(self.engram_config))

    def _reject_mismatched_float_kv_cache(self) -> None:
        """Reject an explicit float16/bfloat16 KV dtype that differs from the model."""
        cache_dtype = self.cache_config.cache_dtype
        if self.model_config is None or cache_dtype not in ("float16", "bfloat16"):
            return
        model_dtype = str(self.model_config.dtype).removeprefix("torch.")
        if model_dtype == cache_dtype:
            return
        if (
            cache_dtype == "float16"
            and model_dtype == "bfloat16"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
            and getattr(self.model_config, "architecture", None)
            in (
                "Inkling2ForConditionalGeneration",
                "Inkling2LoopForConditionalGeneration",
            )
            and self.speculative_config is None
        ):
            # Inkling2's SM12 kernel converts stored KV to the query dtype.
            return
        allowed = (
            f"`auto` or `{model_dtype}`"
            if model_dtype in ("float16", "bfloat16")
            else "`auto`"
        )
        raise ValueError(
            f'kv_cache_dtype="{cache_dtype}" is incompatible with '
            f'dtype="{model_dtype}". Please set `--kv-cache-dtype` to {allowed}.'
        )

    def __post_init__(self):
        """Verify configs are valid & consistent with each other."""
        # To give each torch profile run a unique instance name.
        self.instance_id = f"{time.time_ns()}"

        if self.model_config is not None and self.model_config.is_submodel_config:
            # Derived view: the parent config was already validated. The code below
            # would check the view's architecture against the parent's deployment
            # (unsafe when it is empty: use_mla resolves the architecture registry)
            # and rewrite configs shared with the parent.
            self.num_hash_lookahead_tokens = self._resolve_num_hash_lookahead_tokens()
            return

        self._resolve_specialized_decode_switch()
        self._resolve_mm_encoder_only()

        if (
            self.model_share_config is not None
            and self.model_share_config.peers
            and self.load_config.load_format == "auto"
        ):
            logger.info("Model share peers set; using load_format='model_share'.")
            self.load_config.load_format = "model_share"

        if self.is_mm_encoder_only and self.cache_config.enable_prefix_caching:
            # Such an instance publishes encoder embeddings and runs no language
            # model, so it holds no KV cache for prefix caching to reuse and its
            # coordinator would have no group to manage. Disable before
            # `try_verify_and_update_config` so model config hooks (e.g. the
            # hybrid mamba hook setting `mamba_block_size`) already see prefix
            # caching as disabled.
            logger.info(
                "Disabling prefix caching: this instance runs the "
                "multi-modal encoder only."
            )
            self.cache_config.enable_prefix_caching = False

        if self.performance_mode != "balanced":
            logger.info_once("Performance mode set to '%s'.", self.performance_mode)

        # Model hooks derive values from max_model_len, so apply the draft's
        # limit first.
        self._limit_max_model_len_to_draft()
        # Draft loaders can rebuild this config with the target's model_config.
        spec = self.speculative_config
        is_target = self.model_config is not None and (
            spec is None or self.parallel_config is spec.target_parallel_config
        )
        if is_target:
            self.parallel_config.apply_deprecated_dcp_q_replicate(self.model_config)
        self.try_verify_and_update_config()
        self._reject_mismatched_float_kv_cache()
        self._resolve_and_verify_engram_config()

        self._check_supports_watermarking()
        # Models may have supplied their own DCP defaults above; anything still
        # unset falls back to the stock ones.
        self.parallel_config.set_dcp_defaults()

        if self.model_config is not None:
            # Normalize EPLB num_redundant_experts before verification.
            self.parallel_config.compute_eplb_num_redundant_experts(
                self.model_config.get_num_experts()
            )

            self.model_config.verify_with_parallel_config(self.parallel_config)
            if (
                self.parallel_config.dcp_comm_backend == "flashinfer_a2a_fused"
                and self.parallel_config.decode_context_parallel_size > 1
                and not self.model_config.use_mla
            ):
                raise ValueError(
                    "dcp_comm_backend='flashinfer_a2a_fused' supports MLA models only"
                )

            self.parallel_config.is_moe_model = self.model_config.is_moe

            if self.ec_transfer_config is not None:
                self.ec_transfer_config.verify_with_model_config(self.model_config)

        if (
            self.model_config is not None
            and self.model_config.multimodal_config is not None
            and self.model_config.multimodal_config.language_model_only
            and self.compilation_config.cudagraph_mm_encoder
        ):
            raise ValueError(
                "--language-model-only is incompatible with "
                "cudagraph_mm_encoder=True, since it disables all multimodal "
                "inputs and the multimodal encoder is never run. Please "
                "disable one of them."
            )

        self._verify_sampling_replay_config()
        self._verify_trace_replay_config()
        self._verify_prefill_hold()

        # A NIXL side is either fully replicated or fully DCP-sharded; MLA only.
        if (
            self.kv_transfer_config is not None
            and self.kv_transfer_config.has_connector("NixlPullConnector")
        ):
            dcp_size = self.parallel_config.decode_context_parallel_size
            transfer_tp_size = max(
                self.parallel_config.tensor_parallel_size,
                self.parallel_config.prefill_context_parallel_size,
            )
            assert dcp_size in (1, transfer_tp_size), (
                f"decode_context_parallel_size={dcp_size} must be 1 or equal "
                f"to the NIXL transfer parallel size={transfer_tp_size}."
            )
            if self.model_config is not None:
                assert self.model_config.use_mla or dcp_size == 1, (
                    "PD with decode_context_parallel_size > 1 is only "
                    "supported for MLA models."
                )
        if self.lora_config is not None:
            self.lora_config.verify_with_parallel_config(self.parallel_config)
            self.lora_config.verify_with_kernel_config(self.kernel_config)
            self.lora_config.verify_with_compilation_config(self.compilation_config)
            if self.model_config is not None:
                self.lora_config.verify_with_model_config(self.model_config)
            if self.speculative_config is not None:
                self.lora_config.verify_with_speculative_config(
                    self.speculative_config, self.scheduler_config
                )

        if self.mamba_config.enable_stochastic_rounding and (
            self.cache_config.mamba_ssm_cache_dtype
            not in ("float16", *QUANTIZED_MAMBA_SSM_DTYPES)
        ):
            raise ValueError(
                "Stochastic rounding for Mamba cache requires "
                "the SSM cache to be float16, int8 or fp8. Please set it "
                "explicitly, e.g. `--mamba-ssm-cache-dtype float16`, or disable "
                "stochastic rounding by not specifying "
                "`--enable-mamba-cache-stochastic-rounding`."
            )

        if self.quant_config is None and self.model_config is not None:
            self.quant_config = VllmConfig._get_quantization_config(
                self.model_config, self.load_config
            )
        self._verify_direct_reload_compat()

        # "dummy" reads no weights at all, and the sharded formats read a vLLM
        # state dict, which stores tied word embeddings under the lm_head only.
        # Neither can tell us what the original checkpoint contained.
        if self.model_config is not None and self.load_config.load_format not in (
            "dummy",
            "sharded_state",
            "runai_streamer_sharded",
        ):
            self.model_config.maybe_untie_word_embeddings()

        if (
            self.quant_config is not None
            and self.model_config is not None
            and hasattr(self.quant_config, "use_deep_gemm")
            and self.quant_config.use_deep_gemm is None
        ):
            from vllm.utils.deep_gemm import (
                is_deep_gemm_fp8_linear_requested,
                should_auto_disable_deep_gemm,
            )

            model_type = getattr(self.model_config.hf_text_config, "model_type", None)
            if should_auto_disable_deep_gemm(model_type):
                if is_deep_gemm_fp8_linear_requested(self.kernel_config):
                    logger.warning_once(
                        "DeepGemm is auto-disabled for model_type=%s on this "
                        "GPU, but --linear-backend deep_gemm requests it. "
                        "Using DeepGemm for the FP8 linear layers. The "
                        "weights are requantized to E8M0 scales, which is "
                        "lossy.",
                        model_type,
                    )
                else:
                    self.quant_config.use_deep_gemm = False
                    logger.warning_once(
                        "Auto-disabled DeepGemm for model_type=%s on Blackwell. "
                        "To use it anyway, pass --linear-backend deep_gemm for "
                        "the FP8 linear layers. To disable DeepGemm globally, "
                        "set VLLM_USE_DEEP_GEMM=0.",
                        model_type,
                    )

        from vllm.v1.executor.abstract import Executor

        executor_backend = self.parallel_config.distributed_executor_backend
        executor_class = Executor.get_class(self)
        executor_supports_async_sched = executor_class.supports_async_scheduling()
        uses_rocm_deepep_ht_dbo = (
            current_platform.is_rocm()
            and self.parallel_config.enable_dbo
            and self.parallel_config.all2all_backend == "deepep_high_throughput"
        )

        if self.scheduler_config.async_scheduling:
            # Async scheduling explicitly enabled, hard fail any incompatibilities.
            if uses_rocm_deepep_ht_dbo:
                raise ValueError(
                    "Async scheduling is not compatible with ROCm DeepEP "
                    "high-throughput DBO. Please use --no-async-scheduling or "
                    "select a different all2all backend."
                )
            if not executor_supports_async_sched:
                raise ValueError(
                    f"`{executor_backend}` does not support async scheduling yet."
                )
        elif self.scheduler_config.async_scheduling is None:
            # Enable async scheduling unless there is an incompatible option.
            if (
                self.model_config is not None
                and self.model_config.runner_type == "pooling"
            ):
                # The current implementation of asynchronous scheduling negatively
                # impacts performance of pooling models, so we disable by default.
                logger.debug(
                    "Disabling asynchronous scheduling by default for pooling model."
                )
                self.scheduler_config.async_scheduling = False
            elif not executor_supports_async_sched:
                logger.warning_once(
                    "Async scheduling will be disabled because it is not supported "
                    "with the `%s` distributed executor backend. ",
                    executor_backend,
                )
                self.scheduler_config.async_scheduling = False
            elif uses_rocm_deepep_ht_dbo:
                logger.warning_once(
                    "Async scheduling is disabled for ROCm DeepEP "
                    "high-throughput DBO because that combination can corrupt "
                    "DP+EP generation accuracy."
                )
                self.scheduler_config.async_scheduling = False
            else:
                self.scheduler_config.async_scheduling = True

        if self.parallel_config.disable_nccl_for_dp_synchronization is None:
            if self.scheduler_config.async_scheduling:
                if self.parallel_config.data_parallel_size > 1 and (
                    self.model_config is None or self.model_config.is_moe
                ):
                    logger.info_once(
                        "Disabling NCCL for DP synchronization "
                        "when using async scheduling.",
                    )
                self.parallel_config.disable_nccl_for_dp_synchronization = True
            else:
                self.parallel_config.disable_nccl_for_dp_synchronization = False

        if (
            self.parallel_config.enable_fault_tolerance
            and not self.parallel_config.disable_nccl_for_dp_synchronization
        ):
            # FT only supports DP allreduce over the CPU group: recovery
            # rebuilds only the cpu group, so a device-group (NCCL) sync
            # would hang after reinit.
            logger.info_once(
                "Disabling NCCL for DP synchronization because "
                "fault tolerance is enabled.",
            )
            self.parallel_config.disable_nccl_for_dp_synchronization = True

        warn_ft_config_conflicts(self.parallel_config)

        if (
            self.observability_config.per_request_spec_decode_metrics != "none"
            and self.speculative_config is None
        ):
            raise ValueError(
                "--per-request-spec-decode-metrics requires speculative decoding "
                "to be enabled (via --speculative-config)."
            )

        if (
            self.model_config is not None
            and self.model_config.multimodal_config is not None
            and self.model_config.multimodal_config.mm_tensor_ipc == "torch_shm"
            and os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn"
        ):
            raise ValueError(
                "torch_shm is known to fail without "
                "VLLM_WORKER_MULTIPROC_METHOD set to spawn"
            )

        if (
            self.model_config is not None
            and self.scheduler_config.enable_chunked_prefill
            and self.model_config.dtype == torch.float32
            and current_platform.get_device_capability() == (7, 5)
        ):
            logger.warning_once(
                "Turing devices tensor cores do not support float32 matmul. "
                "To workaround this limitation, vLLM will set 'ieee' input "
                "precision for chunked prefill triton kernels."
            )

        if self.model_config is not None and self.model_config.enforce_eager:
            self.compilation_config.mode = CompilationMode.NONE
            self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
            logger.warning_once(
                "Enforce eager set, disabling torch.compile and CUDAGraphs. "
                "This is equivalent to setting -cc.mode=none "
                "-cc.cudagraph_mode=none"
            )

        if os.environ.get("TORCH_COMPILE_DISABLE") == "1":
            logger.warning_once(
                "TORCH_COMPILE_DISABLE is set, disabling torch.compile. "
                "This is equivalent to setting -cc.mode=none"
            )
            self.compilation_config.mode = CompilationMode.NONE

        breakable_cudagraph_enabled = self._maybe_enable_breakable_cudagraph()

        if not breakable_cudagraph_enabled and (
            self.compilation_config.backend == "eager"
            or (
                not is_runtime_default(self.compilation_config.mode)
                and self.compilation_config.mode != CompilationMode.VLLM_COMPILE
            )
        ):
            logger.warning_once(
                "Inductor compilation was disabled by user settings, "
                "optimizations settings that are only active during "
                "inductor compilation will be ignored."
            )

        def has_blocked_weights():
            if self.quant_config is not None:
                if hasattr(self.quant_config, "weight_block_size"):
                    return self.quant_config.weight_block_size is not None
                elif hasattr(self.quant_config, "has_blocked_weights"):
                    return self.quant_config.has_blocked_weights()
            return False

        # Enable quant_fp8 CUDA ops (TODO disable in follow up)
        # On H100 the CUDA kernel is faster than
        # native implementation
        # https://github.com/vllm-project/vllm/issues/25094
        if has_blocked_weights():
            self.compilation_config.enable_custom_op_by_default("quant_fp8")

        current_platform.apply_config_platform_defaults(self)

        if is_runtime_default(self.compilation_config.mode):
            if self.optimization_level > OptimizationLevel.O0:
                self.compilation_config.mode = CompilationMode.VLLM_COMPILE
            else:
                self.compilation_config.mode = CompilationMode.NONE

        # By default, enable torch wrapping only when using custom Inductor lowering
        if is_runtime_default(self.compilation_config.ir_enable_torch_wrap):
            self.compilation_config.ir_enable_torch_wrap = (
                self.compilation_config.mode == CompilationMode.VLLM_COMPILE
                and self.compilation_config.backend == "inductor"
            )

        if all(s not in self.compilation_config.custom_ops for s in ("all", "none")):
            if (
                self.compilation_config.backend == "inductor"
                and self.compilation_config.mode != CompilationMode.NONE
            ):
                self.compilation_config.custom_ops.append("none")
            else:
                self.compilation_config.custom_ops.append("all")

        # Must run before binding a MoE-EP backend, which rejects one-sided.
        self._maybe_fall_back_from_auto_one_sided_all2all()

        # This populates IR op priorities,
        # must happen after compilation mode and backend are decided,
        # but before fusion defaults are applied as those may depend on op priority.
        self.kernel_config.set_platform_defaults(self)
        # After every fallback of the target's backend.
        self._sync_draft_all2all_backend()

        default_config = OPTIMIZATION_LEVEL_TO_CONFIG[self.optimization_level]
        self._apply_optimization_level_defaults(default_config)
        cc = self.compilation_config
        if (
            cc.pass_config.fuse_qk_norm_rope_kvcache
            and "+rotary_embedding" not in cc.custom_ops
        ):
            # MRoPE is not an IR op yet; its fusion matches the RoPE custom op.
            # CompilationConfig only covers an explicit flag; this covers the
            # optimization-level default.
            cc.custom_ops.append("+rotary_embedding")

        self._maybe_disable_dynamic_sd_for_data_parallel()

        if (
            self.attention_config.sparse_mla_prefill_workspace_factor is None
            and self.model_config is not None
        ):
            # Resolved once: KV cache auto-fit can lower max_model_len later, and
            # factor * max_model_len must stay within the workspace reserved at init.
            self.attention_config.sparse_mla_prefill_workspace_factor = (
                5 if self.model_config.max_model_len <= 256 * 1024 else 2
            )

        self._build_hisparse_kv_transfer_config()
        if (
            self.attention_config.hisparse_config is None
            and self.kv_transfer_config is not None
            and self.kv_transfer_config.has_connector("HiSparseConnector")
        ):
            self.attention_config.hisparse_config = HiSparseConfig()

        if self.attention_config.hisparse_config is not None:
            if current_platform.get_hisparse_backend_cls() is None:
                raise ValueError("The current platform does not support HiSparse.")
            if self.parallel_config.pipeline_parallel_size > 1:
                raise ValueError("HiSparse does not support pipeline parallelism.")
            if self.parallel_config.decode_context_parallel_size > 1:
                raise ValueError(
                    "HiSparse does not support decode context parallelism."
                )
            if self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL:
                raise ValueError(
                    "HiSparse does not support cudagraph_mode=FULL; use "
                    "FULL_AND_PIECEWISE (the default), which captures FULL graphs "
                    "for decode batches."
                )
            if not self.scheduler_config.scheduler_reserve_full_isl:
                # Without it, async loads admitted against free host blocks can
                # each wait on host pages the others hold, and waiting requests
                # are never preempted to free them.
                raise ValueError(
                    "HiSparse requires --scheduler-reserve-full-isl; remove "
                    "--no-scheduler-reserve-full-isl."
                )
            if self.parallel_config.use_ubatching:
                # Prefill steps stage host rows per step, not per microbatch,
                # so only decode steps are microbatched.
                logger.warning_once(
                    "HiSparse microbatches only decode steps; ignoring "
                    "dbo_prefill_token_threshold."
                )
                self.parallel_config.dbo_prefill_token_threshold = sys.maxsize
            if (
                self.model_config is not None
                and not hasattr(self.model_config.hf_text_config, "index_topk")
                and getattr(self.model_config.hf_text_config, "indexer_budget", None)
                is None
            ):
                raise ValueError(
                    "HiSparse is only supported for DSA models with index_topk "
                    "and QSA models with indexer_budget."
                )

        if is_target:
            self.attention_config.set_shardq_defaults(self)

        self._normalize_piecewise_cudagraph_mode(
            breakable_cudagraph_enabled=breakable_cudagraph_enabled
        )

        # The hoisted OpaqueObject approach supersedes fast_moe_cold_start.
        self.compilation_config.fast_moe_cold_start = False

        self._set_max_num_scheduled_tokens()

        if current_platform.support_static_graph_mode():
            # if cudagraph_mode has full cudagraphs, we need to check support
            if model_config := self.model_config:
                if (
                    self.compilation_config.cudagraph_mode.has_full_cudagraphs()
                    and model_config.pooler_config is not None
                ):
                    logger.warning_once(
                        "Pooling models do not support full cudagraphs. "
                        "Overriding cudagraph_mode to PIECEWISE."
                    )
                    self.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
                elif (
                    model_config.is_encoder_decoder
                    and self.compilation_config.cudagraph_mode
                    not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY)
                ):
                    logger.info_once(
                        "Encoder-decoder models do not support %s. "
                        "Overriding cudagraph_mode to FULL_DECODE_ONLY.",
                        self.compilation_config.cudagraph_mode.name,
                    )
                    self.compilation_config.cudagraph_mode = (
                        CUDAGraphMode.FULL_DECODE_ONLY
                    )

            # Check if KV connector requires PIECEWISE mode for CUDA graphs
            if (
                self.kv_transfer_config is not None
                and self.kv_transfer_config.is_kv_transfer_instance
                and self.compilation_config.cudagraph_mode.has_full_cudagraphs()
            ):
                # Lazy import to avoid circular dependencies
                from vllm.distributed.kv_transfer.kv_connector.factory import (
                    KVConnectorFactory,
                )

                connector_cls = KVConnectorFactory.get_connector_class(
                    self.kv_transfer_config
                )
                if connector_cls.requires_piecewise_for_cudagraph(
                    self.kv_transfer_config.kv_connector_extra_config
                ):
                    logger.warning_once(
                        "KV connector %s requires PIECEWISE CUDA graph mode "
                        "due to layerwise async operations that cannot be "
                        "captured in CUDA graphs. "
                        "Overriding cudagraph_mode from %s to PIECEWISE.",
                        connector_cls.__name__,
                        self.compilation_config.cudagraph_mode.name,
                    )
                    self.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE

            # disable cudagraph when enforce eager execution
            if self.model_config is not None and self.model_config.enforce_eager:
                logger.info_once("Cudagraph is disabled under eager mode")
                self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
                # override related settings when enforce eager
                self.compilation_config.max_cudagraph_capture_size = 0
                self.compilation_config.cudagraph_capture_sizes = []
            else:
                self.compilation_config.cudagraph_num_of_warmups = 1

            self._set_cudagraph_sizes()

        else:
            self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

        if self.cache_config.kv_sharing_fast_prefill:
            if (
                self.speculative_config is not None
                and self.speculative_config.uses_target_hidden_states
            ):
                raise ValueError(
                    "Fast prefill optimization for KV sharing is not "
                    "compatible with EAGLE as EAGLE requires correct logits "
                    "for all tokens while fast prefill gives incorrect logits "
                    "for prompt tokens."
                )

            logger.warning_once(
                "--kv-sharing-fast-prefill requires changes on model side for "
                "correctness and to realize prefill savings."
            )

        if (
            self.model_config
            and self.model_config.architecture == "WhisperForConditionalGeneration"
            and os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") != "spawn"
        ):
            logger.warning_once(
                "Whisper is known to have issues with "
                "forked workers. If startup is hanging, "
                "try setting 'VLLM_WORKER_MULTIPROC_METHOD' "
                "to 'spawn'."
            )

        if (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
            and not self.cache_config.enable_prefix_caching
        ):
            logger.warning_once(
                "KV cache events are on, but prefix caching is not enabled. "
                "Use --enable-prefix-caching to enable."
            )
        if (
            self.kv_events_config is not None
            and self.kv_events_config.publisher != "null"
            and not self.kv_events_config.enable_kv_cache_events
        ):
            logger.warning_once(
                "KV cache events are disabled, "
                "but the scheduler is configured to publish them. "
                "Modify KVEventsConfig.enable_kv_cache_events "
                "to True to enable."
            )
        if (
            self.ec_events_config is not None
            and self.ec_events_config.publisher != "null"
            and not self.ec_events_config.enable_ec_cache_events
        ):
            logger.warning_once(
                "Encoder cache events are disabled, "
                "but the scheduler is configured to publish them. "
                "Modify ECEventsConfig.enable_ec_cache_events "
                "to True to enable."
            )
        current_platform.check_and_update_config(self)

        # Model and platform hooks can disable chunked prefill or change its budget.
        if self.model_config is not None:
            self.resolve_unchunked_prefill()

        # After the platform hook, which has the last word on async scheduling.
        if (
            self.diffusion_config is not None
            and self.scheduler_config.scheduler_cls is None
        ):
            scheduler_name = (
                "DiffusionAsyncScheduler"
                if self.scheduler_config.async_scheduling
                else "DiffusionScheduler"
            )
            self.scheduler_config.scheduler_cls = (
                f"vllm.v1.core.sched.diffusion_scheduler.{scheduler_name}"
            )

        self._normalize_piecewise_cudagraph_mode(
            breakable_cudagraph_enabled=breakable_cudagraph_enabled
        )

        self._resolve_mm_embedding_inputs()
        self._resolve_mm_processor_device()
        self._resolve_mm_video_decode_device()
        self._validate_mm_processor_device()

        self._disable_cudagraphs_for_stock_torch_compile()
        self._validate_model_runner()
        self._resolve_extensible_kv_cache()

        self._validate_profiler_config()
        self._validate_batch_sharded_sampling()
        self._validate_adaptive_verification()
        self._validate_kv_checksum()

        # Re-compute compile ranges after platform-specific config updates
        # (e.g., XPU may lower max_num_batched_tokens when MLA is enabled)
        self._set_compile_ranges()

        if (
            self.parallel_config.all2all_timeout_seconds is not None
            and self.parallel_config.all2all_backend not in ALL2ALL_TIMEOUT_BACKENDS
        ):
            raise ValueError(
                "--all2all-timeout-seconds needs an all2all backend with a "
                "configurable GPU timeout "
                f"({', '.join(ALL2ALL_TIMEOUT_BACKENDS)}), but the backend in use is"
                f" {self.parallel_config.all2all_backend!r}."
            )

        if self.parallel_config.all2all_backend == "moonep":
            if (
                self.model_config is not None
                and self.model_config.quantization is not None
            ):
                raise ValueError(
                    "The moonep all2all backend currently supports unquantized "
                    "BF16 models only; got "
                    f"quantization={self.model_config.quantization!r}. Use a "
                    "different --all2all-backend for quantized models."
                )
            if (
                self.model_config is not None
                and self.model_config.dtype != torch.bfloat16
            ):
                raise ValueError(
                    "The moonep all2all backend currently supports BF16 models "
                    f"only; got dtype={self.model_config.dtype}. Use a "
                    "different --all2all-backend or --dtype bfloat16."
                )
            if self.parallel_config.enable_eplb:
                raise ValueError(
                    "The moonep all2all backend does not support EPLB yet: "
                    "EPLB rearranges expert parameters in a layout MoonEP's "
                    "replicated [E+B] weights do not follow. Disable "
                    "--enable-eplb or use a different --all2all-backend."
                )
            if self.parallel_config.expert_placement_strategy != "linear":
                raise ValueError(
                    "The moonep all2all backend requires linear expert "
                    "placement: its load-time all-gather assumes each rank "
                    "holds a contiguous chunk of the global expert range. Got "
                    "--expert-placement-strategy "
                    f"{self.parallel_config.expert_placement_strategy!r}."
                )
            # Enforced here rather than in set_splitting_ops_for_v1 so it
            # holds for every compilation mode, and keyed on use_all2all so
            # PCP/SP-only topologies are covered too: MoonEP dispatch/combine
            # are eager-only and must not be captured.
            if (
                self.parallel_config.use_all2all
                and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            ):
                logger.info(
                    "MoonEP: Disabling CUDA Graphs since the MoonEP "
                    "integration is currently eager-only."
                )
                self.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

        # Do this after all the updates to compilation_config.mode
        effective_dp_size = (
            self.parallel_config.data_parallel_size
            if self.model_config is None or self.model_config.is_moe
            else 1
        )
        self.compilation_config.set_splitting_ops_for_v1(
            all2all_backend=self.parallel_config.all2all_backend,
            data_parallel_size=effective_dp_size,
        )

        # final check of cudagraph mode after all possible updates
        if (
            current_platform.is_cuda_alike()
            and self.compilation_config.cudagraph_mode.requires_piecewise_compilation()
        ):
            assert (
                self.compilation_config.mode == CompilationMode.VLLM_COMPILE
                or self.compilation_config.use_breakable_cudagraph
            ), (
                "Compilation mode should be CompilationMode.VLLM_COMPILE "
                "when cudagraph_mode piecewise cudagraphs is used, "
                f"cudagraph_mode={self.compilation_config.cudagraph_mode}"
            )

        if (
            self.parallel_config.use_ubatching
            and self.parallel_config.dbo_schedule != "all-reduce-overlap"
        ):
            a2a_backend = self.parallel_config.all2all_backend
            if current_platform.is_rocm():
                supported_backends = [
                    "deepep_low_latency",
                    "deepep_high_throughput",
                    "nixl_ep",
                    # The naive DP/EP prepare/finalize runs its all-gather /
                    # reduce-scatter on the comm stream under DBO.
                    "allgather_reducescatter",
                ]
            else:
                # CUDA and other platforms.
                supported_backends = [
                    "deepep_low_latency",
                    "deepep_high_throughput",
                    "nixl_ep",
                    "mooncake_ep",
                ]
            assert a2a_backend in supported_backends, (
                "Microbatching currently only supports the "
                f"{', '.join(supported_backends)} all2all backends on this "
                f"platform. {a2a_backend} is not supported. To fix use one of "
                f"{', '.join('--all2all-backend=' + b for b in supported_backends)}"
                " and install the matching kernels."
            )

            self._raise_dbo_thresholds_for_spec_decode()

        if not self.instance_id:
            self.instance_id = random_uuid()[:5]

        if self.reasoning_config is not None and self.model_config is not None:
            self.reasoning_config.initialize_token_ids(self.model_config)
            if not self.reasoning_config.enabled:
                logger.warning_once(
                    "Auto-initialization of reasoning token IDs failed. "
                    "Please check whether your reasoning parser has implemented "
                    "the `reasoning_start_str` and `reasoning_end_str`."
                )

        # Resolve kv_offloading-derived connector name into kv_transfer_config
        # before the HMA check below, which inspects the connector class.
        self._post_init_kv_transfer_config()
        if (
            self.attention_config.hisparse_config is not None
            and hisparse_host_pool_gib(self.kv_transfer_config) is None
        ):
            raise ValueError(
                "HiSparse requires hisparse_config.auto_total_host_mem_gib, or a KV "
                "transfer config with HiSparseConnector and host_pool_gib; to "
                "combine it with another connector, nest both in MultiConnector "
                "instead of using --kv-offloading-size."
            )
        if (
            self.attention_config.hisparse_config is not None
            and self.cache_config.enable_prefix_caching
            and self.kv_transfer_config is not None
            and not self.kv_transfer_config.has_connector("OffloadingConnector")
            and not self.kv_transfer_config.has_connector("MooncakeStoreConnector")
        ):
            logger.warning(
                "HiSparse is running with prefix caching but nothing offloads "
                "its indexer cache. A prefix hit needs the indexer cache too, "
                "and it is evicted from the GPU long before the host pool "
                "fills. Add an OffloadingConnector, or set "
                "hisparse_config.auto_total_host_mem_gib instead of configuring "
                "HiSparseConnector in --kv-transfer-config."
            )
        if (
            self.speculative_config is not None
            and (
                self.speculative_config.prefill_context_kv_only
                or self.speculative_config.prefill_skip_draft_verification
            )
            and not (self.kv_transfer_config and self.kv_transfer_config.is_kv_producer)
        ):
            raise ValueError(
                "prefill_context_kv_only or prefill_skip_draft_verification "
                "is for a P/D prefill instance: it needs a kv_transfer_config "
                "that produces KV (kv_producer or kv_both)."
            )
        self._verify_aux_output_compatibility()

        # Hybrid KV cache manager (HMA) runtime rules:
        # - Explicit enable (--enable-hybrid-kv-cache-manager): error if runtime
        #   disables it
        # - No preference: auto-disable for unsupported features or connector configs
        # - Explicit disable (--disable-hybrid-kv-cache-manager): always respect it
        need_disable_hybrid_kv_cache_manager = False
        # logger should only print warning message for hybrid models. As we
        # can't know whether the model is hybrid or not now, so we don't log
        # warning message here and will log it later.
        if not current_platform.support_hybrid_kv_cache():
            # Hybrid KV cache manager is not supported on non-GPU platforms.
            need_disable_hybrid_kv_cache_manager = True
        if (
            self.model_config is not None
            and self.model_config.attention_chunk_size is not None
            and not envs.VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE
        ):
            logger.warning(
                "There is a latency regression when using chunked local"
                " attention with the hybrid KV cache manager. Disabling"
                " it, by default. To enable it, set the environment "
                "VLLM_ALLOW_CHUNKED_LOCAL_ATTN_WITH_HYBRID_KV_CACHE=1."
            )
            need_disable_hybrid_kv_cache_manager = True

        if self.scheduler_config.disable_hybrid_kv_cache_manager is None:
            # Auto-disable HMA only when the connector config does not support it.
            if self.kv_transfer_config is not None:
                from vllm.distributed.kv_transfer.kv_connector.factory import (
                    KVConnectorFactory,
                )

                if not KVConnectorFactory.supports_hma_config(self.kv_transfer_config):
                    need_disable_hybrid_kv_cache_manager = True
                    logger.warning(
                        "Turning off hybrid kv cache manager because "
                        "`--kv-transfer-config` selects a KV connector that "
                        "does not support it. Impact: hybrid SSM models "
                        "(e.g. Zamba2, NemotronH) require HMA and will fail at "
                        "startup without it; models with sliding window "
                        "attention will run with reduced performance. "
                        "To add HMA support to a KV connector, subclass "
                        "`SupportsHMA` defined in kv_connector/v1/base.py "
                        "(for MultiConnector, all child connectors must "
                        "support HMA)."
                    )
            self.scheduler_config.disable_hybrid_kv_cache_manager = (
                need_disable_hybrid_kv_cache_manager
            )
        elif (
            self.scheduler_config.disable_hybrid_kv_cache_manager is False
            and need_disable_hybrid_kv_cache_manager
        ):
            raise ValueError(
                "Hybrid KV cache manager was explicitly enabled but is not "
                "supported in this configuration. Consider omitting the "
                "--enable-hybrid-kv-cache-manager flag to let vLLM decide"
                " automatically."
            )

        if self.scheduler_config.disable_hybrid_kv_cache_manager is None:
            # Default to enable HMA if not explicitly disabled by user or logic above.
            self.scheduler_config.disable_hybrid_kv_cache_manager = False

        if (
            self.attention_config.hisparse_config is not None
            and self.scheduler_config.disable_hybrid_kv_cache_manager
        ):
            raise ValueError(
                "HiSparse requires the hybrid KV cache manager; remove "
                "--disable-hybrid-kv-cache-manager or use connectors that "
                "support HMA."
            )

        if self.compilation_config.debug_dump_path:
            self.compilation_config.debug_dump_path = (
                self.compilation_config.debug_dump_path.absolute().expanduser()
            )
        if envs.VLLM_DEBUG_DUMP_PATH is not None:
            env_path = Path(envs.VLLM_DEBUG_DUMP_PATH).absolute().expanduser()
            if self.compilation_config.debug_dump_path:
                logger.warning(
                    "Config-specified debug dump path is overridden"
                    " by VLLM_DEBUG_DUMP_PATH to %s",
                    env_path,
                )
            self.compilation_config.debug_dump_path = env_path

        self._verify_kv_transfer_compat()
        if self.use_cumem_cudagraph_pool:
            # NCCL graph registration pins the offloaded pool; workers inherit this.
            value = os.environ.setdefault("NCCL_GRAPH_REGISTER", "0")
            if value != "0":
                logger.warning(
                    "NCCL_GRAPH_REGISTER=%s pins the CUDA graph pool during sleep.",
                    value,
                )
        # Log the custom passes that are enabled
        self.compilation_config.pass_config.log_enabled_passes()
        self.num_hash_lookahead_tokens = self._resolve_num_hash_lookahead_tokens()
        # Must stay last, after every RuntimeDefault field has been resolved.
        assert_runtime_defaults_resolved(self)

    def _set_max_num_scheduled_tokens(self):
        """In most cases, the scheduler may schedule a batch with as many tokens as the
        worker is configured to handle.
        """
        if self.speculative_config is not None:
            max_num_batched_tokens = self.scheduler_config.max_num_batched_tokens
            if self.scheduler_config.max_num_scheduled_tokens is None:
                self.scheduler_config.max_num_scheduled_tokens = max_num_batched_tokens

            if self.scheduler_config.max_num_scheduled_tokens <= 0:
                raise ValueError(
                    "max_num_scheduled_tokens is set to"
                    f" {self.scheduler_config.max_num_scheduled_tokens} based on"
                    " the speculative decoding settings, which does not allow"
                    " any tokens to be scheduled. Increase max_num_batched_tokens"
                    " to accommodate the additional draft token slots, or decrease"
                    " num_speculative_tokens."
                )
            if self.scheduler_config.max_num_scheduled_tokens < 8192:
                logger.warning_once(
                    "max_num_scheduled_tokens is set to"
                    f" {self.scheduler_config.max_num_scheduled_tokens} based on"
                    " the speculative decoding settings. This may lead to suboptimal"
                    " performance. Consider increasing max_num_batched_tokens to"
                    " accommodate the additional draft token slots, or decrease"
                    " num_speculative_tokens.",
                )

            # num_lookahead_tokens is at least every method's per-request draft
            # slots, and covers the DFlash/DSpark draft pass's query rows.
            if max_num_batched_tokens <= self.num_lookahead_tokens:
                raise ValueError(
                    "VllmConfig does not have enough slots to schedule a token and"
                    " support the speculative decoding settings."
                    f" Got {max_num_batched_tokens=} and"
                    f" num_lookahead_tokens={self.num_lookahead_tokens}."
                )
            spec = self.speculative_config
            max_draft_seqs = spec.speculator_config.max_num_draft_seqs(
                max_num_batched_tokens
            )
            if max_draft_seqs is not None:
                max_num_active_seqs = (
                    self.scheduler_config.max_num_active_seqs
                    or self.scheduler_config.max_num_seqs
                )
                if max_draft_seqs < max_num_active_seqs:
                    logger.warning_once(
                        "The %s draft pass fits at most %d requests within "
                        "max_num_batched_tokens=%d. Overriding max_num_active_seqs "
                        "from %d to %d.",
                        spec.method,
                        max_draft_seqs,
                        max_num_batched_tokens,
                        max_num_active_seqs,
                        max_draft_seqs,
                    )
                    self.scheduler_config.max_num_active_seqs = max_draft_seqs

    def _set_cudagraph_sizes(self):
        """VLLM defines the default candidate list of batch sizes for CUDA graph
        capture as:

        ```python
        default_max_graph_size = platform_defaults.legacy_max_tokens
        decode_query_len = self.uniform_decode_query_len
        max_graph_size = min(
            max_num_seqs * decode_query_len * 2, default_max_graph_size
        )
        # 1, 2, 4, then multiples of 8 up to 256 and then multiples of 16
        # up to max_graph_size
        cudagraph_capture_sizes = [1, 2, 4] + list(range(8, 256, 8)) + list(
            range(256, max_graph_size + 1, 16))

        `max_num_batched_tokens` is also appended to the list if it fits
        within `max_cudagraph_capture_size`, so the max batch size is captured
        even when off-stride. Uniform decode sizes are appended when they fit
        within the platform's default capture ceiling, since they need not land
        on an 8- or 16-token stride.

        In the end, `vllm_config.compilation_config.cudagraph_capture_sizes`
        will be the final sizes to capture cudagraph (in ascending order).

        These sizes are used to capture and reuse CUDA graphs for
        performance-critical paths (e.g., decoding). Capturing enables
        significantly faster kernel dispatch by avoiding Python overhead. The
        list is then filtered based on `max_num_batched_tokens` (e.g., 8192 on
        most GPUs), which controls the total allowed number of tokens in a
        batch. Since each sequence may have a variable number of tokens, the
        maximum usable batch size will depend on actual sequence lengths.

        Example:
            With `max_num_batched_tokens = 8192`, and typical sequences
            averaging ~32 tokens, most practical batch sizes fall below 256.
            However, the system will still allow capture sizes up to the
            platform default if shape and memory permit.

        Note:
            If users explicitly specify cudagraph capture sizes in the
            compilation config, those will override this default logic.
            At runtime:

            - If batch size <= one of the `cudagraph_capture_sizes`, the closest
            padded CUDA graph will be used.
            - If batch size > largest `cudagraph_capture_sizes`, cudagraph will
            not be used.

        """
        if (
            self.model_config is not None
            and not self.model_config.enforce_eager
            and self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        ):
            # determine the initial max_cudagraph_capture_size
            max_cudagraph_capture_size = (
                self.compilation_config.max_cudagraph_capture_size
            )
            legacy_sizes = (
                max_cudagraph_capture_size is not None
                or self.compilation_config.cudagraph_capture_sizes is not None
            )
            try:
                target_query_lens = self.get_decode_cudagraph_query_lens(
                    self.uniform_decode_query_len
                )
            except ValueError:
                # Validation lives elsewhere; an invalid dynamic speculative
                # decoding schedule keeps the single static width.
                target_query_lens = {
                    self.uniform_decode_query_len: self.scheduler_config.max_num_seqs
                }
            # Decode sizes to cover, in tokens. Populated only when the default
            # is computed here, so an explicit capture range is left exactly as
            # configured.
            uniform_decode_sizes: list[int] = []
            if max_cudagraph_capture_size is None:
                defaults = current_platform.get_cudagraph_capture_defaults(self)
                default_max_graph_size = defaults.legacy_max_tokens
                decode_query_len = self.uniform_decode_query_len
                max_num_seqs = self.scheduler_config.max_num_seqs
                max_cudagraph_capture_size = min(
                    max_num_seqs * decode_query_len * 2, default_max_graph_size
                )
                if decode_query_len > 1:
                    # A uniform decode batch is decode_query_len tokens per
                    # request, so the widest one is far outside this ceiling.
                    # Coverage comes from appending the decode sizes rather than
                    # extending the token-strided grid. Extending that grid to
                    # the widest decode size produces 581 sizes at
                    # max_num_seqs=512 and 16 draft tokens, versus 100 with the
                    # request-count grid.
                    #
                    # The grid would not buy decode coverage anyway. Dispatch
                    # requires an exact multiple of decode_query_len, so a
                    # token-strided entry is only usable when it happens to be
                    # one; at query length 17 a captured 560 rounds to 561 and
                    # is rejected. Scaling a request-count grid keeps every
                    # entry usable and the count comparable to the non-
                    # speculative case.
                    def request_counts(max_reqs: int) -> list[int]:
                        # At most the platform default number of requests,
                        # mirroring the one-token-per-request decode ceiling.
                        max_reqs = min(max_reqs, default_max_graph_size)
                        counts = [n for n in (1, 2, 4) if n <= max_reqs]
                        counts += list(range(8, min(max_reqs + 1, 256), 8))
                        counts += list(range(256, max_reqs + 1, 16))
                        return sorted(set(counts + [max_reqs]))

                    # Dynamic speculative decoding picks the draft width from
                    # the batch size, so a decode step is only uniform within a
                    # tier, and each tier needs its own sizes up to the widest
                    # batch running at it.
                    decode_tiers = list(target_query_lens.items())

                    uniform_decode_sizes = sorted(
                        {
                            n * query_len
                            for query_len, tier_max_reqs in decode_tiers
                            for n in request_counts(tier_max_reqs)
                            if n * query_len <= max_cudagraph_capture_size
                        }
                    )
                elif max_num_seqs <= max_cudagraph_capture_size:
                    uniform_decode_sizes = [max_num_seqs]
            max_num_tokens = self.scheduler_config.max_num_batched_tokens
            max_cudagraph_capture_size = min(max_num_tokens, max_cudagraph_capture_size)

            assert max_cudagraph_capture_size >= 1, (
                "Maximum cudagraph size should be greater than or equal to 1 "
                "when using cuda graph."
            )

            # determine the cudagraph_capture_sizes
            if self.compilation_config.cudagraph_capture_sizes is not None:
                assert len(self.compilation_config.cudagraph_capture_sizes) > 0, (
                    "cudagraph_capture_sizes should contain at least one element "
                    "when using cuda graph."
                )
                # de-duplicate the sizes provided by the config
                dedup_sizes = list(set(self.compilation_config.cudagraph_capture_sizes))
                cudagraph_capture_sizes = [
                    i for i in dedup_sizes if i <= max_num_tokens
                ]
                # sort to make sure the sizes are in ascending order
                cudagraph_capture_sizes.sort()
            else:
                if self.performance_mode == "interactivity":
                    # Fine-grained CUDA graphs at small batch sizes
                    # for minimal padding overhead
                    interactivity_max = min(max_cudagraph_capture_size, 32)
                    cudagraph_capture_sizes = list(range(1, interactivity_max + 1))
                else:
                    cudagraph_capture_sizes = [
                        i for i in [1, 2, 4] if i <= max_cudagraph_capture_size
                    ]
                if max_cudagraph_capture_size >= 8:
                    # Step size 8 for small batch sizes, up to 256(not included)
                    cudagraph_capture_sizes += list(
                        range(8, min(max_cudagraph_capture_size + 1, 256), 8)
                    )
                if max_cudagraph_capture_size >= 256:
                    # Step size 16 for larger batch sizes
                    cudagraph_capture_sizes += list(
                        range(256, max_cudagraph_capture_size + 1, 16)
                    )
                # ensure max_num_tokens is captured if within max capture size
                if (
                    max_num_tokens <= max_cudagraph_capture_size
                    and max_num_tokens not in cudagraph_capture_sizes
                ):
                    cudagraph_capture_sizes.append(max_num_tokens)
                # Preserve the platform's default capture ceiling. Larger
                # uniform decode batches fall back to eager execution unless
                # users explicitly configure wider capture sizes.
                cudagraph_capture_sizes += [
                    size for size in uniform_decode_sizes if size <= max_num_tokens
                ]
                # de-duplicate and sort the sizes
                cudagraph_capture_sizes = sorted(set(cudagraph_capture_sizes))

            # user-specific compilation_config.max_cudagraph_capture_size get
            # truncated to valid_max_size when they are inconsistent.
            valid_max_size = (
                cudagraph_capture_sizes[-1] if cudagraph_capture_sizes else 0
            )
            if (
                self.compilation_config.max_cudagraph_capture_size is not None
                and self.compilation_config.max_cudagraph_capture_size != valid_max_size
            ):
                # raise error only when both two flags are user-specified
                # and they are inconsistent with each other
                if self.compilation_config.cudagraph_capture_sizes is not None:
                    raise ValueError(
                        "customized max_cudagraph_capture_size"
                        f"(={self.compilation_config.max_cudagraph_capture_size}) "
                        "should be consistent with the max value of "
                        f"cudagraph_capture_sizes(={valid_max_size})"
                    )

                logger.warning(
                    "Truncating max_cudagraph_capture_size to %d",
                    valid_max_size,
                )
            # always set the final max_cudagraph_capture_size
            self.compilation_config.max_cudagraph_capture_size = valid_max_size

            if self.compilation_config.cudagraph_capture_sizes is not None and len(
                cudagraph_capture_sizes
            ) < len(self.compilation_config.cudagraph_capture_sizes):
                # If users have specified capture sizes, we only need to
                # compare the lens before and after modification since the modified
                # list is only the subset of the original list.
                logger.warning(
                    (
                        "cudagraph_capture_sizes specified in compilation_config"
                        " %s is overridden by config %s"
                    ),
                    self.compilation_config.cudagraph_capture_sizes,
                    cudagraph_capture_sizes,
                )
            # always write back the final sizes
            self.compilation_config.cudagraph_capture_sizes = cudagraph_capture_sizes
            self._split_cudagraph_capture_sizes(legacy_sizes, target_query_lens)

        else:
            # no cudagraph in use
            self.compilation_config.max_cudagraph_capture_size = 0
            self.compilation_config.cudagraph_capture_sizes = []

        # complete the remaining process.
        self.compilation_config.post_init_cudagraph_sizes()

    def _split_cudagraph_capture_sizes(
        self, legacy_sizes: bool, target_query_lens: dict[int, int]
    ) -> None:
        """Resolve the prefill (token) and decode (request) CUDA graph capture
        sizes, each from its own sizes, cap or default and never from the
        other's, and record every graph's token count in
        `cudagraph_capture_sizes` and `max_cudagraph_capture_size`.

        Args:
            legacy_sizes: The deprecated `cudagraph_capture_sizes` or
                `max_cudagraph_capture_size` was set before resolution.
            target_query_lens: The target model's decode query lengths, each
                mapped to the most requests its batches have.

        """
        compilation_config = self.compilation_config
        prefill_sizes = compilation_config.prefill_cudagraph_capture_token_sizes
        max_prefill_tokens = compilation_config.max_prefill_cudagraph_capture_tokens
        decode_sizes = compilation_config.decode_cudagraph_capture_request_sizes
        max_decode_requests = compilation_config.max_decode_cudagraph_capture_requests
        if compilation_config.has_explicit_decode_request_cap is None:
            compilation_config.has_explicit_decode_request_cap = (
                decode_sizes is not None or max_decode_requests is not None
            )
        uses_split_sizes = any(
            x is not None
            for x in (
                prefill_sizes,
                max_prefill_tokens,
                decode_sizes,
                max_decode_requests,
            )
        )
        if legacy_sizes and not uses_split_sizes:
            logger.warning_once(
                "cudagraph_capture_sizes and max_cudagraph_capture_size are "
                "deprecated. Set the token counts of prefill "
                "CUDA graphs with prefill_cudagraph_capture_token_sizes or "
                "max_prefill_cudagraph_capture_tokens, and the request counts of "
                "decode CUDA graphs with decode_cudagraph_capture_request_sizes or "
                "max_decode_cudagraph_capture_requests."
            )
        shared_sizes = compilation_config.cudagraph_capture_sizes
        shared_max = compilation_config.max_cudagraph_capture_size
        max_num_seqs = self.scheduler_config.max_num_seqs
        max_num_tokens = self.scheduler_config.max_num_batched_tokens
        defaults = (
            CUDAGraphCaptureDefaults()
            if legacy_sizes
            else current_platform.get_cudagraph_capture_defaults(self)
        )
        if compilation_config.max_decode_cudagraph_capture_tokens is None:
            compilation_config.max_decode_cudagraph_capture_tokens = (
                defaults.max_decode_tokens
            )
        # Freeze the effective decode token budget BEFORE unioning with
        # `prefill_sizes`, so an independent prefill-only override (e.g.
        # `prefill_cudagraph_capture_token_sizes=[1024]` over a 512 default)
        # cannot inflate varlen/drafter decode budgets on subsequent config
        # re-resolutions (e.g. `replace(vllm_config, ...)` during draft load),
        # and an explicit legacy ceiling still bounds `max_decode_tokens`.
        if compilation_config.resolved_decode_cudagraph_token_limit is None:
            user_decode_tok_cap = compilation_config.max_decode_cudagraph_capture_tokens
            if legacy_sizes and not uses_split_sizes:
                eff_decode_cap = (
                    min(shared_max, user_decode_tok_cap)
                    if user_decode_tok_cap is not None
                    else shared_max
                )
            elif user_decode_tok_cap is not None:
                eff_decode_cap = user_decode_tok_cap
            elif not compilation_config.has_explicit_decode_request_cap:
                eff_decode_cap = shared_max
            else:
                eff_decode_cap = None
            if eff_decode_cap is not None:
                compilation_config.resolved_decode_cudagraph_token_limit = min(
                    int(eff_decode_cap), int(max_num_tokens)
                )

        def explicit(
            sizes: list[int], limit: int, cap: int | None, name: str, cap_name: str
        ):
            kept = sorted({s for s in sizes if 1 <= s <= limit})
            if len(kept) < len(set(sizes)):
                logger.warning(
                    "Dropping %s from %s: outside [1, %d].",
                    sorted(set(sizes) - set(kept)),
                    name,
                    limit,
                )
            if cap is not None and kept and kept[-1] > cap:
                raise ValueError(f"{name} holds {kept[-1]}, above {cap_name}={cap}.")
            return kept

        if prefill_sizes is not None:
            prefill_sizes = explicit(
                prefill_sizes,
                max_num_tokens,
                max_prefill_tokens,
                "prefill_cudagraph_capture_token_sizes",
                "max_prefill_cudagraph_capture_tokens",
            )
        elif max_prefill_tokens is not None or defaults.max_prefill_tokens is not None:
            if max_prefill_tokens is None:
                max_prefill_tokens = defaults.max_prefill_tokens
            assert max_prefill_tokens is not None
            prefill_limit = min(max_prefill_tokens, max_num_tokens)
            prefill_sizes = validate_cudagraph_capture_grid(
                current_platform.get_prefill_cudagraph_capture_grid(
                    prefill_limit, self.performance_mode == "interactivity"
                ),
                prefill_limit,
            )
        else:
            prefill_sizes = list(shared_sizes)

        if decode_sizes is not None:
            decode_sizes = explicit(
                decode_sizes,
                max_num_seqs,
                max_decode_requests,
                "decode_cudagraph_capture_request_sizes",
                "max_decode_cudagraph_capture_requests",
            )
        elif (
            max_decode_requests is not None or defaults.max_decode_requests is not None
        ):
            if max_decode_requests is None:
                max_decode_requests = defaults.max_decode_requests
            assert max_decode_requests is not None
            decode_limit = min(max_decode_requests, max_num_seqs)
            decode_sizes = validate_cudagraph_capture_grid(
                current_platform.get_decode_cudagraph_capture_grid(decode_limit),
                decode_limit,
            )
        else:
            # The request counts each target query length rounds the shared sizes
            # up to within the shared bound.
            decode_sizes = sorted(
                {
                    min(cdiv(s, q), max_num_seqs)
                    for s in shared_sizes
                    for q in target_query_lens
                    if cdiv(s, q) * q <= shared_max
                }
            )
        compilation_config.prefill_cudagraph_capture_token_sizes = prefill_sizes
        compilation_config.max_prefill_cudagraph_capture_tokens = max(
            prefill_sizes, default=0
        )
        compilation_config.decode_cudagraph_capture_request_sizes = decode_sizes
        compilation_config.max_decode_cudagraph_capture_requests = max(
            decode_sizes, default=0
        )

        decode_max_tokens = min(
            max_num_tokens,
            compilation_config.max_decode_cudagraph_capture_tokens or max_num_tokens,
        )
        token_sizes: set[int] = set()
        token_sizes.update(
            n * q
            for n, q in decode_cudagraph_capture_shapes(
                decode_sizes, target_query_lens, decode_max_tokens
            )
        )
        token_sizes.update(
            n
            for n, _ in decode_cudagraph_capture_shapes(
                self.get_draft_decode_cudagraph_request_sizes(),
                {1: max_num_seqs},
                decode_max_tokens,
            )
        )
        speculative_config = self.speculative_config
        if speculative_config is not None and (
            speculative_config.enable_adaptive_verification
        ):
            token_sizes.update(
                self.get_varlen_decode_cudagraph_token_sizes(
                    self.uniform_decode_query_len
                )
            )
        decode_token_sizes = set(token_sizes)
        token_sizes.update(prefill_sizes)
        # FULL_DECODE_ONLY captures no prefill graph, so prefill sizes would only
        # inflate the recorded max; the deprecated sizes alone keep main's.
        if not (legacy_sizes and not uses_split_sizes) and (
            compilation_config.cudagraph_mode.mixed_mode() == CUDAGraphMode.NONE
        ):
            token_sizes = set(decode_token_sizes)
        if legacy_sizes and uses_split_sizes:
            # Resolving a resolved config again keeps the sizes it recorded, also
            # when a worker has since dropped the mode to FULL_DECODE_ONLY.
            if shared_sizes not in (
                sorted(decode_token_sizes | set(prefill_sizes)),
                sorted(decode_token_sizes),
            ):
                raise ValueError(
                    "The deprecated cudagraph_capture_sizes and "
                    "max_cudagraph_capture_size cannot be combined with the "
                    "prefill and decode CUDA graph capture sizes; set only the "
                    "latter."
                )
            token_sizes = set(shared_sizes)
        compilation_config.cudagraph_capture_sizes = sorted(token_sizes)
        compilation_config.max_cudagraph_capture_size = max(token_sizes, default=0)
        if not token_sizes:
            logger.info_once(
                "No CUDA graph capture sizes are left; setting cudagraph_mode to NONE."
            )
            compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    def _set_compile_ranges(self):
        """Set the compile ranges for the compilation config."""
        compilation_config = self.compilation_config
        computed_compile_ranges_endpoints = []

        # The upper bound of the compile ranges is the max_num_batched_tokens.
        compile_range_end = self.scheduler_config.max_num_batched_tokens
        if compile_range_end is not None and self.speculative_config is not None:
            speculator = self.speculative_config.speculator_config
            compile_range_end = speculator.max_num_target_forward_tokens(
                compile_range_end, self.scheduler_config.max_num_seqs
            )
        if compile_range_end is not None:
            computed_compile_ranges_endpoints.append(compile_range_end)

        # Add the compile ranges for flashinfer/aiter.
        if compilation_config.pass_config.fuse_allreduce_rms:
            tp_size = self.parallel_config.tensor_parallel_size
            from vllm._aiter_ops import rocm_aiter_ops

            max_size: int | None = None
            if rocm_aiter_ops.is_custom_all_reduce_enabled():
                from vllm.distributed.device_communicators.aiter_custom_all_reduce import (  # noqa: E501
                    AiterCustomAllreduce,
                )

                max_size = AiterCustomAllreduce.effective_max_size()
            else:
                max_size = compilation_config.pass_config.flashinfer_max_size(tp_size)
            if max_size is not None and self.model_config is not None:
                assert isinstance(self.model_config.dtype, torch.dtype)
                max_token_num = max_size // (
                    self.model_config.get_hidden_size()
                    * self.model_config.dtype.itemsize
                )
                if compile_range_end is not None and max_token_num < compile_range_end:
                    computed_compile_ranges_endpoints.append(max_token_num)
                else:
                    logger.debug(
                        "Max num batched tokens below allreduce-rms fusion threshold, "
                        "allreduce-rms fusion will be enabled for all num_tokens."
                    )

        if compilation_config.pass_config.fuse_rope_kvcache:
            max_token_num = (
                compilation_config.pass_config.rope_kvcache_fusion_max_token_num
            )
            if max_token_num is not None:
                if compile_range_end is not None and max_token_num < compile_range_end:
                    computed_compile_ranges_endpoints.append(max_token_num)
                else:
                    logger.debug(
                        "Max num batched tokens below rope+kvcache fusion threshold, "
                        "rope+kvcache fusion enabled for num_tokens <= %d.",
                        compile_range_end,
                    )

        if compilation_config.pass_config.fuse_qk_norm_rope_kvcache:
            max_token_num = (
                compilation_config.pass_config.rope_kvcache_fusion_max_token_num
            )
            if max_token_num is not None:
                if compile_range_end is not None and max_token_num < compile_range_end:
                    computed_compile_ranges_endpoints.append(max_token_num)
                else:
                    logger.debug(
                        "Max num batched tokens below qk_norm+rope+kvcache "
                        "fusion threshold, fusion enabled for "
                        "num_tokens <= %d.",
                        compile_range_end,
                    )

        if compilation_config.compile_ranges_endpoints is not None:
            for x in compilation_config.compile_ranges_endpoints:
                assert isinstance(x, int)
                assert x > 0, f"Invalid compile range endpoint: {x}"
                if compile_range_end is not None and x < compile_range_end and x > 1:
                    computed_compile_ranges_endpoints.append(x)
        compilation_config.compile_ranges_endpoints = sorted(
            set(computed_compile_ranges_endpoints)
        )

    def try_verify_and_update_config(self):
        if self.model_config is None:
            return

        # Avoid running try_verify_and_update_config multiple times
        if getattr(self.model_config, "config_updated", False):
            return
        self.model_config.config_updated = True

        architecture = self.model_config.architecture
        if architecture is None:
            return

        from vllm.model_executor.models import ModelRegistry
        from vllm.model_executor.models.config import (
            MODELS_CONFIG_MAP,
            HybridAttentionMambaModelConfig,
        )

        cls = MODELS_CONFIG_MAP.get(architecture, None)
        if cls is None:
            # `architecture` may be an HF base-model name (e.g. "Mamba2Model"
            # when `architectures` is omitted); normalize to the resolved arch
            # so per-arch config hooks are not skipped.
            architecture = ModelRegistry._normalize_arch(
                architecture, self.model_config
            )
            cls = MODELS_CONFIG_MAP.get(architecture, None)
        if cls is not None:
            cls.verify_and_update_config(self)

        if self.model_config.is_hybrid:
            HybridAttentionMambaModelConfig.verify_and_update_config(self)

        if self.model_config.convert_type == "classify":
            # Maybe convert ForCausalLM into ForSequenceClassification model.
            from vllm.model_executor.models.adapters import SequenceClassificationConfig

            SequenceClassificationConfig.verify_and_update_config(self)

        if hasattr(self.model_config, "model_weights") and is_runai_obj_uri(
            self.model_config.model_weights
        ):
            if self.load_config.load_format == "auto":
                logger.info(
                    "Detected Run:ai model config. "
                    "Overriding `load_format` to 'runai_streamer'"
                )
                self.load_config.load_format = "runai_streamer"
            elif self.load_config.load_format not in (
                "modelexpress",
                "runai_streamer",
                "runai_streamer_sharded",
            ):
                raise ValueError(
                    f"To load a model from object storage (S3/GCS/Azure), "
                    f"'load_format' must be 'modelexpress', 'runai_streamer' or "
                    f"'runai_streamer_sharded', "
                    f"but got '{self.load_config.load_format}'. "
                    f"Model: {self.model_config.model}"
                )

    def compile_debug_dump_path(self) -> Path | None:
        """Returns a rank-aware path for dumping
        torch.compile debug information.
        """
        if self.compilation_config.debug_dump_path is None:
            return None
        tp_rank = self.parallel_config.rank
        dp_rank = self.parallel_config.data_parallel_index
        append_path = f"rank_{tp_rank}_dp_{dp_rank}"
        path = self.compilation_config.debug_dump_path / append_path
        return path

    def __str__(self):
        return (
            f"model={self.model_config.model!r}, "
            f"speculative_config={self.speculative_config!r}, "
            f"tokenizer={self.model_config.tokenizer!r}, "
            f"skip_tokenizer_init={self.model_config.skip_tokenizer_init}, "
            f"tokenizer_mode={self.model_config.tokenizer_mode}, "
            f"revision={self.model_config.revision}, "
            f"tokenizer_revision={self.model_config.tokenizer_revision}, "
            f"trust_remote_code={self.model_config.trust_remote_code}, "
            f"dtype={self.model_config.dtype}, "
            f"max_seq_len={self.model_config.max_model_len}, "
            f"download_dir={self.load_config.download_dir!r}, "
            f"load_format={self.load_config.load_format}, "
            f"tensor_parallel_size={self.parallel_config.tensor_parallel_size}, "  # noqa
            f"pipeline_parallel_size={self.parallel_config.pipeline_parallel_size}, "  # noqa
            f"data_parallel_size={self.parallel_config.data_parallel_size}, "  # noqa
            f"decode_context_parallel_size={self.parallel_config.decode_context_parallel_size}, "  # noqa
            f"dcp_comm_backend={self.parallel_config.dcp_comm_backend}, "  # noqa
            f"disable_custom_all_reduce={self.parallel_config.disable_custom_all_reduce}, "  # noqa
            f"quantization={self.model_config.quantization}, "
            f"quantization_config={self.model_config.quantization_config}, "  # noqa
            f"enforce_eager={self.model_config.enforce_eager}, "
            f"aux_output_config={self.aux_output_config!r}, "
            f"kv_cache_dtype={self.cache_config.cache_dtype}, "
            f"device_config={self.device_config.device}, "
            f"structured_outputs_config={self.structured_outputs_config!r}, "
            f"observability_config={self.observability_config!r}, "
            f"seed={self.model_config.seed}, "
            f"served_model_name={self.model_config.served_model_name}, "
            f"enable_prefix_caching={self.cache_config.enable_prefix_caching}, "
            f"enable_chunked_prefill={self.scheduler_config.enable_chunked_prefill}, "  # noqa
            f"pooler_config={self.model_config.pooler_config!r}, "
            f"compilation_config={self.compilation_config!r}, "
            f"kernel_config={self.kernel_config!r}"
        )

    def _resolve_mm_embedding_inputs(self) -> None:
        """Accept embedding inputs, tensor optional, on disaggregated consumers.

        An EC consumer loads embeddings from its connector. A KV consumer
        receives the prompt KV produced from those embeddings, so it does not
        need the tensors either. On every other deployment a missing tensor is
        a client error and must keep failing fast in the frontend.
        """
        model_config = self.model_config
        if model_config is None:
            return
        mm_config = model_config.multimodal_config
        if mm_config is None:
            return

        ec_config = self.ec_transfer_config
        kv_config = self.kv_transfer_config
        is_ec_consumer = ec_config is not None and ec_config.is_ec_consumer
        is_kv_consumer = kv_config is not None and kv_config.is_kv_consumer
        # Derived, so overwrite unconditionally rather than honouring a value
        # that was set by hand.
        # A language-model-only KV consumer (text-only P/D) stays text-only
        # unless the user opts in with --enable-mm-embeds.
        mm_config.allow_missing_mm_embeddings = is_ec_consumer or (
            is_kv_consumer
            and (not mm_config.language_model_only or mm_config.enable_mm_embeds)
        )
        if not mm_config.allow_missing_mm_embeddings:
            return

        if not mm_config.enable_mm_embeds:
            # Allowing missing tensors still requires enabling embedding inputs
            # for the frontend to accept metadata-only requests.
            mm_config.enable_mm_embeds = True
            logger.info_once(
                "EC/KV consumer: accepting pre-computed-embedding inputs, "
                "which this role is sent by definition."
            )
        logger.info_once(
            "EC/KV consumer: pre-computed-embedding inputs may "
            "omit the embedding tensor."
        )

    def _resolve_specialized_decode_switch(self) -> None:
        """`kernel_config.monokernel` and
        `additional_config={"decode_backend": "latency_specialized"}` are one
        switch: setting either sets both, whichever one a model reads."""
        extra = self.additional_config
        if not isinstance(extra, dict):
            return
        backend = extra.get("decode_backend")
        if backend == "latency_specialized":
            self.kernel_config.monokernel = True
        elif self.kernel_config.monokernel:
            if backend is not None:
                raise ValueError(
                    "--monokernel conflicts with additional_config "
                    f"decode_backend={backend!r}; it means "
                    "decode_backend=latency_specialized."
                )
            self.additional_config = {**extra, "decode_backend": "latency_specialized"}

    def _resolve_mm_encoder_only(self) -> None:
        """Enable encoder-only mode for a dedicated EC producer."""
        ec_config = self.ec_transfer_config
        if ec_config is None or not ec_config.is_encode_only:
            return

        model_config = self.model_config
        mm_config = model_config.multimodal_config if model_config is not None else None
        if mm_config is None:
            raise ValueError(
                "An EC producer-only instance requires a multimodal model."
            )
        mm_config.mm_encoder_only = True

    def _resolve_mm_processor_device(self) -> None:
        """Settle `--mm-processor-device=auto` now that the EC role is known.

        "auto" means "the accelerator, but only where the processor has it to
        itself and its output can be handed over without a copy back to host":
        an encode-only instance whose tensor transport carries device tensors.
        Every other deployment keeps the processor on CPU.

        An explicit device -- from `--mm-processor-device` or straight from
        `mm_processor_kwargs` -- is already folded in by `MultiModalConfig`, so
        it is left alone here and validated by `_validate_mm_processor_device`.
        """
        model_config = self.model_config
        if model_config is None:
            return
        mm_config = model_config.multimodal_config
        if mm_config is None:
            return
        if mm_config.get_mm_processor_device_type() is not None:
            return

        device_type = current_platform.device_type
        if device_type in ("", "cpu"):
            return

        ec_config = self.ec_transfer_config
        # An EC producer that is not also a consumer runs no forward pass and
        # allocates no KV cache, so frontend accelerator work has the device to
        # itself.
        if ec_config is None or not ec_config.is_encode_only:
            return

        if mm_config.mm_tensor_ipc != "torch_shm":
            # Any other transport serializes host bytes, so the output would be
            # copied back, and that copy costs more than running the transform
            # on device saves.
            logger.info_once(
                "EPD encoder instance: keeping the multi-modal processor on CPU "
                "because mm_tensor_ipc=%s cannot carry device tensors. Add "
                "--mm-tensor-ipc=torch_shm to run it on the accelerator.",
                mm_config.mm_tensor_ipc,
            )
            return

        mm_config.mm_processor_kwargs = {
            **(mm_config.mm_processor_kwargs or {}),
            "device": device_type,
        }
        logger.info_once(
            "EPD encoder instance: running the multi-modal processor on %s. "
            "Override with --mm-processor-device=cpu.",
            device_type,
        )

    def _resolve_mm_video_decode_device(self) -> None:
        """Default video decoding to torchcodec GPU backend for EPD encoder-only
        instance if the mm processor runs on CUDA.

        The processor consumes the decoded frames on-device in that case, so
        keeping the frames on the GPU skips the host round-trip through the
        CPU media path. An explicit codec/backend choice in
        `--media-io-kwargs` is left alone, and the default is skipped where
        torchcodec (or its FFmpeg runtime) is unavailable.
        """
        if self.model_config is None or self.model_config.multimodal_config is None:
            return
        mm_config = self.model_config.multimodal_config

        ec_config = self.ec_transfer_config
        # An EC producer that is not also a consumer runs no forward pass and
        # allocates no KV cache, so frontend accelerator work has the device to
        # itself.
        if ec_config is None or not ec_config.is_encode_only:
            return

        device_type = current_platform.device_type
        if (
            device_type != "cuda"
            or mm_config.get_mm_processor_device_type() != device_type
        ):
            return

        # User set video backend or device explicitly
        video_kwargs = mm_config.media_io_kwargs.setdefault("video", {})
        if "backend" in video_kwargs or "device" in video_kwargs:
            return

        from vllm.utils.import_utils import check_torchcodec_available

        try:
            check_torchcodec_available()
        except (ImportError, RuntimeError):
            # torchcodec is not installed, or is installed without a usable
            # FFmpeg runtime (it raises rather than returning False).
            logger.info_once(
                "EPD encoder instance: keeping CPU video decoding because "
                "torchcodec is not available (needs a CUDA build with FFmpeg)."
            )
            return

        video_kwargs["backend"] = "torchcodec"
        video_kwargs["device"] = device_type
        logger.info_once(
            "EPD encoder instance: decoding video with NVDEC (torchcodec device=%s).",
            device_type,
        )

    def _validate_mm_processor_device(self) -> None:
        """Hand the EC config to `MultiModalConfig`, which owns the rule."""
        model_config = self.model_config
        if model_config is None:
            return
        mm_config = model_config.multimodal_config
        if mm_config is None:
            return

        mm_config.validate_mm_processor_device(self.ec_transfer_config)

    def _limit_max_model_len_to_draft(self) -> None:
        """Lower max_model_len to the draft model's when the model runner
        can't serve longer sequences.
        """
        spec_config = self.speculative_config
        if spec_config is None or self.model_config is None:
            return
        draft_max_model_len = spec_config.speculator_config.max_model_len
        target_max_model_len = self.model_config.max_model_len
        if draft_max_model_len is None or draft_max_model_len >= target_max_model_len:
            return
        logger.warning(
            "The draft model's max_model_len (%d) is smaller than the target "
            "model's (%d) and the model runner can't skip speculation for "
            "longer sequences; reducing max_model_len to %d.",
            draft_max_model_len,
            target_max_model_len,
            draft_max_model_len,
        )
        self.model_config.max_model_len = draft_max_model_len

    def _get_model_runner_unsupported_features(self) -> list[str]:
        """Collect features the GPU model runner does not support."""
        unsupported: list[str] = []

        # The runner does not broadcast PP outputs to keep torchrun ranks in sync.
        if (
            self.parallel_config.distributed_executor_backend == "external_launcher"
            and self.parallel_config.pipeline_parallel_size > 1
        ):
            unsupported.append("pipeline parallelism with external_launcher")

        if self.parallel_config.use_ubatching:
            unsupported.extend(self._get_dbo_unsupported_features())

        return unsupported

    def _get_standalone_cpu_model_runner_unsupported_features(self) -> list[str]:
        """Collect features not supported by the standalone CPU model runner."""
        unsupported: list[str] = []

        if self.is_mm_encoder_only:
            unsupported.append("multimodal encoder-only instances")

        if self.speculative_config is not None:
            unsupported.append("speculative decoding")

        if self.model_config is not None:
            if self.model_config.enable_prompt_embeds:
                unsupported.append("prompt embeddings")
            if self.model_config.is_diffusion:
                unsupported.append("diffusion models")
            if self.model_config.logits_processors:
                unsupported.append("custom logits processors")

        if self.parallel_config.decode_context_parallel_size > 1:
            unsupported.append("decode context parallelism")

        if self.parallel_config.prefill_context_parallel_size > 1:
            unsupported.append("prefill context parallelism")

        if self.parallel_config.enable_batch_sharded_sampling:
            unsupported.append("batch-sharded sampling")

        if self.parallel_config.use_ubatching:
            unsupported.append("microbatching")

        if self.parallel_config.enable_eplb:
            unsupported.append("expert parallel load balancing")

        if self.aux_output_config.enabled:
            unsupported.append("auxiliary outputs")

        if self.lora_config and self.lora_config.enable_tower_connector_lora:
            unsupported.append("multimodal tower and connector LoRA")

        return unsupported

    def _resolve_extensible_kv_cache(self) -> None:
        """Settle `enable_extensible_kv_cache`: on where supported if unset, an
        error if explicitly requested where unsupported.

        Runs once per model: configs derived for sub-models (`with_hf_config`)
        may pick a different runner, and must not revisit the decision.
        """
        from vllm.platforms import current_platform
        from vllm.utils.vmm_driver import imex_channel_available

        cache_config = self.cache_config
        if cache_config._extensible_kv_cache_resolved:
            return
        cache_config._extensible_kv_cache_resolved = True
        requested = cache_config.enable_extensible_kv_cache
        kv_cache_access = (
            KVCacheAccess.IN_PROCESS
            if self.kv_transfer_config is None
            else self.kv_transfer_config.kv_cache_access()
        )
        unsupported = None
        if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
            unsupported = "it is only supported on CUDA, ROCm and XPU"
        elif cache_config.kv_cache_memory_bytes is not None:
            unsupported = (
                "it sizes the KV cache from measured memory, which "
                "kv_cache_memory_bytes overrides"
            )
        elif cache_config.num_gpu_blocks_override is not None:
            unsupported = (
                "it sizes the KV cache from measured memory, which "
                "num_gpu_blocks_override overrides"
            )
        elif cache_config.kv_cache_host_pinned:
            unsupported = (
                "kv_cache_host_pinned backs its KV cache with registered host memory"
            )
        elif self.parallel_config.enable_elastic_ep:
            unsupported = (
                "elastic EP scale-up skips warmup and reuses the profiled KV "
                "cache size, so no measurement would size the cache"
            )
        elif KVCacheAccess.LEGACY_IPC in kv_cache_access:
            unsupported = (
                "a KV connector (e.g. LMCacheMPConnector) shares the KV cache "
                "through legacy CUDA IPC, which cannot export driver-mapped memory"
            )
        elif (
            self.kv_transfer_config is not None
            and self.kv_transfer_config.uses_custom_mem_pool()
        ):
            unsupported = (
                "custom_mem_pool allocates the KV cache from a connector's "
                "memory pool, which a driver-mapped cache cannot use"
            )
        elif (
            current_platform.is_rocm() or current_platform.is_xpu()
        ) and KVCacheAccess.REGISTERS in kv_cache_access:
            # TODO: drop for ROCm once UCX handles HSA_EXT_POINTER_TYPE_HSA_VMEM
            # and hsa_amd_portable_export_dmabuf accepts VMM ranges.
            platform_name = "ROCm" if current_platform.is_rocm() else "XPU"
            unsupported = (
                f"on {platform_name}, UCX, RDMA and hipFile cannot yet register "
                "driver-mapped memory, which connectors that register the KV "
                "cache (e.g. NIXL, Mooncake, MoRIIO, UMBP, OffloadingConnector's "
                "hipfile backend) require"
            )
        exports_fd = KVCacheAccess.EXPORTS_FD in kv_cache_access
        if exports_fd and (requested is False or unsupported is not None):
            raise ValueError(
                "enable_extensible_kv_cache: a KV connector (e.g. "
                "LMCacheMPConnector with lmcache.mp.use_vmm_api) imports the KV "
                "cache through POSIX file descriptors, which needs it, but "
                f"{unsupported or 'it is disabled'}."
            )
        # FABRIC handles to driver-mapped memory need an IMEX channel.
        fabric_unavailable = (
            KVCacheAccess.EXPORTS_FABRIC in kv_cache_access
            and not imex_channel_available()
        )
        if requested is None:
            enabled = unsupported is None and (exports_fd or not fabric_unavailable)
            cache_config.enable_extensible_kv_cache = enabled
            if unsupported is None and not enabled:
                logger.info(
                    "Extensible KV cache off: without an IMEX channel, KV transfers "
                    "within a host (e.g. NIXL) would lose NVLink and fall back to "
                    "RDMA or TCP. If transfers only cross hosts, pass "
                    "--enable-extensible-kv-cache."
                )
        elif requested and unsupported is not None:
            raise ValueError(f"enable_extensible_kv_cache: {unsupported}.")
        if cache_config.enable_extensible_kv_cache and fabric_unavailable:
            logger.warning(
                "No IMEX channel: with the extensible KV cache, KV transfers within "
                "a host (e.g. NIXL) fall back to TCP. Transfers across hosts use "
                "RDMA."
            )

    def _validate_adaptive_verification(self) -> None:
        spec_config = self.speculative_config
        if not spec_config or not spec_config.enable_adaptive_verification:
            return

        if not self.compilation_config.cudagraph_mode.has_full_cudagraphs():
            raise ValueError(
                "Adaptive verification requires full CUDA graphs. Use cudagraph "
                "mode FULL, FULL_DECODE_ONLY, or FULL_AND_PIECEWISE, or disable "
                "adaptive verification."
            )

        cudagraph_mode = self.compilation_config.cudagraph_mode
        decode_sizes = self.compilation_config.decode_cudagraph_capture_request_sizes
        varlen_sizes = (
            self.get_varlen_decode_cudagraph_token_sizes(self.uniform_decode_query_len)
            if self.compilation_config.max_decode_cudagraph_capture_requests is not None
            else []
        )
        if (
            decode_sizes is not None
            and not decode_sizes
            and (
                bool(self.compilation_config.has_explicit_decode_request_cap)
                or not varlen_sizes
            )
            and cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
        ):
            # Its step costs are profiled by replaying the decode graphs.
            raise ValueError(
                "Adaptive verification needs decode CUDA graphs, but "
                "decode_cudagraph_capture_request_sizes is empty. Capture decode "
                "graphs, or disable adaptive verification (e.g. on a prefill-only "
                "kv_producer instance, which never verifies drafts)."
            )

        if self.parallel_config.pipeline_parallel_size > 1:
            # Cost curves and confidences currently only exist on the last PP rank;
            # earlier ranks would diverge on the trimmed batch shape.
            # TODO: we should be able to support adaptive verification with PP by
            # broadcasting the cost curves and confidences to all ranks.
            raise ValueError(
                "Adaptive verification is not currently compatible "
                "with pipeline parallelism"
            )

        from vllm.config.parallel import ParallelGroup

        pc = self.parallel_config
        pcp_groups = getattr(pc, "prefill_context_parallel_group_sizes", None) or {}
        if (
            getattr(pc, "prefill_context_parallel_size", 1) > 1
            or pcp_groups.get(ParallelGroup.Q_PROJ, 1) > 1
        ):
            raise ValueError(
                "Adaptive verification is not currently compatible "
                "with prefill context parallelism (PCP > 1 or -pcp.q_proj > 1)."
            )

        if getattr(pc, "use_ubatching", False) and getattr(pc, "num_ubatches", 1) > 1:
            raise ValueError(
                "Adaptive verification is not currently compatible "
                "with dual-batch overlap / microbatching (num_ubatches > 1)."
            )

        mc = getattr(self, "model_config", None)
        if mc is not None and getattr(mc, "is_encoder_decoder", False):
            raise ValueError(
                "Adaptive verification is not currently compatible "
                "with encoder-decoder models."
            )

        speculator_cfg = getattr(spec_config, "speculator_config", None)
        if (
            speculator_cfg is not None
            and not speculator_cfg.supports_adaptive_verification
        ):
            raise ValueError(
                "Adaptive verification is not supported with speculative method "
                f"{spec_config.custom_method or spec_config.method!r}."
            )

    def _validate_kv_checksum(self) -> None:
        """Validate `kv_transfer_config.enable_kv_checksum` against the platform."""
        if (
            self.kv_transfer_config is None
            or not self.kv_transfer_config.enable_kv_checksum
        ):
            return
        from vllm.distributed.kv_transfer.kv_checksum.checksum import (
            kv_checksum_platform_supported,
        )

        if not kv_checksum_platform_supported():
            raise ValueError(
                "KV checksums (enable_kv_checksum) need Triton on CUDA, ROCm or XPU."
            )

    def _validate_batch_sharded_sampling(self) -> None:
        """Validate `enable_batch_sharded_sampling` against the rest of the config."""
        if not self.parallel_config.enable_batch_sharded_sampling:
            # Default to False if not set.
            self.parallel_config.enable_batch_sharded_sampling = False
            return

        blockers: list[str] = []
        tp_size = self.parallel_config.tensor_parallel_size

        if tp_size <= 1:
            blockers.append("tensor_parallel_size is 1, so there is nothing to shard")
        elif self.scheduler_config.max_num_seqs < tp_size:
            # Requests are assigned to ranks whole, so fewer slots than ranks
            # leaves some ranks without work in every step.
            blockers.append(
                f"max_num_seqs ({self.scheduler_config.max_num_seqs}) is below "
                f"tensor_parallel_size ({tp_size})"
            )

        if self.model_config is not None and self.model_config.max_logprobs < 0:
            # max_logprobs == -1 allows vocab-size logprob requests, which the
            # fixed-width logprobs gather cannot reasonably size for.
            blockers.append("max_logprobs is -1, allowing vocab-size logprob requests")

        if self.model_config is not None and self.model_config.return_sampling_mask:
            # gather_sampler_output() drops SamplingMaskTensors: masks come back None.
            blockers.append(
                "return_sampling_mask is set and the batch-sharded gather does "
                "not forward sampling masks"
            )

        if blockers:
            raise ValueError(
                "Batch-sharded sampling was explicitly enabled via "
                "the --enable-batch-sharded-sampling flag, but is not supported "
                "in this configuration for the following reason(s): "
                f"{'; '.join(blockers)}."
            )

    def _raise_dbo_thresholds_for_spec_decode(self) -> None:
        """The speculative counterpart of ParallelConfig's DBO threshold check.

        A uniform decode batch below one request per microbatch cannot be split
        on a request boundary, and an idle DP rank's one-request dummy batch
        must stay below the thresholds too. Such batches gain nothing from
        microbatching, so raise the thresholds rather than reject the config.
        """
        parallel_config = self.parallel_config
        min_ubatch_tokens = parallel_config.num_ubatches * self.uniform_decode_query_len
        for name in ("dbo_decode_token_threshold", "dbo_prefill_token_threshold"):
            threshold = getattr(parallel_config, name)
            if threshold < min_ubatch_tokens:
                logger.warning_once(
                    "Raising %s from %d to %d, the number of microbatches times "
                    "the decode query length.",
                    name,
                    threshold,
                    min_ubatch_tokens,
                )
                setattr(parallel_config, name, min_ubatch_tokens)

    def _get_dbo_unsupported_features(self) -> list[str]:
        """Collect what the model runner cannot combine with DBO.

        The runner microbatches a decoder forward pass (drafting runs whole,
        after it). Anything else that slices or replays the batch differently
        (adapters, pipeline stages, prefill context parallelism, encoders) is
        not handled yet.
        """
        unsupported: list[str] = []
        model_config = self.model_config
        parallel_config = self.parallel_config

        schedule = parallel_config.dbo_schedule
        if schedule == "all-reduce-overlap":
            if parallel_config.enable_expert_parallel and (
                parallel_config.all2all_backend == PASSTHROUGH_ALL2ALL_BACKEND
                or self.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
            ):
                # Backends that own dispatch/combine can bypass TP all-reduces
                # even on one DP rank.
                unsupported.append("all-reduce-overlap with MoE megakernels")
            # Model-local sequence parallelism is gated on TP > 1 (with or
            # without EP); uneven microbatches can cross its token threshold
            # and execute different numbers of all-reduce handoffs.
            if model_config is not None and (
                (
                    model_config.architecture
                    in ("HYV4ForCausalLM", "HYV4VLForConditionalGeneration")
                    and getattr(model_config.hf_text_config, "enable_ihc", False)
                )
                or (
                    model_config.architecture
                    in ("DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM")
                    and current_platform.is_cuda()
                    and envs.VLLM_RESIDUAL_SP_MIN_TOKENS > 0
                )
            ):
                unsupported.append(
                    "all-reduce-overlap with residual sequence parallelism"
                )
        if self.lora_config is not None:
            unsupported.append("dual batch overlap with LoRA")
        if parallel_config.pipeline_parallel_size > 1:
            unsupported.append("dual batch overlap with pipeline parallelism")
        if parallel_config.prefill_context_parallel_size > 1:
            unsupported.append("dual batch overlap with prefill context parallelism")
        if model_config is not None and (
            (
                model_config.is_multimodal_model
                and (
                    schedule != "all-reduce-overlap"
                    or parallel_config.enable_expert_parallel
                )
            )
            or model_config.is_encoder_decoder
        ):
            unsupported.append("dual batch overlap with multimodal models")
        if model_config is not None and model_config.is_hybrid:
            unsupported.append("dual batch overlap with hybrid models")
        if self.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE:
            # DBO captures FULL graphs only.
            unsupported.append("dual batch overlap with PIECEWISE CUDA graphs")
        if self.is_mm_encoder_only:
            unsupported.append("dual batch overlap with encoder only models")

        return unsupported

    def _validate_profiler_config(self) -> None:
        if self.profiler_config.profiler != "proton":
            return

        if not current_platform.is_cuda():
            raise ValueError("The Proton profiler currently supports NVIDIA CUDA only")

        has_cuda_graphs = (
            self.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            or (
                self.compilation_config.cudagraph_mm_encoder
                and not (self.model_config and self.model_config.enforce_eager)
            )
        )
        if not has_cuda_graphs:
            return
        mode = self.profiler_config.proton_mode
        if mode and mode.split(":", 1)[0].lower() == "pcsampling":
            raise ValueError(
                "Proton PC sampling requires CUDA graphs to be disabled. "
                "Use --enforce-eager."
            )
        if not self.profiler_config.proton_graph_attribution:
            raise ValueError(
                "Proton profiling with CUDA graphs requires "
                "proton_graph_attribution=True to capture replayed kernels. "
                "Enable attribution or use --enforce-eager."
            )

    def _disable_cudagraphs_for_stock_torch_compile(self) -> None:
        """Disable CUDA graphs, which the CUDA graph manager would otherwise
        capture around the stock-compiled model."""
        compilation_config = self.compilation_config
        if (
            compilation_config.mode != CompilationMode.STOCK_TORCH_COMPILE
            or compilation_config.cudagraph_mode == CUDAGraphMode.NONE
        ):
            return
        logger.info_once(
            "CUDA graphs are not supported with stock torch.compile. "
            "Overriding cudagraph_mode %s to NONE.",
            compilation_config.cudagraph_mode.name,
        )
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        compilation_config.max_cudagraph_capture_size = 0
        compilation_config.cudagraph_capture_sizes = []

    def _validate_model_runner(self) -> None:
        unsupported = self._get_model_runner_unsupported_features()
        if unsupported:
            raise ValueError(
                f"The GPU model runner does not support: {', '.join(unsupported)}"
            )
        if current_platform.uses_standalone_cpu_model_runner():
            unsupported = self._get_standalone_cpu_model_runner_unsupported_features()
            if unsupported:
                raise ValueError(
                    "The CPU model runner without Triton does not yet support: "
                    f"{', '.join(unsupported)}"
                )

    def resolve_unchunked_prefill(self, *, no_kv_cache: bool = False) -> None:
        """Validate the step budget, or fit the context after KV cache discovery."""
        scheduler = self.scheduler_config
        if no_kv_cache:
            if scheduler.enable_chunked_prefill:
                logger.warning("Disabling chunked prefill for model without KV cache")
                scheduler.enable_chunked_prefill = False
            if self.cache_config.enable_prefix_caching:
                logger.warning(
                    "Disabling prefix caching for model without KV cache: "
                    "there are no blocks to share (see vllm-project/vllm#55049)."
                )
                self.cache_config.enable_prefix_caching = False

        limit = scheduler.max_unchunked_prompt_len(
            self.speculative_config, self.is_mm_encoder_only
        )
        if limit is None:
            return
        # Generation (including draft models) admits at most max_model_len - 1
        # input tokens.
        model = self.model_config
        output_slots = 1 if model.runner_type in ("generate", "draft") else 0
        if limit >= model.max_model_len - output_slots:
            return
        if not no_kv_cache or limit <= 0:
            raise ValueError(
                f"Chunked prefill is disabled, but one step fits only {limit} "
                "prompt tokens with the configured budget and draft slots. "
                "Increase max_num_batched_tokens (and max_num_scheduled_tokens, "
                f"if set), or decrease max_model_len ({model.max_model_len})."
            )
        # Workers are already sized, so fit the context to the step budget.
        logger.warning(
            "Lowering max_model_len from %d to %d for a model without KV "
            "cache. Increase --max-num-batched-tokens (and "
            "--max-num-scheduled-tokens, if set) to accept longer prompts.",
            model.max_model_len,
            limit + output_slots,
        )
        model.max_model_len = limit + output_slots

    def adjust_dcp_kv_cache_interleave_size(
        self, kv_cache_groups: list["KVCacheGroup"]
    ) -> None:
        """Resolve the NIXL and MoRIIO P/D DCP interleave from the global KV
        cache groups.

        Called once by the engine core before profiling; workers only assign the
        result via `set_kv_cache_layout`.
        """
        if (
            not kv_cache_groups
            or self.kv_transfer_config is None
            or not self.kv_transfer_config.is_kv_transfer_instance
        ):
            return
        dcp_size = self.parallel_config.decode_context_parallel_size
        if dcp_size <= 1:
            return
        if self.parallel_config.dcp_kv_cache_interleave_size > 1 and (
            self.parallel_config.cp_kv_cache_interleave_size
            != self.parallel_config.dcp_kv_cache_interleave_size
        ):
            self.parallel_config.cp_kv_cache_interleave_size = (
                self.parallel_config.dcp_kv_cache_interleave_size
            )
            logger.warning_once(
                "cp_kv_cache_interleave_size is overridden by dcp_kv_cache"
                "_interleave_size. And dcp-kv-cache-interleave-size will be "
                "deprecated when PCP is fully supported."
            )

        if self.kv_transfer_config.has_connector("MoRIIOConnector"):
            # MoRIIO copies each group of interleaved tokens separately. ROCm's
            # MLA backend needs interleave 1 for speculative decoding with DCP.
            if (
                self.speculative_config is not None
                or self.parallel_config.dcp_kv_cache_interleave_size > 1
            ):
                return
            # Recurrent-state groups are not split by DCP and can have block
            # sizes that do not divide the attention block size.
            kv_cache_groups = [g for g in kv_cache_groups if g.dcp_sharded]
            if not kv_cache_groups:
                return
        elif not self.kv_transfer_config.has_connector("NixlPullConnector"):
            return
        if not self.parallel_config._allow_auto_resolve_cp_interleave_size:
            return

        # Get the kernel block_size, but don't use resolve_kv_cache_block_size to avoid
        # scaling by dcp_size (we need the local block_size here).
        local_block_size = min(g.block_size for g in kv_cache_groups)
        if self.parallel_config.cp_kv_cache_interleave_size != local_block_size:
            interleave = self.parallel_config.cp_kv_cache_interleave_size
            self.parallel_config.cp_kv_cache_interleave_size = local_block_size
            logger.info_once(
                "When using PD disaggregation with DCP "
                "(decode_context_parallel_size=%d), "
                "cp_kv_cache_interleave_size is automatically adjusted "
                "from %d to block_size %d for block-level alignment.",
                dcp_size,
                interleave,
                local_block_size,
            )

    def validate_block_size(self) -> None:
        """Validate block_size against DCP and mamba constraints.

        Called after Platform.update_block_size_for_backend() has
        finalised block_size.
        """
        block_size = self.cache_config.block_size

        # Runs after adjust_dcp_kv_cache_interleave_size, so an auto-resolved NIXL
        # interleave is already the local block size here.
        if self.parallel_config.max_dcp_size > 1:
            assert (
                self.parallel_config.cp_kv_cache_interleave_size <= block_size
                and block_size % self.parallel_config.cp_kv_cache_interleave_size == 0
            ), (
                f"Block_size({block_size}) should be greater "
                "than or equal to and divisible by cp_kv_cache_interleave_size "
                f"({self.parallel_config.cp_kv_cache_interleave_size})."
            )
        # Mamba prefix caching constraints
        if (
            self.cache_config.enable_prefix_caching
            and self.model_config is not None
            and self.model_config.is_hybrid
        ):
            assert not self.scheduler_config.disable_chunked_mm_input, (
                "Chunked MM input is required because we need the flexibility "
                "to schedule a multiple of block_size tokens even if they are "
                "in the middle of a mm input"
            )

    @model_validator(mode="after")
    def validate_nvfp4_kv_cache_with_mla(self) -> "VllmConfig":
        if self.model_config is None or not self.model_config.use_mla:
            return self
        cache_dtype = self.cache_config.cache_dtype
        spec_config = self.speculative_config
        draft_dtype = spec_config.kv_cache_dtype if spec_config else None
        draft_model_config = spec_config.draft_model_config if spec_config else None
        # Draft loaders rebuild this config with the draft's kv_cache_dtype as
        # cache_dtype but keep the target's model config, so check that dtype
        # against the draft model.
        cache_model_config = (
            draft_model_config
            if draft_model_config is not None and cache_dtype == draft_dtype
            else self.model_config
        )
        # The ds_mla layouts are MLA-only by construction and plain nvfp4 is
        # the dense (FlashInfer MLA) layout; the other nvfp4 layouts
        # (head_size//2 + head_size//16) do not apply to MLA.
        sparse_mla = (
            getattr(cache_model_config.hf_text_config, "index_topk", None) is not None
        )
        if (
            cache_model_config.use_mla
            and cache_dtype.startswith("nvfp4")
            and not cache_dtype.endswith("_ds_mla")
            and (cache_dtype != "nvfp4" or sparse_mla)
        ):
            if cache_model_config is self.model_config:
                model, flag = "model", "--kv-cache-dtype"
            else:
                model, flag = "draft model", "speculative_config.kv_cache_dtype"
            raise ValueError(
                f"{cache_dtype} KV cache is not supported with this MLA "
                f"(Multi-head Latent Attention) {model}. Please use a different "
                f"{flag} (e.g., 'nvfp4' for dense MLA, 'fp8', 'auto', "
                "or 'nvfp4_ds_mla' with a sparse MLA backend)."
            )
        if (
            "nvfp4" in (cache_dtype, draft_dtype)
            and self.model_config.is_hybrid
            and self.cache_config.kv_cache_dtype_skip_layers
        ):
            raise ValueError(
                "nvfp4 KV cache does not support --kv-cache-dtype-skip-layers on "
                "hybrid MLA models: their page sizes cannot be unified."
            )
        # MLA draft layers gather context into a workspace typed by the target's
        # KV dtype: BF16 for nvfp4, FP8 for fp8 under FP8 prefill.
        if (
            self.attention_config.use_prefill_query_quantization
            and draft_model_config is not None
            and draft_model_config.use_mla
            and draft_dtype is not None
            and "nvfp4" in (cache_dtype, draft_dtype)
            and any(d.startswith("fp8") for d in (cache_dtype, draft_dtype))
        ):
            raise ValueError(
                "FP8 prefill (use_prefill_query_quantization) does not support a "
                f"{cache_dtype} KV cache with a {draft_dtype} draft KV cache; leave "
                "speculative_config.kv_cache_dtype unset or set it to "
                f"{cache_dtype!r}."
            )
        return self

    @model_validator(mode="after")
    def validate_mamba_block_size(self) -> "VllmConfig":
        if self.model_config is None:
            return self
        mamba_block_size_is_set = (
            self.cache_config.mamba_block_size is not None
            and self.cache_config.mamba_block_size != self.model_config.max_model_len
        )
        if mamba_block_size_is_set and not self.cache_config.enable_prefix_caching:
            raise ValueError(
                "--mamba-block-size can only be set with --enable-prefix-caching"
            )
        return self

    @model_validator(mode="after")
    def validate_mamba_ssm_cache_dtype(self) -> "VllmConfig":
        """Check the SSM state dtype against what the Mamba backends declare."""
        ssm_dtype = self.cache_config.mamba_ssm_cache_dtype
        if ssm_dtype not in QUANTIZED_MAMBA_SSM_DTYPES:
            return self
        use_replayssm = self.cache_config.use_replayssm
        for kind, backend, supported in (
            (
                "decode",
                self.mamba_config.backend,
                decode_backend_ssm_dtypes(self.mamba_config.backend, use_replayssm),
            ),
            (
                "prefill",
                self.mamba_config.prefill_backend,
                prefill_backend_ssm_dtypes(self.mamba_config.prefill_backend),
            ),
        ):
            if ssm_dtype not in supported:
                name = backend.value + (
                    " ReplaySSM" if kind == "decode" and use_replayssm else ""
                )
                raise ValueError(
                    f"--mamba-ssm-cache-dtype {ssm_dtype} is not supported by "
                    f"the {name} Mamba {kind} backend (supported: "
                    f"{', '.join(supported)})"
                )
        # Limits of the FlashInfer ReplaySSM scaled-state kernel.
        if self.mamba_config.ssu_algorithm not in (None, "auto"):
            raise ValueError(
                f"--mamba-ssm-cache-dtype {ssm_dtype} requires the automatic "
                "SSU algorithm"
            )
        if self.model_config is not None and self.model_config.dtype != torch.bfloat16:
            raise ValueError(
                f"--mamba-ssm-cache-dtype {ssm_dtype} requires BF16 activations"
            )
        return self

    @model_validator(mode="after")
    def validate_mamba_cached_kernel(self) -> "VllmConfig":
        if not self.cache_config.use_replayssm:
            self.cache_config.use_kda_recoverssm = False
            return self

        kda_architectures = (
            "KimiLinearForCausalLM",
            "KimiK3ForConditionalGeneration",
            "KimiK31ForConditionalGeneration",
        )
        is_kda_model = (
            self.model_config is not None
            and self.model_config.architecture in kda_architectures
        )
        self.cache_config.use_kda_recoverssm = (
            self.num_speculative_tokens > 0 and is_kda_model
        )
        use_mamba_replayssm_spec = (
            self.num_speculative_tokens > 0 and not self.cache_config.use_kda_recoverssm
        )

        if self.model_config is not None and not self.model_config.supports_replayssm:
            raise ValueError(
                "--use-replayssm is not supported for architecture "
                f"{self.model_config.architecture!r}"
            )
        if (
            self.mamba_config.backend == MambaBackendEnum.FLASHINFER
            and self.cache_config.replayssm_buffer_len > 16
        ):
            raise ValueError(
                "FlashInfer ReplaySSM requires --replayssm-buffer-len <= 16"
            )
        if self.cache_config.use_kda_recoverssm:
            if self.mamba_config.enable_stochastic_rounding:
                raise ValueError(
                    "RecoverSSM supports bfloat16/float32 "
                    "SSM state caches, not --enable-mamba-cache-stochastic-"
                    "rounding, which requires an explicit float16 cache"
                )
            if self.parallel_config.pipeline_parallel_size > 1:
                raise ValueError(
                    "RecoverSSM currently requires pipeline_parallel_size=1"
                )
            if self.mamba_config.backend != MambaBackendEnum.TRITON:
                raise ValueError("RecoverSSM requires --mamba-backend triton")
        elif self.mamba_config.backend not in (
            MambaBackendEnum.TRITON,
            MambaBackendEnum.FLASHINFER,
        ):
            raise ValueError(
                "--use-replayssm requires --mamba-backend triton or flashinfer"
            )
        elif (
            self.mamba_config.backend == MambaBackendEnum.FLASHINFER
            or use_mamba_replayssm_spec
        ):
            is_flashinfer = self.mamba_config.backend == MambaBackendEnum.FLASHINFER
            name = (
                "FlashInfer ReplaySSM"
                if is_flashinfer
                else "Triton ReplaySSM speculative decoding"
            )
            if (
                is_flashinfer
                and self.cache_config.enable_prefix_caching
                and self.model_config is not None
                and self.model_config.dtype != torch.bfloat16
            ):
                raise ValueError(
                    "FlashInfer ReplaySSM with prefix caching requires bfloat16 "
                    "model inputs for its replay rings; SSM state cache dtype is "
                    "independent"
                )
            if not is_flashinfer and self.mamba_config.enable_stochastic_rounding:
                raise ValueError(
                    f"{name} does not support --enable-mamba-cache-stochastic-rounding"
                )
            if self.parallel_config.use_ubatching:
                raise ValueError(f"{name} does not support microbatching")
            if self.parallel_config.pipeline_parallel_size > 1:
                raise ValueError(f"{name} currently requires pipeline_parallel_size=1")
            if use_mamba_replayssm_spec:
                query_len = 1 + self.num_speculative_tokens
                if self.cache_config.replayssm_buffer_len < query_len:
                    raise ValueError(
                        "ReplaySSM speculative decoding requires "
                        "--replayssm-buffer-len >= 1 + num_speculative_tokens "
                        f"({query_len}); got "
                        f"{self.cache_config.replayssm_buffer_len}"
                    )
        if (
            self.kv_transfer_config is not None
            and self.kv_transfer_config.is_kv_transfer_instance
            # A KDA RecoverSSM request's state is its conv and SSM state in the
            # stock Mamba page (the verify records are kept outside the KV
            # cache), so KV connectors transfer it as usual.
            and not self.cache_config.use_kda_recoverssm
        ):
            raise ValueError(
                "--use-replayssm is incompatible with KV connectors "
                "(P/D disaggregation, KV cache offload)"
            )
        return self


_current_vllm_config: VllmConfig | None = None
_current_prefix: str | None = None


@contextmanager
def set_current_vllm_config(
    vllm_config: VllmConfig, check_compile=False, prefix: str | None = None
):
    """Temporarily set the current vLLM config.
    Used during model initialization.
    We save the current vLLM config in a global variable,
    so that all modules can access it, e.g. custom ops
    can access the vLLM config to determine how to dispatch.
    """
    global _current_vllm_config, _current_prefix
    old_vllm_config = _current_vllm_config
    old_prefix = _current_prefix
    from vllm.compilation.counter import compilation_counter

    num_models_seen = compilation_counter.num_models_seen
    try:
        # Clear the compilation config cache when context changes.
        # This is needed since the old config may have been accessed
        # and cached before the new config is set.
        get_cached_compilation_config.cache_clear()

        _current_vllm_config = vllm_config
        _current_prefix = prefix
        yield
    except Exception:
        raise
    else:
        if check_compile:
            vllm_config.compilation_config.custom_op_log_check()

        if (
            check_compile
            and vllm_config.compilation_config.mode == CompilationMode.VLLM_COMPILE
            and compilation_counter.num_models_seen == num_models_seen
        ):
            # If the model supports compilation,
            # compilation_counter.num_models_seen should be increased
            # by at least 1.
            # If it is not increased, it means the model does not support
            # compilation (does not have @support_torch_compile decorator).
            logger.warning(
                "`torch.compile` is turned on, but the model %s"
                " does not support it. Please open an issue on GitHub"
                " if you want it to be supported.",
                vllm_config.model_config.model,
            )
    finally:
        _current_vllm_config = old_vllm_config
        _current_prefix = old_prefix
        # Clear the compilation config cache when context changes
        get_cached_compilation_config.cache_clear()


@lru_cache(maxsize=1)
def get_cached_compilation_config():
    """Cache config to avoid repeated calls to get_current_vllm_config()"""
    return get_current_vllm_config().compilation_config


def get_current_vllm_config() -> VllmConfig:
    if _current_vllm_config is None:
        raise AssertionError(
            "Current vLLM config is not set. This typically means "
            "get_current_vllm_config() was called outside of a "
            "set_current_vllm_config() context, or a CustomOp was instantiated "
            "at module import time or model forward time when config is not set. "
            "For tests that directly test custom ops/modules, use the "
            "'default_vllm_config' pytest fixture from tests/conftest.py."
        )
    return _current_vllm_config


def get_current_vllm_config_or_none() -> VllmConfig | None:
    return _current_vllm_config


T = TypeVar("T")


def get_layers_from_vllm_config(
    vllm_config: VllmConfig,
    layer_type: type[T],
    layer_names: Iterable[str] | None = None,
) -> dict[str, T]:
    """Get layers from the vLLM config.

    Args:
        vllm_config: The vLLM config.
        layer_type: The type of the layer to get.
        layer_names: The names of the layers to get. If None, return all layers.

    """
    forward_context = vllm_config.compilation_config.static_forward_context
    if layer_names is None:
        layer_names = forward_context.keys()

    return {
        layer_name: layer
        for layer_name in layer_names
        if isinstance(layer := forward_context.get(layer_name), layer_type)
    }
