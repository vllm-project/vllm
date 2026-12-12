# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import TYPE_CHECKING, Any, Literal, Self

import torch
from pydantic import ConfigDict, Field, model_validator

from vllm import envs
from vllm.config.kernel import MEGA_MOE_BACKENDS, KernelConfig
from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig
    from vllm.config.cache import CacheConfig
    from vllm.config.compilation import CompilationConfig
    from vllm.config.scheduler import SchedulerConfig
    from vllm.config.speculative import SpeculativeConfig
    from vllm.sampling_params import SamplingParams
else:
    ModelConfig = Any
    ParallelConfig = Any
    CacheConfig = Any
    CompilationConfig = Any

logger = init_logger(__name__)

LoRADType = Literal["auto", "float16", "bfloat16"]
MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]


@config(config=ConfigDict(arbitrary_types_allowed=True))
class LoRAConfig:
    """Configuration for LoRA."""

    max_lora_rank: MaxLoRARanks = 16
    """Max LoRA rank."""
    max_expert_lora_rank: int | None = Field(default=None, ge=1)
    """Max LoRA slot rank for routed MoE experts. Defaults to `max_lora_rank`.
    Must be at most `max_lora_rank`. Dense and attention layers use
    `max_lora_rank`."""
    max_loras: int = Field(default=1, ge=1)
    """Max number of LoRAs in a single batch."""
    split_k_reduction: Literal["atomic", "kernel"] = "atomic"
    """Triton LoRA linear shrink split-K reduction. `atomic` (default):
    accumulate partial results using atomic adds in one kernel.
    `kernel` sums FP32 partials in a separate fixed-order kernel.
    Does not enable model-wide batch invariance or affect fused MoE LoRA.
    A matching `VLLM_TUNED_CONFIG_FOLDER` shrink config takes precedence, followed
    by `VLLM_BATCH_INVARIANT=1` (which selects `kernel`), then this option.
    See https://github.com/vllm-project/vllm/issues/70061.
    """
    fully_sharded_loras: bool = False
    """By default, only half of the LoRA computation is sharded with tensor
    parallelism. Enabling this will use the fully sharded layers. At high
    sequence length, max rank or tensor parallel size, this is likely faster.
    """
    max_cpu_loras: int | None = None
    """Maximum number of LoRAs to store in CPU memory. Must be >= than
    `max_loras`."""
    lora_dtype: torch.dtype | LoRADType = "auto"
    """Data type for LoRA. If auto, will default to base model dtype."""
    target_modules: list[str] | None = None
    """Restrict LoRA to specific module suffixes (e.g., ["o_proj", "qkv_proj"]).
    An explicit list takes precedence over `enable_lora_embedding_modules`."""
    enable_embedding_modules: bool = False
    """Enable LoRA on input embeddings and `lm_head` alongside the default
    LoRA modules. Both are skipped by default. Ignored when
    `lora_target_modules` is specified."""
    default_mm_loras: dict[str, str] | None = None
    """Dictionary mapping specific modalities to LoRA model paths; this field
    is only applicable to multimodal models and should be leveraged when a
    model always expects a LoRA to be active when a given modality is present.
    Note that currently, if a request provides multiple additional
    modalities, each of which have their own LoRA, we do NOT apply
    default_mm_loras because we currently only support one lora adapter
    per prompt. When run in offline mode, the lora IDs for n modalities
    will be automatically assigned to 1-n with the names of the modalities
    in alphabetic order."""
    enable_tower_connector_lora: bool = False
    """Enable LoRA for the tower (vision encoder) and connector of multimodal
    models. This automatically enables LoRA, so you can omit `--enable-lora`.
    This experimental feature supports select multimodal
    models, such as the Qwen VL series. Defaults to False."""
    specialize_active_lora: bool = False
    """Whether to construct lora kernel grid by the number of active LoRA adapters.
    When set to True, separate cuda graphs will be captured for different counts
    of active LoRAs (powers of 2 up to max_loras), which can improve performance
    for variable LoRA usage patterns at the cost of increased startup time and
    memory usage. Only takes effect when cudagraph_specialize_lora is True.
    """
    enable_mixed_moe_lora_format: bool = False
    """If True, force the engine to use the universal 2D MoE LoRA wrapper
    (`FusedMoEWithLoRA`) regardless of the model's `is_3d_moe_weight` flag, so
    that 2D-format and 3D-format MoE LoRA adapters can be served in the same
    deployment. Only meaningful for MoE models; ignored otherwise. Default False
    keeps the existing model-driven behavior."""
    enable_moe_shared_loras: bool = False
    """If True, load MoE expert adapters in the "shared-outer" layout, where the
    gate/up (`w1`/`w3`) lora_A and the down (`w2`) lora_B are shared across all
    experts (stored once with expert-dim 1) instead of per-expert. The shared
    factors are broadcast to the expert count at kernel time. 3D-weight MoE
    models use `FusedMoEWithLoRA` for this layout. Only meaningful for MoE
    models whose adapters use this layout; ignored otherwise."""
    max_lora_cls_labels: int | None = Field(default=None, ge=1)
    """Maximum output size for LoRA classification heads. Defaults to the
    base classification head size."""

    def validate_prompt_logprobs(self, params: "SamplingParams") -> None:
        if params.prompt_logprobs is None and params.prompt_logprob_token_ids is None:
            return
        lm_head_enabled = (
            any("lm_head" in name for name in self.target_modules)
            if self.target_modules is not None
            else self.enable_embedding_modules
        )
        if lm_head_enabled:
            raise VLLMValidationError(
                "prompt_logprobs and prompt_logprob_token_ids are unsupported "
                "when lm_head LoRA is enabled for the deployment."
            )

    def compile_factors(self) -> CompileFactors:
        """WARNING: Whenever a new field is added to this config, add it to
        `ignored_factors` if it does not affect the computation graph.

        Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        ignored_factors = {
            # Runtime/placement only; does not affect compiled graph
            "max_cpu_loras",
            "default_mm_loras",
            "specialize_active_lora",
        }
        if self.max_expert_lora_rank in (None, self.max_lora_rank):
            ignored_factors.add("max_expert_lora_rank")
        factors = get_compile_factors(self, ignored_factors)
        if self.target_modules is not None:
            # Order is not semantic
            factors["target_modules"] = sorted(self.target_modules)
        return factors

    @model_validator(mode="after")
    def _validate_lora_config(self) -> Self:
        if (
            self.max_expert_lora_rank is not None
            and self.max_expert_lora_rank > self.max_lora_rank
        ):
            raise ValueError(
                f"max_expert_lora_rank ({self.max_expert_lora_rank}) must be at most "
                f"max_lora_rank ({self.max_lora_rank})."
            )
        if self.max_cpu_loras is None:
            self.max_cpu_loras = self.max_loras
        elif self.max_cpu_loras < self.max_loras:
            raise ValueError(
                f"max_cpu_loras ({self.max_cpu_loras}) must be >= "
                f"max_loras ({self.max_loras})."
            )
        if envs.VLLM_LORA_ENABLE_DUAL_STREAM and not current_platform.is_cuda_alike():
            raise ValueError("Dual CUDA streams are only supported on CUDA platforms.")
        if envs.VLLM_LORA_ENABLE_DUAL_STREAM and self.fully_sharded_loras:
            logger.warning_once(
                "fully_sharded_loras isn't compatible with "
                "VLLM_LORA_ENABLE_DUAL_STREAM, set VLLM_LORA_ENABLE_DUAL_STREAM=False"
            )
            envs.VLLM_LORA_ENABLE_DUAL_STREAM = False
        if self.max_expert_lora_rank is not None:
            logger.warning_once(
                "max_expert_lora_rank=%d limits routed MoE expert slots. "
                "Adapters with a higher expert rank will be rejected. "
                "Dense and attention layers use max_lora_rank=%d.",
                self.max_expert_lora_rank,
                self.max_lora_rank,
            )
        return self

    def verify_with_parallel_config(self, parallel_config: ParallelConfig) -> None:
        if parallel_config.enable_eplb:
            raise ValueError(
                "EPLB is not supported with LoRA: redundant experts are not "
                "supported, and LoRA weights are not moved during expert "
                "rebalancing. Disable --enable-eplb or --enable-lora."
            )

        if not parallel_config.enable_batch_sharded_sampling:
            return
        lm_head_enabled = (
            any("lm_head" in name for name in self.target_modules)
            if self.target_modules is not None
            else self.enable_embedding_modules
        )
        if lm_head_enabled:
            raise ValueError(
                "`--enable-batch-sharded-sampling` is incompatible with lm_head LoRA "
                "because it skips the TP logits gather required by the LoRA delta."
            )

    def verify_with_kernel_config(self, kernel_config: KernelConfig) -> None:
        """Reject MegaMoE backends, which do not support LoRA."""
        moe_backend = kernel_config.moe_backend
        if moe_backend in MEGA_MOE_BACKENDS or moe_backend == "aiter_mega_moe":
            raise ValueError(
                f"LoRA is not supported with moe_backend={moe_backend!r}. "
                "Disable LoRA or select a MoE backend that supports LoRA."
            )

    def verify_with_compilation_config(
        self, compilation_config: CompilationConfig
    ) -> None:
        if self.enable_tower_connector_lora and compilation_config.cudagraph_mm_encoder:
            raise ValueError(
                "`enable_tower_connector_lora` is incompatible with "
                "`cudagraph_mm_encoder=True`. Please disable one of them."
            )

    def verify_with_speculative_config(
        self,
        speculative_config: "SpeculativeConfig",
        scheduler_config: "SchedulerConfig",
    ) -> None:
        if scheduler_config.max_num_batched_tokens < (
            scheduler_config.max_num_seqs
            * (speculative_config.num_speculative_tokens + 1)
        ):
            raise ValueError(
                "Consider increasing max_num_batched_tokens or "
                "decreasing num_speculative_tokens"
            )
        if speculative_config.enable_adaptive_verification:
            # The per-token LoRA mapping is built from CPU placeholder boundaries,
            # while the trimmed batch's true boundaries are decided on the GPU.
            raise ValueError(
                "Adaptive verification is not currently compatible with LoRA"
            )

    def verify_with_model_config(self, model_config: ModelConfig):
        # Speculative decoding drafters don't run LoRA adapters.
        if model_config.runner_type != "draft" and not model_config.is_lora_supported:
            raise ValueError(
                f"LoRA is not supported for {model_config.architecture} "
                f"({model_config.model}). Supported models implement the "
                "`SupportsLoRA` interface. Run this model without "
                "`enable_lora`."
            )

        if self.lora_dtype in (None, "auto"):
            self.lora_dtype = model_config.dtype
        elif isinstance(self.lora_dtype, str):
            self.lora_dtype = getattr(torch, self.lora_dtype)

        # The Triton LoRA kernels only support fp16/bf16 activations and weights.
        if current_platform.get_punica_wrapper().endswith("PunicaWrapperGPU"):
            supported_dtypes = (torch.float16, torch.bfloat16)
            if (
                model_config.dtype not in supported_dtypes
                or self.lora_dtype not in supported_dtypes
            ):
                raise ValueError(
                    "LoRA on this platform requires dtype and lora_dtype to be "
                    f"float16 or bfloat16, got dtype={model_config.dtype} and "
                    f"lora_dtype={self.lora_dtype}."
                )

        architectures = getattr(model_config, "architectures", None) or []
        # Inkling2 has no Lamport fused-collective path.
        is_inkling = any(
            "Inkling" in arch and "Inkling2" not in arch for arch in architectures
        )
        if is_inkling and os.environ.get("INKLING_MULTIMEM_AR", "1") != "0":
            raise ValueError(
                "Inkling LoRA requires INKLING_MULTIMEM_AR=0: the Lamport "
                "fused-collective path bypasses the LoRA-wrapped wo_ud and dense "
                "down_proj layers on decode-sized batches, silently dropping "
                "their LoRA. Set INKLING_MULTIMEM_AR=0."
            )

        if not self.enable_tower_connector_lora:
            return

        mm_config = model_config.multimodal_config
        if mm_config is not None and mm_config.mm_encoder_tp_mode == "data":
            # Each rank encodes a different subset of items, while the tower
            # and connector LoRA mapping covers the whole batch.
            raise ValueError(
                "`--enable-tower-connector-lora` does not support "
                "`--mm-encoder-tp-mode data`. Remove one of them."
            )
