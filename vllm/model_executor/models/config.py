# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import Field

from vllm import envs
from vllm.config import utils as config_utils
from vllm.config.diffusion import DiffusionConfig, DiffusionModelOptions
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.config.cache import MambaDType
    from vllm.model_executor.models.nemotron_block_causal import BlockCausalSpec
    from vllm.v1.attention.backends.registry import AttentionBackendEnum


logger = init_logger(__name__)


class VerifyAndUpdateConfig:
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        return

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        return

    @staticmethod
    def default_prefix_caching(model_config: "ModelConfig") -> bool | None:
        """Whether prefix caching is on when `--enable-prefix-caching` is not
        given, or None for the default of the model's attention type."""
        return None


class BailingModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        text = model_config.hf_text_config
        if getattr(text, "layer_types", None) is None:
            from vllm.transformers_utils.configs.bailing_moe_v3_vl import (
                _build_layer_types,
            )

            text.layer_types = _build_layer_types(
                text.num_hidden_layers, text.layer_group_size
            )

        ratio = getattr(text, "index_compress_ratio", None)
        if getattr(text, "index_topk", None) is not None and ratio and ratio > 1:
            # Sparse MLA uses the pool size to count the unfinished tail.
            text.index_kpool = ratio


class AliceAIForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        if getattr(hf_config, "kda_allow_negative_eigenvalues", None) is not False:
            raise NotImplementedError(
                "AliceAI requires kda_allow_negative_eigenvalues=false"
            )
        if getattr(hf_config, "router_score_function", None) != "sigmoid":
            raise ValueError("AliceAI requires router_score_function='sigmoid'")
        if getattr(hf_config, "router_bias_correction", None) is not True:
            raise ValueError("AliceAI requires router_bias_correction=true")
        mtp_layers = getattr(hf_config, "mtp_num_hidden_layers", 0)
        if mtp_layers:
            logger.warning(
                "AliceAI checkpoint declares %s MTP layer(s), but this "
                "implementation ignores the MTP configuration and weights; "
                "MTP speculative decoding is unavailable.",
                mtp_layers,
            )

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        if vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError(
                "AliceAI does not support pipeline parallelism; "
                "pipeline_parallel_size=1 is required"
            )

        speculative_config = vllm_config.speculative_config
        if speculative_config is not None and speculative_config.uses_aux_hidden_states:
            raise NotImplementedError(
                "AliceAI does not support speculative method "
                f"{speculative_config.method!r} because it requires auxiliary "
                "hidden states"
            )


def _set_deepseek_indexer_logits_dtype(vllm_config: "VllmConfig") -> None:
    """Default DeepSeek indexer logits to BF16 where the MQA logits kernels
    also reduce in BF16 (SM100) and to FP32 elsewhere."""
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    attention_config = vllm_config.attention_config
    attention_config.indexer_logits_dtype = (
        attention_config.resolve_indexer_logits_dtype(
            "bfloat16" if mqa_logits_use_mx_scales() else "float32"
        )
    )


_OptionsT = TypeVar("_OptionsT", bound=DiffusionModelOptions)


def _parse_diffusion_model_options(
    vllm_config: "VllmConfig", options_cls: type[_OptionsT]
) -> _OptionsT:
    """Validate `--diffusion-config` `model_options` against `options_cls`."""
    diffusion_config = vllm_config.diffusion_config
    assert diffusion_config is not None
    options = diffusion_config.model_options
    if isinstance(options, dict):
        options = options_cls(**options)
    if not isinstance(options, options_cls):
        raise TypeError(
            f"Expected {options_cls.__name__} diffusion model_options, "
            f"got {type(options).__name__}."
        )
    diffusion_config.model_options = options
    return options


class DeepseekV32ForCausalLM(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        hf_config = vllm_config.model_config.hf_config

        # Mirror the check in vllm/model_executor/models/deepseek_v2.py
        is_v32 = hasattr(hf_config, "index_topk")
        assert is_v32

        cache_config = vllm_config.cache_config
        if cache_config.cache_dtype == "bfloat16":
            cache_config.cache_dtype = "auto"
            logger.info("Using bfloat16 kv-cache for DeepSeekV3.2")

        _set_deepseek_indexer_logits_dtype(vllm_config)


class MiniCPMO5_5Config(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # Keep media placeholders between the surrounding text parts.
        if model_config.multimodal_config is not None:
            model_config.multimodal_config.interleave_mm_strings = True


class MiniMaxM3SparseConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.v1.kv_cache_interface import get_kv_quant_mode

        if not get_kv_quant_mode(vllm_config.cache_config.cache_dtype).is_nvfp4:
            return
        # The NVFP4 KV attention kernels (MSA's CUTLASS Q8KV4 prefill) need 16
        # query heads per KV head on each rank; fail before the workers start.
        text_config = vllm_config.model_config.hf_text_config
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        num_heads = text_config.num_attention_heads // tp_size
        num_kv_heads = max(1, text_config.num_key_value_heads // tp_size)
        if num_heads != 16 * num_kv_heads:
            raise ValueError(
                "MiniMax-M3 does not support an NVFP4 KV cache with "
                f"tensor_parallel_size={tp_size} yet: each rank holds {num_heads} "
                f"query heads over {num_kv_heads} KV head(s), and the NVFP4 "
                "attention kernels need 16 per KV head. Use a smaller "
                "tensor_parallel_size (with data/expert parallelism) or another "
                "kv_cache_dtype."
            )


class MistralLarge4ForCausalLM(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # KV-sharing layers have no latent KV of their own for the new tokens,
        # so they cannot use the dense MHA prefill path; run all tokens through
        # sparse MQA.
        vllm_config.attention_config.sparse_mla_force_mqa = True

        # The direct A2A combine beats all-gather + reduce-scatter; PCP+DCP
        # only supports the latter.
        parallel_config = vllm_config.parallel_config
        if parallel_config.prefill_context_parallel_size == 1:
            parallel_config.set_dcp_defaults(comm_backend="a2a")

        # The checkpoint declares the latent KV cache precision; an explicit
        # `--kv-cache-dtype bfloat16` opts out of FP8.
        cache_config = vllm_config.cache_config
        text_config = vllm_config.model_config.hf_text_config
        if cache_config.cache_dtype == "auto" and getattr(
            text_config, "fp8_kv_cache", False
        ):
            if current_platform.is_rocm():
                # ROCm sparse MLA has no fp8_ds_mla layout; honor the flag
                # with the plain e4m3 latent cache of the AITER sparse kernel.
                cache_config.cache_dtype = "fp8"
                logger.info("Using fp8 kv-cache for Mistral Large 4 on ROCm")
            else:
                cache_config.cache_dtype = "fp8_ds_mla"
                logger.info("Using fp8_ds_mla kv-cache for Mistral Large 4")
        elif cache_config.cache_dtype == "bfloat16":
            cache_config.cache_dtype = "auto"


class PixtralForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        text_config = vllm_config.model_config.hf_text_config
        if getattr(text_config, "model_type", None) == "mistral_large_4":
            MistralLarge4ForCausalLM.verify_and_update_config(vllm_config)


class GlmMoeDsaForCausalLM(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        cache_config = vllm_config.cache_config
        if (
            cache_config.cache_dtype == "auto"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            cache_config.cache_dtype = "fp8_e4m3"
            logger.info_once("Using fp8 kv-cache for GlmMoeDsaForCausalLM on SM10x")

        # For Glm-Moe-DSA, qrep + a2a is better than the default all-gather + ag-rs
        # in most cases. The ROCm implementation does not replicate the query.
        vllm_config.parallel_config.set_dcp_defaults(
            comm_backend="a2a", q_replicate=not current_platform.is_rocm()
        )

        if current_platform.is_rocm():
            _maybe_enable_glm_mxfp4_fused_shared_experts(vllm_config)


def _maybe_enable_glm_mxfp4_fused_shared_experts(vllm_config: "VllmConfig") -> None:
    """Default AITER fused shared experts on for GLM-5.x MXFP4 on gfx950.

    AITER tunes this model's MXFP4 (W4A4) fused MoE only for the fused
    shared-expert shape (257 experts, top-9), so the unfused 256/top-8 MoE runs
    untuned kernels. Limited to TP4/TP8 without data, prefill context or expert
    parallelism, where the per-rank shape has tuned rows. An explicit
    VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS always wins.
    """
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    name = "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"
    parallel_config = vllm_config.parallel_config
    if (
        envs.is_set(name)
        or not on_gfx950()
        or not rocm_aiter_ops.is_fused_moe_enabled()
        or vllm_config.kernel_config.moe_backend not in ("auto", "aiter")
        or parallel_config.tensor_parallel_size not in (4, 8)
        or parallel_config.data_parallel_size != 1
        or parallel_config.prefill_context_parallel_size != 1
        or parallel_config.enable_expert_parallel
    ):
        return
    quant_config = getattr(
        vllm_config.model_config.hf_config, "quantization_config", None
    )
    if (
        not isinstance(quant_config, dict)
        or quant_config.get("quant_method") != "quark"
    ):
        return
    global_config = quant_config.get("global_quant_config") or {}
    specs = (global_config.get("weight"), global_config.get("input_tensors"))
    if not all(isinstance(spec, dict) and spec.get("dtype") == "fp4" for spec in specs):
        return

    os.environ[name] = "1"
    rocm_aiter_ops.refresh_env_variables()
    logger.info_once(
        "Auto-enabling %s=1 for GLM-5.x MXFP4. Set %s=0 to opt out.", name, name
    )


class GlmLoopForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from vllm.models.glm_loop.common.layout import (
            _expand_quantization_exclusions,
            expand_glm_loop_config,
        )

        config = model_config.hf_text_config
        already_expanded = hasattr(config, "loop_physical_num_hidden_layers")
        layout = expand_glm_loop_config(config)
        if model_config.hf_config is not config and not already_expanded:
            _expand_quantization_exclusions(model_config.hf_config, layout)
        model_config.model_arch_config = model_config.get_model_arch_config()

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.config import ParallelGroup
        from vllm.models.glm_loop.common.layout import (
            GLM_LOOP_WINDOW_GRANULARITY,
        )
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        cache_config = vllm_config.cache_config
        requested_cache_dtype = cache_config.cache_dtype
        parallel_config = vllm_config.parallel_config
        # Later cycles gather the TP-local query heads across DCP.
        if parallel_config.decode_context_parallel_size > 1:
            tp = parallel_config.tensor_parallel_size
            groups = parallel_config.tensor_parallel_group_sizes
            if groups.setdefault(ParallelGroup.Q_PROJ, tp) != tp:
                raise ValueError("GLM Loop requires -tp.q_proj to equal TP")
        GlmMoeDsaForCausalLM.verify_and_update_config(vllm_config)

        hf_config = vllm_config.model_config.hf_text_config

        def reject(option: str, value, requirement: str):
            raise ValueError(
                f"GLM LoopLM does not support {option}={value!r}; {requirement}"
            )

        if not current_platform.is_cuda():
            raise NotImplementedError("GLM LoopLM is only implemented for CUDA")
        # The window bank is one sparse FlashMLA call of its own width; the
        # bf16 kernel needs topk >= 128 and a multiple of 2 * B_TOPK, and
        # the fp8 kernel accepts any width.
        window = hf_config.loop_swa_window
        if window % GLM_LOOP_WINDOW_GRANULARITY != 0:
            raise ValueError(
                f"GLM LoopLM loop_swa_window={window} must be a multiple of "
                f"{GLM_LOOP_WINDOW_GRANULARITY} (FlashMLA sparse index width)"
            )
        # Explicit fp8_e4m3 KV cache runs on FLASHINFER_MLA_SPARSE (TRTLLM-Gen
        # decode + FA4 1CTA FP8 prefill); auto / fp8_ds_mla / bfloat16 default
        # to FLASHMLA_SPARSE; nvfp4_ds_mla works on both.
        attention_config = vllm_config.attention_config
        if attention_config.backend is None:
            attention_config.backend = (
                AttentionBackendEnum.FLASHINFER_MLA_SPARSE
                if requested_cache_dtype in ("fp8", "fp8_e4m3")
                else AttentionBackendEnum.FLASHMLA_SPARSE
            )
        elif attention_config.backend not in (
            AttentionBackendEnum.FLASHMLA_SPARSE,
            AttentionBackendEnum.FLASHINFER_MLA_SPARSE,
        ):
            reject(
                "--attention-backend",
                attention_config.backend.name,
                "Loop attention requires FLASHMLA_SPARSE or FLASHINFER_MLA_SPARSE",
            )
        # Every token runs the sparse MQA path: the continuous FP8 KV scales
        # (see GlmLoopAttention) are written and read only there.
        attention_config.sparse_mla_force_mqa = True
        # Greedy MTP drafts take the argmax on each rank's vocab shard and
        # gather (value, index) pairs instead of the full logits.
        spec = vllm_config.speculative_config
        if (
            spec is not None
            and spec.use_local_argmax_reduction is None
            and spec.method == "mtp"
            and spec.draft_sample_method != "probabilistic"
            and not spec.enable_adaptive_verification
        ):
            spec.use_local_argmax_reduction = True
        # Keep auto defaulting to fp8_ds_mla on FLASHMLA_SPARSE; allow
        # fp8_e4m3 on FLASHINFER_MLA_SPARSE.
        is_flashinfer = (
            attention_config.backend is AttentionBackendEnum.FLASHINFER_MLA_SPARSE
        )
        if cache_config.cache_dtype in ("fp8", "fp8_e4m3") and not is_flashinfer:
            if requested_cache_dtype == "auto":
                cache_config.cache_dtype = "fp8_ds_mla"
            else:
                reject(
                    "--kv-cache-dtype",
                    cache_config.cache_dtype,
                    "fp8_e4m3 requires --attention-backend FLASHINFER_MLA_SPARSE "
                    "(FLASHMLA_SPARSE reads fp8 KV as fp8_ds_mla)",
                )
        if is_flashinfer and cache_config.cache_dtype not in (
            "fp8",
            "fp8_e4m3",
            "nvfp4_ds_mla",
        ):
            reject(
                "--attention-backend",
                attention_config.backend.name,
                "GLM LoopLM FLASHINFER_MLA_SPARSE requires --kv-cache-dtype "
                "fp8_e4m3 or nvfp4_ds_mla",
            )

        # Under PCP, large prefill steps (> 512 local tokens) are GPU-bound;
        # running them eagerly unlocks fused W_UV+quant (`_fused_values`),
        # overlapped PCP KV all-gathers, and avoids capturing large activation
        # buffers in the PIECEWISE CUDA graph pool while keeping decode graphs.
        compilation_config = vllm_config.compilation_config
        if parallel_config.prefill_context_parallel_size > 1 and all(
            getattr(compilation_config, name) is None
            for name in (
                "cudagraph_capture_sizes",
                "max_cudagraph_capture_size",
                "prefill_cudagraph_capture_token_sizes",
                "max_prefill_cudagraph_capture_tokens",
            )
        ):
            compilation_config.max_prefill_cudagraph_capture_tokens = 512
        if getattr(parallel_config, "use_sequence_parallel_moe", False):
            reject(
                "--use-sequence-parallel-moe",
                True,
                "region boundaries materialize the full residual stream",
            )
        if getattr(parallel_config, "enable_dbo", False):
            reject(
                "--enable-dbo",
                True,
                "micro-batching would split the per-slot Top-K index groups",
            )
        from vllm.models.glm_loop.nvidia.ep_mega_moe import ep_mega_moe_enabled

        # The MegaMoE experts track the shared modules' load over all their
        # slots, which is what one placement for every cycle balances.
        if parallel_config.enable_eplb and not ep_mega_moe_enabled(vllm_config):
            reject(
                "--enable-eplb",
                True,
                "later cycles share the cycle-0 MoE modules and expert placement; "
                "only the MegaMoE experts (--moe-backend deep_gemm_mega_moe, the "
                "NVFP4 default) support it",
            )
        # DFlash drafts read aux hidden states of the target's forward
        # (`set_aux_hidden_state_layers`) and keep their own attention layers
        # in separate KV cache groups.
        if vllm_config.speculative_config is not None and (
            vllm_config.speculative_config.method not in ("mtp", "dflash")
        ):
            reject(
                "--speculative-config",
                vllm_config.speculative_config.method,
                "only MTP and DFlash speculative decoding are supported",
            )
        if vllm_config.attention_config.hisparse_config is not None:
            reject(
                "--attention-config.hisparse_config",
                "set",
                "HiSparse caches are registered per index group, not per slot",
            )


class Glm5NextModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        cache_config = vllm_config.cache_config
        if (
            cache_config.cache_dtype != "auto"
            or not current_platform.is_cuda()
            or not current_platform.is_device_capability_family(100)
            or getattr(vllm_config.model_config.hf_text_config, "index_topk", None)
            is None
        ):
            return

        cache_config.cache_dtype = "fp8"
        logger.info_once("Using fp8 KV cache for GLM-5.3-Flash")


class Ernie4_5_VLMoeForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # Ernie4.5-VL conditionally executes text/vision MoE branches, so
        # fast_moe_cold_start can silently produce incorrect execution order.
        vllm_config.compilation_config.fast_moe_cold_start = False


class Gemma3TextModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        import transformers
        from packaging.version import Version

        hf_config = model_config.hf_config
        hf_config.is_causal = not hf_config.use_bidirectional_attention
        # Transformers 5.27+ stores the inclusive radius, vLLM uses an exclusive bound
        if hf_config.use_bidirectional_attention and Version(
            transformers.__version__
        ).release >= (5, 27):
            hf_config.sliding_window += 1


class MuseGlimmerAttentionConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            return

        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        attention_config = vllm_config.attention_config
        if (
            rocm_aiter_ops.is_mha_enabled()
            and attention_config.backend is None
            and not attention_config.backend_per_kind
        ):
            attention_config.backend = AttentionBackendEnum.ROCM_AITER_FA


class UnlimitedOCRForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        """Configure Unlimited-OCR attention backends for R-SWA and vision.

        Backend selection — controlled by the standard `--attention-config`
        CLI argument (priority order):

          1. `--attention-config '{"backend": "FLASH_ATTN"}'`
             → FA4 + rswa_mask_mod.  Exact token-level R-SWA.
               `flash_attn_version` is forced to 4 if not already set (R-SWA
               mask_mod requires FA4; FA3 cannot express it).  Raises if FA4 is
               not available on this device.

          2. `--attention-config '{"backend": "FLEX_ATTENTION"}'`
             → FlexAttention R-SWA via Triton block mask.

          3. `--attention-config '{"backend": "TRITON_ATTN"}'`
             → Triton unified attention with an R-SWA decode mask.

          4. `--attention-config '{"backend": "auto"}'` (or omitted)
             → Auto-detect: FA4 if available (H20/H100 SM90), else TritonAttention.

        Regardless of backend, prefix caching is disabled for this model: R-SWA
        decode-phase KV is not a pure causal function of the prefix (so decode
        blocks are not reusable), and single-turn image-led OCR prompts rarely
        hit the prefix cache.

        Example — force FlexAttention even on a machine with FA4::

            vllm serve baidu/Unlimited-OCR \\
                --attention-config '{"backend": "FLEX_ATTENTION"}'
        """
        from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if getattr(vllm_config.model_config.hf_text_config, "unlimited_ocr2", False):
            UnlimitedOCRForCausalLMConfig._configure_v2(vllm_config)
            return

        attn_config = vllm_config.attention_config
        fa4_available = is_fa_version_supported(4)

        # ── step 1: resolve backend ─────────────────────────────────────────
        # None means the user did not explicitly specify a backend; auto-select.
        if attn_config.backend is None:
            attn_config.backend = (
                AttentionBackendEnum.FLASH_ATTN
                if fa4_available
                else AttentionBackendEnum.TRITON_ATTN
            )
            logger.info(
                "Unlimited-OCR: auto-selected attention backend=%s (fa4_available=%s).",
                attn_config.backend.value,
                fa4_available,
            )

        # ── step 2: configure the chosen backend ────────────────────────────
        if attn_config.backend == AttentionBackendEnum.FLASH_ATTN:
            if not fa4_available:
                raise RuntimeError(
                    "Unlimited-OCR: --attention-config backend=FLASH_ATTN "
                    "requires FA4 (rswa_mask_mod), but FA4 is not available on "
                    "this device/installation. Use backend=TRITON_ATTN or "
                    "FLEX_ATTENTION, or upgrade vllm-flash-attn."
                )
            # On SM90 (H20), the default FA version is FA3 regardless of FA4
            # availability (FA4 is only auto-upgraded when head_size > 256).
            # The R-SWA mask_mod requires FA4, so force the version globally.
            if attn_config.flash_attn_version is None:
                attn_config.flash_attn_version = 4
            elif attn_config.flash_attn_version < 4:
                logger.warning(
                    "Unlimited-OCR: flash_attn_version=%d cannot express the "
                    "R-SWA mask_mod; upgrading to 4.",
                    attn_config.flash_attn_version,
                )
                attn_config.flash_attn_version = 4
            logger.info(
                "Unlimited-OCR: FlashAttention FA%d + rswa_mask_mod — exact R-SWA.",
                attn_config.flash_attn_version,
            )

        elif attn_config.backend == AttentionBackendEnum.TRITON_ATTN:
            logger.info(
                "Unlimited-OCR: TritonAttention — R-SWA via unified attention mask."
            )

        elif attn_config.backend == AttentionBackendEnum.FLEX_ATTENTION:
            logger.info(
                "Unlimited-OCR: FlexAttention — R-SWA via Triton block mask%s.",
                ""
                if not fa4_available
                else (
                    " (FA4 available but not used; pass backend=FLASH_ATTN to upgrade)"
                ),
            )

        else:
            raise ValueError(
                f"Unlimited-OCR: unsupported attention backend "
                f"{attn_config.backend!r} for R-SWA. "
                "Use FLASH_ATTN (FA4), TRITON_ATTN or FLEX_ATTENTION."
            )

        # R-SWA windows the *generated* tokens, so a decode-token's KV is not a
        # pure causal function of the prefix and cannot be safely reused across
        # requests via prefix caching. Only the prompt/image prefix is cacheable,
        # but OCR is single-turn with image-led prompts that rarely share a
        # prefix, so prefix caching brings little benefit while complicating the
        # KV cache manager. Disable it for this model.
        cache_config = vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            cache_config.enable_prefix_caching = False
            logger.info(
                "Unlimited-OCR: disabling prefix caching (R-SWA decode KV is not "
                "cacheable, and single-turn image-led prompts rarely hit the "
                "prefix cache)."
            )

        UnlimitedOCRForCausalLMConfig._configure_vision(vllm_config)

    @staticmethod
    def _configure_vision(vllm_config: "VllmConfig") -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        mm_config = getattr(vllm_config.model_config, "multimodal_config", None)
        if mm_config is not None:
            if mm_config.mm_encoder_attn_backend is None:
                mm_config.mm_encoder_attn_backend = AttentionBackendEnum.FLASH_ATTN
            elif mm_config.mm_encoder_attn_backend == AttentionBackendEnum.FLASHINFER:
                logger.warning(
                    "Unlimited-OCR: FlashInfer is not supported for the vision "
                    "encoder (the CLIP stage runs full attention without "
                    "cu_seqlens); falling back to FlashAttention."
                )
                mm_config.mm_encoder_attn_backend = AttentionBackendEnum.FLASH_ATTN

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        text_config = model_config.hf_config.text_config
        text_config.architectures = ["DeepseekV2ForCausalLM"]
        sparse = getattr(model_config.hf_config, "sparse_attention_config", None)
        if sparse is not None:
            required = {
                "training_stage": "dash",
                "dash_stage0": "head_cls",
                "sparse_main_rope_mode": "page2d",
                "sparse_rope_mode": "page2d",
                "sparse_rope_page_span": 0,
                "use_sparse_attention": True,
                "image_bucket_constraint": True,
                "dash_image_only": True,
            }
            for key, value in required.items():
                if sparse.get(key) != value:
                    raise ValueError(f"Unlimited-OCR-2 requires {key}={value!r}")
            if (
                sparse.get("sparse_attention_freq")
                != [1] * text_config.num_hidden_layers
            ):
                raise ValueError("Unlimited-OCR-2 requires DASH in every decoder layer")
            if (
                sparse["sparse_index_dim"]
                != text_config.hidden_size // text_config.num_attention_heads
            ):
                raise ValueError("Unlimited-OCR-2 requires index_dim == head_dim")
            if sparse["dash_sigma"] <= 0 or sparse["dash_topk_blocks"] <= 0:
                raise ValueError("Unlimited-OCR-2 requires positive sigma and top-K")
            # Token/page RoPE plus two DASH cache metadata channels.
            pairs = sparse.get("sparse_rope_page_pairs", 1)
            text_config.mrope_section = [
                sparse["sparse_index_dim"] // 2 - pairs,
                pairs,
                0,
                0,
            ]
            text_config.architectures = ["UnlimitedOCR2TextForCausalLM"]
            text_config.unlimited_ocr2 = True
            text_config.sparse_attention_config = sparse
            window = sparse["sparse_local_block"] * sparse["sparse_block_size"]
            requested = getattr(model_config.hf_config, "rswa_window", None)
            if requested not in (None, 0, window):
                raise ValueError(
                    f"Unlimited-OCR-2 requires rswa_window={window} or 0 (full KV)"
                )
            model_config.hf_config.rswa_window = None if requested == 0 else window
            text_config.rswa_window = model_config.hf_config.rswa_window
            model_config.model_arch_config.rswa_window = text_config.rswa_window
            return
        if getattr(model_config.hf_config, "rswa_window", None) is None:
            model_config.hf_config.rswa_window = 128
        # Propagate rswa_window to text_config so that DeepseekAttention (which
        # receives text_config as its vllm_config.model_config.hf_config via
        # init_vllm_registered_model) can read it and create RSWAAttention.
        rswa_window = model_config.hf_config.rswa_window
        text_config.rswa_window = rswa_window

    @staticmethod
    def _configure_v2(vllm_config: "VllmConfig") -> None:
        from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
        from vllm.config.compilation import CompilationMode, CUDAGraphMode
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        # Generic JIT warmup submits text-only requests, which DASH cannot use.
        vllm_config.kernel_config.enable_jit_warmup = False
        if vllm_config.cache_config.enable_extensible_kv_cache:
            logger.warning(
                "Unlimited-OCR-2 does not support the extensible KV cache; "
                "turning it off."
            )
        vllm_config.cache_config.enable_extensible_kv_cache = False
        compilation = vllm_config.compilation_config
        breakable = is_breakable_cudagraph_enabled()
        if not vllm_config.model_config.enforce_eager:
            if compilation.mode:
                raise ValueError("Unlimited-OCR-2 currently requires compile mode NONE")
            compilation.mode = CompilationMode.NONE
            if config_utils.is_runtime_default(compilation.cudagraph_mode):
                compilation.cudagraph_mode = (
                    CUDAGraphMode.FULL_AND_PIECEWISE
                    if breakable
                    else CUDAGraphMode.FULL_DECODE_ONLY
                )
            allowed_modes = {CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY}
            if breakable:
                allowed_modes.update(
                    {CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE}
                )
            if compilation.cudagraph_mode not in allowed_modes:
                raise ValueError(
                    "Unlimited-OCR-2 prefill graphs require "
                    "VLLM_USE_BREAKABLE_CUDAGRAPH=1 and mode "
                    "PIECEWISE or FULL_AND_PIECEWISE; full prefill graphs "
                    "are not supported"
                )
        parallel = vllm_config.parallel_config
        unsupported = {
            "pipeline parallelism": parallel.pipeline_parallel_size != 1,
            "context parallelism": (
                parallel.decode_context_parallel_size != 1
                or parallel.prefill_context_parallel_size != 1
            ),
            "dual batch overlap": parallel.enable_dbo,
            "LoRA": vllm_config.lora_config is not None,
            "speculative decoding": vllm_config.speculative_config is not None,
            "quantized weights": vllm_config.model_config.quantization is not None,
            "non-default KV dtype": vllm_config.cache_config.cache_dtype != "auto",
            "KV transfer": vllm_config.kv_transfer_config is not None,
        }
        for feature, enabled in unsupported.items():
            if enabled:
                raise ValueError(f"Unlimited-OCR-2 does not support {feature}")
        vllm_config.cache_config.enable_prefix_caching = False
        backend = vllm_config.attention_config.backend or (
            AttentionBackendEnum.ROCM_AITER_FA
            if current_platform.is_rocm()
            else AttentionBackendEnum.FLASH_ATTN
        )
        if backend not in (
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.FLASHINFER,
            AttentionBackendEnum.ROCM_AITER_FA,
        ):
            raise ValueError(
                "Unlimited-OCR-2 supports FLASH_ATTN, FLASHINFER or ROCM_AITER_FA"
            )
        text_config = vllm_config.model_config.hf_config.text_config
        text_config.unlimited_ocr2_attention_backend = backend.name
        if backend == AttentionBackendEnum.FLASHINFER:
            compilation.cudagraph_num_of_warmups = max(
                1, compilation.cudagraph_num_of_warmups
            )
        # DASH owns sparse selection and compute. Reuse Triton's paged-cache
        # metadata, including R-SWA reclamation, for all compute backends.
        vllm_config.attention_config.backend = AttentionBackendEnum.TRITON_ATTN
        logger.info("Unlimited-OCR-2 DASH compute backend: %s", backend.name)
        mm_config = vllm_config.model_config.multimodal_config
        if (
            current_platform.is_rocm()
            and mm_config is not None
            and mm_config.mm_encoder_attn_backend is None
        ):
            mm_config.mm_encoder_attn_backend = AttentionBackendEnum.ROCM_AITER_FA
        UnlimitedOCRForCausalLMConfig._configure_vision(vllm_config)
        logger.info(
            "Unlimited-OCR-2: output KV window=%s; input KV is retained for DASH.",
            vllm_config.model_config.rswa_window,
        )


class Gemma4Config(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        """Configure attention for heterogeneous head dimensions.

        Gemma4 uses different head dimensions for sliding window vs full attention
        layers. The default FA3 on Hopper cannot handle head_dim > 256.

        Use FA4 for all layers by default, including SM90 with FP8 KV cache, to
        avoid the mixed FA3+FA4 penalty.
        When FA4 is not available, fall back to Triton, or to FlashInfer for a
        plain Gemma4 with an NVFP4 KV cache, which Triton cannot read.
        """
        model_config = vllm_config.model_config
        arch_config = model_config.model_arch_config
        layer_types = getattr(model_config.hf_text_config, "layer_types", None) or []
        head_dims = {
            layer_types[i]: arch_config[i].head_size
            for i in range(min(arch_config.total_num_hidden_layers, len(layer_types)))
        }

        if len(set(head_dims.values())) <= 1:
            return

        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        max_head_dim = max(head_dims.values())

        if (
            not envs.VLLM_BATCH_INVARIANT
            and is_fa_version_supported(4)
            and max_head_dim <= 512
        ):
            if (
                vllm_config.attention_config.flash_attn_version is None
                and vllm_config.attention_config.backend
                in (None, AttentionBackendEnum.FLASH_ATTN)
            ):
                vllm_config.attention_config.flash_attn_version = 4
                logger.info(
                    "Gemma4 model has heterogeneous head dimensions %s. Using FA4 "
                    "for all layers to avoid mixed FA3/FA4 penalty.",
                    head_dims,
                )
        elif current_platform.is_xpu():
            logger.info(
                "Gemma4 model has heterogeneous head dimensions %s. Leaving the "
                "attention backend choice to the XPU platform.",
                head_dims,
            )
        elif vllm_config.attention_config.backend is None:
            backend = AttentionBackendEnum.TRITON_ATTN
            if (
                vllm_config.cache_config.cache_dtype == "nvfp4"
                and MODELS_CONFIG_MAP.get(model_config.architecture)
                in (Gemma4Config, Gemma4ForConditionalGenerationConfig)
            ):
                backend = AttentionBackendEnum.FLASHINFER
            vllm_config.attention_config.backend = backend
            logger.info(
                "Gemma4 model has heterogeneous head dimensions "
                "%s. FA4 is unavailable for this configuration, forcing %s backend.",
                head_dims,
                backend.name,
            )


class Gemma4ForConditionalGenerationConfig(Gemma4Config):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        if getattr(model_config.hf_config, "vision_config", None) is None:
            raise ValueError(
                f"The Gemma 4 checkpoint {model_config.model!r} has no vision tower "
                "(`vision_config` is null), so it cannot be loaded as "
                "Gemma4ForConditionalGeneration. To load its text-only model, pass "
                """`--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}'`."""
            )


class EmbeddingGemma2ModelConfig(Gemma4Config):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # Trained with Matryoshka Representation Learning (see the model card),
        # but the published configs don't declare the supported dimensions.
        # Only fill in the default; keep explicit settings such as overrides.
        hf_config = model_config.hf_config
        if not hasattr(hf_config, "matryoshka_dimensions") and not hasattr(
            hf_config, "is_matryoshka"
        ):
            hf_config.matryoshka_dimensions = [128, 256, 512, 768]

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Gemma4Config.verify_and_update_config(vllm_config)
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        attn_config = vllm_config.attention_config
        if attn_config.backend is None:
            attn_config.backend = AttentionBackendEnum.TRITON_ATTN
            logger.info(
                "EmbeddingGemma2: attention backend not specified; defaulting to "
                "TRITON_ATTN (validated backend for heterogeneous head dimensions)."
            )
        else:
            logger.info(
                "EmbeddingGemma2: using attention backend %s", attn_config.backend
            )

        model_config = vllm_config.model_config
        if model_config.max_model_len > 8192 and getattr(
            model_config, "original_max_model_len", None
        ) in (None, -1):
            model_config.max_model_len = 8192


@config_utils.config
class DiffusionGemmaDiffusionOptions(DiffusionModelOptions):
    """DiffusionGemma `DiffusionConfig.model_options`. Unset options are read
    from the model's generation_config.json."""

    t_min: float | None = None
    """Temperature at the last denoising step."""

    t_max: float | None = None
    """Temperature at the first denoising step."""

    entropy_bound: float | None = Field(default=None, gt=0)
    """Entropy budget for the EntropyBound sampler."""

    confidence_threshold: float | None = None
    """Confidence above which a position is committed."""

    stability_threshold: int | None = Field(default=None, ge=0)
    """Number of previous steps a prediction must match before it is
    committed."""


class DiffusionGemmaModelForBlockDiffusionConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Set up the diffusion config and defaults for DiffusionGemma.

        Auto-creates DiffusionConfig from the HF config when the user
        didn't pass `--diffusion-config`. Diffusion sampling params are
        read straight from generation_config.json at sampler-build time
        (see DiffusionGemma's custom_sampler), not injected here.
        """
        from vllm.platforms import current_platform
        from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        attention_config = vllm_config.attention_config
        mm_config = vllm_config.model_config.multimodal_config
        if (
            attention_config.backend is None
            and attention_config.use_trtllm_attention is not False
            and (mm_config is None or mm_config.language_model_only)
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and has_flashinfer()
            and supports_trtllm_attention(is_prefill=True)
        ):
            attention_config.backend = AttentionBackendEnum.FLASHINFER
            logger.info(
                "DiffusionGemma: defaulting to FlashInfer TRTLLM-Gen attention "
                "for text-only serving on an SM100-family GPU."
            )

        Gemma4Config.verify_and_update_config(vllm_config)

        if attention_config.backend == AttentionBackendEnum.FLASHINFER:
            from vllm.v1.kv_cache_interface import get_kv_quant_mode

            if attention_config.use_trtllm_attention is False or not (
                has_flashinfer() and supports_trtllm_attention(is_prefill=True)
            ):
                raise ValueError(
                    "DiffusionGemma on FlashInfer requires the TRTLLM-Gen context "
                    "kernel. Use --attention-backend TRITON_ATTN (or FLASH_ATTN on "
                    "Hopper) instead."
                )
            if get_kv_quant_mode(vllm_config.cache_config.cache_dtype).is_nvfp4:
                raise ValueError(
                    "DiffusionGemma on FlashInfer does not support an NVFP4 KV "
                    "cache yet."
                )
            if vllm_config.compilation_config.pass_config.fuse_attn_quant:
                raise ValueError(
                    "DiffusionGemma on FlashInfer does not support quantized "
                    "attention output (fuse_attn_quant) yet."
                )
            if vllm_config.parallel_config.decode_context_parallel_size > 1:
                raise ValueError(
                    "DiffusionGemma on FlashInfer does not support decode context "
                    "parallelism yet."
                )
            attention_config.use_trtllm_attention = True

        if attention_config.backend is None and not attention_config.use_non_causal:
            # Only the sm_100 default backend order reads this flag (it puts
            # FlashInfer first for causal models). Elsewhere Gemma4Config above
            # keeps FlashInfer out: FA4 on every layer, else TRITON_ATTN.
            attention_config.use_non_causal = True
            logger.info(
                "DiffusionGemma mixes causal and bidirectional attention in "
                "one batch; setting use_non_causal=True so the default backend "
                "order prefers FlashAttention over FlashInfer."
            )

        # Auto-create DiffusionConfig from HF config if not provided.
        canvas_length = getattr(
            vllm_config.model_config.hf_config, "canvas_length", 256
        )
        if vllm_config.diffusion_config is None:
            vllm_config.diffusion_config = DiffusionConfig(canvas_length=canvas_length)
        elif vllm_config.diffusion_config.canvas_length is None:
            vllm_config.diffusion_config.canvas_length = canvas_length
        _parse_diffusion_model_options(vllm_config, DiffusionGemmaDiffusionOptions)

        # The diffusion sampler materializes [num_seqs, canvas_length, vocab]
        # fp32 transients, so concurrency is memory-bound (>8 OOMs a single H200).
        # Default to 8 when the user didn't pass --max-num-seqs.
        # We can't see the original None here (the engine already filled a generic
        # default), so use >= DEFAULT_MAX_NUM_SEQS as a proxy, (the default is much
        # larger than any deliberate value for this model)
        from vllm.config.scheduler import SchedulerConfig

        sc = vllm_config.scheduler_config
        if sc is not None and sc.max_num_seqs >= SchedulerConfig.DEFAULT_MAX_NUM_SEQS:
            sc.max_num_seqs = 8

        # Remove the model's generation_config.json cap on max_new_tokens
        # (256) so DiffusionGemma behaves like every other model: no
        # server-wide limit, each request controls its own output length
        # via max_tokens.  Setting to None causes get_diff_sampling_param
        # to skip this key entirely.
        model_config = vllm_config.model_config
        if "max_new_tokens" not in model_config.override_generation_config:
            model_config.override_generation_config["max_new_tokens"] = None
            logger.info(
                "DiffusionGemma: removing server-wide max_new_tokens cap "
                "from generation_config.json (use "
                "--override-generation-config to set a custom limit).",
            )


def _indexer_sparse_logits_supported(vllm_config: "VllmConfig") -> bool:
    """Whether to enable candidate-only indexer scoring by default."""
    from vllm.platforms import current_platform

    hf_config = vllm_config.model_config.hf_text_config
    block = getattr(hf_config, "candidate_block_size", 0)
    topk_blocks = getattr(hf_config, "candidate_topk_blocks", 0)
    parallel = vllm_config.parallel_config
    if (
        block <= 0
        or topk_blocks <= 0
        or not current_platform.is_cuda()
        or parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
    ):
        return False
    if current_platform.is_device_capability_family(90):
        return True
    topk_backend = vllm_config.kernel_config.sparse_indexer_topk_backend
    if not current_platform.is_device_capability_family(100) or topk_backend not in (
        "auto",
        "deep_select",
    ):
        return False
    from vllm.model_executor.kernels.attention.dsa.sparse_mqa_logits import (
        check_deep_select_layout,
        has_deep_select,
        pick_sparse_block_kv,
    )
    from vllm.utils.deep_gemm import has_deep_gemm_sparse_mqa

    if not (has_deep_gemm_sparse_mqa() and has_deep_select()):
        return False
    try:
        pick_sparse_block_kv(block)
        check_deep_select_layout(
            topk_blocks * block, getattr(hf_config, "index_topk", 0)
        )
    except ValueError:
        return False
    return True


@config_utils.config
class NemotronDiffusionOptions(DiffusionModelOptions):
    """Nemotron Labs Diffusion `DiffusionConfig.model_options`."""

    temperature: float | None = Field(default=None, ge=0)
    """Default sampling temperature; explicit request temperatures take
    precedence. 0 means greedy. If unset, the model's generation defaults
    apply."""

    selection_policy: (
        Literal["low_confidence", "leftmost", "confidence_threshold"] | None
    ) = None
    """Which masked positions to unmask each denoising step.
    `low_confidence`: the most confident predictions first (LLaDA),
    top-k per step with k from the even transfer schedule.
    `leftmost`: strictly left-to-right.
    `confidence_threshold`: unmask every position whose chosen-token
    probability exceeds `confidence_threshold` (always at least the single
    most confident one, so each step makes progress).
    If not set, read from the model's generation_config.json
    (`diffusion_selection_policy`), defaulting to `confidence_threshold`."""

    confidence_threshold: float | None = Field(default=None, gt=0, lt=1)
    """Probability threshold for `selection_policy="confidence_threshold"`.
    If not set, read from the model's generation_config.json
    (`diffusion_confidence_threshold`), defaulting to 0.9."""


class NemotronLabsDiffusionForBlockDiffusionConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Set up the diffusion config and defaults for the Nemotron
        Ministral masked block-diffusion LM.

        Auto-creates DiffusionConfig from the HF config (canvas_length ==
        block_size) when the user didn't pass `--diffusion-config`.
        `max_denoising_steps` defaults to `canvas_length` at
        sampler-build time when generation_config.json doesn't provide it.
        """
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        model_config = vllm_config.model_config
        if not model_config.is_diffusion:
            if vllm_config.diffusion_config is not None:
                raise ValueError(
                    "Nemotron AR mode cannot be combined with --diffusion-config."
                )
            if "max_new_tokens" not in model_config.override_generation_config:
                model_config.override_generation_config["max_new_tokens"] = None
            return

        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "Nemotron Labs Diffusion supports pipeline parallelism only in "
                "AR mode; use PP=1 for diffusion mode."
            )

        attention_config = vllm_config.attention_config
        if attention_config.backend == AttentionBackendEnum.FLASHINFER:
            raise ValueError(
                "FlashInfer does not support the Nemotron DLM's mixed "
                "causal/bidirectional attention. Use --attention-backend "
                "FLASH_ATTN or TRITON_ATTN instead."
            )
        if attention_config.backend is None:
            attention_config.backend = AttentionBackendEnum.TRITON_ATTN
            logger.info("Nemotron Labs Diffusion defaults to TRITON_ATTN.")
        elif attention_config.backend == AttentionBackendEnum.FLASH_ATTN:
            if attention_config.flash_attn_version not in (None, 4):
                raise ValueError(
                    "Nemotron Labs Diffusion requires FA4 for per-sequence "
                    "causal attention; use FA4 or TRITON_ATTN."
                )
            attention_config.flash_attn_version = 4

        # Auto-create DiffusionConfig from HF config if not provided; a
        # user config passed just to set e.g. temperature backfills
        # canvas_length from the HF config.
        hf_config = vllm_config.model_config.hf_config
        if vllm_config.diffusion_config is None:
            vllm_config.diffusion_config = DiffusionConfig(
                canvas_length=getattr(hf_config, "canvas_length", 32),
            )
        elif vllm_config.diffusion_config.canvas_length is None:
            vllm_config.diffusion_config.canvas_length = getattr(
                hf_config, "canvas_length", 32
            )
        options = _parse_diffusion_model_options(vllm_config, NemotronDiffusionOptions)

        # Use the ordinary generation defaults; explicit request temperatures
        # always take precedence over this compatibility setting.
        if options.temperature is not None:
            model_config.override_generation_config.setdefault(
                "temperature", options.temperature
            )

        # The diffusion sampler materializes [num_seqs, canvas_length, vocab]
        # fp32 transients, so cap concurrency when the user didn't pass
        # --max-num-seqs (same policy as DiffusionGemma).
        from vllm.config.scheduler import SchedulerConfig

        sc = vllm_config.scheduler_config
        if sc is not None and sc.max_num_seqs >= SchedulerConfig.DEFAULT_MAX_NUM_SEQS:
            sc.max_num_seqs = 8

        # Remove any generation_config.json cap on max_new_tokens so each
        # request controls its own output length via max_tokens.
        model_config = vllm_config.model_config
        if "max_new_tokens" not in model_config.override_generation_config:
            model_config.override_generation_config["max_new_tokens"] = None


class DeepseekV4ForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # indexer_sparse_logits=None (default): enable the sparse-logits
        # indexer wherever it is supported; True / False are kept as given.
        attention_config = vllm_config.attention_config
        if attention_config.indexer_sparse_logits is None:
            attention_config.indexer_sparse_logits = _indexer_sparse_logits_supported(
                vllm_config
            )
        _set_deepseek_indexer_logits_dtype(vllm_config)

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        quant_config = getattr(model_config.hf_config, "quantization_config", None)
        if quant_config is not None and quant_config.get("quant_method") == "fp8":
            model_type = getattr(model_config.hf_config, "model_type", None)
            if model_type in ("deepseek_v4", "deepseek_v41"):
                model_config.hf_config.quantization_config["quant_method"] = (
                    "deepseek_v4_fp8"
                )

        hf_text_quant_config = getattr(
            model_config.hf_text_config, "quantization_config", None
        )
        if (
            hf_text_quant_config is not None
            and hf_text_quant_config.get("quant_method") == "fp8"
        ):
            model_type = getattr(model_config.hf_text_config, "model_type", None)
            if model_type in ("deepseek_v4", "deepseek_v41"):
                model_config.hf_text_config.quantization_config["quant_method"] = (
                    "deepseek_v4_fp8"
                )


ERGO_STRICT_THINKING = (
    "vllm.models.ergo.strict_thinking:ErgoStrictThinkingLogitsProcessor"
)


class ErgoForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # Ergo is served with strict thinking; it reads the Ergo tokenizer.
        if model_config.skip_tokenizer_init or model_config.tokenizer_mode != "ergo":
            return
        processors = list(model_config.logits_processors or [])
        if ERGO_STRICT_THINKING not in processors:
            model_config.logits_processors = [*processors, ERGO_STRICT_THINKING]


class KimiK3ForConditionalGenerationConfig(VerifyAndUpdateConfig):
    """Route MXFP4-checkpointed Kimi-K3 MoE experts to the MXFP4 interface.

    Kimi-K3 ships its routed experts as compressed-tensors
    `mxfp4-pack-quantized` (`quant_method="compressed-tensors"`), which
    lands them on `CompressedTensorsW4A4Mxfp4MoEMethod` and its narrow kernel
    selection. Rewriting `quant_method` to `"mxfp4"` selects `Mxfp4Config`
    (hence `Mxfp4MoEMethod`) with its full backend set, while any non-MXFP4
    checkpoint is left untouched. Covers both the main model and the MTP draft.

    `model_arch_config.quantization_config` is a separate dict, snapshotted in
    `ModelConfig.__init__` before this hook runs, and it is what
    `_verify_quantization` reads when resolving the quant method. Patch it
    alongside the hf configs so the rewrite lands before resolution; otherwise
    the main model still resolves to compressed-tensors.
    """

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        for cfg in (
            model_config.hf_config,
            model_config.hf_text_config,
            model_config.model_arch_config,
        ):
            quant_config = getattr(cfg, "quantization_config", None)
            if (
                isinstance(quant_config, dict)
                and quant_config.get("quant_method") == "compressed-tensors"
                and quant_config.get("format") == "mxfp4-pack-quantized"
            ):
                quant_config["quant_method"] = "mxfp4"

    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Default the kv-cache dtype when the text backbone carries DSA:
        per-tensor fp8 for FLASHINFER_MLA_SPARSE, the default on SM10x, and
        "fp8_ds_mla" otherwise."""
        hf_config = vllm_config.model_config.hf_config
        # Multimodal composite configs carry dsa_config on text_config;
        # text-only models have it at the top level.
        hf_text_config = getattr(hf_config, "text_config", hf_config)
        if getattr(hf_text_config, "dsa_config", None) is None:
            return
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        cache_config = vllm_config.cache_config
        backend = vllm_config.attention_config.backend
        if backend == AttentionBackendEnum.FLASHINFER_MLA_SPARSE or (
            backend is None
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
        ):
            # FlashInfer reads per-tensor fp8 MLA rows, not the ds_mla formats.
            if cache_config.cache_dtype == "auto":
                cache_config.cache_dtype = "fp8_e4m3"
        elif cache_config.cache_dtype == "auto" or cache_config.cache_dtype.startswith(
            "fp8"
        ):
            cache_config.cache_dtype = "fp8_ds_mla"
        if vllm_config.speculative_config is not None:
            from vllm.models.kimi_k3.nvidia.dense_draft import configure_dense_draft

            configure_dense_draft(vllm_config.speculative_config, hf_text_config)


class EkaV1ForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        attention_config = vllm_config.attention_config
        if (
            (current_platform.is_cuda() or current_platform.is_rocm())
            and attention_config.backend is None
            and not attention_config.backend_per_kind
        ):
            # MLACommonBackend.get_supported_head_sizes() includes 320, which
            # FlashMLA, FlashInferMLA, CutlassMLA (D_latent=512), and
            # ROCM_AITER_MLA inherit even though their decode kernels assume
            # kv_lora_rank=512 (head_size=576). Eka uses 256 + 64 = 320, which
            # TRITON_MLA supports directly.
            attention_config.backend = AttentionBackendEnum.TRITON_MLA


class Inkling2Config(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from vllm.models.inkling2.quant_config import load_inkling2_quant_config

        load_inkling2_quant_config(model_config)


class HrmTextForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # The prompt attends bidirectionally during prefill, so its KV is not a
        # causal function of the prefix.
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config.enable_chunked_prefill:
            logger.info("HRM-Text: disabling chunked prefill (non-causal prefill).")
            scheduler_config.enable_chunked_prefill = False
        # As EngineArgs does with chunked prefill off, raise the step budget to
        # --max-model-len so a full prompt fits in one step.
        max_model_len = vllm_config.model_config.max_model_len
        if scheduler_config.max_num_batched_tokens < max_model_len:
            logger.info(
                "HRM-Text: raising max_num_batched_tokens from %d to %d: each "
                "prompt is prefilled in one step.",
                scheduler_config.max_num_batched_tokens,
                max_model_len,
            )
            scheduler_config.max_num_batched_tokens = max_model_len
        if vllm_config.cache_config.enable_prefix_caching:
            logger.info("HRM-Text: disabling prefix caching (non-causal prefill).")
            vllm_config.cache_config.enable_prefix_caching = False


class GptOssForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        quant_config = getattr(model_config.hf_config, "quantization_config", None)
        if quant_config is not None and quant_config.get("quant_method") == "mxfp4":
            model_config.hf_config.quantization_config["quant_method"] = "gpt_oss_mxfp4"

        hf_text_quant_config = getattr(
            model_config.hf_text_config, "quantization_config", None
        )
        if (
            hf_text_quant_config is not None
            and hf_text_quant_config.get("quant_method") == "mxfp4"
        ):
            model_config.hf_text_config.quantization_config["quant_method"] = (
                "gpt_oss_mxfp4"
            )

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        structured_outputs_config = vllm_config.structured_outputs_config
        if structured_outputs_config.reasoning_parser == "":
            structured_outputs_config.reasoning_parser = "openai_gptoss"

        # Increase the max capture size from 512 to 1024 for performance.
        # NOTE(woosuk): This will increase the number of CUDA graphs
        # from 67 to 83.
        from vllm.platforms import current_platform

        compilation_config = vllm_config.compilation_config
        # Only override when the user has not set any capture size, and not on
        # SM100, whose defaults are already wider.
        if all(
            getattr(compilation_config, name) is None
            for name in (
                "cudagraph_capture_sizes",
                "max_cudagraph_capture_size",
                "prefill_cudagraph_capture_token_sizes",
                "max_prefill_cudagraph_capture_tokens",
                "decode_cudagraph_capture_request_sizes",
                "max_decode_cudagraph_capture_requests",
            )
        ) and not current_platform.is_device_capability_family(100):
            # Cover every target decode query length as the legacy 1024-token cap
            # does. Data parallelism turns dynamic speculative decoding off later.
            query_lens = (
                vllm_config.get_decode_cudagraph_query_lens(
                    vllm_config.uniform_decode_query_len
                )
                if vllm_config.parallel_config.data_parallel_size == 1
                else [vllm_config.uniform_decode_query_len]
            )
            # The token sizes the legacy 1024-token cap captures.
            max_tokens = min(vllm_config.scheduler_config.max_num_batched_tokens, 1024)
            sizes = {1, 2, 4, *range(8, 256, 8), *range(256, 1024, 16)}
            compilation_config.prefill_cudagraph_capture_token_sizes = sorted(
                {s for s in sizes if s < max_tokens} | {max_tokens}
            )
            compilation_config.max_decode_cudagraph_capture_requests = 1024 // min(
                query_lens
            )
            logger.info(
                "Overriding max cuda graph capture size to %d for performance.", 1024
            )


class GteNewModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config

        # `NewConfig` is the remote-code config, `GteConfig` the native one.
        assert config.__class__.__name__ in ("NewConfig", "GteConfig")
        assert config.hidden_act == "gelu"

        config.hidden_act = "geglu"

        if getattr(config, "position_embedding_type", None) is None:
            config.position_embedding_type = "rope"

        head_dim = config.hidden_size // config.num_attention_heads
        rotary_dim = getattr(config, "rotary_emb_dim", head_dim)
        config.rope_parameters["partial_rotary_factor"] = rotary_dim / head_dim
        config.rotary_kwargs = {
            "head_size": head_dim,
            "max_position": config.max_position_embeddings,
            "rope_parameters": config.rope_parameters,
        }


class HybridAttentionMambaModelConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Perform early validation and setup for hybrid attention/mamba models.

        Block size alignment with mamba page sizes is handled later by
        Platform.update_block_size_for_backend(), which runs after model
        layers are constructed and the attention backend is known.

        Args:
            vllm_config: vLLM Config

        """
        # Enable FULL_AND_PIECEWISE by default
        MambaModelConfig.verify_and_update_config(vllm_config)


class JinaForRankingConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        model_config.hf_config.embedding_size = 512


class JinaRobertaModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config

        if config.position_embedding_type == "rotary":
            assert config.__class__.__name__ == "XLMRobertaFlashConfig"

            head_dim = config.hidden_size // config.num_attention_heads
            max_position = config.max_position_embeddings
            # Jina-embeddings-v3 has max_position_embeddings=8194, which will cause
            # out-of-bound index issue at RoPE for long prompts with torch.compile,
            # because it can't be divided by triton num_warps(default=4 or 8).
            # To deal with this, we increase max_position to multiple of n_warps,
            # so that triton kernel won't hit out-of-bound index in RoPE cache.
            if not model_config.enforce_eager:
                max_position = round_up(max_position, 8)

            rotary_dim = getattr(config, "rotary_emb_dim", head_dim)
            config.rope_parameters["partial_rotary_factor"] = rotary_dim / head_dim

            config.rotary_kwargs = {
                "head_size": head_dim,
                "max_position": max_position,
                "rope_parameters": config.rope_parameters,
            }


class JinaVLForSequenceClassificationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config
        config.num_labels = 1
        config.get_text_config().num_labels = 1
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        if pooler_config.logit_mean is None:
            pooler_config.logit_mean = 2.65


class KananaVDecideModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # The checkpoint reads up to max_length tokens, below
        # max_position_embeddings; an explicit --max-model-len wins.
        if model_config.original_max_model_len is None:
            model_config.max_model_len = min(
                model_config.max_model_len, model_config.hf_config.max_length
            )


class Lfm3VlForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # The checkpoints nest the video processor config in processor_config.json,
        # where the video loader lookup by processor name does not see it.
        mm_config = model_config.multimodal_config
        if mm_config is not None:
            video_kwargs = mm_config.media_io_kwargs.setdefault("video", {})
            video_kwargs.setdefault("video_backend", "qwen3_vl")


class LlamaBidirectionalConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from vllm.config.pooler import SequencePoolingType

        hf_config = model_config.hf_config
        hf_config.is_causal = False

        pooling_type_map: dict[str, SequencePoolingType] = {
            "avg": "MEAN",
            "cls": "CLS",
            "last": "LAST",
        }

        pooling = getattr(hf_config, "pooling", None)
        if pooling is None:
            raise ValueError(
                "This bidirectional model requires a 'pooling' field in its HF "
                "config (one of 'avg', 'cls', 'last'), but none was found. "
                "Unlike the VL variants, no default is assumed here because "
                "silently picking a pooling for an embedding model can produce "
                "wrong embeddings."
            )

        pooling_type = pooling_type_map.get(pooling)
        if pooling_type is None:
            raise ValueError(f"pool_type {pooling!r} not supported")

        assert model_config.pooler_config is not None
        model_config.pooler_config.seq_pooling_type = pooling_type


class LlamaNemotronVLConfig(VerifyAndUpdateConfig):
    """Config handler for LlamaNemotronVL embedding models."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from vllm.config.pooler import SequencePoolingType

        hf_config = model_config.hf_config

        # Set bidirectional attention on the language model config
        hf_config.is_causal = False
        if hasattr(hf_config, "llm_config"):
            hf_config.llm_config.is_causal = False

        if hasattr(hf_config, "vision_config"):
            hf_config.patch_size = hf_config.vision_config.patch_size

        # Set up pooling type
        pooling_type_map: dict[str, SequencePoolingType] = {
            "avg": "MEAN",
            "cls": "CLS",
            "last": "LAST",
        }

        # Get pooling type from config (check both top-level and llm_config)
        pooling = getattr(hf_config, "pooling", None)
        if pooling is None and hasattr(hf_config, "llm_config"):
            pooling = getattr(hf_config.llm_config, "pooling", "avg")

        assert isinstance(pooling, str)

        pooling_type = pooling_type_map.get(pooling)
        if pooling_type is None:
            raise ValueError(f"pool_type {pooling!r} not supported")

        assert model_config.pooler_config is not None
        model_config.pooler_config.seq_pooling_type = pooling_type


class MambaModelConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        """Enable FULL_AND_PIECEWISE cuda graph mode by default (required
        to get good performance for mamba layers in V1).

        Args:
            vllm_config: vLLM Config

        """
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config

        if cache_config.prefix_cache_retention_interval not in (0, None):
            raise ValueError(
                f"prefix_cache_retention_interval "
                f"({cache_config.prefix_cache_retention_interval}) "
                "must be 0 or None for Mamba and hybrid Mamba models."
            )

        if cache_config.enable_prefix_caching:
            # By default, mamba block size will be set to max_model_len (see
            # below). When enabling prefix caching, we align mamba block size
            # to the block size as the basic granularity for prefix caching.
            if cache_config.mamba_block_size is None:
                cache_config.mamba_block_size = cache_config.block_size
        elif cache_config.mamba_block_size is None:
            cache_config.mamba_block_size = model_config.max_model_len


class MiniMaxM3SparseForConditionalGenerationConfig(MiniMaxM3SparseConfig):
    INDEX_CACHE_KEYS = ("use_index_cache", "index_topk_freq", "index_skip_topk_offset")

    @classmethod
    def verify_and_update_model_config(cls, model_config: "ModelConfig") -> None:
        """Reject IndexCache overrides set on the outer VL config, where the
        ROCm text model never reads them."""
        from vllm.platforms import current_platform

        overrides = model_config.hf_overrides
        if not current_platform.is_rocm() or not isinstance(overrides, dict):
            return
        misplaced = [key for key in cls.INDEX_CACHE_KEYS if key in overrides]
        if misplaced:
            suggested = {"text_config": {key: overrides[key] for key in misplaced}}
            raise ValueError(
                "MiniMax-M3 reads IndexCache settings from text_config, so "
                f"top-level {', '.join(misplaced)} would be ignored. Pass them as "
                f"--hf-overrides '{json.dumps(suggested)}'."
            )


class NemotronDecisionConfig(VerifyAndUpdateConfig):
    @staticmethod
    def default_prefix_caching(model_config: "ModelConfig") -> bool | None:
        from .nemotron_block_causal import BlockCausalSpec

        # Without a block-causal read every state token can attend to the
        # question, so there is nothing to share by default. An explicit
        # `--enable-prefix-caching` reads the state as one block whose KV the
        # questions of a state share (`verify_and_update_config`).
        return BlockCausalSpec.from_config(model_config.hf_config) is not None

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from .nemotron_block_causal import BlockCausalSpec
        from .nemotron_packed_layout import (
            ATTENTION_LAYOUT,
            BLOCK_CAUSAL,
            NO_QUESTIONS,
            attention_layout,
            check_read_keys,
        )

        config = model_config.hf_config
        # A read key with a wrong value or spelling stops the server.
        check_read_keys(config)
        block_causal = BlockCausalSpec.from_config(config) is not None
        # The layout says what the state sees; the block-causal read, how the
        # state's tokens see each other. It keeps the state from the questions.
        if block_causal and (layout := attention_layout(config)) != NO_QUESTIONS:
            raise ValueError(
                f"NemotronForDecision reads {BLOCK_CAUSAL} with "
                f"{ATTENTION_LAYOUT} {NO_QUESTIONS}, not {layout}: set "
                f"--hf-overrides.{ATTENTION_LAYOUT} {NO_QUESTIONS}."
            )
        # A block-causal read attends over the KV cache.
        config.is_causal = block_causal
        # The Ministral3 checkpoint keeps its Llama 4 query scaling in RoPE.
        rope = config.rope_parameters
        if (beta := rope.get("llama_4_scaling_beta")) is not None:
            config.llama_4_scaling = {
                "beta": beta,
                "original_max_position_embeddings": rope[
                    "original_max_position_embeddings"
                ],
            }

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from .nemotron_block_causal import BlockCausalSpec
        from .nemotron_packed_layout import (
            ATTENTION_LAYOUT,
            NO_QUESTIONS,
            OWN_QUESTION,
            NemotronPackedReadValidator,
            NemotronPlainReadValidator,
            attention_layout,
            cannot_pack,
        )

        model_config = vllm_config.model_config
        spec = BlockCausalSpec.from_config(model_config.hf_config)
        if spec is None and vllm_config.cache_config.enable_prefix_caching:
            # Prefix caching is off by default without a block-causal read
            # (`default_prefix_caching`), so here it was asked for.
            spec = NemotronDecisionConfig._whole_state_read(vllm_config)
        if spec is not None:
            NemotronDecisionConfig._configure_block_causal(vllm_config, spec)
        else:
            # Every prompt token can attend to the final question and mask.
            vllm_config.cache_config.enable_prefix_caching = False
            vllm_config.scheduler_config.enable_chunked_prefill = False
        layout = attention_layout(model_config.hf_config)
        reason = cannot_pack(vllm_config)
        if reason is None:
            logger.info(
                "NemotronForDecision runs packed reads and reads a request "
                "without a layout as %s %s.",
                ATTENTION_LAYOUT,
                layout,
            )
        elif spec is not None:
            logger.info(
                "NemotronForDecision reads %s %s block-causally, a question a "
                "request: the questions of a state share its KV through the "
                "prefix cache.",
                ATTENTION_LAYOUT,
                layout,
            )
        elif layout == NO_QUESTIONS:
            raise ValueError(
                f"NemotronForDecision cannot run packed reads: {reason}. "
                f"--hf-overrides.{ATTENTION_LAYOUT} {OWN_QUESTION} serves "
                "without them."
            )
        else:
            logger.info("NemotronForDecision does not run packed reads: %s.", reason)
        # A request's segment lengths are checked when it is admitted.
        validator = (
            NemotronPackedReadValidator
            if reason is None
            else NemotronPlainReadValidator
        )
        name = f"{validator.__module__}:{validator.__name__}"
        processors = list(model_config.logits_processors or ())
        if name not in processors:
            model_config.logits_processors = [*processors, name]

    @staticmethod
    def _whole_state_read(vllm_config: "VllmConfig") -> "BlockCausalSpec | None":
        """The read an explicit `--enable-prefix-caching` asks for without a
        block-causal read: `state_sees_no_questions` with the whole state as
        one block (`max_blocks: 1`), whose KV the questions of a state share.
        None, and prefix caching off, for a layout whose state sees a
        question."""
        from .nemotron_block_causal import BlockCausalSpec
        from .nemotron_packed_layout import (
            ATTENTION_LAYOUT,
            BLOCK_CAUSAL,
            NO_QUESTIONS,
            attention_layout,
            state_end_token_id,
        )

        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        layout = attention_layout(hf_config)
        state_end = state_end_token_id(hf_config)
        if layout != NO_QUESTIONS or state_end is None:
            logger.info(
                "NemotronForDecision caches a state only when it reads %s %s, "
                "whose state does not see the question; prefix caching is off.",
                ATTENTION_LAYOUT,
                NO_QUESTIONS,
            )
            return None
        spec = BlockCausalSpec(1, 1, 1, state_end)
        # The engine core and the workers read the read from the config.
        setattr(hf_config, BLOCK_CAUSAL, spec.to_config())
        hf_config.is_causal = True
        # The whole state is one block, computed in one step.
        scheduler_config = vllm_config.scheduler_config
        if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
            logger.info(
                "Raising max_num_batched_tokens from %d to %d: NemotronForDecision "
                "computes a whole state in one step",
                scheduler_config.max_num_batched_tokens,
                model_config.max_model_len,
            )
            scheduler_config.max_num_batched_tokens = model_config.max_model_len
        logger.info(
            "NemotronForDecision caches whole states (--enable-prefix-caching): "
            "%s %s with the state read as one block.",
            ATTENTION_LAYOUT,
            NO_QUESTIONS,
        )
        return spec

    @staticmethod
    def _configure_block_causal(
        vllm_config: "VllmConfig", spec: "BlockCausalSpec"
    ) -> None:
        """Block-causal reads: KV cache, prefix caching of closed blocks, and
        prefill chunks that end on block ends (`BlockCausalScheduler`)."""
        import torch

        from vllm.tokenizers import cached_tokenizer_from_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        from .nemotron_block_causal import BlockCausalSpec, delimiter_token_ids
        from .nemotron_packed_layout import BLOCK_CAUSAL

        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        scheduler_config = vllm_config.scheduler_config
        _configure_decision_scheduler(
            vllm_config,
            ("vllm.v1.core.sched.block_causal_scheduler.BlockCausalScheduler",),
            {
                "--enable-prompt-embeds": model_config.enable_prompt_embeds,
                "sliding_window": getattr(hf_config, "sliding_window", None)
                is not None,
            },
        )
        budget = scheduler_config.max_num_batched_tokens
        if budget < spec.max_block_len:
            raise ValueError(
                f"NemotronForDecision computes a block in one step: "
                f"--max-num-batched-tokens ({budget}) must be at least "
                f"{BLOCK_CAUSAL}.max_block_len ({spec.max_block_len})."
            )
        # One block runs to the state-end token: no delimiter closes it.
        if not spec.delimiter_token_ids and spec.max_blocks > 1:
            tokenizer = cached_tokenizer_from_config(model_config)
            if tokenizer is None:
                raise ValueError(
                    f"{BLOCK_CAUSAL} without delimiter_token_ids needs the tokenizer."
                )
            spec = BlockCausalSpec(
                spec.min_block_len,
                spec.max_block_len,
                spec.max_blocks,
                spec.state_end_token_id,
                frozenset(delimiter_token_ids(tokenizer)),
            )
            # The engine core and the workers read the spec from the config.
            setattr(hf_config, BLOCK_CAUSAL, spec.to_config())

        attention_config = vllm_config.attention_config
        backends = (AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TRITON_ATTN)
        # Check the backend the selector picks for full attention: a per-kind
        # override takes precedence over the global backend.
        backend = attention_config.backend_per_kind.get(
            "full_attention", attention_config.backend
        )
        if backend is None:
            half = model_config.dtype in (torch.float16, torch.bfloat16)
            attention_config.backend = backends[0] if half else backends[1]
        elif backend not in backends:
            raise ValueError(
                "NemotronForDecision block-causal reads need the FLASH_ATTN or "
                f"TRITON_ATTN attention backend, not {backend.name}"
            )
        logger.info(
            "NemotronForDecision reads block-causally: blocks of %d to %d tokens, "
            "at most %d; prefix caching %s, chunked prefill %s.",
            spec.min_block_len,
            spec.max_block_len,
            spec.max_blocks,
            "on" if vllm_config.cache_config.enable_prefix_caching else "off",
            "on" if scheduler_config.enable_chunked_prefill else "off",
        )


class NemotronShortcutConfig(VerifyAndUpdateConfig):
    """Default Nemotron Shortcut EP to `allgather_reducescatter`."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config._all2all_backend_auto_one_sided
            and parallel_config.all2all_backend == "flashinfer_nvlink_one_sided"
        ):
            logger.info_once(
                "Nemotron Shortcut requires every EP rank to see every token, "
                "including with NVFP4 experts. Using 'allgather_reducescatter' "
                "for all2all_backend='auto'."
            )
            parallel_config.all2all_backend = "allgather_reducescatter"


class NemotronHForCausalLMConfig(VerifyAndUpdateConfig):
    DEFAULT_MAMBA_SSM_CACHE_DTYPE: "MambaDType" = "float32"
    """Only `float32` is known to have no accuracy issues by default."""

    @classmethod
    def update_mamba_ssm_cache_dtype(
        cls, *, cache_config: "CacheConfig", hf_config: "PreTrainedConfig"
    ) -> None:
        """Update mamba_ssm_cache_dtype for NemotronH models when set to 'auto'
        (or not explicitly set), to the value specified in the HF config, or to
        `float32` if not specified.
        """
        if cache_config.mamba_ssm_cache_dtype == "auto":
            mamba_ssm_cache_dtype: MambaDType = getattr(
                hf_config, "mamba_ssm_cache_dtype", cls.DEFAULT_MAMBA_SSM_CACHE_DTYPE
            )
            logger.info(
                "Updating mamba_ssm_cache_dtype to '%s' for NemotronH model",
                mamba_ssm_cache_dtype,
            )
            cache_config.mamba_ssm_cache_dtype = mamba_ssm_cache_dtype

    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        cls.update_mamba_ssm_cache_dtype(
            cache_config=vllm_config.cache_config,
            hf_config=vllm_config.model_config.hf_config,
        )


class NemotronHNanoVLV2Config(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        NemotronHForCausalLMConfig.update_mamba_ssm_cache_dtype(
            cache_config=vllm_config.cache_config,
            hf_config=vllm_config.model_config.hf_config.text_config,
        )

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        mm_config = model_config.multimodal_config
        if mm_config is not None:
            video_kwargs = mm_config.media_io_kwargs.setdefault("video", {})
            video_kwargs.setdefault("video_backend", "nemotron_vl")

        # Super VL stores its video frame sizing in the image processor config.
        vision_config = model_config.hf_config.vision_config
        if (
            getattr(vision_config, "video_target_num_patches", None) is None
            and getattr(vision_config, "video_target_img_size", None) is None
        ):
            for key in ("video_target_num_patches", "video_maintain_aspect_ratio"):
                value = model_config.hf_image_processor_config.get(key)
                if value is not None:
                    setattr(vision_config, key, value)


class Nemotron3_5TranscribeForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @classmethod
    def verify_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        NemotronHForCausalLMConfig.update_mamba_ssm_cache_dtype(
            cache_config=vllm_config.cache_config,
            hf_config=vllm_config.model_config.hf_config.text_config,
        )


class NomicBertModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config

        assert config.__class__.__name__ == "NomicBertConfig"
        assert config.activation_function in ["swiglu", "gelu"]
        config.position_embedding_type = getattr(
            config, "position_embedding_type", "rope"
        )

        if config.activation_function == "swiglu":
            config.hidden_act = "silu"
        else:
            config.hidden_act = config.activation_function

        assert config.mlp_fc1_bias == config.mlp_fc2_bias == config.qkv_proj_bias
        config.bias = config.qkv_proj_bias

        assert config.rotary_emb_scale_base is None
        assert not config.rotary_emb_interleaved

        config.layer_norm_eps = config.layer_norm_epsilon
        config.intermediate_size = config.n_inner
        config.hidden_size = config.n_embd
        config.num_hidden_layers = config.n_layer
        model_config.model_arch_config.hidden_size = config.hidden_size
        model_config.model_arch_config.total_num_hidden_layers = (
            config.num_hidden_layers
        )

        head_dim = config.hidden_size // config.num_attention_heads
        max_position_embeddings = getattr(config, "max_position_embeddings", 2048)
        max_trained_positions = getattr(
            config, "max_trained_positions", max_position_embeddings
        )

        rope_parameters = {
            "max_trained_positions": max_trained_positions,
            **(config.rope_parameters or {}),
        }

        config.rotary_kwargs = {
            "head_size": head_dim,
            "max_position": model_config.max_model_len,
            "rope_parameters": rope_parameters,
        }


class Qwen2ForProcessRewardModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        if pooler_config.step_tag_id is None:
            pooler_config.step_tag_id = 151651


class Qwen2ForRewardModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        pooler_config = model_config.pooler_config
        assert pooler_config is not None

        if pooler_config.use_activation is None:
            pooler_config.use_activation = False


class Qwen3ForSequenceClassificationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        config = model_config.hf_config

        is_original_qwen3_reranker = getattr(
            config, "is_original_qwen3_reranker", False
        )

        if not is_original_qwen3_reranker:
            return

        tokens = getattr(config, "classifier_from_token", None)
        assert tokens is not None and len(tokens) == 2, (
            "Try loading the original Qwen3 Reranker?, see: "
            "https://github.com/vllm-project/vllm/tree/main/examples/pooling/score/qwen3_reranker_offline.py"
        )
        text_config = config.get_text_config()
        text_config.method = "from_2_way_softmax"
        text_config.classifier_from_token = tokens


class ShieldGemma2ForImageClassificationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        text_config = hf_config.get_text_config()
        # A logit softcap would make the two-way softmax shortcut inexact.
        if getattr(text_config, "final_logit_softcapping", None) is not None:
            raise ValueError("ShieldGemma 2 does not support final_logit_softcapping")

        # Same Yes/No ids as ShieldGemma2ForImageClassification in transformers.
        text_config.method = "from_2_way_softmax"
        text_config.classifier_from_token = ["No", "Yes"]
        hf_config.num_labels = 1
        text_config.num_labels = 1


class Qwen3VLForSequenceClassificationConfig(Qwen3ForSequenceClassificationConfig):
    pass


class Qwen3_5ForConditionalGenerationConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        """Update mamba_ssm_cache_dtype for Qwen3.5 models when set to 'auto'
        (or not explicitly set), to the value specified in the HF config's
        mamba_ssm_dtype field. Warn if the user explicitly overrides it to a
        different value.
        """
        cache_config = vllm_config.cache_config
        hf_text_config = vllm_config.model_config.hf_text_config
        mamba_ssm_dtype = getattr(hf_text_config, "mamba_ssm_dtype", None)
        if cache_config.mamba_ssm_cache_dtype == "auto":
            if mamba_ssm_dtype is not None:
                cache_config.mamba_ssm_cache_dtype = mamba_ssm_dtype
        elif (
            mamba_ssm_dtype is not None
            and cache_config.mamba_ssm_cache_dtype != mamba_ssm_dtype
        ):
            logger.warning(
                "Qwen3.5 model specifies mamba_ssm_dtype='%s' in its config, "
                "but --mamba-ssm-cache-dtype='%s' was passed. "
                "Using the user-specified value.",
                mamba_ssm_dtype,
                cache_config.mamba_ssm_cache_dtype,
            )


class Qwen3_5ForCausalLMConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)

        # Text-only Qwen3.5 models use one-dimensional positions. Remove the
        # M-RoPE fields inherited from the multimodal configuration.
        hf_text_config = vllm_config.model_config.hf_text_config
        rope_parameters = getattr(hf_text_config, "rope_parameters", None)
        if rope_parameters is not None:
            rope_parameters.pop("mrope_section", None)
            rope_parameters.pop("mrope_interleaved", None)


class Qwen4ExpForConditionalGenerationConfig(Qwen3_5ForConditionalGenerationConfig):
    """Apply the Qwen3.5 hybrid-cache contract to Qwen4Exp.

    M-RoPE is kept under `language_model_only` so the KV layout matches a
    multimodal prefill.
    """

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        from vllm.platforms import current_platform

        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        text_config = vllm_config.model_config.hf_text_config
        if text_config.hc_count <= 1:
            raise ValueError("Qwen4Exp requires hc_count > 1")
        parallel_config = vllm_config.parallel_config
        # MoE SP also enables HC SP without the explicit HC flag.
        if (
            current_platform.is_cuda_alike()
            and parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size != 1
        ):
            raise ValueError("Qwen4Exp MoE SP requires PP=1")

        uses_ple_or_qsa = bool(text_config.ple_layer_ids) or (
            getattr(text_config, "indexer_n_heads", None) is not None
        )
        if uses_ple_or_qsa and (
            parallel_config.enable_dbo or parallel_config.ubatch_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp PLE/QSA does not support dual-batch overlap or microbatching"
            )
        spec_config = vllm_config.speculative_config
        if spec_config is not None:
            supports_aux_spec = (
                current_platform.is_cuda_alike() or current_platform.is_out_of_tree()
            )
            supported_methods = {"mtp", "ngram", "ngram_gpu"}
            if supports_aux_spec:
                supported_methods.update({"dflash", "dspark", "extract_hidden_states"})
            if spec_config.method not in supported_methods:
                raise NotImplementedError(
                    "Qwen4Exp supports only the following speculative decoding "
                    f"methods on this platform: {sorted(supported_methods)}"
                )
        if current_platform.is_cpu():
            from vllm.models.qwen4_exp.cpu.runtime import verify_cpu_config

            verify_cpu_config(vllm_config)


class ColQwen3_5Config(Qwen3_5ForConditionalGenerationConfig):
    """Apply the attention contract declared by a ColQwen3.5 checkpoint."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        configs = {
            id(config): config
            for config in (
                model_config.hf_config,
                model_config.hf_text_config,
            )
        }
        declarations = [
            contract
            for config in configs.values()
            if (contract := getattr(config, "retrieval_attention_contract", None))
            is not None
        ]
        supported = {"causal", "bidirectional"}
        if not declarations:
            raise ValueError(
                "ColQwen3.5 checkpoints must declare "
                "retrieval_attention_contract as 'causal' or 'bidirectional'"
            )
        if (
            any(not isinstance(contract, str) for contract in declarations)
            or any(contract not in supported for contract in declarations)
            or len(set(declarations)) != 1
        ):
            raise ValueError(
                "unsupported or conflicting ColQwen3.5 "
                f"retrieval_attention_contract declarations: {declarations!r}"
            )
        is_causal = declarations[0] == "causal"
        for config in configs.values():
            config.is_causal = is_causal


class OmniEVIEConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        mm_config = model_config.get_multimodal_config()
        if mm_config.mm_encoder_attn_backend not in (
            None,
            AttentionBackendEnum.TORCH_SDPA,
        ):
            raise ValueError("OmniEVIE requires mm_encoder_attn_backend=TORCH_SDPA.")
        if mm_config.mm_encoder_attn_dtype is not None:
            raise ValueError("OmniEVIE does not support mm_encoder_attn_dtype.")
        mm_config.mm_encoder_attn_backend = AttentionBackendEnum.TORCH_SDPA

        hf_config = model_config.hf_config
        # Only the full-attention layers are bidirectional.
        hf_config.is_causal = False
        model_config.hf_text_config.is_causal = False
        hf_config.matryoshka_dimensions = hf_config.head_dims
        hf_config.embedding_size = max(hf_config.head_dims)


class D3ForSequenceClassificationConfig(Qwen3_5ForConditionalGenerationConfig):
    """Apply the contract declared by a Decision 3.0 `decision_config.json`."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        decision = getattr(hf_config, "decision_config", None)
        if not isinstance(decision, dict):
            raise ValueError("Decision 3.0 checkpoints need a decision_config.json")
        if decision.get("format_version") != 1:
            raise ValueError(
                "unsupported decision_config.json format_version "
                f"{decision.get('format_version')!r}; vLLM reads version 1"
            )
        if decision.get("pooling", "last") != "last":
            raise ValueError(
                f"unsupported decision_config.json pooling {decision['pooling']!r}"
            )
        attention_mode = decision.get("attention_mode", "causal")
        if attention_mode not in ("causal", "noncausal_full_attention"):
            raise ValueError(
                f"unsupported decision_config.json attention_mode {attention_mode!r}"
            )
        codes = decision.get("codes")
        token_ids = decision.get("token_ids")
        if not codes or not isinstance(token_ids, list) or len(codes) != len(token_ids):
            raise ValueError(
                "decision_config.json must list one token id per answer code"
            )

        # The full attention layers read the whole prompt in both directions;
        # the Gated DeltaNet layers stay causal.
        is_causal = attention_mode == "causal"
        for config in {
            id(config): config for config in (hf_config, model_config.hf_text_config)
        }.values():
            config.is_causal = is_causal
        # One readout row per answer code.
        hf_config.id2label = dict(enumerate(codes))

        # Probabilities only exist over a question's own options, so the head
        # returns raw code logits unless activation is requested.
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        if pooler_config.use_activation is None:
            pooler_config.use_activation = False


class JevForAudioDecisionConfig(Qwen3_5ForCausalLMConfig):
    """Qwen-Audio-Jev reads its decision heads as one classifier."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        hf_config = model_config.hf_config
        # The choice, noul and score heads, stacked in that order.
        hf_config.num_labels = hf_config.num_decision_logits
        # A question's probabilities are taken over its own rows of the heads,
        # so the classifier returns raw logits unless activation is requested.
        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        if pooler_config.use_activation is None:
            pooler_config.use_activation = False


def _verify_slot_overrides(
    model_config: "ModelConfig", key: str, causal_layer: str, trained_len: int
) -> None:
    served = {
        "attention": {"full_attention": "block_bidirectional", causal_layer: "causal"},
        "readout": "slot_lm",
    }
    hf_config = model_config.hf_config
    overrides = getattr(hf_config, key, None)
    found = dict(overrides) if isinstance(overrides, dict) else {}
    # head_dim sizes the learned "head" readout, which vLLM does not serve.
    found.pop("head_dim", None)
    n_slots = found.pop("n_slots", 256)
    if found != served or type(n_slots) is not int or not 1 <= n_slots <= 256:
        raise ValueError(
            f"unsupported {key} {overrides!r}; vLLM serves "
            f"{served} with 1 to 256 n_slots"
        )
    # The slot read needs the fp32 LM head; an explicit head_dtype wins.
    if getattr(hf_config, "head_dtype", None) is None:
        hf_config.head_dtype = "float32"
    # The checkpoints are trained on prompts far below max_position_embeddings.
    if model_config.original_max_model_len is None:
        model_config.max_model_len = min(model_config.max_model_len, trained_len)


def _configure_decision_scheduler(
    vllm_config: "VllmConfig",
    schedulers: tuple[str, ...],
    model_unsupported: dict[str, object],
) -> None:
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config
    unsupported = {
        "KV transfer connectors": vllm_config.kv_transfer_config,
        "--kv-offloading-size": cache_config.kv_offloading_size is not None,
        "speculative decoding": vllm_config.speculative_config,
        "context parallelism": (
            parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
        ),
        "micro-batching": parallel.use_ubatching,
        "--scheduler-cls": scheduler_config.scheduler_cls not in (None, *schedulers),
        **model_unsupported,
    }
    if features := [name for name, enabled in unsupported.items() if enabled]:
        raise ValueError(
            f"{model_config.architecture} does not support {', '.join(features)}"
        )
    scheduler_config.scheduler_cls = schedulers[0]


def _verify_prefix_lm_serving(
    vllm_config: "VllmConfig",
    model_unsupported: dict[str, object] | None = None,
    segments_backend: "AttentionBackendEnum | None" = None,
) -> None:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    scheduler_config = vllm_config.scheduler_config
    prefix_lm = "vllm.v1.core.sched.prefix_lm_scheduler.PrefixLM"
    _configure_decision_scheduler(
        vllm_config,
        (f"{prefix_lm}Scheduler", f"{prefix_lm}AsyncScheduler"),
        {
            "--prefix-match-unit": (
                cache_config.enable_prefix_caching and cache_config.prefix_match_unit
            ),
            **(model_unsupported or {}),
        },
    )

    # Triton applies PrefixLM ranges in every layer, segments_backend in full attention.
    attention_config = vllm_config.attention_config
    per_kind = attention_config.backend_per_kind
    if attention_config.backend is None:
        if segments_backend is not None:
            per_kind.setdefault("full_attention", segments_backend)
        if per_kind.get("full_attention") in (None, AttentionBackendEnum.TRITON_ATTN):
            attention_config.backend = AttentionBackendEnum.TRITON_ATTN
    backend = per_kind.get("full_attention", attention_config.backend)
    assert backend is not None
    supported = [b for b in (AttentionBackendEnum.TRITON_ATTN, segments_backend) if b]
    if backend not in supported:
        raise ValueError(
            f"{model_config.architecture} needs the "
            f"{' or '.join(b.name for b in supported)} attention backend for "
            f"full attention, not {backend.name}"
        )

    if backend == AttentionBackendEnum.FLASH_ATTN:
        attention_config.flash_attn_version = 4

    # Each prompt is prefilled from its cache hit in one step, or waits.
    scheduler_config.enable_chunked_prefill = False
    scheduler_config.long_prefill_token_threshold = 0
    if scheduler_config.max_num_batched_tokens < model_config.max_model_len:
        logger.info(
            "Raising max_num_batched_tokens from %d to %d: %s prefills each "
            "prompt in one step",
            scheduler_config.max_num_batched_tokens,
            model_config.max_model_len,
            model_config.architecture,
        )
        scheduler_config.max_num_batched_tokens = model_config.max_model_len
    scheduled = scheduler_config.max_num_scheduled_tokens
    if scheduled is not None and scheduled < model_config.max_model_len:
        raise ValueError(
            f"{model_config.architecture} prefills each prompt in one step, "
            f"so --max-num-scheduled-tokens ({scheduled}) must be at least "
            f"--max-model-len ({model_config.max_model_len})"
        )


class Qwen3_5ForSlotDecisionConfig(Qwen3_5ForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        _verify_slot_overrides(
            model_config, "modeling_overrides", "linear_attention", 16384
        )

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        Qwen3_5ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        if cache_config.enable_prefix_caching:
            from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn

            _, gdn = qwen_gdn_linear_attn._resolve_gdn_prefill_backend(vllm_config)
            if gdn != "flashinfer":
                logger.info(
                    "Disabling prefix caching for %s: the %s GDN prefill backend "
                    "exports no mid-prefill Mamba states, which prefix caching "
                    "needs when each prompt is prefilled in one step",
                    model_config.architecture,
                    gdn,
                )
                cache_config.enable_prefix_caching = False
        _verify_prefix_lm_serving(vllm_config)


def _doc_segments_backend(vllm_config: "VllmConfig") -> "AttentionBackendEnum | None":
    import torch

    from vllm.utils.flashinfer import has_flashinfer, supports_trtllm_attention
    from vllm.v1.attention.backends.fa_utils import is_fa_version_supported
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    attention_config = vllm_config.attention_config
    if (
        not current_platform.is_cuda()
        or vllm_config.cache_config.cache_dtype != "auto"
        or vllm_config.model_config.dtype not in (torch.float16, torch.bfloat16)
    ):
        return None
    if (
        current_platform.is_device_capability_family(90)
        and attention_config.flash_attn_version in (None, 4)
        and not envs.VLLM_BATCH_INVARIANT
        and is_fa_version_supported(4)
    ):
        return AttentionBackendEnum.FLASH_ATTN
    if (
        current_platform.is_device_capability_family(100)
        and attention_config.use_trtllm_attention is not False
        and has_flashinfer()
        and supports_trtllm_attention(is_prefill=True)
    ):
        return AttentionBackendEnum.FLASHINFER
    return None


class Gemma4ForSlotDecisionConfig(Gemma4Config):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        _verify_slot_overrides(
            model_config, "baseten_modeling_overrides", "sliding_attention", 131072
        )
        hf_config = model_config.hf_config
        text_config = hf_config.get_text_config()
        if getattr(text_config, "head_dtype", None) is None:
            text_config.head_dtype = hf_config.head_dtype
        else:
            hf_config.head_dtype = text_config.head_dtype

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        scheduler_config = vllm_config.scheduler_config
        # Picks the backend before the Gemma 4 hook, which otherwise picks its own.
        _verify_prefix_lm_serving(
            vllm_config,
            {
                # The sliding layers would join the full-attention group.
                "--disable-hybrid-kv-cache-manager": (
                    scheduler_config.disable_hybrid_kv_cache_manager
                ),
            },
            _doc_segments_backend(vllm_config),
        )
        Gemma4Config.verify_and_update_config(vllm_config)
        # vLLM then raises instead of turning the hybrid KV cache manager off.
        scheduler_config.disable_hybrid_kv_cache_manager = False


class VoyageQwen3BidirectionalEmbedModelConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        model_config.hf_config.is_causal = False
        model_config.hf_config.embedding_size = model_config.hf_config.num_labels


class Mistral5ForCausalLMConfig(VerifyAndUpdateConfig):
    """Model config verification for vLLM-native Mistral 5."""

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)

        # Use the checked-in MoE tactic tables unless the user asked for autotuning.
        kernel_config = vllm_config.kernel_config
        if config_utils.is_runtime_default(kernel_config.enable_flashinfer_autotune):
            kernel_config.enable_flashinfer_autotune = False
            logger.info_once(
                "Mistral5: FlashInfer autotuning disabled (pinned MoE tactics)."
            )

        model_config = vllm_config.model_config
        if model_config is None:
            return
        text_config = model_config.hf_text_config
        cache_config = vllm_config.cache_config
        if getattr(text_config, "index_topk", None):
            _set_deepseek_indexer_logits_dtype(vllm_config)
            # Default to fp8_ds_mla KV cache for Mistral5 DSA layers to
            # halve KV-cache footprint with matching accuracy; pass
            # --kv-cache-dtype to override.
            if cache_config.cache_dtype == "auto":
                cache_config.cache_dtype = "fp8_ds_mla"
                logger.info_once("Using fp8_ds_mla kv-cache for Mistral5 DSA")
            if not cache_config.user_specified_block_size:
                cache_config.block_size = 64

        if (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and (mm_config := model_config.multimodal_config) is not None
            and mm_config.mm_encoder_attn_backend is None
        ):
            from vllm.v1.attention.backends.registry import AttentionBackendEnum

            mm_config.mm_encoder_attn_backend = AttentionBackendEnum.TORCH_SDPA
            logger.info_once("Mistral5: using TORCH_SDPA for ViT on Blackwell.")


class Qwen3VLNemotronEmbedModelConfig(VerifyAndUpdateConfig):
    """Force bidirectional attention for NVIDIA Nemotron Colembed VL models.

    Official HF `Qwen3VLNemotronEmbedTextModel` sets `is_causal=False` on every
    text layer. The checkpoint `config.json` omits `is_causal`, so without this
    hook vLLM would run the retrieval model as a causal decoder.
    """

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # `hf_text_config` is the text sub-config for VL models and the config
        # itself otherwise; set both so the check in `Qwen3DecoderLayer` sees it.
        model_config.hf_config.is_causal = False
        model_config.hf_text_config.is_causal = False


class LongcatFlashNgramForCausalLMConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        # LongCat-Flash-Lite's zero-expert MoE trips a data-dependent assert
        # under torch.compile, and its n-gram inputs_embeds are only wired for
        # FULL cudagraph capture (PIECEWISE prefill drops them). Default to
        # no-compile + FULL cudagraph (prefill runs eager) unless the user
        # configured compilation explicitly.
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        compilation_config = vllm_config.compilation_config
        if config_utils.is_runtime_default(compilation_config.mode):
            compilation_config.mode = CompilationMode.NONE
        if config_utils.is_runtime_default(compilation_config.cudagraph_mode):
            compilation_config.cudagraph_mode = CUDAGraphMode.FULL


class ZayaForCausalLMConfig(VerifyAndUpdateConfig):
    """Serving defaults for ZAYA1.5 diffusion checkpoints (a `single_forward` block in
    their config), each applied only to a setting left unset. ZAYA1 checkpoints
    keep vLLM's defaults."""

    @staticmethod
    def verify_and_update_model_config(model_config: "ModelConfig") -> None:
        # Online FP8 (128x128 block) routed experts for an unquantized checkpoint
        # on SM90+ and MI300X; MI355X runs its own FP8 HIP experts.
        hf_config = model_config.hf_config
        if (
            not hasattr(hf_config, "single_forward")
            or model_config.quantization is not None
            or model_config.quantization_config is not None
            or getattr(hf_config, "quantization_config", None) is not None
        ):
            return
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx942

            if not on_gfx942():
                return
        elif not current_platform.has_device_capability(90):
            return
        from vllm.config.quantization import resolve_quantization_config

        model_config.quantization = "online"
        model_config.quantization_config = resolve_quantization_config(
            "online", {"moe": {"weight": "fp8_per_block_static"}}
        )
        logger.info_once(
            "ZAYA1: online FP8 (128x128 block) quantization of the routed "
            "experts; pass --quantization to choose otherwise."
        )

    @staticmethod
    def verify_and_update_config(vllm_config: "VllmConfig") -> None:
        if not hasattr(vllm_config.model_config.hf_config, "single_forward"):
            return
        from vllm.config.compilation import CUDAGraphMode
        from vllm.utils.deep_gemm import is_deep_gemm_supported
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        kernel = vllm_config.kernel_config
        attention = vllm_config.attention_config
        compilation = vllm_config.compilation_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        single_forward = spec is not None and spec.method in (
            "single_forward",
            "double_forward",
        )
        sm100 = current_platform.is_device_capability_family(100)

        if (
            kernel.moe_backend == "auto"
            and vllm_config.model_config.quantization == "online"
            and (sm100 or current_platform.is_device_capability(90))
            and is_deep_gemm_supported()
        ):
            if not sm100:
                kernel.moe_backend = "deep_gemm"
            elif (
                parallel.tensor_parallel_size == 1
                and not parallel.enable_expert_parallel
                and not envs.VLLM_BATCH_INVARIANT
            ):
                # `ZayaTrtllmMxFp8MoE` up to 4096 rows, DeepGEMM above.
                kernel.moe_backend = "flashinfer_trtllm"
            else:
                kernel.moe_backend = "deep_gemm_mega_moe"
        if kernel.moe_backend in ("deep_gemm_mega_moe", "flashinfer_trtllm"):
            # Whether the FusedMoE layers run depends on the batch size.
            compilation.fast_moe_cold_start = False

        if attention.backend is None and current_platform.is_rocm():
            # vLLM's ROCm default (ROCM_ATTN) decodes much slower here.
            attention.backend = (
                AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN
                if envs.VLLM_ROCM_USE_AITER
                else AttentionBackendEnum.TRITON_ATTN
            )
        elif attention.backend is None and single_forward:
            attention.backend = AttentionBackendEnum.FLASH_ATTN
        if (
            single_forward
            and current_platform.is_rocm()
            and compilation.cudagraph_mode is None
        ):
            # The ROCm canvas and joint kernels run inside the decode graphs.
            compilation.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        if all(
            getattr(compilation, name) is None
            for name in (
                "cudagraph_capture_sizes",
                "max_cudagraph_capture_size",
                "prefill_cudagraph_capture_token_sizes",
                "max_prefill_cudagraph_capture_tokens",
                "decode_cudagraph_capture_request_sizes",
                "max_decode_cudagraph_capture_requests",
            )
        ):
            # Graphs for every scheduled step size: steps past the platform's
            # prefill cap (8,192 or 512 tokens) run eagerly, far slower here.
            compilation.max_prefill_cudagraph_capture_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )
            compilation.max_decode_cudagraph_capture_requests = (
                vllm_config.scheduler_config.max_num_seqs
            )
        if kernel.linear_backend == "auto" and sm100 and not envs.VLLM_BATCH_INVARIANT:
            # FlashInfer's CuTeDSL BF16 GEMM for the dense linears.
            kernel.linear_backend = "flashinfer_cutedsl"


MODELS_CONFIG_MAP: dict[str, type[VerifyAndUpdateConfig]] = {
    "AliceAIForCausalLM": AliceAIForCausalLMConfig,
    "BailingMoeV3ForCausalLM": BailingModelConfig,
    "BailingMoeV3VLForConditionalGeneration": BailingModelConfig,
    "ClefFlashForJointSchema": Qwen3_5ForConditionalGenerationConfig,
    "ColBERTJinaRobertaModel": JinaRobertaModelConfig,
    "ColQwen3_5": ColQwen3_5Config,
    "D3ForSequenceClassification": D3ForSequenceClassificationConfig,
    "DeepseekV4ForCausalLM": DeepseekV4ForCausalLMConfig,
    "DeepseekV4ForConditionalGeneration": DeepseekV4ForCausalLMConfig,
    "DeepseekV41ForCausalLM": DeepseekV4ForCausalLMConfig,
    "DeepseekV32ForCausalLM": DeepseekV32ForCausalLM,
    "DiffusionGemmaForBlockDiffusion": DiffusionGemmaModelForBlockDiffusionConfig,  # noqa: E501
    "EkaV1ForCausalLM": EkaV1ForCausalLMConfig,
    "EmbeddingGemma2Model": EmbeddingGemma2ModelConfig,
    "ErgoForCausalLM": ErgoForCausalLMConfig,
    "Ernie4_5_VLMoeForConditionalGeneration": Ernie4_5_VLMoeForConditionalGenerationConfig,  # noqa: E501
    "Gemma3TextModel": Gemma3TextModelConfig,
    "Gemma4ForCausalLM": Gemma4Config,
    "Gemma4ForConditionalGeneration": Gemma4ForConditionalGenerationConfig,
    "Gemma4ForSlotDecision": Gemma4ForSlotDecisionConfig,
    "Gemma4UnifiedForConditionalGeneration": Gemma4Config,
    "Glm5NextForCausalLM": Glm5NextModelConfig,
    "Glm5NextForConditionalGeneration": Glm5NextModelConfig,
    "GlmMoeDsaForCausalLM": GlmMoeDsaForCausalLM,
    "GlmLoopForCausalLM": GlmLoopForCausalLMConfig,
    "GlmLoopForConditionalGeneration": GlmLoopForCausalLMConfig,
    "GptOssForCausalLM": GptOssForCausalLMConfig,
    "HrmTextForCausalLM": HrmTextForCausalLMConfig,
    "Inkling2ForConditionalGeneration": Inkling2Config,
    "Inkling2LoopForConditionalGeneration": Inkling2Config,
    "LongcatFlashNgramForCausalLM": LongcatFlashNgramForCausalLMConfig,
    "GteForSequenceClassification": GteNewModelConfig,
    "GteNewForSequenceClassification": GteNewModelConfig,
    "GteNewModel": GteNewModelConfig,
    "JevForAudioDecision": JevForAudioDecisionConfig,
    "JinaForRanking": JinaForRankingConfig,
    "JinaVLForRanking": JinaVLForSequenceClassificationConfig,
    "KananaVDecideModel": KananaVDecideModelConfig,
    "KimiK3ForConditionalGeneration": KimiK3ForConditionalGenerationConfig,
    "KimiK3MTPModel": KimiK3ForConditionalGenerationConfig,
    "KimiK31ForConditionalGeneration": KimiK3ForConditionalGenerationConfig,
    "Lfm3VlForConditionalGeneration": Lfm3VlForConditionalGenerationConfig,
    "LlamaBidirectionalForSequenceClassification": LlamaBidirectionalConfig,
    "LlamaBidirectionalModel": LlamaBidirectionalConfig,
    "LlamaNemotronVLForSequenceClassification": LlamaNemotronVLConfig,
    "LlamaNemotronVLModel": LlamaNemotronVLConfig,
    "LlavaOnevision2_5ForConditionalGeneration": Qwen3_5ForConditionalGenerationConfig,
    "MiniCPMO5_5": MiniCPMO5_5Config,
    "MiniMaxM3SparseForCausalLM": MiniMaxM3SparseConfig,
    "Mamba2ForCausalLM": MambaModelConfig,
    "MiniMaxM3SparseForConditionalGeneration": (
        MiniMaxM3SparseForConditionalGenerationConfig
    ),
    "MistralLarge4ForCausalLM": MistralLarge4ForCausalLM,
    "Mistral5ForCausalLM": Mistral5ForCausalLMConfig,
    "Mistral5ForConditionalGeneration": Mistral5ForCausalLMConfig,
    "MuseGlimmerForCausalLM": MuseGlimmerAttentionConfig,
    "MuseGlimmerForConditionalGeneration": MuseGlimmerAttentionConfig,
    "Nemotron4ForConditionalGeneration": NemotronShortcutConfig,
    "NemotronForDecision": NemotronDecisionConfig,
    "NemotronHForCausalLM": NemotronHForCausalLMConfig,
    "NemotronHPuzzleForCausalLM": NemotronHForCausalLMConfig,
    "NemotronH_Nano_VL_V2": NemotronHNanoVLV2Config,
    "NemotronH_Nano_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
    "NemotronH_Super_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
    "NemotronH_Omni_Reasoning_V3": NemotronHNanoVLV2Config,
    "Nemotron3_5TranscribeForConditionalGeneration": (
        Nemotron3_5TranscribeForConditionalGenerationConfig
    ),
    "NemotronLabsDiffusionForCausalLM": NemotronLabsDiffusionForBlockDiffusionConfig,
    "NemotronLabsDiffusionModel": NemotronLabsDiffusionForBlockDiffusionConfig,
    "NomicBertModel": NomicBertModelConfig,
    "OmniEVIEBackbone": OmniEVIEConfig,
    "PixtralForConditionalGeneration": PixtralForConditionalGenerationConfig,
    "Qwen2ForProcessRewardModel": Qwen2ForProcessRewardModelConfig,
    "Qwen2ForRewardModel": Qwen2ForRewardModelConfig,
    "Qwen3ForSequenceClassification": Qwen3ForSequenceClassificationConfig,
    "Qwen3VLForSequenceClassification": Qwen3VLForSequenceClassificationConfig,
    "Qwen3VLNemotronEmbedModel": Qwen3VLNemotronEmbedModelConfig,
    "Qwen3_5ForCausalLM": Qwen3_5ForCausalLMConfig,
    "Qwen3_5ForConditionalGeneration": Qwen3_5ForConditionalGenerationConfig,
    "Qwen3_5ForSlotDecision": Qwen3_5ForSlotDecisionConfig,
    "Qwen3_5MoeForCausalLM": Qwen3_5ForCausalLMConfig,
    "Qwen3_5MoeForConditionalGeneration": Qwen3_5ForConditionalGenerationConfig,
    "Qwen4ExpForCausalLM": Qwen4ExpForConditionalGenerationConfig,
    "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,
    "Clef2ForJointSchema": Qwen4ExpForConditionalGenerationConfig,
    "Qwen4MoeForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,
    "Qwen4ExpMTP": Qwen4ExpForConditionalGenerationConfig,
    "ShieldGemma2ForImageClassification": (ShieldGemma2ForImageClassificationConfig),
    "UnlimitedOCRForCausalLM": UnlimitedOCRForCausalLMConfig,
    "VoyageQwen3BidirectionalEmbedModel": VoyageQwen3BidirectionalEmbedModelConfig,
    "XLMRobertaModel": JinaRobertaModelConfig,
    "ZayaForCausalLM": ZayaForCausalLMConfig,
}


def register_model_config(
    architecture: str, config_cls: type[VerifyAndUpdateConfig]
) -> None:
    """Register the config hook of an architecture (e.g. from a plugin), as
    `MODELS_CONFIG_MAP` does for in-tree models. Like
    `ModelRegistry.register_model`, a later registration overwrites an earlier
    one; replacing a different hook logs a warning."""
    existing = MODELS_CONFIG_MAP.get(architecture)
    if existing is not None and existing is not config_cls:
        logger.warning(
            "Architecture %s already has the config hook %s, and it will be "
            "overwritten by %s.",
            architecture,
            existing.__name__,
            config_cls.__name__,
        )
    MODELS_CONFIG_MAP[architecture] = config_cls
