# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from typing import TYPE_CHECKING, Any

from vllm.config.speculative import (
    _MINIMAX_M3_MODEL_TYPES,
    _QWEN3_OMNI_DSPARK_ARCHITECTURE,
    _validate_qwen3_omni_dspark,
)
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig


def dspark_draft_supports_eplb(draft_model_config: "ModelConfig") -> bool:
    """Return whether a DSpark draft should register with EPLB here."""
    return getattr(draft_model_config.hf_config, "model_type", None) in (
        "deepseek_v4",
        "deepseek_v41",
    )


class DSparkSpeculatorConfig(DFlashSpeculatorConfig):
    base_method = "dspark"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator"
    )
    supported_options = DFlashSpeculatorConfig.supported_options | {
        "dspark_draft_topk",
        "dspark_preserve_native_block",
        "use_confidence_head",
        "draft_lm_head_quantization",
        "target_lm_head_quantization",
    }
    uses_separate_workspace_lane = True
    # DSpark predicts acceptance with its own confidence head.
    adaptive_verification_uses_draft_logits = False
    supports_pcp = True

    @classmethod
    def matches(cls, spec: "SpeculativeConfig") -> bool:
        # e.g. deepseek-ai/dspark_qwen3_8b_block7
        return "dspark" in spec.draft_model_config.model.lower()

    @classmethod
    def supports_draft_eplb(cls, draft_model_config: "ModelConfig") -> bool:
        return dspark_draft_supports_eplb(draft_model_config)

    @classmethod
    def verify_draft_eplb(cls, spec: "SpeculativeConfig") -> int | None:
        target_parallel_config = spec.target_parallel_config
        if target_parallel_config.enable_elastic_ep:
            raise ValueError(
                "EPLB for a DSpark draft is not supported with Elastic EP. "
                "Set speculative_config.draft_enable_eplb=false to disable "
                "draft EPLB."
            )
        assert spec.draft_parallel_config is not None
        if (
            spec.draft_parallel_config.tensor_parallel_size == 1
            and target_parallel_config.prefill_context_parallel_size == 1
            and target_parallel_config.data_parallel_size == 1
        ):
            remediation = (
                " If you want to disable draft EPLB, remove "
                "eplb_config.draft_num_redundant_experts and set "
                "speculative_config.draft_enable_eplb=false."
                if target_parallel_config.eplb_config.draft_num_redundant_experts
                is not None
                else " To disable draft EPLB, set "
                "speculative_config.draft_enable_eplb=false."
            )
            raise ValueError(
                "EPLB for a DSpark draft requires its tensor parallel size, "
                "prefill context parallel size, or data parallel size to "
                "be greater than 1."
                f"{remediation}"
            )
        draft = spec.draft_model_config
        return (
            getattr(draft.hf_config, "dspark_n_routed_experts", 0)
            or getattr(draft.hf_text_config, "dspark_n_routed_experts", 0)
            or None
        )

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:
        target = spec.target_model_config
        if target is None:
            raise ValueError("target_model_config must be present for dspark")
        if target.hf_config.model_type in _MINIMAX_M3_MODEL_TYPES:
            # MiniMax-M3 ships the draft as a standalone checkpoint
            return spec.get_subfolder_checkpoint("dspark")
        # DeepSeek DSpark can ship the weights inside the target checkpoint.
        # Mistral Large 4 DSpark drafts ship in BF16.
        if (
            not spec.quantization
            and target.hf_text_config.model_type != "mistral_large_4"
        ):
            spec.quantization = target.quantization
        return target.model

    @classmethod
    def draft_quantization_config(cls, spec: "SpeculativeConfig") -> Any:
        # DeepSeek-V4(.1) DSpark experts ship in the target checkpoint: with the
        # target's quantization they also take its --quantization-config overrides.
        target = spec.target_model_config
        if (
            target is None
            or target.hf_config.model_type not in ("deepseek_v4", "deepseek_v41")
            or spec.model != target.model
            or spec.quantization != target.quantization
        ):
            return super().draft_quantization_config(spec)
        return copy.deepcopy(target.quantization_config)

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        target = spec.target_model_config
        if draft.speculator_config_class is None:
            # Not a self-contained DSpark draft: DeepSeek-V4(.1) DSpark reuses
            # the target's config, and its weights ship in the target checkpoint.
            is_v41 = target.hf_config.model_type == "deepseek_v41"
            draft.hf_config.model_type = "deepseek_v41" if is_v41 else "deepseek_v4"
            draft.hf_config.architectures = [
                "DSparkV41DraftModel" if is_v41 else "DSparkDraftModel"
            ]
            draft.quantization = target.quantization
            spec.update_arch_()
        elif (
            "MistralLarge4DSparkModel" in draft.architectures
            and spec.kv_cache_dtype is None
        ):
            # The target's sparse fp8_ds_mla cache layout does not apply to the
            # dense MLA draft layers.
            spec.kv_cache_dtype = "auto"

    @staticmethod
    def _checkpoint_native_block_size(hf_config: Any) -> int | None:
        size = getattr(hf_config, "dspark_block_size", None)
        if size is None:
            text_config = getattr(hf_config, "text_config", None)
            if text_config is not None:
                size = getattr(text_config, "dspark_block_size", None)
        if type(size) is int and size > 0:
            return size
        return None

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        if spec.num_speculative_tokens is None:
            # DSpark's parallel width is independent of MTP stages.
            hf_config = spec.draft_model_config.hf_config
            block_size = getattr(hf_config, "block_size", None)
            if block_size is None:
                block_size = getattr(hf_config, "dspark_block_size", None)
            spec.num_speculative_tokens = block_size

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        hf_config = draft.hf_config
        dspark_draft_topk = spec.dspark_draft_topk
        if dspark_draft_topk is None:
            dspark_draft_topk = getattr(hf_config, "dspark_draft_topk", None)
        if dspark_draft_topk is not None:
            draft_vocab_size = (
                getattr(hf_config, "draft_vocab_size", None) or hf_config.vocab_size
            )
            if not 1 <= dspark_draft_topk <= draft_vocab_size:
                raise ValueError(
                    "dspark_draft_topk must be between 1 and the "
                    f"draft vocabulary size ({draft_vocab_size})"
                )
            if (
                "Qwen3DSparkModel" not in draft.architectures
                and _QWEN3_OMNI_DSPARK_ARCHITECTURE not in draft.architectures
            ):
                raise ValueError(
                    "dspark_draft_topk is only supported by "
                    "Qwen3DSparkModel and Qwen3OmniDSparkModel"
                )
            hf_config.dspark_draft_topk = dspark_draft_topk

        if spec.use_confidence_head is False:
            hf_config.enable_confidence_head = False

        if spec.quantization and "MuseSparkDSparkModel" in draft.architectures:
            # Only the ROCm Muse Spark drafter reads its quantized weights
            # through the layers' methods. On ROCm, per-tensor FP8 GEMMs fail
            # at its fc shape.
            if not current_platform.is_rocm():
                raise ValueError(
                    "speculative_config.quantization is only supported by the "
                    "Muse Spark DSpark drafter on ROCm"
                )
            if spec.quantization in ("fp8", "fp8_per_tensor"):
                raise ValueError(
                    "The Muse Spark DSpark drafter does not support per-tensor "
                    f"FP8 (speculative_config.quantization={spec.quantization!r}); "
                    "use 'fp8_per_channel'"
                )

        if spec.draft_lm_head_quantization is not None:
            # Other drafters may read lm_head.weight directly. The ROCm Muse
            # Spark drafter builds its own vocabulary heads quantized instead.
            supported = {"DSparkDraftModel", "DSparkV41DraftModel"}
            is_fp8 = str(spec.draft_lm_head_quantization) == "fp8_per_channel_static"
            if current_platform.is_rocm() and is_fp8:
                supported.add("MuseSparkDSparkModel")
            if not supported & set(draft.architectures):
                raise ValueError(
                    "draft_lm_head_quantization is only supported by the "
                    "DeepSeek-V4/V4.1 DSpark drafters, and as 'fp8' by the Muse "
                    "Spark DSpark drafter on ROCm"
                )

        assert spec.target_model_config is not None
        if spec.target_lm_head_quantization is not None and (
            not current_platform.is_rocm()
            or not current_platform.is_device_capability((9, 5))
            or "DSparkV41DraftModel" not in draft.architectures
            or str(spec.draft_lm_head_quantization) != "fp8_per_channel_static"
            or spec.target_model_config.head_dtype != spec.target_model_config.dtype
            or spec.target_parallel_config.tensor_parallel_size != 2
            or spec.target_parallel_config.enable_elastic_ep
        ):
            raise ValueError(
                "target_lm_head_quantization needs the DeepSeek-V4.1 DSpark "
                "drafter on ROCm gfx950, draft_lm_head_quantization 'fp8' (the "
                "target shares that lm_head copy), an lm_head that runs in the "
                "model dtype, a target tensor_parallel_size of 2 and no Elastic EP"
            )
        if getattr(spec, "dspark_preserve_native_block", None):
            supported_archs = {"DSparkDraftModel", "DSparkV41DraftModel"}
            if not (supported_archs & set(draft.architectures)):
                raise ValueError(
                    "dspark_preserve_native_block is only supported by the "
                    "DeepSeek-V4/V4.1 DSpark sparse-SWA drafters."
                )
            if not current_platform.is_cuda():
                raise ValueError(
                    "dspark_preserve_native_block is currently only supported on CUDA."
                )
            cls._validate_native_block_anchor(hf_config)
            from vllm.model_executor.models.qwen3_dflash import (
                dflash_has_any_non_causal,
            )

            if not dflash_has_any_non_causal(hf_config):
                raise ValueError(
                    "dspark_preserve_native_block requires at least one "
                    "non-causal draft attention layer."
                )
            native_block_size = cls._checkpoint_native_block_size(hf_config)
            if native_block_size is None:
                raise ValueError(
                    "dspark_preserve_native_block requires a positive integer "
                    "`dspark_block_size` in the draft checkpoint config."
                )
            target_parallel = spec.target_parallel_config
            if target_parallel is not None and (
                target_parallel.prefill_context_parallel_size > 1
                or target_parallel.decode_context_parallel_size > 1
            ):
                raise ValueError(
                    "dspark_preserve_native_block is not supported with "
                    "prefill or decode context parallelism (PCP/DCP > 1)."
                )

        _validate_qwen3_omni_dspark(
            spec.target_model_config, draft, spec.num_speculative_tokens
        )

    @staticmethod
    def _validate_native_block_anchor(hf_config: Any) -> None:
        """Validate anchor-first config when `dspark_preserve_native_block` is enabled.

        Leaves `DSparkSpeculatorConfig.sample_from_anchor` untouched when the
        opt-in mask is disabled.
        """
        unset = object()
        dflash_config = getattr(hf_config, "dflash_config", None)
        if isinstance(dflash_config, dict):
            nested = dflash_config.get("sample_from_anchor", unset)
        elif dflash_config is not None:
            nested = getattr(dflash_config, "sample_from_anchor", unset)
        else:
            nested = unset
        top_level = getattr(hf_config, "sample_from_anchor", unset)
        if nested is not unset and not isinstance(nested, bool):
            raise ValueError(
                "dspark_preserve_native_block requires sample_from_anchor=True."
            )
        if top_level is not unset and not isinstance(top_level, bool):
            raise ValueError(
                "dspark_preserve_native_block requires sample_from_anchor=True."
            )
        if nested is not unset and top_level is not unset and nested != top_level:
            raise ValueError(
                f"Conflicting sample_from_anchor: dflash_config has {nested!r} "
                f"but the top-level config has {top_level!r}."
            )
        effective = (
            nested
            if nested is not unset
            else (top_level if top_level is not unset else True)
        )
        if effective is not True:
            raise ValueError(
                "dspark_preserve_native_block requires sample_from_anchor=True."
            )

    @property
    def sample_from_anchor(self) -> bool:
        # DSpark checkpoints default to anchor-first; speculators-format
        # checkpoints set the flag explicitly.
        hf_config = self.spec_config.draft_model_config.hf_config
        return bool(getattr(hf_config, "sample_from_anchor", True))

    @property
    def native_block_mask_size(self) -> int:
        """Effective native block width for asymmetric DSpark SWA masking.

        Returns 0 when disabled or when `num_speculative_tokens` does not
        exceed the checkpoint's native block size (so the mask is a no-op).
        """
        if not self.spec_config.dspark_preserve_native_block:
            return 0
        native_block = self._checkpoint_native_block_size(
            self.spec_config.draft_model_config.hf_config
        )
        num_spec = self.spec_config.num_speculative_tokens or 0
        if native_block is None or num_spec <= native_block:
            return 0
        return native_block

    def hash_factors(self) -> list[Any]:
        # Adaptive verification, draft TP, and active native block masking
        # change the draft execution graph / metadata specialization.
        factors: list[Any] = [
            self.spec_config.enable_adaptive_verification,
            self.spec_config.draft_tensor_parallel_size,
        ]
        if self.native_block_mask_size > 0:
            factors.append(self.native_block_mask_size)
        return factors

    def pcp_unsupported_reason(self, parallel_config: "ParallelConfig") -> str | None:
        dcp_size = parallel_config.decode_context_parallel_size
        pcp_size = parallel_config.prefill_context_parallel_size
        if (
            dcp_size not in (1, pcp_size)
            and self.spec_config.draft_decode_context_parallel_size != 1
        ):
            return (
                "MRV2 PCP DSpark requires DCP=1 or DCP=PCP; got "
                f"DCP={dcp_size}, PCP={pcp_size}."
            )
        return super().pcp_unsupported_reason(parallel_config)
