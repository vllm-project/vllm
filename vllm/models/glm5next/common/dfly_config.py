# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFly2 speculative-decoding configuration for GLM-5.3-Flash drafters."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

from transformers import PreTrainedConfig

from vllm.v1.worker.gpu.spec_decode.dfly.config import DFlySpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

GLM53_DFLY_ARCHITECTURE = "DFlyGlm53DraftModel"
_VALID_KV_CACHE_DTYPES = (
    None,
    "auto",
    "bfloat16",
    "fp8",
    "fp8_e4m3",
    "fp8_ds_mla",
    "mxfp4_mla",
)
_MAX_BLOCK_SLOTS = 16


def _is_int(value: Any) -> TypeGuard[int]:
    return type(value) is int


@dataclass(frozen=True)
class Glm5NextDFlyConfig:
    """Validated DFly2 draft settings extracted from `dflash_config`."""

    block_size: int
    mask_token_id: int
    causal: bool
    target_kv_layers: tuple[int, ...]
    target_index_layers: tuple[int, ...]
    target_index_topk: int
    context_local_window: int
    mtp_fusion: str
    hidden_correction_intermediate_size: int
    attentive_source_layer: int
    attentive_block_mode: str
    attentive_block_kv_in: str

    @classmethod
    def from_hf_config(cls, config: PreTrainedConfig) -> "Glm5NextDFlyConfig":
        raw = getattr(config, "dflash_config", None)
        if not isinstance(raw, Mapping):
            raise ValueError(
                f"{GLM53_DFLY_ARCHITECTURE} requires a dflash_config mapping"
            )

        num_layers = getattr(config, "num_hidden_layers", None)
        if not _is_int(num_layers) or num_layers < 1:
            raise ValueError(
                f"{GLM53_DFLY_ARCHITECTURE} requires positive num_hidden_layers"
            )

        block_size = raw.get("block_size")
        if not _is_int(block_size) or not 2 <= block_size <= _MAX_BLOCK_SLOTS:
            raise ValueError(
                f"GLM-5.3 DFly requires dflash_config.block_size in "
                f"[2, {_MAX_BLOCK_SLOTS}]; got {block_size!r}"
            )

        vocab_size = getattr(config, "vocab_size", None)
        mask_token_id = raw.get("mask_token_id")
        if (
            not _is_int(mask_token_id)
            or not _is_int(vocab_size)
            or not 0 <= mask_token_id < vocab_size
        ):
            raise ValueError(
                "GLM-5.3 DFly dflash_config.mask_token_id is outside the vocabulary"
            )

        causal = raw.get("causal", True)
        if causal is not True:
            raise ValueError("GLM-5.3 DFly requires dflash_config.causal=true")

        target_kv_layers = raw.get("target_kv_layers")
        if (
            not isinstance(target_kv_layers, (list, tuple))
            or len(target_kv_layers) != num_layers
            or any(not _is_int(i) or i < 0 for i in target_kv_layers)
        ):
            raise ValueError(
                "GLM-5.3 DFly requires one valid target_kv_layers entry per draft layer"
            )
        if len(set(target_kv_layers)) != num_layers:
            raise ValueError("GLM-5.3 DFly requires distinct target_kv_layers")

        raw_index_layers = raw.get("target_index_layer", target_kv_layers)
        if _is_int(raw_index_layers):
            target_index_layers = [raw_index_layers] * num_layers
        elif isinstance(raw_index_layers, (list, tuple)):
            target_index_layers = list(raw_index_layers)
        else:
            raise ValueError(
                "GLM-5.3 DFly target_index_layer must be an int or list of ints"
            )
        if len(target_index_layers) != num_layers or any(
            not _is_int(i) or i < 0 for i in target_index_layers
        ):
            raise ValueError(
                "GLM-5.3 DFly requires one valid target_index_layer entry per "
                "draft layer"
            )

        target_index_topk = raw.get(
            "target_index_topk", getattr(config, "index_topk", None)
        )
        if not _is_int(target_index_topk) or target_index_topk <= 0:
            raise ValueError("GLM-5.3 DFly requires a positive target_index_topk")

        context_local_window = raw.get("context_local_window")
        if context_local_window is None:
            context_local_window = 0
        if not _is_int(context_local_window) or context_local_window < 0:
            raise ValueError("GLM-5.3 DFly requires a nonnegative context_local_window")

        mtp_fusion = raw.get("mtp_fusion")
        if mtp_fusion != "slot0":
            raise ValueError(
                f"GLM-5.3 DFly requires dflash_config.mtp_fusion='slot0'; "
                f"got {mtp_fusion!r}"
            )

        hc = raw.get("hidden_correction")
        if not isinstance(hc, Mapping):
            raise ValueError(
                "GLM-5.3 DFly requires a dflash_config.hidden_correction mapping"
            )
        hc_intermediate = hc.get("intermediate_size", config.hidden_size)
        if not _is_int(hc_intermediate) or hc_intermediate <= 0:
            raise ValueError(
                "GLM-5.3 DFly hidden_correction.intermediate_size must be positive"
            )

        attentive = hc.get("attentive")
        if not isinstance(attentive, Mapping):
            raise ValueError(
                "GLM-5.3 DFly requires dflash_config.hidden_correction.attentive"
            )
        raw_source = attentive.get("source_layer", -1)
        if not _is_int(raw_source) or not -num_layers <= raw_source < num_layers:
            raise ValueError(
                f"GLM-5.3 DFly attentive.source_layer={raw_source!r} is out of "
                f"range for {num_layers} draft layers"
            )
        source_layer = raw_source % num_layers

        block_mode = attentive.get("block_mode")
        if block_mode != "gated":
            raise ValueError(
                f"GLM-5.3 DFly requires attentive.block_mode='gated'; "
                f"got {block_mode!r}"
            )
        block_kv_in = attentive.get("block_kv_in")
        if block_kv_in != "hidden_embed":
            raise ValueError(
                f"GLM-5.3 DFly requires attentive.block_kv_in='hidden_embed'; "
                f"got {block_kv_in!r}"
            )

        return cls(
            block_size=block_size,
            mask_token_id=mask_token_id,
            causal=causal,
            target_kv_layers=tuple(target_kv_layers),
            target_index_layers=tuple(target_index_layers),
            target_index_topk=target_index_topk,
            context_local_window=context_local_window,
            mtp_fusion=mtp_fusion,
            hidden_correction_intermediate_size=hc_intermediate,
            attentive_source_layer=source_layer,
            attentive_block_mode=block_mode,
            attentive_block_kv_in=block_kv_in,
        )


class Glm5NextDFlySpeculatorConfig(DFlySpeculatorConfig):
    """Configuration for standalone GLM-5.3-Flash DFly2 drafters."""

    speculator_class = (
        "vllm.models.glm5next.common.dfly_speculator.Glm5NextDFlySpeculator"
    )
    target_model_type = "glm5_next_text"

    @classmethod
    def default_model(cls, spec: "SpeculativeConfig") -> str | None:  # type: ignore[override]
        # Standalone draft checkpoint: require an explicit model (or subfolder)
        # instead of defaulting to the target checkpoint.
        return DraftModelSpeculatorConfig.default_model(spec)

    @classmethod
    def draft_hf_overrides(
        cls, spec: "SpeculativeConfig"
    ) -> Callable[[PreTrainedConfig], PreTrainedConfig]:
        return DraftModelSpeculatorConfig.draft_hf_overrides(spec)

    @classmethod
    def resolve_num_speculative_tokens(cls, spec: "SpeculativeConfig") -> None:
        draft_hf_config = spec.draft_model_config.hf_text_config
        dfly_cfg = Glm5NextDFlyConfig.from_hf_config(draft_hf_config)
        n = spec.num_speculative_tokens
        if n is None:
            # Block includes slot 0 (anchor token) + (block_size - 1) draft slots.
            n = dfly_cfg.block_size - 1
        if not _is_int(n) or not 1 <= n <= _MAX_BLOCK_SLOTS - 1:
            raise ValueError(
                f"GLM-5.3 DFly requires num_speculative_tokens in "
                f"[1, {_MAX_BLOCK_SLOTS - 1}]; got {n!r}"
            )
        spec.num_speculative_tokens = n

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        target = spec.target_model_config
        draft = spec.draft_model_config
        target_text = target.hf_text_config
        draft_text = draft.hf_text_config

        if target_text.model_type != cls.target_model_type:
            raise ValueError(
                f"GLM-5.3 DFly requires a {cls.target_model_type} target model; "
                f"got {target_text.model_type!r}"
            )
        if GLM53_DFLY_ARCHITECTURE not in (draft.architectures or []):
            raise ValueError(
                f"GLM-5.3 DFly requires a standalone draft checkpoint with "
                f"architectures=[{GLM53_DFLY_ARCHITECTURE!r}]; got "
                f"{draft.architectures!r}"
            )
        if str(target.dtype) != "torch.bfloat16":
            raise ValueError("GLM-5.3 DFly requires a BF16 target dtype")

        dfly_cfg = Glm5NextDFlyConfig.from_hf_config(draft_text)

        if (
            not getattr(draft_text, "mla_use_nope", False)
            or getattr(draft_text, "qk_rope_head_dim", 0) != 0
        ):
            raise ValueError(
                "GLM-5.3 DFly requires NoPE MLA (mla_use_nope=true, qk_rope_head_dim=0)"
            )
        if (
            not getattr(target_text, "mla_use_nope", False)
            or getattr(target_text, "qk_rope_head_dim", 0) != 0
        ):
            raise ValueError(
                "GLM-5.3 DFly requires a NoPE MLA target "
                "(mla_use_nope=true, qk_rope_head_dim=0)"
            )
        if not getattr(draft_text, "mhc", False) or (
            getattr(draft_text, "hc_mult", 1) <= 1
        ):
            raise ValueError("GLM-5.3 DFly requires mhc=true with hc_mult > 1")

        for field in (
            "vocab_size",
            "hidden_size",
            "kv_lora_rank",
            "qk_rope_head_dim",
        ):
            if getattr(draft_text, field) != getattr(target_text, field):
                raise ValueError(
                    f"GLM-5.3 DFly and target must have the same {field}: "
                    f"draft={getattr(draft_text, field)!r}, "
                    f"target={getattr(target_text, field)!r}"
                )

        target_topk = getattr(target_text, "index_topk", None)
        target_kpool = getattr(target_text, "index_kpool", None)
        if target_topk is None or target_kpool is None or target_kpool < 1:
            raise ValueError(
                "GLM-5.3 DFly requires a target model with sparse kpool indexing"
            )
        if dfly_cfg.target_index_topk != target_topk:
            raise ValueError(
                f"GLM-5.3 DFly target_index_topk ({dfly_cfg.target_index_topk}) "
                f"disagrees with target index_topk ({target_topk})"
            )
        if dfly_cfg.target_index_topk % target_kpool != 0:
            raise ValueError(
                f"GLM-5.3 DFly target_index_topk ({dfly_cfg.target_index_topk}) "
                f"must be divisible by target index_kpool ({target_kpool})"
            )

        target_num_layers = target_text.num_hidden_layers
        target_layer_types = getattr(target_text, "layer_types", None)
        for name, layers in (
            ("target_kv_layers", dfly_cfg.target_kv_layers),
            ("target_index_layer", dfly_cfg.target_index_layers),
        ):
            for layer_idx in layers:
                if not 0 <= layer_idx < target_num_layers:
                    raise ValueError(
                        f"GLM-5.3 DFly {name} entry {layer_idx} is outside "
                        f"target [0, {target_num_layers})"
                    )
                if target_layer_types is not None and target_layer_types[
                    layer_idx
                ] not in ("indexed_attention", "deepseek_sparse_attention"):
                    raise ValueError(
                        f"GLM-5.3 DFly {name} entry {layer_idx} is "
                        f"{target_layer_types[layer_idx]!r}, expected "
                        "'deepseek_sparse_attention' or 'indexed_attention'"
                    )

        parallel = spec.target_parallel_config
        for field in (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            if getattr(parallel, field) != 1:
                raise ValueError(f"GLM-5.3 DFly requires {field}=1")
        if spec.draft_tensor_parallel_size not in (
            None,
            parallel.tensor_parallel_size,
        ):
            raise ValueError("GLM-5.3 DFly draft and target must use the same TP size")
        tp = parallel.tensor_parallel_size
        for size_name, size in (
            ("num_attention_heads", draft_text.num_attention_heads),
            (
                "hidden_correction.intermediate_size",
                dfly_cfg.hidden_correction_intermediate_size,
            ),
        ):
            if size % tp != 0:
                raise ValueError(
                    f"GLM-5.3 DFly {size_name} ({size}) must be divisible by TP ({tp})"
                )

        super().adapt_draft_model_config(spec)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        if spec.kv_cache_dtype not in _VALID_KV_CACHE_DTYPES:
            raise ValueError(
                "GLM-5.3 DFly requires BF16, FP8, or MXFP4 MLA KV cache; "
                f"got kv_cache_dtype={spec.kv_cache_dtype!r}"
            )
        if spec.attention_backend is not None:
            raise ValueError(
                "GLM-5.3 DFly does not support a draft attention backend override"
            )
        super().apply_options(spec)
