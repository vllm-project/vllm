# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 serving of ML5 modules stored without FP8 weight scales in MXFP8 checkpoints.

ML5 checkpoints keep DeltaNet mixers and latent-MoE projections in BF16 without
exporting `qscale_weight` for them (earlier conversions scaled them). Because
`params.json` does not distinguish between the two, this inspects the
checkpoint's safetensors headers once during config verification and appends
unscaled modules to `ModelOptMxFp8Config.exclude_modules`.
"""

from pathlib import Path

from vllm.config import ModelConfig, VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.models.mistral.mistral_large5.nvidia.mxfp4_routed_experts import (
    ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION,
    MistralBf16Mxfp4Mxfp8RoutedExpertsConfig,
)
from vllm.transformers_utils.runai_utils import list_safetensors

logger = init_logger(__name__)

_DELTA_NET_PROJECTIONS = ("attention.wo_gate", "attention.w_beta", "attention.w_decay")
_LATENT_PROJECTIONS = ("routed_expert_down_proj", "routed_expert_up_proj")
_LOAD_FORMATS_WITHOUT_CHECKPOINT = ("sharded_state", "runai_streamer_sharded")


def _is_mxfp8_hf_quant_dict(qcfg: object) -> bool:
    if not isinstance(qcfg, dict):
        return False
    if qcfg.get("quant_method") != "modelopt":
        return False
    quant_section = qcfg.get("quantization")
    return (
        isinstance(quant_section, dict) and quant_section.get("quant_algo") == "MXFP8"
    )


def exclude_ml5_modules_without_fp8_scales(vllm_config: VllmConfig) -> None:
    """Add ML5 modules without FP8 weight scales to `exclude_modules`.

    `VllmConfig.try_verify_and_update_config` runs before `quant_config` is
    constructed from `hf_config.quantization_config`, so this updates the raw
    `hf_config` quantization dict when present as well as any already-built
    `ModelOptMxFp8Config`.
    """
    model_config = vllm_config.model_config
    if model_config is None:
        return
    hf_config = model_config.hf_config
    text_config = getattr(hf_config, "text_config", hf_config)

    quant_config = vllm_config.quant_config
    if (
        isinstance(quant_config, MistralBf16Mxfp4Mxfp8RoutedExpertsConfig)
        or model_config.quantization == ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
    ):
        return
    has_built_mxfp8 = isinstance(quant_config, ModelOptMxFp8Config)
    hf_qcfg = getattr(hf_config, "quantization_config", None)
    text_qcfg = getattr(text_config, "quantization_config", None)
    has_hf_mxfp8 = _is_mxfp8_hf_quant_dict(hf_qcfg) or _is_mxfp8_hf_quant_dict(
        text_qcfg
    )
    if not (has_built_mxfp8 or has_hf_mxfp8):
        return

    load_format = vllm_config.load_config.load_format
    if (
        getattr(text_config, "hybrid_layer_pattern", None) is None
        or load_format in _LOAD_FORMATS_WITHOUT_CHECKPOINT
    ):
        return
    checkpoint = model_config.model_weights or model_config.model
    try:
        tensor_names = _read_tensor_names(checkpoint)
    except FileNotFoundError:
        if load_format == "dummy":
            logger.info(
                "No consolidated safetensors in %s: keeping params.json's layout",
                checkpoint,
            )
            return
        raise
    trunk_names = frozenset(
        name for name in tensor_names if not name.startswith("mtp_")
    )
    layer_prefix = (
        "model.layers" if text_config is hf_config else "language_model.model.layers"
    )
    modules = _modules_without_fp8_scales(
        trunk_names,
        text_config.layer_types,
        layer_prefix,
    )
    if not modules:
        return

    logger.info(
        "Serving %s in BF16: %s has no FP8 weight scales for them",
        modules,
        checkpoint,
    )
    if has_built_mxfp8:
        assert isinstance(quant_config, ModelOptMxFp8Config)
        existing = set(quant_config.exclude_modules)
        quant_config.exclude_modules.extend(m for m in modules if m not in existing)
    for qcfg in (hf_qcfg, text_qcfg):
        if _is_mxfp8_hf_quant_dict(qcfg):
            assert isinstance(qcfg, dict)
            excl = qcfg["quantization"].setdefault("exclude_modules", [])
            existing = set(excl)
            excl.extend(m for m in modules if m not in existing)


def exclude_ml5_draft_latent_projections_without_fp8_scales(
    quant_config: QuantizationConfig | None,
    draft_model_config: ModelConfig,
    load_format: str,
) -> None:
    """Serve an ML5 draft head's latent-MoE projections in BF16 when unscaled."""
    if not isinstance(quant_config, ModelOptMxFp8Config) or isinstance(
        quant_config, MistralBf16Mxfp4Mxfp8RoutedExpertsConfig
    ):
        return
    if load_format in _LOAD_FORMATS_WITHOUT_CHECKPOINT:
        return
    hf_config = draft_model_config.hf_config
    text_config = getattr(hf_config, "text_config", hf_config)
    if not getattr(text_config, "moe_latent_size", None):
        return
    checkpoint = draft_model_config.model_weights or draft_model_config.model
    try:
        tensor_names = _read_tensor_names(checkpoint)
    except FileNotFoundError:
        if load_format == "dummy":
            return
        raise
    head_names = (
        frozenset(name for name in tensor_names if name.startswith("mtp_"))
        or tensor_names
    )
    if not _has_fp8_weight_scales(head_names, _LATENT_PROJECTIONS):
        modules = [f"*{projection}" for projection in _LATENT_PROJECTIONS]
        existing = set(quant_config.exclude_modules)
        added = [m for m in modules if m not in existing]
        if added:
            logger.info(
                "Serving the draft's %s in BF16: %s has no FP8 weight scales for them",
                added,
                checkpoint,
            )
            quant_config.exclude_modules.extend(added)


def _modules_without_fp8_scales(
    tensor_names: frozenset[str], layer_types: list[str], layer_prefix: str
) -> list[str]:
    """Return ModelOpt `exclude_modules` patterns for unscaled ML5 modules."""
    modules: list[str] = []
    if not _has_fp8_weight_scales(tensor_names, _DELTA_NET_PROJECTIONS):
        modules.extend(
            f"{layer_prefix}.{i}.self_attn.*"
            for i, layer_type in enumerate(layer_types)
            if layer_type == "linear_attention"
        )
    if not _has_fp8_weight_scales(tensor_names, _LATENT_PROJECTIONS):
        modules.extend(f"*{projection}" for projection in _LATENT_PROJECTIONS)
    return modules


def _has_fp8_weight_scales(
    tensor_names: frozenset[str], modules: tuple[str, ...]
) -> bool:
    """Whether the checkpoint has FP8 weight scales for all weights of `modules`."""
    weights = {
        name
        for name in tensor_names
        if name.endswith(tuple(f".{module}.weight" for module in modules))
    }
    if not weights:
        return False
    scaled = {
        weight
        for weight in weights
        if weight.removesuffix("weight") + "qscale_weight" in tensor_names
        or weight.removesuffix("weight") + "weight_scale" in tensor_names
    }
    if scaled and scaled != weights:
        raise ValueError(
            f"The checkpoint has FP8 weight scales for {len(scaled)} of its "
            f"{len(weights)} {modules} weights, e.g. not for "
            f"{min(weights - scaled)}: they must all be scaled or none"
        )
    return bool(scaled)


def _read_tensor_names(checkpoint: str) -> frozenset[str]:
    """Read tensor names from local or object-storage safetensors headers."""
    paths = [
        path
        for path in list_safetensors(path=checkpoint)
        if Path(path).match("consolidated*.safetensors")
        or Path(path).match("*.safetensors")
    ]
    if not paths:
        raise FileNotFoundError(f"No safetensors files in {checkpoint}")

    # Prefer fast local header read when local files exist (no runai dependency).
    if all(Path(p).is_file() for p in paths):
        from safetensors import safe_open

        names: set[str] = set()
        for p in paths:
            with safe_open(p, framework="pt") as f:
                names.update(f.keys())
        return frozenset(names)

    from runai_model_streamer.safetensors_streamer import safetensors_pytorch

    from vllm.model_executor.model_loader.weight_utils import SafetensorsStreamer

    with SafetensorsStreamer() as streamer:
        metadata_by_file = safetensors_pytorch.prepare_request(
            streamer.file_streamer, paths, None, discover_ranks=False
        )
    return frozenset(
        tensor.name for _, tensors, _ in metadata_by_file for tensor in tensors
    )
