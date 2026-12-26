# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

from vllm.logger import init_logger

logger = init_logger(__file__)

CHAT_TEMPLATES_DIR = Path(__file__).parent

ChatTemplatePath: TypeAlias = Path | Callable[[str], Path | None]


def _get_minicpmv_chat_template_fallback(tokenizer_name_or_path: str) -> Path | None:
    # MiniCPM-V-4.5 version uses a dedicated template
    if "4.5" in tokenizer_name_or_path or "4_5" in tokenizer_name_or_path:
        return CHAT_TEMPLATES_DIR / "template_minicpmv45.jinja"

    # Other versions use chatml template
    return CHAT_TEMPLATES_DIR / "template_chatml.jinja"


_MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK: dict[str, ChatTemplatePath] = {
    "blip-2": CHAT_TEMPLATES_DIR / "template_blip2.jinja",
    "clip": CHAT_TEMPLATES_DIR / "template_clip.jinja",
    "colpali": CHAT_TEMPLATES_DIR / "template_basic.jinja",
    "deepseek_ocr": CHAT_TEMPLATES_DIR / "template_deepseek_ocr.jinja",
    "deepseek_ocr2": CHAT_TEMPLATES_DIR / "template_deepseek_ocr.jinja",
    "unlimited-ocr": CHAT_TEMPLATES_DIR / "template_deepseek_ocr.jinja",
    "unlimited_ocr": CHAT_TEMPLATES_DIR / "template_deepseek_ocr.jinja",
    "deepseek_vl_v2": CHAT_TEMPLATES_DIR / "template_deepseek_vl2.jinja",
    "minicpm_ocr": _get_minicpmv_chat_template_fallback,
    "mistral_contrastive": CHAT_TEMPLATES_DIR / "template_clip.jinja",
    "minicpmv": _get_minicpmv_chat_template_fallback,
    "minicpmv4_6": _get_minicpmv_chat_template_fallback,
    "minicpmv4_7": _get_minicpmv_chat_template_fallback,
    "openvla": CHAT_TEMPLATES_DIR / "template_openvla.jinja",
    "paligemma": CHAT_TEMPLATES_DIR / "template_basic.jinja",
    "shieldgemma2": CHAT_TEMPLATES_DIR / "template_shieldgemma2.jinja",
    "siglip": CHAT_TEMPLATES_DIR / "template_siglip.jinja",
    "siglip2": CHAT_TEMPLATES_DIR / "template_siglip.jinja",
}

# Model types whose fallback also replaces a chat template shipped with the
# tokenizer. SigLIP2 checkpoints (model_type "siglip", or "siglip2" for NaFlex)
# reuse the Gemma tokenizer, whose chat template wraps embedding text in chat
# turns and drops EOS.
# ShieldGemma 2 ships a template with one <bos>; the reference processor feeds
# the model two.
_MODEL_TYPES_OVERRIDING_TOKENIZER_CHAT_TEMPLATE = {"siglip", "siglip2", "shieldgemma2"}

# MiniCPM-o versions share a model type. Only 5.5 uses the V4.7 visual
# placeholders in vLLM, while its HF template rejects structured video.
_ARCHITECTURE_TO_CHAT_TEMPLATE_OVERRIDE = {
    "MiniCPMO5_5": CHAT_TEMPLATES_DIR / "template_minicpmo5_5.jinja",
}


def register_chat_template_fallback_path(
    model_type: str,
    chat_template: ChatTemplatePath,
) -> None:
    if model_type in _MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK:
        logger.warning(
            "Model type %s already has a chat template registered. "
            "It will be overwritten by the new chat template %s.",
            model_type,
            chat_template,
        )

    _MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK[model_type] = chat_template


def get_chat_template_fallback_path(
    model_type: str,
    tokenizer_name_or_path: str,
) -> Path | None:
    chat_template = _MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK.get(model_type)
    if callable(chat_template):
        chat_template = chat_template(tokenizer_name_or_path)

    if chat_template is None:
        return None

    return chat_template


def get_chat_template_override_path(
    model_type: str,
    tokenizer_name_or_path: str,
    *,
    architecture: str | None = None,
) -> Path | None:
    """Return the predefined template that replaces the tokenizer's own.

    Only for model types whose Hub tokenizers ship a wrong chat template. Also
    for "shieldgemma2": its Hub template is right for Transformers, which adds
    <bos> when tokenizing, but vLLM's chat path does not. Remove "siglip" and
    "siglip2" from `_MODEL_TYPES_OVERRIDING_TOKENIZER_CHAT_TEMPLATE` once the
    SigLIP2 checkpoints drop the Gemma template upstream:
    https://huggingface.co/google/siglip2-base-patch16-224/discussions/23
    """
    if architecture is not None:
        override = _ARCHITECTURE_TO_CHAT_TEMPLATE_OVERRIDE.get(architecture)
        if override is not None:
            return override

    if model_type not in _MODEL_TYPES_OVERRIDING_TOKENIZER_CHAT_TEMPLATE:
        return None

    return get_chat_template_fallback_path(model_type, tokenizer_name_or_path)
