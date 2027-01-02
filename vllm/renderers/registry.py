# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.registry import (
    cached_tokenizer_from_config,
    tokenizer_args_from_config,
)
from vllm.utils.import_utils import resolve_obj_by_qualname

from .base import BaseRenderer

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


_VLLM_RENDERERS = {
    "alpamayo2_super": ("hf", "HfRenderer"),
    "cohere": ("cohere", "CohereRenderer"),
    "deepseek_v32": ("deepseek_v32", "DeepseekV32Renderer"),
    "deepseek_v4": ("deepseek_v4", "DeepseekV4Renderer"),
    "deepseek_v41": ("deepseek_v4", "DeepseekV41Renderer"),
    "ergo": ("ergo", "ErgoRenderer"),
    "glm5_next": ("hf", "HfRenderer"),
    "harmony": ("harmony", "HarmonyRenderer"),
    "hf": ("hf", "HfRenderer"),
    "inkling": ("inkling", "InklingRenderer"),
    "intellect4": ("intellect4", "Intellect4Renderer"),
    "hy_v4": ("hy_v4", "HYV4Renderer"),
    "kimi_audio": ("hf", "HfRenderer"),
    "kimi_k3": ("kimi_k3", "KimiK3Renderer"),
    "minicpmo5_5": ("minicpmo5_5", "MiniCPMO5_5Renderer"),
    "mistral": ("mistral", "MistralRenderer"),
    "qwen4": ("qwen4", "Qwen4Renderer"),
    "terratorch": ("terratorch", "TerratorchRenderer"),
    "unlimited_ocr2": ("unlimited_ocr2", "UnlimitedOCR2Renderer"),
}


@dataclass(slots=True)
class RendererRegistry:
    # Renderer mode ->  (renderer module, renderer class)
    renderers: dict[str, tuple[str, str]] = field(default_factory=dict)

    def register(self, renderer_mode: str, module: str, class_name: str) -> None:
        if renderer_mode in self.renderers:
            logger.warning(
                "%s.%s is already registered for renderer_mode=%r. "
                "It is overwritten by the new one.",
                module,
                class_name,
                renderer_mode,
            )

        self.renderers[renderer_mode] = (module, class_name)

        return None

    def load_renderer_cls(self, renderer_mode: str) -> type[BaseRenderer]:
        if renderer_mode not in self.renderers:
            raise ValueError(f"No renderer registered for {renderer_mode=!r}.")

        module, class_name = self.renderers[renderer_mode]
        logger.debug_once(f"Loading {class_name} for {renderer_mode=!r}")

        return resolve_obj_by_qualname(f"{module}.{class_name}")

    def load_renderer(
        self,
        renderer_mode: str,
        config: "VllmConfig",
        tokenizer: TokenizerLike | None,
    ) -> BaseRenderer:
        renderer_cls = self.load_renderer_cls(renderer_mode)
        return renderer_cls(config, tokenizer)


RENDERER_REGISTRY = RendererRegistry(
    {
        mode: (f"vllm.renderers.{mod_relname}", cls_name)
        for mode, (mod_relname, cls_name) in _VLLM_RENDERERS.items()
    }
)
"""The global `RendererRegistry` instance."""


def renderer_from_config(config: "VllmConfig", **kwargs):
    model_config = config.model_config

    tokenizer = cached_tokenizer_from_config(model_config, **kwargs)
    renderer_mode, *_ = tokenizer_args_from_config(model_config, **kwargs)

    if renderer_mode == "hf" and getattr(
        model_config.hf_text_config, "unlimited_ocr2", False
    ):
        renderer_mode = "unlimited_ocr2"
    return RENDERER_REGISTRY.load_renderer(renderer_mode, config, tokenizer)
