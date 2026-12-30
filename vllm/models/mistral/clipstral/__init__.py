# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clipstral (Mistral Contrastive) multimodal embedding model package."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .configs import MistralContrastiveConfig, MistralContrastiveTextConfig
    from .model import MistralContrastiveEmbeddingModel
    from .processing import (
        MistralContrastiveImageProcessor,
        MistralContrastiveProcessor,
        MistralContrastiveProcessorKwargs,
        MistralContrastiveVideoProcessor,
    )
    from .video import MistralContrastiveVideoBackend

__all__ = [
    "MistralContrastiveConfig",
    "MistralContrastiveEmbeddingModel",
    "MistralContrastiveImageProcessor",
    "MistralContrastiveProcessor",
    "MistralContrastiveProcessorKwargs",
    "MistralContrastiveTextConfig",
    "MistralContrastiveVideoBackend",
    "MistralContrastiveVideoProcessor",
]


def __getattr__(name: str):
    if name == "MistralContrastiveEmbeddingModel":
        from . import model

        return model.MistralContrastiveEmbeddingModel
    if name in ("MistralContrastiveConfig", "MistralContrastiveTextConfig"):
        from . import configs

        return getattr(configs, name)
    if name in (
        "MistralContrastiveImageProcessor",
        "MistralContrastiveProcessor",
        "MistralContrastiveProcessorKwargs",
        "MistralContrastiveVideoProcessor",
    ):
        from . import processing

        return getattr(processing, name)
    if name == "MistralContrastiveVideoBackend":
        from . import video

        return video.MistralContrastiveVideoBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
