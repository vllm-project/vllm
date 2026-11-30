# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ColQwen2 late interaction model for multi-modal retrieval and reranking.

ColQwen2 extends Qwen2-VL / Qwen2.5-VL with a ColBERT-style late interaction
head, producing per-token embeddings for both text and image inputs. It uses
MaxSim scoring for retrieval/reranking tasks.

This model supports the "token_embed" pooling task and is designed for
multi-vector retrieval of documents containing both text and images.

Reference: https://arxiv.org/abs/2407.01449 (ColPali)

Both backbones share the Transformers `ColQwen2ForRetrieval` architecture and
are told apart by `vlm_config.model_type`. Checkpoints with a Qwen2.5-VL
backbone are routed to `ColQwen2_5ForRetrieval` by
`ColQwen2ModelArchConfigConvertor`.

Target models:
- vidore/colqwen2-v1.0-hf (Qwen2-VL backbone)
- Sahil-Kabir/colqwen2.5-v0.2-hf (Qwen2.5-VL backbone)
"""

from collections.abc import Mapping

import torch.nn as nn
from transformers import (
    ColQwen2Config,
    Qwen2_5_VLConfig,
    Qwen2_5_VLProcessor,
    Qwen2VLConfig,
    Qwen2VLProcessor,
)

from vllm.config import VllmConfig
from vllm.model_executor.layers.pooler.tokwise import pooler_for_token_embed
from vllm.multimodal import MULTIMODAL_REGISTRY

from .interfaces import SupportsLateInteraction
from .interfaces_base import default_pooling_type
from .qwen2_5_vl import (
    Qwen2_5_VLDummyInputsBuilder,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLMultiModalProcessor,
    Qwen2_5_VLProcessingInfo,
)
from .qwen2_vl import (
    Qwen2VLDummyInputsBuilder,
    Qwen2VLForConditionalGeneration,
    Qwen2VLMultiModalProcessor,
    Qwen2VLProcessingInfo,
)
from .utils import WeightsMapper


class _ColQwen2ProcessingInfoMixin:
    """ColQwen2 only embeds text and images; the VLM config is nested."""

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        return {"image": self.get_max_image_tokens()}  # type: ignore[attr-defined]


class ColQwen2ProcessingInfo(_ColQwen2ProcessingInfoMixin, Qwen2VLProcessingInfo):
    def get_hf_config(self) -> Qwen2VLConfig:
        return self.ctx.get_hf_config(ColQwen2Config).vlm_config

    def get_hf_processor(self, **kwargs: object) -> Qwen2VLProcessor:
        # ColQwen2Processor prepends retrieval prompts in `__call__`, so use the
        # backbone processor and let the prompt carry the ColQwen2 formatting.
        return self.ctx.get_hf_processor(Qwen2VLProcessor, **kwargs)


class ColQwen2_5ProcessingInfo(_ColQwen2ProcessingInfoMixin, Qwen2_5_VLProcessingInfo):
    def get_hf_config(self) -> Qwen2_5_VLConfig:
        return self.ctx.get_hf_config(ColQwen2Config).vlm_config

    def get_hf_processor(self, **kwargs: object) -> Qwen2_5_VLProcessor:
        return self.ctx.get_hf_processor(Qwen2_5_VLProcessor, **kwargs)


# Checkpoint keys: vlm.model.{visual,language_model}.*, embedding_proj_layer.*
_COLQWEN2_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "vlm.model.visual.": "visual.",
        "vlm.model.language_model.": "language_model.model.",
        "embedding_proj_layer.": "custom_text_proj.",
    }
)


class _ColQwen2Base:
    """Late interaction head shared by both ColQwen2 backbones.

    The backbone produces hidden states, which the pooler projects to
    `embedding_dim` with `custom_text_proj` and L2-normalizes per token.
    """

    is_pooling_model = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config: ColQwen2Config = vllm_config.model_config.hf_config
        super().__init__(  # type: ignore[call-arg]
            vllm_config=vllm_config.with_hf_config(config.vlm_config),
            prefix=prefix,
        )

        # The trained projection has a bias (Transformers: `embedding_proj_layer`)
        self.custom_text_proj = nn.Linear(
            config.vlm_config.get_text_config().hidden_size,
            config.embedding_dim,
            bias=True,
            dtype=vllm_config.model_config.head_dtype,
        )

        pooler_config = vllm_config.model_config.pooler_config
        assert pooler_config is not None
        self.pooler = pooler_for_token_embed(
            pooler_config,
            projector=self.custom_text_proj,
        )


@default_pooling_type(seq_pooling_type="CLS", tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen2VLMultiModalProcessor,
    info=ColQwen2ProcessingInfo,
    dummy_inputs=Qwen2VLDummyInputsBuilder,
)
class ColQwen2Model(
    _ColQwen2Base, Qwen2VLForConditionalGeneration, SupportsLateInteraction
):
    """ColQwen2 with a Qwen2-VL backbone."""

    hf_to_vllm_mapper = _COLQWEN2_WEIGHTS_MAPPER


@default_pooling_type(seq_pooling_type="CLS", tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    Qwen2_5_VLMultiModalProcessor,
    info=ColQwen2_5ProcessingInfo,
    dummy_inputs=Qwen2_5_VLDummyInputsBuilder,
)
class ColQwen2_5Model(
    _ColQwen2Base, Qwen2_5_VLForConditionalGeneration, SupportsLateInteraction
):
    """ColQwen2 with a Qwen2.5-VL backbone."""

    hf_to_vllm_mapper = _COLQWEN2_WEIGHTS_MAPPER
