# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SigLIP2 NaFlex embedding model for variable-resolution images."""

from collections.abc import Iterable, Mapping
from math import isqrt
from typing import Annotated, Literal

import torch
from torch import nn
from transformers import (
    BatchFeature,
    Siglip2Config,
    Siglip2Processor,
    Siglip2VisionConfig,
)

from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.offloader import get_offloader
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import ImageSize
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d

from .interfaces import MultiModalEmbeddings
from .lfm2_siglip2 import Siglip2VisionTransformer
from .siglip import (
    SiglipDummyInputsBuilder,
    SiglipEmbeddingModel,
    SiglipMultiheadAttentionPoolingHead,
    SiglipMultiModalProcessor,
    SiglipProcessingInfo,
    SiglipVisionTransformer,
)
from .utils import AutoWeightsLoader


class Siglip2ImagePixelInputs(TensorSchema):
    """Dimensions:
    - bn: Batch size * number of images
    - p: Maximum number of patches per image
    - d: Patch dimension (num_channels * patch_size * patch_size)
    """

    type: Literal["pixel_values"]
    pixel_values: Annotated[
        torch.Tensor | list[torch.Tensor],
        TensorShape("bn", "p", "d", dynamic_dims={"p"}),
    ]
    spatial_shapes: Annotated[torch.Tensor, TensorShape("bn", 2)]


class Siglip2ProcessingInfo(SiglipProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(Siglip2Config)

    def get_hf_processor(self, **kwargs: object):
        return self.ctx.get_hf_processor(Siglip2Processor, **kwargs)

    def get_num_image_tokens(self, *, image_width: int, image_height: int) -> int:
        # The attention pooling head reduces each image to a single token.
        return 1

    def get_image_size_with_most_features(self) -> ImageSize:
        image_processor = self.get_hf_processor().image_processor
        max_patches = image_processor.max_num_patches
        patch_size = image_processor.patch_size
        # Exactly `max_patches` patches, as close to square as possible.
        h = next(h for h in range(isqrt(max_patches), 0, -1) if max_patches % h == 0)
        return ImageSize(width=max_patches // h * patch_size, height=h * patch_size)


class Siglip2MultiModalProcessor(SiglipMultiModalProcessor):
    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(
            pixel_values=MultiModalFieldConfig.batched("image"),
            spatial_shapes=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
        )


class Siglip2NaFlexVisionTransformer(Siglip2VisionTransformer):
    hf_to_vllm_mapper = SiglipVisionTransformer.hf_to_vllm_mapper

    def __init__(
        self,
        config: Siglip2VisionConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        input_norm: nn.Module | None = None,
    ) -> None:
        super().__init__(
            config, quant_config=quant_config, prefix=prefix, input_norm=input_norm
        )
        self.head = SiglipMultiheadAttentionPoolingHead(
            config,  # type: ignore[arg-type]
            quant_config=quant_config,
            prefix=f"{prefix}.head",
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


@MULTIMODAL_REGISTRY.register_processor(
    Siglip2MultiModalProcessor,
    info=Siglip2ProcessingInfo,
    dummy_inputs=SiglipDummyInputsBuilder,
)
class Siglip2EmbeddingModel(SiglipEmbeddingModel):
    def _init_vision_model(self, vllm_config: VllmConfig, prefix: str) -> nn.Module:
        return Siglip2NaFlexVisionTransformer(
            self.config.vision_config,
            quant_config=vllm_config.quant_config,
            prefix=prefix,
            input_norm=build_mm_input_norm(vllm_config.model_config),
        )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return []

        image_input = Siglip2ImagePixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            spatial_shapes=kwargs.pop("spatial_shapes"),
        )
        pixel_values = image_input["pixel_values"]
        spatial_shapes = image_input["spatial_shapes"]

        # Pack the unpadded patches so the encoder runs without padding.
        lengths_cpu = spatial_shapes.prod(dim=-1).to(torch.int32)
        lengths = lengths_cpu.tolist()
        packed = torch.cat([pv[:n] for pv, n in zip(pixel_values, lengths)])
        cu_seqlens = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_seqlens[1:] = lengths_cpu.cumsum(0)

        with get_offloader().onload(self.vision_model):
            hidden_states = self.vision_model(
                packed.unsqueeze(0),
                spatial_shapes,
                async_tensor_h2d(cu_seqlens, packed.device),
                lengths_cpu.max().reshape(1),
            )[0]
            head = self.vision_model.head
            return torch.cat([head(h[None]) for h in hidden_states.split(lengths)])
