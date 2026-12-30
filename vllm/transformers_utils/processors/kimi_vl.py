# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TypedDict

import numpy as np
import torch
from torchvision.transforms import functional as TF
from transformers import BatchFeature
from transformers.image_processing_utils import BaseImageProcessor
from transformers.image_utils import ImageInput, make_list_of_images
from transformers.utils import TensorType


class KimiVLImageProcessorKwargs(TypedDict, total=False):
    do_rescale: bool
    do_normalize: bool


class KimiVLImageProcessor(BaseImageProcessor):
    """Produce raw uint8 patches for device-side normalization."""

    model_type = "kimi_vl"
    valid_kwargs = KimiVLImageProcessorKwargs

    def __init__(
        self,
        image_processor: BaseImageProcessor,
    ) -> None:
        super().__init__()
        self.image_processor = image_processor

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "image_processor"), name)

    def preprocess(
        self,
        images: ImageInput,
        *,
        return_tensors: str | TensorType | None = None,
        **kwargs: object,
    ) -> BatchFeature:
        pixel_values = []
        image_grid_hws = []
        for image in make_list_of_images(images):
            image = self.image_processor.rescale(
                image, self.image_processor.merge_kernel_size
            )
            patches, image_grid_hw = self.image_processor.patchify(
                TF.pil_to_tensor(image.convert("RGB"))
            )
            pixel_values.append(patches)
            image_grid_hws.append(image_grid_hw)

        return BatchFeature(
            data={
                "pixel_values": torch.concat(pixel_values, dim=0),
                "image_grid_hws": np.array(image_grid_hws),
            },
            tensor_type=return_tensors,
        )
