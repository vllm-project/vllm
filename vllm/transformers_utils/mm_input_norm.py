# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

from vllm.transformers_utils.processor import get_processor_config
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

if TYPE_CHECKING:
    from vllm.config import ModelConfig


class NormParams(NamedTuple):
    """Effective per-channel normalization parameters before device dispatch."""

    image_mean: list[float]
    image_std: list[float]
    rescale_factor: float
    subtract_then_divide: bool = False

    @property
    def is_identity(self) -> bool:
        # Preserve the legacy affine identity check. The processor order uses
        # different rounded coefficients and must execute its own arithmetic.
        return not self.subtract_then_divide and all(
            math.isclose(self.rescale_factor / s, 1.0, rel_tol=1e-5, abs_tol=1e-8)
            and math.isclose(m / s, 0.0, rel_tol=1e-5, abs_tol=1e-8)
            for m, s in zip(self.image_mean, self.image_std)
        )


def _resolve_norm_params(config: dict, processor_cls: type | None) -> NormParams:
    from transformers.image_processing_backends import TorchvisionBackend

    mean = config.get("image_mean", getattr(processor_cls, "image_mean", None))
    std = config.get("image_std", getattr(processor_cls, "image_std", None))
    has_norm_params = mean is not None and std is not None
    do_normalize = config.get(
        "do_normalize", getattr(processor_cls, "do_normalize", has_norm_params)
    )
    do_rescale = config.get(
        "do_rescale", getattr(processor_cls, "do_rescale", has_norm_params)
    )

    if not do_normalize:
        mean, std = [0.0] * 3, [1.0] * 3
    scale = (
        config.get("rescale_factor", getattr(processor_cls, "rescale_factor", 1 / 255))
        if do_rescale
        else 1.0
    )
    assert scale is not None, "rescale_factor is still None after resolution."
    assert mean is not None, "image_mean is still None after resolution."
    assert std is not None, "image_std is still None after resolution."
    if isinstance(mean, (float, int)):
        mean = [mean] * (3 if isinstance(std, (float, int)) else len(std))
    if isinstance(std, (float, int)):
        std = [std] * len(mean)
    assert len(mean) == len(std), "image_mean and image_std have different lengths."

    # Only use this order for processors that inherit the standard torchvision
    # implementation, including the implementation shared by video processors.
    subtract_then_divide = bool(do_normalize) and all(
        getattr(processor_cls, name, None) is getattr(TorchvisionBackend, name)
        for name in (
            "rescale_and_normalize",
            "_fuse_mean_std_and_rescale_factor",
            "normalize",
        )
    )
    return NormParams(
        list(map(float, mean)),
        list(map(float, std)),
        float(scale),
        subtract_then_divide,
    )


def resolve_image_norm_params(
    model_config: "ModelConfig",
    config: dict,
    processor_kwargs: Mapping[str, object] | None,
) -> NormParams:
    from transformers.models.auto.image_processing_auto import (
        get_image_processor_class_from_name,
    )

    config = config.get("image_processor", config)
    if not any(
        key in config
        for key in (
            "image_processor_type",
            "do_normalize",
            "do_rescale",
            "image_mean",
            "image_std",
        )
    ):
        config = model_config.hf_image_processor_config
    config = config.get("media_proc_cfg", config)
    processor_kwargs = processor_kwargs or {}
    backend = processor_kwargs.get("backend")
    use_torchvision = backend == "torchvision" or (
        backend is None and processor_kwargs.get("use_fast") is not False
    )
    processor_type = config.get("image_processor_type")
    processor_cls = (
        get_image_processor_class_from_name(processor_type.removesuffix("Fast"))
        if processor_type and use_torchvision and not config.get("auto_map")
        else None
    )
    return _resolve_norm_params(config, processor_cls)


def can_share_mm_input_norm(
    model_config: "ModelConfig", processor_kwargs: Mapping[str, object] | None
) -> bool:
    """Whether the declared image and video processors can use one input norm."""
    from transformers.models.auto.video_processing_auto import (
        video_processor_class_from_name,
    )

    config = get_processor_config(model_config.model, revision=model_config.revision)
    video_config = (
        config.get("video_processor")
        or get_hf_file_to_dict(
            "video_preprocessor_config.json",
            model_config.model,
            revision=model_config.revision,
        )
        or (config if "video_processor_type" in config else None)
    )
    if not video_config:
        return True

    processor_type = video_config.get("video_processor_type")
    processor_cls = (
        video_processor_class_from_name(processor_type)
        if processor_type and not video_config.get("auto_map")
        else None
    )
    return _resolve_norm_params(
        video_config, processor_cls
    ) == resolve_image_norm_params(model_config, config, processor_kwargs)
