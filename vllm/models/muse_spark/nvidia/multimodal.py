# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark Omni for NVIDIA GPUs: the shared Omni towers over the CUDA text stack."""

from dataclasses import asdict

from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.models.muse_spark.common.omni import (
    OMNI_WEIGHTS_MAPPER,
    MuseSparkOmniMixin,
    register_omni_processor,
)

from .model import MuseSparkForCausalLM, MuseSparkWeightsMapper


@register_omni_processor
class MuseSparkForConditionalGeneration(
    MuseSparkOmniMixin, MuseSparkForCausalLM, SupportsMultiModal
):
    """Muse Spark Omni: text stack plus NaViT vision and waveform audio."""

    hf_to_vllm_mapper = MuseSparkWeightsMapper(**asdict(OMNI_WEIGHTS_MAPPER))


__all__ = ["MuseSparkForConditionalGeneration"]
