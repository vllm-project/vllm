# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared Qwen4Exp multimodal processing."""

from functools import cached_property

from transformers import ProcessorMixin, Qwen4ExpConfig
from transformers.models.qwen3_vl import Qwen3VLProcessor

from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    def get_hf_processor(self, **kwargs: object) -> ProcessorMixin:
        # Let AutoProcessor resolve `auto_map` (Qwen4VLProcessor) when present.
        return self._apply_video_frame_limits(
            self.ctx.get_hf_processor(**kwargs), kwargs
        )


class Qwen4ExpMultiModalProcessor(Qwen3VLMultiModalProcessor):
    @cached_property
    def _expands_only_video_token(self) -> bool:
        # Qwen4VLProcessor always keeps outer `<|vision_start|>`/`<|vision_end|>`
        # markers; Qwen3VLProcessor keeps them only before Transformers 5.25.
        return super()._expands_only_video_token or not isinstance(
            self.info.get_hf_processor(), Qwen3VLProcessor
        )
