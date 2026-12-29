# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multimodal processing for prompts that were rendered and tokenized elsewhere."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EngineInput, MultiModalInput, TokensPrompt
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.multimodal.utils import build_mm_features

from .base import BaseRenderer
from .chat_utils import AsyncMultiModalItemTracker


@dataclass(frozen=True)
class ModalityInfo:
    """What a chat frontend needs to know to render items of one modality."""

    limit: int
    """The maximum number of items per prompt."""

    placeholder: str | None
    """The text for each item, or `None` if the prompt takes none."""


def get_modality_info(model_config: ModelConfig) -> dict[str, ModalityInfo]:
    """The input modalities of a multimodal model."""
    tracker = AsyncMultiModalItemTracker(model_config)
    limits = tracker.mm_processor.info.allowed_mm_limits
    return {
        modality: ModalityInfo(limit, tracker.get_placeholder_str(modality, 1))
        for modality, limit in limits.items()
    }


async def render_content_parts(
    renderer: BaseRenderer,
    token_ids: list[int],
    content_parts: Sequence[dict[str, Any]],
    *,
    mm_processor_kwargs: dict[str, Any] | None = None,
    media_io_kwargs: dict[str, dict[str, Any]] | None = None,
    cache_salt: str | None = None,
    skip_mm_cache: bool = False,
) -> EngineInput:
    """Load the media in `content_parts` and expand their placeholders in
    `token_ids`."""
    model_config = renderer.model_config
    mm_config = model_config.multimodal_config
    media_io_kwargs = merge_media_io_kwargs(
        mm_config.media_io_kwargs if mm_config else None, media_io_kwargs
    )
    tracker = AsyncMultiModalItemTracker(
        model_config,
        media_io_kwargs=media_io_kwargs,
        mm_processor=renderer.mm_processor,
    )
    mm_parser = tracker.create_parser(mm_processor_kwargs=mm_processor_kwargs)
    for part in content_parts:
        ptype = part.get("type", "")
        url = part.get("url")
        uuid = part.get("uuid")
        if ptype == "image_url":
            mm_parser.parse_image(url, uuid)
        elif ptype == "audio_url":
            mm_parser.parse_audio(url, uuid)
        elif ptype == "input_audio":
            audio = part.get("input_audio")
            if not isinstance(audio, dict) or not all(
                isinstance(audio.get(key), str) for key in ("data", "format")
            ):
                raise VLLMValidationError(
                    "input_audio requires data and format strings."
                )
            mm_parser.parse_input_audio(audio, uuid)
        elif ptype == "video_url":
            mm_parser.parse_video(url, uuid)
        else:
            raise VLLMValidationError("Unsupported content_parts type.")
    mm_data, mm_uuids = await tracker.resolve_items()
    prompt = TokensPrompt(prompt_token_ids=token_ids)
    if cache_salt is not None:
        prompt["cache_salt"] = cache_salt
    if mm_data:
        prompt["multi_modal_data"] = mm_data
    if mm_uuids:
        prompt["multi_modal_uuids"] = mm_uuids
    if mm_processor_kwargs is not None:
        prompt["mm_processor_kwargs"] = mm_processor_kwargs
    if media_io_kwargs is not None:
        prompt["media_io_kwargs"] = media_io_kwargs
    (engine_input,) = await renderer.render_cmpl_async(
        [prompt], skip_mm_cache=skip_mm_cache
    )
    return engine_input


async def process_content_parts(
    renderer: BaseRenderer,
    token_ids: list[int],
    content_parts: Sequence[dict[str, Any]],
) -> tuple[list[int], list[MultiModalFeatureSpec]]:
    """The expanded prompt and the engine's features, for a frontend that sends the
    request to the engine itself."""
    engine_input = await render_content_parts(
        renderer,
        token_ids,
        content_parts,
        # The sender cache would drop the data of items it has seen before
        skip_mm_cache=True,
    )
    mm_input = cast(MultiModalInput, engine_input)
    return mm_input["prompt_token_ids"], build_mm_features(mm_input)
