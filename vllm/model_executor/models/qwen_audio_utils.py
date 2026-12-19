# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audio sample counts and padding for Qwen processor budgets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from operator import index
from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.multimodal.cache import BaseMultiModalProcessorCache
from vllm.multimodal.inputs import HfAudioItem
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseProcessingInfo,
    ProcessorInputs,
    PromptUpdateDetails,
    TimingContext,
)
from vllm.utils.math_utils import round_up


def audio_int_option(
    options: Mapping[str, Any], key: str, default: int, *, minimum: int = 0
) -> int:
    value = options.get(key)
    if value is None:
        return default
    try:
        result = index(value)
    except TypeError as exc:
        raise VLLMValidationError(
            f"{key} must be an integer.", parameter="mm_processor_kwargs"
        ) from exc
    if result < minimum:
        raise VLLMValidationError(
            f"{key} must be at least {minimum}.", parameter="mm_processor_kwargs"
        )
    return result


def audio_padding(
    options: Mapping[str, object], default_length: int
) -> tuple[int, int]:
    length = audio_int_option(options, "max_length", default_length)
    multiple = audio_int_option(options, "pad_to_multiple_of", 1, minimum=1)
    return round_up(length or default_length, multiple), multiple


@dataclass(slots=True, kw_only=True)
class _AudioPromptUpdate(PromptUpdateDetails):
    # Prompt updates are retained even by metadata-only sender caches.
    num_samples: int


def audio_prompt_update(
    mm_items: MultiModalDataItems, item_idx: int, tokens: list[int]
) -> PromptUpdateDetails:
    items = mm_items.get("audio")
    if isinstance(items, AudioProcessorItems):
        return _AudioPromptUpdate(
            full=tokens, num_samples=items.get_audio_length(item_idx)
        )
    return PromptUpdateDetails(full=tokens)


def audio_lengths(
    audios: Sequence[HfAudioItem | None],
    cache: BaseMultiModalProcessorCache | None = None,
    hashes: Sequence[str] = (),
) -> list[int]:
    lengths: list[int] = []
    missing: list[str] = []
    for i, audio in enumerate(audios):
        if cache is not None and hashes:
            updates = cache.get_cached_prompt_updates(hashes[i])
            if updates and isinstance(update := updates[0].content, _AudioPromptUpdate):
                lengths.append(update.num_samples)
                continue
        if audio is None:
            missing.append(str(i))
        else:
            lengths.append(len(audio))
    if missing:
        indices = ", ".join(missing)
        raise ValueError(
            f"Cache miss for audio at index {indices} but data is not provided."
        )
    return lengths


def prepare_audio_budget_inputs(
    info: BaseProcessingInfo, inputs: ProcessorInputs, timing_ctx: TimingContext
) -> tuple[ProcessorInputs, list[int]]:
    """Count the full prompt before the cache removes hits from the HF batch."""
    cache = inputs.cache
    items = inputs.mm_data_items.get("audio")
    if cache is None or not isinstance(items, AudioProcessorItems):
        return inputs, []

    uuids = (inputs.mm_uuid_items or {}).get("audio", ())
    hashes = inputs.mm_hashes_override
    if not hashes and any(u is not None for u in uuids):
        with timing_ctx.record("get_mm_hashes"):
            hashes = inputs.get_mm_hashes(
                info.model_id, info.ctx.get_mm_config().mm_hasher_algorithm
            )
        inputs = replace(inputs, mm_hashes_override=hashes)
    return inputs, audio_lengths(
        items.get_all(), cache, hashes["audio"] if hashes else ()
    )
