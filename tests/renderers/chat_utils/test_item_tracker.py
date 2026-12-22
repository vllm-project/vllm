# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import gc
import weakref
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    MultiModalItemTracker,
)
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data

from ...models.utils import build_model_context


@pytest.mark.parametrize(
    ("rows", "extra", "valid"),
    [
        pytest.param((4, 4), {}, True, id="valid"),
        pytest.param((4, 4), {"unused": torch.zeros(1)}, True, id="valid-unknown-key"),
        pytest.param((5, 3), {}, False, id="shifted"),
        pytest.param((4, 3), {}, False, id="short-total"),
        pytest.param((4, 5), {}, False, id="long-total"),
        pytest.param((3,), {}, False, id="single-short"),
        # A key the model does not know must not disable the check.
        pytest.param(
            (5, 3), {"unused": torch.zeros(1)}, False, id="shifted-unknown-key"
        ),
    ],
)
def test_get_embeds_data_checks_rows_per_item(rows, extra, valid):
    """Each item's rows must match its metadata, even if the total matches."""
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct", limit_mm_per_prompt={"image": 2}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    hidden_size = ctx.model_config.get_inputs_embeds_size()
    # A 4x4 patch grid merges 2x2 into 4 embedding rows.
    items = [
        {
            "image_grid_thw": torch.tensor([1, 4, 4]),
            "image_embeds": torch.zeros(num_rows, hidden_size),
            **extra,
        }
        for num_rows in rows
    ]
    if valid:
        merged = _get_embeds_data("image", items, processor)
        assert merged["image_embeds"].shape == (sum(rows), hidden_size)
    else:
        with pytest.raises(VLLMValidationError, match="image_embeds"):
            _get_embeds_data("image", items, processor)


@pytest.mark.asyncio
async def test_resolve_items_runs_modalities_concurrently_and_preserves_order():
    """Media fetches overlap while modality and item order are preserved."""
    active_fetches = 0
    max_active_fetches = 0

    async def _fetch(name: str, delay: float):
        nonlocal active_fetches, max_active_fetches
        active_fetches += 1
        max_active_fetches = max(max_active_fetches, active_fetches)
        try:
            await asyncio.sleep(delay)
            return name, f"{name}-uuid"
        finally:
            active_fetches -= 1

    tracker = AsyncMultiModalItemTracker(MagicMock(is_multimodal_model=True))
    tracker.__dict__["mm_processor"] = MagicMock()
    tracker._items_by_modality["video"] = [
        lambda: _fetch("video-0", 0.02),
        lambda: _fetch("video-1", 0.01),
    ]
    tracker._items_by_modality["image"] = [
        lambda: _fetch("image-0", 0.02),
        lambda: _fetch("image-1", 0.01),
    ]
    tracker._items_by_modality["audio"] = [
        lambda: _fetch("audio-0", 0.02),
        lambda: _fetch("audio-1", 0.01),
    ]

    mm_data, mm_uuids = await tracker.resolve_items()

    assert mm_data is not None
    assert mm_uuids is not None
    assert max_active_fetches == 6
    assert list(mm_data) == ["image", "audio", "video"]
    assert list(mm_uuids) == ["image", "audio", "video"]
    assert mm_data == {
        "image": ["image-0", "image-1"],
        "audio": ["audio-0", "audio-1"],
        "video": ["video-0", "video-1"],
    }
    assert mm_uuids == {
        "image": ["image-0-uuid", "image-1-uuid"],
        "audio": ["audio-0-uuid", "audio-1-uuid"],
        "video": ["video-0-uuid", "video-1-uuid"],
    }


@pytest.mark.asyncio
async def test_resolve_items_does_not_leak_tasks_on_partial_failure():
    """Regression test: one failing media fetch must not abandon the other
    still-in-flight fetches across modality batches.

    Before the fix, `resolve_items` gathered per-modality fetches with plain
    `asyncio.gather`, so the first exception propagated immediately while
    sibling fetches (real network/thread-pool work in production) kept
    running detached, with nothing left to await or cancel them.
    """

    async def _fetch(should_fail: bool, delay: float):
        if should_fail:
            await asyncio.sleep(0.01)
            raise ValueError("simulated fetch failure")
        await asyncio.sleep(delay)
        return ("decoded", None)

    tracker = AsyncMultiModalItemTracker(MagicMock())
    tracker._items_by_modality["image"] = [
        lambda: _fetch(True, 0),
        lambda: _fetch(False, 0.2),
        lambda: _fetch(False, 0.2),
    ]
    tracker._items_by_modality["audio"] = [lambda: _fetch(False, 0.2)]
    tracker._items_by_modality["video"] = [lambda: _fetch(False, 0.2)]

    tasks_before = asyncio.all_tasks()
    with pytest.raises(ValueError, match="simulated fetch failure"):
        await tracker.resolve_items()

    leaked_tasks = asyncio.all_tasks() - tasks_before
    assert not leaked_tasks, (
        f"resolve_items left {len(leaked_tasks)} task(s) running after "
        f"raising: {leaked_tasks}"
    )


MISTRAL_MODEL_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
PHI3V_MODEL_ID = "microsoft/Phi-3.5-vision-instruct"


@pytest.fixture(scope="function")
def mistral_model_config():
    return ModelConfig(
        MISTRAL_MODEL_ID,
        runner="generate",
        limit_mm_per_prompt={
            "image": 2,
        },
    )


@pytest.fixture(scope="function")
def phi3v_model_config():
    return ModelConfig(
        PHI3V_MODEL_ID,
        runner="generate",
        trust_remote_code=True,
        limit_mm_per_prompt={
            "image": 2,
        },
    )


@pytest.mark.parametrize(
    "tracker_cls",
    [MultiModalItemTracker, AsyncMultiModalItemTracker],
)
def test_tracker_media_io_kwargs_mistral_disables_image_orientation(
    mistral_model_config,
    tracker_cls,
):
    """The Mistral chat template re-decodes images from their source bytes
    without EXIF normalization; vLLM's decode must match it or the image
    token grids computed from the two decodes disagree."""
    tracker = tracker_cls(mistral_model_config)

    assert tracker.uses_mistral_chat_template
    assert tracker.media_io_kwargs == {"image": {"normalize_orientation": False}}


@pytest.mark.parametrize(
    "tracker_cls",
    [MultiModalItemTracker, AsyncMultiModalItemTracker],
)
def test_tracker_media_io_kwargs_non_mistral_keeps_default(
    phi3v_model_config,
    tracker_cls,
):
    tracker = tracker_cls(phi3v_model_config)

    assert not tracker.uses_mistral_chat_template
    assert (
        (tracker.media_io_kwargs or {})
        .get("image", {})
        .get("normalize_orientation", True)
    )


@pytest.mark.asyncio
async def test_resolve_items_breaks_parser_reference_cycle():
    """Resolving items clears tracked callbacks so the parser <-> tracker
    reference cycle is freed by refcounting without cyclic GC.
    """

    async def _run() -> tuple[weakref.ref, weakref.ref]:
        model_config = MagicMock(
            is_multimodal_model=True,
            allowed_local_media_path=None,
            allowed_media_domains=None,
            multimodal_config=None,
        )
        model_config.hf_config.use_unified_vision_chunk = False
        tracker = AsyncMultiModalItemTracker(model_config)
        tracker.__dict__["mm_processor"] = MagicMock()
        tracker.__dict__["model_cls"] = MagicMock()
        parser = tracker.create_parser()
        parser.parse_video(None, uuid="video-0")
        mm_data, mm_uuids = await tracker.resolve_items()
        assert mm_data == {"video": [None]}
        assert mm_uuids == {"video": ["video-0"]}
        return weakref.ref(tracker), weakref.ref(parser)

    gc.collect()
    gc.disable()
    try:
        tracker_ref, parser_ref = await _run()
        assert tracker_ref() is None
        assert parser_ref() is None
    finally:
        gc.enable()
        gc.collect()


@pytest.mark.asyncio
async def test_resolve_items_clears_tracked_items_on_failure():
    """Tracked callbacks are cleared even when a media fetch fails."""

    async def _fail():
        raise ValueError("simulated fetch failure")

    tracker = AsyncMultiModalItemTracker(MagicMock())
    tracker._items_by_modality["video"] = [_fail]

    with pytest.raises(ValueError, match="simulated fetch failure"):
        await tracker.resolve_items()

    assert not tracker._items_by_modality
