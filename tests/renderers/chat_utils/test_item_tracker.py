# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import gc
import weakref
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.renderers import ChatParams
from vllm.renderers.chat_utils import AsyncMultiModalItemTracker
from vllm.renderers.chat_utils.item_tracker import (
    _get_embeds_data,
    _resolve_vision_chunk_items,
)
from vllm.renderers.hf import HfRenderer, rebuild_mm_uuids_from_mm_data
from vllm.tokenizers import cached_tokenizer_from_config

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


@pytest.mark.asyncio
async def test_chat_requests_reuse_renderer_mm_processor(monkeypatch):
    """Only the renderer builds a processor; chat requests must not build more."""
    model_config = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct", limit_mm_per_prompt={"image": 1}
    ).model_config
    renderer = HfRenderer(
        VllmConfig(model_config=model_config),
        cached_tokenizer_from_config(model_config),
    )
    create_processor = MagicMock(side_effect=AssertionError("built a new processor"))
    monkeypatch.setattr(MULTIMODAL_REGISTRY, "create_processor", create_processor)
    # An empty image with a UUID needs no download
    image = {"type": "image_url", "image_url": None, "uuid": "image-0"}
    messages = [{"role": "user", "content": [image]}]
    try:
        _, prompt = renderer.render_messages(messages, ChatParams())
        _, prompt_async = await renderer.render_messages_async(messages, ChatParams())
    finally:
        renderer.shutdown()

    assert prompt.get("multi_modal_uuids") == {"image": ["image-0"]}
    assert prompt_async.get("multi_modal_uuids") == {"image": ["image-0"]}
    create_processor.assert_not_called()


class _Media:
    def __init__(self, media: object):
        self.media = media


class _VideoChunkSplitter:
    def __init__(self, chunks: list[dict[str, object]]):
        self._chunks = chunks

    def split_video_chunks(self, video_data: object) -> list[dict[str, object]]:
        return self._chunks


class _FailingVideoChunkSplitter:
    def split_video_chunks(self, video_data: object) -> list[dict[str, object]]:
        raise ValueError("split failed")


def _video_chunks(count: int) -> list[dict[str, object]]:
    return [
        {"video_chunk": [f"frame-{i}"], "prompt": f"prompt-{i}"} for i in range(count)
    ]


def _assert_chunk_uuids(
    processed_chunks: list[object],
    uuids: list[str | None],
    expected_uuids: list[str | None],
) -> None:
    assert uuids == expected_uuids
    assert len(processed_chunks) == len(expected_uuids)
    for chunk, expected_uuid in zip(processed_chunks, expected_uuids):
        if isinstance(chunk, dict):
            assert chunk.get("uuid") == expected_uuid


def test_resolve_vision_chunk_split_video_with_uuid():
    """Split video chunks reuse f"{uuid}-{i}" in both outputs."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, "video-1")],
        _VideoChunkSplitter(_video_chunks(2)),
        ["video"],
    )

    _assert_chunk_uuids(processed, uuids, ["video-1-0", "video-1-1"])
    assert [chunk["type"] for chunk in processed] == ["video_chunk", "video_chunk"]
    rebuilt = rebuild_mm_uuids_from_mm_data(
        {"vision_chunk": uuids}, {"vision_chunk": processed}
    )
    assert rebuilt["vision_chunk"] == ["video-1-0", "video-1-1"]


def test_resolve_vision_chunk_split_video_without_uuid():
    """Anonymous split chunks keep None so they can be hashed by content."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, None)],
        _VideoChunkSplitter(_video_chunks(2)),
        ["video"],
    )

    _assert_chunk_uuids(processed, uuids, [None, None])
    rebuilt = rebuild_mm_uuids_from_mm_data(
        {"vision_chunk": uuids}, {"vision_chunk": processed}
    )
    assert rebuilt["vision_chunk"] == [None, None]


def test_resolve_vision_chunk_split_video_single_chunk_with_uuid():
    """A splitter that returns one chunk still uses the f"{uuid}-0" identifier."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, "video-1")],
        _VideoChunkSplitter(_video_chunks(1)),
        ["video"],
    )

    _assert_chunk_uuids(processed, uuids, ["video-1-0"])
    rebuilt = rebuild_mm_uuids_from_mm_data(
        {"vision_chunk": uuids}, {"vision_chunk": processed}
    )
    assert rebuilt["vision_chunk"] == ["video-1-0"]


def test_resolve_vision_chunk_mixed_images_and_videos():
    """Images keep original UUIDs while split videos expand in lockstep."""
    image_a = _Media("image-a")
    image_b = _Media("image-b")
    video_a = object()
    video_b = object()
    processed, uuids = _resolve_vision_chunk_items(
        [
            (image_a, "image-1"),
            (video_a, None),
            (image_b, None),
            (video_b, "video-2"),
        ],
        _VideoChunkSplitter(_video_chunks(2)),
        ["image", "video", "image", "video"],
    )

    expected_uuids = ["image-1", None, None, None, "video-2-0", "video-2-1"]
    _assert_chunk_uuids(processed, uuids, expected_uuids)
    assert [chunk["type"] for chunk in processed] == [
        "image",
        "video_chunk",
        "video_chunk",
        "image",
        "video_chunk",
        "video_chunk",
    ]
    rebuilt = rebuild_mm_uuids_from_mm_data(
        {"vision_chunk": uuids}, {"vision_chunk": processed}
    )
    assert rebuilt["vision_chunk"] == expected_uuids


def test_resolve_vision_chunk_without_splitter():
    """Unsplit videos keep the original UUID, including None."""
    image = _Media("image-a")
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(image, "image-1"), (video, None), (object(), "video-2")],
        object(),
        ["image", "video", "video"],
    )

    assert processed[1] is video
    _assert_chunk_uuids(processed, uuids, ["image-1", None, "video-2"])


def test_resolve_vision_chunk_splitter_failure():
    """A failed split keeps the original video UUID aligned with fallback data."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, "video-1")],
        _FailingVideoChunkSplitter(),
        ["video"],
    )

    assert processed == [video]
    assert uuids == ["video-1"]


def test_resolve_vision_chunk_splitter_failure_without_uuid():
    """Fallback videos without a UUID keep None."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, None)],
        _FailingVideoChunkSplitter(),
        ["video"],
    )

    assert processed == [video]
    assert uuids == [None]


def test_resolve_vision_chunk_splitter_failure_after_partial_emit():
    """Chunks emitted before a split error stay aligned with returned UUIDs."""
    video = object()
    processed, uuids = _resolve_vision_chunk_items(
        [(video, "video-1")],
        _VideoChunkSplitter(
            [
                {"video_chunk": ["frame-0"], "prompt": "prompt-0"},
                {"video_chunk": ["frame-1"]},
            ]
        ),
        ["video"],
    )

    assert len(processed) == 2
    assert processed[0]["uuid"] == "video-1-0"
    assert processed[1] is video
    assert uuids == ["video-1-0", "video-1"]
