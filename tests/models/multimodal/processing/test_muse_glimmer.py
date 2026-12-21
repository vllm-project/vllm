# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
from PIL import Image

from vllm.config import SchedulerConfig, VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.processing import BaseMultiModalProcessor

from ...utils import build_model_context

MODEL_ID = "meta-models/Muse-Glimmer-30B"


def _video(num_frames: int, height: int, width: int) -> tuple[np.ndarray, dict]:
    return (
        np.zeros((num_frames, height, width, 3), dtype=np.uint8),
        {
            "fps": 2.0,
            "duration": num_frames / 2.0,
            "total_num_frames": num_frames,
            "frames_indices": list(range(num_frames)),
            "video_backend": "opencv",
            "do_sample_frames": False,
        },
    )


def _processor_for_video() -> BaseMultiModalProcessor:
    ctx = build_model_context(
        MODEL_ID,
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    return MULTIMODAL_REGISTRY.create_processor(ctx.model_config)


def test_data_parser_keeps_video_metadata():
    """The HF processor needs the loader's fps / frame indices for `Time:`
    labels; the default parser strips them (#76073)."""
    processor = _processor_for_video()

    assert processor.info.data_parser.video_needs_metadata is True

    frames, meta = _video(num_frames=4, height=64, width=64)
    parsed = processor.info.parse_mm_data({"video": [(frames, meta)]})
    assert len(parsed["video"]) == 1
    # The parser hands the processor a (frames, metadata) tuple.
    item = parsed["video"][0]
    assert isinstance(item, tuple) and len(item) == 2
    assert item[1]["fps"] == meta["fps"]
    assert item[1]["frames_indices"] == meta["frames_indices"]


def test_dummy_videos_carry_metadata():
    """Warmup / profiling go through the same parser, so dummy videos must
    satisfy `video_needs_metadata` too."""
    processor = _processor_for_video()
    dummy = processor.dummy_inputs.get_dummy_mm_data(
        4096, {"video": 1}, MultiModalDummyOptions()
    )
    item = dummy["video"][0]
    assert isinstance(item, tuple) and len(item) == 2
    assert item[1]["fps"] > 0
    assert item[1]["total_num_frames"] == item[0].shape[0]
    # And the parser accepts it.
    parsed = processor.info.parse_mm_data(dummy)
    assert len(parsed["video"]) == 1


def _budget_and_dummy(
    modality: str, mm_processor_kwargs: dict[str, object] | None
) -> tuple[int, int]:
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs=mm_processor_kwargs,
        limit_mm_per_prompt={"image": 0, "video": 0} | {modality: 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len,
        mm_counts={modality: 1},
    )
    assert tokens is not None
    dummy = processor.get_dummy_mm_inputs({modality: 1})["mm_placeholders"][modality]
    return tokens[modality], dummy[0].get_num_embeds()


@pytest.mark.parametrize(
    ("modality", "scope", "key", "value"),
    [
        ("image", "images_kwargs", "max_image_tokens", 8192),
        ("video", "videos_kwargs", "max_video_frame_tokens", 576),
    ],
)
def test_profiling_reads_scoped_processor_kwargs(
    modality: str, scope: str, key: str, value: int
):
    flat = _budget_and_dummy(modality, {key: value})
    scoped = _budget_and_dummy(modality, {scope: {key: value}})

    assert flat != _budget_and_dummy(modality, None)
    assert scoped == flat


@pytest.mark.parametrize(
    ("modality", "key", "value"),
    [
        ("image", "max_image_tokens", 8192),
        ("video", "max_video_frame_tokens", 288),
    ],
)
def test_dummy_fills_budget_for_non_square_token_limits(
    modality: str, key: str, value: int
):
    budget, dummy = _budget_and_dummy(modality, {key: value})

    assert dummy == budget


@pytest.mark.parametrize(
    ("loader_frames", "num_frames"),
    [(None, 96), (97, 97), (128, 128), (129, 129), (-1, 200)],
)
def test_video_budget_covers_loader_frames(loader_frames: int | None, num_frames: int):
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={
            "max_model_len": 20480,
            "media_io_kwargs": {"video": {"num_frames": loader_frames}},
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len, mm_counts={"video": 1}
    )
    assert tokens is not None
    processed = processor(
        processor.dummy_inputs.get_dummy_text({"video": 1}),
        mm_items=processor.info.parse_mm_data(
            {"video": [_video(num_frames, 336, 336)]}
        ),
        hf_processor_mm_kwargs={},
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    real = processed["mm_placeholders"]["video"][0].get_num_embeds()
    assert real <= tokens["video"]
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() == tokens["video"]


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "loader_frames", "modality", "shape", "within_limits"),
    [
        (None, None, "video", (98, 336, 336), False),
        (None, 128, "video", (130, 336, 336), False),
        (None, None, "video", (200, 112, 112), True),
        (None, 128, "video", (128, 336, 336), True),
        ({"do_resize": False}, None, "video", (2, 336, 364), True),
        ({"do_resize": False}, None, "video", (2, 336, 336), True),
        ({"do_resize": False}, None, "image", (1, 1792, 1820), False),
        ({"do_resize": False}, None, "image", (1, 1792, 1792), True),
    ],
)
def test_profiled_tokens_cover_items_within_limits(
    mm_processor_kwargs: dict[str, object] | None,
    loader_frames: int | None,
    modality: str,
    shape: tuple[int, int, int],
    within_limits: bool,
):
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={
            "max_model_len": 20480,
            "media_io_kwargs": (
                {"video": {"num_frames": loader_frames}} if loader_frames else {}
            ),
        },
        limit_mm_per_prompt={"image": 0, "video": 0} | {modality: 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    num_frames, height, width = shape
    if modality == "image":
        item: object = Image.new("RGB", (width, height))
    else:
        item = _video(num_frames, height, width)

    def process():
        return processor(
            processor.dummy_inputs.get_dummy_text({modality: 1}),
            mm_items=processor.info.parse_mm_data({modality: [item]}),
            hf_processor_mm_kwargs={},
        )

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len, mm_counts={modality: 1}
    )
    assert tokens is not None
    num_embeds = process()["mm_placeholders"][modality][0].get_num_embeds()
    assert (0 < num_embeds <= tokens[modality]) == within_limits


def test_frame_hint_shrinks_dummy_but_not_limit():
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={"max_model_len": 20480},
        limit_mm_per_prompt={"image": 0, "video": {"count": 1, "num_frames": 32}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=ctx.model_config.max_model_len, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    processed = processor(
        processor.dummy_inputs.get_dummy_text({"video": 1}),
        mm_items=processor.info.parse_mm_data({"video": [_video(96, 336, 336)]}),
        hf_processor_mm_kwargs={},
    )

    assert tokens is not None
    assert tokens["video"] == 6912
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() == 2304
    assert processed["mm_placeholders"]["video"][0].get_num_embeds() == 6912


@pytest.mark.parametrize(("num_frames", "dummy_tokens"), [(None, 2012), (6, 1728)])
def test_short_context_video_limit(num_frames: int | None, dummy_tokens: int):
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs={"max_video_frame_tokens": 576},
        model_config_kwargs={"max_model_len": 2048},
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, "num_frames": num_frames} if num_frames else 1,
        },
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=2048, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    processed = processor(
        processor.dummy_inputs.get_dummy_text({"video": 1}),
        mm_items=processor.info.parse_mm_data({"video": [_video(8, 448, 784)]}),
        hf_processor_mm_kwargs={},
    )

    assert tokens is not None
    assert tokens["video"] == 2012
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() == dummy_tokens
    assert processed["mm_placeholders"]["video"][0].get_num_embeds() == 1792
    assert len(processed["prompt_token_ids"]) <= 2048


@pytest.mark.parametrize(
    ("max_model_len", "group_tokens", "num_frames"),
    [(7043, 130, 102), (7296, 135, 102), (7039, 130, 102)],
)
def test_short_context_admits_low_resolution_videos_that_fit(
    max_model_len: int, group_tokens: int, num_frames: int
):
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={"max_model_len": max_model_len},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)

    def process():
        return processor(
            processor.dummy_inputs.get_dummy_text({"video": 1}),
            mm_items=processor.info.parse_mm_data(
                {"video": [_video(num_frames, 28, group_tokens * 28)]}
            ),
            hf_processor_mm_kwargs={},
        )

    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=max_model_len, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})
    processed = process()
    video_tokens = num_frames // 2 * group_tokens

    assert tokens is not None
    assert processed["mm_placeholders"]["video"][0].get_num_embeds() == video_tokens
    assert tokens["video"] >= video_tokens
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() >= video_tokens
    assert len(processed["prompt_token_ids"]) <= max_model_len


def test_unlimited_loader_frames_keep_dummy_prompt_within_context():
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={
            "max_model_len": 8191,
            "media_io_kwargs": {"video": {"num_frames": -1}},
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert len(dummy["prompt_token_ids"]) <= 8191


@pytest.mark.parametrize(
    ("max_num_seqs", "shapes", "max_profiled_tokens"),
    [(16, [(128, 280, 336)] * 2, 16384), (1, [(128, 336, 336)], 9216)],
)
def test_profile_covers_videos_scheduled_together(
    max_num_seqs: int, shapes: list[tuple[int, int, int]], max_profiled_tokens: int
):
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={
            "max_model_len": 32768,
            "media_io_kwargs": {"video": {"num_frames": 128}},
        },
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    scheduler_config = SchedulerConfig(
        max_model_len=32768,
        max_num_batched_tokens=16384,
        max_num_seqs=max_num_seqs,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    processor = budget.processor
    scheduled = sum(
        processor(
            processor.dummy_inputs.get_dummy_text({"video": 1}),
            mm_items=processor.info.parse_mm_data({"video": [_video(*shape)]}),
            hf_processor_mm_kwargs={},
        )["mm_placeholders"]["video"][0].get_num_embeds()
        for shape in shapes
    )
    merge_size = processor.info.get_hf_processor().video_processor.merge_size
    profiled = sum(
        int(item.get_data()["video_grid_thw"].prod()) // merge_size**2
        for _, item in budget.get_dummy_encoder_profile_inputs()
    )

    assert scheduled <= profiled <= max_profiled_tokens


@pytest.mark.parametrize(
    ("mm_processor_kwargs", "video_limit", "max_num_seqs", "profiled_tokens"),
    [
        ({"do_resize": False}, 1, 2, [1143, 905]),
        (
            {"do_resize": False},
            {"count": 1, "width": 448, "height": 336},
            2,
            [968, 968],
        ),
        (None, 1, 1, [1080]),
    ],
)
def test_unresized_video_budget_fills_short_context(
    mm_processor_kwargs: dict[str, object] | None,
    video_limit: int | dict[str, int],
    max_num_seqs: int,
    profiled_tokens: list[int],
):
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": 1152},
        limit_mm_per_prompt={"image": 0, "video": video_limit},
    )
    scheduler_config = SchedulerConfig(
        max_model_len=1152,
        max_num_batched_tokens=2048,
        max_num_seqs=max_num_seqs,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    processor = budget.processor
    processed = processor(
        processor.dummy_inputs.get_dummy_text({"video": 1}),
        mm_items=processor.info.parse_mm_data({"video": [_video(2, 896, 980)]}),
        hf_processor_mm_kwargs={"do_resize": False},
    )
    merge_size = processor.info.get_hf_processor().video_processor.merge_size
    profiled = [
        int(item.get_data()["video_grid_thw"].prod()) // merge_size**2
        for _, item in budget.get_dummy_encoder_profile_inputs()
    ]

    assert processed["mm_placeholders"]["video"][0].get_num_embeds() == 1120
    assert budget.mm_max_toks_per_item["video"] == 1143
    assert profiled == profiled_tokens


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        {"max_video_frame_tokens": 2048},
        {"videos_kwargs": {"max_video_frame_tokens": 2048}},
    ],
)
def test_video_budget_fits_context_below_one_full_group(
    mm_processor_kwargs: dict[str, object],
):
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs=mm_processor_kwargs,
        model_config_kwargs={"max_model_len": 1024},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokens = processor.info.get_mm_max_tokens_per_item(
        seq_len=1024, mm_counts={"video": 1}
    )
    dummy = processor.get_dummy_mm_inputs({"video": 1})

    assert tokens is not None
    assert tokens["video"] == 1015
    assert dummy["mm_placeholders"]["video"][0].get_num_embeds() == 1015


def test_profile_fills_tiny_context_with_small_frame_groups():
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs={"max_video_frame_tokens": 4},
        model_config_kwargs={"max_model_len": 200},
        limit_mm_per_prompt={"image": 0, "video": 4},
    )
    scheduler_config = SchedulerConfig(
        max_model_len=200,
        max_num_batched_tokens=8192,
        max_num_seqs=16,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    merge_size = budget.processor.info.get_hf_processor().video_processor.merge_size
    profiled = [
        int(item.get_data()["video_grid_thw"].prod()) // merge_size**2
        for _, item in budget.get_dummy_encoder_profile_inputs()
    ]

    assert profiled == [64] * 48


def test_profile_follows_hf_resize_with_flat_and_scoped_kwargs():
    ctx = build_model_context(
        MODEL_ID,
        mm_processor_kwargs={"do_resize": False, "images_kwargs": {"do_resize": True}},
        model_config_kwargs={"max_model_len": 1152},
        limit_mm_per_prompt={"image": 0, "video": 1},
    )
    scheduler_config = SchedulerConfig(
        max_model_len=1152,
        max_num_batched_tokens=2048,
        max_num_seqs=1,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    merge_size = budget.processor.info.get_hf_processor().video_processor.merge_size
    profiled = [
        int(item.get_data()["video_grid_thw"].prod()) // merge_size**2
        for _, item in budget.get_dummy_encoder_profile_inputs()
    ]

    assert profiled == [1080]


def test_profile_honors_rectangular_video_hint_at_short_context():
    ctx = build_model_context(
        MODEL_ID,
        model_config_kwargs={"max_model_len": 432},
        limit_mm_per_prompt={
            "image": 0,
            "video": {"count": 1, "num_frames": 6, "width": 336, "height": 252},
        },
    )
    scheduler_config = SchedulerConfig(
        max_model_len=432,
        max_num_batched_tokens=432,
        max_num_seqs=1,
        is_encoder_decoder=False,
    )
    budget = MultiModalBudget(
        VllmConfig(model_config=ctx.model_config, scheduler_config=scheduler_config),
        MULTIMODAL_REGISTRY,
        enable_cache=False,
    )
    processor = budget.processor
    processed = processor(
        processor.dummy_inputs.get_dummy_text({"video": 1}),
        mm_items=processor.info.parse_mm_data({"video": [_video(6, 252, 336)]}),
        hf_processor_mm_kwargs={},
    )
    merge_size = processor.info.get_hf_processor().video_processor.merge_size
    profiled = [
        int(item.get_data()["video_grid_thw"].prod()) // merge_size**2
        for _, item in budget.get_dummy_encoder_profile_inputs()
    ]

    assert profiled == [processed["mm_placeholders"]["video"][0].get_num_embeds()]
