# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for OV2.5 multimodal processing."""

import os
from shutil import copyfile

import cv2
import numpy as np
import pytest
import regex as re
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from tests.multimodal.utils import create_video_from_image
from vllm.config import ModelConfig
from vllm.distributed.ec_transfer.ec_connector.utils import (
    PlaceholderMetadataResolver,
    collect_ec_item_metadata,
)
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.models.llava_onevision2 import prepare_codec_video_input
from vllm.model_executor.models.llava_onevision2_5 import (
    LlavaOnevision2_5DummyInputsBuilder,
    LlavaOnevision2_5ProcessingInfo,
    LlavaOnevision2_5VideoBackend,
    get_mrope_positions,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    PlaceholderRange,
    batched_tensors_equal,
)
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    VideoSourceMetadata,
    VideoTargetMetadata,
)
from vllm.renderers.chat_utils.item_tracker import _get_embeds_data
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path

from ...registry import HF_EXAMPLE_MODELS
from ...utils import build_model_context


def test_codec_cache_identity_changes_when_a_path_is_replaced(tmp_path):
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default, model_config_kwargs={"allowed_local_media_path": str(tmp_path)}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"old clip")
    video = prepare_codec_video_input(str(video_path))

    def video_hash():
        inputs = ProcessorInputs(
            prompt=[], mm_data_items=processor.info.parse_mm_data({"video": video})
        )
        return inputs.get_mm_hashes(model.default, "blake3")["video"][0]

    original_hash = video_hash()
    assert video_hash() == original_hash
    original_stat = video_path.stat()
    replacement = tmp_path / "replacement.mp4"
    replacement.write_bytes(b"new clip")
    os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    replacement.replace(video_path)
    assert video_hash() != original_hash


def test_frame_timestamps_are_exact_with_partial_cache_hits():
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default,
        mm_processor_kwargs={"min_pixels": 9216, "max_pixels": 9216},
        mm_processor_cache_gb=0.1,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    cache = MultiModalProcessorOnlyCache(ctx.model_config)

    def video(num_frames):
        return (
            np.zeros((num_frames, 96, 96, 3), dtype=np.uint8),
            {"fps": 20.0, "frames_indices": list(range(num_frames))},
        )

    def process(videos, cache=None):
        prompt = processor.dummy_inputs.get_dummy_text({"video": len(videos)})
        inputs = ProcessorInputs(
            prompt=tokenizer.encode(prompt, add_special_tokens=False),
            mm_data_items=processor.info.parse_mm_data({"video": videos}),
            cache=cache,
        )
        return processor.apply(inputs, TimingContext(enabled=False))

    short, long = video(4), video(8)
    first = process([short], cache)
    prompt = tokenizer.decode(first["prompt_token_ids"])
    assert re.findall(r"<[0-9.]+ seconds>", prompt) == [
        f"<{i / 20:.1f} seconds>" for i in range(4)
    ]
    uncached = process([short, long])
    cached = process([short, long], cache)
    assert cached["prompt_token_ids"] == uncached["prompt_token_ids"]
    assert batched_tensors_equal(
        cached["mm_kwargs"].get_data(), uncached["mm_kwargs"].get_data()
    )


@pytest.mark.parametrize(
    ("shape", "prefix", "options"),
    [
        ((96, 96), "", {"min_pixels": 9216, "max_pixels": 9216}),
        ((96, 96), "Explain this: ", {"min_pixels": 9216, "max_pixels": 9216}),
        ((12, 384), "", {"min_pixels": 3136, "max_pixels": 36864}),
    ],
)
def test_sampled_video_matches_public_processor(tmp_path, shape, prefix, options):
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(model.default, mm_processor_kwargs=options)
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    image = np.full((*shape, 3), (31, 127, 211), dtype=np.uint8)
    image_path, video_path = tmp_path / "frame.png", tmp_path / "clip.avi"
    assert cv2.imwrite(str(image_path), image)
    create_video_from_image(
        str(image_path), str(video_path), num_frames=2, fourcc="FFV1"
    )
    video = VIDEO_LOADER_REGISTRY.load("llava_onevision2_5").load_bytes(
        video_path.read_bytes(), num_frames=-1
    )
    prompt = (
        prefix + processor.dummy_inputs.get_dummy_text({"video": 1}) + "Describe it."
    )
    inputs = ProcessorInputs(
        prompt=tokenizer.encode(prompt, add_special_tokens=False),
        mm_data_items=processor.info.parse_mm_data({"video": video}),
    )
    output = processor.apply(inputs, TimingContext(enabled=False))
    reference = AutoProcessor.from_pretrained(
        get_non_weight_snapshot_path(model.default, revision=model.revision),
        trust_remote_code=model.trust_remote_code,
        **options,
    )(text=prompt, videos=str(video_path), **options)
    assert output["prompt_token_ids"] == reference["input_ids"][0].tolist()
    video_kwargs = output["mm_kwargs"]["video"][0]
    assert video_kwargs is not None
    torch.testing.assert_close(
        video_kwargs["video_grid_thw"].data, reference["image_grid_thw"]
    )
    pixels = video_kwargs["pixel_values_videos"].data
    torch.testing.assert_close(
        pixels, reference["pixel_values"].to(pixels.dtype), rtol=0, atol=0
    )


def test_codec_video_matches_public_processor(video_assets, tmp_path):
    pytest.importorskip("codec_video_prep")
    video = video_assets[0].video_path
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default, model_config_kwargs={"allowed_local_media_path": str(tmp_path)}
    )
    video_path = tmp_path / "video.mp4"
    copyfile(video, video_path)
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    prompt = tokenizer.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": "\nWhat is happening?"},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    codec_config = {
        "target_canvas": 4,
        "num_sampled_frames": 12,
        "max_pixels": 36864,
        "cache_root": str(tmp_path / "canvases"),
    }
    inputs = ProcessorInputs(
        prompt=tokenizer.encode(prompt, add_special_tokens=False),
        mm_data_items=processor.info.parse_mm_data(
            {"video": prepare_codec_video_input(str(video_path))}
        ),
        hf_processor_mm_kwargs={"codec_config": codec_config},
    )
    output = processor.apply(inputs, TimingContext(enabled=False))
    reference = AutoProcessor.from_pretrained(
        get_non_weight_snapshot_path(model.default, revision=model.revision),
        trust_remote_code=model.trust_remote_code,
    )(
        text=prompt,
        videos=str(video_path),
        video_backend="codec",
        codec_config=codec_config,
    )
    assert output["prompt_token_ids"] == reference["input_ids"][0].tolist()
    video_kwargs = output["mm_kwargs"]["video"][0]
    assert video_kwargs is not None
    for key, expected_key in (
        ("video_grid_thw", "image_grid_thw"),
        ("patch_positions_videos", "patch_positions"),
        ("pixel_values_videos", "pixel_values"),
    ):
        actual = video_kwargs[key].data
        torch.testing.assert_close(
            actual, reference[expected_key].to(actual.dtype), rtol=0, atol=0
        )


@pytest.mark.parametrize(
    ("count", "budget", "exceeds_budget"),
    [(1, 128 * 1024, False), (1, 64 * 1024, True), (2, 128 * 1024, True)],
)
def test_video_preprocessing_budget(monkeypatch, count, budget, exceeds_budget):
    monkeypatch.setenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", str(budget))
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default, mm_processor_kwargs={"min_pixels": 9216, "max_pixels": 9216}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    video = (
        np.zeros((1, 96, 96, 3), dtype=np.uint8),
        {"fps": 1.0, "frames_indices": [0]},
    )
    prompt = processor.dummy_inputs.get_dummy_text({"video": count})
    inputs = ProcessorInputs(
        processor.info.get_tokenizer().encode(prompt, add_special_tokens=False),
        processor.info.parse_mm_data({"video": [video] * count}),
    )
    timing = TimingContext(enabled=False)
    if exceeds_budget:
        with pytest.raises(
            VLLMValidationError, match="VLLM_MAX_MEDIA_PREPROCESSING_BYTES"
        ):
            processor.apply(inputs, timing)
    else:
        output = processor.apply(inputs, timing)
        assert len(output["mm_placeholders"]["video"]) == 1


@pytest.mark.parametrize("ec_consumer", [False, True])
@pytest.mark.parametrize("extra_field", ["image_embeds", "patch_positions"])
def test_image_parser_accepts_pixels_and_rejects_embeddings(ec_consumer, extra_field):
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    model.check_available_online(on_fail="skip")
    config = ModelConfig(
        model.default,
        revision=model.revision,
        trust_remote_code=model.trust_remote_code,
        enable_mm_embeds=True,
    )
    config.get_multimodal_config().allow_missing_mm_embeddings = ec_consumer
    info = MULTIMODAL_REGISTRY.get_processing_info(config)
    pixels = torch.zeros((96, 96, 3), dtype=torch.uint8)
    assert info.parse_mm_data({"image": pixels}).get_count("image") == 1
    data = {
        extra_field: torch.zeros(4, config.get_hidden_size()),
        "image_grid_thw": torch.tensor([[1, 6, 6]]),
    }
    with pytest.raises(VLLMValidationError, match="precomputed image embeddings"):
        info.parse_mm_data({"image": data})


def test_ec_consumer_rebuilds_images_from_published_metadata():
    """What the encoder publishes gives the prompt and positions of the raw images."""
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(model.default, limit_mm_per_prompt={"image": 2})
    mm_config = ctx.model_config.get_multimodal_config()
    mm_config.enable_mm_embeds = True
    encoder = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    prompt = encoder.dummy_inputs.get_dummy_text({"image": 2})
    images = [Image.new("RGB", size) for size in ((96, 144), (240, 96))]
    raw = encoder(prompt, mm_items=encoder.info.parse_mm_data({"image": images}))

    def features(output):
        items = zip(output["mm_kwargs"]["image"], output["mm_placeholders"]["image"])
        return [
            MultiModalFeatureSpec(
                data=data, modality="image", identifier=str(idx), mm_position=position
            )
            for idx, (data, position) in enumerate(items)
        ]

    published = collect_ec_item_metadata(
        features(raw), PlaceholderMetadataResolver(ctx.model_config)
    )
    metadata = [item["metadata"] for item in published.values()]
    data = {"image": _get_embeds_data("image", metadata, encoder)}
    with pytest.raises(VLLMValidationError, match="precomputed image embeddings"):
        encoder.info.parse_mm_data(data)

    mm_config.allow_missing_mm_embeddings = True
    consumer = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    remote = consumer(prompt, mm_items=consumer.info.parse_mm_data(data))
    assert remote["prompt_token_ids"] == raw["prompt_token_ids"]
    assert remote["mm_placeholders"] == raw["mm_placeholders"]
    expected, expected_delta = get_mrope_positions(
        raw["prompt_token_ids"], features(raw), 3
    )
    positions, delta = get_mrope_positions(
        remote["prompt_token_ids"], features(remote), 3
    )
    torch.testing.assert_close(positions, expected)
    assert delta == expected_delta


@pytest.mark.parametrize(
    "grid",
    [
        [1, -18, -33],
        [1, 1, 594],
        [1, 594, 1],
        [1, 51, 6510615555426900582],  # the int64 product wraps to 594
        [1.0, 18.0, 33.0],
    ],
)
def test_ec_consumer_rejects_malformed_image_grid(grid):
    """A grid with the size of the valid [1, 18, 33] must not reach the engine."""
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(model.default)
    mm_config = ctx.model_config.get_multimodal_config()
    mm_config.enable_mm_embeds = mm_config.allow_missing_mm_embeddings = True
    info = MULTIMODAL_REGISTRY.get_processing_info(ctx.model_config)
    with pytest.raises(VLLMValidationError, match="image_grid_thw must contain"):
        info.parse_mm_data({"image": {"image_grid_thw": torch.tensor([grid])}})


def test_hf_processor_uses_engine_tokenizer():
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(model.default)
    snapshot = get_non_weight_snapshot_path(model.default, revision=model.revision)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, trust_remote_code=model.trust_remote_code
    )
    marker = "<ov25_tokenizer_override>"
    assert tokenizer.add_tokens([marker]) == 1
    processor = MULTIMODAL_REGISTRY.create_processor(
        ctx.model_config, tokenizer=tokenizer
    )
    assert marker in processor.info.get_hf_processor().tokenizer.get_vocab()


def feature(times, *, offset=1, modality="image", mask=None):
    positions = torch.tensor(
        [
            [t, h + dh, w + dw]
            for t in times
            for h in (0, 3)
            for w in (0, 3)
            for dh in range(3)
            for dw in range(3)
        ],
        dtype=torch.long,
    )
    key = "patch_positions_videos" if modality == "video" else "patch_positions"
    field = MultiModalFieldConfig.flat_from_sizes(
        modality, torch.tensor([len(positions)])
    )
    elems = field.build_elems(key, positions)
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem({key: elems[0]}),
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(
            offset=offset,
            length=4 * len(times) if mask is None else len(mask),
            is_embed=None if mask is None else torch.tensor(mask),
        ),
    )


def test_text_after_visual_uses_training_text_cursor():
    positions, delta = get_mrope_positions([42, 9, 9, 9, 9, 43], [feature([0])], 3)
    torch.testing.assert_close(
        positions,
        torch.tensor([[0, 1, 1, 1, 1, 1], [0, 1, 1, 2, 2, 1], [0, 1, 2, 1, 2, 1]]),
    )
    assert delta == -4


def test_sparse_video_timestamps_use_frame_rank_and_partial_placeholder_mask():
    mask = [False, True, True, True, True, False, False, True, True, True, True, False]
    video = feature([0, 47], modality="video", mask=mask)
    positions, delta = get_mrope_positions(list(range(14)), [video], 3)
    assert positions[0, 2:6].tolist() == [2] * 4
    assert positions[0, 8:12].tolist() == [3] * 4
    assert positions[:, -1].tolist() == [5] * 3
    assert delta == -8


def test_image_after_video_starts_a_new_visual_block():
    first = feature([0], offset=1, modality="video")
    second = feature([0], offset=6)
    positions, delta = get_mrope_positions(list(range(11)), [first, second], 3)
    assert positions[0, 6:10].tolist() == [3] * 4
    assert delta == -7


@pytest.mark.parametrize(
    ("num_frames", "expected"),
    [
        (1, [0]),
        (7, list(range(7))),
        (100, [0, 14, 28, 42, 57, 71, 85, 99]),
        (400, [round(i * 399 / 15) for i in range(16)]),
        (8000, [round(i * 7999 / 383) for i in range(384)]),
    ],
)
def test_default_video_sampling_matches_checkpoint(num_frames, expected):
    source = VideoSourceMetadata(
        total_frames_num=num_frames, original_fps=20.0, duration=num_frames / 20
    )
    target = VideoTargetMetadata(num_frames=-1, fps=-1, max_duration=300)
    assert (
        LlavaOnevision2_5VideoBackend.compute_frames_index_to_sample(source, target)
        == expected
    )


@pytest.mark.parametrize("count, expected", [(100, [0, 25, 50, 74, 99]), (15, [0])])
def test_video_sampling_honors_requested_fps_and_frame_limit(count, expected):
    source = VideoSourceMetadata(
        total_frames_num=count, original_fps=10.0, duration=count / 10.0
    )
    target = VideoTargetMetadata(num_frames=5, fps=1.0, max_duration=10.0)
    indices = LlavaOnevision2_5VideoBackend.compute_frames_index_to_sample(
        source, target
    )
    assert indices == expected


@pytest.mark.parametrize(
    ("seq_len", "pixel_budget", "expected_tokens"),
    [
        (2000, {}, 1566),
        (2000, {"max_pixels": 4000000}, 1736),
        (60, {"max_pixels": 9216}, 60),
    ],
)
def test_video_profiling_matches_encoded_token_budget(
    seq_len, pixel_budget, expected_tokens
):
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default,
        mm_processor_kwargs=pixel_budget,
        model_config_kwargs={"max_model_len": seq_len},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    counts = {"video": 1}
    output = processor.get_dummy_mm_inputs(counts)
    count = output["prompt_token_ids"].count(ctx.model_config.hf_config.image_token_id)
    assert isinstance(processor.info, LlavaOnevision2_5ProcessingInfo)
    assert processor.info.get_max_video_tokens(seq_len, counts) == seq_len
    assert count == expected_tokens


@pytest.mark.parametrize(("seq_len", "frames"), [(16384, 8), (2048, 14)])
def test_profiling_respects_media_dimensions(seq_len, frames):
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default,
        limit_mm_per_prompt={
            "image": {"count": 1, "width": 336, "height": 336},
            "video": {"count": 1, "width": 640, "height": 480, "num_frames": frames},
        },
        model_config_kwargs={"max_model_len": seq_len},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    output = processor.get_dummy_mm_inputs({"image": 1, "video": 1})
    placeholders = output["mm_placeholders"]
    assert placeholders["image"][0].get_num_embeds() == 7 * 7
    tokens = placeholders["video"][0].get_num_embeds()
    assert tokens == frames * 10 * 13
    assert isinstance(processor.info, LlavaOnevision2_5ProcessingInfo)
    assert tokens <= processor.info.get_max_video_tokens(seq_len, {"video": 1})


def test_video_profiling_caps_oversized_dimensions():
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    max_pixels = 96 * 96
    ctx = build_model_context(
        model.default,
        mm_processor_kwargs={"max_pixels": max_pixels},
        limit_mm_per_prompt={"video": {"count": 1, "width": 640, "height": 480}},
    )
    builder = LlavaOnevision2_5DummyInputsBuilder(LlavaOnevision2_5ProcessingInfo(ctx))
    data = builder.get_dummy_mm_data(
        2048, {"video": 1}, ctx.model_config.get_multimodal_config().limit_per_prompt
    )
    video, _ = data["video"][0]
    assert video.shape[1] * video.shape[2] <= max_pixels


def test_image_profiling_uses_full_pixel_budget():
    model = HF_EXAMPLE_MODELS.get_hf_info("LlavaOnevision2_5ForConditionalGeneration")
    ctx = build_model_context(
        model.default, mm_processor_kwargs={"max_pixels": 4000000}
    )
    info = LlavaOnevision2_5ProcessingInfo(ctx)
    width, height = info.get_image_size_with_most_features()
    assert width * height <= 4000000
    assert info.get_max_image_tokens() == 4000000 // (48 * 48)
