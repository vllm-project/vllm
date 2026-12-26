# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing prompt expansion tests without downloading a checkpoint."""

from typing import TypedDict

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import TokenizersBackend

from vllm.config import ModelConfig
from vllm.model_executor.models.qwen2_vl import smart_resize
from vllm.models.bailing_v3.common.multimodal import (
    IMAGE_PLACEHOLDER,
    IMAGE_TOKEN,
    VIDEO_PLACEHOLDER,
    VIDEO_TOKEN,
    BailingMoeV3VLDummyInputsBuilder,
    BailingMoeV3VLMultiModalProcessor,
    BailingMoeV3VLProcessingInfo,
    _get_bailing_mrope_positions,
)
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    PlaceholderRange,
)
from vllm.multimodal.parse import (
    ImageProcessorItems,
    MultiModalDataItems,
    VideoProcessorItems,
)
from vllm.multimodal.processing.context import InputProcessingContext, TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.transformers_utils.configs.bailing_moe_v3_vl import BailingMoeV3VLConfig

pytestmark = pytest.mark.cpu_test


@pytest.fixture
def processor(tmp_path):
    vocab = {
        token: index
        for index, token in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    # A newline added by the processor must merge with an existing newline.
    vocab["ĊĊ"] = len(vocab)
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    backend.decoder = decoders.ByteLevel()
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        additional_special_tokens=[
            "<|vision_start|>",
            IMAGE_TOKEN,
            "<|vision_end|>",
            "<|video_start|>",
            VIDEO_TOKEN,
            "<|video_end|>",
        ],
        clean_up_tokenization_spaces=False,
    )
    BailingMoeV3VLConfig().save_pretrained(tmp_path)
    model_config = ModelConfig(
        model=str(tmp_path),
        dtype="float32",
        max_model_len=128,
        skip_tokenizer_init=True,
        enable_mm_embeds=True,
    )
    context = InputProcessingContext(model_config, tokenizer)
    info = BailingMoeV3VLProcessingInfo(context)
    return BailingMoeV3VLMultiModalProcessor(
        info, BailingMoeV3VLDummyInputsBuilder(info)
    )


@pytest.mark.parametrize(
    ("modality", "case"),
    [
        ("image", "wrapped"),
        ("image", "bare"),
        ("image", "existing_newline"),
        ("image", "adjacent"),
        ("video", "bare"),
        ("video", "adjacent"),
    ],
)
def test_expansion_matches_wrappers_and_newline_tokenization(processor, modality, case):
    token = IMAGE_TOKEN if modality == "image" else VIDEO_TOKEN
    wrapper = "vision" if modality == "image" else "video"
    start, end = f"<|{wrapper}_start|>", f"<|{wrapper}_end|>"
    placeholder = f"{start}{token}{end}"
    prompt, expected_text, token_counts = {
        "wrapped": (placeholder, f"{start}{token * 2}{end}\n", [2]),
        "bare": (token, f"{start}{token * 2}{end}\n", [2]),
        "existing_newline": (placeholder + "\n", f"{start}{token * 2}{end}\n\n", [2]),
        "adjacent": (
            placeholder * 2,
            f"{start}{token * 2}{end}\n{start}{token * 3}{end}\n",
            [2, 3],
        ),
    }[case]
    tokenizer = processor.info.get_tokenizer()
    token_id = tokenizer.get_vocab()[token]
    grids = torch.tensor(
        [
            [1, 2, 2 * count] if modality == "image" else [count, 2, 2]
            for count in token_counts
        ]
    )
    grid_key = f"{modality}_grid_thw"
    mm_kwargs = MultiModalKwargsItems.from_hf_inputs(
        {grid_key: grids},
        {grid_key: MultiModalFieldConfig.batched(modality)},
    )
    items = (
        ImageProcessorItems([Image.new("RGB", (1, 1))] * len(token_counts))
        if modality == "image"
        else VideoProcessorItems(
            [np.zeros((count * 2, 32, 32, 3), dtype=np.uint8) for count in token_counts]
        )
    )
    mm_items = MultiModalDataItems({modality: items})
    updates = processor._get_mm_prompt_updates(mm_items, {}, mm_kwargs)
    prompt_ids = tokenizer.encode(f"before{prompt}after", add_special_tokens=False)
    expected_ids = tokenizer.encode(
        f"before{expected_text}after", add_special_tokens=False
    )

    actual_ids, placeholders = processor._apply_prompt_updates(prompt_ids, updates)

    assert actual_ids == expected_ids
    assert len(placeholders[modality]) == len(token_counts)
    found = processor._find_mm_placeholders(actual_ids, updates)
    search_offset = 0
    for index, count in enumerate(token_counts):
        placeholder = placeholders[modality][index]
        expected_offset = expected_ids.index(token_id, search_offset)
        assert placeholder.start_idx == expected_offset
        assert placeholder.tokens == [token_id] * count
        assert placeholder.to_range().get_num_embeds() == count
        assert placeholder.to_range() == found[modality][index].to_range()
        search_offset = expected_offset + count


def test_text_only_prompt_preserves_original_token_ids(processor):
    tokenizer = processor.info.get_tokenizer()
    prompt_ids = tokenizer.encode("before\n", add_special_tokens=False)
    prompt_ids += tokenizer.encode("\nafter", add_special_tokens=False)
    # Deliberately use two newline tokens instead of their merged BPE token.
    assert prompt_ids != tokenizer.encode("before\n\nafter", add_special_tokens=False)

    actual_ids, placeholders = processor._apply_prompt_updates(prompt_ids, {})

    assert actual_ids == prompt_ids
    assert placeholders == {}


@pytest.mark.parametrize("modality", ["image", "video"])
def test_precomputed_embeddings_survive_processor_finalization(processor, modality):
    data = {
        f"{modality}_embeds": torch.arange(4096).reshape(2, 2048).float(),
        f"{modality}_grid_thw": torch.tensor([[1, 2, 4]]),
    }
    items = processor.info.parse_mm_data({modality: data})

    result = processor._apply_hf_processor_main(items, {})

    assert result.keys() == data.keys()
    for key, value in data.items():
        assert torch.equal(result[key], value)


def _feature(modality, grid, offset):
    key = f"{modality}_grid_thw"
    item = MultiModalKwargsItems.from_hf_inputs(
        {key: torch.tensor([grid])}, {key: MultiModalFieldConfig.batched(modality)}
    )[modality][0]
    return MultiModalFeatureSpec(
        data=item,
        modality=modality,
        identifier=f"{modality}-{offset}",
        mm_position=PlaceholderRange(offset, int(np.prod(grid)) // 4),
    )


def test_video_mrope_centers_space_and_advances_time_by_two():
    feature = _feature("video", [2, 4, 6], 2)
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 5, 6],
            [0, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5, 6],
            [0, 1, 1, 2, 3, 1, 2, 3, 3, 4, 5, 3, 4, 5, 5, 6],
        ]
    )
    positions, delta = _get_bailing_mrope_positions([0] * 16, [feature], 2)
    assert torch.equal(positions, expected)
    assert delta == -9
    # Ending directly on video must use temporal extent, not max spatial index.
    positions, delta = _get_bailing_mrope_positions([0] * 14, [feature], 2)
    assert torch.equal(positions, expected[:, :14])
    assert delta == -9


def test_mixed_mrope_orders_features_and_continues_text_time():
    # Keep features out of order and make the image wide enough for negative W.
    features = [_feature("video", [2, 2, 2], 7), _feature("image", [1, 2, 10], 1)]
    positions, delta = _get_bailing_mrope_positions([0] * 10, features, 2)
    assert torch.equal(
        positions,
        torch.tensor(
            [
                [0, 1, 1, 1, 1, 1, 2, 3, 5, 6],
                [0, 1, 1, 1, 1, 1, 2, 3, 5, 6],
                [0, -1, 0, 1, 2, 3, 2, 3, 5, 6],
            ]
        ),
    )
    assert delta == -3


def test_mixed_prompt_preserves_order_and_video_timestamp_mask(processor):
    tokenizer = processor.info.get_tokenizer()
    expanded = (
        "<|video_start|><0.2 seconds><|vision_start|>"
        + VIDEO_TOKEN * 6
        + "<|vision_end|><1.2 seconds><|vision_start|>"
        + VIDEO_TOKEN * 6
        + "<|vision_end|><|video_end|>"
    )
    prompt_ids = torch.tensor(tokenizer.encode(expanded, add_special_tokens=False))
    kwargs = MultiModalKwargsItems.from_hf_inputs(
        {
            "image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 4]]),
            "video_grid_thw": torch.tensor([[2, 4, 6]]),
            "video_prompt_ids": [prompt_ids],
        },
        {
            key: MultiModalFieldConfig.batched(key.split("_")[0])
            for key in ("image_grid_thw", "video_grid_thw", "video_prompt_ids")
        },
    )
    items = MultiModalDataItems(
        {
            "image": ImageProcessorItems([Image.new("RGB", (32, 32))] * 2),
            "video": VideoProcessorItems([np.zeros((4, 64, 96, 3), dtype=np.uint8)]),
        }
    )
    updates = processor._get_mm_prompt_updates(items, {}, kwargs)
    prompt = f"{IMAGE_PLACEHOLDER}then{VIDEO_PLACEHOLDER}then{IMAGE_PLACEHOLDER}after"
    image = f"<|vision_start|>{IMAGE_TOKEN * 2}<|vision_end|>\n"
    ids, placeholders = processor._apply_prompt_updates(
        tokenizer.encode(prompt, add_special_tokens=False), updates
    )
    assert ids == tokenizer.encode(
        f"{image}then{expanded}then{image}after", add_special_tokens=False
    )
    location = placeholders["video"][0].to_range()
    images = [item.to_range() for item in placeholders["image"]]
    assert images[0].offset < location.offset < images[1].offset
    assert [item.get_num_embeds() for item in images] == [2, 2]
    assert location.get_num_embeds() == 12
    selected = torch.tensor(ids[location.offset : location.offset + location.length])
    assert torch.equal(
        location.is_embed, selected == tokenizer.get_vocab()[VIDEO_TOKEN]
    )
    features = [MultiModalFeatureSpec(kwargs["video"][0], "video", "clip", location)]
    features += [
        MultiModalFeatureSpec(kwargs["image"][i], "image", str(i), item)
        for i, item in enumerate(images)
    ]
    positions, delta = _get_bailing_mrope_positions(ids, features, 2)
    assert positions.shape == (3, len(ids))
    assert delta == -12  # Two six-token frames and two two-token images.
    indices = torch.where(torch.tensor(ids) == tokenizer.get_vocab()[VIDEO_TOKEN])[0]
    for frame in indices.reshape(2, 6):
        t = positions[0, frame[0]]
        assert positions[0, frame].tolist() == [t.item()] * 6
        assert (positions[1, frame] - t).tolist() == [0, 0, 0, 1, 1, 1]
        assert (positions[2, frame] - t).tolist() == [-1, 0, 1, -1, 0, 1]


def test_video_timestamp_metadata_changes_cache_key(processor):
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    hashes = []
    for fps in (2.0, 4.0):
        items = processor.info.parse_mm_data(
            {
                "video": [
                    (
                        frames,
                        {
                            "fps": fps,
                            "frames_indices": [0, 1, 2, 3],
                        },
                    )
                ]
            }
        )
        inputs = ProcessorInputs(prompt=[], mm_data_items=items)
        hashes.append(inputs.get_mm_hashes("bailing", "sha256")["video"][0])
    assert hashes[0] != hashes[1]


class _RecordingTextKwargs(TypedDict, total=False):
    padding: bool


class _RecordingVisionKwargs(TypedDict, total=False):
    min_pixels: int
    max_pixels: int
    size: dict[str, int]
    return_tensors: str


class _RecordingProcessorKwargs(TypedDict, total=False):
    text_kwargs: _RecordingTextKwargs
    images_kwargs: _RecordingVisionKwargs
    videos_kwargs: _RecordingVisionKwargs


class _RecordingImageProcessor:
    valid_kwargs = _RecordingVisionKwargs
    use_interleaved_frame_timestamp = True
    patch_size = 16
    merge_size = 2
    temporal_patch_size = 2
    default_size = {"shortest_edge": 3136, "longest_edge": 4194304}

    def __init__(self):
        self.size = dict(self.default_size)
        self.min_pixels = None
        self.max_pixels = None
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        *,
        images,
        videos,
        return_tensors,
        videos_timestamps_seconds=None,
        **kwargs,
    ):
        size = kwargs.get("size")
        min_pixels = kwargs.get("min_pixels")
        max_pixels = kwargs.get("max_pixels")
        min_pixels = min_pixels if min_pixels is not None else self.min_pixels
        max_pixels = max_pixels if max_pixels is not None else self.max_pixels
        if size is not None:
            if "shortest_edge" not in size or "longest_edge" not in size:
                raise ValueError(
                    "size must contain 'shortest_edge' and 'longest_edge' keys."
                )
            eff_size = size
        elif min_pixels is not None and max_pixels is not None:
            eff_size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        else:
            eff_size = dict(self.size)

        self.calls.append(
            {
                "images": images,
                "videos": videos,
                "return_tensors": return_tensors,
                "kwargs": kwargs,
            }
        )
        factor = self.patch_size * self.merge_size
        if images is not None:
            image = images[0] if isinstance(images, list) else images
            width, height = image.size
            rh, rw = smart_resize(
                height=height,
                width=width,
                factor=factor,
                min_pixels=eff_size["shortest_edge"],
                max_pixels=eff_size["longest_edge"],
            )
            gh, gw = rh // self.patch_size, rw // self.patch_size
            return {
                "pixel_values": torch.zeros((gh * gw, 12), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, gh, gw]]),
            }
        video = videos[0]
        num_frames, height, width = video.shape[:3]
        rh, rw = smart_resize(
            height=height,
            width=width,
            factor=factor,
            min_pixels=eff_size["shortest_edge"],
            max_pixels=eff_size["longest_edge"],
        )
        gt = num_frames // self.temporal_patch_size
        gh, gw = rh // self.patch_size, rw // self.patch_size
        return {
            "pixel_values_videos": torch.zeros((gt * gh * gw, 12), dtype=torch.float32),
            "video_grid_thw": torch.tensor([[gt, gh, gw]]),
        }


class _RecordingHFProcessor:
    valid_processor_kwargs = _RecordingProcessorKwargs

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.image_processor = _RecordingImageProcessor()

    def _expand_video_tokens(self, texts, data):
        grid = data["video_grid_thw"][0].tolist()
        merge_unit = self.image_processor.merge_size**2
        num_tokens = (grid[0] * grid[1] * grid[2]) // merge_unit
        return [
            f"<|video_start|>{VIDEO_TOKEN * num_tokens}<|video_end|>" for _ in texts
        ]


def _make_recording_processor(
    base_processor, tmp_path, monkeypatch, mm_processor_kwargs=None
):
    tokenizer = base_processor.info.get_tokenizer()
    model_config = ModelConfig(
        model=str(tmp_path),
        dtype="float32",
        max_model_len=1024,
        skip_tokenizer_init=True,
        mm_processor_kwargs=mm_processor_kwargs,
    )
    context = InputProcessingContext(model_config, tokenizer)
    hf_processor = _RecordingHFProcessor(tokenizer)
    monkeypatch.setattr(
        InputProcessingContext,
        "get_hf_processor",
        lambda self, **kwargs: hf_processor,
    )
    info = BailingMoeV3VLProcessingInfo(context)
    proc = BailingMoeV3VLMultiModalProcessor(
        info, BailingMoeV3VLDummyInputsBuilder(info)
    )
    return proc, hf_processor


@pytest.mark.parametrize(
    ("modality", "engine_kwargs", "request_kwargs", "expected_kwargs"),
    [
        # Without engine defaults: unset kwargs stay unset; single-edge overrides
        # complete both `size` edges from `image_processor.size`.
        ("video", None, {}, {}),
        ("video", None, {"max_pixels": None}, {"max_pixels": None}),
        (
            "video",
            None,
            {"max_pixels": 65536},
            {
                "max_pixels": 65536,
                "size": {"shortest_edge": 3136, "longest_edge": 65536},
            },
        ),
        (
            "video",
            None,
            {"videos_kwargs": {"max_pixels": 65536}},
            {
                "max_pixels": 65536,
                "size": {"shortest_edge": 3136, "longest_edge": 65536},
            },
        ),
        (
            "video",
            None,
            {"videos_kwargs": {"min_pixels": 4096, "max_pixels": 65536}},
            {
                "min_pixels": 4096,
                "max_pixels": 65536,
                "size": {"shortest_edge": 4096, "longest_edge": 65536},
            },
        ),
        (
            "video",
            None,
            {"size": {"shortest_edge": 4096}},
            {
                "min_pixels": 4096,
                "size": {"shortest_edge": 4096, "longest_edge": 4194304},
            },
        ),
        (
            "video",
            None,
            {
                "size": {"shortest_edge": 4096, "longest_edge": 65536},
                "min_pixels": 8192,
                "max_pixels": 12544,
            },
            {
                "min_pixels": 8192,
                "max_pixels": 12544,
                "size": {"shortest_edge": 8192, "longest_edge": 12544},
            },
        ),
        (
            "video",
            None,
            {"return_tensors": "pt", "max_pixels": 65536},
            {
                "max_pixels": 65536,
                "size": {"shortest_edge": 3136, "longest_edge": 65536},
            },
        ),
        (
            "image",
            None,
            {"max_pixels": 65536},
            {
                "max_pixels": 65536,
                "size": {"shortest_edge": 3136, "longest_edge": 65536},
            },
        ),
        (
            "image",
            None,
            {"return_tensors": "pt", "max_pixels": 65536},
            {
                "max_pixels": 65536,
                "size": {"shortest_edge": 3136, "longest_edge": 65536},
            },
        ),
        # With engine defaults: video inherits defaults and merges flat/scoped
        # overrides while preserving both `size` edges.
        (
            "video",
            {"min_pixels": 4096, "max_pixels": 65536},
            {},
            {
                "min_pixels": 4096,
                "max_pixels": 65536,
                "size": {"shortest_edge": 4096, "longest_edge": 65536},
            },
        ),
        (
            "video",
            {"min_pixels": 4096, "max_pixels": 65536},
            {"max_pixels": 12544},
            {
                "min_pixels": 4096,
                "max_pixels": 12544,
                "size": {"shortest_edge": 4096, "longest_edge": 12544},
            },
        ),
        (
            "video",
            {"min_pixels": 4096, "max_pixels": 65536},
            {"max_pixels": 12544, "videos_kwargs": {"max_pixels": 25088}},
            {
                "min_pixels": 4096,
                "max_pixels": 25088,
                "size": {"shortest_edge": 4096, "longest_edge": 25088},
            },
        ),
        (
            "video",
            {"size": {"shortest_edge": 4096, "longest_edge": 65536}},
            {"max_pixels": 12544},
            {
                "max_pixels": 12544,
                "size": {"shortest_edge": 4096, "longest_edge": 12544},
            },
        ),
    ],
)
def test_vision_processing_resolves_mm_processor_kwargs(
    processor,
    tmp_path,
    monkeypatch,
    modality,
    engine_kwargs,
    request_kwargs,
    expected_kwargs,
):
    """Video and image preprocessing resolve kwargs with complete size edges."""
    proc, hf_processor = _make_recording_processor(
        processor, tmp_path, monkeypatch, mm_processor_kwargs=engine_kwargs
    )
    items = (
        MultiModalDataItems(
            {"image": ImageProcessorItems([Image.new("RGB", (64, 64))])}
        )
        if modality == "image"
        else MultiModalDataItems(
            {"video": VideoProcessorItems([np.zeros((4, 64, 64, 3), dtype=np.uint8)])}
        )
    )
    proc._apply_hf_processor_main(items, request_kwargs)
    assert hf_processor.image_processor.calls[-1]["return_tensors"] == "pt"
    assert hf_processor.image_processor.calls[-1]["kwargs"] == expected_kwargs


def test_mixed_modality_kwargs_resolution_and_isolation(
    processor, tmp_path, monkeypatch
):
    """Mixed image+video requests share flat aliases and isolate scoped overrides."""
    proc, hf_processor = _make_recording_processor(
        processor,
        tmp_path,
        monkeypatch,
        mm_processor_kwargs={"min_pixels": 4096, "max_pixels": 65536},
    )
    mixed_items = MultiModalDataItems(
        {
            "image": ImageProcessorItems([Image.new("RGB", (64, 64))]),
            "video": VideoProcessorItems([np.zeros((4, 64, 64, 3), dtype=np.uint8)]),
        }
    )

    proc._apply_hf_processor_main(mixed_items, {"size": {"longest_edge": 10000}})
    assert len(hf_processor.image_processor.calls) == 2
    assert hf_processor.image_processor.calls[0]["images"] is not None
    assert hf_processor.image_processor.calls[1]["videos"] is not None
    assert (
        hf_processor.image_processor.calls[0]["kwargs"]
        == hf_processor.image_processor.calls[1]["kwargs"]
        == {
            "min_pixels": 4096,
            "max_pixels": 10000,
            "size": {"shortest_edge": 4096, "longest_edge": 10000},
        }
    )

    hf_processor.image_processor.calls.clear()
    proc._apply_hf_processor_main(
        mixed_items,
        {
            "images_kwargs": {"max_pixels": 12544},
            "videos_kwargs": {"max_pixels": 25088},
        },
    )
    assert len(hf_processor.image_processor.calls) == 2
    assert hf_processor.image_processor.calls[0]["images"] is not None
    assert hf_processor.image_processor.calls[0]["kwargs"] == {
        "min_pixels": 4096,
        "max_pixels": 12544,
        "size": {"shortest_edge": 4096, "longest_edge": 12544},
    }
    assert hf_processor.image_processor.calls[1]["videos"] is not None
    assert hf_processor.image_processor.calls[1]["kwargs"] == {
        "min_pixels": 4096,
        "max_pixels": 25088,
        "size": {"shortest_edge": 4096, "longest_edge": 25088},
    }


@pytest.mark.parametrize(
    ("modality", "engine_kwargs", "request_kwargs", "expected_embeds"),
    [
        ("video", None, {}, 512),
        ("video", {"min_pixels": 4096, "max_pixels": 65536}, {}, 128),
        ("video", None, {"max_pixels": 65536}, 128),
        ("video", None, {"videos_kwargs": {"max_pixels": 65536}}, 128),
        (
            "video",
            None,
            {"videos_kwargs": {"min_pixels": 4096, "max_pixels": 65536}},
            128,
        ),
        ("video", None, {"return_tensors": "pt", "max_pixels": 65536}, 128),
        ("image", None, {}, 256),
        ("image", None, {"max_pixels": 65536}, 64),
    ],
)
def test_apply_vision_token_count_matches_estimator(
    processor,
    tmp_path,
    monkeypatch,
    modality,
    engine_kwargs,
    request_kwargs,
    expected_embeds,
):
    """Public apply() produces placeholder counts matching Qwen2VL token estimation."""
    proc, hf_processor = _make_recording_processor(
        processor, tmp_path, monkeypatch, mm_processor_kwargs=engine_kwargs
    )
    tokenizer = proc.info.get_tokenizer()
    if modality == "video":
        prompt_text = VIDEO_PLACEHOLDER
        items = MultiModalDataItems(
            {"video": VideoProcessorItems([np.zeros((4, 512, 512, 3), dtype=np.uint8)])}
        )
        estimated = proc.info.get_num_video_tokens(
            image_width=512,
            image_height=512,
            num_frames=4,
            image_processor=hf_processor.image_processor,
            mm_kwargs=request_kwargs,
        )
    else:
        prompt_text = IMAGE_PLACEHOLDER
        items = MultiModalDataItems(
            {"image": ImageProcessorItems([Image.new("RGB", (512, 512))])}
        )
        estimated = proc.info.get_num_image_tokens(
            image_width=512,
            image_height=512,
            image_processor=hf_processor.image_processor,
            mm_kwargs=request_kwargs,
        )

    out = proc.apply(
        ProcessorInputs(
            prompt=tokenizer.encode(prompt_text, add_special_tokens=False),
            mm_data_items=items,
            hf_processor_mm_kwargs=request_kwargs,
        ),
        TimingContext(enabled=False),
    )
    placeholder = out["mm_placeholders"][modality][0]
    assert estimated == expected_embeds
    assert placeholder.get_num_embeds() == expected_embeds
