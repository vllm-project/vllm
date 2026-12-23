# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch
from PIL import Image

from tests.models.utils import build_model_context
from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VLForConditionalGeneration
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.multimodal.vision_chunk import (
    hash_chunk,
    plan_unit_chunks,
    slice_mm_item,
    split_placeholder_by_embeds,
)

pytestmark = pytest.mark.cpu_test


def _to_features(processed) -> list[MultiModalFeatureSpec]:
    return [
        MultiModalFeatureSpec(
            data=item, modality=modality, identifier=mm_hash, mm_position=placeholder
        )
        for modality, items in processed["mm_kwargs"].items()
        for item, mm_hash, placeholder in zip(
            items,
            processed["mm_hashes"][modality],
            processed["mm_placeholders"][modality],
            strict=True,
        )
    ]


def test_hash_chunk() -> None:
    first = hash_chunk("blake3", "base_hash", 0, 2)
    assert first == hash_chunk("blake3", "base_hash", 0, 2)
    assert first != hash_chunk("blake3", "base_hash", 2, 4)
    assert first != hash_chunk("sha256", "base_hash", 0, 2)


@pytest.mark.parametrize(
    ("num_units", "patches_per_unit", "max_patches", "expected"),
    [
        (1, 16, 8, []),
        (4, 16, 64, []),
        (5, 16, 32, [(0, 2), (2, 4), (4, 5)]),
        (3, 64, 16, [(0, 1), (1, 2), (2, 3)]),
    ],
)
def test_plan_unit_chunks(num_units, patches_per_unit, max_patches, expected) -> None:
    assert plan_unit_chunks(num_units, patches_per_unit, max_patches) == expected


def test_slice_mm_item() -> None:
    tiles = torch.arange(5 * 3 * 4 * 4, dtype=torch.float32).reshape(5, 3, 4, 4)
    cpu_batched = MultiModalBatchedField(keep_on_cpu=True)
    item = MultiModalKwargsItem(
        {
            "pixel_values_tiles": MultiModalFieldElem(
                tiles, MultiModalFlatField(slices=[slice(0, len(tiles))])
            ),
            "tile_coords": MultiModalFieldElem([(0, i) for i in range(5)], cpu_batched),
            "aspect_ratio_id": MultiModalFieldElem(torch.tensor(2), cpu_batched),
        }
    )
    spans = plan_unit_chunks(5, 16, 32)
    chunks = [
        slice_mm_item(
            item,
            start=start,
            end=end,
            num_units=5,
            sliced_fields=("pixel_values_tiles", "tile_coords"),
        )
        for start, end in spans
    ]
    for chunk, (start, end) in zip(chunks, spans, strict=True):
        chunk_tiles = chunk["pixel_values_tiles"].data
        assert (
            chunk_tiles.untyped_storage().data_ptr()
            != tiles.untyped_storage().data_ptr()
        )
        assert chunk_tiles.untyped_storage().nbytes() == chunk_tiles.nbytes
        field = chunk["pixel_values_tiles"].field
        assert isinstance(field, MultiModalFlatField)
        assert field.slices == [slice(0, end - start)]
        assert chunk["tile_coords"].data == [(0, i) for i in range(start, end)]
        assert int(chunk["aspect_ratio_id"].data.item()) == 2
    assert torch.equal(torch.cat([c["pixel_values_tiles"].data for c in chunks]), tiles)


def test_split_placeholder_by_embeds() -> None:
    plain = split_placeholder_by_embeds(PlaceholderRange(10, 12), [4, 4, 4])
    assert [(r.offset, r.length, r.is_embed) for r in plain] == [
        (10, 4, None),
        (14, 4, None),
        (18, 4, None),
    ]

    mask = torch.tensor([0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0], dtype=torch.bool)
    placeholder = PlaceholderRange(5, len(mask), mask)
    split = split_placeholder_by_embeds(placeholder, [4, 2])
    assert [(r.offset, r.length, r.get_num_embeds()) for r in split] == [
        (5, 9, 4),
        (14, 4, 2),
    ]
    assert torch.equal(torch.cat([r.is_embed for r in split]), mask)
    orig_abs = [placeholder.offset + i for i, m in enumerate(mask.tolist()) if m]
    split_abs = [
        r.offset + i for r in split for i, m in enumerate(r.is_embed.tolist()) if m
    ]
    assert split_abs == orig_abs


def test_qwen2_5_vl_chunked_processor_and_mrope() -> None:
    base_ctx = build_model_context("Qwen/Qwen2.5-VL-3B-Instruct")
    chunk_ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        model_config_kwargs={"mm_encoder_max_patches_per_chunk": 32},
    )
    base_proc = MULTIMODAL_REGISTRY.create_processor(base_ctx.model_config)
    chunk_proc = MULTIMODAL_REGISTRY.create_processor(chunk_ctx.model_config)
    assert "video" not in base_proc.info.get_extra_profiled_modalities(
        ("image", "video")
    )
    assert "video" in chunk_proc.info.get_extra_profiled_modalities(("image", "video"))
    assert "video" not in chunk_proc.info.get_extra_profiled_modalities(("image",))

    # fps=3.0 gives non-integer t_factor = (2 / 3.0) * 2 = 4/3.
    video = (
        np.zeros((14, 56, 56, 3), dtype=np.uint8),
        {"fps": 3.0, "total_num_frames": 14, "frames_indices": list(range(14))},
    )
    prompt = (
        "<|vision_start|><|video_pad|><|vision_end|>"
        " mid <|vision_start|><|image_pad|><|vision_end|> "
        "<|vision_start|><|video_pad|><|vision_end|>"
    )
    mm_data = {"video": [video, video], "image": [Image.new("RGB", (56, 56))]}

    base_out = base_proc(prompt, base_proc.info.parse_mm_data(mm_data))
    chunk_out = chunk_proc(prompt, chunk_proc.info.parse_mm_data(mm_data))
    assert len(chunk_out["mm_kwargs"]["video"]) == 8
    assert base_out["prompt_token_ids"] == chunk_out["prompt_token_ids"]
    assert sum(
        p.get_num_embeds() for p in chunk_out["mm_placeholders"]["video"]
    ) == sum(p.get_num_embeds() for p in base_out["mm_placeholders"]["video"])

    model = object.__new__(Qwen2_5_VLForConditionalGeneration)
    model.config = base_ctx.model_config.hf_config
    assert (
        model.get_mm_item_num_patches("video", base_out["mm_kwargs"]["video"][0]) == 112
    )
    assert (
        model.get_mm_item_num_patches("image", base_out["mm_kwargs"]["image"][0]) == 16
    )

    base_pos, base_delta = model.get_mrope_input_positions(
        base_out["prompt_token_ids"], _to_features(base_out)
    )
    chunk_pos, chunk_delta = model.get_mrope_input_positions(
        chunk_out["prompt_token_ids"], _to_features(chunk_out)
    )
    assert torch.equal(chunk_pos, base_pos) and chunk_delta == base_delta


def test_qwen3_vl_chunked_processor_mrope_and_max_tokens() -> None:
    model_id = "Qwen/Qwen3-VL-8B-Instruct"
    base_ctx = build_model_context(
        model_id, model_config_kwargs={"max_model_len": 32768}
    )
    chunk_ctx = build_model_context(
        model_id,
        model_config_kwargs={
            "max_model_len": 32768,
            "mm_encoder_max_patches_per_chunk": 32,
        },
    )
    base_proc = MULTIMODAL_REGISTRY.create_processor(base_ctx.model_config)
    chunk_proc = MULTIMODAL_REGISTRY.create_processor(chunk_ctx.model_config)
    assert "video" not in base_proc.info.get_extra_profiled_modalities(
        ("image", "video")
    )
    assert "video" in chunk_proc.info.get_extra_profiled_modalities(("image", "video"))
    assert "video" not in chunk_proc.info.get_extra_profiled_modalities(("image",))

    video = (
        np.zeros((10, 64, 64, 3), dtype=np.uint8),
        {"fps": 2.0, "total_num_frames": 10, "frames_indices": list(range(10))},
    )
    prompt = "<|vision_start|><|video_pad|><|vision_end|>"
    base_out = base_proc(prompt, base_proc.info.parse_mm_data({"video": [video]}))
    chunk_out = chunk_proc(prompt, chunk_proc.info.parse_mm_data({"video": [video]}))
    assert len(chunk_out["mm_kwargs"]["video"]) == 3
    assert base_out["prompt_token_ids"] == chunk_out["prompt_token_ids"]

    hf_config = base_ctx.model_config.hf_config
    base_pos, base_delta = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        base_out["prompt_token_ids"], _to_features(base_out), hf_config
    )
    chunk_pos, chunk_delta = Qwen3VLForConditionalGeneration._get_mrope_input_positions(
        chunk_out["prompt_token_ids"], _to_features(chunk_out), hf_config
    )
    assert torch.equal(chunk_pos, base_pos) and chunk_delta == base_delta

    unbounded = MULTIMODAL_REGISTRY.get_processing_info(
        build_model_context(
            model_id,
            model_config_kwargs={"max_model_len": 32768},
            limit_mm_per_prompt={"image": 0, "video": 1},
        ).model_config
    )
    assert unbounded.get_mm_max_tokens_per_chunk("video", 8192) is None
    assert unbounded.get_mm_max_tokens_per_chunk("image", 8192) is None

    hinted = MULTIMODAL_REGISTRY.get_processing_info(
        build_model_context(
            model_id,
            model_config_kwargs={"max_model_len": 32768},
            limit_mm_per_prompt={
                "image": 0,
                "video": {"count": 1, "width": 640, "height": 352},
            },
        ).model_config
    )
    assert hinted.get_mm_max_tokens_per_chunk("video", 8192) == 2048
    assert hinted.get_mm_max_tokens_per_chunk("video", 512) == 220
