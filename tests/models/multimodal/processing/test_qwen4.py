# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Qwen4 multimodal video processing and M-RoPE."""

from typing import Any

import numpy as np
import pytest
import torch
from transformers import Qwen4ExpModel

from vllm.config import ModelConfig
from vllm.models.qwen4_exp import Qwen4ExpForConditionalGeneration
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec

from ...utils import build_model_context

QWEN4_MOE_MODEL_ID = "Qwen/Qwen4-35B-A3B"
QWEN4_EXP_MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
WRAPPED_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
BARE_VIDEO = "<|video_pad|>"


def _build_video_mm_data(num_frames: int = 12) -> dict[str, Any]:
    video = np.zeros((num_frames, 128, 128, 3), dtype=np.uint8)
    metadata = {
        "fps": 4.0,
        "duration": num_frames / 4.0,
        "total_num_frames": num_frames,
        "frames_indices": list(range(num_frames)),
        "video_backend": "opencv",
        "do_sample_frames": True,
    }
    return {"video": [(video, metadata)]}


@pytest.mark.parametrize(
    ("model_id", "expected_processor", "prompt_kind"),
    [
        (QWEN4_MOE_MODEL_ID, "Qwen4VLProcessor", "wrapped_text"),
        (QWEN4_MOE_MODEL_ID, "Qwen4VLProcessor", "chat_token_ids"),
        (QWEN4_MOE_MODEL_ID, "Qwen4VLProcessor", "bare_text"),
        (QWEN4_EXP_MODEL_ID, "Qwen3VLProcessor", "wrapped_text"),
        (QWEN4_EXP_MODEL_ID, "Qwen3VLProcessor", "wrapped_token_ids"),
    ],
)
def test_qwen4_video_processing_and_mrope(
    model_id: str,
    expected_processor: str,
    prompt_kind: str,
) -> None:
    """`Qwen4Moe` keeps outer video wrappers; `Qwen4Exp` (`Qwen3VLProcessor`) strips."""
    if expected_processor == "Qwen4VLProcessor":
        model_config = build_model_context(
            model_id, limit_mm_per_prompt={"image": 1, "video": 2}
        ).model_config
    else:
        model_config = ModelConfig(
            model_id, max_model_len=4096, limit_mm_per_prompt={"image": 1, "video": 2}
        )

    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    hf_processor = processor.info.get_hf_processor()
    assert type(hf_processor).__name__ == expected_processor

    mm_data = _build_video_mm_data()
    frames, metadata = mm_data["video"][0]
    hf_kwargs: dict[str, Any] = {
        "videos": [frames],
        "video_metadata": [
            {k: v for k, v in metadata.items() if k != "do_sample_frames"}
        ],
        "do_sample_frames": True,
        "return_metadata": True,
        "return_tensors": "pt",
    }

    if prompt_kind == "chat_token_ids":
        messages = [
            {
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": "describe"}],
            }
        ]
        prompt: str | list[int] = processor.info.get_tokenizer().apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        hf_kwargs["input_ids"] = prompt
    elif prompt_kind == "wrapped_token_ids":
        prompt = processor.info.get_tokenizer().encode(
            WRAPPED_VIDEO, add_special_tokens=False
        )
        hf_kwargs["text"] = WRAPPED_VIDEO
        hf_kwargs["return_mm_token_type_ids"] = True
    else:
        prompt = WRAPPED_VIDEO if prompt_kind == "wrapped_text" else BARE_VIDEO
        hf_kwargs["text"] = prompt
        if expected_processor == "Qwen3VLProcessor":
            hf_kwargs["return_mm_token_type_ids"] = True

    reference = hf_processor(**hf_kwargs)
    processed = processor(prompt, mm_items=processor.info.parse_mm_data(mm_data))
    token_ids = processed["prompt_token_ids"]
    assert token_ids == reference["input_ids"][0].tolist()

    hf_config = processor.info.get_hf_config()
    video_phs = processed["mm_placeholders"]["video"]
    assert len(video_phs) == 1
    ph = video_phs[0]
    if expected_processor == "Qwen3VLProcessor":
        assert ph.offset == 0 and ph.length == len(token_ids)
    elif prompt_kind == "bare_text":
        assert token_ids[ph.offset + ph.length - 1] == hf_config.vision_end_token_id
    else:
        assert token_ids[ph.offset - 1] == hf_config.vision_start_token_id
        assert token_ids[ph.offset + ph.length] == hf_config.vision_end_token_id

    span = torch.tensor(token_ids[ph.offset : ph.offset + ph.length])
    assert ph.is_embed is not None
    torch.testing.assert_close(ph.is_embed, span == hf_config.video_token_id)

    feature = MultiModalFeatureSpec(
        data=processed["mm_kwargs"]["video"][0],
        modality="video",
        identifier="video-0",
        mm_position=ph,
    )
    vllm_pos, vllm_delta = Qwen4ExpForConditionalGeneration._get_mrope_input_positions(
        input_tokens=token_ids, mm_features=[feature], config=hf_config
    )
    with torch.device("meta"):
        hf_model = Qwen4ExpModel(hf_config)
    hf_pos, hf_delta = hf_model.get_rope_index(
        input_ids=torch.tensor([token_ids]),
        mm_token_type_ids=reference["mm_token_type_ids"],
        video_grid_thw=processed["mm_kwargs"].get_data()["video_grid_thw"],
    )
    torch.testing.assert_close(vllm_pos, hf_pos.squeeze(1), rtol=0, atol=0)
    assert vllm_delta == int(hf_delta.item())


def test_qwen4_moe_video_frame_limits() -> None:
    """`min_frames`/`max_frames` apply through `Qwen4VLProcessor`."""
    ctx = build_model_context(
        QWEN4_MOE_MODEL_ID,
        limit_mm_per_prompt={"video": 1},
        mm_processor_kwargs={"videos_kwargs": {"fps": 2, "max_frames": 2}},
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    assert type(processor.info.get_hf_processor()).__name__ == "Qwen4VLProcessor"
    mm_items = processor.info.parse_mm_data(_build_video_mm_data())

    capped = processor(WRAPPED_VIDEO, mm_items=mm_items)
    assert capped["mm_kwargs"].get_data()["video_grid_thw"][0, 0].item() == 1

    floored = processor(
        WRAPPED_VIDEO,
        mm_items=mm_items,
        hf_processor_mm_kwargs={"fps": 2, "min_frames": 8, "max_frames": 12},
    )
    assert floored["mm_kwargs"].get_data()["video_grid_thw"][0, 0].item() == 4
