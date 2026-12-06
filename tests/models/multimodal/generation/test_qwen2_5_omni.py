# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import AutoConfig, AutoProcessor
from transformers import Qwen2_5OmniThinkerForConditionalGeneration as HfThinker

from vllm.assets.video import VideoAsset
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

from ....conftest import VllmRunner

MODEL = "Qwen/Qwen2.5-Omni-3B"
PROMPT = (
    "<|im_start|>user\n<|vision_bos|><|VIDEO|><|vision_eos|>"
    "Describe the video and what the baby says.<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _record_positions(model: torch.nn.Module) -> None:
    def hook(module, args, kwargs):
        # Capturing the positions for comparison is a deliberate D2H.
        with gpu_sync_allowed():
            module.seen_positions.append(kwargs["positions"].cpu())

    model.seen_positions = []
    model.positions_hook = model.register_forward_pre_hook(hook, with_kwargs=True)


def _pop_positions(model: torch.nn.Module) -> list[torch.Tensor]:
    model.positions_hook.remove()
    return model.seen_positions


@pytest.mark.core_model
@pytest.mark.usefixtures("enable_pickle")
def test_audio_in_video_prefill_positions_match_hf(
    vllm_runner: type[VllmRunner],
) -> None:
    """The engine feeds the model the M-RoPE positions HF uses for a video
    with its own audio track (use_audio_in_video=True)."""
    asset = VideoAsset("baby_reading", num_frames=16)
    video = asset.np_ndarrays
    audio = asset.get_audio(sampling_rate=16000)

    with vllm_runner(
        MODEL,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=1,
        limit_mm_per_prompt={"audio": 1, "image": 0, "video": 1},
        enforce_eager=True,
    ) as vllm_model:
        vllm_model.apply_model(_record_positions)
        vllm_model.generate_greedy(
            [
                {
                    "prompt": PROMPT,
                    "multi_modal_data": {"video": video, "audio": (audio, 16000)},
                    "mm_processor_kwargs": {"use_audio_in_video": True},
                }
            ],
            max_tokens=1,
        )
        (seen,) = vllm_model.apply_model(_pop_positions)

    hf_inputs = AutoProcessor.from_pretrained(MODEL)(
        text=PROMPT,
        videos=[video],
        audio=[audio],
        sampling_rate=16000,
        audio_from_video_indices=[0],
        load_audio_from_video=True,
        return_tensors="pt",
    )
    with torch.device("meta"):
        hf_thinker = HfThinker._from_config(
            AutoConfig.from_pretrained(MODEL).thinker_config
        )
    expected, _ = hf_thinker.get_rope_index(
        hf_inputs["input_ids"],
        video_grid_thw=hf_inputs["video_grid_thw"],
        attention_mask=hf_inputs["attention_mask"],
        use_audio_in_video=True,
        audio_seqlens=hf_inputs["feature_attention_mask"].sum(-1),
        second_per_grids=hf_inputs["video_second_per_grid"],
    )

    # The first forward is the whole prompt (no chunked prefill).
    torch.testing.assert_close(seen[0], expected[:, 0], check_dtype=False)
