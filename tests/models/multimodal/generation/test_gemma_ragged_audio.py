# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from tests.models.registry import HF_EXAMPLE_MODELS
from vllm import SamplingParams
from vllm.assets.audio import AudioAsset
from vllm.assets.image import ImageAsset

from ...utils import check_logprobs_close

MODELS = {
    "Gemma3nForConditionalGeneration": "google/gemma-3n-E2B-it",
    "Gemma4ForConditionalGeneration": "google/gemma-4-E2B-it",
}

# Seconds. Spread wide enough that no two clips can produce the same number of
# mel frames: equal-length clips stack normally and never reach the ragged path.
CLIP_DURATIONS = (1.0, 3.5, 7.0, 12.0)


@pytest.fixture(scope="module")
def ragged_clips():
    """One asset sliced to several durations, so only length varies."""
    audio, sample_rate = AudioAsset("mary_had_lamb").audio_and_sample_rate

    clips = []
    for duration in CLIP_DURATIONS:
        num_samples = int(duration * sample_rate)
        if num_samples > len(audio):
            pytest.skip(f"asset is shorter than {duration}s")
        clips.append((audio[:num_samples], sample_rate))

    assert len({len(clip) for clip, _ in clips}) == len(clips)
    return clips


@pytest.mark.core_model
@pytest.mark.parametrize("arch", sorted(MODELS))
@pytest.mark.parametrize("max_tokens", [8])
def test_variable_length_audio_batching(
    vllm_runner,
    ragged_clips,
    arch: str,
    max_tokens: int,
) -> None:
    """Test batching of requests with different audio durations.

    Audio features are unpadded per item so a multimodal cache entry does not
    depend on the batch it was first processed in, and
    `MultiModalFieldConfig.batched` stacks items only when their shapes agree.
    A batch of differently sized clips therefore reaches the model as a list,
    which used to take EngineCore down with

        AttributeError: 'list' object has no attribute 'squeeze'

    failing every in-flight request with EngineDeadError.
    """
    from transformers import AutoProcessor

    model_name = MODELS[arch]
    model_info = HF_EXAMPLE_MODELS.get_hf_info(arch)
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")

    # The two architectures spell the audio placeholder differently; ask the
    # processor rather than hardcoding either.
    processor = AutoProcessor.from_pretrained(model_name)
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": None},
                    {"type": "text", "text": "Transcribe this audio."},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )

    with vllm_runner(
        model_name,
        dtype="bfloat16",
        enforce_eager=True,
        limit_mm_per_prompt={"audio": 1},
    ) as vllm_model:
        # One call so the clips are scheduled into the same forward pass;
        # issued separately they never reach the ragged path.
        outputs = vllm_model.generate_greedy(
            [prompt] * len(ragged_clips),
            max_tokens,
            audios=[[clip] for clip in ragged_clips],
        )

    assert len(outputs) == len(ragged_clips)
    for output in outputs:
        assert len(output[1]) > 0, "Expected non-empty output"


@pytest.mark.core_model
def test_single_frame_audio_keeps_engine_usable(vllm_runner) -> None:
    """Single-frame clips and subsequent ordinary audio produce completions."""
    from transformers import AutoProcessor

    model_name = MODELS["Gemma4ForConditionalGeneration"]
    processor = AutoProcessor.from_pretrained(model_name)
    prompt = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": None},
                    {"type": "text", "text": "Transcribe this audio."},
                ],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    clips = [
        (np.zeros(samples, dtype=np.float32), 16000) for samples in (161, 320, 321)
    ]
    clips.append(AudioAsset("mary_had_lamb").audio_and_sample_rate)

    with vllm_runner(
        model_name,
        dtype="bfloat16",
        enforce_eager=True,
        limit_mm_per_prompt={"audio": 1},
    ) as vllm_model:
        # Mixed-length batching could pad a singleton frame and hide the bug.
        for clip in clips:
            outputs = vllm_model.llm.generate(
                vllm_model.get_inputs([prompt], audios=[[clip]]),
                sampling_params=SamplingParams(temperature=0, max_tokens=8),
            )
            assert len(outputs) == 1
            assert outputs[0].finished
            assert outputs[0].outputs[0].token_ids, "Expected generated tokens"


@pytest.mark.core_model
def test_audio_dtype_differs_from_checkpoint(vllm_runner) -> None:
    """Audio works when `dtype` is not the BF16 of the checkpoint's config."""
    prompt = "<bos><|turn>user\n<|audio|>Transcribe this audio.<turn|>\n<|turn>model\n"
    audio = AudioAsset("mary_had_lamb").audio_and_sample_rate

    outputs = {}
    for dtype in ("bfloat16", "float16"):
        with vllm_runner(
            MODELS["Gemma4ForConditionalGeneration"],
            dtype=dtype,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0, "video": 0, "audio": 1},
        ) as vllm_model:
            outputs[dtype] = vllm_model.generate_greedy_logprobs(
                [prompt], max_tokens=32, num_logprobs=5, audios=[[audio]]
            )

    check_logprobs_close(
        outputs_0_lst=outputs["bfloat16"],
        outputs_1_lst=outputs["float16"],
        name_0="bfloat16",
        name_1="float16",
    )


@pytest.mark.core_model
def test_gemma3n_dtype_differs_from_checkpoint(vllm_runner) -> None:
    """Image and audio work when `dtype` is not the BF16 of the checkpoint's config."""
    prompts = [
        f"<start_of_turn>user\n{placeholder}{text}<end_of_turn>\n<start_of_turn>model\n"
        for placeholder, text in (
            ("<image_soft_token>", "Describe the image."),
            ("<audio_soft_token>", "Transcribe this audio."),
        )
    ]
    images = [ImageAsset("stop_sign").pil_image, None]
    audios = [None, [AudioAsset("mary_had_lamb").audio_and_sample_rate]]

    outputs = {}
    for dtype in ("bfloat16", "float32"):
        with vllm_runner(
            MODELS["Gemma3nForConditionalGeneration"],
            dtype=dtype,
            enforce_eager=True,
            # Profile 4 images instead of 32 so float32 fits a 35 GB GPU.
            max_num_batched_tokens=1024,
            limit_mm_per_prompt={"image": 1, "audio": 1},
        ) as vllm_model:
            outputs[dtype] = vllm_model.generate_greedy_logprobs(
                prompts, max_tokens=32, num_logprobs=5, images=images, audios=audios
            )

    check_logprobs_close(
        outputs_0_lst=outputs["bfloat16"],
        outputs_1_lst=outputs["float32"],
        name_0="bfloat16",
        name_1="float32",
    )
