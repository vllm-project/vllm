# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import cv2
import numpy as np
import pytest
from PIL import Image

from vllm import SamplingParams
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path
from vllm.transformers_utils.utils import maybe_model_redirect

from ...registry import HF_EXAMPLE_MODELS
from ...utils import check_logprobs_close


@pytest.mark.core_model
def test_public_checkpoint_matches_hf(hf_runner, vllm_runner, tmp_path):
    model_info = HF_EXAMPLE_MODELS.get_hf_info(
        "LlavaOnevision2_5ForConditionalGeneration"
    )
    model = maybe_model_redirect(model_info.default)
    pixels = np.random.default_rng(0).integers(0, 256, (9, 96, 96, 3), dtype=np.uint8)
    image = Image.fromarray(pixels[0])
    video_path = tmp_path / "short_clip.avi"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"FFV1"), 2, (96, 96)
    )
    assert writer.isOpened()
    for frame in pixels:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()

    def messages(media=None):
        content = [] if media is None else [media]
        text = "What is two plus two?" if media is None else "Describe this briefly."
        return [{"role": "user", "content": [*content, {"type": "text", "text": text}]}]

    media = [
        messages(),
        messages({"type": "image"}),
        messages({"type": "video"}),
    ]
    options = dict(min_pixels=9216, max_pixels=9216)
    params = SamplingParams(temperature=0, max_tokens=8, logprobs=5)
    with vllm_runner(
        model,
        trust_remote_code=model_info.trust_remote_code,
        enforce_eager=True,
        enable_chunked_prefill=True,
        max_model_len=512,
        max_num_seqs=3,
        gpu_memory_utilization=0.5,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs={"min_pixels": 9216, "max_pixels": 9216},
        allowed_local_media_path=str(tmp_path),
    ) as runner:
        tokenizer = runner.llm.get_tokenizer()
        prompts = [
            tokenizer.apply_chat_template(
                conversation, tokenize=False, add_generation_prompt=True
            )
            for conversation in media
        ]
        text, picture = runner.llm.generate(
            [prompts[0], {"prompt": prompts[1], "multi_modal_data": {"image": image}}],
            params,
            use_tqdm=False,
        )
        video = runner.llm.chat(
            messages({"type": "video_url", "video_url": {"url": video_path.as_uri()}}),
            params,
            use_tqdm=False,
        )[0]
        results = [text, picture, video]
        image_token = runner.llm.llm_engine.model_config.hf_config.image_token_id
        assert [result.prompt_token_ids.count(image_token) for result in results] == [
            0,
            4,
            32,
        ]

    from transformers import AutoProcessor

    # Load the frame processor from the same snapshot as the inference engine.
    processor = AutoProcessor.from_pretrained(
        get_non_weight_snapshot_path(model),
        trust_remote_code=model_info.trust_remote_code,
    )
    with hf_runner(
        model, processor=processor, trust_remote_code=model_info.trust_remote_code
    ) as reference:
        hf_outputs = reference.generate_greedy_logprobs_limit(
            prompts,
            max_tokens=params.max_tokens,
            num_logprobs=params.logprobs,
            images=[None, image, None],
            videos=[None, None, str(video_path)],
            tokenization_kwargs=options,
        )
    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=[
            (list(output.token_ids), output.text, output.logprobs)
            for result in results
            for output in result.outputs
        ],
        name_0="hf",
        name_1="vllm",
    )
