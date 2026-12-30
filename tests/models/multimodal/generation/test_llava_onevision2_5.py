# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from transformers import AutoProcessor

from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.multimodal.utils import encode_image_url
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path
from vllm.transformers_utils.utils import maybe_model_redirect

from ...registry import HF_EXAMPLE_MODELS
from ...utils import check_logprobs_close


@pytest.mark.core_model
def test_video_matches_hf(hf_runner, vllm_runner, video_assets, image_assets):
    model_info = HF_EXAMPLE_MODELS.get_hf_info(
        "LlavaOnevision2_5ForConditionalGeneration"
    )
    model = maybe_model_redirect(model_info.default)
    video_path = Path(video_assets[0].video_path)
    video = {"type": "video_url", "video_url": {"url": video_path.as_uri()}}
    question = {"type": "text", "text": "Describe this briefly."}
    options = {"min_pixels": 4608, "max_pixels": 9216}
    params = SamplingParams(temperature=0, max_tokens=8, logprobs=5)
    with vllm_runner(
        model,
        trust_remote_code=model_info.trust_remote_code,
        enforce_eager=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        max_model_len=2048,
        max_num_seqs=3,
        gpu_memory_utilization=0.5,
        limit_mm_per_prompt={"image": 1, "video": 1},
        mm_processor_kwargs=options,
        allowed_local_media_path=str(video_path.resolve().parent),
    ) as runner:
        tokenizer = runner.llm.get_tokenizer()
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "video"}, question]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        result = runner.llm.chat(
            [{"role": "user", "content": [video, question]}], params, use_tqdm=False
        )[0]
        image_token = runner.llm.llm_engine.model_config.hf_config.image_token_id
        assert result.prompt_token_ids.count(image_token) == 8 * 3

        # Extend the shared prefix past both visual items by a full cache block.
        url = encode_image_url(image_assets[1].pil_image.resize((96, 96)))
        content = [
            {"type": "image_url", "image_url": {"url": url}},
            video,
            {"type": "text", "text": " context" * 1024},
        ]
        messages = [{"role": "user", "content": content}]
        miss, hit = [
            runner.llm.chat(messages, params, use_tqdm=False)[0] for _ in range(2)
        ]
        vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")
        ids = miss.prompt_token_ids
        assert hit.num_cached_tokens > len(ids) - 1 - ids[::-1].index(vision_end)
        assert hit.prompt_token_ids == ids

    # Load the frame processor from the same snapshot as the inference engine.
    processor = AutoProcessor.from_pretrained(
        get_non_weight_snapshot_path(model),
        trust_remote_code=model_info.trust_remote_code,
    )
    with hf_runner(
        model, processor=processor, trust_remote_code=model_info.trust_remote_code
    ) as reference:
        hf_outputs = reference.generate_greedy_logprobs_limit(
            [prompt],
            max_tokens=params.max_tokens,
            num_logprobs=params.logprobs,
            videos=[str(video_path)],
            tokenization_kwargs=options,
        )
    check_logprobs_close(
        outputs_0_lst=hf_outputs,
        outputs_1_lst=[
            (list(output.token_ids), output.text, output.logprobs)
            for output in result.outputs
        ],
        name_0="hf",
        name_1="vllm",
    )


@pytest.mark.core_model
def test_metadata_only_image_matches_raw_image(vllm_runner, image_assets, tmp_path):
    """An EC consumer answers alike for an image and for its published metadata."""
    model_info = HF_EXAMPLE_MODELS.get_hf_info(
        "LlavaOnevision2_5ForConditionalGeneration"
    )
    url = encode_image_url(image_assets[0].pil_image)
    params = SamplingParams(temperature=0, max_tokens=16, logprobs=5)
    with vllm_runner(
        maybe_model_redirect(model_info.default),
        trust_remote_code=model_info.trust_remote_code,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_model_len=2048,
        max_num_seqs=1,
        gpu_memory_utilization=0.5,
        limit_mm_per_prompt={"image": 1, "video": 0},
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECExampleConnector",
            ec_role="ec_both",
            ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
        ),
    ) as runner:

        def chat(image):
            question = {"type": "text", "text": "Describe this briefly."}
            content = [{**image, "uuid": "image"}, question]
            messages = [{"role": "user", "content": content}]
            return runner.llm.chat(messages, params, use_tqdm=False)[0]

        raw = chat({"type": "image_url", "image_url": {"url": url}})
        [published] = raw.ec_transfer_params.values()
        # Leave the connector as the only source of the embedding.
        runner.llm.reset_mm_cache()
        runner.llm.reset_encoder_cache()
        remote = chat({"type": "image_embeds", "image_embeds": published["metadata"]})

    assert remote.prompt_token_ids == raw.prompt_token_ids
    outputs = [
        [(list(output.token_ids), output.text, output.logprobs)]
        for output in (raw.outputs[0], remote.outputs[0])
    ]
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="raw",
        name_1="metadata",
    )
