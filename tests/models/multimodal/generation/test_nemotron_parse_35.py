# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF generation parity for Nemotron Parse 3.5."""

import math

import pytest
from PIL import Image
from transformers import AutoModel

from tests.models.registry import HF_EXAMPLE_MODELS
from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.assets.image import ImageAsset
from vllm.inputs import TextPrompt

from ....conftest import HfRunner, VllmRunner
from .test_nemotron_parse import mask_bbox_tokens

MODEL = "nvidia/Nemotron-3.5-Parse"
PROMPT = (
    "</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>"
)


@pytest.mark.parametrize("dtype", ["bfloat16"])
@pytest.mark.parametrize("num_logprobs", [5])
def test_model(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    dtype: str,
    num_logprobs: int,
) -> None:
    model_info = HF_EXAMPLE_MODELS.get_hf_info("RadioMBartPrefixForCausalLM")
    model_info.check_available_online(on_fail="skip")

    image = ImageAsset("paper-11").pil_image_ext(ext="png").convert("RGB")
    prompts = [PROMPT] * 10
    images = [image] * 10
    max_tokens = 100

    with vllm_runner(
        MODEL,
        dtype=dtype,
        max_model_len=16384,
        enable_chunked_prefill=True,
        max_num_seqs=64,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
    ) as vllm_model:
        # The native causal-prefix processor expands this image placeholder.
        vllm_outputs = vllm_model.generate_greedy_logprobs(
            [f"<pad>{prompt}" for prompt in prompts],
            max_tokens,
            num_logprobs=num_logprobs,
            images=images,
        )
        tokenizer = vllm_model.llm.get_tokenizer()

    with hf_runner(
        MODEL, dtype=dtype, auto_cls=AutoModel, trust_remote_code=True
    ) as hf_model:
        hf_outputs = hf_model.generate_greedy_logprobs_limit(
            prompts,
            max_tokens,
            num_logprobs=num_logprobs,
            images=images,
            tokenization_kwargs={"add_special_tokens": False},
        )

    check_logprobs_close(
        outputs_0_lst=[mask_bbox_tokens(output, tokenizer) for output in hf_outputs],
        outputs_1_lst=[mask_bbox_tokens(output, tokenizer) for output in vllm_outputs],
        name_0="hf",
        name_1="vllm",
    )


def test_captured_content_hw_matches_host_normalization(
    vllm_runner: type[VllmRunner],
) -> None:
    source = ImageAsset("paper-11").pil_image_ext(ext="png").convert("RGB")
    canvas = Image.new("RGB", (128, 32), (255, 255, 255))
    canvas.paste(source.resize((65, 17), Image.Resampling.BICUBIC), (0, 0))
    request: TextPrompt = {
        "prompt": f"<pad>{PROMPT}What text is shown on this page?",
        "multi_modal_data": {"image": canvas},
        "mm_processor_kwargs": {"content_hw": [17, 65]},
    }
    results = []
    for enabled in (False, True):
        with vllm_runner(
            MODEL,
            dtype="bfloat16",
            max_model_len=16384,
            max_num_seqs=1,
            enforce_eager=True,
            limit_mm_per_prompt={"image": 1},
            mm_device_do_normalize=enabled,
            trust_remote_code=True,
        ) as runner:
            mm_config = runner.llm.llm_engine.model_config.get_multimodal_config()
            assert mm_config.mm_device_do_normalize is enabled
            output = runner.llm.generate(
                [request],
                SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0),
                use_tqdm=False,
            )[0]
        logprobs = output.prompt_logprobs
        assert logprobs is not None and logprobs[0] is None
        assert all(item is not None and len(item) == 1 for item in logprobs[1:])
        scored = [
            (token_id, value.logprob)
            for item in logprobs[1:]
            if item is not None
            for token_id, value in item.items()
            if token_id != 1
        ]
        assert scored
        results.append((output.prompt_token_ids, output.outputs[0].token_ids, scored))

    off_prompt_ids, off_generated, off_scored = results[0]
    on_prompt_ids, on_generated, on_scored = results[1]
    assert off_prompt_ids == on_prompt_ids
    assert off_generated == on_generated
    assert [token_id for token_id, _ in off_scored] == [
        token_id for token_id, _ in on_scored
    ]
    max_logprob_gap = math.log1p(0.01)  # 1% token-probability ratio
    assert (
        max(
            abs(off_logprob - on_logprob)
            for (_, off_logprob), (_, on_logprob) in zip(off_scored, on_scored)
        )
        < max_logprob_gap
    )
