# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from PIL import Image

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform


def test_paddleocr_full_image_budget():
    """A full image must fit even when prefill spans multiple chunks."""
    llm = LLM(
        model="PaddlePaddle/PaddleOCR-VL-1.8",
        dtype="float32" if current_platform.is_cpu() else "bfloat16",
        max_model_len=2048,
        max_num_batched_tokens=1024,
        max_num_seqs=1,
        enable_chunked_prefill=True,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.75,
    )
    (output,) = llm.generate(
        {
            "prompt": "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>OCR:",
            "multi_modal_data": {"image": Image.new("RGB", (1120, 896))},
        },
        SamplingParams(temperature=0, max_tokens=1),
        use_tqdm=False,
    )
    image_id = llm.get_tokenizer().convert_tokens_to_ids("<|IMAGE_PLACEHOLDER|>")
    assert output.prompt_token_ids.count(image_id) == 1280
    assert len(output.outputs[0].token_ids) == 1
