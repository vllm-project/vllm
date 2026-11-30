# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E LoRA test for PaddleOCR-VL tower + connector adapters (Vedic)."""

import pytest

import vllm
from vllm.assets.image import ImageAsset
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform

MODEL_PATH = "PaddlePaddle/PaddleOCR-VL-1.6"
MODEL_REVISION = "c5630abae1d940eafe0697512a0325494b02ab42"

# Matches the fine-tune / HF card prompt: image placeholders + "OCR:"
PROMPT_TEMPLATE = (
    "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>\nOCR:"
)

IMAGE_ASSETS = [
    ImageAsset("stop_sign"),
]


def do_sample(
    llm: vllm.LLM,
    lora_path: str | None,
    lora_id: int | None,
    *,
    max_tokens: int = 32,
) -> list[str]:
    sampling_params = vllm.SamplingParams(
        temperature=0,
        max_tokens=max_tokens,
    )
    inputs = [
        {
            "prompt": PROMPT_TEMPLATE,
            "multi_modal_data": {"image": asset.pil_image},
        }
        for asset in IMAGE_ASSETS
    ]
    lora_request = (
        LoRARequest(str(lora_id), lora_id, lora_path)
        if lora_id is not None and lora_path is not None
        else None
    )
    outputs = llm.generate(inputs, sampling_params, lora_request=lora_request)
    generated_texts: list[str] = []
    for output in outputs:
        generated_text = output.outputs[0].text.strip()
        generated_texts.append(generated_text)
        print(f"Generated text: {generated_text!r}")
    return generated_texts


def _enable_deterministic_lora_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force Triton LoRA shrink SPLIT_K=1 for stable greedy comparisons.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="PaddleOCR-VL LoRA e2e requires a CUDA-alike GPU",
)
def test_paddleocr_vl_vedic_tower_connector_lora(
    vllm_runner,
    paddleocr_vl_vedic_lora_files,
    monkeypatch: pytest.MonkeyPatch,
):
    """Load language + vision/projector LoRA and run a greedy OCR prompt.

    Exact OCR strings are domain-specific (printed Vedic line crops), so this
    asserts that tower/connector LoRA loads and changes generation vs base.
    """
    _enable_deterministic_lora_shrink(monkeypatch)

    with vllm_runner(
        MODEL_PATH,
        revision=MODEL_REVISION,
        # transformers ships a native PaddleOCR-VL config with text_config.
        # trust_remote_code=True would load the HF-repo remote config instead, which
        # lacks text_config and breaks model init on current transformers.
        trust_remote_code=False,
        max_num_seqs=2,
        enable_lora=True,
        max_loras=2,
        max_lora_rank=16,
        enable_tower_connector_lora=True,
        enforce_eager=True,
        max_model_len=2048,
        limit_mm_per_prompt={"image": 1},
        mm_processor_cache_gb=0,
        gpu_memory_utilization=0.85,
        enable_chunked_prefill=None,
    ) as runner:
        base_outputs = do_sample(runner.llm, None, None)
        assert all(text for text in base_outputs)

        lora_outputs = do_sample(
            runner.llm, paddleocr_vl_vedic_lora_files, lora_id=1
        )
        assert all(text for text in lora_outputs)
        # Adapter targets vision + language, so greedy text should differ.
        assert lora_outputs != base_outputs

        # Second LoRA id exercises adapter slot swapping; still must differ
        # from the base model (exact equality across ids is not required here
        # because Vedic OCR on out-of-domain photos can hit detok edge cases).
        lora_outputs_2 = do_sample(
            runner.llm, paddleocr_vl_vedic_lora_files, lora_id=2
        )
        assert all(text for text in lora_outputs_2)
        assert lora_outputs_2 != base_outputs
