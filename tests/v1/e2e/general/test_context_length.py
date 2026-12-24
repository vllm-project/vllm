# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for vLLM `vllm/v1/engine/processor.Processor._validate_model_input()`
handling of maximum context length for decoder models.

This test ensures:
- A prompt that is one token shorter than the model's maximum context length
  can be processed successfully when requesting one additional token.
- A prompt that reaches the model's maximum context length throws a
  `ValueError` when requesting at least one additional token.
"""

import pytest
from PIL import Image

from tests.conftest import VllmRunner
from tests.models.utils import check_logprobs_close
from tests.utils import create_new_process_for_each_test
from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.exceptions import VLLMValidationError


@create_new_process_for_each_test()
@pytest.mark.parametrize("model, max_model_len", [("vllm/llama-160m", 2048)])
@pytest.mark.parametrize(
    "prompt_len, max_tokens",
    [
        (2047, 1),  # prompt_len = max_model_len - 1 -> allowed
        (2048, 1),  # prompt_len = max_model_len -> not allowed
    ],
)
def test_decoder_max_context_length_validation(
    model: str,
    max_model_len: int,
    vllm_runner: type[VllmRunner],
    prompt_len: int,
    max_tokens: int,
) -> None:
    """Check vLLM decoder model input validation for edge cases where
    the prompt length is (almost) equal to the max model length."""
    prompt_ids = [[43] * prompt_len]

    with vllm_runner(
        model_name=model,
        tokenizer_name=model,
        max_model_len=max_model_len,
        max_num_seqs=1,
        tensor_parallel_size=1,
    ) as vllm_model:
        if prompt_len + max_tokens <= max_model_len:
            # Should succeed as constraints are met
            vllm_model.generate_greedy(prompt_ids, max_tokens)
        else:
            # Should raise the ValueError defined in
            # vllm/v1/engine/processor.Processor_validate_model_input()
            expected_msg = (
                f"The decoder prompt (length {prompt_len}) plus the number of "
                f"requested output tokens (at least 1) is longer than "
                f"the maximum model length of {max_model_len}. "
                "Make sure that `max_model_len` is no smaller than the number of "
                "text tokens (prompt + requested output tokens)."
            )
            with pytest.raises(VLLMValidationError) as excinfo:
                vllm_model.generate_greedy(prompt_ids, max_tokens)
            assert expected_msg in str(excinfo.value)


@create_new_process_for_each_test()
@pytest.mark.parametrize("model", ["vllm/llama-160m"])
def test_auto_fit_max_model_len_rejects_oversized_input(
    model: str,
    vllm_runner: type[VllmRunner],
) -> None:
    """When max_model_len='auto' and KV cache memory is very limited,
    the engine auto-fits max_model_len to a small value. The frontend
    must see this reduced value and reject prompts that exceed it,
    rather than accepting them and hanging."""
    # Use a small KV cache budget to force auto-fit to a small
    # max_model_len. Pin block_size=16 so the budget is independent
    # of the platform's default block size. One block for this model is
    # 2 (K/V) * 16 (block) * 12 (heads) * 64 (head_dim) * 2 (fp16)
    # * 12 (layers) = 589,824 bytes, and the pool must cover at least
    # two: one is reserved as the null block, so a 1 MB single-block
    # pool cannot serve any tokens at all.
    kv_cache_bytes = 2_000_000  # 2 MB = 3 blocks -> 2 usable

    with vllm_runner(
        model_name=model,
        max_model_len=-1,
        max_num_seqs=1,
        enforce_eager=True,
        block_size=16,
        kv_cache_memory_bytes=kv_cache_bytes,
        load_format="dummy",
    ) as vllm_model:
        auto_fitted_len = (
            vllm_model.llm.llm_engine.vllm_config.model_config.max_model_len
        )
        # Sanity check: auto-fit should have reduced it well below the
        # model's native context length.
        assert auto_fitted_len < 2048, (
            f"Expected auto-fit to reduce max_model_len significantly, "
            f"but got {auto_fitted_len}"
        )

        # A prompt longer than the auto-fitted length must be rejected.
        oversized_prompt = [[43] * (auto_fitted_len + 10)]
        with pytest.raises(VLLMValidationError, match="Please reduce the length"):
            vllm_model.generate_greedy(oversized_prompt, max_tokens=4)


# The model-level max_pixels keeps the profiled image, and so the encoder
# compute budget, at 2048 tokens (7168 on an EC consumer). The per-request
# max_pixels keeps the 2492x2492 image at 7921 tokens: over both budgets but
# within a 32768-token encoder cache.
_MM_RUNNER_KWARGS = dict(
    max_model_len=8192,
    enable_chunked_prefill=True,
    limit_mm_per_prompt={"image": 1, "video": 0},
    mm_processor_kwargs={"max_pixels": 1024 * 28 * 28},
    enforce_eager=True,
)
_MM_PROMPT = {
    "prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "Describe.<|im_end|>\n<|im_start|>assistant\n",
    "multi_modal_data": {"image": Image.new("RGB", (2492, 2492))},
    "mm_processor_kwargs": {"max_pixels": 8192 * 28 * 28},
}


@create_new_process_for_each_test()
def test_mm_item_over_encoder_compute_budget_is_rejected(
    vllm_runner: type[VllmRunner],
) -> None:
    """An encoder cache larger than the per-step encoder compute budget must
    not admit an item the encoder can never run; that request would wait
    forever instead of failing."""
    with (
        vllm_runner(
            "Qwen/Qwen2-VL-2B-Instruct",
            max_num_batched_tokens=2048,
            encoder_cache_size=32768,
            **_MM_RUNNER_KWARGS,
        ) as vllm_model,
        pytest.raises(VLLMValidationError, match="encoder budget 2048"),
    ):
        vllm_model.llm.generate(_MM_PROMPT)


@create_new_process_for_each_test()
def test_ec_consumer_admits_mm_item_over_encoder_compute_budget(
    vllm_runner: type[VllmRunner], tmp_path
) -> None:
    """An EC consumer serves connector hits without running the encoder, so
    only the encoder cache bounds an item there."""
    sampling_params = SamplingParams(temperature=0, max_tokens=8, logprobs=5)
    outputs = []
    # `ec_both` encodes and stores the item, and unlike `ec_producer` also
    # generates, giving the consumer a reference output.
    for role, max_num_batched_tokens in [("ec_both", 8192), ("ec_consumer", 2048)]:
        with vllm_runner(
            "Qwen/Qwen2-VL-2B-Instruct",
            max_num_batched_tokens=max_num_batched_tokens,
            encoder_cache_size=32768,
            ec_transfer_config=ECTransferConfig(
                ec_connector="ECExampleConnector",
                ec_role=role,
                ec_connector_extra_config={"shared_storage_path": str(tmp_path)},
            ),
            **_MM_RUNNER_KWARGS,
        ) as vllm_model:
            out = vllm_model.llm.generate(_MM_PROMPT, sampling_params)[0].outputs[0]
            outputs.append([(list(out.token_ids), out.text, out.logprobs)])
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="ec_both",
        name_1="ec_consumer",
    )
