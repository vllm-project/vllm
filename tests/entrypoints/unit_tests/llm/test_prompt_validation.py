# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import DeepseekV4Config, GPT2Config

from vllm import LLM, SamplingParams
from vllm.config import ModelConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import EmbedsPrompt
from vllm.inputs.engine import embeds_input
from vllm.models.deepseek_v4.common.mm_preprocess import IMAGE_PLACEHOLDER
from vllm.v1.engine.input_processor import InputProcessor

_V4_VISION = "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"


def test_empty_prompt(vllm_runner):
    with (
        vllm_runner("openai-community/gpt2", enforce_eager=True) as runner,
        pytest.raises(VLLMValidationError, match="decoder prompt cannot be empty"),
    ):
        runner.llm.generate([""])


def test_out_of_vocab_token(vllm_runner):
    with (
        vllm_runner("openai-community/gpt2", enforce_eager=True) as runner,
        pytest.raises(VLLMValidationError, match="out of vocabulary"),
    ):
        runner.llm.generate({"prompt_token_ids": [999999]})


def test_token_past_model_vocab(vllm_runner):
    # A text-only model whose tokenizer is larger than its vocab cannot embed
    # the extra ids; they must not reach the embedding lookup.
    with (
        vllm_runner(
            "openai-community/gpt2",
            enforce_eager=True,
            load_format="dummy",
            hf_overrides={"vocab_size": 50000},
        ) as runner,
        pytest.raises(VLLMValidationError, match="out of vocabulary"),
    ):
        runner.llm.generate({"prompt_token_ids": [50100]})


def test_out_of_vocab_token_skip_tokenizer_init(vllm_runner):
    # Without a tokenizer the model vocab size is the only bound; an
    # out-of-range id must not reach the embedding lookup.
    with (
        vllm_runner(
            "openai-community/gpt2",
            enforce_eager=True,
            skip_tokenizer_init=True,
        ) as runner,
        pytest.raises(VLLMValidationError, match="out of vocabulary"),
    ):
        runner.llm.generate({"prompt_token_ids": [999999]})


def test_deepseek_v4_prompt_embeds_language_model_only(tmp_path, vllm_runner):
    # Shrink the model before Transformers derives the per-layer routing types.
    config, _ = DeepseekV4Config.get_config_dict(_V4_VISION)
    config.update(num_hidden_layers=1, n_routed_experts=8, quantization_config=None)
    DeepseekV4Config(**config).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        language_model_only=True,
        enable_prompt_embeds=True,
        enforce_eager=True,
        block_size=256,
        max_num_seqs=1,
    ) as runner:
        model = runner.llm.model_config
        embeds = torch.zeros(3, model.get_hidden_size(), dtype=model.dtype)
        with pytest.raises(VLLMValidationError, match="Hash-MoE") as exc:
            runner.llm.enqueue(EmbedsPrompt(prompt_embeds=embeds), use_tqdm=False)
        assert exc.value.parameter == "prompt_embeds"


@pytest.mark.parametrize("num_hash_layers", [0, 1])
def test_deepseek_v4_prompt_embeds_routing_ids(tmp_path, num_hash_layers):
    config = DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"], num_hash_layers=num_hash_layers
    )
    config.save_pretrained(tmp_path)
    model = ModelConfig(
        model=str(tmp_path), skip_tokenizer_init=True, enable_prompt_embeds=True
    )
    processor = InputProcessor(VllmConfig(model_config=model))
    embeds = torch.zeros(3, config.hidden_size, dtype=model.dtype)

    def submit(ids=None, mask=None):
        prompt = embeds_input(embeds, prompt_token_ids=ids, is_token_ids=mask)
        return processor.process_inputs("test", prompt, SamplingParams(), ("generate",))

    mixed = [True, False, True]
    if num_hash_layers == 0:
        assert submit().prompt_embeds is embeds
        assert submit([0, 1, 2], mixed).prompt_is_token_ids == mixed
        return

    for ids, mask in ((None, None), ([0, 1], None), ([0, 1, 2], mixed)):
        with pytest.raises(VLLMValidationError, match="Hash-MoE"):
            submit(ids, mask)
    for token_id in (-1, config.vocab_size):
        with pytest.raises(VLLMValidationError, match="out of vocabulary"):
            submit([0, 1, token_id])
    for mask in (None, [True] * 3):
        request = submit([0, 1, 2], mask)
        assert request.prompt_token_ids == [0, 1, 2]
        assert request.prompt_embeds is embeds


def test_deepseek_v4_vision_prompt_embeds():
    model = ModelConfig(model=_V4_VISION, enable_prompt_embeds=True, max_model_len=2048)
    processor = InputProcessor(VllmConfig(model_config=model))
    params = SamplingParams(max_tokens=1)
    embeds = torch.zeros(3, model.get_hidden_size(), dtype=model.dtype)
    with pytest.raises(VLLMValidationError, match="Hash-MoE"):
        processor.process_inputs("embeds", embeds_input(embeds), params, ("generate",))

    image = {
        "prompt": IMAGE_PLACEHOLDER + "Describe this image.",
        "multi_modal_data": {"image": Image.new("RGB", (224, 224))},
    }
    (prompt,) = processor.renderer.render_cmpl([image])
    request = processor.process_inputs("image", prompt, params, ("generate",))
    assert request.prompt_token_ids == prompt["prompt_token_ids"]
    assert request.mm_features is not None
    assert [f.modality for f in request.mm_features] == ["image"]


def test_require_mm_embeds(vllm_runner):
    with (
        vllm_runner(
            "llava-hf/llava-1.5-7b-hf",
            enforce_eager=True,
            enable_mm_embeds=False,
        ) as runner,
        pytest.raises(ValueError, match="--enable-mm-embeds"),
    ):
        runner.llm.generate(
            {
                "prompt": "<image>",
                "multi_modal_data": {"image": torch.empty(1, 1, 1)},
            }
        )


def test_require_uint8_pixels_with_device_normalize(vllm_runner):
    with (
        vllm_runner(
            "llava-hf/llava-1.5-7b-hf", enforce_eager=True, load_format="dummy"
        ) as runner,
        pytest.raises(VLLMValidationError, match="--no-mm-device-do-normalize"),
    ):
        runner.llm.generate(
            {
                "prompt": "<image>",
                "multi_modal_data": {"image": np.zeros((32, 32, 3), np.float32)},
            }
        )


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_model_seed_out_of_numpy_range_fails_during_initialization(tmp_path, seed):
    GPT2Config(
        n_layer=1,
        n_head=1,
        n_embd=8,
        vocab_size=16,
        bos_token_id=1,
        eos_token_id=2,
    ).save_pretrained(tmp_path)

    with pytest.raises(ValueError, match="seed"):
        LLM(
            model=str(tmp_path),
            seed=seed,
            skip_tokenizer_init=True,
            load_format="dummy",
            max_model_len=16,
            enforce_eager=True,
        )


def test_truncation_preserves_reusable_prompt(vllm_runner):
    """Request-local truncation must not shorten a later reuse of the input."""
    with vllm_runner(
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=1,
        gpu_memory_utilization=0.1,
    ) as runner:
        llm = runner.llm
        original_token_ids = llm.get_tokenizer().encode(
            "Remember this secret word: pineapple. What was the secret word?"
        )
        sampling_params = SamplingParams(temperature=0, max_tokens=1)
        for side in ("left", "right"):
            prompt = {"prompt_token_ids": original_token_ids.copy()}
            truncated = llm.generate(
                prompt,
                sampling_params,
                tokenization_kwargs={
                    "truncate_prompt_tokens": 6,
                    "truncation_side": side,
                },
                use_tqdm=False,
            )[0]
            expected_token_ids = (
                original_token_ids[-6:] if side == "left" else original_token_ids[:6]
            )
            assert truncated.prompt_token_ids == expected_token_ids
            assert prompt == {"prompt_token_ids": original_token_ids}
            reused = llm.generate(prompt, sampling_params, use_tqdm=False)[0]
            assert reused.prompt_token_ids == original_token_ids
