# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from
# https://github.com/fmmoret/vllm/blob/fm-support-lora-on-quantized-models/tests/lora/test_llama.py
from dataclasses import dataclass

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

import vllm
from vllm.lora.request import LoRARequest
from vllm.platforms import current_platform


@dataclass(slots=True)
class ModelWithQuantization:
    model_path: str
    quantization: str


MODELS: list[ModelWithQuantization]
# AWQ quantization is currently not supported in ROCm.
if current_platform.is_rocm():
    MODELS = [
        ModelWithQuantization(
            model_path="vllm/Qwen3-0.6B-GPTQ-Int4",
            quantization="gptq",
        ),
    ]
else:
    MODELS = [
        ModelWithQuantization(model_path="vllm/Qwen3-0.6B-AWQ", quantization="awq"),
        ModelWithQuantization(
            model_path="vllm/Qwen3-0.6B-GPTQ-Int4",
            quantization="gptq",
        ),
    ]


def do_sample(
    llm: vllm.LLM, lora_path: str | None, lora_id: int, max_tokens: int = 256
) -> list[str]:
    messages = [
        [
            {
                "role": "system",
                "content": "Follow the instructions to make animal noises",
            },
            {"role": "user", "content": "Make your favorite animal noise."},
        ],
        [
            {
                "role": "system",
                "content": "You are a cat. Reply only with your sound.",
            },
            {"role": "user", "content": "What do you say?"},
        ],
    ]
    sampling_params = vllm.SamplingParams(temperature=0, max_tokens=max_tokens)
    outputs = llm.chat(
        messages,
        sampling_params,
        chat_template_kwargs={"enable_thinking": False},
        lora_request=(
            LoRARequest(str(lora_id), lora_id, lora_path) if lora_path else None
        ),
        use_tqdm=False,
    )
    generated_texts: list[str] = []
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        generated_texts.append(generated_text)
        print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")
    return generated_texts


@pytest.mark.parametrize("model", MODELS)
def test_quant_model_lora(
    vllm_runner, qwen3_meowing_lora_files, qwen3_woofing_lora_files, model
):
    with vllm_runner(
        model.model_path,
        enable_lora=True,
        max_num_seqs=16,
        max_loras=4,
        max_model_len=400,
        gpu_memory_utilization=0.2,  # avoid OOM
        quantization=model.quantization,
        enable_chunked_prefill=True,
    ) as runner:
        loras = [
            (
                qwen3_meowing_lora_files,
                1,
                ["Meow Meow Meow Meow Meow"] * 2,
            ),
            (
                qwen3_woofing_lora_files,
                2,
                ["Woof Woof Woof Woof Woof"] * 2,
            ),
        ]
        max_tokens = 10
        base_output = do_sample(runner.llm, None, lora_id=0, max_tokens=max_tokens)
        for lora_path, lora_id, expected_output in loras:
            output = do_sample(
                runner.llm,
                lora_path,
                lora_id=lora_id,
                max_tokens=max_tokens,
            )
            assert output == expected_output
            assert output != base_output


@pytest.mark.parametrize("model", MODELS)
def test_quant_model_tp_equality(
    vllm_runner, qwen3_meowing_lora_files, num_gpus_available, model
):
    if num_gpus_available < 2:
        pytest.skip(f"Not enough GPUs for tensor parallelism {2}")
    with vllm_runner(
        model.model_path,
        enable_lora=True,
        max_num_seqs=16,
        max_loras=4,
        max_model_len=400,
        gpu_memory_utilization=0.2,  # avoid OOM
        quantization=model.quantization,
        enable_chunked_prefill=True,
    ) as runner_tp1:
        output_tp1 = do_sample(
            runner_tp1.llm, qwen3_meowing_lora_files, lora_id=1, max_tokens=10
        )

    with vllm_runner(
        model.model_path,
        enable_lora=True,
        max_num_seqs=16,
        max_loras=4,
        tensor_parallel_size=2,
        max_model_len=400,
        gpu_memory_utilization=0.2,  # avoid OOM
        quantization=model.quantization,
        enable_chunked_prefill=True,
    ) as runner_tp2:
        output_tp2 = do_sample(
            runner_tp2.llm, qwen3_meowing_lora_files, lora_id=1, max_tokens=10
        )

    assert output_tp1 == output_tp2


def _make_packed_embedding_lora_models(tmp_path):
    torch.manual_seed(123)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config).half()
    state = model.state_dict()
    name = "model.embed_tokens.weight"
    weight = state[name].float()
    scales = (weight.abs().amax(1, keepdim=True) / 7).clamp_min(2**-14).half()
    codes = (weight / scales.float()).round().clamp(-8, 7).to(torch.int8)
    # Match the kernel's FP32 multiply followed by one FP16 rounding.
    model.model.embed_tokens.weight.data.copy_((codes.float() * scales.float()).half())
    dense_path, packed_path = tmp_path / "dense", tmp_path / "packed"
    model.save_pretrained(dense_path)
    packed_path.mkdir()
    state.pop(name)
    state.update(
        {
            "model.embed_tokens.weight_packed": pack_to_int32(codes, 4).contiguous(),
            "model.embed_tokens.weight_scale": scales,
            "model.embed_tokens.weight_shape": torch.tensor(weight.shape),
        }
    )
    save_file(state, str(packed_path / "model.safetensors"), metadata={"format": "pt"})
    config.quantization_config = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "embedding": {
                "targets": ["Embedding"],
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "strategy": "channel",
                    "symmetric": True,
                    "dynamic": False,
                },
            }
        },
        "ignore": ["lm_head"],
    }
    config.save_pretrained(packed_path)
    del config.quantization_config
    adapter = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=8,
            target_modules=["embed_tokens"],
            task_type="CAUSAL_LM",
            init_lora_weights=False,
        ),
    )
    with torch.no_grad():
        for parameter_name, parameter in adapter.named_parameters():
            if "lora_embedding_" in parameter_name:
                parameter.mul_(0.1)
    adapter_path = tmp_path / "adapter"
    adapter.save_pretrained(adapter_path, save_embedding_layers=False)
    return dense_path, packed_path, adapter_path


def test_packed_embedding_lora_matches_dequantized_checkpoint(
    vllm_runner, tmp_path, monkeypatch
):
    """Packed input embeddings retain the same nonzero LoRA delta as dense ones."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    dense_path, packed_path, adapter_path = _make_packed_embedding_lora_models(tmp_path)
    prompts = [list(range(start, start + 24)) for start in (5, 37, 79, 141)]
    params = vllm.SamplingParams(
        temperature=0, max_tokens=8, prompt_logprobs=0, detokenize=False
    )
    results = []
    for path in (dense_path, packed_path):
        with vllm_runner(
            str(path),
            dtype="float16",
            skip_tokenizer_init=True,
            enable_lora=True,
            max_lora_rank=8,
            lora_target_modules=["embed_tokens"],
            enforce_eager=True,
            max_model_len=256,
            max_num_batched_tokens=256,
            max_num_seqs=4,
            kv_cache_memory_bytes=64 * 1024**2,
            seed=123,
            enable_prefix_caching=False,
        ) as runner:
            cases = []
            for request in (None, LoRARequest("embedding", 1, str(adapter_path))):
                outputs = runner.llm.generate(
                    [{"prompt_token_ids": ids} for ids in prompts],
                    params,
                    lora_request=request,
                    use_tqdm=False,
                )
                token_ids, logprobs = [], []
                for ids, output in zip(prompts, outputs):
                    token_ids.append(output.outputs[0].token_ids)
                    assert output.prompt_logprobs is not None
                    for token, row in zip(ids[1:], output.prompt_logprobs[1:]):
                        assert row is not None
                        logprobs.append(row[token].logprob)
                cases.append((token_ids, logprobs))
            results.append(cases)
    assert results[0] == results[1]
    base_logprobs, lora_logprobs = (torch.tensor(case[1]) for case in results[1])
    assert (base_logprobs - lora_logprobs).abs().max().item() > 1e-3
