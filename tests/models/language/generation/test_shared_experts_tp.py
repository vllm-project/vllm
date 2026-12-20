# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import AriaTextConfig, AriaTextForCausalLM

from vllm import SamplingParams
from vllm.platforms import current_platform


@pytest.mark.cpu_model
@pytest.mark.skipif(not current_platform.is_cpu(), reason="CPU/Gloo regression")
def test_shared_experts_with_tensor_parallel(vllm_runner, tmp_path, monkeypatch):
    """Shared experts at TP=2 must match the unsharded Transformers reference."""
    monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
    torch.manual_seed(0)
    config = AriaTextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        moe_num_experts=2,
        moe_topk=1,
    )
    model = AriaTextForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    prompts = [[1, 6, 11], [1, 12, 4]]
    with torch.inference_mode():
        expected = model(torch.tensor(prompts)).logits[:, -1].log_softmax(-1)

    with vllm_runner(
        str(tmp_path),
        model_impl="transformers",
        dtype="float32",
        tensor_parallel_size=2,
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=32,
        kv_cache_memory_bytes=8 * 1024**2,
        max_logprobs=-1,
    ) as vllm_model:
        outputs = vllm_model.llm.generate(
            [{"prompt_token_ids": tokens} for tokens in prompts],
            SamplingParams(
                temperature=0.0, max_tokens=1, logprobs=-1, detokenize=False
            ),
            use_tqdm=False,
        )

    logprobs = [output.outputs[0].logprobs[0] for output in outputs]
    actual = torch.tensor(
        [[rows[token].logprob for token in sorted(rows)] for rows in logprobs]
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
