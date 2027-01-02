# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

MODELS = [
    "RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w8a8",  # INT8 W8A8 MoE
]
DTYPE = ["bfloat16"]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", DTYPE)
def test_cpu_w8a8(vllm_runner, model, dtype):
    with vllm_runner(model, dtype=dtype) as llm:
        output = llm.generate_greedy(["The capital of France is"], max_tokens=32)
    assert output
    print(output)


@pytest.mark.parametrize(
    "model",
    # asymmetric activations take the oneDNN int8 linear kernel on every CPU
    ["nm-testing/tinyllama-oneshot-w8a8-channel-dynamic-token-v2-asym"],
)
def test_cpu_w8a8_reload_weights(vllm_runner, monkeypatch, model):
    # Direct reload keeps the weight scales the oneDNN handler points to; only
    # a layerwise reload frees them: reload layerwise.
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")

    def outputs(llm):
        prompts = ["The capital of France is", "def fibonacci(n):"]
        return llm.generate_greedy_logprobs(
            prompts, max_tokens=8, num_logprobs=0, num_prompt_logprobs=0
        )

    with vllm_runner(
        model,
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
    ) as llm:
        before = outputs(llm)
        llm.collective_rpc("reload_weights")
        assert outputs(llm) == before
