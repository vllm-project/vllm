# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlexAttention gives the slots past a sequence's end the weight 0 but still
multiplies their V into the output, and it merges the block lists of a query
group, so a sequence also reads the unwritten slots of its neighbours. Those
slots must hold 0, which the worker guarantees by zeroing every newly
allocated block (#71782)."""

from dataclasses import replace

import pytest
import torch

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.attention.backends.flex_attention import FlexAttentionBackend
from vllm.v1.kv_cache_interface import AttentionSpec

MODEL = "Qwen/Qwen3-0.6B"
PROMPTS = [
    "The capital of France is",
    "Write two sentences about the ocean.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Q: What is 17 * 23?\nA:",
    "Once upon a time, in a small village by the sea,",
    "List three primary colors and explain each in one line:\n1.",
    (
        "Translate to German: 'The weather is nice today and I would like to go "
        "for a walk.'"
    ),
    "The quick brown fox jumps over the lazy dog. " * 3,
]
# NaN in both float16 and bfloat16.
NAN_BITS16 = 0x7FC0
# Each one is all the prompts in another order. They are long enough for a
# resend to take several blocks from the prefix cache.
LONG_PROMPTS = [" ".join(PROMPTS[i:] + PROMPTS[:i]) for i in range(len(PROMPTS))]


def test_flex_attention_backend_asks_for_zeroed_blocks():
    spec = AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float32
    )
    customized = FlexAttentionBackend.customize_spec(spec)
    assert customized.needs_zeroed_blocks
    # Only the need differs, so such layers still share a KV cache group.
    assert customized == spec
    assert replace(customized, block_size=32).needs_zeroed_blocks


def _kv_cache_views(worker):
    context = worker.model_runner.compilation_config.static_forward_context
    views = {}
    for layer in context.values():
        kv = getattr(layer, "kv_cache", None)
        if isinstance(kv, torch.Tensor):
            views[(kv.data_ptr(), kv.nbytes)] = kv
    return list(views.values())


def _fill_kv_cache_with_nan(worker):
    """Leave NaN wherever the next requests have not written yet."""
    for kv in _kv_cache_views(worker):
        kv.view(torch.int16).fill_(NAN_BITS16)
    torch.accelerator.synchronize()


def _nan_share(worker):
    return max(
        ((kv.view(torch.int16) & 0x7FFF) == NAN_BITS16).float().mean().item()
        for kv in _kv_cache_views(worker)
    )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="FlexAttention needs CUDA")
def test_flex_attention_does_not_read_stale_kv_cache(vllm_runner, monkeypatch):
    """A reused block keeps its previous owner's bytes past the new sequence's
    end. Generation must not change when those bytes are NaN."""
    # The test fills the KV cache itself, so the engine core has to run here.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with vllm_runner(
        MODEL,
        attention_config={"backend": "FLEX_ATTENTION"},
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
    ) as runner:
        engine_core = runner.llm.llm_engine.engine_core.engine_core
        call_workers = engine_core.model_executor.collective_rpc
        # Longer than one block, so decode also allocates blocks.
        sampling = SamplingParams(temperature=0, max_tokens=96)

        def generate():
            return [ids[0] for ids, _ in runner.generate(PROMPTS, sampling)]

        expected = generate()

        call_workers(_fill_kv_cache_with_nan, tuple())

        # Blocks that no request has taken since still hold the NaN.
        assert call_workers(_nan_share, tuple())[0] > 0
        assert generate() == expected


@pytest.mark.skipif(not current_platform.is_cuda(), reason="FlexAttention needs CUDA")
def test_flex_attention_prefix_cache_hit_does_not_read_stale_kv_cache(
    vllm_runner, monkeypatch
):
    """With prefix caching on, a resend takes the blocks of its prefix from the
    cache and allocates new blocks for the rest. NaN in every block before the
    first request must not reach the output, neither in the first generation
    nor in the resend."""
    # The test fills the KV cache itself, so the engine core has to run here.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

    def make_runner():
        return vllm_runner(
            MODEL,
            attention_config={"backend": "FLEX_ATTENTION"},
            enable_prefix_caching=True,
            gpu_memory_utilization=0.5,
        )

    def generate(runner):
        # The runner's helper drops the request outputs, and the hit of the
        # resend is part of what this test checks.
        return runner.llm.generate(
            runner.get_inputs(LONG_PROMPTS),
            sampling_params=SamplingParams(temperature=0, max_tokens=32),
            use_tqdm=False,
        )

    def token_ids(outputs):
        return [list(output.outputs[0].token_ids) for output in outputs]

    # A clean engine says which tokens the NaN must not change. It generates
    # twice, because a resend does not have to repeat the first generation
    # token for token: its prefill has another shape.
    with make_runner() as clean:
        expected = [token_ids(generate(clean)) for _ in range(2)]

    with make_runner() as runner:
        engine_core = runner.llm.llm_engine.engine_core.engine_core
        call_workers = engine_core.model_executor.collective_rpc
        call_workers(_fill_kv_cache_with_nan, tuple())
        assert call_workers(_nan_share, tuple())[0] > 0

        for tokens in expected:
            outputs = generate(runner)
            assert token_ids(outputs) == tokens
        # The resend read its prompt from the cache, so the zeroing is the only
        # thing that separates its new blocks from the NaN.
        assert all(output.num_cached_tokens for output in outputs), [
            output.num_cached_tokens for output in outputs
        ]
