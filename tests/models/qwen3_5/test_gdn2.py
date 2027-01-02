# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from pathlib import Path

import pytest

from tests.models.registry import HF_EXAMPLE_MODELS
from vllm import SamplingParams
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")


@pytest.mark.parametrize("graph,chunk", [(False, False), (True, False), (True, True)])
def test_qwen35_gdn2_greedy_decode(vllm_runner, graph, chunk):
    """Check packed prefill, cached decoding and reuse of request slots."""
    if chunk:
        pytest.importorskip("fla.modules.l2norm")
        pytest.importorskip("fla.ops.gdn2.chunk_fwd")
    # CI uses upstream Qwen config/tokenizer and synthetic weights. A local
    # converted checkpoint additionally enables the fixed Transformers oracle.
    checkpoint = os.getenv("GDN2_TEST_CHECKPOINT")
    info = HF_EXAMPLE_MODELS.get_hf_info("Qwen35GDN2ForConditionalGeneration")
    if checkpoint:
        assert Path(checkpoint).is_dir()
    with vllm_runner(
        checkpoint or info.default,
        load_format="auto" if checkpoint else "dummy",
        hf_overrides={} if checkpoint else info.hf_overrides,
        enable_chunked_prefill=True,
        enforce_eager=not graph,
        additional_config=(
            {"gdn_prefill_backend": "triton", "gdn2_chunk_threshold": 64}
            if chunk
            else {}
        ),
        compilation_config=(
            {"decode_cudagraph_capture_request_sizes": [1, 2]} if graph else {}
        ),
        enable_prefix_caching=False,
        max_num_seqs=2,
        max_model_len=512,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.35,
        attention_backend="TRITON_ATTN",
        dtype="bfloat16",
    ) as runner:
        llm = runner.llm
        assert (
            llm.llm_engine.vllm_config.cache_config.mamba_ssm_cache_dtype == "float32"
        )
        # Greedy full-prefix Transformers oracle with use_cache=False.
        short = "The capital of France is"
        long = "Read the following facts about geography. " * 14 + short
        chinese = "中国的首都是"
        expected = {
            short: [11751, 13, 198, 760, 6511, 314, 9564, 369],
            long: [11751, 13, 561, 6511, 314, 9564, 369, 19241],
            chinese: [98116, 3709, 96051, 110161, 95726, 97128, 104001, 95761],
        }
        previous = {}
        for prompts in (
            [short],
            [long],
            [short, long],
            [long, short],
            [short],
            [long, chinese],
            [chinese],
            [chinese, long],
            [chinese],
        ):
            outputs = llm.generate(
                prompts,
                SamplingParams(temperature=0, max_tokens=8, logprobs=2),
                use_tqdm=False,
            )
            for prompt, result in zip(prompts, outputs, strict=True):
                out = result.outputs[0]
                # Reordering or reusing slots at the same batch size must
                # reproduce every greedy token, including ties.
                key = (len(prompts), prompt)
                ids = list(out.token_ids)
                assert len(ids) == 8
                assert ids == previous.setdefault(key, ids)
                if checkpoint:
                    assert out.logprobs is not None
                    for token, ref, scores in zip(
                        ids, expected[prompt], out.logprobs, strict=True
                    ):
                        # A BF16 tie may pick a different maximizer than HF.
                        # Require exact equality, not just top-k membership.
                        assert scores[token].logprob == scores[ref].logprob


@pytest.mark.parametrize("tokens,heads,dim", [(1, 16, 128), (4, 3, 64), (129, 16, 128)])
def test_qwen35_gdn2_gates(tokens, heads, dim):
    import torch

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn2 import fused_gdn2_gates

    width = heads * dim
    gen = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda", generator=gen)

    x = rand(tokens, width * 7)
    a = rand(heads)
    bias = rand(width)
    f, b, w, z = x.chunk(7, -1)[3:]
    f[0, :4] = x.new_tensor([-100, -20, 20, 100])
    shape = (tokens, heads, dim)
    ref = torch.nn.functional.softplus(f.float() + bias).view(shape)
    ref = -a.float().exp()[:, None] * ref
    decay, erase, write, gate = fused_gdn2_gates(x, a, bias)
    torch.testing.assert_close(decay, ref, atol=1e-7, rtol=2e-6)
    torch.testing.assert_close(erase, b.sigmoid().view(shape), atol=0, rtol=0)
    torch.testing.assert_close(write, w.sigmoid().view(shape), atol=0, rtol=0)
    torch.testing.assert_close(gate, z.view(shape), atol=0, rtol=0)
