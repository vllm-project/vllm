# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash's kpool indexer under MTP, prefix caching and chunked prefill.

Long prompts that share prefixes cut at kpool and page boundaries run next to
short MTP requests on a small KV cache, so blocks are evicted and reused while
drafts are in flight. The KDA head override puts the attention block on the
TP4 (1152) and TP8 (640) geometry on a single GPU.
"""

import random

import pytest

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

from ....utils import create_new_process_for_each_test
from .utils import GLM5_FLASH, random_prompt, reduced_llm_kwargs

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")

LONG_PROMPT_LENS = [1153, 1281, 2338, 4099, 9001, 12345, 20003, 40001]
SHARED_PREFIX_LENS = [1152, 1280, 2304, 4096, 8191]


def _tail_cache_rows(worker) -> tuple[int, list[int]]:
    from vllm.models.glm5next.common.attention import Glm5NextTailCache

    layers = worker.vllm_config.compilation_config.static_forward_context
    rows = [
        layer.kv_cache.shape[0]
        for layer in layers.values()
        if isinstance(layer, Glm5NextTailCache)
    ]
    return worker.model_runner.kv_cache_config.num_blocks, rows


@create_new_process_for_each_test("spawn")
def _run_churn(
    linear_num_heads: int,
    block_size: int,
    num_speculative_tokens: int,
    max_prompt_len: int,
    num_rounds: int,
) -> None:
    llm = LLM(
        **reduced_llm_kwargs(
            GLM5_FLASH,
            linear_num_heads=linear_num_heads,
            max_model_len=max_prompt_len + 1024,
            max_num_batched_tokens=4096,
            max_num_seqs=32,
            enable_chunked_prefill=True,
            num_gpu_blocks_override=300,
            speculative_config={
                "method": "mtp",
                "num_speculative_tokens": num_speculative_tokens,
            },
        )
    )
    assert llm.llm_engine.vllm_config.cache_config.block_size == block_size

    # The kpool kernels drop tail-ring slots past the tail cache, so it must
    # hold a row for every block id the pool can hand out.
    for num_blocks, rows in llm.collective_rpc(_tail_cache_rows):
        assert rows and all(r >= num_blocks for r in rows), (num_blocks, rows)

    rng = random.Random(0)
    shared = random_prompt(rng, max(SHARED_PREFIX_LENS))["prompt_token_ids"]
    long_lens = [n for n in LONG_PROMPT_LENS if n <= max_prompt_len]
    for _ in range(num_rounds):
        prompts = []
        for _ in range(6):
            n = rng.choice(long_lens)
            prefix = shared[: min(n - 3, rng.choice(SHARED_PREFIX_LENS))]
            prompts.append(random_prompt(rng, n, prefix))
        prompts += [random_prompt(rng, rng.randrange(5, 40)) for _ in range(6)]
        max_tokens = [rng.choice([3, 17, 64, 200]) for _ in prompts]
        outputs = llm.generate(
            prompts,
            [
                SamplingParams(max_tokens=n, ignore_eos=True, temperature=0.0)
                for n in max_tokens
            ],
            use_tqdm=False,
        )
        assert [len(o.outputs[0].token_ids) for o in outputs] == max_tokens


@pytest.mark.parametrize(
    "linear_num_heads, block_size, num_speculative_tokens, max_prompt_len, rounds",
    [
        pytest.param(16, 1152, 2, 20003, 3, id="block1152-mtp2"),
        pytest.param(
            16, 1152, 1, 40001, 6, id="block1152-mtp1", marks=pytest.mark.optional
        ),
        pytest.param(
            16, 1152, 5, 40001, 6, id="block1152-mtp5", marks=pytest.mark.optional
        ),
        pytest.param(
            8, 640, 2, 40001, 6, id="block640-mtp2", marks=pytest.mark.optional
        ),
    ],
)
def test_kpool_mtp_churn(
    monkeypatch: pytest.MonkeyPatch,
    linear_num_heads: int,
    block_size: int,
    num_speculative_tokens: int,
    max_prompt_len: int,
    rounds: int,
):
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    _run_churn(
        linear_num_heads, block_size, num_speculative_tokens, max_prompt_len, rounds
    )
