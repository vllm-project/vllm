# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3 at TP2 with MTP, prefix caching and a CPU KV tier.

The GPU cache holds fewer tokens than the document set, so every revisit has
to load the sparse MLA and indexer caches back from CPU.
"""

import random

import pytest

from vllm import LLM, SamplingParams
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter

from ....utils import create_new_process_for_each_test, multi_gpu_marks
from .utils import GLM5, random_prompt, reduced_llm_kwargs

pytestmark = [
    pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only"),
    pytest.mark.optional,
    *multi_gpu_marks(num_gpus=2),
]

CPU_BYTES = 4 << 30
NUM_DOCS = 8
DOC_LEN = 12000
MAX_TOKENS = 16


def _offloading_connector(spec_name: str) -> dict:
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": spec_name,
            "cpu_bytes_to_use": CPU_BYTES,
            "eviction_policy": "lru",
            "block_size": 256,
        },
    }


@create_new_process_for_each_test("spawn")
def _run_offload(kv_transfer_config: dict) -> None:
    llm = LLM(
        **reduced_llm_kwargs(
            GLM5,
            tensor_parallel_size=2,
            max_model_len=32768,
            max_num_batched_tokens=8192,
            max_num_seqs=16,
            num_gpu_blocks_override=600,
            disable_log_stats=False,
            kv_transfer_config=kv_transfer_config,
            speculative_config={"method": "mtp", "num_speculative_tokens": 1},
        )
    )
    cache_config = llm.llm_engine.vllm_config.cache_config
    assert cache_config.num_gpu_blocks is not None
    assert cache_config.num_gpu_blocks * cache_config.block_size < NUM_DOCS * DOC_LEN

    rng = random.Random(0)
    docs = [random_prompt(rng, DOC_LEN)["prompt_token_ids"] for _ in range(NUM_DOCS)]
    sampling = SamplingParams(max_tokens=MAX_TOKENS, ignore_eos=True, temperature=0.0)
    for _ in range(4):
        prompts = [random_prompt(rng, DOC_LEN + 32, doc) for doc in docs]
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        assert all(len(o.outputs[0].token_ids) == MAX_TOKENS for o in outputs)

    hits = next(
        m.value
        for m in llm.get_metrics()
        if isinstance(m, Counter) and m.name == "vllm:external_prefix_cache_hits"
    )
    # Every revisit of a document is a CPU hit.
    assert hits >= 3 * NUM_DOCS * (DOC_LEN // 2), hits


@pytest.mark.parametrize(
    "kv_transfer_config",
    [
        pytest.param(_offloading_connector("CPUOffloadingSpec"), id="cpu"),
        pytest.param(_offloading_connector("TieringOffloadingSpec"), id="tiering"),
        pytest.param(
            {
                "kv_connector": "SimpleCPUOffloadConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "cpu_bytes_to_use": CPU_BYTES,
                    "lazy_offload": False,
                },
            },
            id="simple-cpu",
        ),
    ],
)
def test_offload_tp2(monkeypatch: pytest.MonkeyPatch, kv_transfer_config: dict):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    _run_offload(kv_transfer_config)
