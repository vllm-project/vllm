# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-weight regression for Mamba parallelism group, chunking, graphs and MTP."""

import os

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter


@pytest.fixture(scope="module")
def tp_reference(vllm_runner):
    model = os.getenv("GLM53_FLASH_MODEL", "zai-org/GLM-5.3-Flash")
    prompts = [
        "Question: Alice has 17 apples and buys 8 more. How many apples? Answer:",
        "The following numbers form a sequence: "
        + "1, 2, 3, 4, " * 151
        + "\nQuestion: What is 13 plus 29? Answer:",
        "Question: A box has 7 rows of 9 pencils. How many pencils? Answer:",
    ]
    options = dict(
        language_model_only=True,
        max_model_len=4096,
        max_num_seqs=8,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        block_size=256,
        dtype="bfloat16",
        distributed_executor_backend="mp",
        seed=0,
    )
    with vllm_runner(
        model, tensor_parallel_size=8, enforce_eager=True, **options
    ) as baseline:
        tokenizer = baseline.llm.get_tokenizer()
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for prompt in prompts
        ]
        batches = [prompts, prompts, prompts[:1]]
        references = [
            baseline.generate_greedy_logprobs(batch, 32, 5) for batch in batches
        ]
    return model, options, batches, references


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Kpool PCP requires CUDA")
@pytest.mark.parametrize(
    ("tp_size", "pcp_size", "graph_mode", "num_spec"),
    [
        (1, 8, "NONE", 0),
        (2, 4, "FULL_AND_PIECEWISE", 3),
    ],
)
@multi_gpu_test(num_gpus=8)
def test_glm5next_pcp_matches_tp(
    vllm_runner,
    tp_reference,
    tp_size: int,
    pcp_size: int,
    graph_mode: str,
    num_spec: int,
):
    model, options, batches, references = tp_reference
    speculative_config = (
        {"method": "mtp", "num_speculative_tokens": num_spec} if num_spec else None
    )
    with vllm_runner(
        model,
        tensor_parallel_size=tp_size,
        prefill_context_parallel_size=pcp_size,
        enforce_eager=graph_mode == "NONE",
        compilation_config={
            "cudagraph_mode": graph_mode,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32],
        },
        speculative_config=speculative_config,
        disable_log_stats=not num_spec,
        **options,
    ) as pcp:
        for batch, reference in zip(batches, references, strict=True):
            actual = pcp.generate_greedy_logprobs(batch, 32, 5)
            check_logprobs_close(
                outputs_0_lst=reference,
                outputs_1_lst=actual,
                name_0="TP8",
                name_1=f"TP{tp_size}_PCP{pcp_size}",
            )
        if num_spec:
            assert any(
                isinstance(metric, Counter)
                and metric.name == "vllm:spec_decode_num_accepted_tokens"
                and metric.value > 0
                for metric in pcp.llm.get_metrics()
            )
