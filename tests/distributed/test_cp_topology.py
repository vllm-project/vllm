# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA generation across the PCP axis and the full TP x PCP grid."""

import pytest

from tests.models.deepseek_v32.test_shardq_sequence_parallel import (
    shardq_checkpoint as shardq_checkpoint,
)
from tests.utils import multi_gpu_test
from vllm import TokensPrompt
from vllm.platforms import current_platform

from .test_context_parallel import _compare_cp_outputs, _cp_generate


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or not (
        current_platform.is_device_capability_family(90)
        or current_platform.is_device_capability_family(100)
    ),
    reason="Sparse FlashMLA requires Hopper or Blackwell",
)
@multi_gpu_test(num_gpus=4)
def test_sparse_joint_layout(vllm_runner, shardq_checkpoint):
    """DCP across PCP or TP x PCP must preserve cold and cached generation."""
    # Exceed index_topk=512 and align the prefix to all three KV layouts.
    prefix = [2 + i % 997 for i in range(768)]
    cold = TokensPrompt(prompt_token_ids=prefix + [17] * 33)
    hot = TokensPrompt(prompt_token_ids=prefix + [23] * 65)
    outputs = []
    for dcp_size in (1, 2, 4):
        with vllm_runner(
            shardq_checkpoint,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=dcp_size,
            dcp_comm_backend="ag_rs",
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
            attention_config={"backend": "FLASHMLA_SPARSE"},
            kv_cache_dtype="fp8_ds_mla",
            block_size=64,
            cp_kv_cache_interleave_size=1,
            enforce_eager=True,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            max_num_batched_tokens=256,
            max_model_len=1024,
            max_num_seqs=4,
            gpu_memory_utilization=0.1,
        ) as runner:
            results = _cp_generate(runner.llm, [cold], cached=0)
            results.extend(_cp_generate(runner.llm, [hot], cached=len(prefix)))
            outputs.append(results)
    _compare_cp_outputs(outputs[0], outputs[1], 2)
    _compare_cp_outputs(outputs[0], outputs[2], 4)
