# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare pure PCP with TP on the same GLM-5.3-Flash weights."""

import os

import pytest

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Kpool PCP requires CUDA")
@multi_gpu_test(num_gpus=4)
def test_glm5next_pcp_matches_tp(vllm_runner):
    model = os.getenv("GLM53_FLASH_MODEL", "zai-org/GLM-5.3-Flash")
    # Cross the 2048-token sparse indexer threshold, then decode with idle ranks.
    prompt = ", ".join(map(str, range(900))) + "\nWhat are the next five numbers?"
    options = dict(
        language_model_only=True,
        max_model_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        block_size=256,
        enforce_eager=True,
        distributed_executor_backend="mp",
        seed=0,
    )
    with vllm_runner(model, tensor_parallel_size=4, **options) as tp:
        prompt = tp.llm.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        reference = tp.generate_greedy_logprobs([prompt], 16, 5)

    # Force pools to straddle chunks on the PCP path.
    options.update(max_num_batched_tokens=257, enable_prefix_caching=False)
    with vllm_runner(model, prefill_context_parallel_size=4, **options) as pcp:
        actual = pcp.generate_greedy_logprobs([prompt], 16, 5)
    check_logprobs_close(
        outputs_0_lst=reference, outputs_1_lst=actual, name_0="TP4", name_1="PCP4"
    )
