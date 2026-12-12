# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMTP (native MTP + DFlash2) against target-only greedy decoding."""

import os

import pytest

from tests.models.utils import check_logprobs_close
from vllm import SamplingParams
from vllm.platforms import current_platform

from .utils import compute_acceptance_len, get_test_prompts

# The DMTP draft is not in the vllm-project HF organization yet, so CI cannot
# run this test; point these at local copies to run it.
TARGET = os.environ.get("DMTP_TARGET")
DRAFT = os.environ.get("DMTP_DRAFT")

pytestmark = [
    pytest.mark.skipif(not current_platform.is_cuda(), reason="DMTP needs CUDA"),
    pytest.mark.skipif(not (TARGET and DRAFT), reason="set DMTP_TARGET and DMTP_DRAFT"),
]

ENGINE_ARGS = dict(
    max_model_len=3072,
    max_num_seqs=16,
    enable_prefix_caching=False,
    async_scheduling=False,
    language_model_only=True,
    enable_chunked_prefill=True,
    disable_log_stats=False,
)
SAMPLING = SamplingParams(temperature=0, max_tokens=128, logprobs=5)


def _generate(llm, prompts):
    outputs = llm.chat(
        prompts, SAMPLING, chat_template_kwargs={"enable_thinking": False}
    )
    return [
        (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
        for o in outputs
    ]


@pytest.fixture(scope="module")
def prompts():
    return get_test_prompts(mm_enabled=False, num_prompts=32)


@pytest.fixture(scope="module")
def reference(prompts, vllm_runner):
    with vllm_runner(TARGET, **ENGINE_ARGS) as runner:
        return _generate(runner.llm, prompts)


@pytest.mark.parametrize(
    "engine_args",
    [
        {},
        # Prompts are split over several steps while other requests verify.
        {"enforce_eager": True, "max_num_batched_tokens": 64},
    ],
    ids=["cuda_graph", "eager_chunked_prefill"],
)
def test_dmtp_matches_target_greedy(engine_args, prompts, reference, vllm_runner):
    speculative_config = {
        "method": "dmtp",
        "model": DRAFT,
        "num_speculative_tokens": 7,
    }
    with vllm_runner(
        TARGET,
        speculative_config=speculative_config,
        **(ENGINE_ARGS | engine_args),
    ) as runner:
        before = runner.llm.get_metrics()
        outputs = _generate(runner.llm, prompts)
        acceptance_len = compute_acceptance_len(runner.llm.get_metrics(), before)

    check_logprobs_close(
        outputs_0_lst=reference,
        outputs_1_lst=outputs,
        name_0="target",
        name_1="dmtp",
    )
    # T1 from the native MTP head and T2..T7 anchored on it: a misaligned
    # native KV or selector anchor collapses acceptance well below this.
    assert acceptance_len > 4.0, acceptance_len
