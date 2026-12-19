# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm import SamplingParams
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter


@pytest.mark.parametrize(
    "device,query_len,draft_slots,logit_budget,expected",
    [
        ("cpu", 9, 0, 1024, (0, 0)),
        ("cuda", 1, 0, 1024, (0, 0)),
        ("cuda", 9, 0, 350, (39, 350)),  # Adaptive verification cap.
        ("cuda", 9, 1, 1024, (103, 921)),  # 102 full AR requests and a tail.
    ],
)
def test_verification_batch_shape(
    device, query_len, draft_slots, logit_budget, expected
):
    from vllm.v1.worker.gpu.spec_decode.profiling import _verification_batch_shape

    assert (
        _verification_batch_shape(
            torch.device(device), query_len, 512, 1024, draft_slots, logit_budget
        )
        == expected
    )


def _reset_peak(worker):
    torch.accelerator.synchronize(worker.device)
    torch.accelerator.reset_peak_memory_stats(worker.device)
    return (
        worker.peak_activation_memory,
        torch.accelerator.memory_allocated(worker.device),
    )


def _read_peak(worker):
    torch.accelerator.synchronize(worker.device)
    return torch.accelerator.max_memory_allocated(worker.device)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires a GPU")
def test_startup_profile_covers_speculative_verification(vllm_runner, enable_pickle):
    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        max_model_len=256,
        max_num_batched_tokens=512,
        max_num_seqs=64,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 8,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 4,
        },
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm
        prompts = [("alpha beta gamma delta " * 16) + f"#{i}" for i in range(64)]
        params = SamplingParams(
            temperature=0.9,
            top_p=0.9,
            top_k=50,
            logprobs=5,
            repetition_penalty=1.2,
            seed=0,
            max_tokens=32,
            ignore_eos=True,
        )
        ((profiled, baseline),) = llm.collective_rpc(_reset_peak)
        llm.generate(prompts, params, use_tqdm=False)
        (peak,) = llm.collective_rpc(_read_peak)
        verified = sum(
            m.value
            for m in llm.get_metrics()
            if isinstance(m, Counter)
            and m.name == "vllm:spec_decode_num_verified_tokens"
        )

    assert verified > 0
    assert peak - baseline <= profiled, (
        f"Verification peaked at {peak - baseline} bytes, above {profiled} profiled"
    )
