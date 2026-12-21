# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)


def test_wait_for_stream_delays_output():
    """The output must not be ready before work enqueued after its copy."""
    main_stream = torch.cuda.current_stream()
    sampled = torch.tensor([[5], [7]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=torch.zeros_like(num_sampled),
        ),
        num_sampled,
        main_stream=main_stream,
        copy_stream=torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
    )

    # Long work standing in for the drafter.
    x = torch.randn(4096, 4096, device="cuda")
    y = x
    for _ in range(64):
        y = y @ x * 1e-3
    drafter_done = main_stream.record_event()
    out.wait_for_stream(main_stream)

    result = out.get_output()
    assert drafter_done.query()
    assert result.sampled_token_ids == [[5], [7]]


def test_replay_survives_next_proposal_in_reordered_batch():
    drafts = torch.tensor([[11, 12, 13], [21, 22, 23]], device="cuda")
    rows = torch.tensor([1, 0], device="cuda")
    sampled = torch.tensor([[21, 99], [98, -1]], device="cuda")
    counts = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["b", "a"]),
        SamplerOutput(sampled, None, None, counts, 4 - counts),
        counts,
        main_stream=torch.cuda.current_stream(),
        copy_stream=torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
        num_drafted_tokens_per_req=torch.full_like(counts, 3),
        num_verified_tokens_per_req=torch.full_like(counts, 3),
        replay_draft_token_ids=drafts[rows],
    )
    drafts.fill_(42)
    result = out.get_output()
    assert result.sampled_token_ids == [[21, 99], [98]]
    assert result.replay_draft_token_ids == [[21, 22, 23], [11, 12, 13]]
