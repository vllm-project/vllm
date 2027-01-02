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


def test_token_values_copied_after_runner_stream():
    """`token_values` written late on the runner stream reach the host whole:
    their copy waits for the runner stream, as `sampled_token_ids`' does."""
    main_stream = torch.cuda.current_stream()
    sampled = torch.tensor([[5, 6], [7, 0]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([2, 1], dtype=torch.int32, device="cuda")
    expected = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 2, 2)
    token_values = torch.zeros_like(expected)
    torch.cuda._sleep(200_000_000)
    token_values.copy_(expected)
    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=torch.zeros_like(num_sampled),
            token_values=token_values,
        ),
        num_sampled,
        main_stream=main_stream,
        copy_stream=torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
    )

    result = out.get_output()
    assert result.sampled_token_ids == [[5, 6], [7]]
    assert result.token_values is not None
    assert result.token_values.tolist() == expected.cpu().tolist()
