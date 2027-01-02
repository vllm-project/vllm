# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading

import pytest
import torch

from tests.config_utils import create_test_model_config
from vllm.config import ParallelConfig, SpeculativeConfig
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.states import SamplingStates

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)


def _record_uva_completion(stream=None):
    record = getattr(buffer_utils, "record_uva_pool_step_completion", None)
    if record is not None:
        record(stream)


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


@pytest.mark.skipif(not is_uva_available(), reason="Requires UVA")
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_drafter_inputs_survive_request_reuse(scale):
    """Step completion protects drafter reads from a later slot reuse."""
    target = create_test_model_config()
    spec = SpeculativeConfig(
        method="draft_model",
        model=target.model,
        target_model_config=target,
        target_parallel_config=ParallelConfig(),
        num_speculative_tokens=1,
        draft_sample_method="probabilistic",
        draft_temperature_scale=scale,
    )
    states = SamplingStates(2, 128, spec)
    states.add_request(0, SamplingParams(temperature=0.5, seed=11))
    states.apply_staged_writes()
    _record_uva_completion()

    temperature = torch.empty_like(states.draft_temperature.gpu)
    seeds = torch.empty_like(states.seeds.gpu)
    reader_stream = torch.cuda.Stream()
    main_stream = torch.cuda.current_stream()
    reader_done = torch.cuda.Event()
    reader_stream.wait_stream(main_stream)
    with torch.cuda.stream(reader_stream):
        # Delay the reader after the host has received output readiness. The
        # completion event below joins this stream before the next admission.
        torch.cuda._sleep(200_000_000)
        temperature.copy_(states.draft_temperature.gpu)
        seeds.copy_(states.seeds.gpu)
        reader_done.record(reader_stream)
    main_stream.wait_stream(reader_stream)
    _record_uva_completion(main_stream)

    def admit_requests() -> None:
        states.add_request(1, SamplingParams(temperature=1.0, seed=22))
        states.apply_staged_writes()
        states.add_request(0, SamplingParams(temperature=1.5, seed=33))
        states.apply_staged_writes()

    # Slot reuse may wait for the reader, but it must never overwrite the
    # generation that the drafter already queued.
    writer = threading.Thread(target=admit_requests)
    writer.start()
    writer.join()
    main_stream.synchronize()

    assert reader_done.query()
    assert temperature.tolist() == [0.5 * scale, scale]
    assert seeds.tolist() == [11, 0]
