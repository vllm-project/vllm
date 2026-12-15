# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`AsyncOutput` must keep the EP fault flag alive until it has been copied.

The flag is computed on the main stream and copied on the copy stream after
`__init__` returns. If the GPU tensor were dropped at that point, the caching
allocator would hand its block back to the main stream, where the next kernel
could overwrite it before the copy ran: a spurious "fault detected" with an
all-zero rank mask.

An input-driven model's per-row failure flags follow the same rule for a later
writer: `ModelState.postprocess_state` may write them after `__init__` starts
the token copy, so `copy_row_statuses` copies them once the runner has issued
that write.
"""

import dataclasses
import weakref

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Requires CUDA streams"
)


class FakeManager:
    """query_fault(): a long kernel chain on the current stream, then a flag
    that reads False. Keeps no reference to the flag."""

    def __init__(self):
        self.x = torch.randn(4096, 4096, device="cuda")

    def query_fault(self):
        y = self.x
        for _ in range(16):
            y = y @ self.x * 1e-3
        flag = torch.zeros((), dtype=torch.bool, device="cuda")
        flag.add_(y[0, 0].isnan())  # ordered after the chain, stays False
        return flag

    def query_active_mask(self):
        return torch.zeros(2, dtype=torch.int32, device="cuda")


def _sampler_output(sampled, num_sampled, **extra):
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw: dict = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    kw.update(extra)
    return SamplerOutput(**kw)


def test_fault_flag_is_retained_until_copied(monkeypatch):
    mgr = FakeManager()
    monkeypatch.setattr(async_utils, "get_ep_all2all_manager", lambda: mgr)
    main_stream = torch.cuda.current_stream()
    copy_stream = torch.cuda.Stream()
    returned: list[weakref.ref] = []
    orig = mgr.query_fault

    def spy():
        flag = orig()
        returned.append(weakref.ref(flag))
        return flag

    monkeypatch.setattr(mgr, "query_fault", spy)

    sampled = torch.tensor([[5], [7]], dtype=torch.int64, device="cuda")
    num_sampled = torch.tensor([1, 1], dtype=torch.int32, device="cuda")
    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["a", "b"]),
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=True,
        pending_aux_output=None,
    )
    # The GPU flag is still referenced while the copy stream may read it.
    assert returned[0]() is not None
    # Anything the main stream allocates now must not alias the flag: fill
    # same-sized blocks with True while the copy is still queued.
    for _ in range(64):
        torch.full((), True, dtype=torch.bool, device="cuda")
    out.get_output()  # no RuntimeError("Fault detected ...")
    torch.accelerator.synchronize()


ROW_IDS = ["a", "b", "c"]


def _row_output(
    failed: torch.Tensor,
    model_runner_output: ModelRunnerOutput | None = None,
    copy_stream: torch.cuda.Stream | None = None,
    **kwargs,
) -> AsyncOutput:
    """The output of a step of rows `ROW_IDS`, one token each, whose sampler
    returns the per-row failure flags `failed`, copied on `copy_stream` (a new
    stream if None)."""
    num_sampled = torch.ones(len(ROW_IDS), dtype=torch.int32, device="cuda")
    sampled = torch.arange(len(ROW_IDS), dtype=torch.int64, device="cuda")[:, None]
    return AsyncOutput(
        model_runner_output or ModelRunnerOutput(req_ids=list(ROW_IDS)),
        _sampler_output(sampled, num_sampled, failed=failed),
        num_sampled,
        main_stream=torch.cuda.current_stream(),
        copy_stream=copy_stream or torch.cuda.Stream(),
        check_ep_fault=False,
        pending_aux_output=None,
        **kwargs,
    )


def _runner_stream_waits(monkeypatch) -> list[str]:
    """Record each host synchronize and each wait the runner stream is made to
    take; the copy stream's waits are its own."""
    waits: list[str] = []
    main_stream = torch.cuda.current_stream()
    for module in (torch.cuda, torch.accelerator, torch.cuda.Stream):
        monkeypatch.setattr(
            module, "synchronize", lambda *args, **kwargs: waits.append("sync")
        )
    for name in ("wait_stream", "wait_event"):
        wait = getattr(torch.cuda.Stream, name)

        def record(stream, other, _wait=wait, _name=name):
            if stream == main_stream:
                waits.append(_name)
            return _wait(stream, other)

        monkeypatch.setattr(torch.cuda.Stream, name, record)
    return waits


def test_failure_flag_written_after_the_token_copy_reaches_the_host(monkeypatch):
    """A flag the model writes after `AsyncOutput` starts the token copy, as
    `postprocess_state` may, reaches `failed_req_ids` with no runner-stream
    wait."""
    waits = _runner_stream_waits(monkeypatch)
    failed = torch.zeros(len(ROW_IDS), dtype=torch.bool, device="cuda")
    copy_stream = torch.cuda.Stream()
    out = _row_output(failed, copy_stream=copy_stream)
    # The host waits until every copy `__init__` issued has finished, so a
    # status copy issued with the token copy has read the flag before this
    # write. An event, not a stream wait: the runner stream takes no wait.
    copy_stream.record_event().synchronize()
    failed[1] = True
    out.copy_row_statuses()

    assert out.get_output().failed_req_ids == {"b"}
    assert waits == []


def test_flagged_rows_join_the_failures_the_model_reports_on_the_host():
    model_runner_output = ModelRunnerOutput(req_ids=list(ROW_IDS))
    out = _row_output(
        torch.tensor([False, True, False], device="cuda"), model_runner_output
    )
    # The runner attaches `take_failed_requests()` after building the output.
    model_runner_output.failed_req_ids = {"a"}
    out.copy_row_statuses()

    assert out.get_output().failed_req_ids == {"a", "b"}


def test_flagged_row_with_an_invalid_count_is_reported_as_row_bound_exceeded_only():
    out = _row_output(
        torch.tensor([True, True, False], device="cuda"),
        row_bound_exceeded=torch.tensor([True, False, True], device="cuda"),
    )
    out.copy_row_statuses()

    output = out.get_output()

    assert output.row_bound_exceeded_req_ids == {"a", "c"}
    assert output.failed_req_ids == {"b"}
