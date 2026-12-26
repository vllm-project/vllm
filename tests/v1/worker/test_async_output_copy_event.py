# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`AsyncOutput` waits on a blocking copy event, except on Jetson Thor.

On Thor a blocking event is reported complete one step late under async
scheduling, which delays every streamed token by a decode step.
There the event is spin-wait and is polled.
"""

from unittest.mock import Mock

import pytest
import torch

from vllm.v1.worker.gpu import async_utils


class FakeEvent:
    def __init__(self, blocking=False):
        self.blocking = blocking
        self.pending_queries = 3
        self.synchronized = False

    def query(self):
        self.pending_queries -= 1
        return self.pending_queries < 0

    def synchronize(self):
        self.synchronized = True


@pytest.mark.parametrize(
    ("integrated", "capability", "poll"),
    [
        (True, 110, True),  # Jetson Thor
        (True, 121, False),  # DGX Spark: integrated, not affected
        (False, 100, False),
        (False, 90, False),
    ],
)
def test_copy_event_is_polled_only_on_thor(monkeypatch, integrated, capability, poll):
    platform = async_utils.current_platform
    monkeypatch.setattr(
        platform, "is_integrated_gpu", lambda device_id=0: integrated, raising=False
    )
    monkeypatch.setattr(
        platform,
        "is_device_capability_family",
        lambda family, device_id=0: capability // 10 == family // 10,
        raising=False,
    )
    monkeypatch.setattr(torch, "Event", FakeEvent)
    monkeypatch.setattr(async_utils, "_COPY_EVENT_POLL_INTERVAL_S", 0)
    async_utils._poll_copy_events.cache_clear()
    try:
        event, poll_event = async_utils.new_copy_event(torch.device("cuda", 0))
    finally:
        async_utils._poll_copy_events.cache_clear()

    assert poll_event is poll
    assert event.blocking is not poll

    async_utils.wait_for_copy_event(event, poll_event)
    # Polled until the event reports completion, or synchronized: never both.
    assert event.synchronized is not poll
    assert (event.pending_queries < 0) is poll


def test_output_built_without_init_synchronizes_copy_event():
    """Tests build `AsyncOutput` with `object.__new__`; it waits on a
    blocking event unless a constructor chose polling."""
    out = object.__new__(async_utils.AsyncOutput)
    out.copy_event = FakeEvent()
    out.copy_event.synchronize = Mock(side_effect=RuntimeError("bad step"))
    out.take_kv_transfer_results = None

    with pytest.raises(RuntimeError, match="bad step"):
        out.get_output()
    out.copy_event.synchronize.assert_called_once_with()
