# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_DEVICE_EVENTS=1``: no system-scope fence on the two C1 critical-path
events that only GPU queues of the same device wait on.

* K31_CTX_EARLY's external event node right after READY in the target graph:
  the prep stream's DSpark context work waits on it.
* AsyncOutput's release before the DSpark stack: the output-copy stream and
  the next step's prep stream wait on it.

A HIP event record is a marker on the main queue. By default the marker ends
with a system-scope fence before its signal (for host-side inspection: query,
synchronize, elapsed time). Every waiter here is a queue on the same device,
and each producer kernel already ends with its own device-scope release, so
the markers are recorded with ``hipEventDisableSystemFence``. On MI355X the
main-queue gap drops from 7.8 to 6.2 us eager and from 8.5 to 6.9 us as an
in-graph external node; the waiter starts 1.6 us earlier
(``hipEventReleaseToDevice`` costs the same as the default). No host
operation is ever applied to these events: ``record`` and ``wait`` are the
only operations, which ``torch.cuda.Stream.wait_event`` reaches through
``event.wait``. Default off.
"""

import ctypes as C
import functools
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DISABLE_TIMING = 0x2
_DISABLE_SYSTEM_FENCE = 0x20000000
_RECORD_EXTERNAL = 0x1


def enabled() -> bool:
    return os.getenv("K31_DEVICE_EVENTS", "0") == "1"


@functools.cache
def _hip():
    from vllm.utils.system_utils import find_loaded_libraries

    # Use only the runtime that is already loaded by this worker.
    (path,) = find_loaded_libraries("libamdhip64")
    hip = C.CDLL(path, mode=os.RTLD_NOLOAD)
    hip.hipEventCreateWithFlags.argtypes = [C.POINTER(C.c_void_p), C.c_uint]
    hip.hipEventRecordWithFlags.argtypes = [C.c_void_p, C.c_void_p, C.c_uint]
    hip.hipStreamWaitEvent.argtypes = [C.c_void_p, C.c_void_p, C.c_uint]
    hip.hipEventDestroy.argtypes = [C.c_void_p]
    for f in (
        hip.hipEventCreateWithFlags,
        hip.hipEventRecordWithFlags,
        hip.hipStreamWaitEvent,
        hip.hipEventDestroy,
    ):
        f.restype = C.c_int
    return hip


def _check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"K31_DEVICE_EVENTS {what} failed with HIP status {status}")


class DeviceEvent:
    """``torch.cuda.Event`` for record and same-device stream waits only,
    without the system-scope fence. Recorded while capturing it becomes an
    external event node, as ``torch.cuda.Event(external=True)``."""

    def __init__(self):
        hip = _hip()
        ev = C.c_void_p()
        _check(
            hip.hipEventCreateWithFlags(
                C.byref(ev), _DISABLE_TIMING | _DISABLE_SYSTEM_FENCE
            ),
            "event create",
        )
        self._ev = ev
        self._destroy = hip.hipEventDestroy

    def record(self, stream=None) -> None:
        stream = torch.cuda.current_stream() if stream is None else stream
        flags = _RECORD_EXTERNAL if torch.cuda.is_current_stream_capturing() else 0
        _check(
            _hip().hipEventRecordWithFlags(
                self._ev, C.c_void_p(stream.cuda_stream), flags
            ),
            "event record",
        )

    def wait(self, stream=None) -> None:
        stream = torch.cuda.current_stream() if stream is None else stream
        _check(
            _hip().hipStreamWaitEvent(C.c_void_p(stream.cuda_stream), self._ev, 0),
            "stream wait",
        )

    def __del__(self):
        ev = getattr(self, "_ev", None)
        if ev is not None and ev.value:
            self._destroy(ev)
            ev.value = None


def _wrap_on_draft_prepared(stock):
    @functools.wraps(stock)
    def on_draft_prepared(self) -> None:
        # The stock body with a release event without the system fence.
        if self._deferred_streams is None or not enabled():
            return stock(self)
        main, copy = self._deferred_streams
        rejected = self.sampler_output.num_rejected
        # K31_RELEASE_EPOCH: (relay, ticket generation, prep stream) from the
        # relay variant of this step's post_verify. Single use.
        relay = getattr(rejected, "_sd_release_relay", None)
        if relay is not None:
            del rejected._sd_release_relay
        if torch.cuda.current_stream() != main:
            return stock(self)
        event = DeviceEvent()
        if relay is not None and relay[2] != main and relay[2].device == main.device:
            # The prep stream already holds this step's DSpark context work
            # (post_verify waited for its ticket) and nothing of the next
            # step. The relay returns once the next main operation, the
            # DSpark stack, has started: post_verify is then complete.
            relay[0].launch(relay[1], relay[2])
            event.record(relay[2])
            logger.info_once("K31_RELEASE_EPOCH released C1 output on the prep stream")
        else:
            event.record(main)
        self._copy(main, copy, False, event)
        self._deferred_streams = None
        rejected._draft_output_recorded = event  # type: ignore[attr-defined]
        logger.info_once(
            "K31_DEVICE_EVENTS recorded the C1 release without a system fence"
        )

    return on_draft_prepared


def install() -> None:
    if not enabled():
        return
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    from . import wrap

    wrap(AsyncOutput, "on_draft_prepared", _wrap_on_draft_prepared)
