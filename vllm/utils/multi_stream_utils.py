# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

import torch


class EventType(Enum):
    Main = 0
    Attention = 1


def _record_stream_on_tensors(obj: Any, stream: torch.cuda.Stream) -> None:
    """Register ``stream`` on all CUDA tensors contained in ``obj``."""
    if isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            if item is not None:
                _record_stream_on_tensors(item, stream)
    elif isinstance(obj, dict):
        for item in obj.values():
            if item is not None:
                _record_stream_on_tensors(item, stream)
    elif is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            item = getattr(obj, field.name)
            if item is not None:
                _record_stream_on_tensors(item, stream)


def _should_record_caller_stream() -> bool:
    return (
        not torch.compiler.is_compiling()
        and not torch.cuda.is_current_stream_capturing()
    )


def maybe_execute_in_parallel(
    fn0: Callable[[], Any],
    fn1: Callable[[], Any],
    event0: torch.cuda.Event,
    event1: torch.cuda.Event,
    aux_stream: torch.cuda.Stream | None = None,
) -> tuple[Any, Any]:
    """Run two functions potentially in parallel on separate CUDA streams.

    When aux_stream is provided, fn0 runs on the current (default) stream and
    fn1 runs on aux_stream, synchronized via CUDA events. When aux_stream is
    None or a breakable CUDA graph capture is active, both functions execute
    sequentially on the current stream.

    This design follows TensorRT-LLM's maybe_execute_in_parallel pattern
    (tensorrt_llm/_torch/modules/multi_stream_utils.py).

    Args:
        fn0: Callable for the default stream.
        fn1: Callable for the auxiliary stream.
        event0: CUDA event recorded before fn0 so aux_stream can wait.
        event1: CUDA event recorded after fn1 so default stream can wait.
        aux_stream: The second CUDA stream for fn1.
            Multi-stream is disabled when aux_stream is None or a breakable
            CUDA graph capture is active.

    Returns:
        Tuple of (fn0_result, fn1_result). In eager multi-stream execution,
        any CUDA tensors returned in ``fn1_result`` (including nested
        ``tuple``, ``list``, ``dict``, and dataclass containers) are
        registered with ``record_stream`` on the calling stream so the
        allocator will not reuse their storage before queued calling-stream
        consumers complete.

    """
    if aux_stream is not None:
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

        if BreakableCUDAGraphCapture.is_active():
            aux_stream = None

    if aux_stream is not None:
        calling_stream = torch.cuda.current_stream()
        event0.record()
        result0 = fn0()
        with torch.cuda.stream(aux_stream):
            event0.wait()
            result1 = fn1()
            event1.record()
        event1.wait()
        if result1 is not None and _should_record_caller_stream():
            _record_stream_on_tensors(result1, calling_stream)
    else:
        result0 = fn0()
        result1 = fn1()
    return (result0, result1)


def run_on_aux_stream(
    fn: Callable[[], Any],
    start_event: torch.cuda.Event,
    done_event: torch.cuda.Event,
    aux_stream: torch.cuda.Stream,
) -> Any:
    """Enqueue fn on aux_stream after the work already on the current stream.

    Unlike maybe_execute_in_parallel, this does not join: the current stream
    keeps running and must call `done_event.wait()` before using the result.
    """
    start_event.record()
    with torch.cuda.stream(aux_stream):
        start_event.wait()
        result = fn()
        done_event.record()
    return result


def execute_in_parallel(
    default_fn: Callable[[], Any],
    aux_fns: list[Callable[[], Any] | None],
    start_event: torch.cuda.Event,
    done_events: list[torch.cuda.Event],
    aux_streams: list[torch.cuda.Stream] | None = None,
    enable: bool = False,
    default_first: bool = False,
) -> tuple[Any, list[Any]]:
    """Run default_fn on the current stream and aux_fns concurrently on
    aux_streams.

    Generalizes maybe_execute_in_parallel to N aux callables. Slots where
    aux_fns[i] is None are skipped (no stream switch, no event record); their
    corresponding entry in the returned aux_results list is None.

    start_event fans out from the current stream to every launched aux stream;
    done_events[i] is recorded after aux_fns[i] so the current stream joins
    before returning. Falls back to sequential execution on the current stream
    when aux_streams is None or enable is False; in that case default_fn runs
    first, then aux_fns in order.

    Args:
        default_fn: Callable for the default (current) stream.
        aux_fns: Per-aux callables; entries may be None to skip.
        start_event: CUDA event recorded on the current stream before
            default_fn so each launched aux stream can wait on it.
        done_events: One CUDA event per aux slot, recorded after the
            corresponding aux_fn. Length must match aux_fns.
        aux_streams: Per-aux CUDA streams. Length must match aux_fns.
            Multi-stream is disabled when None.
        enable: Opt-in switch for the multi-stream path. Defaults to False,
            so callers that pass aux_streams must also pass enable=True
            (typically gated by an env var) to actually overlap. When False,
            execution falls back to sequential on the current stream.
        default_first: When True, enqueue the default chain before the aux
            chains. The default chain is typically the longest, so it starts
            first; the aux streams still only wait on start_event, so they
            overlap the default chain. Defaults to False.

    Returns:
        Tuple of (default_result, aux_results) where aux_results[i] is the
        result of aux_fns[i] (or None when skipped). In eager multi-stream
        execution, CUDA tensors returned in ``aux_results`` (including nested
        ``tuple``, ``list``, ``dict``, and dataclass containers) are
        registered with ``record_stream`` on the calling stream.

    """
    aux_results: list[Any]
    if aux_streams is None or not enable:
        default_result = default_fn()
        aux_results = [fn() if fn is not None else None for fn in aux_fns]
        return default_result, aux_results

    assert len(aux_fns) == len(aux_streams) == len(done_events), (
        "aux_fns, aux_streams, and done_events must be the same length"
    )

    calling_stream = torch.cuda.current_stream()
    aux_results = [None] * len(aux_fns)
    pending: list[torch.cuda.Event] = []

    start_event.record()
    if default_first:
        default_result = default_fn()
    for i, fn in enumerate(aux_fns):
        if fn is None:
            continue
        with torch.cuda.stream(aux_streams[i]):
            start_event.wait()
            aux_results[i] = fn()
            done_events[i].record()
        pending.append(done_events[i])
    if not default_first:
        default_result = default_fn()

    for ev in pending:
        ev.wait()

    if _should_record_caller_stream():
        _record_stream_on_tensors(aux_results, calling_stream)

    return default_result, aux_results
