# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Breakable CUDA graph capture/replay.

This is an alternative to `CUDAGraphWrapper` that replaces vLLM's
torch.compile-based FX graph splitting with runtime stream-capture
breaks.

The idea (inspired by sgl-project/sglang#19102): instead of pre-splitting
the model into many pieces at attention boundaries, a
single capture context drives the whole forward and intercepts
attention / kv-cache custom ops at the dispatcher to end the current
stream capture, run the op eagerly, and resume capture.

The captured artifact is a list of zero-arg callables -- the bound
`CUDAGraph.replay` for graph segments, or an `EagerStep` for eager
segments -- replayed in order at inference time.

Eager segments must operate on the same static buffers used during
capture so subsequent graph segments read the same memory addresses.
"""

from __future__ import annotations

import dataclasses
import functools
import gc
import logging
import threading
import weakref
from collections.abc import Callable, Hashable
from typing import Any, ClassVar, TypeVar

import torch

import vllm.envs as envs
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform
from vllm.utils.torch_utils import weak_ref_tensor, weak_ref_tensors

logger = init_logger(__name__)


def is_breakable_cudagraph_enabled(
    compilation_config: CompilationConfig | None = None,
) -> bool:
    if (
        compilation_config is not None
        and compilation_config.use_breakable_cudagraph is not None
    ):
        return compilation_config.use_breakable_cudagraph
    # Unresolved config (e.g. a standalone CompilationConfig built outside
    # VllmConfig): fall back to the environment variable.
    return bool(envs.VLLM_USE_BREAKABLE_CUDAGRAPH)


F = TypeVar("F", bound=Callable[..., Any])


def _weak_ref_capture_arg(arg: Any) -> Any:
    if isinstance(arg, QuantizedActivation):
        return arg.weak_ref()
    return weak_ref_tensor(arg)


@dataclasses.dataclass(frozen=True, slots=True)
class EagerStep:
    """An eager segment of a breakable capture: `fn(*args, **kwargs)`, kept
    as values so a CUDA graph persistence backend can archive and rebuild it."""

    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def __call__(self) -> Any:
        return self.fn(*self.args, **self.kwargs)


def eager_break_during_capture(fn: F) -> F:
    """Decorator that turns a custom-op Python kernel into a "break point"
    for the breakable cudagraph capture.

    When the decorated function is invoked outside of a
    `BreakableCUDAGraphCapture` context, it executes normally.

    When invoked inside a capture context, it ends the current cudagraph
    segment, runs the function eagerly on the capture stream, records the
    callable for replay, and starts a fresh segment.

    **In-place output buffer required.** Decorated ops must write into a
    caller-provided output tensor; a fresh tensor returned by `fn` would
    change address each replay and break downstream graph segments.

    **Decorator order matters.** Apply as the *outermost* decorator if
    there are other decorators that introduce host-side side effects
    around the call -- the canonical example is
    `@maybe_transfer_kv_layer` for PD-disaggregation, whose
    `wait_for_layer_load` and `save_kv_layer` calls must run in the
    eager segment, not inside the captured cudagraph. Putting
    `@eager_break_during_capture` *inside* such a decorator would
    record those side effects into the graph and hang on replay.

    The correct order is::

        @eager_break_during_capture   # outermost
        @maybe_transfer_kv_layer
        def unified_attention_with_output(...):
            ...
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        capture = BreakableCUDAGraphCapture.current()
        if capture is None:
            return fn(*args, **kwargs)
        if not capture._capturing:
            return fn(*args, **kwargs)
        if is_forward_context_available():
            mode = get_forward_context().cudagraph_runtime_mode
            if mode == CUDAGraphMode.FULL:
                return fn(*args, **kwargs)

        # Weak-ref args: strong refs in the replay lambda pin cudagraph-pool
        # slots across batch descriptors. cudagraph owns the slot, so the
        # weak_ref is safe to deref on replay.
        weak_args = tuple(_weak_ref_capture_arg(a) for a in args)
        weak_kwargs = {k: _weak_ref_capture_arg(v) for k, v in kwargs.items()}
        return capture.add_eager(EagerStep(fn, weak_args, weak_kwargs))

    return wrapper  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Capture context
# ---------------------------------------------------------------------------


class BreakableCUDAGraphCapture:
    """Stream-capture context that supports eager breaks via `add_eager`.

    Usage::

        cap = BreakableCUDAGraphCapture(pool=...)
        with cap:
            output = model(*static_inputs)
        # Later, after copying new inputs into the static buffers:
        cap.replay()
        # Output tensors live at the same addresses as during capture.

    Thread-local: only one capture may be active per thread.
    """

    _tls = threading.local()

    @classmethod
    def current(cls) -> BreakableCUDAGraphCapture | None:
        return getattr(cls._tls, "active", None)

    @classmethod
    def is_active(cls) -> bool:
        return cls.current() is not None

    @classmethod
    def from_segments(
        cls, segments: list[Callable[[], Any]]
    ) -> BreakableCUDAGraphCapture:
        """A finished capture made of `segments` (graph replays and
        `EagerStep`s, in replay order), e.g. restored by a persistence
        backend."""
        capture = cls()
        capture.segments = list(segments)
        capture._num_eager_breaks = sum(isinstance(s, EagerStep) for s in segments)
        capture._num_graphs = len(segments) - capture._num_eager_breaks
        return capture

    def __init__(
        self,
        pool: Any | None = None,
        graph_factory: Callable[[], torch.cuda.CUDAGraph] | None = None,
        eager_collectives: bool = False,
    ) -> None:
        self.pool = pool
        # Builds each segment's graph (a CUDA graph persistence backend
        # supplies its own); `eager_collectives` asks NCCL collectives to run
        # as eager steps instead of being captured.
        self.graph_factory = graph_factory or torch.cuda.CUDAGraph
        self.eager_collectives = eager_collectives
        self.segments: list[Callable[[], Any]] = []
        self._num_graphs: int = 0
        self._num_eager_breaks: int = 0
        self._current_graph: torch.cuda.CUDAGraph | None = None
        self._capturing: bool = False

    # --- context manager protocol ----------------------------------------

    def __enter__(self) -> BreakableCUDAGraphCapture:
        if getattr(BreakableCUDAGraphCapture._tls, "active", None) is not None:
            raise RuntimeError("Nested BreakableCUDAGraphCapture is not supported.")
        BreakableCUDAGraphCapture._tls.active = self
        if self.eager_collectives:
            from vllm.distributed.device_communicators import pynccl

            pynccl.eager_collectives_capture.active = self
        self._begin_segment()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._end_segment()
        finally:
            BreakableCUDAGraphCapture._tls.active = None
            if self.eager_collectives:
                from vllm.distributed.device_communicators import pynccl

                pynccl.eager_collectives_capture.active = None

    # --- segment management ----------------------------------------------

    def _begin_segment(self) -> None:
        assert not self._capturing
        g = self.graph_factory()
        if self.pool is not None:
            g.capture_begin(pool=self.pool)
        else:
            g.capture_begin()
        self._current_graph = g
        self._capturing = True

    def _end_segment(self) -> None:
        if not self._capturing:
            return
        assert self._current_graph is not None
        self._current_graph.capture_end()
        self.segments.append(self._current_graph.replay)
        self._num_graphs += 1
        self._current_graph = None
        self._capturing = False

    def add_eager(self, fn: Callable[[], Any]) -> Any:
        """End the current capture segment, run `fn` eagerly on the
        capture stream, record `fn` for replay, and start a new segment.

        Returns whatever `fn` returned during this (capture-time) call.
        Replay does not return values; callers should propagate any
        downstream dependencies via static output buffers.
        """
        self._end_segment()
        result = fn()
        self.segments.append(fn)
        self._num_eager_breaks += 1
        self._begin_segment()
        return result

    # --- replay ----------------------------------------------------------

    def replay(self) -> None:
        for r in self.segments:
            r()

    # --- introspection ---------------------------------------------------

    @property
    def num_graphs(self) -> int:
        return self._num_graphs

    @property
    def num_eager_breaks(self) -> int:
        return self._num_eager_breaks

    def __repr__(self) -> str:
        return (
            f"BreakableCUDAGraphCapture(graphs={self.num_graphs}, "
            f"eager_breaks={self.num_eager_breaks})"
        )


# ---------------------------------------------------------------------------
# Wrapper that mirrors CUDAGraphWrapper's interface
# ---------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class _BreakableEntry:
    batch_descriptor: BatchDescriptor
    capture: BreakableCUDAGraphCapture | None = None
    output: Any = None
    input_addresses: list[int] | None = None


class BreakableCUDAGraphWrapper:
    """Drop-in replacement for `CUDAGraphWrapper` that uses
    `BreakableCUDAGraphCapture` instead of a single monolithic
    `torch.cuda.graph()` capture.

    Same dispatch contract as `CUDAGraphWrapper`:
        * If no `forward_context` is available, run the underlying
          callable eagerly.
        * If runtime mode mismatch / NONE, run eagerly.
        * Otherwise, lazily capture per `batch_descriptor` and replay
          on subsequent invocations with the same descriptor.

    When `runtime_mode` is given, only that mode is captured/replayed;
    other non-NONE modes fall through, so the wrapper can be nested under
    a `CUDAGraphWrapper` for another mode.
    """

    _all_instances: ClassVar[weakref.WeakSet[BreakableCUDAGraphWrapper]] = (
        weakref.WeakSet()
    )

    @classmethod
    def clear_all_graphs(cls) -> None:
        for instance in list(cls._all_instances):
            instance.clear_graphs()

    def __init__(
        self,
        runnable: Callable[..., Any],
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode | None = None,
        key_fn: Callable[..., Hashable] | None = None,
    ) -> None:
        # runtime_mode=None matches any non-NONE dispatch mode; entries
        # are keyed by BatchDescriptor, which already encodes batch
        # shape / uniformity.
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.key_fn = key_fn
        self.compilation_config = vllm_config.compilation_config
        self.graph_pool = current_platform.get_global_graph_pool()
        self.is_debugging_mode = logger.isEnabledFor(logging.DEBUG)

        self.entries: dict[Hashable, _BreakableEntry] = {}
        BreakableCUDAGraphWrapper._all_instances.add(self)

        logger.info_once("Breakable CUDA graph enabled")

    # --- vllm-style attribute forwarding ---------------------------------

    def __getattr__(self, key: str) -> Any:
        runnable = self.__dict__.get("runnable")
        if runnable is not None and hasattr(runnable, key):
            return getattr(runnable, key)
        raise AttributeError(key)

    def unwrap(self) -> Callable[..., Any]:
        # Recurse through nested wrappers to reach the original runnable.
        runnable = self.runnable
        return runnable.unwrap() if hasattr(runnable, "unwrap") else runnable

    @property
    def cudagraph_wrapper(self) -> BreakableCUDAGraphWrapper:
        return self

    def clear_graphs(self) -> None:
        self.entries.clear()

    # --- dispatch --------------------------------------------------------

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not is_forward_context_available():
            return self.runnable(*args, **kwargs)

        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        # By default (runtime_mode=None) match any non-NONE mode; a set
        # runtime_mode restricts capture so other modes can be handled by
        # an outer wrapper (e.g. CUDAGraphWrapper for FULL).
        if cudagraph_runtime_mode == CUDAGraphMode.NONE or (
            self.runtime_mode is not None
            and cudagraph_runtime_mode != self.runtime_mode
        ):
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        # Python control flow (e.g. MTP module selection) must not share graphs.
        key: Hashable = batch_descriptor
        if self.key_fn is not None:
            key = (batch_descriptor, self.key_fn(*args, **kwargs))
        entry = self.entries.get(key)
        if entry is None:
            entry = _BreakableEntry(batch_descriptor=batch_descriptor)
            self.entries[key] = entry

        if entry.capture is None:
            return self._capture(entry, args, kwargs)
        return self._replay(entry, args, kwargs)

    # --- capture / replay paths -----------------------------------------

    @staticmethod
    def _collect_tensor_addresses(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> list[int]:
        """Flatten tensor data_ptrs from positional and keyword args in a
        stable order (positionals first, then kwargs in insertion order).

        Used for the DEBUG-mode address-stability check; covers both call
        styles since vLLM models are typically invoked with kwargs.
        """
        addrs = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]
        addrs.extend(
            v.data_ptr() for v in kwargs.values() if isinstance(v, torch.Tensor)
        )
        return addrs

    def _capture(
        self,
        entry: _BreakableEntry,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        from vllm.v1.worker.gpu.cudagraph_persistence import (
            get_cuda_graph_persistence,
        )

        entry.input_addresses = self._collect_tensor_addresses(args, kwargs)
        # A CUDA graph persistence backend (--cuda-graph-persistence) runs the
        # capture below with its own segment graphs (SAVE), or returns a
        # restored capture without running it (LOAD). Entries split by
        # `key_fn` are not keyed by their descriptor alone: captured natively.
        result = None
        if self.key_fn is None:
            result = get_cuda_graph_persistence().capture_one_breakable(
                entry.batch_descriptor,
                functools.partial(self._run_capture, entry, args, kwargs),
                pool=self.graph_pool,
                model=self.unwrap(),
                input_addresses=entry.input_addresses,
            )
        if result is None:
            result = self._run_capture(entry, args, kwargs)
        entry.capture, output = result
        entry.output = weak_ref_tensors(output)
        return output

    def _run_capture(
        self,
        entry: _BreakableEntry,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        graph_factory: Callable[[], torch.cuda.CUDAGraph] | None = None,
        eager_collectives: bool = False,
    ) -> tuple[BreakableCUDAGraphCapture, Any]:
        # Match torch.cuda.graph()'s pre-capture cleanup, which we bypass.
        # Skip it when gc is disabled: bulk capture runs under
        # freeze_gc_for_cudagraph_capture, which already did this cleanup,
        # and repeating it per descriptor dominates capture time.
        if gc.isenabled():
            gc.collect()
            torch.accelerator.empty_cache()
        # Sync the offloader's copy stream before capture so any in-flight
        # pre-capture prefetches are complete and don't leak into the graph.
        get_offloader().sync_prev_onload()

        with (
            capture_pool(self.graph_pool, self.vllm_config) as pool,
            BreakableCUDAGraphCapture(
                pool=pool,
                graph_factory=graph_factory,
                eager_collectives=eager_collectives,
            ) as capture,
        ):
            output = self.runnable(*args, **kwargs)
            # Join the offloader's copy stream while we still hold the last
            # segment open, so the join is captured into the graph (otherwise
            # we get an "unjoined stream" error on subsequent forwards).
            get_offloader().join_after_forward()
            # Convert output to a weak ref *inside* the capture context so the
            # strong ref is dropped before the last segment closes, letting
            # the cudagraph pool reclaim/reuse that memory immediately for
            # the next batch descriptor's capture.
            output = weak_ref_tensors(output)

        logger.debug(
            "Captured breakable cudagraph for %s: %r",
            entry.batch_descriptor,
            capture,
        )
        # Return the (already-weak) output from the captured run so the
        # caller of model(...) gets a tensor pointing at the cudagraph pool's memory
        return capture, output

    def _replay(
        self,
        entry: _BreakableEntry,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if self.is_debugging_mode and entry.input_addresses is not None:
            new_addresses = self._collect_tensor_addresses(args, kwargs)
            assert new_addresses == entry.input_addresses, (
                "Input tensor addresses changed between capture and replay "
                f"for {entry.batch_descriptor}. Expected "
                f"{entry.input_addresses}, got {new_addresses}."
            )
        # Sync the offloader's copy stream before replay so any external
        # dependencies from pre-capture prefetches are satisfied.
        get_offloader().sync_prev_onload()
        assert entry.capture is not None
        entry.capture.replay()
        return entry.output
