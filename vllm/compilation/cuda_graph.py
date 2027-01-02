# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import logging
import weakref
from collections import Counter, defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import cache
from typing import Any, ClassVar
from unittest.mock import patch

import torch

from vllm.compilation.counter import compilation_counter
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CompilationConfig, CUDAGraphMode, VllmConfig
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
)
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform
from vllm.utils.torch_utils import weak_ref_tensors

logger = init_logger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class CUDAGraphStat:
    num_unpadded_tokens: int
    num_padded_tokens: int
    num_paddings: int
    runtime_mode: str
    # No prefill rows, apart from one-token prefills that run as decodes.
    is_decode: bool

    @property
    def batch(self) -> str:
        return "decode" if self.is_decode else "prefill"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = [headers, ["-" * w for w in widths], *rows]
    return "\n".join(
        "| " + " | ".join(c.ljust(w) for c, w in zip(line, widths)) + " |"
        for line in lines
    )


class CUDAGraphLogging:
    """Summarize each logging interval's steps by CUDA graph mode and batch kind
    (decode or prefill): step share, token counts and graph padding. The table
    per padded size is logged at DEBUG level."""

    SUMMARY_HEADERS = [
        "Mode",
        "Batch",
        "Steps",
        "Share",
        "Avg tokens",
        "Max tokens",
        "Padding",
    ]
    SHAPE_HEADERS = [
        "Unpadded Tokens",
        "Padded Tokens",
        "Num Paddings",
        "Mode",
        "Batch",
        "Count",
    ]

    def __init__(self, compilation_config: CompilationConfig) -> None:
        mode = compilation_config.cudagraph_mode
        mixed_mode, decode_mode = mode.mixed_mode(), mode.decode_mode()
        max_prefill_tokens = compilation_config.max_prefill_cudagraph_capture_tokens
        max_decode_requests = compilation_config.max_decode_cudagraph_capture_requests
        self.max_prefill_tokens = 0
        limits = [mode.name]
        # Shared routines use token-keyed graphs for both batch kinds.
        separate = mode.separate_routine()
        if mixed_mode != CUDAGraphMode.NONE and max_prefill_tokens:
            self.max_prefill_tokens = max_prefill_tokens
            kind = "prefill graphs" if separate else "graphs for decode and prefill"
            limits.append(f"{mixed_mode.name} {kind} up to {max_prefill_tokens} tokens")
        if separate and decode_mode == CUDAGraphMode.FULL and max_decode_requests:
            budget = compilation_config.max_decode_cudagraph_capture_tokens
            limits.append(
                f"FULL decode graphs up to {max_decode_requests} requests"
                + (f" within {budget} tokens" if budget else "")
            )
        self.limits = ", ".join(limits)
        self.reset()

    def reset(self) -> None:
        self.stats: list[CUDAGraphStat] = []

    def observe(self, cudagraph_stat: CUDAGraphStat) -> None:
        self.stats.append(cudagraph_stat)

    def summary(self) -> str:
        groups: dict[tuple[str, str], list[CUDAGraphStat]] = defaultdict(list)
        for stat in self.stats:
            groups[(stat.runtime_mode, stat.batch)].append(stat)
        num_steps = len(self.stats)
        rows = []
        for mode in ("FULL", "PIECEWISE", "NONE"):
            for batch in ("decode", "prefill"):
                if not (group := groups.get((mode, batch))):
                    continue
                tokens = sum(s.num_unpadded_tokens for s in group)
                padded = sum(s.num_padded_tokens for s in group)
                rows.append(
                    [
                        mode,
                        batch,
                        str(len(group)),
                        f"{len(group) / num_steps:.1%}",
                        f"{tokens / len(group):.0f}",
                        str(max(s.num_unpadded_tokens for s in group)),
                        f"{1 - tokens / padded:.1%}",
                    ]
                )
        eager = [s for s in self.stats if s.runtime_mode == "NONE"]
        text = (
            f"CUDA graphs: {num_steps} steps, {len(eager) / num_steps:.1%} eager "
            f"(configured {self.limits}):\n"
            + _markdown_table(self.SUMMARY_HEADERS, rows)
        )
        over = sum(s.num_unpadded_tokens > self.max_prefill_tokens for s in eager)
        if over and self.max_prefill_tokens:
            text += (
                f"\n{over} of {len(eager)} eager steps had more tokens than "
                f"max_prefill_cudagraph_capture_tokens={self.max_prefill_tokens}."
            )
        return text

    def shape_table(self) -> str:
        counts = Counter(self.stats).most_common()
        return "CUDA graph steps per padded size:\n" + _markdown_table(
            self.SHAPE_HEADERS,
            [
                [
                    str(s.num_unpadded_tokens),
                    str(s.num_padded_tokens),
                    str(s.num_paddings),
                    s.runtime_mode,
                    s.batch,
                    str(count),
                ]
                for s, count in counts
            ],
        )

    def log(self, log_fn: Callable[..., Any] = logger.info) -> None:
        if not self.stats:
            return
        log_fn(self.summary())
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(self.shape_table())
        self.reset()


@dataclasses.dataclass(slots=True)
class CUDAGraphEntry:
    batch_descriptor: BatchDescriptor
    cudagraph: torch.cuda.CUDAGraph | None = None
    output: Any | None = None

    # for cudagraph debugging, track the input addresses
    # during capture, and check if they are the same during replay
    input_addresses: list[int] | None = None


@dataclasses.dataclass(slots=True)
class CUDAGraphOptions:
    debug_log_enable: bool = True
    gc_disable: bool = False
    weak_ref_output: bool = True


@cache
def _standalone_capture_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


def capture_graph(
    graph: torch.cuda.CUDAGraph,
    pool: tuple[int, int] | None,
    device: torch.device | None = None,
) -> torch.cuda.graph:
    """Keep the caller's stream unless CUDA requires a non-default stream."""
    stream = torch.cuda.current_stream(device)
    # PyTorch's implicit capture stream can belong to another device.
    if stream.device.type == "cuda" and stream == torch.cuda.default_stream(device):
        stream = _standalone_capture_stream(stream.device)
    return torch.cuda.graph(graph, pool=pool, stream=stream)


class CUDAGraphWrapper:
    """Wraps a runnable to add CUDA graph capturing and replaying ability. And
    provide attribute access to the underlying `runnable` via `__getattr__`.

    The workflow of this wrapper in the cudagraph dispatching is as follows:
    1. At initialization, a runtime mode is assigned to the wrapper (FULL or
    PIECEWISE).
    2. At runtime, the wrapper receives a runtime_mode and a
    batch_descriptor(key) from the forward context and blindly trust them
    for cudagraph dispatching.
    3. If runtime_mode is NONE or runtime_mode does not match the mode of the
    wrapper, just call the runnable directly.
    4. Otherwise, i.e., the runtime_mode matches the mode of the wrapper,
    the wrapper will perform cudagraph capture(if key does not exist, create
    a new entry and cache it) or replay (if key exists in the cache).

    Note: CUDAGraphWrapper does not store persistent buffers or copy any
    runtime inputs into that buffers for replay. We assume implementing them
    is done outside of the wrapper. That is because we do not make any
    assumption on the dynamic shape (batch size) of the runtime inputs, as a
    trade-off for staying orthogonal to compilation logic. Nevertheless,
    tracing and checking the input addresses to be consistent during replay is
    guaranteed when vLLM debug logging is enabled.
    """

    _all_instances: ClassVar[weakref.WeakSet["CUDAGraphWrapper"]] = weakref.WeakSet()

    @classmethod
    def clear_all_graphs(cls) -> None:
        """Clear captured graphs from all CUDAGraphWrapper instances."""
        for instance in list(cls._all_instances):
            instance.clear_graphs()

    def __init__(
        self,
        runnable: Callable[..., Any],
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode,
        cudagraph_options: CUDAGraphOptions | None = None,
    ) -> None:
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.compilation_config = vllm_config.compilation_config

        self.is_debugging_mode = logger.isEnabledFor(logging.DEBUG)
        self._runnable_str = str(runnable) if self.is_debugging_mode else None

        # assert runtime_mode is not NONE(no cudagraph), otherwise, we don't
        # need to initialize a CUDAGraphWrapper.
        assert self.runtime_mode != CUDAGraphMode.NONE

        if cudagraph_options is None:
            cudagraph_options = CUDAGraphOptions()
        self.cudagraph_options = cudagraph_options
        # the entries for different batch descriptors that we need to capture
        # cudagraphs for.
        self.concrete_cudagraph_entries: dict[BatchDescriptor, CUDAGraphEntry] = {}

        CUDAGraphWrapper._all_instances.add(self)

    def __getattr__(self, key: str) -> Any:
        # allow accessing the attributes of the runnable.
        if hasattr(self.runnable, key):
            return getattr(self.runnable, key)
        if self.is_debugging_mode:
            raise AttributeError(
                f"Attribute {key} not exists in the runnable of "
                f"cudagraph wrapper: {self._runnable_str}"
            )
        raise AttributeError

    def unwrap(self) -> Callable[..., Any]:
        # in case we need to access the original runnable.
        runnable = self.runnable
        # Recurse through nested wrappers.
        return runnable.unwrap() if hasattr(runnable, "unwrap") else runnable

    def clear_graphs(self) -> None:
        self.concrete_cudagraph_entries.clear()

    def __call__(self, *args: Any, **kwargs: Any) -> Any | None:
        if not is_forward_context_available():
            # No forward context means we are outside the normal
            # inference path (e.g. a vision encoder forward pass).
            # Just run the underlying function without cudagraphs.
            return self.runnable(*args, **kwargs)

        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            # CUDAGraphMode.NONE could mean the profile run, a warmup run, or
            # running without cudagraphs.
            # We do not trigger capture/replay if the runtime mode is not
            # matches. This enables properly dispatching to the correct
            # CUDAGraphWrapper when nesting multiple instances with different
            # runtime modes.
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        if batch_descriptor not in self.concrete_cudagraph_entries:
            # create a new entry for this batch descriptor
            self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
                batch_descriptor=batch_descriptor
            )

        entry = self.concrete_cudagraph_entries[batch_descriptor]

        if entry.cudagraph is None:
            if self.cudagraph_options.debug_log_enable:
                # Since we capture cudagraph for many different shapes and
                # capturing is fast, we don't need to log it for every
                # shape. E.g. we only log it for the first subgraph in
                # piecewise mode.
                logger.debug(
                    "Capturing a cudagraph on (%s,%s)",
                    self.runtime_mode.name,
                    entry.batch_descriptor,
                )
            input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            entry.input_addresses = input_addresses
            cudagraph = torch.cuda.CUDAGraph()

            with ExitStack() as stack:
                if self.cudagraph_options.gc_disable:
                    # during every model forward for piecewise cudagraph
                    # mode, we will capture many pieces of cudagraphs
                    # (roughly one per layer). running gc again and again
                    # across layers will make the cudagraph capture very slow.
                    # therefore, we only run gc for the first graph,
                    # and disable gc for the rest of the graphs.
                    stack.enter_context(
                        patch("gc.collect", lambda *args, **kwargs: None)
                    )
                    stack.enter_context(
                        patch(
                            "torch.accelerator.empty_cache",
                            lambda *args, **kwargs: None,
                        )
                    )
                    # torch.{cuda,xpu}.graph.__enter__() calls the backend's
                    # empty_cache() directly rather than torch.accelerator.
                    device_type = current_platform.device_type
                    device_module = getattr(torch, device_type, None)
                    if device_module is not None and hasattr(
                        device_module, "empty_cache"
                    ):
                        stack.enter_context(
                            patch(
                                f"torch.{device_type}.empty_cache",
                                lambda *args, **kwargs: None,
                            )
                        )

                # A wrapper can outlive the pool used for its last capture.
                graph_pool = stack.enter_context(
                    capture_pool(
                        current_platform.get_global_graph_pool(), self.vllm_config
                    )
                )

                # Sync offloader's copy stream before capture.
                # Ensure any pre-capture prefetches from offloader are complete.
                get_offloader().sync_prev_onload()

                with capture_graph(cudagraph, graph_pool):
                    # `output` is managed by pytorch's cudagraph pool
                    output = self.runnable(*args, **kwargs)
                    # Join offloader's copy stream after forward to avoid
                    # unjoined stream error. The last layer's start_prefetch
                    # forks copy_stream, but wait_prefetch only happens in
                    # the next forward pass.
                    get_offloader().join_after_forward()
                    if self.cudagraph_options.weak_ref_output:
                        # by converting it to weak ref,
                        # the original `output` will immediately be released
                        # to save memory. It is only safe to do this for
                        # the last graph in piecewise cuadgraph mode, because
                        # the output of the last graph will not be used by
                        # any other cuda graph.
                        output = weak_ref_tensors(output)

            # here we always use weak ref for the output
            # to save memory
            entry.output = weak_ref_tensors(output)
            entry.cudagraph = cudagraph

            compilation_counter.num_cudagraph_captured += 1

            # important: we need to return the output, rather than
            # the weak ref of the output, so that pytorch can correctly
            # manage the memory during cuda graph capture
            return output

        if self.is_debugging_mode:
            # check if the input addresses are the same
            new_input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            assert new_input_addresses == entry.input_addresses, (
                f"Input addresses for cudagraphs are different "
                f"during replay. Expected {entry.input_addresses}, "
                f"got {new_input_addresses}"
            )

        # Sync offloader before replay - ensures any external dependencies
        # from pre-capture prefetches are satisfied.
        get_offloader().sync_prev_onload()
        entry.cudagraph.replay()
        return entry.output
