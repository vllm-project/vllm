# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import time
from collections.abc import Generator

from vllm.config import CompilationMode, VllmConfig
from vllm.logger import init_logger
from vllm.tracing import startup_timing
from vllm.utils.mem_utils import active_peak_tracker

logger = init_logger(__name__)

# Shared global so backends.py can read the start time for Dynamo timing.
torch_compile_start_time: float = 0.0


@contextlib.contextmanager
def monitor_torch_compile(
    vllm_config: VllmConfig,
    message: str = "%storch.compile took %.2f s in total",
    is_encoder: bool = False,
    tag: str = "",
    announce_start: bool = True,
    discard_peak: bool = True,
) -> Generator[None, None, None]:
    """Context manager that times torch.compile and manages depyf debugging.

    On normal exit: logs the compile time and exits depyf.
    On exception: cleans up depyf without logging (compilation failed).

    `announce_start=False` suppresses the "Starting torch.compile" line;
    used by the AOT-load probe so a failed load attempt doesn't announce a
    compile it didn't perform. Inside a measurement window such as
    `memory_profiling()` the compile peak is excluded; `discard_peak=False`
    keeps it, for blocks that also run a real forward, and flags the active
    tracker if a backend compilation occurred so the caller can re-profile.
    """
    global torch_compile_start_time
    torch_compile_start_time = time.perf_counter()
    # Only a measurement window excludes the compile peak; outside one the
    # allocator peak belongs to someone else and is left alone.
    tracker = active_peak_tracker.get()
    peak_before_compile = 0
    backend_compilations_before = 0
    compilation_counter = None
    if tracker is not None:
        if discard_peak:
            peak_before_compile = tracker.allocated_peak()
        else:
            from vllm.compilation.counter import compilation_counter

            backend_compilations_before = compilation_counter.num_backend_compilations

    compilation_config = vllm_config.compilation_config
    log_prefix = f"[{tag}] " if tag else ""
    if announce_start and compilation_config.mode == CompilationMode.VLLM_COMPILE:
        logger.info("%sStarting torch.compile", log_prefix)
    depyf_cm = None
    path = vllm_config.compile_debug_dump_path()
    if compilation_config.mode == CompilationMode.VLLM_COMPILE and path:
        from vllm.compilation import depyf_compat

        path.mkdir(parents=True, exist_ok=True)
        logger.debug("Dumping depyf output to %s", path)
        depyf_cm = depyf_compat.prepare_debug(path.as_posix())
        depyf_cm.__enter__()

    try:
        with startup_timing.phase(f"{log_prefix}torch.compile"):
            yield
    except Exception:
        raise
    else:
        if tracker is not None:
            if discard_peak:
                tracker.exclude_since(peak_before_compile)
            elif (
                compilation_counter is not None
                and compilation_counter.num_backend_compilations
                != backend_compilations_before
            ):
                tracker.has_unexcluded_compile = True
        total_compile_time = time.perf_counter() - torch_compile_start_time
        if compilation_config.mode == CompilationMode.VLLM_COMPILE:
            if is_encoder:
                compilation_config.encoder_compilation_time += total_compile_time
            else:
                compilation_config.compilation_time += total_compile_time
            logger.info(message, log_prefix, total_compile_time)
    finally:
        if depyf_cm is not None:
            try:
                depyf_cm.__exit__(None, None, None)
            except Exception:
                logger.warning("Exception during depyf cleanup.", exc_info=True)


@contextlib.contextmanager
def monitor_profiling_run(tag: str = "") -> Generator[None, None, None]:
    """Context manager that times the initial profiling run.

    Asserts that no backend compilation occurs during the profiling run
    (all compilation should have completed before this point).
    """
    from vllm.compilation.counter import compilation_counter

    backend_compilations_before = compilation_counter.num_backend_compilations
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    assert (
        compilation_counter.num_backend_compilations == backend_compilations_before
    ), (
        "backend compilation occurred during the initial profiling run; "
        "all compilation should be complete before the profiling run starts."
    )
    log_prefix = f"[{tag}] " if tag else ""
    logger.info(
        "%sInitial profiling/warmup run took %.2f s",
        log_prefix,
        elapsed,
    )
