# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile the TP leader's selected FP8 shapes while loading weights."""

import json
import os
import signal
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.file_utils import atomic_writer
from vllm.utils.torch_utils import available_cpu_count

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def precompile_threads(requested: int, available: int, tp_size: int) -> int:
    """Reserve one CPU per loader."""
    threads = min(requested, available - tp_size)
    return threads if threads >= 2 else 0


def precompile_hint(root: Path, plan: str) -> str | None:
    """A scheduling hint only. Normal warmup validates each cache lookup."""
    with suppress(FileNotFoundError):
        return f"{(root / 'cache').stat().st_mtime_ns} {plan}"
    return None


def needs_precompile(root: Path, plan: str) -> bool:
    with suppress(FileNotFoundError, UnicodeDecodeError):
        return (root / ".vllm_precompile").read_text() != precompile_hint(root, plan)
    return True


def _linear_shapes(model: torch.nn.Module) -> list[tuple[int, int]]:
    from vllm.model_executor.kernels.linear.fp8.deep_gemm import (
        DeepGemmFp8BlockLinearKernel,
    )

    # Before postprocessing, the selected kernel is available but the layer
    # does not yet have a deep_gemm_warmup_provider.
    shapes = set()
    for layer in model.modules():
        kernel = getattr(getattr(layer, "quant_method", None), "fp8_linear", None)
        if not isinstance(
            getattr(kernel, "fallback", kernel), DeepGemmFp8BlockLinearKernel
        ):
            continue
        if getattr(layer, "is_bmm", False) or layer.weight_block_size != [128, 128]:
            continue
        w = layer.weight
        if w.ndim == 2 and w.dtype == torch.float8_e4m3fn:
            shapes.add((w.size(0), w.size(1)))
    return sorted(shapes)


def _start(model: torch.nn.Module, config: "VllmConfig", device: torch.device):
    from vllm.platforms import current_platform
    from vllm.utils.deep_gemm import _import_deep_gemm

    p = config.parallel_config
    if (
        p.rank
        or p.nnodes != 1
        or p.world_size_across_dp != p.tensor_parallel_size
        or envs.VLLM_DEEP_GEMM_WARMUP == "skip"
        or device.type != "cuda"
        or not current_platform.is_cuda()
        or torch.cuda.get_device_capability(device) != (9, 0)
    ):
        return None

    threads = precompile_threads(
        envs.VLLM_DEEP_GEMM_PRECOMPILE_THREADS,
        available_cpu_count(),
        p.tensor_parallel_size,
    )
    if not threads or not (shapes := _linear_shapes(model)):
        return None
    if getattr(_import_deep_gemm(), "__name__", None) != "vllm.third_party.deep_gemm":
        return None

    limit = config.scheduler_config.max_num_batched_tokens
    plan = json.dumps([shapes, limit, envs.VLLM_DEEP_GEMM_WARMUP])
    root = Path(
        os.getenv("DG_JIT_CACHE_DIR") or Path(envs.VLLM_CACHE_ROOT) / "deep_gemm"
    )
    # Reserve space for the CUDA context and largest input, weight and output.
    scratch = max(n * k + limit * (k + 2 * n) for n, k in shapes)
    if (
        not needs_precompile(root, plan)
        or torch.accelerator.get_memory_info(device)[0] < (2 << 30) + scratch
    ):
        return None

    index = device.index
    if index is None:
        index = torch.accelerator.current_device_index()
    # Dry run disables execution for the entire process. Never set it on the worker.
    env = dict(
        os.environ,
        DG_JIT_DRY_RUN="1",
        DG_JIT_COMPILE_THREADS=str(threads),
        DG_JIT_CACHE_DIR=str(root),
    )
    logger.info(
        "Precompiling DeepGEMM for %d shapes with %d threads", len(shapes), threads
    )
    cmd = [sys.executable, "-m", __name__, str(index), plan]
    return subprocess.Popen(cmd, env=env, start_new_session=True), root, plan


@contextmanager
def wait_for_precompile(
    proc: subprocess.Popen, timeout: float = 90
) -> Generator[None, None, None]:
    """Always reap the compiler before profiling, including on load failure."""
    try:
        yield
        try:
            if proc.wait(timeout=timeout):
                logger.warning("DeepGEMM precompile failed; using normal warmup")
        except subprocess.TimeoutExpired:
            logger.warning("DeepGEMM precompile timed out; using normal warmup")
    finally:
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


@contextmanager
def precompile_during_load(
    model: torch.nn.Module, config: "VllmConfig", device: torch.device
) -> Generator[None, None, None]:
    try:
        job = _start(model, config, device)
    except Exception:
        logger.warning("Cannot start DeepGEMM precompile", exc_info=True)
        job = None
    if job is None:
        yield
        return
    proc, root, plan = job
    with wait_for_precompile(proc):
        yield
    if proc.returncode == 0:
        with suppress(OSError):
            if hint := precompile_hint(root, plan):
                with atomic_writer(root / ".vllm_precompile") as f:
                    f.write(hint)


if __name__ == "__main__":
    from vllm.model_executor.warmup.deep_gemm_warmup import _deepgemm_fp8_gemm_nt_warmup

    torch.accelerator.set_device_index(int(sys.argv[1]))
    shapes, limit, _ = json.loads(sys.argv[2])
    for n, k in shapes:
        w = torch.empty((n, k), device="cuda", dtype=torch.float8_e4m3fn)
        ws = torch.ones((n // 128, k // 128), device="cuda")
        _deepgemm_fp8_gemm_nt_warmup(w, ws, limit)
