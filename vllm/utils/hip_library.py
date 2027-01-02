# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hipcc builds of HIP kernels at first use, loaded with ctypes.

A source is a C launch API over its kernels. It compiles with hipcc alone (no
PyTorch headers, so a pip-installed ROCm SDK is enough, given its device
library in HIP_DEVICE_LIB_PATH as vLLM's ROCm images set it) into a shared
library. Builds are cached under VLLM_CACHE_ROOT by a hash of the sources, the
flags and the compiler."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path

import torch


@functools.cache
def _hipcc() -> str:
    from torch.utils.cpp_extension import ROCM_HOME

    candidates = [Path(ROCM_HOME) / "bin" / "hipcc"] if ROCM_HOME else []
    found = shutil.which("hipcc")
    candidates += [Path(found)] if found else []
    for hipcc in candidates:
        if hipcc.is_file():
            return str(hipcc)
    raise RuntimeError(
        "A HIP kernel compiles with hipcc at first use; none was found "
        "in PyTorch's ROCm (ROCM_HOME) or on PATH."
    )


@functools.cache
def _runtime_link_flags() -> tuple[str, ...]:
    """How the libraries link the HIP runtime: hipcc's own -lamdhip64, or,
    where ROCm has no unversioned libamdhip64.so (the pip ROCm SDK ships only
    the runtime's soname), the copy this process loaded through PyTorch."""
    from torch.utils.cpp_extension import ROCM_HOME

    if ROCM_HOME and (Path(ROCM_HOME) / "lib" / "libamdhip64.so").exists():
        return ()
    torch.cuda.init()
    with open("/proc/self/maps") as maps:
        for line in maps:
            path = line.split()[-1]
            if "/libamdhip64.so" in path and Path(path).is_file():
                return ("-no-hip-rt", path)
    return ()


def build_library(
    source: Path, flags: tuple[str, ...], cache: str, sources: Iterable[Path] = ()
) -> ctypes.CDLL:
    """The library built from `source` with `flags`, cached in the directory
    `cache` under VLLM_CACHE_ROOT. `sources`: the files it includes."""
    from vllm import envs

    assert not torch.cuda.is_current_stream_capturing(), (
        f"build {source.name} before CUDA graph capture"
    )
    hipcc = _hipcc()
    version = subprocess.run(
        [hipcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    flags = ("-fPIC", "-shared", *flags, *_runtime_link_flags())
    digest = hashlib.sha256(version.encode() + " ".join(flags).encode())
    for path in sorted({source, *sources}):
        digest.update(path.name.encode() + path.read_bytes())
    directory = Path(envs.VLLM_CACHE_ROOT) / cache
    library = directory / f"{source.stem}-{digest.hexdigest()[:16]}.so"
    if not library.exists():
        directory.mkdir(parents=True, exist_ok=True)
        # Concurrent servers build into their own file; the rename is atomic
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=directory)
        os.close(fd)
        command = [hipcc, *flags, f"-I{source.parent}", str(source), "-o", tmp]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            Path(tmp).unlink(missing_ok=True)
            raise RuntimeError(
                f"hipcc failed to build {source.name}:\n{result.stderr[-4000:]}"
            )
        os.replace(tmp, library)
    return ctypes.CDLL(str(library))


def check(error: int, what: str) -> None:
    """Raises on a nonzero hipError_t from a launch API."""
    if error:
        raise RuntimeError(f"{what} failed with hipError_t {error}")


def ptr(tensor: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if tensor is None else tensor.data_ptr())


def stream() -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
