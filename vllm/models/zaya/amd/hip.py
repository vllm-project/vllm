# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hipcc builds of the gfx950 HIP kernels in this directory at first use.

Each `<name>_api.hip` is a C launch API over its `<name>.hip` kernels; it
compiles with hipcc alone (no PyTorch headers, so a pip-installed ROCm SDK is
enough, given its device library in HIP_DEVICE_LIB_PATH as vLLM's ROCm images
set it) into a shared library that ctypes loads. Builds are cached under
VLLM_CACHE_ROOT by a hash of the sources and the compiler."""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

SOURCES = Path(__file__).resolve().parent
FLAGS = (
    "-O3",
    "-std=c++17",
    "-fPIC",
    "-shared",
    "--offload-arch=gfx950",
    # ROCm 7.15's LLVM keeps MFMA accumulators in VGPRs by default, which
    # spills sf_attention's inner loop to scratch; the AGPR form needs no
    # scratch
    "-mllvm",
    "-amdgpu-mfma-vgpr-form=0",
)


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
        "The ZAYA1 gfx950 kernels compile with hipcc at first use; none was found "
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


def _cache_dir() -> Path:
    from vllm import envs

    return Path(envs.VLLM_CACHE_ROOT) / "zaya_gfx950"


@functools.cache
def load_library(name: str) -> ctypes.CDLL:
    """The library built from `<name>_api.hip`."""
    assert not torch.cuda.is_current_stream_capturing(), (
        f"build {name} before CUDA graph capture"
    )
    hipcc = _hipcc()
    version = subprocess.run(
        [hipcc, "--version"], check=True, capture_output=True, text=True
    ).stdout
    flags = (*FLAGS, *_runtime_link_flags())
    digest = hashlib.sha256(version.encode() + " ".join(flags).encode())
    for source in sorted(SOURCES.glob("*.hip")):
        digest.update(source.name.encode() + source.read_bytes())
    library = _cache_dir() / f"{name}-{digest.hexdigest()[:16]}.so"
    if not library.exists():
        library.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent servers build into their own file; the rename is atomic
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=library.parent)
        os.close(fd)
        command = [hipcc, *flags, f"-I{SOURCES}", str(SOURCES / f"{name}_api.hip")]
        result = subprocess.run([*command, "-o", tmp], capture_output=True, text=True)
        if result.returncode:
            Path(tmp).unlink(missing_ok=True)
            raise RuntimeError(
                f"hipcc failed to build {name}_api.hip:\n{result.stderr[-4000:]}"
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
