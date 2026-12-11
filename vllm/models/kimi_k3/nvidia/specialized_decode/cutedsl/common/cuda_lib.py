# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA shared libraries built from source at first use.

`load(source, defines, flags)` compiles `source` with nvcc for this GPU's
architecture into the vLLM cache (keyed by the source bytes, the options and
the nvcc version) and loads it with ctypes. Concurrent ranks share one build.
Returns None when nvcc or the build is unavailable, so callers keep their
default path.
"""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger(__name__)

_LIBS: dict[tuple, ctypes.CDLL | None] = {}


@functools.cache
def _nvcc() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME and os.path.exists(path := os.path.join(CUDA_HOME, "bin", "nvcc")):
        return path
    return shutil.which("nvcc")


@functools.cache
def _nvcc_version(nvcc: str) -> str:
    return subprocess.run(
        [nvcc, "--version"], capture_output=True, text=True, check=True
    ).stdout


def _arch() -> str:
    import torch

    major, minor = torch.cuda.get_device_capability()
    return f"sm_{major}{minor}a"


def load(
    source: Path, defines: tuple[str, ...] = (), flags: tuple[str, ...] = ()
) -> ctypes.CDLL | None:
    key = (str(source), defines, flags)
    if key in _LIBS:
        return _LIBS[key]
    lib = None
    try:
        lib = ctypes.CDLL(str(_build(source, defines, flags)))
    except Exception as error:  # noqa: BLE001
        logger.warning_once(
            "Kimi K3: building %s failed (%s); keeping the default path",
            source.name,
            error,
        )
    _LIBS[key] = lib
    return lib


def _build(source: Path, defines: tuple[str, ...], flags: tuple[str, ...]) -> Path:
    from filelock import FileLock

    import vllm.envs as envs

    nvcc = _nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found")
    args = [
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-lineinfo",
        f"-arch={_arch()}",
        *(f"-D{d}" for d in defines),
        *flags,
    ]
    digest = hashlib.sha256()
    for part in (source.read_bytes(), " ".join(args).encode(), _nvcc_version(nvcc)):
        digest.update(part if isinstance(part, bytes) else part.encode())
    out_dir = Path(envs.VLLM_CACHE_ROOT) / "kimi_k3_cuda" / digest.hexdigest()[:16]
    out = out_dir / f"lib{source.stem}.so"
    if out.exists():
        return out
    out_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(out_dir / "build.lock")):
        if not out.exists():
            tmp = out.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run(
                [nvcc, *args, "-o", str(tmp), str(source)],
                check=True,
                capture_output=True,
            )
            os.replace(tmp, out)
            logger.info("Kimi K3: built %s", out)
    return out
