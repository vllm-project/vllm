# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT-build a torch C++/CUDA extension from digest-stable sources.

`torch.utils.cpp_extension.load` rebuilds whenever a source's mtime is newer than
the last build. Built straight from a checkout, every fresh checkout or copy of
unchanged sources (a new container, a new worktree) therefore rebuilds under the
build lock (20-90 s per extension, serially per rank). `load_jit_extension` keys
the build directory by a digest of the source bytes, the shared headers, the
compile flags and the torch / CUDA versions, and builds from a copy of the sources
written once into that directory by an atomic rename, so its mtimes never change
and any number of checkouts with the same sources share one build.

The build root is `$VLLM_CACHE_ROOT/jit_extensions`. This is a build cache of
in-tree sources (like torch's own extension cache), not a tuning cache: any change
to sources, headers or flags changes the digest and builds afresh.

Kernels that ship in the vLLM wheel (built by CMake) do not need this helper; it
is for sources compiled at first use.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_SUBDIR = "jit_extensions"


def jit_build_root() -> Path:
    """`$VLLM_CACHE_ROOT/jit_extensions`."""
    import vllm.envs as envs

    return Path(envs.VLLM_CACHE_ROOT) / _SUBDIR


def source_digest(
    root: str | os.PathLike,
    files: Sequence[str],
    extra_files: Sequence[str | os.PathLike] = (),
    salt: Sequence[str] = (),
) -> str:
    """sha256 (hex, 16 chars) of the relative names and bytes of `files` under
    `root`, the base names and bytes of `extra_files`, and `salt` strings."""
    h = hashlib.sha256()
    root = Path(root)
    for rel in sorted(files):
        h.update(b"F\0" + rel.encode() + b"\0")
        h.update((root / rel).read_bytes())
    for path in sorted(str(p) for p in extra_files):
        h.update(b"X\0" + os.path.basename(path).encode() + b"\0")
        h.update(Path(path).read_bytes())
    for s in salt:
        h.update(b"S\0" + s.encode() + b"\0")
    return h.hexdigest()[:16]


def stable_copy(
    build_dir: str | os.PathLike,
    root: str | os.PathLike,
    files: Sequence[str],
    extra_files: Sequence[str | os.PathLike] = (),
) -> Path:
    """`build_dir/src`: a copy of `files` (relative to `root`) and `extra_files`
    (flat, by base name), written once. `build_dir` must be named by the digest of
    exactly these files. The copy appears by one atomic rename, so concurrent
    processes see either no copy or a complete one, and its mtimes never change."""
    build_dir = Path(build_dir)
    src = build_dir / "src"
    if src.is_dir():
        return src
    build_dir.mkdir(parents=True, exist_ok=True)
    tmp = build_dir / f"src.tmp.{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    for rel in files:
        dst = tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(root) / rel, dst)
    tmp.mkdir(parents=True, exist_ok=True)
    for path in extra_files:
        shutil.copyfile(path, tmp / os.path.basename(path))
    try:
        os.rename(tmp, src)
    except OSError:  # another process created it first
        shutil.rmtree(tmp, ignore_errors=True)
    return src


def _toolchain_salt() -> list[str]:
    import torch

    return [f"torch={torch.__version__}", f"cuda={torch.version.cuda}"]


def load_jit_extension(
    name: str,
    root: str | os.PathLike,
    sources: Sequence[str],
    *,
    headers: Sequence[str] = (),
    extra_files: Sequence[str | os.PathLike] = (),
    extra_cflags: Sequence[str] = (),
    extra_cuda_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    extra_include_paths: Sequence[str] = (),
    is_python_module: bool = True,
    verbose: bool = False,
) -> Any:
    """Build (once per digest) and load an extension.

    `sources`: the files to compile, relative to `root`. `headers`: other files
    under `root` they include (copied and digested, not compiled). `extra_files`:
    shared headers from elsewhere, copied flat next to the sources. Every flag is
    part of the digest. Returns what `torch.utils.cpp_extension.load` returns.
    """
    from torch.utils.cpp_extension import load

    flags = [
        *(f"cflag={f}" for f in extra_cflags),
        *(f"cuda={f}" for f in extra_cuda_cflags),
        *(f"ld={f}" for f in extra_ldflags),
        *(f"inc={f}" for f in extra_include_paths),
        f"python_module={is_python_module}",
    ]
    digest = source_digest(
        root,
        [*sources, *headers],
        extra_files,
        salt=[name, *flags, *_toolchain_salt()],
    )
    build_dir = jit_build_root() / f"{name}-{digest}"
    src = stable_copy(build_dir, root, [*sources, *headers], extra_files)
    logger.debug("JIT extension %s: building from %s", name, src)
    return load(
        name=f"{name}_{digest}",
        sources=[str(src / s) for s in sources],
        extra_cflags=list(extra_cflags),
        extra_cuda_cflags=list(extra_cuda_cflags),
        extra_ldflags=list(extra_ldflags),
        extra_include_paths=[str(src), *extra_include_paths],
        build_directory=str(build_dir),
        is_python_module=is_python_module,
        verbose=verbose,
    )
