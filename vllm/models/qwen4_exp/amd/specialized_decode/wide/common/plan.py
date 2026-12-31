# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from the Kimi-K3 decode's ``mono/common/plan.py`` (after ROCm/ATOM
# a526f0d, MIT License, Copyright (C) 2026, Advanced Micro Devices, Inc.).
"""A kernel build's parameters and a kernel's argument list, each named once.

FlyDSL keys a compiled kernel by the scalars its launcher captures, so a parameter
only build-time Python reads would not be keyed. `key_tuple` therefore puts every
parameter, and the digest of the kernel sources, into one captured tuple.

Kernel, launcher and host pass arguments by position: `KernelAbi` checks both
signatures against one list of names, and the host packs by name.
"""

import enum
import functools
import hashlib
import inspect
from dataclasses import dataclass, fields
from pathlib import Path

_SCALARS = (int, float, bool, str, enum.Enum)
_ROOT = Path(__file__).resolve().parents[1]


@functools.cache
def source_digest() -> str:
    """sha256 of every `.py` file of the `wide` package, path and contents."""
    h = hashlib.sha256()
    for f in sorted(_ROOT.rglob("*.py")):
        h.update(str(f.relative_to(_ROOT)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def key_tuple(key) -> tuple:
    """`key`'s (field name, value) pairs, every value a scalar, then the
    grid (`layout.BLOCKS`) and the kernel sources' digest."""
    from vllm.models.qwen4_exp.amd.specialized_decode.wide import layout

    out = []
    for f in fields(key):
        value = getattr(key, f.name)
        if not isinstance(value, _SCALARS):
            raise TypeError(
                f"{type(key).__name__}.{f.name} = {value!r}: a build parameter must "
                "be a scalar to reach the JIT cache key"
            )
        out.append((f.name, value))
    out.append(("blocks", layout.BLOCKS))
    out.append(("sources", source_digest()))
    return tuple(out)


def _python_params(fn) -> tuple[str, ...]:
    py = getattr(fn, "func", None) or getattr(fn, "_func", None)
    if py is None:
        raise TypeError(f"no Python function behind {fn!r}")
    return tuple(inspect.signature(py).parameters)


@dataclass(frozen=True)
class KernelAbi:
    names: tuple[str, ...]

    def check(self, kernel, launcher) -> None:
        """The kernel takes exactly `names`; the launcher too, then `stream`."""
        got = _python_params(kernel)
        if got != self.names:
            raise TypeError(f"kernel parameters {got} != ABI {self.names}")
        got = _python_params(launcher)
        if got != (*self.names, "stream"):
            raise TypeError(f"launcher parameters {got} != ABI {self.names} + stream")

    def pack(self, values: dict) -> list:
        """`values` (every name, nothing else) in ABI order."""
        if set(values) != set(self.names):
            extra = sorted(set(values) - set(self.names))
            missing = sorted(set(self.names) - set(values))
            raise TypeError(f"ABI mismatch: missing {missing}, unexpected {extra}")
        return [values[n] for n in self.names]

    def zeros(self) -> list:
        """Every argument 0: what a compile-only call passes."""
        return [0] * len(self.names)

    def run(self, launch, values: dict) -> None:
        """Launch on the current stream; `values`: every name (tensors by data
        pointer, ints as is)."""
        import torch

        from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

        args = [
            v.data_ptr() if isinstance(v, torch.Tensor) else int(v)
            for v in self.pack(values)
        ]
        _run_compiled(launch, *args, torch.cuda.current_stream())

    def compile_only(self, launch) -> None:
        """Compile a launch without running it (FlyDSL's compile-only mode
        returns before the launch)."""
        import os

        import torch

        old = os.environ.get("COMPILE_ONLY")
        os.environ["COMPILE_ONLY"] = "1"
        try:
            launch(*self.zeros(), stream=torch.cuda.current_stream())
        finally:
            if old is None:
                del os.environ["COMPILE_ONLY"]
            else:
                os.environ["COMPILE_ONLY"] = old
