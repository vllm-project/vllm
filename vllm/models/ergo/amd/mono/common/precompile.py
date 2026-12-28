# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile a FlyDSL launch ahead of its first call, without running it."""

import inspect
import os

import torch


def compile_only(launch) -> None:
    """Compile a launch for this process without running it (FlyDSL's compile-only
    mode, for the one call); the first real call then only loads the code."""
    names = [n for n in inspect.signature(launch.func).parameters if n != "stream"]
    # FlyDSL's documented compile-without-launch switch: the compile_only=True keyword
    # of flyc.compile needs FlyDSL >= 0.5.1, newer than the one in vLLM's ROCm image.
    old = os.environ.get("COMPILE_ONLY")
    os.environ["COMPILE_ONLY"] = "1"
    try:
        launch(*([0] * len(names)), stream=torch.cuda.current_stream())
    finally:
        if old is None:
            os.environ.pop("COMPILE_ONLY", None)
        else:
            os.environ["COMPILE_ONLY"] = old


def run_compiled(launcher, *args) -> None:
    """Launch through the compiled callable of a FlyDSL launcher (compiled on
    the first call): a jit launcher's own call re-checks its signature each
    time, too slow on the host for a launch a layer."""
    import flydsl.compiler as flyc
    from flydsl.utils import env

    if env.compile.compile_only:
        flyc.compile(launcher, *args)
        return
    compiled = getattr(launcher, "_cf", None)
    if compiled is not None:
        compiled(*args)
        return
    # flyc.compile runs the launch once; its result serves the later calls
    launcher._cf = flyc.compile(launcher, *args)
