# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, E741
"""The launch epoch: every CTA marks it, and CTA 0 moves it on once all have.

The epoch buffer starts with the guard block (`guard.py`): the epoch, the
wait deadline and the error words, then a mark per CTA."""

from aiter.ops.flydsl.kernels.kernels_common import kernel_signature


def kernel_symbol(stem, **params):
    """Kernel symbol that profilers demangle to `aiter::<stem>_<params>`."""
    name = f"{stem}_{kernel_signature(**params)}"
    return f"_ZN5aiter{len(name)}{name}E"
