# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Whether a planned decode step is being captured.

Stages that still call stock modules (the DSA attention) reach their BF16
projections through `quant_method.apply`, the generic unquantized GEMM dispatch.
"""

from contextlib import contextmanager

_active = [False]


def planned() -> bool:
    """Whether a planned decode step is being captured."""
    return _active[0]


@contextmanager
def planned_step():
    _active[0] = True
    try:
        yield
    finally:
        _active[0] = False
