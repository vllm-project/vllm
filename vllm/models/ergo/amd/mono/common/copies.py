# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ready flags most CTAs poll (XQF, HSF, OUTF) in `COPIES` copies, each on its
own cache lines: CTA b polls copy b % COPIES, so at most BLOCKS / COPIES CTAs
spin on a line. The producer stores every copy, a lane a copy, in one store
instruction."""

import flydsl.expr as fx
from flydsl.expr import gpu

from vllm.models.ergo.amd.mono.common.ops import wait_vmem
from vllm.models.ergo.amd.mono.common.sync import shift
from vllm.models.ergo.amd.mono.ops import traced

COPIES = 8
FLAGS = ("xqf", "hsf", "outf")


def stride(nbytes: int) -> int:
    """A copy's bytes: whole 256 B blocks, so no two copies share a line."""
    return (nbytes + 255) // 256 * 256


def mine(c, name):
    """The copy of flag region `name` this CTA polls."""
    base, st = c["cp"][name]
    return shift(base, fx.Int64(c["bid"] % COPIES) * fx.Int64(st))


@traced
def publish(c, name, i):
    """Drain this CTA's plain stores, then pair (name, i) := 1 in every copy."""
    wait_vmem()
    gpu.barrier()
    if c["tid"] < COPIES:
        base, st = c["cp"][name]
        c["put"](base, i + c["tid"] * (st // 8), 1)
