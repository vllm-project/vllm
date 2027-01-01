# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flag protocol of the TP8 target head's push gather (``bf16_fan``).

A rank publishes READY only after consuming its preceding logits. Every
source sends a tile to a destination after acquiring READY and publishes
DONE after draining the data. A destination waits for all sources before
its next graph consumer. A timeout must stop the queue before any partial
logits reach sampling.
"""

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import rocdl

from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_SYS,
    ballot,
    rsrc,
    traced,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import ld_health

SPINS = 1 << 20


def put(addr, word, val):
    bo.buffer_store(val, rsrc(addr), word, cache_modifier=CM_SYS)


def _release():
    # The live ISA audit must retain the drain between system-scope writes.
    rocdl.sched_barrier(0)
    rocdl.s_waitcnt(vmcnt=0)
    rocdl.sched_barrier(0)


def complete(local, offset, goal):
    return ballot(ld_health(local, offset) != goal) == 0


@traced
def wait_in(local, offset, goal):
    matched = complete(local, offset, goal)
    n = fx.Int32(0)
    while (matched == 0) & (n < SPINS):
        rocdl.s_sleep(1)
        matched = complete(local, offset, goal)
        n = n + 1
    return matched
