# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A forced order inside a wide sparse launch: one wave of one index-query task
reads the device clock for a while between its row group's barrier and its
MFMAs, so the other waves of its workgroup are done with the task first."""

import flydsl.expr as fx

from vllm.models.glm5next.amd.specialized_decode.mono.ops import (
    REALTIME_PER_US,
    mem_realtime,
    spin_pause,
    traced,
)


@traced
def _hold(c, task, wave, us):
    if (c["wave"] == wave) & (c["start"]("index_q") == task):
        t0 = mem_realtime()
        while mem_realtime() - t0 < fx.Int64(us * REALTIME_PER_US):
            spin_pause()


def held(stage, task: int, wave: int, us: int):
    """`stage` (`verify_dsa.dsa_index_q`) with wave `wave` of index-query task
    `task` held `us` microseconds before the task's MFMAs."""

    def index_q(c, tv, t32):
        def run_units(*args):
            _hold(c, task, wave, us)
            return c["run_units"](*args)

        return stage({**c, "run_units": run_units}, tv, t32)

    return index_q
