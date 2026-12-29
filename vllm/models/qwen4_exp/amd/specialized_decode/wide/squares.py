# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The launch in front of `one`'s when vLLM's own code wrote the state (the
embedding's, or the PLE block's): its sums of squares (`direct.squares`), which
every `one` launch keeps up. The first of a step also starts the step's epoch,
which tags the hand-offs. It takes no grid barrier, so it uses none of the barrier
slots the launches alternate.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.typing import Int32, Int64

from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.grid import Grid
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import ld, st
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.plan import (
    KernelAbi,
    key_tuple,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import (
    BLOCKS,
    THREADS,
    shard,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.stages import direct

ABI = KernelAbi(("state", "rsq", "epoch", "starts"))
_STREAM = fx.Stream(None)


@dataclass(frozen=True)
class Build:
    model: str  # the sizes (`layout.MODELS`)
    tokens: int


@functools.cache
def build(key: Build):
    S, sh = key.tokens, shard(1, key.model)
    keyed = key_tuple(key)

    @flyc.kernel(name=f"q4w_squares_s{S}", known_block_size=[THREADS, 1, 1])
    def kernel(state: Int64, rsq: Int64, epoch: Int64, starts: Int32):
        _ = keyed
        word = fx.SharedAllocator().allocate(fx.Array[fx.Int32, 4, 16]).peek()
        g = Grid(fx.thread_idx.x, fx.block_idx.x, 0, 0, 0, 0, 0, word.ptr, sh=sh)
        direct.squares(g, state, rsq, S)
        if (g.bid == 0) & (g.tid == 0):
            st(epoch, 0, ld(epoch, 0, fx.Int32) + starts)

    @flyc.jit
    def launch(
        state: Int64,
        rsq: Int64,
        epoch: Int64,
        starts: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        kernel(state, rsq, epoch, starts).launch(
            grid=(BLOCKS,), block=(THREADS,), stream=stream
        )

    ABI.check(kernel, launch)
    return launch
