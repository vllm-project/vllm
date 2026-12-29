# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every stage on the stock modules: the ops of the stock forward, in its order."""

from collections.abc import Generator
from contextlib import contextmanager

from vllm.model_executor.layers.linear import RowParallelLinear

from . import stages
from .stages import SublayerOutput


@contextmanager
def unreduced(linear: RowParallelLinear) -> Generator[None]:
    """Leave the output of `linear` TP-partial."""
    reduce_results = linear.reduce_results
    linear.reduce_results = False
    try:
        yield
    finally:
        linear.reduce_results = reduce_results


class Gdp(stages.GdpStage):
    def __call__(self, step, attn, read):
        with unreduced(attn.o_proj):
            # GDP reads no positions.
            return attn(None, read.normed, qkv_gate_input=read.linear_input)


class Attention(stages.AttentionStage):
    def __call__(self, step, attn, read):
        with unreduced(attn.o_proj):
            return attn(read.linear_input, normed_hidden_states=read.normed)


class Moe(stages.MoeStage):
    def __call__(self, mlp, ffn, started):
        with unreduced(mlp.shared_experts.w2):
            routed, shared = mlp(ffn.linear_input, started.normed, started.linear_input)
        return SublayerOutput(shared, routed)


STOCK: dict[str, type[stages.Stage]] = {
    stage.name: stage for stage in (Gdp, Attention, Moe)
}
