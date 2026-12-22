# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Every stage on the stock modules: the ops of the stock forward, in its order."""

from collections.abc import Generator
from contextlib import contextmanager

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.linear import RowParallelLinear

from . import stages
from .stages import Read, SublayerOutput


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


class DraftInput(stages.DraftInputStage):
    def __call__(self, model, input_ids, inputs_embeds, hidden_states):
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        if model.norm_e is not None:
            inputs_embeds = model.norm_e(inputs_embeds)
            hidden_states = model.norm_h(hidden_states)
        with unreduced(model.eagle_linear):
            return model.eagle_linear(inputs_embeds, hidden_states)


class DraftBoundary(stages.DraftBoundaryStage):
    def __call__(self, model, output, residual, reads):
        x = tensor_model_parallel_all_reduce(output.partial)
        if output.replicated is not None:
            x = output.replicated + x
        if residual is None:
            residual = x
            normed = [read.norm(residual) for read in reads]
        else:
            (read,) = reads
            x, residual = read.norm(x, residual)
            normed = [x]
        return residual, tuple(Read(x, x) for x in normed)


STOCK: dict[str, type[stages.Stage]] = {
    stage.name: stage for stage in (Gdp, Attention, Moe, DraftInput, DraftBoundary)
}
