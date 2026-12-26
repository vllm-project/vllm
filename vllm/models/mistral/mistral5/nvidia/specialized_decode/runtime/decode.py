# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The target's executor: `Mistral5Model.forward` of a decode step, stage by stage."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm.config import CUDAGraphMode
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

from ...gdp import MistralGDPAttention
from ...moe import MistralLatentMoE
from ...sparse_mqa import SparseMQAMetadata
from ...wide_residual import wide_reads
from .. import MAX_REQUESTS
from ..policy import Stages
from ..stages import Read, Step, SublayerOutput
from ..stock import unreduced

if TYPE_CHECKING:
    from ...model import Mistral5ForCausalLM
    from .. import DecodeConfig

logger = init_logger(__name__)


def _is_decode(metadata: Any, q: int, rows: int) -> bool:
    """Whether a layer's metadata is a uniform decode of `rows` rows, padding included.
    Only FULL graphs of uniform batches ask, so q-token rows never are a prompt."""
    if isinstance(metadata, SparseMQAMetadata):
        return metadata.prefill is None
    if isinstance(metadata, DeepseekV32IndexerMetadata):
        # The indexer may file the q-token rows as short prefills.
        requests = metadata.num_decodes + metadata.num_prefills
        tokens = metadata.num_decode_tokens + metadata.num_prefill_tokens
        return tokens == requests * q == rows
    if isinstance(metadata, GDNAttentionMetadata):
        return (
            not metadata.num_prefills
            and not metadata.num_decodes
            and metadata.num_spec_decode_tokens == metadata.num_spec_decodes * q
        )
    return False


def captured_step(rows: int, query_lens: Sequence[int]) -> Step | None:
    """The uniform decode step being captured in a FULL CUDA graph, else None."""
    if not (
        torch.cuda.is_current_stream_capturing() and is_forward_context_available()
    ):
        return None
    context = get_forward_context()
    metadata = context.attn_metadata
    if (
        context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        or not isinstance(metadata, dict)
        or not metadata
    ):
        return None
    for q in query_lens:
        if (
            rows % q == 0
            and rows <= MAX_REQUESTS * q
            and all(_is_decode(layer, q, rows) for layer in metadata.values())
        ):
            return Step(rows, metadata)
    return None


def target_modules(model: "Mistral5ForCausalLM") -> dict[str, list[nn.Module]]:
    modules: dict[str, list[nn.Module]] = {"gdp": [], "attention": [], "moe": []}
    for layer in model.model.layers:
        is_gdp = isinstance(layer.self_attn, MistralGDPAttention)
        modules["gdp" if is_gdp else "attention"].append(layer.self_attn)
        if isinstance(layer.mlp, MistralLatentMoE):
            modules["moe"].append(layer.mlp)
    return modules


class SpecializedDecode:
    stage_names = ("gdp", "attention", "moe")

    def __init__(
        self, model: "Mistral5ForCausalLM", config: "DecodeConfig", stages: Stages
    ) -> None:
        self.model = model.model
        self.q = config.q
        self.stages = stages
        self.rows = {n * self.q for n in config.requests}

    def plan(
        self, positions: torch.Tensor, intermediate_tensors: IntermediateTensors | None
    ) -> Step | None:
        """The step to `run`, or None for the stock forward. Reads host state that every
        TP rank shares."""
        rows = positions.shape[-1]
        if intermediate_tensors is not None or rows not in self.rows:
            return None
        step = captured_step(rows, (self.q,))
        if step is not None:
            logger.debug_once("Specialized decode captures %d target rows.", rows)
        return step

    def run(
        self,
        step: Step,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
    ) -> torch.Tensor:
        gdp, attention, moe = (
            self.stages.select(name, step.rows) for name in self.stage_names
        )
        model = self.model
        if inputs_embeds is None:
            inputs_embeds = model.embed_input_ids(input_ids)
        if model.residual_in_fp32:
            inputs_embeds = inputs_embeds.float()
        streams, results = wide_reads(
            inputs_embeds.repeat(1, model.num_residual_streams),
            model.layers[0].input_reads(),
        )

        def write_and_read(layer, connection, output, reads):
            partial, replicated = output
            if not layer.fuse_wide_ar:
                partial = tensor_model_parallel_all_reduce(partial)
            return connection.write_and_read(
                streams, partial, replicated, reads, reduce_update=layer.fuse_wide_ar
            )

        for layer in model.layers:
            mixer, *shortcut = (Read(*result) for result in results)
            is_moe = isinstance(layer.mlp, MistralLatentMoE)
            started = moe.start(layer.mlp, shortcut[0]) if is_moe else None
            is_gdp = isinstance(layer.self_attn, MistralGDPAttention)
            output = SublayerOutput(
                (gdp if is_gdp else attention)(step, layer.self_attn, mixer)
            )
            connection = layer.attention_wide_residual
            if layer.mlp is not None:
                streams, (result,) = write_and_read(
                    layer, connection, output, (layer.ffn_read(),)
                )
                ffn = Read(*result)
                if is_moe:
                    output = moe(layer.mlp, ffn, started)
                else:
                    with unreduced(layer.mlp.w2):
                        output = SublayerOutput(layer.mlp(ffn.linear_input))
                connection = layer.ffn_wide_residual
            streams, results = write_and_read(
                layer, connection, output, layer.next_wide_reads()
            )
        return results[0][0]
