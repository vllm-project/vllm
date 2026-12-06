# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The GDN layers of both clocks, whose projection is routed and whose state is not.

A gated delta network keeps one recurrent state per request rather than one per
position, so the clock a layer runs on changes how often it is stepped but not
what it stores. Both clocks therefore publish the same kind of Mamba spec and
declare no rate at all, which is why this model's four conceivable cache groups
collapse to two attention groups plus the Mamba states.

Everything but the projection is the tree's GDN, so this inherits
`QwenGatedDeltaNetAttention` and keeps its parameter layout, state shapes,
prefill checkpoint alignment, graph-support declaration and recurrence kernel.
What differs is the one thing MUDD changes: the projection is routed. Each
column block of the single input projection reads a different stream, following
the ownership the weights were trained with -- the query stream owns query, the
gate and both decay terms, the key stream owns key, the value stream owns value.
Applying one weight to one hidden state instead would compute something else
entirely, and it would not fail.

Two batched matmuls do that, against the reference's six, by slicing the
inherited weight rather than holding separate parameters: the checkpoint then
maps onto this layer exactly as it maps onto the tree's.

Public classes

`NCPGatedDeltaNet` is one GDN layer. Interface: constructed with the config, the
vLLM config and the prefix; `forward(streams)` takes `[3, rows, hidden]` holding
the query, key and value streams and returns `[rows, hidden]`. Principle: a step
on either clock touches the state exactly once, and a concept-clock layer that a
step skips is not called at all, because advancing a state by an empty input is
not the identity.

Usage

    layer = NCPGatedDeltaNet(config, vllm_config, prefix=...)
    out = layer(streams)
"""

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
    _encode_layer_name,
)

from ..nvidia.concept_gdn import NCPConceptGDNBackend
from .config import NCPQwen35V3Config
from .mudd import effective_gamma_loader


class NCPGatedDeltaNet(QwenGatedDeltaNetAttention):
    # Above this many rows the four separate matmuls win; below it the two
    # batched ones do. Measured between 128 rows, where batched is 2.6
    # microseconds ahead, and 1024, where it is 50 behind.
    BATCHED_PROJECTION_ROWS = 256

    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        prefix: str = "",
        concept_clock: bool = False,
    ) -> None:
        super().__init__(config=config, vllm_config=vllm_config, prefix=prefix)
        self.concept_clock = concept_clock
        # The recurrence's output norm is the tree's, and the tree's models
        # store its weight as the scale itself. This checkpoint stores it
        # zero-centered, like every other norm in the model, so the parameter
        # is given the loader that adds the one back. Without it the norm
        # scales by about zero instead of about one, and the layer produces
        # almost nothing -- quietly, since the shapes are right.
        self.norm.weight.weight_loader = effective_gamma_loader
        # The two block widths the input projection pairs up: query and key are
        # the narrow pair, value and the gate the wide one.
        self.narrow = self.key_dim // self.tp_size
        self.wide = self.value_dim // self.tp_size

    def get_attn_backend(self):
        """Which backend describes this layer's steps.

        The state and the kernels are the tree's either way; what the slower
        clock needs is a step counted in its own rows, which is the one thing
        the backend below changes. Answering with a backend of its own also
        keeps the two clocks' layers in separate cache groups, so a step's
        description is never shared between them.
        """
        if self.concept_clock:
            return NCPConceptGDNBackend
        return super().get_attn_backend()

    def _routed_projection(
        self, streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Query, key, value and gate, each from its own stream.

        The four column blocks of the trained weight read four different
        streams, so one matmul cannot produce them. Which of the two remaining
        forms is faster depends on how many rows the step carries, and by more
        than a little, so it is chosen by that.

        At decode widths the cost is the launch, and the query and key blocks
        are equally shaped, as are the value and gate blocks, so each pair goes
        through one batched matmul over exactly the bytes four matmuls would
        have read: on an H200 at 32 rows, 37.8 microseconds against 47.0.

        At prefill widths the cost is the arithmetic, and the batched kernel
        this shape resolves to is a poor one -- a profile of a prefill step
        found it running in float32 through magma. Four plain matmuls at 4096
        rows take 602 microseconds against 727, which over this model's GDN
        layers is three milliseconds a step.
        """
        weight = self.in_proj_qkvz.weight
        pair = 2 * self.narrow
        # Under a compiler, the four separate matmuls whatever the row count.
        # A compiler is told no row count -- it compiles one graph for every
        # one of them -- so a branch on the rows is a question it cannot
        # answer: "could not guard on data-dependent expression u0 > 256".
        # These four are also the form it can work with, since it plans the
        # matmuls and can write the concatenation away, where the batched pair
        # below is two kernels it cannot look inside. Uncompiled, the measured
        # threshold stands.
        if (
            torch.compiler.is_compiling()
            or streams.shape[1] > self.BATCHED_PROJECTION_ROWS
        ):
            query_w, key_w = weight[:pair].split(self.narrow)
            value_w, gate_w = weight[pair:].split(self.wide)
            mixed_qkv = torch.cat(
                (
                    F.linear(streams[0], query_w),
                    F.linear(streams[1], key_w),
                    F.linear(streams[2], value_w),
                ),
                dim=-1,
            )
            return mixed_qkv, F.linear(streams[0], gate_w)
        query_key = torch.bmm(
            # The first two streams as they lie: a batch of two matmuls wants
            # the streams outermost, which is how they are kept.
            streams[:2],
            weight[:pair].view(2, self.narrow, -1).transpose(1, 2),
        )
        value_gate = torch.bmm(
            torch.stack((streams[2], streams[0])),
            weight[pair:].view(2, self.wide, -1).transpose(1, 2),
        )
        mixed_qkv = torch.cat(
            (query_key[0], query_key[1], value_gate[0]), dim=-1
        )
        return mixed_qkv, value_gate[1]

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        mixed_qkv, gate = self._routed_projection(streams)
        decay, _ = self.in_proj_ba(streams[0])
        beta, alpha = self.split_ba(decay)
        gate = gate.reshape(gate.size(0), -1, self.head_v_dim)

        # Zeroed rather than uninitialized, and the decay terms made contiguous,
        # because this is what the recurrence kernel this tree ships expects.
        core_out = torch.zeros(
            (streams.size(1), self.num_v_heads // self.tp_size, self.head_v_dim),
            dtype=streams.dtype,
            device=streams.device,
        )
        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            beta.contiguous(),
            alpha.contiguous(),
            core_out,
            layer_name=_encode_layer_name(self.prefix),
        )
        return self._output_projection(core_out, gate)
