# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One tower: a run of layers on one clock, and the bank its successors read.

A tower is a depth of layers alternating GDN and MLA by position, a self-MUDD
route per layer that rebuilds the four streams from what the tower has retained,
one cross-MUDD route per layer per predecessor bank, and a final norm on the
residual stream. The three towers of an NCP model differ only in depth, clock,
how many banks they read and whether their layers inject a concept, so they are
one class rather than three.

Only block ends are retained, because only they are read. A layer output is
consumed twice, by the tower's own self-MUDD history and by a successor's
cross-MUDD, and both take the output of every `block_size`-th layer and nothing
else. At a depth of 8 with a block of 4 that is layers 3 and 7; the other six
are freed as the loop goes, which at a prefill of 8192 rows saves about 400 MB
in the encoder alone.

A layer takes four streams and returns one tensor. Its three input streams share
one norm weight, so they are normalized in a single call; its attention reads
the query and key streams, which for MLA is all it reads, since both the key and
the value descend from the key stream; and the residual stream is what the
attention output is added to. Nothing in a layer knows which clock it is on.

Public classes

`NCPTower` is one tower. Interface: constructed with the config, the vLLM
config, the layer count, the clock's `tokens_per_state`, how many cross banks
its layers read, whether it injects a concept, its self routes, and the prefix;
`forward(hidden, positions, cross_banks, concept)` returns the tower output and
its block-end outputs. Principle: a tower publishes only its block ends and
reads its predecessors through `cross_banks`, one `[rows, sources, hidden]`
tensor each, so no tower reaches into another. Within a tower the sources of
every self route live in one buffer with the sources outermost, which each
layer writes its own output into, so nothing is stacked per layer.

`NCPTower.first_mla_layer_name()` names a layer of this tower whose attention
metadata carries the step. Interface: no arguments; returns that layer prefix.
Principle: the tower builds its layers, so it is the only thing that knows their
names; a caller spelling one out would break the first time the pattern changed.

`NCPTower.block_end_count(num_layers, block_size)` is how many outputs a tower
of that depth publishes. Interface: a depth and the block size; returns an int,
counting the final layer even when the depth is not a multiple of the block.
Principle: the model sizes its accumulators from this before any layer runs.

Usage

    tower = NCPTower(config, vllm_config, num_layers=16,
                     tokens_per_state=config.concept_stride, num_cross_banks=1,
                     injects_concept=False, self_routes=mudd.routes["predictor"],
                     prefix="predictor")
    hidden, ends = tower(hidden, concept_positions, (encoder_bank,))
"""

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from ..nvidia.concept_mla import NCPConceptMLABackend
from .attention import NCPMLAAttention
from .config import NCPQwen35V3Config
from .gdn import NCPGatedDeltaNet
from .mudd import CrossMuddRoute, ZeroCenteredNorm, bank_width, norm_and_add


class ConceptInjection(nn.Module):
    """The per-layer delta a decoder layer adds to every stream."""

    def __init__(self, config: NCPQwen35V3Config) -> None:
        super().__init__()
        self.norm = ZeroCenteredNorm(config.hidden_size, config.concept_route_epsilon)
        self.final_diag = nn.Parameter(torch.full((config.hidden_size,), 0.05))

    def forward(self, concept: torch.Tensor) -> torch.Tensor:
        return self.norm(concept) * self.final_diag


class NCPLayer(nn.Module):
    """One layer: three normalized streams in, one tensor out."""

    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        index: int,
        tokens_per_state: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.eps = config.layernorm_epsilon
        self.input_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.self_attn_output_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.post_norm = ZeroCenteredNorm(config.hidden_size, self.eps)
        self.mlp_output_norm = ZeroCenteredNorm(config.hidden_size, self.eps)

        self.is_mla = index % config.mla_period == config.mla_period - 1
        if self.is_mla:
            self.attention = NCPMLAAttention(
                config,
                prefix=f"{prefix}.attention",
                tokens_per_state=tokens_per_state,
                attn_backend=NCPConceptMLABackend,
            )
        else:
            self.attention = NCPGatedDeltaNet(
                config,
                vllm_config,
                prefix=f"{prefix}.attention",
                concept_clock=tokens_per_state > 1,
            )

        self.fc1 = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.fc1",
        )
        self.activation = SiluAndMul()
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            return_bias=False,
            prefix=f"{prefix}.fc2",
        )

    def forward(
        self,
        streams: torch.Tensor,
        positions: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """The layer, writing its output where the next route reads it.

        `out` is one source of the tower's bank, a contiguous block of rows.
        The layer's last kernel writes there instead of into a tensor of its
        own, which costs nothing and saves the stack that would otherwise
        gather the route's sources every layer.
        """
        normed = self.input_norm(streams[:3])
        if self.is_mla:
            attention = self.attention(normed, positions)
        else:
            attention = self.attention(normed)
        hidden = norm_and_add(
            self.self_attn_output_norm, attention, streams[3]
        )
        gate_up = self.fc1(self.post_norm(hidden))
        return norm_and_add(
            self.mlp_output_norm, self.fc2(self.activation(gate_up)), hidden, out
        )


class NCPTower(nn.Module):
    def __init__(
        self,
        config: NCPQwen35V3Config,
        vllm_config: VllmConfig,
        num_layers: int,
        tokens_per_state: int,
        num_cross_banks: int,
        injects_concept: bool,
        self_routes: nn.ModuleList,
        prefix: str,
    ) -> None:
        super().__init__()
        self.eps = config.layernorm_epsilon
        self.block_size = config.self_mudd_block_size
        self.width = config.hidden_size
        self.prefix = prefix
        self.layers = nn.ModuleList(
            NCPLayer(
                config,
                vllm_config,
                index,
                tokens_per_state,
                prefix=f"{prefix}.layers.{index}",
            )
            for index in range(num_layers)
        )
        # Held without registering: the checkpoint stores these under the
        # model's own `mudd`, so owning them here would rename every one.
        object.__setattr__(self, "self_routes", self_routes)
        self.cross_route_groups = nn.ModuleList(
            nn.ModuleList(
                CrossMuddRoute(config, width) for _ in range(num_layers)
            )
            for width in self._bank_widths(config, num_cross_banks)
        )
        self.concept_routes = (
            nn.ModuleList(ConceptInjection(config) for _ in range(num_layers))
            if injects_concept
            else None
        )
        self.final_norm = ZeroCenteredNorm(config.hidden_size, self.eps)

    @staticmethod
    def _bank_widths(
        config: NCPQwen35V3Config, num_cross_banks: int
    ) -> tuple[int, ...]:
        """The widths of the banks a tower reads, in the order it reads them.

        A width follows from the publishing tower's depth, and the checkpoint
        states it as well; they are compared so that a checkpoint whose routers
        were trained at another width is refused rather than loaded into
        routers of the wrong size.
        """
        stated = (
            config.encoder_cross_num_sources,
            config.predictor_cross_num_sources,
        )
        depths = (config.encoder_layers, config.predictor_layers)
        widths = []
        for index in range(num_cross_banks):
            derived = bank_width(depths[index], config.cross_mudd_block_size)
            if stated[index] is not None and stated[index] != derived:
                raise ValueError(
                    f"bank {index} is {derived} sources wide by depth "
                    f"{depths[index]} but the checkpoint states "
                    f"{stated[index]}"
                )
            widths.append(derived)
        return tuple(widths)

    @staticmethod
    def block_end_count(num_layers: int, block_size: int) -> int:
        ends = len(range(block_size - 1, num_layers, block_size))
        return ends + 1 if num_layers % block_size else ends

    def first_mla_layer_name(self) -> str:
        for layer in self.layers:
            if layer.is_mla:
                # Asked of the layer rather than spelled out again: this name is
                # the key the layer registered itself under, and a second
                # spelling of it is a lookup that fails only at runtime.
                return layer.attention.prefix
        raise ValueError(f"{self.prefix} has no MLA layer to read the step from")

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        first_cross: torch.Tensor | None = None,
        second_cross: torch.Tensor | None = None,
        concept: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """The tower: rows in, the last layer's rows and the ends out.

        The banks read across are named rather than passed as one tuple. A
        compiled module takes tensors and `None`; the engine's own compiled
        bodies take nothing else, and a tuple of tensors in an argument is
        where this one's compiled pieces began receiving each other's inputs
        in the wrong order. Each tower always reads the same number -- none
        for the encoder, one for the predictor, two for the decoder -- so an
        argument that is `None` here is `None` at every step.
        """
        # This tower has rows: a step with none for it does not call it. Said
        # rather than assumed, because a compiler that cannot rule out zero
        # rows cannot make its own choices either -- it stopped once comparing
        # one tensor's size against another's, `12288*u0 > 4096*u0`, which is
        # one way round for every positive row count and the other way for
        # none at all.
        torch._check(hidden.shape[0] > 0)

        cross_banks = tuple(
            bank for bank in (first_cross, second_cross) if bank is not None
        )
        if len(cross_banks) != len(self.cross_route_groups):
            raise ValueError(
                f"{self.prefix} reads {len(self.cross_route_groups)} banks, "
                f"got {len(cross_banks)}"
            )
        streams = hidden.unsqueeze(0).expand(4, -1, -1)
        # Every self route's sources, stacked when the route reads them: this
        # tower's input, one per block end, and the output of the layer just
        # run. They were a buffer the layers wrote into, each taking a source
        # of its own, so that nothing was ever copied or stacked -- a profile
        # of a prefill step found that stacking to be its largest single piece
        # of elementwise work, 9.89 ms of 321, and the buffer took it to zero.
        #
        # A compiled body cannot have it. A tensor handed to a compiled region
        # and then written through views of itself is handed over as one flat
        # tensor holding the whole of it -- a synthetic base, which is how a
        # compiler keeps such writes straight -- and arrives as `(1720320,)`
        # where `(3, 140, 4096)` was compiled for. That holds whether the
        # buffer is allocated here or by the caller, whether the graph is cut
        # at the attention operations or not cut at all; it follows from the
        # writes, not from where the tensor comes from. So the sources are a
        # list again and the stack is back, because what a compiler gives in
        # exchange is larger than what the buffer saved: at a batch of four
        # and a context of 128 the baseline spends 5.0 ms of a step on glue
        # and other small kernels where this spends 18.1, and that is the gap
        # a compiler closes by fusing them.
        sources = [hidden]
        ends: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            raw = layer(streams, positions)
            streams = self.self_routes[index](
                torch.stack(sources + [raw], dim=0)
            )
            for bank_index, cross in enumerate(cross_banks):
                streams = self.cross_route_groups[bank_index][index](
                    raw, cross, streams
                )
            if self.concept_routes is not None:
                if concept is None:
                    raise ValueError(f"{self.prefix} injects a concept but got none")
                streams = streams + self.concept_routes[index](concept).unsqueeze(0)
            if index % self.block_size == self.block_size - 1:
                ends.append(raw)
                sources.append(raw)
        return self.final_norm(streams[3]), tuple(ends)


# The three towers are compiled, one class each. The class is what carries the
# decorator, and what a compiled module finds its compiled form by -- the
# prefix a cache is looked up under is the class name for an encoder and empty
# otherwise, so three towers of one class look in one place and read back each
# other's graphs. Three classes, three graphs, which is what they are: the
# predictor has sixteen layers against the text towers' eight, and reads one
# bank across where the decoder reads two.
#
# The engine's own models decorate the module inside the one the engine calls
# -- Qwen3.5 decorates `Qwen3_5Model`, which its `ForCausalLM` holds as
# `self.model`, and that body holds the linear attention's own splitting
# operation and returns a tensor beside a list of them.
#
# Every argument's rows are declared, all of them, because they are one
# number: the step's rows. Declaring only some left the rest a constant, and
# the compiled graph was then called with a different count and refused it --
# "expected size 2==140". An earlier attempt declared only three of the six
# and read the violation that followed as a contradiction between "equal" and
# "varies on its own"; it was not that. The buffer's rows were still a
# constant then, and writing the rows into it pinned them, which pinned
# everything equal to them in turn -- the violation said so, "specialized it
# to be a constant (140)", and the cascade is gone now that the buffer's rows
# are declared with the others. `positions` and `concept` are
# not: the body puts them together with `hidden`, so the compiler already
# knows their rows are its rows, and declaring a dimension dynamic asserts
# that it varies on its own.
_COMPILED = support_torch_compile(
    dynamic_arg_dims={
        "hidden": 0,
        "positions": 0,
        "first_cross": 0,
        "second_cross": 0,
        "concept": 0,
    },
    use_aot_compile=False,
)


@_COMPILED
class NCPEncoderTower(NCPTower):
    """The tower that reads the step's tokens and closes no chunk."""


@_COMPILED
class NCPPredictorTower(NCPTower):
    """The tower that runs on the rows whose chunks closed."""


@_COMPILED
class NCPDecoderTower(NCPTower):
    """The tower that reads the concept alongside the step's tokens."""
