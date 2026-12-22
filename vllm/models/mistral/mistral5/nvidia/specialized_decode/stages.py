# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The stage interfaces of the Mistral 5 specialized decode.

The executors (`runtime/`) run every decode step as a chain of stages. `stock.py`
implements each one with the stock modules; `policy.py` names the other
implementations and the row counts that run them. A stage works with stock
neighbours on both sides.

Notation: R rows (tokens) of the step, H hidden size (Nano 3072, Flash 5632). The
linears are MXFP8 on Nano and BF16 on Flash; the routed experts are MXFP4 on both.

    target, per block (R = 4 per request)   draft (R = 4 per request, then 1)
      moe.start                             draft_input
      gdp | attention                       draft_boundary (input norm, shortcut norm)
      (stock wide-residual write and read)  moe.start
      moe | (stock dense FFN)               attention
      (stock wide-residual write and read)  draft_boundary (FFN norm)
                                            moe
                                            draft_boundary (final norm)

TP contract: every sublayer returns this rank's TP-partial sum, and what follows it
reduces it (at TP1 the partial is the result). `SublayerOutput.replicated` is already
reduced and is added after the reduction.

Stages run inside a CUDA graph capture: no host reads of GPU values, no compiles or
persistent allocations outside `prepare`, and only decisions that every TP rank makes
alike.
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch
from torch import nn

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

if TYPE_CHECKING:
    from vllm.model_executor.layers.layernorm import RMSNorm

    from ..gdp import MistralGDPAttention
    from ..moe import MistralLatentMoE
    from ..mtp import Mistral5MTPModel
    from ..sparse_mqa import MistralSparseMQAAttention
    from . import DecodeConfig


class SublayerOutput(NamedTuple):
    partial: torch.Tensor  # [R, H] BF16, TP-partial
    replicated: torch.Tensor | None = None  # [R, H] BF16, alike on every rank


class Read(NamedTuple):
    """One normalized read, the input of a sublayer."""

    # [R, H] BF16; None if the read asked for MXFP8 only (`store_normed=False`).
    normed: torch.Tensor | None
    # What the read's `linear` takes: MXFP8 (E4M3 [R, H] and E8M0 scales in the
    # F8_128x4 layout) if it is an MXFP8 linear, else `normed`.
    linear_input: torch.Tensor | QuantizedActivation


class DraftRead(NamedTuple):
    norm: "RMSNorm"
    linear: nn.Module | None = None  # the linear that `Read.linear_input` feeds
    store_normed: bool = True


class Step(NamedTuple):
    """A planned step. Its fields are host state that every TP rank shares."""

    # R at the start of the step, with the graph's padding. Not a request count: a draft
    # step has 4 rows or 1 per request.
    rows: int
    metadata: dict[str, Any]  # attention metadata by layer name


class Stage(ABC):
    """One implementation of one stage, for every module that runs it in the target
    and the draft, so that kernels compile once."""

    name: ClassVar[str]

    def __init__(self, modules: Sequence[nn.Module], config: "DecodeConfig") -> None:
        """`modules`: every module the executors will call the stage with, the target's
        first. Weights are loaded and processed."""
        self.modules = modules
        self.config = config

    def supports(self, rows: int) -> bool:
        """Whether this implementation runs `rows` rows; the stock one does if not."""
        return True

    def prepare(self, rows: Sequence[int]) -> None:  # noqa: B027
        """Compile and allocate for `rows` (the captured row counts that the policy
        gives this implementation), before memory profiling. The only place that may
        compile. It may move weights, so it runs before any capture. Collective over the
        TP group if the stage is."""


class GdpStage(Stage):
    """wqkv_gate, conv, decay / beta, delta rule, output norm and gate, o_proj."""

    name = "gdp"

    @abstractmethod
    def __call__(
        self, step: Step, attn: "MistralGDPAttention", read: Read
    ) -> torch.Tensor:
        """`read.linear_input` feeds wqkv_gate. Updates the conv and recurrent states.
        Returns the partial [R, H] BF16."""


class AttentionStage(Stage):
    """The DSA indexer, qkv_proj, KV-cache write, sparse MQA and o_proj."""

    name = "attention"

    @abstractmethod
    def __call__(
        self, step: Step, attn: "MistralSparseMQAAttention", read: Read
    ) -> torch.Tensor:
        """`read.normed` feeds the indexer and `read.linear_input` qkv_proj. Returns the
        partial [R, H] BF16."""


class MoeStage(Stage):
    """Router, latent down-projection, routed experts, latent norm, up-projection and
    the shared experts."""

    name = "moe"

    def start(self, mlp: "MistralLatentMoE", shortcut: Read) -> Any:
        """Called as soon as the shortcut read is there, before the block's GDP or
        attention, so the routed branch may run beside them. `shortcut.normed` feeds the
        router and `shortcut.linear_input` the down-projection. Returns `started`."""
        return shortcut

    @abstractmethod
    def __call__(
        self, mlp: "MistralLatentMoE", ffn: Read, started: Any
    ) -> SublayerOutput:
        """`ffn.linear_input` feeds shared_experts.w1. Returns the shared experts'
        partial and the routed experts' replicated output (their latent output is
        reduced inside the stage)."""


class DraftInputStage(Stage):
    """Embedding, norm_e / norm_h and eagle_linear."""

    name = "draft_input"

    @abstractmethod
    def __call__(
        self,
        model: "Mistral5MTPModel",
        input_ids: torch.Tensor,  # [R]
        inputs_embeds: torch.Tensor | None,  # [R, H] BF16, instead of input_ids
        hidden_states: torch.Tensor,  # [R, H] BF16
    ) -> torch.Tensor:
        """The partial [R, H] BF16."""


class DraftBoundaryStage(Stage):
    """TP all-reduce, residual add and RMSNorms of the draft's single stream."""

    name = "draft_boundary"

    @abstractmethod
    def __call__(
        self,
        model: "Mistral5MTPModel",
        output: SublayerOutput,
        residual: torch.Tensor | None,  # [R, H] BF16, None before the first layer
        reads: tuple[DraftRead, ...],
    ) -> tuple[torch.Tensor, tuple[Read, ...]]:
        """The new residual [R, H] BF16 and its reads."""


STAGES: tuple[type[Stage], ...] = (
    GdpStage,
    AttentionStage,
    MoeStage,
    DraftInputStage,
    DraftBoundaryStage,
)
