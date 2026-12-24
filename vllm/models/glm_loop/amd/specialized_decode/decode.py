# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step plan, slot dispatch and fail-stop of the GLM-5.4 specialized decode.

A planned step runs the attention half of every single-bank slot (the prelude, the
first loop cycle and the coda) as one launch, optionally that of the later cycles'
slots too, and optionally the FFN half of every MoE slot (attention all-reduce,
residual add, norm, router, experts, MoE all-reduce) as another. Everything else is
vLLM's own code: region damping, the final norm and, without their launches, the later
cycles' attention, the all-reduces and MLPs.

FFN launches all-reduce in-kernel: ranks that disagreed on a plan would wait on each
other until the fail-stop bound. Every predicate therefore reads host state that all
TP ranks hold alike."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
from vllm.models.common.ops.fused_allreduce_rms_norm import fused_allreduce_rms_norm

from ..attention import GlmLoopROCmLaterCycleAttention
from .spec import DecodeConfig
from .tp import Refused, tp_agree

logger = init_logger(__name__)

FAULT_MESSAGE = (
    "GLM-5.4 specialized decode: a kernel wait timed out on some rank; the step is "
    "discarded"
)


class Attention(Protocol):
    """The attention half of the slots it was built for."""

    # Sticky int32 words: nonzero once a wait expired.
    fault_words: torch.Tensor

    def bind(self, context: Any) -> None:
        """Build for the bound KV caches; cheap when nothing changed."""

    def begin_step(self, context: Any, positions: torch.Tensor) -> Any:
        """Once per forward, recorded into the graph: the launches' shared inputs."""

    def __call__(self, slot: int, inputs: Any, stream: torch.Tensor) -> torch.Tensor:
        """This rank's unreduced self_attn(input_layernorm(stream))."""

    def close(self) -> None: ...


class Ffn(Protocol):
    """The FFN half of one slot as a launch on the current stream."""

    # Sticky int32 words: nonzero on every rank once a wait expired on any.
    fault_words: torch.Tensor

    def begin_step(self) -> None:
        """Advance the hand-off epoch; once per forward, recorded into the graph."""

    def __call__(
        self,
        slot: int,
        attn_partial: torch.Tensor,
        residual: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Out = h + mlp(norm(h)), h = residual + all_reduce(attn_partial)."""

    def close(self) -> None: ...


Builder = Callable[[dict[int, Any], DecodeConfig], Any]


def step_refusal(
    context: Any,
    layer_names: Sequence[str],
    positions: torch.Tensor,
    widths: Sequence[int],
) -> str | None:
    """Why this forward runs vLLM's layers, or None for the launches."""
    rows = positions.shape[-1]
    if rows not in widths:
        return "rows"
    if positions.dtype != torch.int64:
        return "positions dtype"
    if context.ubatch_slices is not None:
        return "microbatched"
    if context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:
        return "piecewise graph"
    # Index and shared layers have one metadata builder each. The launches publish and
    # read top-k as KV slots, so their builders must describe one KV cache group.
    groups = {id(m): m for m in map(context.attn_metadata.get, layer_names)}
    if any(m is None for m in groups.values()):
        return "a layer without metadata"
    first = next(iter(groups.values()))
    for metadata in groups.values():
        if metadata.num_prefills or metadata.num_actual_tokens != rows:
            return "not a pure decode step"
        table = metadata.block_table
        if table.dtype != torch.int32 or table.ndim != 2 or table.stride(1) != 1:
            return "block table layout"
        if (
            table.data_ptr() != first.block_table.data_ptr()
            or table.shape != first.block_table.shape
            or table.stride() != first.block_table.stride()
        ):
            return "layers with different block tables"
        if metadata.req_id_per_token.shape[0] < rows:
            return "request ids"
    slots = context.slot_mapping[layer_names[0]]
    if slots.dtype != torch.int64 or slots.shape[0] < rows:
        return "slot mapping"
    return None


@dataclass(frozen=True)
class Step:
    decode: SpecializedDecode
    # Holds what the attention launches read by address until the forward ends.
    inputs: Any

    def layer(
        self,
        slot: int,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        decode = self.decode
        layer = decode.layers[slot]
        attention = slot in decode.attention_slots
        ffn = slot in decode.ffn_slots
        if not attention and not ffn:
            return layer(positions, hidden_states, residual)
        if residual is None:
            residual = hidden_states
            if not attention:
                hidden_states = layer.input_layernorm(hidden_states)
        else:
            hidden_states, residual = fused_allreduce_rms_norm(
                hidden_states, residual, layer.input_layernorm
            )
        if attention:
            # The launch norms the settled stream itself.
            partial = decode.attention(slot, self.inputs, residual)
        else:
            partial = layer.self_attn(positions=positions, hidden_states=hidden_states)
        if ffn:
            assert decode.ffn is not None
            # A fresh output for every launch: the loop keeps a cycle's input across
            # the cycle, so a reused buffer would be overwritten under it.
            out = torch.empty_like(residual)
            decode.ffn(slot, partial, residual, out)
            return out, None
        hidden_states, residual = fused_allreduce_rms_norm(
            partial, residual, layer.post_attention_layernorm
        )
        hidden_states = layer.mlp(hidden_states)
        if layer.zero_mlp_output:
            hidden_states = torch.zeros_like(hidden_states)
        return hidden_states, residual


class SpecializedDecode:
    """Built after weight loading; never replaces stock modules or parameters."""

    def __init__(
        self,
        layers: Sequence[Any],
        config: DecodeConfig,
        build_attention: Builder,
        build_ffn: Builder | None = None,
    ) -> None:
        self.layers = layers
        self.config = config
        later = {
            slot
            for slot, layer in enumerate(layers)
            if isinstance(layer.self_attn, GlmLoopROCmLaterCycleAttention)
        }
        attended = {
            slot: layer
            for slot, layer in enumerate(layers)
            if config.dual or slot not in later
        }
        moe = {
            slot: layer
            for slot, layer in enumerate(layers)
            if isinstance(layer.mlp, DeepseekV2MoE)
        }
        self.attention_slots = frozenset(attended)
        self.ffn_slots = frozenset(moe if build_ffn is not None else ())
        # The later cycles' slots write to a sliding-window KV cache group of their own:
        # each list's metadata must describe one group.
        names: dict[bool, list[str]] = {}
        for slot, layer in attended.items():
            names.setdefault(slot in later, []).append(layer.self_attn.layer_name)
        self.layer_groups = [names[key] for key in sorted(names)]
        attention: Attention | None = None
        ffn: Ffn | None = None
        try:
            with tp_agree("attention build"):
                attention = build_attention(attended, config)
            # Collective itself: every rank gets here, or none.
            if build_ffn is not None:
                with tp_agree("FFN build"):
                    ffn = build_ffn(moe, config)
        except Refused:
            if attention is not None:
                attention.close()
            raise
        assert attention is not None
        self.attention = attention
        self.ffn = ffn
        self._closed = False
        logger.info(
            "GLM-5.4 specialized decode: attention launches on %d and FFN launches on "
            "%d of %d slots, step rows %s",
            len(self.attention_slots),
            len(self.ffn_slots),
            len(layers),
            config.widths,
        )

    def plan(self, positions: torch.Tensor, rows: int) -> Step | None:
        if self._closed or not is_forward_context_available():
            return None
        context = get_forward_context()
        if not isinstance(context.attn_metadata, dict) or not isinstance(
            context.slot_mapping, dict
        ):
            return None
        # On any step with metadata: a graph of a served width may be the first such
        # forward otherwise, and nothing can be built while it is captured.
        self.attention.bind(context)
        reasons = (
            step_refusal(context, names, positions, self.config.widths)
            for names in self.layer_groups
        )
        why = next((why for why in reasons if why is not None), None)
        if positions.shape[-1] != rows or why is not None:
            if why is not None and why != "rows":
                logger.info_once(
                    "GLM-5.4 specialized decode: a %d-row step runs vLLM's layers: %s",
                    rows,
                    why,
                )
            return None
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            logger.info(
                "GLM-5.4 specialized decode: the %d-row decode graph runs attention "
                "launches on %d and FFN launches on %d of %d slots",
                rows,
                len(self.attention_slots),
                len(self.ffn_slots),
                len(self.layers),
            )
        inputs = self.attention.begin_step(context, positions)
        if self.ffn is not None:
            self.ffn.begin_step()
        return Step(self, inputs)

    def after_step(self) -> None:
        """After every forward, before logits: a device-side assert that no wait
        expired. A set word traps the GPU queue, so no token of the failed step
        reaches a client."""
        if self._closed:
            return
        for part in (self.attention, self.ffn):
            if part is not None:
                torch._assert_async((part.fault_words == 0).all(), FAULT_MESSAGE)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.attention.close()
            if self.ffn is not None:
                self.ffn.close()
