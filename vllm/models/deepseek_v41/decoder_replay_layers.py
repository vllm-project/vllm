# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decoder-side SWA bounded replay: running the replay layers on their batch.

Once the last KV-source layer has written every row's KV, it and the layers past
it (which own only SWA KV) run on each request's last `window` rows only.
`DeepseekV41ModelState` prepares those rows as a sub-batch with attention
metadata and a forward context of its own, like a microbatch;
`DecoderReplayLayers` gathers the layer inputs by its rows, runs the layers
under that context and scatters the outputs back to batch rows. FULL graphs and
small PIECEWISE ones keep the layers on the whole batch; larger PIECEWISE graphs
break out to the replay batch, which may run in a graph of its own
(decoder_replay_cudagraph.py).
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    in_piecewise_cudagraph,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput

# A call yields a replay batch's parts in order: the rows [lo, hi) of the batch
# that a part holds and the forward context it runs under.
ReplayParts = Callable[[], Iterable[tuple[int, int, ForwardContext]]]


def aligned(t: torch.Tensor) -> torch.Tensor:
    """`t`, or a copy of it when it is a view off a 16-byte boundary: kernels are
    warmed up for aligned pointers."""
    return t.clone() if t.data_ptr() % 16 else t


@dataclass(slots=True)
class ReplayBatch:
    """One forward's replay batch; `run_graph` is set when it runs in a graph,
    `parts` when it runs a part at a time."""

    rows: torch.Tensor
    forward_context: ForwardContext
    run_graph: Callable[..., tuple[torch.Tensor, ...]] | None = None
    num_padded: int | None = None
    parts: ReplayParts | None = None


class DecoderReplayLayers:
    """Runs the replay layers on the step's replay batch.

    `run_layers` takes a batch's layer inputs and returns its per-row outputs;
    `write_batch_kv` takes them too and writes the first replay layer's KV for
    every row. `metadata_prefixes` are the attention metadata keys the layers
    read, so the replay batch builds only those. `first_swa_prefix` keys the
    first replay layer's SWA metadata, built with the batch's window starts.
    `has_early_aux` tells whether layers before the replay layers capture aux
    hidden states, which the forward holds across the replay layers.
    `finalize` takes the replay rows' hidden states and pre-mix plus the
    original token count. It may return None to leave finalization to the
    model. Otherwise the call returns `(final hidden states, None, *rest)`.
    A graph break must make the same choice at capture and replay.
    """

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        write_batch_kv: Callable[..., None],
        metadata_prefixes: set[str],
        first_swa_prefix: str,
        has_early_aux: Callable[[], bool] = lambda: False,
        finalize: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor | None]
        | None = None,
    ) -> None:
        self.window = window
        self.run_layers = run_layers
        self.write_batch_kv = write_batch_kv
        self.metadata_prefixes = metadata_prefixes
        self.first_swa_prefix = first_swa_prefix
        self.has_early_aux = has_early_aux
        self.finalize = finalize
        # Set by the model state every step; None runs the layers on the batch.
        self.replay_batch: ReplayBatch | None = None
        # Set by the model state with replay graphs: PIECEWISE model graphs of
        # this many tokens or more break out to the replay batch.
        self.trim_threshold: int | None = None
        self._break_outputs: list[torch.Tensor | None] | None = None

    def __call__(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        if self.uses_replay_batch():
            # Outside the break, so a PIECEWISE graph captures it.
            self.write_batch_kv(hidden_states, *states)
            if in_piecewise_cudagraph():
                return self._run_in_graph_break(hidden_states, *states)
        return self._run(hidden_states, *states)

    def uses_replay_batch(self) -> bool:
        """Whether this forward uses the replay batch: in a PIECEWISE graph by its
        size, fixed at capture (no replay batch is set then); else if one is set."""
        if in_piecewise_cudagraph():
            batch_descriptor = get_forward_context().batch_descriptor
            assert batch_descriptor is not None
            return self.graph_uses_replay_batch(batch_descriptor.num_tokens)
        return self.replay_batch is not None

    def graph_uses_replay_batch(self, num_tokens: int) -> bool:
        """Whether a PIECEWISE graph of `num_tokens` breaks out to the replay
        batch; capture and the model state's runtime replay batch share it."""
        return self.trim_threshold is not None and num_tokens >= self.trim_threshold

    @eager_break_during_capture
    def _run_in_graph_break(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        """A graph break: the outputs land in fixed buffers the next segment reads."""
        outputs = self._run(hidden_states, *states)
        if self.replay_batch is None and self.finalize is not None:
            # Capture runs the full batch. Match the layout of compact replay.
            final = self.finalize(outputs[0], outputs[1], outputs[0].shape[0])
            if final is not None:
                outputs = (final, None, *outputs[2:])
        if self._break_outputs is None:
            # Sized by the first call: the largest model graph is captured first.
            self._break_outputs = [
                None if out is None else torch.empty_like(out) for out in outputs
            ]
        result = []
        for buf, out in zip(self._break_outputs, outputs, strict=True):
            if out is None:
                assert buf is None
                result.append(None)
            else:
                assert buf is not None
                result.append(buf[: out.shape[0]].copy_(out))
        return tuple(result)

    def _run(
        self, hidden_states: torch.Tensor | MoEOutput, *states: torch.Tensor | None
    ) -> tuple[torch.Tensor, ...]:
        replay_batch = self.replay_batch
        if replay_batch is None:
            return self.run_layers(hidden_states, *states)
        # Replay batch steps hold more than `window` tokens: no deferred MoE finalize.
        assert isinstance(hidden_states, torch.Tensor)
        rows = replay_batch.rows
        inputs = (hidden_states, *states)
        with override_forward_context(replay_batch.forward_context):
            if replay_batch.run_graph is not None:
                row_outputs = replay_batch.run_graph(rows, inputs)
            else:
                row_inputs = [
                    None if t is None else t.index_select(0, rows) for t in inputs
                ]
                if replay_batch.num_padded is not None:
                    padding = replay_batch.num_padded - rows.numel()
                    row_inputs = [
                        None
                        if t is None
                        else torch.cat((t, t.new_zeros((padding, *t.shape[1:]))))
                        for t in row_inputs
                    ]
                if replay_batch.parts is not None:
                    row_outputs = self.run_parts(replay_batch.parts(), row_inputs)
                else:
                    row_outputs = self.run_layers(*row_inputs)
        num_rows = rows.numel()
        num_tokens = hidden_states.shape[0]
        if self.finalize is not None:
            final = self.finalize(
                row_outputs[0][:num_rows], row_outputs[1][:num_rows], num_tokens
            )
            if final is not None:
                row_outputs = (final, None, *row_outputs[2:])
        # The trimmed rows' outputs stay zero; nothing reads them: the sampler
        # reads each request's last row, which a replay batch keeps, and a
        # sliding-window drafter's context K/V of the other rows lies outside its
        # window (`ModelState.draft_context_rows`).
        return tuple(
            None
            if out is None
            else out.new_zeros((num_tokens, *out.shape[1:])).index_copy_(
                0, rows, out[:num_rows]
            )
            for out in row_outputs
        )

    def run_parts(
        self,
        parts: Iterable[tuple[int, int, ForwardContext]],
        row_inputs: Iterable[torch.Tensor | None],
    ) -> tuple[torch.Tensor, ...]:
        """Run the layers on `row_inputs`, the replay batch's layer inputs, a
        part at a time: each part runs through every layer before the next one,
        which reads the window KV it wrote."""
        row_inputs = list(row_inputs)
        outputs: tuple[torch.Tensor, ...] | None = None
        for lo, hi, forward_context in parts:
            with override_forward_context(forward_context):
                part_outputs = self.run_layers(
                    *(None if t is None else aligned(t[lo:hi]) for t in row_inputs)
                )
            if outputs is None:
                num_rows = next(t for t in row_inputs if t is not None).shape[0]
                outputs = tuple(
                    out.new_zeros((num_rows, *out.shape[1:])) for out in part_outputs
                )
            for buf, out in zip(outputs, part_outputs):
                buf[lo:hi] = out
        assert outputs is not None
        return outputs
