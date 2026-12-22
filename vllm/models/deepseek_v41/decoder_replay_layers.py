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

from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    in_piecewise_cudagraph,
    override_forward_context,
)
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)


@dataclass(slots=True)
class ReplayBatch:
    """One forward's replay batch; `run_graph` is set when it runs in a graph."""

    rows: torch.Tensor
    forward_context: ForwardContext
    run_graph: Callable[..., tuple[torch.Tensor, ...]] | None = None
    num_padded: int | None = None


class DecoderReplayLayers:
    """Runs the replay layers on the step's replay batch.

    `run_layers` takes a batch's layer inputs and returns its per-row outputs;
    `write_batch_kv` takes them too and writes the first replay layer's KV for
    every row. `metadata_prefixes` are the attention metadata keys the layers
    read, so the replay batch builds only those. `first_swa_prefix` keys the
    first replay layer's SWA metadata, built with the batch's window starts.
    `has_early_aux` tells whether layers before the replay layers capture aux
    hidden states, which the forward holds across the replay layers.
    """

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        write_batch_kv: Callable[..., None],
        metadata_prefixes: set[str],
        first_swa_prefix: str,
        has_early_aux: Callable[[], bool] = lambda: False,
        use_sequence_parallel: bool = False,
    ) -> None:
        self.window = window
        self.run_layers = run_layers
        self.write_batch_kv = write_batch_kv
        self.metadata_prefixes = metadata_prefixes
        self.first_swa_prefix = first_swa_prefix
        self.has_early_aux = has_early_aux
        self.use_sequence_parallel = use_sequence_parallel
        # Set by the model state every step; None runs the layers on the batch.
        self.replay_batch: ReplayBatch | None = None
        # Set by the model state with replay graphs: PIECEWISE model graphs of
        # this many tokens or more break out to the replay batch.
        self.trim_threshold: int | None = None
        self._break_outputs: list[torch.Tensor] | None = None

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
        if self._break_outputs is None:
            # Sized by the first call: the largest model graph is captured first.
            self._break_outputs = [torch.empty_like(out) for out in outputs]
        return tuple(
            buf[: out.shape[0]].copy_(out)
            for buf, out in zip(self._break_outputs, outputs)
        )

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
        if self.use_sequence_parallel:
            return self._run_sequence_parallel(replay_batch, rows, inputs)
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
                row_outputs = self.run_layers(*row_inputs)
        # The trimmed rows' outputs stay zero; nothing reads them.
        num_tokens = hidden_states.shape[0]
        return tuple(
            out.new_zeros((num_tokens, *out.shape[1:])).index_copy_(
                0, rows, out[: rows.numel()]
            )
            for out in row_outputs
        )

    def _run_sequence_parallel(
        self,
        replay_batch: ReplayBatch,
        rows: torch.Tensor,
        inputs: tuple[torch.Tensor | None, ...],
    ) -> tuple[torch.Tensor, ...]:
        """Run the replay layers when hidden/mHC states are TP-sharded.

        `inputs` is `(hidden_states, positions, input_ids, ...)`; `positions`
        and `input_ids` are unsharded, while all other tensors are TP-sharded.
        """
        assert replay_batch.run_graph is None
        hidden_states = inputs[0]
        positions = inputs[1]
        assert hidden_states is not None and positions is not None
        full_num_tokens = positions.shape[0]
        sp_chunk = hidden_states.shape[0]
        tp_start = get_tensor_model_parallel_rank() * sp_chunk
        tp_end = min(tp_start + sp_chunk, full_num_tokens)
        owned = (rows >= tp_start) & (rows < tp_end)
        local_rows = (rows - tp_start).clamp(0, max(sp_chunk - 1, 0))

        row_inputs: list[torch.Tensor | None] = []
        for idx, t in enumerate(inputs):
            if t is None:
                row_inputs.append(None)
            elif idx in (1, 2):
                row_inputs.append(t.index_select(0, rows))
            else:
                mask = owned.view(-1, *([1] * (t.ndim - 1)))
                gathered = torch.where(mask, t.index_select(0, local_rows), 0)
                if rows.numel() > 0:
                    gathered = tensor_model_parallel_all_reduce(gathered)
                row_inputs.append(gathered)

        if replay_batch.num_padded is not None:
            padding = replay_batch.num_padded - rows.numel()
            if padding > 0:
                row_inputs = [
                    None
                    if t is None
                    else torch.cat((t, t.new_zeros((padding, *t.shape[1:]))))
                    for t in row_inputs
                ]

        row_positions = row_inputs[1]
        assert row_positions is not None
        sp_inputs = [
            t if (t is None or idx == 1) else sp_shard(t)
            for idx, t in enumerate(row_inputs)
        ]
        fc = replay_batch.forward_context
        if envs.VLLM_MOE_SKIP_PADDING:
            fc = replace(fc, is_padding=sp_padding_mask(fc.is_padding, row_positions))
        with override_forward_context(fc):
            row_outputs = self.run_layers(*sp_inputs)

        # Outputs 0..1 (hidden_states, pre_mix) are TP-sharded; any trailing
        # late aux hidden states (idx >= 2) are already unsharded.
        if rows.numel() == 0:
            return tuple(
                out.new_zeros(
                    (sp_chunk if idx < 2 else full_num_tokens, *out.shape[1:])
                )
                for idx, out in enumerate(row_outputs)
            )
        # Sentinel slot sp_chunk absorbs unowned rows without GPU->CPU sync.
        dst = torch.where(owned, rows - tp_start, sp_chunk)
        results: list[torch.Tensor] = []
        for idx, out in enumerate(row_outputs):
            if idx < 2:
                gathered_out = sp_all_gather(out)[: rows.numel()]
                scattered = out.new_zeros((sp_chunk + 1, *out.shape[1:])).index_copy_(
                    0, dst, gathered_out
                )[:sp_chunk]
            else:
                scattered = out.new_zeros(
                    (full_num_tokens, *out.shape[1:])
                ).index_copy_(0, rows, out[: rows.numel()])
            results.append(scattered)
        return tuple(results)
