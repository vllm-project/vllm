# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The recurrent half of a minGRU activation monitor.

The engine exports `gelu(feature(norm(residual)))` for every position (see
`FeatureProbe`); this module turns those features into scores. The rounding
follows the in-engine reference: an FP64 recurrence whose state is stored as
FP32 between chunks, an FP32 readout and a trailing mean over `pool_window`
positions.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


@dataclass
class MinGRUState:
    """A sequence's state after its first `num_positions` positions."""

    # [memory_size] float32
    memory: torch.Tensor
    # [pool_window - 1, num_outputs] float32 raw readouts, oldest first
    history: torch.Tensor
    num_positions: int = 0


class MinGRURecurrence:
    """Scores feature chunks of independent sequences on the CPU."""

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        compute_dtype: torch.dtype,
        epsilon: float,
        pool_window: int,
    ) -> None:
        self.norm_weight = tensors["memory.input_norm.weight"].float()
        self.gate_weight = tensors["memory.gate.weight"].float()
        self.gate_bias = tensors["memory.gate.bias"].float()
        self.candidate_weight = tensors["memory.candidate.weight"].float()
        self.candidate_bias = tensors["memory.candidate.bias"].float()
        self.readout_weight = tensors["readout.weight"].float()
        self.readout_bias = tensors["readout.bias"].float()
        self.compute_dtype = compute_dtype
        self.epsilon = epsilon
        self.pool_window = pool_window
        self.memory_size, self.feature_size = self.gate_weight.shape
        self.num_outputs = self.readout_weight.shape[0]

    def initial_state(self) -> MinGRUState:
        return MinGRUState(
            memory=torch.zeros(self.memory_size),
            history=torch.zeros(self.pool_window - 1, self.num_outputs),
        )

    def scan(self, features: torch.Tensor, state: MinGRUState) -> torch.Tensor:
        """Advance `state` over `[num_rows, feature_size]` features and return
        `[num_rows, num_outputs]` float32 scores, one per position."""
        return self.scan_batch([features], [state])[0]

    @torch.inference_mode()
    def scan_batch(
        self, chunks: list[torch.Tensor], states: list[MinGRUState]
    ) -> list[torch.Tensor]:
        """Advance each sequence's state over its chunk of features.

        The projections run once over all rows, and the recurrence runs in
        closed form over the chunks padded to a common length, so the cost
        does not depend on Python-level iteration over positions. Padding goes
        after each chunk's rows and leaves their values unchanged.
        """
        lengths = [len(chunk) for chunk in chunks]
        normalized = (
            F.rms_norm(
                torch.cat(chunks).float(),
                (self.feature_size,),
                self.norm_weight,
                self.epsilon,
            )
            .to(self.compute_dtype)
            .float()
        )
        gates = F.linear(normalized, self.gate_weight, self.gate_bias).double()
        candidates = F.linear(
            normalized, self.candidate_weight, self.candidate_bias
        ).double()
        # h_t = (1 - z_t) h_{t-1} + z_t g(c_t), with z_t = sigmoid(gate) and
        # g the positive candidate activation, evaluated in log space.
        log_candidate = torch.where(
            candidates >= 0,
            (candidates.clamp_min(0) + 0.5).log(),
            -F.softplus(-candidates),
        )
        decay = pad_sequence(
            (-F.softplus(gates)).split(lengths), batch_first=True, padding_value=0
        )
        write = pad_sequence(
            (-F.softplus(-gates) + log_candidate).split(lengths),
            batch_first=True,
            padding_value=float("-inf"),
        )
        initial = torch.stack([state.memory for state in states]).double()
        prefix = decay.cumsum(dim=1)
        memory = (
            prefix.exp() * initial[:, None]
            + (prefix + torch.logcumsumexp(write - prefix, dim=1)).exp()
        ).float()
        raw = F.linear(memory, self.readout_weight) + self.readout_bias

        scores = []
        for i, (length, state) in enumerate(zip(lengths, states)):
            if length == 0:
                scores.append(raw.new_zeros(0, self.num_outputs))
                continue
            scores.append(self._pool(raw[i, :length], state))
            state.memory = memory[i, length - 1].clone()
            state.num_positions += length
        return scores

    def _pool(self, raw: torch.Tensor, state: MinGRUState) -> torch.Tensor:
        """Trailing mean over `pool_window` positions; updates the history."""
        window = self.pool_window
        if window == 1:
            return raw.clone()
        combined = torch.cat((state.history, raw))
        totals = combined.unfold(0, window, 1).sum(dim=-1)
        positions = torch.arange(1, len(raw) + 1) + state.num_positions
        state.history = combined[len(combined) - (window - 1) :].clone()
        return totals / positions.clamp_max(window).unsqueeze(1)
