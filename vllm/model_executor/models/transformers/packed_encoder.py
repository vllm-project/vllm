# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in support for HF text encoders that operate on packed full prompts."""

from abc import abstractmethod
from collections.abc import Callable
from contextvars import ContextVar
from itertools import groupby

import torch
import torch.nn.functional as F
from torch import Tensor

from vllm.model_executor.models.interfaces_base import attn_type
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .base import Base


class PackedSequences:
    """Apply a sequence-local operation to adjacent equal-length prompts in order."""

    def __init__(self, lengths: list[int]):
        self.shapes = [(len(list(group)), n) for n, group in groupby(lengths)]
        self.split_sizes = [batch * length for batch, length in self.shapes]
        self.num_tokens = sum(self.split_sizes)
        self.max_length = max(lengths)

    def map(self, op: Callable[..., Tensor], *packed: Tensor) -> Tensor:
        def apply(shape: tuple[int, int], tensors: tuple[Tensor, ...]) -> Tensor:
            if shape[0] == 1:
                return op(*tensors)
            rows = (x.reshape(*shape, *x.shape[2:]) for x in tensors)
            return op(*rows).flatten(0, 1).unsqueeze(0)

        if len(self.shapes) == 1:
            return apply(self.shapes[0], packed)
        groups = zip(*(x.split(self.split_sizes, dim=1) for x in packed))
        outputs = [apply(shape, group) for shape, group in zip(self.shapes, groups)]
        return torch.cat(outputs, dim=1)


# Some HF layers do not receive extra kwargs from the encoder forward.
PACKED_SEQUENCES = ContextVar[PackedSequences]("vllm_packed_sequences")


def _packed_model_state_cls():
    if current_platform.uses_standalone_cpu_model_runner():
        from vllm.v1.worker.cpu.model_states import default
    else:
        from vllm.v1.worker.gpu.model_states import default  # type: ignore[no-redef]

    class PackedEncoderModelState(default.DefaultModelState):
        def prepare_inputs(self, input_batch, req_states) -> dict[str, Tensor]:
            lengths = torch.from_numpy(input_batch.num_scheduled_tokens)
            return {"sequence_lengths_cpu": lengths}

    return PackedEncoderModelState


@attn_type("encoder_only")
class PackedEncoderMixin(Base):
    """Run one HF forward per packed batch; use Base unchanged on compatible models."""

    @abstractmethod
    def _adapt_for_packed_sequences(self) -> None:
        """Adapt every operation that mixes tokens to respect PACKED_SEQUENCES."""

    def _patch_config(self) -> None:
        super()._patch_config()
        self._packed_attention = self.model_config.packed_encoder_attention
        if self._packed_attention is not None:
            self.text_config._attn_implementation = self._packed_attention

    def _decorate_for_torch_compile(self) -> None:
        if self._packed_attention is None:
            super()._decorate_for_torch_compile()

    def _create_attention_instances(self, prefix: str = "") -> None:
        if self._packed_attention is None:
            return super()._create_attention_instances(prefix)
        self._adapt_for_packed_sequences()
        self.get_model_state_cls = _packed_model_state_cls
        self.get_cpu_model_state_cls = _packed_model_state_cls

    def forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: Tensor | None = None,
        *,
        sequence_lengths_cpu: Tensor | None = None,
        **kwargs,
    ) -> Tensor | IntermediateTensors:
        if self._packed_attention is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if sequence_lengths_cpu is None:  # Direct CPU calls without a model runner.
            assert positions.is_cpu
            starts = (positions == 0).nonzero().flatten()
            sequence_lengths_cpu = starts.diff(
                append=starts.new_tensor([len(positions)])
            )
        assert sequence_lengths_cpu.is_cpu
        layout = PackedSequences(sequence_lengths_cpu.tolist())
        n = layout.num_tokens
        token = PACKED_SEQUENCES.set(layout)
        try:
            hidden = super().forward(
                input_ids[:n] if input_ids is not None else None,
                positions[:n],
                intermediate_tensors,
                inputs_embeds[:n] if inputs_embeds is not None else None,
                attention_mask=positions.new_ones((1, n), dtype=torch.bool),
                **kwargs,
            )
        finally:
            PACKED_SEQUENCES.reset(token)
        assert isinstance(hidden, Tensor)
        padding = len(positions) - n
        return F.pad(hidden, (0, 0, 0, padding)) if padding else hidden
