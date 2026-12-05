# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in support for HF text encoders that operate on packed full prompts."""

from abc import abstractmethod
from collections.abc import Callable
from contextvars import ContextVar

import torch
import torch.nn.functional as F
from torch import Tensor

from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.interfaces_base import attn_type
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from .base import Base


class PackedSequences:
    """Apply a sequence-local operation to adjacent equal-length prompts in order."""

    def __init__(self, lengths: Tensor):
        assert lengths.is_cpu
        widths, counts = lengths.unique_consecutive(return_counts=True)
        self.counts = counts.tolist()
        self.split_sizes = (widths * counts).tolist()
        self.max_length = int(widths.max())

    def map(self, op: Callable[..., Tensor], *packed: Tensor) -> Tensor:
        def apply(count: int, tensors: tuple[Tensor, ...]) -> Tensor:
            if count == 1:
                return op(*tensors)
            rows = (x.reshape(count, -1, *x.shape[2:]) for x in tensors)
            return op(*rows).flatten(0, 1).unsqueeze(0)

        if len(self.counts) == 1:
            return apply(self.counts[0], packed)
        groups = zip(*(x.split(self.split_sizes, dim=1) for x in packed))
        return torch.cat([apply(n, xs) for n, xs in zip(self.counts, groups)], dim=1)


# Some HF layers do not receive extra kwargs from the encoder forward.
PACKED_SEQUENCES = ContextVar[PackedSequences]("vllm_packed_sequences")


def _packed_model_state_cls():
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    class PackedEncoderModelState(DefaultModelState):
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
        if self.model_config.is_submodel_config:
            raise ValueError("Packed encoder adapters cannot be used as submodels")
        impl = self.text_config._attn_implementation
        super()._patch_config()
        self.text_config._attn_implementation = impl
        self._uses_packed_attention = impl != "vllm"

    def _decorate_for_torch_compile(self) -> None:
        if not self._uses_packed_attention:
            super()._decorate_for_torch_compile()

    def _create_attention_instances(self, prefix: str = "") -> None:
        if not self._uses_packed_attention:
            return super()._create_attention_instances(prefix)
        self._adapt_for_packed_sequences()
        if not current_platform.uses_standalone_cpu_model_runner():
            self.get_model_state_cls = _packed_model_state_cls

    def _cpu_sequence_lengths(self, positions: Tensor) -> Tensor:
        assert positions.is_cpu
        n = len(positions)
        (starts,) = torch.where(positions == 0)
        num_reqs = self.vllm_config.scheduler_config.max_num_seqs
        if (
            len(starts) == n > num_reqs
            and is_forward_context_available()
            and get_forward_context().attn_metadata is None
        ):
            # The standalone CPU runner zeros all positions during memory profiling.
            length, extra = divmod(n, num_reqs)
            return length + (torch.arange(num_reqs, device="cpu") >= num_reqs - extra)
        return starts.diff(append=starts.new_tensor([n]))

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
        if not self._uses_packed_attention:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if sequence_lengths_cpu is None:
            sequence_lengths_cpu = self._cpu_sequence_lengths(positions)
        layout = PackedSequences(sequence_lengths_cpu)
        n = sum(layout.split_sizes)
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
