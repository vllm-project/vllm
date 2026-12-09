# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded staging storage for PP sends that overlap the next forward."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import Handle
    from vllm.distributed.pp_transport import IntermediateTensorSpec


class BufferedPPSender:
    def __init__(
        self,
        device: torch.device,
        specs: dict[str, "IntermediateTensorSpec"],
        max_num_tokens: int,
        tp_size: int,
    ) -> None:
        from vllm.utils.math_utils import cdiv

        self.stream = torch.cuda.Stream(device=device)
        # Reserve storage before the worker profiles memory for the KV cache.
        self.buffers = [
            {
                key: torch.empty(
                    (
                        cdiv(max_num_tokens, tp_size)
                        if spec.sequence_parallel
                        else max_num_tokens,
                        *spec.row_shape,
                    ),
                    dtype=spec.dtype,
                    device=device,
                ).view(-1)
                for key, spec in specs.items()
            }
            for _ in range(2)
        ]
        self.done = [torch.cuda.Event(), torch.cuda.Event()]
        self.slot = 0

    def send(
        self,
        tensors: dict[str, torch.Tensor],
        submit: Callable[[dict[str, torch.Tensor]], list["Handle"]],
    ) -> None:
        slot = self.slot
        producer = torch.cuda.current_stream(self.stream.device)
        producer.wait_event(self.done[slot])
        buffers = self.buffers[slot]
        staged = {}
        for key, tensor in tensors.items():
            buffer = buffers.get(key)
            if (
                buffer is None
                or buffer.numel() < tensor.numel()
                or buffer.dtype != tensor.dtype
                or buffer.device != tensor.device
            ):
                buffer = buffers[key] = torch.empty(
                    tensor.numel(), dtype=tensor.dtype, device=tensor.device
                )
            staged[key] = buffer[: tensor.numel()].view(tensor.shape)
            staged[key].copy_(tensor)
        self.stream.wait_stream(producer)
        with torch.cuda.stream(self.stream):
            # Metadata is retained and reaped by GroupCoordinator.
            for work in submit(staged)[1:]:
                work.wait()
            self.done[slot].record(self.stream)
        self.slot = 1 - slot

    def drain(self) -> None:
        self.stream.synchronize()
        for buffers in self.buffers:
            buffers.clear()
