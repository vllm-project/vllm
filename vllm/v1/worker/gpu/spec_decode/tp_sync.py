# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Self

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_tp_group
from vllm.v1.worker.gpu.sample.batch_shard import get_tp_pynccl_comm
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.speculator import (
    BaseSpeculator,
    DraftModelSpeculator,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


class SpecDecodeTPSync:
    """Keep replicas on the same prefix and adaptive verification budget.

    Small differences in replicated logits can change a draw. Rank zero's
    proposal and its subsequent rejection decision must travel together.
    """

    @classmethod
    def maybe_create(cls, speculator: BaseSpeculator | None) -> Self | None:
        if (
            not isinstance(speculator, DraftModelSpeculator)
            or not speculator.requires_tp_rank_sync
        ):
            return None
        group = get_tp_group()
        if group.world_size == 1:
            return None
        return cls(
            group.device_group,
            speculator.draft_token_confidence_probs,
            get_tp_pynccl_comm(),
        )

    def __init__(
        self,
        group: dist.ProcessGroup,
        confidences: torch.Tensor,
        pynccl_comm: "PyNcclCommunicator | None" = None,
    ) -> None:
        self.group: dist.ProcessGroup = group
        self.pynccl_comm: PyNcclCommunicator | None = pynccl_comm
        self.is_source: bool = group.rank() == 0
        self.confidences = confidences
        max_num_reqs, num_speculative_steps = confidences.shape
        # Width, sampled and rejected counts, then up to K drafts plus a
        # bonus token. Collective sizes depend only on the scheduled batch,
        # even when ordinary sampling returns just one column.
        self.buffer: torch.Tensor = torch.zeros(
            (max_num_reqs, 3 + num_speculative_steps + 1),
            device=confidences.device,
            dtype=torch.int64,
        )

    def _broadcast(self, tensor: torch.Tensor) -> None:
        # Reuse the TP communicator already initialized for model collectives.
        comm = self.pynccl_comm
        if tensor.is_cuda and comm is not None and not comm.disabled:
            assert tensor.is_contiguous()
            comm.broadcast(tensor, src=0)
        else:
            dist.broadcast(tensor, group=self.group, group_src=0)

    def broadcast_sample(self, output: SamplerOutput) -> None:
        tokens = output.sampled_token_ids
        num_reqs, width = tokens.shape
        if num_reqs == 0:
            return
        rows = self.buffer[:num_reqs]
        if self.is_source:
            rows[:, 0].fill_(width)
            rows[:, 1].copy_(output.num_sampled)
            rows[:, 2].copy_(output.num_rejected)
            rows[:, 3 : 3 + width].copy_(tokens)
        self._broadcast(rows)
        if not self.is_source:
            torch.ops.aten._assert_async.msg(
                rows[0, 0] == width, "TP ranks disagree on sampler output width"
            )
            output.num_sampled.copy_(rows[:, 1])
            output.num_rejected.copy_(rows[:, 2])
            tokens.copy_(rows[:, 3 : 3 + width])

    def broadcast_drafts(self, drafts: torch.Tensor, *, adaptive: bool) -> None:
        if drafts.shape[0] == 0:
            return
        self._broadcast(drafts)
        if adaptive:
            self._broadcast(self.confidences[: drafts.shape[0]])
