# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft early exit for autoregressive drafters (draft_early_exit).

The per-step contract:

1. Adaptive verification sets the stopping threshold and its draft budget for
   the step's propose (`DraftEarlyExit.set_stop_params`).
2. The drafter's captured decode graph runs draft steps 1..k-1 in a CUDA graph
   WHILE node, and after each step `_draft_early_exit_kernel` decides on the GPU
   whether to draft the next position (`DraftEarlyExit.capture_loop`).
3. The model runner records each request's draft count with its drafts
   (`DraftEarlyExit.record_num_drafted`).
4. Verification treats the draft slots past that count as placeholders
   (`num_drafted_per_req`), and the acceptance estimator grades only the drafted
   ones (`DraftEarlyExit.graded_rejections`).
"""

import contextlib
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.cudagraph_utils import capture_while_body
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    SHARDED_ACCEPTANCE_STATS_BYTES,
)


class DraftEarlyExit:
    """The state of draft early exit and its operations, grouped by caller."""

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.max_num_reqs = max_num_reqs
        # The stopping threshold and the draft budget (see _draft_early_exit_kernel).
        # Until adaptive verification first sets them, a zero threshold drafts
        # every position.
        self.stop_params = torch.tensor(
            [0.0, max_num_reqs * num_speculative_steps],
            dtype=torch.float32,
            device=device,
        )
        # Draft positions the last propose produced, and per request, those of the
        # propose that made its current drafts (see record_num_drafted).
        self.num_drafted = torch.zeros((), dtype=torch.int32, device=device)
        self.num_drafted_per_req = torch.full(
            (max_num_reqs,), num_speculative_steps, dtype=torch.int32, device=device
        )
        self._continue = torch.ones((), dtype=torch.bool, device=device)
        self._positions = torch.arange(num_speculative_steps, device=device)

    # Adaptive verification.

    def set_stop_params(self, threshold: float, budget: int) -> None:
        """Sets the stopping threshold and the draft budget of this step's
        propose."""
        async_tensor_h2d(
            np.array([threshold, budget], dtype=np.float32), out=self.stop_params
        )

    # Drafter.

    @staticmethod
    def validate(
        *,
        fused_full_decode_graphs: bool,
        has_acceptance_estimator: bool,
        advances_draft_positions: bool,
    ) -> None:
        """The loop runs only in FULL CUDA graphs of the fused draft decode."""
        if not fused_full_decode_graphs:
            raise ValueError(
                "draft_early_exit needs FULL CUDA graphs for draft decodes, with "
                "attention backends that update draft decode metadata in place."
            )
        if not has_acceptance_estimator:
            raise ValueError(
                "draft_early_exit needs the acceptance estimator of adaptive "
                "verification to score each draft."
            )
        if not advances_draft_positions:
            raise ValueError(
                "draft_early_exit needs draft steps that advance their positions."
            )

    def capture_collectives(
        self, model: nn.Module, vllm_config: VllmConfig, default_vocab_size: int
    ) -> contextlib.AbstractContextManager:
        """For capturing the decode graphs: gathers the draft logits through
        symmetric memory, since a conditional node's body may hold no NCCL launch
        (NCCL's default graph mixing adds event nodes)."""
        tp_group = get_tp_group()
        if tp_group.world_size == 1:
            return contextlib.nullcontext()
        from vllm.distributed.device_communicators.cuda_communicator import (
            CudaCommunicator,
        )

        # The largest decode batch's logits span the LM head's padded vocabulary,
        # in the head_dtype of the config the drafter is built under.
        vocab_size = max(
            (
                module.num_embeddings_padded
                for module in model.modules()
                if isinstance(module, ParallelLMHead)
            ),
            default=default_vocab_size,
        )
        logits_bytes = vllm_config.model_config.head_dtype.itemsize
        communicator = tp_group.device_communicator
        assert isinstance(communicator, CudaCommunicator)
        # The conditional graph can also gather a compact record from each TP
        # rank. Keep capacity for it even for very small vocabularies.
        max_row_bytes = max(
            vocab_size * logits_bytes,
            SHARDED_ACCEPTANCE_STATS_BYTES * tp_group.world_size,
        )
        return communicator.symm_mem_all_gather(self.max_num_reqs * max_row_bytes)

    def begin_propose(self, num_speculative_steps: int) -> None:
        # A captured decode graph overwrites it when it stops early.
        self.num_drafted.fill_(num_speculative_steps)

    def capture_loop(
        self,
        draft_step: Callable[[], None],
        *,
        current_draft_step: torch.Tensor,
        confidences: torch.Tensor,
        draft_tokens: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_speculative_steps: int,
    ) -> None:
        """Captures draft steps 1..k-1 as one CUDA graph WHILE node.

        `draft_step` captures one draft step for the whole batch. It reads the
        step index (`current_draft_step`), positions and attention metadata from
        device buffers, so a single capture serves every iteration.
        `confidences`, `draft_tokens` and `idx_mapping` are the drafter's buffers.
        On exit, num_drafted holds the number of draft positions this propose
        produced.
        """
        current_draft_step.fill_(1)
        self._decide(
            current_draft_step,
            confidences,
            idx_mapping,
            num_reqs,
            num_speculative_steps,
            advance=False,
        )
        with capture_while_body(self._continue):
            draft_step()
            self._decide(
                current_draft_step,
                confidences,
                idx_mapping,
                num_reqs,
                num_speculative_steps,
                advance=True,
            )

        self.num_drafted.copy_(current_draft_step)
        # Skipped positions still hold an earlier propose's confidences, and draft
        # tokens that may be -1 (a propose that drafted nothing, as with
        # skip_drafts). Verification treats their slots as placeholders, but the
        # target still reads their tokens, so they must be valid token ids.
        skipped = self._positions >= current_draft_step
        confidences[:num_reqs].masked_fill_(skipped, 0.0)
        draft_tokens[:num_reqs].masked_fill_(skipped, 0)

    def _decide(
        self,
        current_draft_step: torch.Tensor,
        confidences: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        num_speculative_steps: int,
        advance: bool,
    ) -> None:
        """Sets _continue on the GPU (see _draft_early_exit_kernel); with
        `advance`, first counts the draft step that just ran in
        `current_draft_step`."""
        block_r = triton.next_power_of_2(num_reqs)
        block_k = triton.next_power_of_2(num_speculative_steps)
        _draft_early_exit_kernel[(1,)](
            self._continue,
            current_draft_step,
            self.stop_params,
            confidences,
            confidences.stride(0),
            idx_mapping,
            num_reqs,
            num_speculative_steps,
            ADVANCE=advance,
            BLOCK_R=block_r,
            BLOCK_K=block_k,
            num_warps=8 if block_r * block_k >= 4096 else 4,
        )

    # Model runner, verification and grading.

    def record_num_drafted(
        self, idx_mapping: torch.Tensor, num_speculative_tokens: int
    ) -> None:
        """Stores the draft count of the propose that just ran with each request's
        drafts. Verification treats the draft slots past it as placeholders."""
        if num_speculative_tokens > 1:
            self.num_drafted_per_req[idx_mapping] = self.num_drafted
        else:
            # Assigning a Python scalar via advanced indexing would synchronize.
            self.num_drafted_per_req.index_fill_(0, idx_mapping, num_speculative_tokens)

    def clamp_num_drafted(
        self, num_drafted: torch.Tensor, idx_mapping: torch.Tensor
    ) -> torch.Tensor:
        """`num_drafted` capped at each request's draft count: slots past an early
        drafting stop keep older draft tokens."""
        return torch.minimum(
            num_drafted, self.num_drafted_per_req[idx_mapping].to(num_drafted.dtype)
        )

    def graded_rejections(
        self,
        num_rejected: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_bonus_tokens: int,
        idx_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """`num_rejected` for the acceptance estimator, which grades only the
        drafts the drafter made."""
        return rejections_of_drafted(
            num_rejected,
            cu_num_logits,
            num_bonus_tokens,
            self.num_drafted_per_req[idx_mapping],
        )


def rejections_of_drafted(
    num_rejected: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_bonus_tokens: int,
    req_num_drafted: torch.Tensor,
) -> torch.Tensor:
    """`num_rejected` without the placeholder slots verified past the drafts the
    drafter made. Verification stops at the first placeholder, so all of them
    count as rejected."""
    num_verified = cu_num_logits[1:] - cu_num_logits[:-1] - num_bonus_tokens
    num_skipped = (num_verified - req_num_drafted).clamp_min(0)
    return (num_rejected - num_skipped).clamp_min(0)


@triton.jit
def _draft_early_exit_kernel(
    continue_ptr,
    current_draft_step_ptr,
    # [2]: threshold, budget
    params_ptr,
    confidence_ptr,
    confidence_stride,
    idx_mapping_ptr,
    num_reqs,
    num_speculative_steps,
    ADVANCE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Whether to draft position j, with positions 0..j-1 drafted (j is the
    current draft step).

    A request's survival probability at j-1, the product of its confidences at
    0..j-1, times its confidence at j-1 predicts its survival at j. Adaptive
    verification admits the `budget` drafts with the highest survivals, so a
    draft at j adds only what its survival exceeds the edge by: the budget-th
    highest survival among the positions drafted so far, or 0 while there are
    fewer. Drafting j pays for itself if the batch's sum of these gains is at
    least `threshold`. A position must also be left, and a budget above 0.

    CUDA graph padding rows (idx_mapping < 0) have unwritten, possibly NaN,
    confidences and are selected away; a NaN from a real row keeps drafting.
    """
    step = tl.load(current_draft_step_ptr)
    if ADVANCE:
        step += 1
        tl.store(current_draft_step_ptr, step)
    threshold = tl.load(params_ptr)
    budget = tl.load(params_ptr + 1).to(tl.int32)

    rows = tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_K)
    is_real = tl.load(idx_mapping_ptr + rows, mask=rows < num_reqs, other=-1) >= 0
    drafted = is_real[:, None] & (cols[None, :] < step)
    confidences = tl.load(
        confidence_ptr + rows[:, None] * confidence_stride + cols[None, :],
        mask=drafted,
        other=1.0,
    )
    survival = tl.cumprod(confidences, axis=1)
    newest = cols[None, :] == step - 1
    predicted = tl.sum(tl.where(newest, survival * confidences, 0.0), axis=1)

    # Survival probabilities are non-negative, so their float bits order like
    # the values, as in adaptive verification's ranking; undrafted slots rank
    # last.
    bits = tl.where(drafted, survival.to(tl.int32, bitcast=True), -1)
    num_drafted = tl.sum(drafted.to(tl.int32))
    edge = 0.0
    if (budget > 0) & (budget <= num_drafted):
        # Binary search the largest survival that budget drafts reach.
        lo = 0
        hi = 0x3F800000  # 1.0
        while lo < hi:
            mid = lo + (hi - lo + 1) // 2
            if tl.sum((bits >= mid).to(tl.int32)) >= budget:
                lo = mid
            else:
                hi = mid - 1
        edge = tl.cast(lo, tl.float32, bitcast=True)
    over_edge = tl.maximum(predicted - edge, 0.0, propagate_nan=tl.PropagateNan.ALL)
    gain = tl.sum(tl.where(is_real, over_edge, 0.0))
    keep = (step < num_speculative_steps) & (budget > 0) & ~(gain < threshold)
    tl.store(continue_ptr, keep)
