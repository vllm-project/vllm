# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

import torch
import torch.nn.functional as F

from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import (
    GroupCoordinator,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.layers.vocab_parallel_exchange import return_vocab_columns
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

logger = init_logger(__name__)


@cache
def _flashinfer_topk() -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """FlashInfer's radix top-k, or None for torch.topk.

    The top-k spans the vocabulary, where the radix kernel is about twice
    torch.topk.
    """
    if not current_platform.is_cuda():
        return None
    if not has_flashinfer():
        logger.info_once(
            "flashinfer is unavailable; vocab-parallel top-k uses torch.topk, "
            "at roughly half the speed."
        )
        return None
    from flashinfer import top_k

    return top_k


def _topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    impl = _flashinfer_topk()
    if impl is None or not scores.is_cuda:
        return torch.topk(scores, k, dim=-1)
    return impl(scores, k, sorted=True, deterministic=True)


_step_lmhead_capacity: ContextVar[int | None] = ContextVar(
    "step_lmhead_capacity", default=None
)


def get_lmhead_step_capacity() -> int | None:
    """The agreed projection row count, also used by draft candidate lookups."""
    return _step_lmhead_capacity.get()


@contextmanager
def lmhead_step_capacity_context(capacity: int | None):
    """Publish the DP-agreed LM-head row count for the current step."""
    token = _step_lmhead_capacity.set(capacity)
    try:
        yield
    finally:
        _step_lmhead_capacity.reset(token)


def _all_gather(lm_head: VocabParallelEmbedding, x: torch.Tensor) -> torch.Tensor:
    """Concatenate `x`'s last dim across the ranks that shard `lm_head`."""
    parallel_group: GroupCoordinator | None = getattr(lm_head, "parallel_group", None)
    if parallel_group is not None:
        return parallel_group.all_gather(x.contiguous(), dim=-1)
    return tensor_model_parallel_all_gather(x, dim=-1)


def _select_candidates(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if not logits.shape[0]:
        # An idle DP rank still exchanges its shard, but has no local selection
        # to launch. Some accelerator top-k kernels reject a zero-row input.
        shape = (0, k)
        return logits.new_empty(shape), logits.new_empty(shape, dtype=torch.long)
    if k == 1:
        # max breaks ties by first index, as does argmax on the full vocabulary.
        return logits.max(dim=-1, keepdim=True)
    return _topk(logits, k)


def _return_vocab_columns(
    lm_head: VocabParallelEmbedding, columns: torch.Tensor, rows: int
) -> torch.Tensor:
    assert lm_head.parallel_group is not None
    return return_vocab_columns(
        columns,
        rows,
        lm_head.parallel_group,
        lm_head.dp_group,
        lm_head.pcp_tp_group,
        graph=is_forward_context_available()
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE,
    )


# --8<-- [start:logits_processor]
@PluggableLayer.register("logits_processor")
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """Args:
        scale: A scaling factor to apply to the logits.

        """
        super().__init__()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()
        # Dtype of the lm_head projection. Defaults to the model dtype; an
        # fp32 head (via `--hf-overrides '{"head_dtype": "float32"}'`) is
        # required for RL training-inference consistency.
        model_config = get_current_vllm_config().model_config
        self.head_dtype = model_config.head_dtype if model_config is not None else None
        # Whether a quantized head may compute in its own dtype and be cast to
        # head_dtype. Only for drafters, whose logits need not be exact.
        self.allow_quantized_head = False

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(
                hidden_states, lm_head, embedding_bias, skip_gather
            )
        if logits is not None:
            if self.soft_cap is not None:
                # In place unless the caller owns the logits, so that no second
                # logits-sized tensor is live.
                if self.logits_as_input:
                    logits = logits / self.soft_cap
                else:
                    logits.div_(self.soft_cap)
                logits.tanh_().mul_(self.soft_cap)

            if self.scale != 1.0:
                logits *= self.scale
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _apply_head(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project hidden states through the lm_head, honoring head_dtype."""
        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )

        # A quant config that excludes lm_head hands out UnquantizedLinearMethod
        # rather than UnquantizedEmbeddingMethod, so accept both: either way the
        # weight is plain and `lm_head.weight` can be cast directly.
        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            if not self.allow_quantized_head:
                raise ValueError(
                    "A head_dtype different from the model dtype is only "
                    "supported for an unquantized lm_head."
                )
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            ).to(self.head_dtype)
        if (
            self.head_dtype == torch.float32
            and (current_platform.is_cuda_alike() or current_platform.is_xpu())
            and hidden_states.device.type == current_platform.device_type
        ):
            # Accumulate the projection directly into fp32. This avoids
            # materializing an fp32 copy of the lm_head weight on every step,
            # unlike casting both operands. `torch.mm(out_dtype=...)` only
            # supports fp32 output for fp16/bf16 inputs, and is only
            # implemented for CUDA, ROCm (via the non-Lt GEMM path) and XPU;
            # other platforms fall back to the cast path below.
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            logits = torch.mm(flat, lm_head.weight.t(), out_dtype=self.head_dtype)
            if embedding_bias is not None:
                logits = logits + embedding_bias.to(self.head_dtype)
            return logits.reshape(*hidden_states.shape[:-1], -1)
        return F.linear(
            hidden_states.to(self.head_dtype),
            lm_head.weight.to(self.head_dtype),
            embedding_bias.to(self.head_dtype) if embedding_bias is not None else None,
        )

    def _project_vocab_shard(
        self,
        lm_head: VocabParallelEmbedding,
        hidden: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        dp_group = lm_head.dp_group
        width = lm_head.org_vocab_size_padded // lm_head.tp_size
        if dp_group is not None and dp_group.world_size > 1:
            capacity = get_lmhead_step_capacity()
            capacity = lm_head.lmhead_max_rows if capacity is None else max(1, capacity)
            rows = hidden.shape[0]
            if rows > capacity:
                raise ValueError(
                    f"LM head row count ({rows}) exceeds DP exchange capacity "
                    f"({capacity})."
                )
            if rows < capacity:
                hidden = F.pad(hidden, (0, 0, 0, capacity - rows))
            hidden = dp_group.all_gather(hidden.contiguous(), dim=0)
        elif not hidden.shape[0]:
            # All PCP x TP peers have zero rows. Skip empty GEMM kernels.
            return hidden.new_empty((0, width), dtype=self.head_dtype or hidden.dtype)
        logits = self._apply_head(lm_head, hidden, embedding_bias)
        # Added vocabulary rows, if present, follow the base rows on each shard.
        return logits[..., :width]

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        if getattr(lm_head, "use_vocab_group", False) and not skip_gather:
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            columns = self._project_vocab_shard(lm_head, flat, embedding_bias)
            logits = _return_vocab_columns(lm_head, columns, flat.shape[0])
            return logits[..., : self.org_vocab_size].view(
                *hidden_states.shape[:-1], self.org_vocab_size
            )

        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if skip_gather:
            return logits

        if getattr(lm_head, "parallel_group", None) is not None:
            logits = _all_gather(lm_head, logits)
        elif lm_head.tp_size > 1:
            logits = self._gather_logits(logits)

        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits

    def _mask_outside_vocab(
        self, logits: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> None:
        """Mask this shard's padding and any head rows past `org_vocab_size`.

        A head shared with another model can have rows past this processor's
        vocabulary, as `_get_logits` drops them.
        """
        shard_indices = lm_head.shard_indices
        if shard_indices.num_org_vocab_padding > 0:
            logits[..., -shard_indices.num_org_vocab_padding :] = -float("inf")
        cutoff = self.org_vocab_size - shard_indices.org_vocab_start_index
        if cutoff < logits.shape[-1]:
            logits[..., max(cutoff, 0) :] = -float("inf")

    def _vocab_candidates(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        k: int,
        embedding_bias: torch.Tensor | None,
        *,
        greedy: bool = False,
        return_log_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one packet per shard for a model-wide candidate count k."""
        if not 0 <= k <= self.org_vocab_size:
            raise ValueError(f"k={k} exceeds vocabulary size {self.org_vocab_size}.")
        shape = (*hidden_states.shape[:-1], k)
        if k == 0:
            return (
                hidden_states.new_empty(shape, dtype=torch.int64),
                hidden_states.new_empty(shape, dtype=torch.float32),
            )
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        rows = hidden.shape[0]
        logits = self._project_vocab_shard(lm_head, hidden, embedding_bias)
        if greedy or return_log_probs:
            # Match forward's transform order and rounding *before* reducing.
            # BF16 can turn unequal raw scores into a tie.
            if self.soft_cap is not None:
                logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
            if self.scale != 1.0:
                logits *= self.scale

        packet_width = 2 * k + int(return_log_probs)
        # Float32 packets hold exact integer IDs up to 2**24. Exchange dense
        # shards when a packet would lose bits or move at least as many bytes.
        if (
            self.org_vocab_size > 2**24
            or packet_width * 4 >= logits.shape[-1] * logits.element_size()
        ):
            full = _return_vocab_columns(lm_head, logits, rows)[
                :, : self.org_vocab_size
            ]
            if return_log_probs:
                full = F.log_softmax(full.float(), dim=-1)
            values, ids = _select_candidates(full, k)
        else:
            self._mask_outside_vocab(logits, lm_head)
            values, ids = _select_candidates(logits, k)
            ids = ids + lm_head.shard_indices.org_vocab_start_index
            parts = [values.float(), ids.float()]
            if return_log_probs:
                parts.append(torch.logsumexp(logits.float(), dim=-1, keepdim=True))
            packet = torch.cat(parts, dim=-1)
            received = _return_vocab_columns(lm_head, packet, rows).view(
                rows, lm_head.tp_size, packet_width
            )
            values, idx = _select_candidates(received[..., :k].flatten(1), k)
            ids = received[..., k : 2 * k].flatten(1).gather(-1, idx.long())
            if return_log_probs:
                values -= torch.logsumexp(received[..., -1], dim=-1, keepdim=True)

        values = values.float()
        if not greedy and not return_log_probs:
            # Draft candidate heads transform only the selected raw scores.
            if self.scale != 1.0:
                values *= self.scale
            if self.soft_cap is not None:
                values = torch.tanh(values / self.soft_cap) * self.soft_cap
        return ids.long().view(shape), values.view(shape)

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax without all-gathering full logits.

        Each TP rank computes local argmax, then only the (value, index) pairs
        are gathered and reduced. Communication: O(batch * 2 * tp_size) vs
        O(batch * vocab_size).
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = lm_head.tp_size
        if getattr(lm_head, "use_vocab_group", False):
            ids, _ = self._vocab_candidates(
                lm_head, hidden_states, 1, embedding_bias, greedy=True
            )
            return ids.squeeze(-1)

        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        # In place, so that no second logits-sized tensor is live.
        if self.soft_cap is not None:
            logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
        if self.scale != 1.0:
            logits *= self.scale

        self._mask_outside_vocab(logits, lm_head)

        local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = local_max_indices + vocab_start

        if tp_size == 1:
            return global_indices

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        # [batch, 2] -> [batch, 2 * tp_size]
        gathered = _all_gather(lm_head, local_pair)
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def get_top_k_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        k: int,
        embedding_bias: torch.Tensor | None = None,
        *,
        return_log_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vocab-parallel top-k without all-gathering full logits.

        The `get_top_tokens` reduction widened from one token to k, returning
        the values as well as the global ids. Communication is
        O(batch * 2k * tp_size) rather than O(batch * vocab_size).

        With return_log_probs, values use the full-vocabulary log-partition.

        Otherwise scale and soft cap are applied to the k selected values rather than
        the whole vocabulary; both are monotonic, so the selection is the same
        and only k entries are touched.
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        if getattr(lm_head, "use_vocab_group", False):
            return self._vocab_candidates(
                lm_head,
                hidden_states,
                k,
                embedding_bias,
                return_log_probs=return_log_probs,
            )

        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if return_log_probs:
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale

        self._mask_outside_vocab(logits, lm_head)

        if return_log_probs:
            log_partition = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
            if lm_head.tp_size > 1:
                log_partition = torch.logsumexp(
                    _all_gather(lm_head, log_partition),
                    dim=-1,
                    keepdim=True,
                )

        values, ids = _topk(logits, k)
        # Convert shard-local indices to global vocab indices.
        ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index

        if lm_head.tp_size > 1:
            values = _all_gather(lm_head, values)
            ids = _all_gather(lm_head, ids)
            values, selected = _topk(values, k)
            ids = ids.gather(-1, selected)

        values = values.float()
        if return_log_probs:
            return ids, values - log_partition
        if self.scale != 1.0:
            values = values * self.scale
        if self.soft_cap is not None:
            values = torch.tanh(values / self.soft_cap) * self.soft_cap
        return ids, values

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s
