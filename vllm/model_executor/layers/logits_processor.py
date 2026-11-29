# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

from collections.abc import Callable
from functools import cache

import torch
import torch.distributed as dist
import torch.nn.functional as F

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    get_dp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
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


def compute_dp_vocab_shard_bounds(
    org_vocab_size: int,
    dp_rank: int,
    dp_size: int,
    align: int = 128,
) -> tuple[int, int]:
    """Partition `[0, org_vocab_size)` into disjoint contiguous DP shards.

    Rounds the per-rank shard width up to `align` when doing so still leaves
    every rank with a non-empty slice (e.g. `154880` across 6 DP ranks splits
    into `5 x 25856 + 25600`, all exact multiples of 128 with zero padding).
    """
    assert dp_size > 0 and 0 <= dp_rank < dp_size
    raw_chunk = (org_vocab_size + dp_size - 1) // dp_size
    aligned_chunk = ((raw_chunk + align - 1) // align) * align
    chunk = (
        aligned_chunk if (dp_size - 1) * aligned_chunk < org_vocab_size else raw_chunk
    )
    v_start = min(dp_rank * chunk, org_vocab_size)
    v_end = min((dp_rank + 1) * chunk, org_vocab_size)
    return v_start, v_end


if current_platform.is_cuda_alike():

    @triton.jit
    def _pack_argmax_i64_kernel(
        vals_ptr,
        idxs_ptr,
        out_ptr,
        vocab_start,
        n,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        v = tl.load(vals_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.where(v == 0.0, 0.0, v)
        idx = tl.load(idxs_ptr + offs, mask=mask, other=0).to(tl.int64)
        # Order-preserving mapping of IEEE-754 float32 -> signed int32 so that
        # signed int64 MAX reduction finds the true maximum value; lower 32 bits
        # store (0xFFFFFFFF - global_idx) so ties break toward the smallest id.
        bits = v.to(tl.int32, bitcast=True)
        ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
        global_idx = idx + vocab_start
        mask32 = tl.full((), 0xFFFFFFFF, tl.int64)
        inv_idx = (mask32 - global_idx) & mask32
        packed = (ordered.to(tl.int64) << 32) | inv_idx
        tl.store(out_ptr + offs, packed, mask=mask)

    @triton.jit
    def _unpack_argmax_i64_kernel(
        packed_ptr,
        out_ptr,
        offset,
        n,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        packed = tl.load(packed_ptr + offset + offs, mask=mask, other=0)
        mask32 = tl.full((), 0xFFFFFFFF, tl.int64)
        idx = mask32 - (packed & mask32)
        tl.store(out_ptr + offs, idx, mask=mask)

    @triton.jit
    def _unpack_topk_i64_kernel(
        packed_ptr,
        ids_out_ptr,
        vals_out_ptr,
        n,
        BLOCK_SIZE: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n
        packed = tl.load(packed_ptr + offs, mask=mask, other=0)
        mask32 = tl.full((), 0xFFFFFFFF, tl.int64)
        idx = mask32 - (packed & mask32)
        ordered = (packed >> 32).to(tl.int32)
        bits = tl.where(ordered < 0, ordered ^ 0x7FFFFFFF, ordered)
        val = bits.to(tl.float32, bitcast=True)
        tl.store(ids_out_ptr + offs, idx, mask=mask)
        tl.store(vals_out_ptr + offs, val, mask=mask)


def pack_argmax_i64(
    vals: torch.Tensor,
    idxs: torch.Tensor,
    vocab_start: int,
) -> torch.Tensor:
    """Pack `(max_val, local_idx)` into signed int64 for `ReduceOp.MAX`."""
    n = vals.numel()
    out = torch.empty((n,), dtype=torch.int64, device=vals.device)
    if n == 0:
        return out
    if vals.is_cuda and current_platform.is_cuda_alike():
        use_pdl = current_platform.is_arch_support_pdl()
        block = 256
        grid = ((n + block - 1) // block,)
        _pack_argmax_i64_kernel[grid](
            vals.contiguous(),
            idxs.contiguous(),
            out,
            int(vocab_start),
            n,
            BLOCK_SIZE=block,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
        return out
    vals_f32 = vals.to(torch.float32).reshape(-1).contiguous()
    vals_f32 = torch.where(vals_f32 == 0.0, 0.0, vals_f32)
    bits = vals_f32.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    global_idx = idxs.to(torch.int64).reshape(-1) + int(vocab_start)
    inv_idx = (0xFFFFFFFF - global_idx) & 0xFFFFFFFF
    return (ordered << 32) | inv_idx


def unpack_argmax_i64(
    packed: torch.Tensor,
    offset: int,
    n: int,
) -> torch.Tensor:
    """Extract global token indices from `packed[offset:offset + n]`."""
    out = torch.empty((n,), dtype=torch.int64, device=packed.device)
    if n == 0:
        return out
    if packed.is_cuda and current_platform.is_cuda_alike():
        use_pdl = current_platform.is_arch_support_pdl()
        block = 256
        grid = ((n + block - 1) // block,)
        _unpack_argmax_i64_kernel[grid](
            packed,
            out,
            int(offset),
            n,
            BLOCK_SIZE=block,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
        return out
    sl = packed[offset : offset + n]
    return 0xFFFFFFFF - (sl & 0xFFFFFFFF)


def unpack_topk_i64(
    packed: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack signed-int64 packed `(val, global_idx)` back to `(ids, vals)`."""
    shape = packed.shape
    n = packed.numel()
    ids = torch.empty(shape, dtype=torch.int64, device=packed.device)
    vals = torch.empty(shape, dtype=torch.float32, device=packed.device)
    if n == 0:
        return ids, vals
    packed_c = packed.contiguous()
    if packed_c.is_cuda and current_platform.is_cuda_alike():
        use_pdl = current_platform.is_arch_support_pdl()
        block = 256
        grid = ((n + block - 1) // block,)
        _unpack_topk_i64_kernel[grid](
            packed_c,
            ids,
            vals,
            n,
            BLOCK_SIZE=block,
            USE_PDL=use_pdl,
            launch_pdl=use_pdl,
        )
        return ids, vals
    ids = 0xFFFFFFFF - (packed_c & 0xFFFFFFFF)
    ordered = (packed_c >> 32).to(torch.int32)
    bits = torch.where(ordered < 0, ordered ^ 0x7FFFFFFF, ordered)
    vals = bits.view(torch.float32)
    return ids, vals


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
            raise ValueError(
                "A head_dtype different from the model dtype is only "
                "supported for an unquantized lm_head."
            )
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

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if skip_gather:
            return logits

        # Gather logits for TP
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)

        # Remove paddings in vocab (if any).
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
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def can_use_dp_sharded_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None = None,
    ) -> bool:
        """Return True when greedy argmax can shard `lm_head` across DP ranks."""
        if (
            not envs.VLLM_DP_SHARD_TARGET_LM_HEAD
            or lm_head.tp_size != 1
            or self.soft_cap is not None
            or self.scale != 1.0
            or embedding_bias is not None
            or getattr(lm_head, "bias", None) is not None
            or not isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            or not hasattr(lm_head, "weight")
            or lm_head.weight.shape[0] < self.org_vocab_size
            or (self.head_dtype is not None and self.head_dtype != lm_head.weight.dtype)
        ):
            return False
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        if dp_size <= 1:
            return False
        last_start, last_end = compute_dp_vocab_shard_bounds(
            self.org_vocab_size, dp_size - 1, dp_size
        )
        if last_end <= last_start:
            return False
        comm = dp_group.device_communicator
        pynccl = getattr(comm, "pynccl_comm", None) if comm is not None else None
        return pynccl is not None and not pynccl.disabled

    def get_top_tokens_dp_sharded(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Bit-exact greedy argmax sharded across the DP group's vocab slices.

        Requires all DP ranks to call with identical `hidden_states.shape`
        (guaranteed inside FULL CUDA graphs). Uses zero-copy row slices of
        `lm_head.weight` and a single signed-int64 `ReduceOp.MAX` collective.
        """
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        dp_rank = dp_group.rank_in_group
        pynccl = dp_group.device_communicator.pynccl_comm
        assert pynccl is not None and not pynccl.disabled

        m, hidden_size = hidden_states.shape
        gathered = torch.empty(
            (dp_size * m, hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        pynccl.all_gather(gathered, hidden_states.contiguous())

        v_start, v_end = compute_dp_vocab_shard_bounds(
            self.org_vocab_size, dp_rank, dp_size
        )
        w_shard = lm_head.weight[v_start:v_end]
        local_logits = F.linear(gathered, w_shard)
        local_max_vals, local_max_indices = local_logits.max(dim=-1)

        packed = pack_argmax_i64(local_max_vals, local_max_indices, v_start)
        pynccl.all_reduce(packed, packed, op=dist.ReduceOp.MAX)
        return unpack_argmax_i64(packed, dp_rank * m, m)

    def can_use_dp_sharded_logits(
        self,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None = None,
    ) -> bool:
        """Return True when full logits can be computed via DP-sharded lm_head."""
        if (
            not envs.VLLM_DP_SHARD_TARGET_LM_HEAD
            or self.logits_as_input
            or lm_head.tp_size != 1
            or embedding_bias is not None
            or getattr(lm_head, "bias", None) is not None
            or not isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            or not hasattr(lm_head, "weight")
            or lm_head.weight.shape[0] < self.org_vocab_size
            or (self.head_dtype is not None and self.head_dtype != lm_head.weight.dtype)
        ):
            return False
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        if dp_size <= 1:
            return False
        # Ensure every DP rank receives a strictly non-empty vocab shard.
        last_start, last_end = compute_dp_vocab_shard_bounds(
            self.org_vocab_size, dp_size - 1, dp_size
        )
        if last_end <= last_start:
            return False
        comm = dp_group.device_communicator
        pynccl = getattr(comm, "pynccl_comm", None) if comm is not None else None
        return pynccl is not None and not pynccl.disabled

    def compute_logits_dp_sharded(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        num_logits_per_rank: list[int] | torch.Tensor,
    ) -> torch.Tensor:
        """Compute full `[m_local, org_vocab_size]` logits sharded across DP.

        All DP ranks participate (including idle ranks with `m_local == 0`):
          1. AllGather hidden states across DP (zero padding rows).
          2. Local `1/DP` vocab-shard `lm_head` GEMM (+ optional soft_cap/scale).
          3. Grouped PyNCCL AllToAll exchanging `[m_dst, v_local]` shards so
             every active rank receives its full `[m_local, org_vocab_size]`
             logits without any changes to downstream samplers/grammar/logprobs.
        """
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        dp_rank = dp_group.rank_in_group
        pynccl = dp_group.device_communicator.pynccl_comm
        assert pynccl is not None and not pynccl.disabled

        counts = (
            num_logits_per_rank.tolist()
            if isinstance(num_logits_per_rank, torch.Tensor)
            else list(num_logits_per_rank)
        )
        assert len(counts) == dp_size
        m_local = int(counts[dp_rank])
        assert hidden_states.ndim == 2 and hidden_states.shape[0] == m_local, (
            f"Expected 2D hidden_states with {m_local} rows on dp_rank="
            f"{dp_rank}, got shape {tuple(hidden_states.shape)}"
        )
        total_m = sum(counts)
        if total_m == 0:
            return torch.empty(
                (0, self.org_vocab_size),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )

        hidden_size = hidden_states.shape[-1]
        dtype = hidden_states.dtype
        device = hidden_states.device
        hs_c = hidden_states.contiguous()

        offsets = [0] * (dp_size + 1)
        for i, m in enumerate(counts):
            offsets[i + 1] = offsets[i] + m

        # 1. AllGather hidden states across DP ranks (no wasted padding rows).
        gathered_hs = torch.empty((total_m, hidden_size), dtype=dtype, device=device)
        if all(m == m_local for m in counts):
            pynccl.all_gather(gathered_hs, hs_c)
        else:
            if m_local > 0:
                gathered_hs[offsets[dp_rank] : offsets[dp_rank + 1]].copy_(hs_c)
            pynccl.group_start()
            for src, m_src in enumerate(counts):
                if m_src > 0:
                    pynccl.broadcast(
                        gathered_hs[offsets[src] : offsets[src + 1]], src=src
                    )
            pynccl.group_end()

        # 2. Local 1/DP lm_head GEMM on zero-copy vocab shard.
        bounds = [
            compute_dp_vocab_shard_bounds(self.org_vocab_size, r, dp_size)
            for r in range(dp_size)
        ]
        v_start, v_end = bounds[dp_rank]
        w_shard = lm_head.weight[v_start:v_end]
        local_logits = F.linear(gathered_hs, w_shard)
        if self.soft_cap is not None:
            local_logits.div_(self.soft_cap).tanh_().mul_(self.soft_cap)
        if self.scale != 1.0:
            local_logits *= self.scale
        local_logits = local_logits.contiguous()

        # 3. AllToAll logits so each active rank gets full [m_local, V] logits.
        out_dtype = local_logits.dtype
        if m_local == 0:
            pynccl.group_start()
            for dst, m_dst in enumerate(counts):
                if dst != dp_rank and m_dst > 0:
                    pynccl.send(local_logits[offsets[dst] : offsets[dst + 1]], dst)
            pynccl.group_end()
            return torch.empty((0, self.org_vocab_size), dtype=out_dtype, device=device)

        if m_local == 1:
            # Contiguous fast path: each peer's [1, v_width] slice lands
            # directly in the final [1, org_vocab_size] buffer with zero copy.
            logits = torch.empty(
                (1, self.org_vocab_size), dtype=out_dtype, device=device
            )
            pynccl.group_start()
            for dst, m_dst in enumerate(counts):
                if dst != dp_rank and m_dst > 0:
                    pynccl.send(local_logits[offsets[dst] : offsets[dst + 1]], dst)
            for src in range(dp_size):
                if src != dp_rank:
                    s_start, s_end = bounds[src]
                    pynccl.recv(logits[0, s_start:s_end], src)
            pynccl.group_end()
            logits[0, v_start:v_end].copy_(
                local_logits[offsets[dp_rank] : offsets[dp_rank + 1]].view(-1)
            )
            return logits

        # General m_local > 1 path: receive each source's [m_local, v_width_src]
        # contiguously into recv_flat, then stitch along vocab dimension.
        recv_flat = torch.empty(
            (m_local * self.org_vocab_size,), dtype=out_dtype, device=device
        )
        pynccl.group_start()
        for dst, m_dst in enumerate(counts):
            if dst != dp_rank and m_dst > 0:
                pynccl.send(local_logits[offsets[dst] : offsets[dst + 1]], dst)
        for src in range(dp_size):
            if src != dp_rank:
                s_start, s_end = bounds[src]
                pynccl.recv(recv_flat[m_local * s_start : m_local * s_end], src)
        pynccl.group_end()

        recv_flat[m_local * v_start : m_local * v_end].copy_(
            local_logits[offsets[dp_rank] : offsets[dp_rank + 1]].reshape(-1)
        )

        v_widths = [e - s for s, e in bounds]
        if all(w == v_widths[0] for w in v_widths):
            return (
                recv_flat.view(dp_size, m_local, v_widths[0])
                .permute(1, 0, 2)
                .contiguous()
                .view(m_local, self.org_vocab_size)
            )

        return torch.cat(
            [
                recv_flat[m_local * s : m_local * e].view(m_local, e - s)
                for s, e in bounds
            ],
            dim=-1,
        )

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
                    tensor_model_parallel_all_gather(log_partition, dim=-1),
                    dim=-1,
                    keepdim=True,
                )

        values, ids = _topk(logits, k)
        # Convert shard-local indices to global vocab indices.
        ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index

        if lm_head.tp_size > 1:
            values = tensor_model_parallel_all_gather(values, dim=-1)
            ids = tensor_model_parallel_all_gather(ids, dim=-1)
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

    def can_use_dp_sharded_top_k_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        k: int,
        embedding_bias: torch.Tensor | None = None,
        *,
        return_log_probs: bool = False,
    ) -> bool:
        """Return True when top-k selection can shard `lm_head` across DP."""
        if (
            not envs.VLLM_DP_SHARD_TARGET_LM_HEAD
            or k <= 0
            or return_log_probs
            or self.logits_as_input
            or (self.scale <= 0.0 and self.scale != 1.0)
            or lm_head.tp_size != 1
            or embedding_bias is not None
            or getattr(lm_head, "bias", None) is not None
            or not isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            or not hasattr(lm_head, "weight")
            or lm_head.weight.shape[0] < self.org_vocab_size
            or (self.head_dtype is not None and self.head_dtype != lm_head.weight.dtype)
        ):
            return False
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        if dp_size <= 1:
            return False
        last_start, last_end = compute_dp_vocab_shard_bounds(
            self.org_vocab_size, dp_size - 1, dp_size
        )
        if last_end - last_start < k:
            return False
        comm = dp_group.device_communicator
        pynccl = getattr(comm, "pynccl_comm", None) if comm is not None else None
        return pynccl is not None and not pynccl.disabled

    def get_top_k_tokens_dp_sharded(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact top-k candidate selection sharded across DP vocab slices.

        Requires all DP ranks to call with identical `hidden_states.shape`
        (guaranteed inside FULL CUDA graphs via `dispatch_cg_and_sync_dp`,
        including idle DP ranks with 0 active requests). Shards `lm_head`
        HBM weight traffic by `1/DP` and exchanges only `O(dp_size * m * k)`
        packed int64 candidates in a single PyNCCL `all_gather`.
        """
        dp_group = get_dp_group()
        dp_size = dp_group.world_size
        dp_rank = dp_group.rank_in_group
        pynccl = dp_group.device_communicator.pynccl_comm
        assert pynccl is not None and not pynccl.disabled

        m, hidden_size = hidden_states.shape
        if m == 0:
            return (
                torch.empty((0, k), dtype=torch.int64, device=hidden_states.device),
                torch.empty((0, k), dtype=torch.float32, device=hidden_states.device),
            )

        gathered = torch.empty(
            (dp_size * m, hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        pynccl.all_gather(gathered, hidden_states.contiguous())

        v_start, v_end = compute_dp_vocab_shard_bounds(
            self.org_vocab_size, dp_rank, dp_size
        )
        w_shard = lm_head.weight[v_start:v_end]
        local_logits = F.linear(gathered, w_shard)
        local_vals, local_ids = _topk(local_logits, k)

        packed_local = pack_argmax_i64(local_vals, local_ids, v_start).view(
            dp_size * m, k
        )
        packed_all = torch.empty(
            (dp_size, dp_size * m, k),
            dtype=torch.int64,
            device=hidden_states.device,
        )
        pynccl.all_gather(packed_all, packed_local)

        my_candidates = (
            packed_all[:, dp_rank * m : (dp_rank + 1) * m, :]
            .transpose(0, 1)
            .reshape(m, dp_size * k)
        )
        top_packed, _ = torch.topk(my_candidates, k, dim=-1, largest=True, sorted=True)
        ids, values = unpack_topk_i64(top_packed)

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
