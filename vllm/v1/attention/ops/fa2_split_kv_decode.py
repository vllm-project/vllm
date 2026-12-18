# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FA2 split-KV attention for small uniform decode and verify batches.

FA2's varlen kernel splits the KV sequence only when it can fold a GQA group
into the query rows (one query token, no sliding window, no ALiBi). Otherwise a
small batch runs one CTA per (request, query head) and leaves most SMs idle.
Under full CUDA graphs such batches go to FA2's paged split-KV kernel
(`fwd_kvcache`) instead:

* sliding-window layers read the blocks the window can reach, so the split
  count follows the window instead of the context;
* GQA layers fold each group into query rows over the blocks before the
  queries' own tokens, where every query sees every key and no mask is needed,
  attend causally to the remaining few keys, and merge the two by
  log-sum-exp, so the KV cache is read once per KV head instead of once per
  query head;
* MHA and ALiBi layers attend to the whole context in one call.

All inputs stay on device: `fwd_kvcache` sizes its splits from the block-table
width during capture. Outside capture it reads `max(seq_lens)` on the host.
"""

from dataclasses import dataclass

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv


@dataclass(slots=True)
class FA2SplitKVDecode:
    """A uniform decode batch that may run FA2 split-KV attention."""

    query_len: int
    # From `FA2RecentBlocks.fill`, for groups that have such a table.
    recent: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None


class FA2RecentBlocks:
    """Block tables cut to the blocks a causal window can reach.

    `window_left` is the sliding window of the group, or 0 for the causal tail
    of the packed GQA path. The width is fixed, so FA2 picks the same split
    count at capture and replay. The lengths drop the same blocks as the table,
    which keeps every query-key distance.
    """

    def __init__(
        self,
        window_left: int,
        max_query_len: int,
        block_size: int,
        max_reqs: int,
        device: torch.device,
    ) -> None:
        self.window_left = window_left
        self.block_size = block_size
        # Blocks that can hold a key in the window of any query of the batch.
        width = cdiv(window_left + max_query_len + block_size - 1, block_size)
        self.block_table = torch.zeros(
            (max_reqs, width), dtype=torch.int32, device=device
        )
        self.seq_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.cut_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.offsets = torch.arange(width, device=device)

    def fill(
        self, seq_lens: torch.Tensor, block_table: torch.Tensor, query_len: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(seq_lens, block_table, keys before the cut) of the cut tables."""
        num_reqs = seq_lens.shape[0]
        first_key = seq_lens - (query_len + self.window_left)
        first_block = first_key.clamp_(min=0) // self.block_size
        index = first_block.unsqueeze(1) + self.offsets
        index.clamp_(max=block_table.shape[1] - 1)
        cut_block_table = self.block_table[:num_reqs]
        torch.gather(block_table, 1, index, out=cut_block_table)
        cut_lens = self.cut_lens[:num_reqs]
        torch.mul(first_block, self.block_size, out=cut_lens)
        cut_seq_lens = self.seq_lens[:num_reqs]
        torch.sub(seq_lens, cut_lens, out=cut_seq_lens)
        return cut_seq_lens, cut_block_table, cut_lens


def _fwd_kvcache(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor | None,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    causal: bool,
    softmax_scale: float,
    window_left: int = -1,
    alibi_slopes: torch.Tensor | None = None,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, lse = torch.ops._vllm_fa2_C.fwd_kvcache(
        query,
        key_cache,
        value_cache,
        None,  # k
        None,  # v
        seq_lens,
        None,  # rotary_cos
        None,  # rotary_sin
        None,  # cache_batch_idx
        None,  # leftpad_k
        block_table,
        alibi_slopes,
        output,
        softmax_scale,
        causal,
        window_left,
        0 if causal else -1,  # window_size_right
        softcap,
        False,  # is_rotary_interleaved
        0,  # num_splits: heuristic over block_table width * block size
    )
    return out, lse


def fa2_split_kv_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    query_len: int,
    *,
    softmax_scale: float,
    window_left: int,
    alibi_slopes: torch.Tensor | None,
    softcap: float,
) -> None:
    """Causal attention of a uniform batch in one split-KV call."""
    num_tokens = seq_lens.shape[0] * query_len
    _fwd_kvcache(
        query[:num_tokens].unflatten(0, (-1, query_len)),
        key_cache,
        value_cache,
        output[:num_tokens].unflatten(0, (-1, query_len)),
        seq_lens,
        block_table,
        causal=True,
        softmax_scale=softmax_scale,
        window_left=window_left,
        alibi_slopes=alibi_slopes,
        softcap=softcap,
    )


def fa2_packed_gqa_decode(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    output: torch.Tensor,
    block_table: torch.Tensor,
    tail: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    query_len: int,
    *,
    softmax_scale: float,
    softcap: float,
) -> None:
    """Causal GQA attention of a uniform batch, reading the KV cache once per
    KV head. `tail` is `FA2RecentBlocks(window_left=0).fill(...)`.

    For two or more query tokens: with one, `fwd_kvcache` folds the group
    itself, and so does varlen.
    """
    assert query_len > 1
    tail_seq_lens, tail_block_table, prefix_lens = tail
    num_reqs = prefix_lens.shape[0]
    num_tokens = num_reqs * query_len
    _, num_heads, head_size = query.shape
    num_kv_heads = key_cache.shape[2]
    group_size = num_heads // num_kv_heads

    # [reqs * q, Hk * G, D] -> [reqs, q * G, Hk, D]: one row per (token, member).
    query_rows = (
        query[:num_tokens]
        .view(num_reqs, query_len, num_kv_heads, group_size, head_size)
        .transpose(2, 3)
        .reshape(num_reqs, query_len * group_size, num_kv_heads, head_size)
    )
    prefix_out, prefix_lse = _fwd_kvcache(
        query_rows,
        key_cache,
        value_cache,
        None,
        prefix_lens,
        block_table,
        causal=False,
        softmax_scale=softmax_scale,
        softcap=softcap,
    )
    _, tail_lse = _fwd_kvcache(
        query[:num_tokens].unflatten(0, (-1, query_len)),
        key_cache,
        value_cache,
        output[:num_tokens].unflatten(0, (-1, query_len)),
        tail_seq_lens,
        tail_block_table,
        causal=True,
        softmax_scale=softmax_scale,
        softcap=softcap,
    )
    _merge_packed_prefix_kernel[(num_tokens, num_heads)](
        output,
        output.stride(0),
        output.stride(1),
        tail_lse,
        prefix_out,
        prefix_lse,
        prefix_lens,
        QUERY_LEN=query_len,
        GROUP_SIZE=group_size,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_SIZE=head_size,
        HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
    )


@triton.jit
def _merge_packed_prefix_kernel(
    out_ptr,  # [T, H, D], the causal tail on entry
    out_stride_t,
    out_stride_h,
    tail_lse_ptr,  # [R, H, Q] fp32
    prefix_out_ptr,  # [R, Q * G, Hk, D]
    prefix_lse_ptr,  # [R, Hk, Q * G] fp32
    prefix_lens_ptr,  # [R]
    QUERY_LEN: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    req = token // QUERY_LEN
    # FA2 returns out = 0, lse = 0 for an empty prefix: keep the tail alone.
    if tl.load(prefix_lens_ptr + req) == 0:
        return
    kv_head = head // GROUP_SIZE
    row = (token % QUERY_LEN) * GROUP_SIZE + head % GROUP_SIZE
    num_heads = NUM_KV_HEADS * GROUP_SIZE
    num_rows = QUERY_LEN * GROUP_SIZE

    offs = tl.arange(0, HEAD_SIZE_PADDED)
    mask = offs < HEAD_SIZE
    out_offs = token * out_stride_t + head * out_stride_h + offs
    tail = tl.load(out_ptr + out_offs, mask=mask, other=0.0).to(tl.float32)
    tail_lse = tl.load(
        tail_lse_ptr + (req * num_heads + head) * QUERY_LEN + token % QUERY_LEN
    )
    prefix = tl.load(
        prefix_out_ptr
        + ((req * num_rows + row) * NUM_KV_HEADS + kv_head) * HEAD_SIZE
        + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    prefix_lse = tl.load(
        prefix_lse_ptr + (req * NUM_KV_HEADS + kv_head) * num_rows + row
    )

    max_lse = tl.maximum(tail_lse, prefix_lse)
    tail_scale = tl.exp(tail_lse - max_lse)
    prefix_scale = tl.exp(prefix_lse - max_lse)
    merged = tail * tail_scale + prefix * prefix_scale
    merged /= tail_scale + prefix_scale
    tl.store(out_ptr + out_offs, merged.to(out_ptr.dtype.element_ty), mask=mask)
