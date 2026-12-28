# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA under decode context parallelism (DCP), for BF16 and NVFP4 K/V.

With `--decode-context-parallel-size W` and W equal to the TP size, the DCP
ranks are the TP ranks and each rank's SDSA caches (core K/V and indexer keys)
hold the keys at positions `rank, rank + W, ...` (interleave 1): local key `j`
is position `W * j + rank`, at local position `j` of the request's pages. Each
key's K/V is then stored once instead of on every TP rank.

Decode rows. On every rank, a query row:

1. scores its rank's keys (the indexer runs every row on every rank, over a
   W-th of the keys: per GPU the same bytes as TP's split by request) and
   takes their exact local Top-K;
2. finds the exact global K-th largest score T by a radix select over the
   ranks' local Top-K scores: four rounds, each a 256-bin histogram of one
   byte of the scores' order keys (among the keys that match the bytes found
   so far), all-gathered (FP16 counts, exact up to K) and summed. Every global
   Top-K key is in its owner's local Top-K, so T is the global one. The rank
   keeps its keys above T and its share of the keys equal to T: the ranks'
   tie counts are known to all, and the ties a row needs are split as evenly
   as they allow (lower ranks first for the remainder), which keeps the
   ranks' attention work balanced when many keys tie. Which tied keys TP's
   selector keeps is unspecified too (its Top-K is exact up to ties);
3. attends with all query heads (gathered from the ranks in the query's
   dtype: BF16, or with NVFP4 K/V the FP8 query TP attends with) over its kept
   keys (NVFP4 K/V: decoded to FP8 as TP's decode does) and returns each
   row's LSE (base 2, FP32) with its BF16 partial output;
4. merges the ranks' partial outputs in FP32 by their LSEs and keeps its own
   heads (an all-to-all of partial outputs and LSEs, vLLM's DCP combine).

The merge reorders the softmax sums, so decode outputs are not bit-identical
to TP's. Prefill rows ("gather"): a step's prefill requests run TP's prefill
path unchanged over their whole context, gathered from the ranks' shards into
a workspace paged as TP's caches (`gather_prefill_pages`): the gather copies
TP's inputs exactly and the prefill core is TP's, so prefill rows match TP's
for the same selections. The fused prefill selector draws its thresholds'
samples at random per step, so where the K-th score ties its selections can
differ run to run, under DCP as with TP alone.

Nothing here runs unless DCP is on. It serves BF16 and NVFP4 K/V (FP8 K/V
keep TP).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)

# The one-shot custom all-gather takes at most this many bytes per rank
# (the TP group's custom all-gather limit at 4 ranks); above it, NCCL.
_CUSTOM_ALL_GATHER_BYTES = 4 << 20
# Radix select: 4 rounds of 8 bits cover a 32-bit order key.
RADIX_BINS = 256
RADIX_ROUNDS = 4
# Rows per selection exchange: one custom all-gather of FP16 histograms.
MAX_EXCHANGE_ROWS = _CUSTOM_ALL_GATHER_BYTES // (2 * RADIX_BINS)


def dcp_local_lengths(lengths: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """The keys among the first `lengths` positions that rank `rank` of `world`
    holds at interleave 1: positions p < lengths with p % world == rank.

    >>> dcp_local_lengths(torch.tensor([0, 1, 4, 5, 7]), 1, 4).tolist()
    [0, 1, 1, 2, 2]
    """
    return torch.div(lengths - rank + world - 1, world, rounding_mode="floor").clamp(
        min=0
    )


@triton.jit
def _order_keys(values):
    """uint32 keys that order like the FP32 `values` (no NaNs), -0.0 like +0.0.
    No value's key is 0, which marks an empty slot."""
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(values == 0.0, tl.zeros_like(bits), bits)
    sign = tl.full(bits.shape, 0x80000000, tl.uint32)
    ones = tl.full(bits.shape, 0xFFFFFFFF, tl.uint32)
    return tl.where((bits & sign) != 0, bits ^ ones, bits | sign)


@triton.jit
def _threshold_bin(
    gathered, rank_stride, row_stride, row, need, W: tl.constexpr, BINS: tl.constexpr
):
    """The bin of a row's summed histograms that holds its need-th largest key:
    (bin, keys in higher bins, each rank's count in the bin). The bin is -1 if
    the row has fewer than `need` keys."""
    ranks = tl.arange(0, W)
    bins = tl.arange(0, BINS)
    counts = tl.load(
        gathered + ranks[:, None] * rank_stride + row * row_stride + bins[None, :]
    ).to(tl.int32)
    total = tl.sum(counts, axis=0)
    at_or_above = tl.sum(total, axis=0) - tl.cumsum(total, axis=0) + total
    found = tl.sum((at_or_above >= need).to(tl.int32), axis=0) - 1
    above = tl.sum(tl.where(bins > found, total, 0), axis=0)
    at_rank = tl.sum(tl.where(bins[None, :] == found, counts, 0), axis=1)
    return found, above, at_rank


@triton.jit
def _tie_share(ties, needed, rank, W: tl.constexpr, K: tl.constexpr):
    """Rank `rank`'s share of `needed` tied keys, rank w holding ties[w]: the
    smallest level x with sum(min(ties, x)) >= needed; every rank takes
    min(ties, x - 1), and the first ranks that hold x or more one more each
    until `needed` is met."""
    ranks = tl.arange(0, W)
    lo = needed * 0
    hi = lo + K
    for _ in tl.static_range(12):  # 2**12 > K
        mid = (lo + hi) // 2
        enough = tl.sum(tl.minimum(ties, mid), axis=0) >= needed
        hi = tl.where(enough, mid, hi)
        lo = tl.where(enough, lo, mid + 1)
    base = tl.minimum(ties, lo - 1)
    rest = needed - tl.sum(base, axis=0)
    full = (ties >= lo).to(tl.int32)
    extra = tl.where((full != 0) & (tl.cumsum(full, axis=0) - full < rest), 1, 0)
    return tl.sum(tl.where(ranks == rank, base + extra, 0), axis=0)


@triton.jit
def _dcp_radix_kernel(
    scores,
    scores_stride,
    local_top,
    top_stride,
    keys,
    keys_stride,
    gathered,
    rank_stride,
    hist,
    hist_stride,
    state,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
    ROUND: tl.constexpr,
):
    """One radix round of a row: round 0 turns the row's local Top-K scores
    into order keys (0: empty slot) and counts their top bytes; round r > 0
    first takes the previous round's threshold digit from the gathered
    histograms, then counts the next byte of the keys that match the digits
    so far. state[row] holds (digits so far, keys still needed below them);
    needed -1: the row has fewer than K keys, all of them kept."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)
    if ROUND == 0:
        positions = tl.load(local_top + row * top_stride + cols)
        valid = positions >= 0
        values = tl.load(
            scores + row * scores_stride + tl.maximum(positions, 0),
            mask=valid,
            other=0.0,
        )
        key = _order_keys(values)
        key = tl.where(valid, key, tl.zeros_like(key))
        tl.store(keys + row * keys_stride + cols, key.to(tl.int32, bitcast=True))
        prefix = row.to(tl.int32) * 0
        need = prefix + K
        match = valid
    else:
        prefix = tl.load(state + row * 2)
        need = tl.load(state + row * 2 + 1)
        found, above, _ = _threshold_bin(
            gathered, rank_stride, BINS, row, need, W, BINS
        )
        live = need > 0
        hit = live & (found >= 0)
        prefix = tl.where(hit, prefix * BINS + found, prefix)
        need = tl.where(hit, need - above, tl.where(live, -1, need))
        key = tl.load(keys + row * keys_stride + cols).to(tl.uint32, bitcast=True)
        top_bits = (key >> (32 - 8 * ROUND)).to(tl.int32)
        match = (key != 0) & (top_bits == prefix) & (need > 0)
    digit = ((key >> (24 - 8 * ROUND)) & 255).to(tl.int32)
    digit = tl.where(match, digit, 0)
    counts = tl.histogram(digit, BINS, mask=match)
    tl.store(hist + row * hist_stride + tl.arange(0, BINS), counts.to(tl.float16))
    tl.store(state + row * 2, prefix)
    tl.store(state + row * 2 + 1, need)


@triton.jit
def _dcp_keep_kernel(
    keys,
    keys_stride,
    local_top,
    top_stride,
    gathered,
    rank_stride,
    state,
    out,
    out_stride,
    counts,
    rank,
    K: tl.constexpr,
    W: tl.constexpr,
    BINS: tl.constexpr,
):
    """After the last round: T is the digits found plus the last round's
    threshold digit. Keep this rank's keys above T and its share of the keys
    equal to T (in slot order); write their local positions to the front of
    out[row], -1 after them, and their count to counts[row]."""
    row = tl.program_id(0).to(tl.int64)
    prefix = tl.load(state + row * 2)
    need = tl.load(state + row * 2 + 1)
    found, above, at_rank = _threshold_bin(
        gathered, rank_stride, BINS, row, need, W, BINS
    )
    every = need < 0
    threshold = (prefix.to(tl.uint32) << 8) | tl.maximum(found, 0).to(tl.uint32)
    share = _tie_share(at_rank, need - above, rank, W, K)
    cols = tl.arange(0, K)
    key = tl.load(keys + row * keys_stride + cols).to(tl.uint32, bitcast=True)
    valid = key != 0
    tie = valid & (key == threshold)
    tie_index = tl.cumsum(tie.to(tl.int32), axis=0) - tie.to(tl.int32)
    keep = valid & ((key > threshold) | (tie & (tie_index < share)) | every)
    keep_int = keep.to(tl.int32)
    slot = tl.cumsum(keep_int, axis=0) - keep_int
    kept = tl.sum(keep_int, axis=0)
    positions = tl.load(local_top + row * top_stride + cols)
    tl.store(out + row * out_stride + slot, positions, mask=keep)
    tl.store(out + row * out_stride + cols, -1, mask=cols >= kept)
    tl.store(counts + row, kept)


def keep_global_top_k(
    comm: Any,
    scores: torch.Tensor,
    local_top: torch.Tensor,
    keys: torch.Tensor,
    hist: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Each row's share of its exact global Top-K (step 2 above): this rank's
    kept local positions to the front of `out` (-1 after them), their count to
    `counts`. `local_top` holds each row's local Top-K positions into its
    `scores` row (-1: empty); `keys` ([rows, K] int32), `hist` ([rows, 256]
    FP16) and `state` ([rows, 2] int32) are scratch. `comm` has the rank, the
    world size and `all_gather_rows` (SdsaDcpComm). One radix round's exchange
    per all-gather, so at most MAX_EXCHANGE_ROWS rows."""
    rows, top_k = local_top.shape
    if not rows:
        return
    assert rows <= MAX_EXCHANGE_ROWS and hist.dtype == torch.float16
    args = dict(K=top_k, W=comm.world, BINS=RADIX_BINS)
    gathered = hist
    for round_ in range(RADIX_ROUNDS):
        # Round 0 gathers the scores at random positions of the row: more
        # warps keep more of those loads in flight.
        _dcp_radix_kernel[(rows,)](
            scores,
            scores.stride(0),
            local_top,
            local_top.stride(0),
            keys,
            keys.stride(0),
            gathered,
            rows * RADIX_BINS,
            hist,
            hist.stride(0),
            state,
            ROUND=round_,
            num_warps=8 if round_ == 0 else 4,
            **args,
        )
        gathered = comm.all_gather_rows(hist[:rows])
    _dcp_keep_kernel[(rows,)](
        keys,
        keys.stride(0),
        local_top,
        local_top.stride(0),
        gathered,
        rows * RADIX_BINS,
        state,
        out,
        out.stride(0),
        counts,
        comm.rank,
        num_warps=4,
        **args,
    )


class SdsaDcpComm:
    """The DCP collectives of SDSA's decode path, shared by its layers.
    `group` is the DCP group, whose ranks must be the TP group's in the same
    order (DCP reuses the TP ranks): rank r keeps the query heads TP gives it.
    The query gather is the TP group's one-shot custom all-gather when the
    rows fit it, else NCCL; the output combine is vLLM's direct (symmetric
    memory) all-to-all LSE combine when it is available and the rows fit its
    workspace, else vLLM's NCCL all-to-all combine."""

    def __init__(
        self,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        device: torch.device,
    ) -> None:
        from vllm.distributed.parallel_state import get_dcp_group, get_tp_group
        from vllm.v1.attention.ops.dcp import get_direct_dcp_a2a_workspace

        self.group = get_dcp_group()
        self.world, self.rank = self.group.world_size, self.group.rank_in_group
        tp = get_tp_group()
        if (tp.world_size, tp.rank_in_group, tp.ranks) != (
            self.world,
            self.rank,
            self.group.ranks,
        ):
            raise NotImplementedError(
                "SDSA under decode context parallelism needs the DCP group to be "
                f"the TP group (TP {tp.ranks}, DCP {self.group.ranks})"
            )
        self.heads_per_rank, self.head_dim = heads_per_rank, head_dim
        # The partial outputs are BF16, as the core attends.
        self.output_combine = get_direct_dcp_a2a_workspace(
            self.group,
            device,
            max_num_tokens,
            heads_per_rank,
            head_dim,
            torch.bfloat16,
            1,
        )
        logger.info_once(
            "SDSA DCP%d: query gather by the custom all-gather (NCCL above %d "
            "bytes per rank), output combine %s",
            self.world,
            _CUSTOM_ALL_GATHER_BYTES,
            "direct (symmetric memory)" if self.output_combine else "NCCL A2A",
            scope="global",
        )

    def gather_query(self, query: torch.Tensor) -> torch.Tensor:
        """`[T, H, D]` query heads of this rank -> `[T, W * H, D]`, rank-major,
        in the query's dtype."""
        query = query.contiguous()
        num_tokens = query.shape[0]
        if query[0].nbytes % 16 == 0 and query.nbytes <= _CUSTOM_ALL_GATHER_BYTES:
            from vllm.models.common.ops.sequence_parallel import sp_all_gather

            # The rows' bytes as FP32 words (the custom all-gather takes float
            # dtypes). Its one-shot kernel delivers the word 0x80000000 as 0:
            # for BF16 pairs that is (+0, -0) -> (+0, +0), for FP8 quadruples
            # (0, 0, 0, -0) -> (0, 0, 0, 0), the same products.
            words = sp_all_gather(query.view(num_tokens, -1).view(torch.float32))
            # [W, T] blocks of this rank's heads -> [T, W], as 8-byte words.
            blocks = words.view(torch.int64).view(self.world, num_tokens, -1)
            gathered = blocks.transpose(0, 1).reshape(num_tokens, -1)
            return gathered.view(query.dtype).view(
                num_tokens, self.world * query.shape[1], query.shape[2]
            )
        gathered = self.group.all_gather(query.view(torch.uint8), dim=1)
        return gathered.view(query.dtype)

    def combine(self, partial: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
        """`[T, W * H, D]` partial outputs and `[T, W * H]` base-2 LSEs (-inf:
        no keys) -> this rank's `[T, H, D]`, merged in FP32."""
        workspace = self.output_combine
        if workspace is not None and partial.shape[0] <= workspace.max_num_tokens:
            return workspace.lse_reduce(partial, lse, False)
        from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

        merged = dcp_a2a_lse_reduce(
            partial, lse, cp_group=self.group, is_lse_base_on_e=False
        )
        assert isinstance(merged, torch.Tensor)
        return merged

    def all_gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        """`[rows, C]` -> `[W, rows, C]` (one custom all-gather's worth)."""
        from vllm.models.common.ops.sequence_parallel import sp_all_gather

        return sp_all_gather(x).view(self.world, *x.shape)

    def all_gather_into(self, out: torch.Tensor, x: torch.Tensor) -> None:
        """Every rank's `x` into `out`, rank-major (NCCL; the prefill gather's
        pages, too large for the custom all-gather)."""
        pynccl = getattr(self.group.device_communicator, "pynccl_comm", None)
        if pynccl is not None and not pynccl.disabled:
            pynccl.all_gather(out, x)
        else:
            torch.distributed.all_gather_into_tensor(
                out, x, group=self.group.device_group
            )


@functools.cache
def get_sdsa_dcp_comm(
    max_num_tokens: int, heads_per_rank: int, head_dim: int, device: torch.device
) -> SdsaDcpComm:
    """The SDSA layers' DCP collectives. The first call allocates the combine's
    symmetric buffers on every rank at once: the profiling run makes it."""
    return SdsaDcpComm(max_num_tokens, heads_per_rank, head_dim, device)


def select_dcp(
    *,
    comm: Any,
    packed_query: torch.Tensor,
    query_scales: torch.Tensor | None,
    key_cache: torch.Tensor,
    key_scales: torch.Tensor | None,
    block_table: torch.Tensor,
    group_lengths: torch.Tensor,
    group_requests: torch.Tensor,
    rows_per_group: int,
    row_lengths: torch.Tensor,
    scores: torch.Tensor,
    local_top: torch.Tensor,
    keys: torch.Tensor,
    hist: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
    counts: torch.Tensor,
    topk_workspace: torch.Tensor,
) -> None:
    """Each row's share of its exact global Top-K, as local key positions.

    Rows come in groups of `rows_per_group` consecutive rows of one request
    (`group_requests`, rows of `block_table`), scored over the group's
    `group_lengths` local keys; row r selects among its `row_lengths[r]`.
    `scores`, `local_top`, `keys`, `hist` and `state` are scratch of at least
    one group's rows (`scores` as wide as the most local keys), taken a panel
    of whole groups at a time; `out` gets each row's kept local positions (-1
    after them) and `counts` their number."""
    from flashinfer.sdsa import indexer_scores
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

    groups = len(group_lengths)
    top_k = out.shape[1]
    panel_rows = min(scores.shape[0], MAX_EXCHANGE_ROWS)
    assert panel_rows >= rows_per_group
    panel_groups = panel_rows // rows_per_group
    for first in range(0, groups, panel_groups):
        last = min(first + panel_groups, groups)
        rows = slice(first * rows_per_group, last * rows_per_group)
        count = rows.stop - rows.start
        panel = scores[:count]
        indexer_scores(
            packed_query[rows],
            key_cache,
            block_table,
            group_lengths[first:last],
            requests=group_requests[first:last],
            scores=panel,
            query_scales=None if query_scales is None else query_scales[rows],
            key_scales=key_scales,
        )
        top = local_top[:count]
        run_varlen(
            panel,
            None,
            row_lengths[rows],
            top,
            next_n=1,
            max_seq_len=panel.shape[1],
            workspace=topk_workspace,
            top_k=top_k,
        )
        keep_global_top_k(
            comm,
            panel,
            top,
            keys[:count],
            hist[:count],
            state[:count],
            out[rows],
            counts[rows],
        )


# Prefill under DCP ("gather"): a step's prefill requests run TP's prefill path
# unchanged (SdsaPrefillPlan's selection, then TP's prefill core, for this
# rank's query heads) over their whole context, gathered from the ranks'
# shards into a workspace paged as TP's caches: the same bytes in the same
# pages as TP's, so prefill rows match TP's for the same selections (the fused
# selector's sampled thresholds can break ties differently run to run, as in
# TP). Per SDSA layer and cache (indexer keys in `select`, core K/V in the
# core): pack the requests' local pages, all-gather them, interleave them into
# TP's pages, a block of per-token rows at a time (a BF16 K/V or BF16 indexer
# page is one block; an NVFP4 indexer page is its keys, then their scales; an
# NVFP4 K/V page is K's packed values and block scales, then V's).
# Workspace page g of a request holds its positions PAGE g ..
# PAGE g + PAGE - 1: position p is local position p // W of rank p % W, so the
# page takes slots (PAGE / W) (g % W) .. + PAGE / W - 1 of local page g // W
# from every rank. The gather's buffer:
# W M workspace pages, W M received and M packed local pages, M local pages of
# the largest SDSA page (the core's), enough for one request of the
# longest context up to _PREFILL_GATHER_BYTES. A step whose prefill requests
# need more gathers them in rounds of consecutive requests, one plan each,
# reusing the buffer (`prefill_gather_rounds`); only a request the buffer
# cannot hold alone sends its step to the decode-row path (every token a
# one-row group: exact, slower).
_PREFILL_GATHER_BYTES = 9 << 28  # 2.25 GiB
# NVFP4 V scales are stored in TRT-LLM's HND swizzle, which transposes the
# token and scale-group axes within each run of 4 tokens and 4 scale groups
# (FlashInfer's NVFP4 conversion reads them so).
_V_SCALE_SWIZZLE_TOKENS = 4
_V_SCALE_SWIZZLE_GROUPS = 4


def nvfp4_core_token_bytes(head_size: int) -> tuple[int, ...]:
    """An NVFP4 core cache page's blocks (`gather_prefill_pages`'s
    `token_bytes`): K's packed values and block scales, then V's (vLLM's NVFP4
    cache layout, nvfp4_split_data_scale). V's block scales, the last block,
    are in TRT-LLM's swizzle (`swizzled_last`)."""
    data, scales = head_size // 2, head_size // 16
    return data, scales, data, scales


def prefill_gather_capacity(max_model_len: int, page_bytes: int, world: int) -> int:
    """Local pages M (summed over a step's prefill requests) that the gather
    buffer holds, for pages of at most `page_bytes`: one request of
    max_model_len positions, within _PREFILL_GATHER_BYTES.

    >>> prefill_gather_capacity(1 << 13, 1 << 16, 2)
    64
    >>> prefill_gather_capacity(1 << 21, 1 << 16, 8)
    2168
    """
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    needed = cdiv(cdiv(max_model_len, PAGE), world)
    return min(needed, _PREFILL_GATHER_BYTES // ((2 * world + 1) * page_bytes))


def prefill_gather_buffer(
    capacity: int, page_bytes: int, world: int
) -> torch.Tensor | None:
    """The gather's persistent buffer, shared by the SDSA layers' indexers and
    cores (requested on every call, the profiling run included, so its memory
    is counted), or None if there is no capacity."""
    from vllm.v1.worker.workspace import current_workspace_manager

    if capacity <= 0:
        return None
    return current_workspace_manager().get_persistent(
        "sdsa_dcp_prefill_gather",
        ((2 * world + 1) * capacity * page_bytes,),
        torch.uint8,
    )


def prefill_gather_rounds(
    context_lens: list[int], world: int, capacity: int
) -> list[tuple[int, int]] | None:
    """Consecutive runs [first, last) of prefill requests of `context_lens`
    positions whose local pages fit `capacity` together, in order; None if a
    request alone does not fit.

    >>> prefill_gather_rounds([200000, 190000, 180000], 4, 1600)
    [(0, 2), (2, 3)]
    >>> prefill_gather_rounds([3000, 64], 4, 1600)
    [(0, 2)]
    >>> prefill_gather_rounds([500000], 4, 1600) is None
    True
    """
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    local = [cdiv(cdiv(n, PAGE), world) for n in context_lens]
    if not local or max(local) > capacity:
        return None
    rounds, first, used = [], 0, 0
    for index, need in enumerate(local):
        if used + need > capacity:
            rounds.append((first, index))
            first, used = index, 0
        used += need
    rounds.append((first, len(local)))
    return rounds


@dataclasses.dataclass
class DcpPrefillGather:
    """One step's gather plan (built by the indexer's metadata builder):
    `pack_pages` [M] are the cache pages of the prefill requests' local pages,
    in order, in the block table the plan was built from (`local_rows` and
    `local_cols` [M] locate them in any cache's table of the same requests);
    `sources` [N] give workspace page g's packed local page j and slot run q
    as j * W + q; `table` maps each prefill request's TP pages to
    workspace pages (the prefill plan's block table)."""

    pack_pages: torch.Tensor
    local_rows: torch.Tensor
    local_cols: torch.Tensor
    sources: torch.Tensor
    table: torch.Tensor
    num_local: int
    num_pages: int


def build_prefill_gather(
    context_lens: list[int],
    block_table: torch.Tensor,
    world: int,
    capacity: int,
    device: torch.device,
) -> DcpPrefillGather | None:
    """The gather plan for prefill requests of `context_lens` positions (upper
    bounds; this step's tokens included) whose local pages are the rows of
    `block_table`; None if they take more than `capacity` local pages.

    >>> plan = build_prefill_gather(
    ...     [130, 64], torch.tensor([[7, 8], [5, 0]]), 4, 10, torch.device("cpu")
    ... )
    >>> plan.pack_pages.tolist(), plan.sources.tolist(), plan.table.tolist()
    ([7, 5], [0, 1, 2, 4], [[0, 1, 2], [3, 0, 0]])
    """
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE
    from vllm.utils.torch_utils import async_tensor_h2d

    assert PAGE % world == 0
    # Upper bounds may pass the block table's last page: no key there is read.
    contexts = np.minimum(
        np.asarray(context_lens, dtype=np.int64), block_table.shape[1] * PAGE * world
    )
    pages = (contexts + PAGE - 1) // PAGE
    local = (pages + world - 1) // world
    num_pages, num_local = int(pages.sum()), int(local.sum())
    if num_local > capacity or num_pages == 0:
        return None
    requests = np.arange(len(pages))
    page_first = np.cumsum(pages) - pages
    local_first = np.cumsum(local) - local
    page = np.arange(num_pages) - np.repeat(page_first, pages)
    # The plan's kernels take the unclamped bounds: its table covers them too.
    width = max(int(pages.max()), cdiv(max(context_lens), PAGE))
    table = np.zeros((len(pages), width), dtype=np.int32)
    table[np.repeat(requests, pages), page] = np.arange(num_pages)
    sources = (np.repeat(local_first, pages) + page // world) * world + page % world
    local_rows = np.repeat(requests, local)
    local_cols = np.arange(num_local) - np.repeat(local_first, local)
    rows = async_tensor_h2d(local_rows.astype(np.int64), device, torch.int64)
    cols = async_tensor_h2d(local_cols.astype(np.int64), device, torch.int64)
    return DcpPrefillGather(
        pack_pages=block_table[rows, cols].long(),
        local_rows=rows,
        local_cols=cols,
        sources=async_tensor_h2d(sources.astype(np.int32), device, torch.int32),
        table=async_tensor_h2d(table, device, torch.int32),
        num_local=num_local,
        num_pages=num_pages,
    )


@triton.jit
def _dcp_interleave_kernel(
    received,
    out,
    sources,
    num_local,
    PAGE_WORDS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
    W: tl.constexpr,
    OFFSET_WORDS: tl.constexpr,
):
    """Words [BLOCK_WORDS b, + BLOCK_WORDS) of every token row of a page block
    (PAGE_TOKENS rows of ROW_WORDS 4-byte words, OFFSET_WORDS into each page) of
    workspace page g from the received pages [W, M, page]: token t comes from
    rank t % W, slot (PAGE / W) q + t // W of packed local page j (sources[g] =
    j W + q)."""
    g = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    code = tl.load(sources + g)
    local = (code // W).to(tl.int64)
    run = code % W
    token = tl.arange(0, PAGE_TOKENS)
    slot = run * (PAGE_TOKENS // W) + token // W
    source = (token % W).to(tl.int64) * num_local + local
    words = block * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    mask = words[None, :] < ROW_WORDS
    src = received + source[:, None] * PAGE_WORDS + OFFSET_WORDS
    src += slot[:, None] * ROW_WORDS
    x = tl.load(src + words[None, :], mask=mask)
    dst = out + g * PAGE_WORDS + OFFSET_WORDS + token[:, None] * ROW_WORDS
    tl.store(dst + words[None, :], x, mask=mask)


@triton.jit
def _swizzled(
    token, byte, ROW_BYTES: tl.constexpr, TOKENS: tl.constexpr, GROUPS: tl.constexpr
):
    """Where byte `byte` of token `token`'s V scales sits in their swizzle."""
    per_group: tl.constexpr = ROW_BYTES // GROUPS
    return (
        (token // TOKENS * GROUPS + byte // per_group) * ROW_BYTES
        + byte % per_group * TOKENS
        + token % TOKENS
    )


@triton.jit
def _dcp_interleave_swizzled_kernel(
    received,
    out,
    sources,
    num_local,
    PAGE_BYTES: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    FIRST_BYTE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    TOKENS: tl.constexpr,
    GROUPS: tl.constexpr,
    W: tl.constexpr,
):
    """_dcp_interleave_kernel's moves of whole tokens, for swizzled V scales
    (byte by byte: a run of tokens comes from several ranks)."""
    g = tl.program_id(0).to(tl.int64)
    code = tl.load(sources + g)
    local = (code // W).to(tl.int64)
    run = code % W
    token = tl.arange(0, PAGE_TOKENS)[:, None]
    slot = run * (PAGE_TOKENS // W) + token // W
    source = (token % W).to(tl.int64) * num_local + local
    byte = tl.arange(0, ROW_BYTES)[None, :]
    src = received + source * PAGE_BYTES + FIRST_BYTE
    x = tl.load(src + _swizzled(slot, byte, ROW_BYTES, TOKENS, GROUPS))
    dst = out + g * PAGE_BYTES + FIRST_BYTE
    tl.store(dst + _swizzled(token, byte, ROW_BYTES, TOKENS, GROUPS), x)


_INTERLEAVE_BLOCK_WORDS = 64


def gather_prefill_pages(
    comm: Any,
    pages: torch.Tensor,
    plan: DcpPrefillGather,
    buffer: torch.Tensor,
    token_bytes: tuple[int, ...] | None = None,
    swizzled_last: bool = False,
    pack_pages: torch.Tensor | None = None,
) -> torch.Tensor:
    """The workspace pages (uint8 `[capacity pages, page_bytes]`, the plan's
    first `num_pages` filled) from this rank's cache pages (uint8
    `[num_pages, page_bytes]`): pack, all-gather (`comm`, SdsaDcpComm),
    interleave. A page is blocks of PAGE token rows, `token_bytes` bytes per
    row in each block (default: one block, as BF16 K/V and BF16 indexer pages
    are; an NVFP4 indexer page is (64, 8): its keys, then their scales; an
    NVFP4 K/V page is `nvfp4_core_token_bytes`). With `swizzled_last` the last
    block holds NVFP4 V block scales in TRT-LLM's swizzle. The buffer is
    `[W M: workspace][W M: received][M: packed]`, M local pages of the largest
    page. `pack_pages` are this cache's local pages, if its block table is not
    the plan's (default: `plan.pack_pages`)."""
    from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import PAGE

    world = comm.world
    page_bytes = pages.shape[1]
    num_local, num_pages = plan.num_local, plan.num_pages
    region = buffer.numel() // (2 * world + 1) * world
    assert page_bytes % (4 * PAGE) == 0 and world * num_local * page_bytes <= region
    out = buffer[: region // page_bytes * page_bytes].view(-1, page_bytes)
    received = buffer[region : region + world * num_local * page_bytes]
    received = received.view(world * num_local, page_bytes)
    packed = buffer[2 * region : 2 * region + num_local * page_bytes]
    packed = packed.view(num_local, page_bytes)
    if pack_pages is None:
        pack_pages = plan.pack_pages
    torch.index_select(pages, 0, pack_pages, out=packed)
    comm.all_gather_into(received, packed)
    blocks = token_bytes or (page_bytes // PAGE,)
    assert PAGE * sum(blocks) == page_bytes and all(b % 4 == 0 for b in blocks)
    offset_words = 0
    for row_bytes in blocks[:-1] if swizzled_last else blocks:
        row_words = row_bytes // 4
        grid = (num_pages, cdiv(row_words, _INTERLEAVE_BLOCK_WORDS))
        _dcp_interleave_kernel[grid](
            received.view(torch.int32),
            out.view(torch.int32),
            plan.sources,
            num_local,
            PAGE_WORDS=page_bytes // 4,
            PAGE_TOKENS=PAGE,
            ROW_WORDS=row_words,
            BLOCK_WORDS=min(_INTERLEAVE_BLOCK_WORDS, triton.next_power_of_2(row_words)),
            W=world,
            OFFSET_WORDS=offset_words,
            num_warps=4,
        )
        offset_words += PAGE * row_words
    if swizzled_last:
        _dcp_interleave_swizzled_kernel[(num_pages,)](
            received,
            out,
            plan.sources,
            num_local,
            PAGE_BYTES=page_bytes,
            PAGE_TOKENS=PAGE,
            FIRST_BYTE=4 * offset_words,
            ROW_BYTES=blocks[-1],
            TOKENS=_V_SCALE_SWIZZLE_TOKENS,
            GROUPS=_V_SCALE_SWIZZLE_GROUPS,
            W=world,
            num_warps=4,
        )
    return out
