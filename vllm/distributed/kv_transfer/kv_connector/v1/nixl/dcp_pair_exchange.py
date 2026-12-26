# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP pair exchange: D-side fix-up of NIXL pulls at DCP interleave 1.

A decoder at DCP ``2W`` pulls from a prefiller at DCP ``W`` exactly as it does
at interleave = block size: D rank ``r = p + W * c`` (``p = r % W``) reads whole
blocks ``c + 2(m + i)`` of P rank ``p`` into its uncached blocks ``m + i``. At
interleave 1 its block ``j`` must instead hold the tokens of residue ``r`` mod
``2W``, which are the parity-``c`` rows of P blocks ``2j`` and ``2j + 1``::

    D_r[j][B/2 * h + y] = P_p[2j + h][2y + c]        h in {0, 1}, y < B/2

Rank ``r`` and its partner ``(r + W) % 2W`` each hold one of those P blocks.
For every D block they share (a unit), each sends the other the rows it needs
and rewrites its own block in place::

    pack:    keep[y] = row 2y + c                send[y] = row 2y + 1 - c
    unpack:  row B/2 * c + y = keep[y]           row B/2 * (1 - c) + y = recv[y]

A unit without a partner (no P block ``2j + 1``) zero-fills rows ``[B/2, B)``
on both ranks.

This module holds the plan shared by the scheduler, the worker and the tests;
the row tables addressing every exchanged row of a packed KV block; a torch
reference of the exchange, the oracle of the tests; and the D rank's exchanger,
which runs it with Triton kernels and one swap round per chunk of units; and
the swap transports `dcp_pair_exchange_transport` selects. When omitted,
NCCL is the fallback for an inline cross-host gather on qualified DCP8 groups.
"""

import copy
import enum
import hashlib
import os
import socket
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed

from vllm.distributed.parallel_state import get_dcp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d, current_stream
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec, SparseCacheRole

logger = init_logger(__name__)

# KV cache dtypes whose MLA pages are token-major rows of w bytes.
_ROW_KV_CACHE_DTYPES = ("fp8", "fp8_e4m3", "fp8_ds_mla", "nvfp4_ds_mla")


class NixlPairModeError(RuntimeError):
    """A P/D configuration that DCP pair mode cannot serve. Fatal on D: it is
    never turned into a per-request recompute."""


# ----------------------------------------------------------------------------
# Plan
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class PairUnit:
    """One D block whose rows partner ranks exchange; the same on every rank."""

    group: int
    block_id: int
    has_partner: bool
    """Whether P block ``2j + 1`` exists. Without it, rows ``[B/2, B)`` are 0."""
    num_sources: int | None = None
    """Ratio ``R = D DCP / P DCP`` above 2 (staged exchange, see
    ``stage_units``): how many of the unit's ``R`` P blocks ``R j + s`` exist.
    None at ratio 2, where it is ``1 + has_partner``."""
    remote_dcp_size: int | None = None
    """P's DCP size ``W`` when the ratio is above 2; None: half this DCP size."""

    @property
    def sources(self) -> int:
        """P blocks of the unit that exist, out of ``R``."""
        return 1 + self.has_partner if self.num_sources is None else self.num_sources


def num_pair_units(
    num_local_blocks: int,
    num_cached_blocks: int,
    num_remote_blocks: int,
    ratio: int = 2,
) -> int:
    """Units of one group: the blocks the source-0 ranks pull.

    Rank ``r`` (source ``s = r // W``) reads P block ``s + R(m + i)`` into its
    ``i``-th uncached block, so the source-0 ranks pull
    ``min(len(local), ceil((n_R - Rm) / R))`` blocks; the others pull as many,
    or one fewer in the last unit when P's blocks run out first.
    """
    remote_units = cdiv(num_remote_blocks - ratio * num_cached_blocks, ratio)
    return max(0, min(num_local_blocks, remote_units))


def pair_units(
    local_ids: Sequence[Sequence[int]],
    num_cached: Sequence[int],
    remote_ids: Sequence[Sequence[int]],
    groups: Iterable[int],
    ratio: int = 2,
    remote_dcp_size: int | None = None,
) -> list[PairUnit]:
    """Exchange plan of one request, in group order.

    All three sequences are indexed like the worker indexes them, by transfer
    group; pair mode requires every KV cache group to be a transfer group, in
    the same order.

    Args:
        local_ids: D's uncached blocks per group: the pull targets.
        num_cached: D's prefix-cache hit per group, in blocks.
        remote_ids: P's block list per group.
        groups: The DCP-sharded attention groups.
        ratio: ``R``, D's DCP size over P's: a power of two.
        remote_dcp_size: P's DCP size ``W``, recorded on the units when
            ``ratio`` is above 2 (the worker then runs ``log2(R)`` stages).

    Returns:
        One unit per D block the source-0 ranks pull. Only the last unit of a
        group can lack sources.

    """
    staged = ratio > 2
    units = []
    for g in groups:
        local, remote, m = local_ids[g], remote_ids[g], num_cached[g]
        for i in range(num_pair_units(len(local), m, len(remote), ratio)):
            first = ratio * (m + i)
            units.append(
                PairUnit(
                    g,
                    local[i],
                    first + 1 < len(remote),
                    min(ratio, len(remote) - first) if staged else None,
                    remote_dcp_size if staged else None,
                )
            )
    return units


def exchange_strides(dcp_size: int, remote_dcp_size: int) -> list[int]:
    """Partner strides of the exchange stages from P DCP ``W`` to D DCP
    ``R W``: ``W, 2W, ..., R W / 2``. Raises unless ``R`` is a power of two
    of at least 2.

    Stage ``t`` is the pair exchange at stride ``W 2^t``: it swaps the stride
    bit of the rank with the lowest row bit, so after ``log2(R)`` stages rank
    ``r`` holds the tokens of residue ``r`` mod ``R W`` in interleave-1 order.
    """
    ratio, rest = divmod(dcp_size, remote_dcp_size)
    if rest or ratio < 2 or ratio & (ratio - 1):
        raise NixlPairModeError(
            f"DCP pair exchange needs a D DCP ({dcp_size}) that is P's "
            f"({remote_dcp_size}) times a power of two"
        )
    return [remote_dcp_size << t for t in range(ratio.bit_length() - 1)]


def all_exchange_strides(dcp_size: int) -> list[int]:
    """Every stride a P DCP size can need at this D DCP size (largest first):
    ``dcp_size / 2^k`` while it is an integer."""
    strides = []
    stride = dcp_size
    while stride % 2 == 0:
        stride //= 2
        strides.append(stride)
    return strides


def stage_units(
    units: Sequence[PairUnit], dcp_rank: int, stride: int, remote_dcp_size: int
) -> list[PairUnit]:
    """The units rank ``dcp_rank`` exchanges at stage ``stride`` (a staged
    exchange's ``exchange_strides``), with their stage partner flag.

    At stage ``t`` the pair holds the P blocks of sources ``[low, low + 2^t)``
    (parity 0) and ``[high, high + 2^t)`` (parity 1), ``high = low + 2^t``.
    Sources past the unit's ``sources`` do not exist and stand for zero
    blocks: without parity-1 sources the unit has no partner (rows
    ``[B/2, B)`` are zeroed, as in the one-stage exchange), and without
    parity-0 sources both ranks hold nothing yet and skip it. Partners compute
    the same list.
    """
    t = (stride // remote_dcp_size).bit_length() - 1
    low = ((dcp_rank // remote_dcp_size) >> (t + 1)) << (t + 1)
    high = low | (1 << t)
    return [
        PairUnit(u.group, u.block_id, high < u.sources, u.sources, remote_dcp_size)
        for u in units
        if low < u.sources
    ]


def expand_sub_block_ids(
    block_ids: Sequence[int],
    sub_blocks: int,
    num_tokens: int,
    sub_block_tokens: int,
) -> list[int]:
    """A prefiller's block list as ``sub_blocks`` sub-blocks per block, flat
    id ``sub_blocks * b + q``, ending at the sub-block of the last computed
    token.

    The list ends at the block holding token ``num_tokens - 1`` (P clips
    lookahead blocks, and a sliding window keeps only its tail), so the
    sub-blocks past that token are dropped from the end.

    Args:
        block_ids: P's blocks of one group.
        sub_blocks: ``X``, P's per-rank block over D's.
        num_tokens: Tokens P computed.
        sub_block_tokens: Tokens per sub-block: D's per-rank block times P's
            DCP size for a DCP-sharded group, else D's block.
    """
    num_blocks = cdiv(num_tokens, sub_block_tokens * sub_blocks)
    block_ids = list(block_ids)[:num_blocks]
    expanded = [sub_blocks * b + q for b in block_ids for q in range(sub_blocks)]
    past_end = sub_blocks * num_blocks - cdiv(num_tokens, sub_block_tokens)
    return expanded[: len(expanded) - past_end]


def check_pair_coverage(
    num_tokens: int,
    remote_num_tokens: int | None,
    remote_ids: Sequence[Sequence[int]],
    groups: Iterable[int],
    remote_block_tokens: int,
) -> None:
    """Raise unless P computed every token and block D loads.

    A short P would leave D's tail blocks zeroed, which is P/D configuration
    skew rather than a transfer failure.

    Args:
        num_tokens: Tokens D loads (the prompt minus the backoff).
        remote_num_tokens: Tokens P computed; None if P did not report them,
            which leaves the coverage unproven.
        remote_ids: P's block list per group.
        groups: The DCP-sharded attention groups.
        remote_block_tokens: Tokens per P block: block size times P's DCP size.

    """
    groups = list(groups)
    num_blocks = cdiv(num_tokens, remote_block_tokens)
    if (
        remote_num_tokens is None
        or remote_num_tokens < num_tokens
        or any(len(remote_ids[g]) < num_blocks for g in groups)
    ):
        computed = "unreported" if remote_num_tokens is None else remote_num_tokens
        raise NixlPairModeError(
            f"DCP pair exchange: D loads {num_tokens} tokens ({num_blocks} P blocks "
            f"of {remote_block_tokens} tokens), but P computed {computed} "
            f"tokens in {[len(remote_ids[g]) for g in groups]} blocks per group"
        )


@dataclass(frozen=True)
class PairLayout:
    """Rows one D rank moves for every unit. The rows are the same for every
    page: a row is a token's bytes in each layer page of the block."""

    dcp_rank: int
    partner: int
    parity: int
    """``c``: the parity of the P blocks this rank pulled, and the half it keeps.
    Its ``send`` fills half ``c`` of the partner's block."""
    block_size: int
    dcp_size: int | None = None
    """The DCP size; None: twice the partner distance (one-stage exchange)."""

    @property
    def stride(self) -> int:
        return abs(self.partner - self.dcp_rank)

    @property
    def group_size(self) -> int:
        return 2 * self.stride if self.dcp_size is None else self.dcp_size

    @property
    def half(self) -> int:
        return self.block_size // 2

    def pack_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows gathered into ``keep`` and into ``send``, in buffer order."""
        y = np.arange(self.half)
        return 2 * y + self.parity, 2 * y + 1 - self.parity

    def unpack_rows(self) -> tuple[np.ndarray, np.ndarray]:
        """Rows ``keep`` and ``recv`` are written to: half ``c`` and half
        ``1 - c``. Together they rewrite the whole block."""
        y = np.arange(self.half)
        return self.half * self.parity + y, self.half * (1 - self.parity) + y

    def zero_rows(self) -> np.ndarray:
        """Rows a unit without a partner zero-fills on both ranks: the half
        that P block ``2j + 1`` fills."""
        return np.arange(self.half, self.block_size)


def pair_layout(
    dcp_rank: int,
    dcp_size: int,
    remote_dcp_size: int,
    block_size: int,
    interleave: int,
    stride: int | None = None,
) -> PairLayout:
    """Row maps of D rank ``dcp_rank`` at the exchange stage of partner
    ``stride`` (default: P's DCP size, the first stage); raises unless pair
    mode applies: interleave 1, an even block size and a D DCP that is P's
    times a power of two (one stage at ratio 2, ``log2`` of it above)."""
    if interleave != 1 or block_size % 2:
        raise NixlPairModeError(
            "DCP pair exchange needs interleave 1 and an even block size; got "
            f"interleave {interleave}, block size {block_size}, D DCP {dcp_size} "
            f"and P DCP {remote_dcp_size}"
        )
    strides = exchange_strides(dcp_size, remote_dcp_size)
    stride = remote_dcp_size if stride is None else stride
    if stride not in strides:
        raise NixlPairModeError(
            f"DCP pair exchange: stride {stride} is not a stage of D DCP "
            f"{dcp_size} over P DCP {remote_dcp_size} (stages {strides})"
        )
    if not 0 <= dcp_rank < dcp_size:
        raise ValueError(f"DCP rank {dcp_rank} is outside DCP size {dcp_size}")
    parity = (dcp_rank // stride) % 2
    return PairLayout(
        dcp_rank=dcp_rank,
        partner=dcp_rank - stride if parity else dcp_rank + stride,
        parity=parity,
        block_size=block_size,
        dcp_size=None if len(strides) == 1 else dcp_size,
    )


# ----------------------------------------------------------------------------
# Row tables
# ----------------------------------------------------------------------------


class PairArrayKind(enum.Enum):
    """How a layer page stores one array's rows."""

    ROW = "row"
    """Token-major rows filling the page: MLA latent or drafter KV."""
    INDEX_VALUE = "index_value"
    """Indexer values: each kernel page holds its rows' values first ..."""
    INDEX_SCALE = "index_scale"
    """... then their scales."""


@dataclass(frozen=True)
class PairRegion:
    """One NIXL region of a DCP-sharded attention layer: its page of block
    ``b`` is ``page_len`` bytes at ``base_addr + b * block_stride``."""

    layer_name: str
    spec: KVCacheSpec
    base_addr: int
    page_len: int
    block_stride: int


@dataclass(frozen=True)
class PairRowArray:
    """Rows of one layer page. Row ``y`` of block ``b`` is ``width`` bytes at
    ``page_offset + b * S + (y // R) * subpage_stride + offset + (y % R) * width``
    from the table's base, ``S`` being its block stride and ``R``
    ``rows_per_subpage``."""

    layer_name: str
    kind: PairArrayKind
    page_offset: int
    page_len: int
    width: int
    rows_per_subpage: int
    subpage_stride: int
    offset: int


@dataclass(frozen=True)
class PairRowTable:
    """Every exchanged row of one group's blocks, as byte arrays."""

    base_addr: int
    block_stride: int
    block_size: int
    arrays: tuple[PairRowArray, ...]

    @property
    def half_bytes(self) -> int:
        """``H``: one unit's bytes in ``keep``, ``send`` and ``recv``."""
        return self.block_size // 2 * sum(a.width for a in self.arrays)

    def segments(self) -> list[tuple[int, int]]:
        """Byte range of each array within a unit's ``H`` bytes, whose half
        rows are stored array by array, row-major."""
        bounds = np.cumsum([0] + [self.block_size // 2 * a.width for a in self.arrays])
        return list(zip(bounds[:-1].tolist(), bounds[1:].tolist()))

    def row_offsets(
        self, array: PairRowArray, block_ids: Sequence[int], rows: Sequence[int]
    ) -> np.ndarray:
        """int64 ``[len(block_ids), len(rows)]`` byte offsets from ``base_addr``
        of the given rows of each block."""
        b = np.asarray(block_ids, dtype=np.int64)[:, None]
        y = np.asarray(rows, dtype=np.int64)[None, :]
        subpage, row = np.divmod(y, array.rows_per_subpage)
        return (
            array.page_offset
            + b * self.block_stride
            + subpage * array.subpage_stride
            + array.offset
            + row * array.width
        )


def _rejected(region: PairRegion, reason: str) -> NixlPairModeError:
    return NixlPairModeError(
        f"DCP pair exchange cannot exchange layer {region.layer_name}: {reason}"
    )


def _region_arrays(
    region: PairRegion,
    page_offset: int,
    index_kernel_rows: int | None,
    index_value_bytes: int | None,
) -> list[PairRowArray]:
    """Arrays of one whitelisted region; raises for any other page."""
    spec, page_len = region.spec, region.page_len
    if not (
        isinstance(spec, MLAAttentionSpec)
        and spec.dcp_sharded
        and spec.num_heads == 1
        and spec.tokens_per_state == 1
    ):
        raise _rejected(region, f"not a DCP-sharded single-head MLA page: {spec}")
    block_size, width = spec.block_size, spec.state_content_size_bytes
    if page_len != block_size * width:
        raise _rejected(
            region, f"{page_len}-byte page is not {block_size} rows of {width} bytes"
        )
    if spec.cache_role != SparseCacheRole.INDEXER:
        if spec.cache_dtype_str not in _ROW_KV_CACHE_DTYPES:
            raise _rejected(region, f"KV cache dtype {spec.cache_dtype_str}")
        return [
            PairRowArray(
                region.layer_name,
                PairArrayKind.ROW,
                page_offset,
                page_len,
                width,
                rows_per_subpage=block_size,
                subpage_stride=page_len,
                offset=0,
            )
        ]
    rows, values = index_kernel_rows, index_value_bytes
    if (
        rows is None
        or values is None
        or spec.dtype != torch.uint8
        or not 0 < values < width
        or block_size % rows
    ):
        raise _rejected(
            region,
            f"{block_size} {spec.dtype} indexer rows of {width} bytes are not "
            f"{rows}-row kernel pages of {values}-byte values and their scales",
        )
    return [
        PairRowArray(
            region.layer_name,
            kind,
            page_offset,
            page_len,
            row_width,
            rows_per_subpage=rows,
            subpage_stride=rows * width,
            offset=offset,
        )
        for kind, row_width, offset in (
            (PairArrayKind.INDEX_VALUE, values, 0),
            (PairArrayKind.INDEX_SCALE, width - values, rows * values),
        )
    ]


def build_pair_row_table(
    regions: Sequence[PairRegion],
    *,
    index_kernel_rows: int | None = None,
    index_value_bytes: int | None = None,
) -> PairRowTable:
    """Row table of one DCP-sharded attention group, from its NIXL regions.

    Only these pages are exchanged; any other raises naming the layer:
    - MLA pages (latent or drafter): a DCP-sharded ``MLAAttentionSpec`` with one
      KV head and one token per state, an fp8, fp8_ds_mla or nvfp4_ds_mla KV
      cache, and rows of ``w`` bytes filling the page (``page_len == B * w``).
    - Indexer pages: ``cache_role == INDEXER`` uint8 rows filling the page,
      stored as kernel pages of ``index_kernel_rows`` rows that hold the rows'
      ``index_value_bytes`` values, then their scales.
    All regions must share the block size and block stride, and a block's pages
    must be disjoint and fit within one block stride.

    Args:
        regions: The group's regions, in NIXL region order.
        index_kernel_rows: Rows per kernel page of the indexer cache.
        index_value_bytes: Value bytes of an indexer row; the rest are scales.

    Returns:
        The table, its arrays in region order (indexer values before scales).

    """
    if not regions:
        raise NixlPairModeError("DCP pair exchange: no attention region to exchange")
    block_size = regions[0].spec.block_size
    block_stride = regions[0].block_stride
    base_addr = min(region.base_addr for region in regions)
    arrays: list[PairRowArray] = []
    for region in regions:
        if region.spec.block_size != block_size or region.block_stride != block_stride:
            raise _rejected(
                region,
                f"block size {region.spec.block_size} and stride "
                f"{region.block_stride} differ from {block_size} and {block_stride}",
            )
        arrays += _region_arrays(
            region, region.base_addr - base_addr, index_kernel_rows, index_value_bytes
        )

    pages = sorted((r.base_addr, r.page_len, r.layer_name) for r in regions)
    for (addr, length, name), (next_addr, _, next_name) in zip(pages, pages[1:]):
        if addr + length > next_addr:
            raise NixlPairModeError(
                f"DCP pair exchange: pages of layers {name} and {next_name} overlap"
            )
    if pages[-1][0] + pages[-1][1] - pages[0][0] > block_stride:
        raise NixlPairModeError(
            f"DCP pair exchange: pages of layers {pages[0][2]} to {pages[-1][2]} "
            f"span more than their block stride {block_stride}"
        )
    return PairRowTable(base_addr, block_stride, block_size, tuple(arrays))


# ----------------------------------------------------------------------------
# Torch reference: the test oracle. Never on a serving path.
# ----------------------------------------------------------------------------


def _array_view(
    buf: torch.Tensor, table: PairRowTable, array: PairRowArray, num_blocks: int
) -> torch.Tensor:
    """``[num_blocks, B // R, R, w]`` view of one array of a flat uint8 buffer
    that holds the table's address range."""
    assert buf.dtype == torch.uint8 and buf.dim() == 1
    start = table.base_addr + array.page_offset + array.offset - buf.data_ptr()
    assert start >= 0, "the buffer does not hold the table's addresses"
    rows = array.rows_per_subpage
    return buf.as_strided(
        (num_blocks, table.block_size // rows, rows, array.width),
        (table.block_stride, array.subpage_stride, array.width, 1),
        buf.storage_offset() + start,
    )


def _row_index(
    blocks: Sequence[int],
    rows: np.ndarray,
    rows_per_subpage: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    """Index of ``rows`` of each block into an ``_array_view``."""
    subpage, row = np.divmod(rows, rows_per_subpage)
    return (
        torch.as_tensor(blocks, dtype=torch.long, device=device)[:, None],
        torch.as_tensor(subpage, dtype=torch.long, device=device),
        torch.as_tensor(row, dtype=torch.long, device=device),
    )


def reference_pack(
    buf: torch.Tensor,
    table: PairRowTable,
    layout: PairLayout,
    block_ids: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``keep`` and ``send``, ``[len(block_ids), H]`` uint8 each.

    Args:
        buf: The rank's KV storage as a flat uint8 tensor.
        table: Row table addressing ``buf``.
        layout: The rank's row maps.
        block_ids: The units' blocks, in plan order.

    """
    if not block_ids:
        empty = torch.empty((0, table.half_bytes), dtype=torch.uint8, device=buf.device)
        return empty, empty.clone()
    keep: list[torch.Tensor] = []
    send: list[torch.Tensor] = []
    for array in table.arrays:
        view = _array_view(buf, table, array, max(block_ids) + 1)
        for out, rows in zip((keep, send), layout.pack_rows()):
            index = _row_index(block_ids, rows, array.rows_per_subpage, buf.device)
            out.append(view[index].flatten(1))
    return torch.cat(keep, 1), torch.cat(send, 1)


def reference_unpack(
    buf: torch.Tensor,
    table: PairRowTable,
    layout: PairLayout,
    units: Sequence[PairUnit],
    keep: torch.Tensor,
    recv: torch.Tensor,
) -> None:
    """Rewrite the units' blocks of ``buf`` in interleave-1 order, in place.

    Args:
        buf: The rank's KV storage as a flat uint8 tensor.
        table: Row table addressing ``buf``.
        layout: The rank's row maps.
        units: The units ``keep`` and ``recv`` were packed for, in order.
        keep: This rank's ``keep``.
        recv: The partner's ``send``.

    """
    if not units:
        return
    device = buf.device
    block_ids = [u.block_id for u in units]
    lone = torch.as_tensor(
        [i for i, u in enumerate(units) if not u.has_partner],
        dtype=torch.long,
        device=device,
    )
    keep_rows, recv_rows = (
        torch.as_tensor(rows, device=device) for rows in layout.unpack_rows()
    )
    zero_rows = torch.as_tensor(layout.zero_rows(), device=device)
    all_rows = np.arange(table.block_size)
    for array, (lo, hi) in zip(table.arrays, table.segments()):
        half_shape = (len(units), layout.half, array.width)
        rows = torch.empty(
            (len(units), table.block_size, array.width),
            dtype=torch.uint8,
            device=device,
        )
        rows[:, keep_rows] = keep[:, lo:hi].reshape(half_shape)
        rows[:, recv_rows] = recv[:, lo:hi].reshape(half_shape)
        rows[lone[:, None], zero_rows] = 0
        view = _array_view(buf, table, array, max(block_ids) + 1)
        view[_row_index(block_ids, all_rows, array.rows_per_subpage, device)] = rows


def reference_pair_exchange(
    buffers: Sequence[torch.Tensor],
    tables: Sequence[Mapping[int, PairRowTable]],
    units: Sequence[PairUnit],
) -> None:
    """Run the exchange of ``units`` on every D rank, in place.

    The buffers hold today's pull placement; afterwards each unit's block holds
    its rank's interleave-1 rows.

    Args:
        buffers: Each D rank's KV storage as a flat uint8 tensor, by DCP rank.
        tables: Each D rank's row table per group.
        units: The step's units. D rank ``r`` pairs with ``(r + W) % 2W``,
            ``2W`` being the number of buffers.

    """
    dcp_size = len(buffers)
    assert dcp_size % 2 == 0 and len(tables) == dcp_size
    assert len({(u.group, u.block_id) for u in units}) == len(units)
    for group in dict.fromkeys(u.group for u in units):
        by_remote: dict[int, list[PairUnit]] = {}
        for u in units:
            if u.group == group:
                remote = u.remote_dcp_size or dcp_size // 2
                by_remote.setdefault(remote, []).append(u)
        for remote, group_units in by_remote.items():
            for stride in exchange_strides(dcp_size, remote):
                _reference_stage(buffers, tables, group, group_units, remote, stride)


def _reference_stage(
    buffers: Sequence[torch.Tensor],
    tables: Sequence[Mapping[int, PairRowTable]],
    group: int,
    units: Sequence[PairUnit],
    remote_dcp_size: int,
    stride: int,
) -> None:
    """One exchange stage of ``units`` on every D rank, in place."""
    dcp_size = len(buffers)
    layouts = [
        pair_layout(
            r, dcp_size, remote_dcp_size, tables[r][group].block_size, 1, stride
        )
        for r in range(dcp_size)
    ]
    rank_units = [
        stage_units(units, r, stride, remote_dcp_size) for r in range(dcp_size)
    ]
    packed = [
        reference_pack(
            buffers[r],
            tables[r][group],
            layouts[r],
            [u.block_id for u in rank_units[r]],
        )
        for r in range(dcp_size)
    ]
    for r, layout in enumerate(layouts):
        reference_unpack(
            buffers[r],
            tables[r][group],
            layout,
            rank_units[r],
            keep=packed[r][0],
            recv=packed[layout.partner][1],
        )


def reference_peer_gather(
    buffers: Sequence[torch.Tensor],
    tables: Sequence[Mapping[int, PairRowTable]],
    units: Sequence[PairUnit],
) -> None:
    """The exchange of ``units`` as one gather per unit (``SmPeerGather``), in
    place: D rank ``r = p + W s`` writes rows ``R k + s`` of rank ``p + W q``'s
    block into its rows ``q B / R + k`` for every ``q`` below the unit's
    sources, and zeros for the others. Equals ``reference_pair_exchange``."""
    dcp_size = len(buffers)
    sources = []
    for u in units:
        remote = u.remote_dcp_size or dcp_size // 2
        sources.append((u, remote))
    for group in dict.fromkeys(u.group for u in units):
        for u, remote in sources:
            if u.group != group:
                continue
            ratio = dcp_size // remote
            old = []
            for r in range(dcp_size):
                table = tables[r][group]
                old.append(
                    [
                        _array_view(buffers[r], table, a, u.block_id + 1)[u.block_id]
                        .reshape(table.block_size, a.width)
                        .clone()
                        for a in table.arrays
                    ]
                )
            for r in range(dcp_size):
                table = tables[r][group]
                p, s = r % remote, r // remote
                q_rows = table.block_size // ratio
                for i, a in enumerate(table.arrays):
                    rows = torch.zeros_like(old[r][i])
                    for q in range(min(ratio, u.sources)):
                        rows[q * q_rows : (q + 1) * q_rows] = old[p + remote * q][i][
                            s::ratio
                        ]
                    view = _array_view(buffers[r], table, a, u.block_id + 1)
                    view[u.block_id] = rows.reshape(view.shape[1:])


def reference_read_pages(
    dst: torch.Tensor,
    dst_table: PairRowTable,
    dst_blocks: Sequence[int],
    src: torch.Tensor,
    src_table: PairRowTable,
    src_blocks: Sequence[int],
) -> None:
    """Copy every page of ``src_blocks`` into ``dst_blocks``, as a NIXL READ
    of whole pages does."""
    assert len(dst_blocks) == len(src_blocks)
    assert dst_table.block_size == src_table.block_size
    if not dst_blocks:
        return
    for d, s in zip(dst_table.arrays, src_table.arrays, strict=True):
        assert (d.width, d.rows_per_subpage, d.subpage_stride, d.offset) == (
            s.width,
            s.rows_per_subpage,
            s.subpage_stride,
            s.offset,
        )
        dst_view = _array_view(dst, dst_table, d, max(dst_blocks) + 1)
        src_view = _array_view(src, src_table, s, max(src_blocks) + 1)
        dst_view[torch.as_tensor(dst_blocks, device=dst.device)] = src_view[
            torch.as_tensor(src_blocks, device=src.device)
        ].to(dst.device)


def reference_zero_pages(
    buf: torch.Tensor, table: PairRowTable, block_ids: Sequence[int]
) -> None:
    """Zero every page of the given blocks, as unwritten-page zeroing does."""
    if not block_ids:
        return
    for array in table.arrays:
        view = _array_view(buf, table, array, max(block_ids) + 1)
        view[torch.as_tensor(block_ids, device=buf.device)] = 0


# ----------------------------------------------------------------------------
# Exchanger: Triton pack/unpack and one NCCL round with the partner per chunk
# ----------------------------------------------------------------------------

# Vectors one program moves into or out of each buffer, and its warps.
_TILE_VECTORS = 256
_NUM_WARPS = 4
# Warm-up fails startup below this much free device memory.
_MIN_FREE_BYTES = 1 << 30
# One-unit NCCL swaps timed at warm-up; the fastest is logged.
_TIMED_SWAPS = 3
_STAMP_MAGIC = int.from_bytes(b"NIXLPAIR", "big")
# Settings that decide NCCL's transport and P2P channels between the partners.
_NCCL_TRANSPORT_ENV = (
    "NCCL_MNNVL_ENABLE",
    "NCCL_P2P_DISABLE",
    "NCCL_P2P_LEVEL",
    "NCCL_NET",
    "NCCL_IB_DISABLE",
    "NCCL_SHM_DISABLE",
    "NCCL_CUMEM_ENABLE",
    "NCCL_NVLS_ENABLE",
    "NCCL_MIN_P2P_NCHANNELS",
    "NCCL_MAX_P2P_NCHANNELS",
)


@triton.jit
def _row_words(
    row,
    column,
    subpage_words,
    ROW_WORDS: tl.constexpr,
    ROWS_PER_SUBPAGE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    """int32 offsets in words, from the array's page, of word ``column`` of
    ``row``."""
    if ROWS_PER_SUBPAGE >= BLOCK_ROWS:
        words = row * ROW_WORDS + column
    else:
        subpage = row // ROWS_PER_SUBPAGE
        within = row % ROWS_PER_SUBPAGE
        words = subpage * subpage_words + within * ROW_WORDS + column
    return words


@triton.jit
def _pair_rows(
    units_ptr,
    arrays_ptr,
    keep_ptr,
    other_ptr,
    unit,
    array,
    tile,
    PACK: tl.constexpr,
    PARITY: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HALF_WORDS: tl.constexpr,
    WIDTH: tl.constexpr,
    VEC: tl.constexpr,
    ROWS_PER_SUBPAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    """Pack or unpack ``TILE`` vectors of ``VEC`` bytes of one array of one
    unit's block. Packing gathers rows ``2y + c`` into ``keep`` and ``2y + 1 -
    c`` into ``send``; unpacking writes ``keep`` to rows ``HALF * c + y``,
    ``recv`` to rows ``HALF * (1 - c) + y``, and zeros to rows ``[HALF, 2 *
    HALF)`` of a unit without partner. Both rows are loaded before either is
    stored. Page addresses are absolute int64, offsets within a page int32."""
    LANES: tl.constexpr = VEC // 4
    VECTORS_PER_ROW: tl.constexpr = WIDTH // VEC
    NUM_VECTORS: tl.constexpr = HALF * VECTORS_PER_ROW

    block = tl.load(units_ptr + unit * 2)
    page = tl.load(arrays_ptr + array * 3) + block * BLOCK_STRIDE
    page = tl.multiple_of(tl.cast(page, tl.pointer_type(tl.int32)), VEC)
    subpage_words = tl.load(arrays_ptr + array * 3 + 1).to(tl.int32)
    buffer = unit.to(tl.int64) * HALF_WORDS + tl.load(arrays_ptr + array * 3 + 2)
    keep_buffer = tl.multiple_of(keep_ptr + buffer, VEC)
    other_buffer = tl.multiple_of(other_ptr + buffer, VEC)

    vector = tile * TILE + tl.arange(0, TILE)
    y = vector // VECTORS_PER_ROW
    column = (vector - y * VECTORS_PER_ROW) * LANES
    if PACK:
        keep_row = 2 * y + PARITY
        other_row = 2 * y + 1 - PARITY
    else:
        keep_row = HALF * PARITY + y
        other_row = HALF * (1 - PARITY) + y
    lanes = tl.arange(0, LANES)[None, :]
    keep_words = _row_words(
        keep_row, column, subpage_words, WIDTH // 4, ROWS_PER_SUBPAGE, 2 * HALF
    )
    other_words = _row_words(
        other_row, column, subpage_words, WIDTH // 4, ROWS_PER_SUBPAGE, 2 * HALF
    )
    keep_rows = page + tl.multiple_of(keep_words, LANES)[:, None] + lanes
    other_rows = page + tl.multiple_of(other_words, LANES)[:, None] + lanes
    words = tl.multiple_of(vector * LANES, LANES)[:, None] + lanes
    mask = None if NUM_VECTORS % TILE == 0 else (vector < NUM_VECTORS)[:, None]

    if PACK:
        keep = tl.load(keep_rows, mask=mask)
        other = tl.load(other_rows, mask=mask)
        tl.store(keep_buffer + words, keep, mask=mask)
        tl.store(other_buffer + words, other, mask=mask)
    else:
        # Half 1 comes from P block 2j + 1, which a unit without partner lacks.
        has_partner = tl.load(units_ptr + unit * 2 + 1).to(tl.int32)
        half_1 = (vector < has_partner * NUM_VECTORS)[:, None]
        if PARITY == 0:
            keep = tl.load(keep_buffer + words, mask=mask)
            other = tl.load(other_buffer + words, mask=half_1, other=0)
        else:
            keep = tl.load(keep_buffer + words, mask=half_1, other=0)
            other = tl.load(other_buffer + words, mask=mask)
        tl.store(keep_rows, keep, mask=mask)
        tl.store(other_rows, other, mask=mask)


@triton.jit
def _pair_row_class(
    units_ptr,
    arrays_ptr,
    keep_ptr,
    other_ptr,
    unit,
    program,
    PACK: tl.constexpr,
    PARITY: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HALF_WORDS: tl.constexpr,
    ROW_CLASS: tl.constexpr,
):
    """Move the tile of ``program`` if it is one of ``ROW_CLASS``'s; see
    ``_LaunchPlan.constants``."""
    WIDTH: tl.constexpr = ROW_CLASS[0]
    VEC: tl.constexpr = ROW_CLASS[1]
    ROWS_PER_SUBPAGE: tl.constexpr = ROW_CLASS[2]
    TILE: tl.constexpr = ROW_CLASS[3]
    TILES: tl.constexpr = ROW_CLASS[4]
    FIRST_ARRAY: tl.constexpr = ROW_CLASS[5]
    FIRST_PROGRAM: tl.constexpr = ROW_CLASS[6]
    END_PROGRAM: tl.constexpr = ROW_CLASS[7]
    if (program >= FIRST_PROGRAM) & (program < END_PROGRAM):
        _pair_rows(
            units_ptr,
            arrays_ptr,
            keep_ptr,
            other_ptr,
            unit,
            FIRST_ARRAY + (program - FIRST_PROGRAM) // TILES,
            (program - FIRST_PROGRAM) % TILES,
            PACK,
            PARITY,
            HALF,
            BLOCK_STRIDE,
            HALF_WORDS,
            WIDTH,
            VEC,
            ROWS_PER_SUBPAGE,
            TILE,
        )


@triton.jit
def _pair_rows_kernel(
    units_ptr,  # [n, 2] int64: block id, has partner
    arrays_ptr,  # [num_arrays, 3] int64: see _LaunchPlan.arrays
    keep_ptr,  # [K, H / 4] int32
    other_ptr,  # [K, H / 4] int32: send when packing, recv when unpacking
    PACK: tl.constexpr,
    PARITY: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HALF_WORDS: tl.constexpr,
    CLASSES: tl.constexpr,
):
    """Pack or unpack every array of one chunk. Grid: (programs per unit,
    units); a unit's programs take each row class's arrays tile by tile."""
    unit = tl.program_id(1)
    program = tl.program_id(0)
    for i in tl.static_range(len(CLASSES)):
        _pair_row_class(
            units_ptr,
            arrays_ptr,
            keep_ptr,
            other_ptr,
            unit,
            program,
            PACK,
            PARITY,
            HALF,
            BLOCK_STRIDE,
            HALF_WORDS,
            CLASSES[i],
        )


@dataclass(frozen=True)
class _RowClass:
    """Arrays of one row width and sub-page height."""

    width: int
    rows_per_subpage: int
    vector_bytes: int
    tile: int
    num_tiles: int
    num_arrays: int


class _LaunchPlan(NamedTuple):
    """The launch that packs or unpacks a chunk: every row class in one."""

    arrays: torch.Tensor
    """``[num_arrays, 3]`` int64, class by class: address of the array in
    block 0, its sub-page stride in words, and the offset of its half rows in
    a unit's ``H`` bytes in words."""
    num_programs: int
    """Programs per unit."""
    constants: dict[str, Any]
    """The kernel's constants. ``CLASSES`` holds each row class's width, copy
    bytes, rows per sub-page, tile, tiles per array, first array, and first
    and end program."""

    def rebased(self, delta: int) -> "_LaunchPlan":
        """The plan with its arrays ``delta`` bytes further."""
        arrays = self.arrays.clone()
        arrays[:, 0] += delta
        return self._replace(arrays=arrays)


def _vector_bytes(*values: int) -> int:
    """The widest copy, of 16, 8 or 4 bytes, that every value is a multiple
    of; 0 if none."""
    return next((v for v in (16, 8, 4) if all(x % v == 0 for x in values)), 0)


def _row_classes(
    table: PairRowTable,
) -> list[tuple[_RowClass, list[tuple[int, int, int]]]]:
    """The table's arrays grouped by row width and sub-page height, each with
    its arrays' address in block 0, sub-page stride and offset in ``H``."""
    members: dict[tuple[int, int], list[tuple[PairRowArray, int]]] = {}
    for array, (start, _) in zip(table.arrays, table.segments()):
        key = (array.width, array.rows_per_subpage)
        members.setdefault(key, []).append((array, start))
    classes = []
    for (width, rows), arrays in members.items():
        entries = [
            (table.base_addr + a.page_offset + a.offset, a.subpage_stride, start)
            for a, start in arrays
        ]
        vector_bytes = _vector_bytes(
            table.block_stride,
            table.half_bytes,
            width,
            *(value for entry in entries for value in entry),
        )
        if not vector_bytes:
            raise NixlPairModeError(
                f"DCP pair exchange: the {width}-byte rows of layers "
                f"{sorted({a.layer_name for a, _ in arrays})} are not 4-byte aligned"
            )
        vectors = table.block_size // 2 * width // vector_bytes
        tile = min(_TILE_VECTORS, 1 << (vectors - 1).bit_length())
        row_class = _RowClass(
            width=width,
            rows_per_subpage=rows,
            vector_bytes=vector_bytes,
            tile=tile,
            num_tiles=cdiv(vectors, tile),
            num_arrays=len(entries),
        )
        classes.append((row_class, entries))
    return classes


def _launch_plan(
    table: PairRowTable,
    classes: Sequence[tuple[_RowClass, list[tuple[int, int, int]]]],
    parity: int,
    device: torch.device,
) -> _LaunchPlan:
    """One launch per chunk for all the row classes."""
    arrays = torch.tensor(
        [
            (addr, stride // 4, start // 4)
            for _, entries in classes
            for addr, stride, start in entries
        ],
        dtype=torch.int64,
        device=device,
    )
    constants = []
    first_array = first_program = 0
    for row_class, _ in classes:
        end_program = first_program + row_class.num_arrays * row_class.num_tiles
        constants.append(
            (
                row_class.width,
                row_class.vector_bytes,
                row_class.rows_per_subpage,
                row_class.tile,
                row_class.num_tiles,
                first_array,
                first_program,
                end_program,
            )
        )
        first_array += row_class.num_arrays
        first_program = end_program
    return _LaunchPlan(
        arrays=arrays,
        num_programs=first_program,
        constants=dict(
            PARITY=parity,
            HALF=table.block_size // 2,
            BLOCK_STRIDE=table.block_stride,
            HALF_WORDS=table.half_bytes // 4,
            CLASSES=tuple(constants),
        ),
    )


def _unit_rows(units: Sequence[PairUnit]) -> list[list[int]]:
    """(block id, has partner) of each unit, for the kernels. A list: it
    stages straight into pinned memory."""
    return [[u.block_id, int(u.has_partner)] for u in units]


def _p2p_op(op: Any, tensor: torch.Tensor, peer: int) -> torch.distributed.P2POp:
    """A P2P op for a device communicator. As in elastic_execute.py, it skips
    ``P2POp.__init__``, which needs a torch process group: PyNccl reads only
    the op, the tensor and the group peer."""
    p2p = object.__new__(torch.distributed.P2POp)
    p2p.op, p2p.tensor, p2p.group_peer = op, tensor, peer
    p2p.peer, p2p.group, p2p.tag = peer, None, 0
    return p2p


def _dcp_communicator(layout: PairLayout) -> Any:
    """The DCP group's device communicator, which must send through PyNccl
    between the layout's ranks: raw PyNccl returns silently when disabled,
    while the device communicator raises."""
    try:
        group = get_dcp_group()
    except AssertionError as e:
        raise NixlPairModeError(
            "DCP pair exchange: the DCP group is not initialized"
        ) from e
    communicator = group.device_communicator
    pynccl = getattr(communicator, "pynccl_comm", None)
    if pynccl is None or pynccl.disabled:
        state = "missing" if pynccl is None else "disabled"
        raise NixlPairModeError(
            "DCP pair exchange needs the DCP group's PyNccl communicator, which "
            f"is {state} (device communicator: {type(communicator).__name__})"
        )
    dcp_size = layout.group_size
    if (group.rank_in_group, group.world_size) != (layout.dcp_rank, dcp_size):
        raise NixlPairModeError(
            f"DCP pair exchange: DCP rank {layout.dcp_rank} of {dcp_size} is rank "
            f"{group.rank_in_group} of {group.world_size} in the DCP group"
        )
    return communicator


def _digest(text: str) -> int:
    """A 63-bit hash of ``text``, the same in every process."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def _fill_byte(dcp_rank: int) -> int:
    """The non-zero byte a rank fills its warm-up scratch block with."""
    return dcp_rank % 255 + 1


class _Stamp(NamedTuple):
    """What a rank tells its partner at warm-up, as int64 words."""

    magic: int
    dcp_rank: int
    partner: int
    parity: int
    block_size: int
    block_stride: int
    half_bytes: int
    chunk_units: int
    num_arrays: int
    signature: int
    host: int

    @property
    def geometry(self) -> tuple[int, ...]:
        """The fields partners must share."""
        return (
            self.block_size,
            self.block_stride,
            self.half_bytes,
            self.chunk_units,
            self.num_arrays,
            self.signature,
        )

    def describe(self) -> str:
        return (
            f"DCP rank {self.dcp_rank} (partner {self.partner}, parity "
            f"{self.parity}; {self.block_size}-row blocks {self.block_stride} B "
            f"apart, {self.num_arrays} arrays of {self.half_bytes} B per half "
            f"block, {self.chunk_units} units per round, signature "
            f"{self.signature:016x})"
        )


def _pair_problem(ours: _Stamp, theirs: _Stamp) -> str | None:
    """Why two warm-up stamps do not pair, or None. Symmetric, so partners
    raise together instead of one of them waiting in NCCL."""
    if ours.magic != _STAMP_MAGIC or theirs.magic != _STAMP_MAGIC:
        return "a stamp does not come from a DCP pair exchange warm-up"
    if (ours.partner, theirs.partner) != (theirs.dcp_rank, ours.dcp_rank):
        return "the ranks are not each other's partner"
    if ours.parity + theirs.parity != 1:
        return "both ranks keep the same half"
    if ours.geometry != theirs.geometry:
        return "their row tables or chunking differ"
    return None


class DcpPairExchanger:
    """The DCP pair exchange of one D rank.

    Built once the KV caches are registered. ``warm_up`` then runs once on
    every rank, and ``exchange`` in every step with units, on all ranks of the
    DCP group with the same units. Each chunk of units is packed (the rows this
    rank keeps and sends), swapped with the partner in one NCCL round, and
    unpacked (the blocks rewritten in interleave-1 order), all on the current
    stream. Packing reads a chunk's every row before unpacking writes any, so
    the blocks are rewritten in place.

    Args:
        table: Row table of the rank's DCP-sharded attention group.
        layout: The rank's row maps; its partner is the NCCL peer.
        device: The KV cache device.
        chunk_units: Units per NCCL round, ``K``: ``keep``, ``send`` and
            ``recv`` are ``[K, H]`` uint8.
        communicator: Anything with ``batch_isend_irecv(list[P2POp])``. By
            default the DCP group's device communicator, which raises if its
            PyNccl is unavailable.

    """

    def __init__(
        self,
        table: PairRowTable,
        layout: PairLayout,
        device: torch.device,
        *,
        chunk_units: int = 4,
        communicator: Any | None = None,
    ):
        if table.block_size != layout.block_size:
            raise NixlPairModeError(
                f"DCP pair exchange: {table.block_size}-row blocks, but a layout "
                f"for {layout.block_size}-row blocks"
            )
        if chunk_units < 1:
            raise ValueError(f"chunk_units must be positive, got {chunk_units}")
        self.table = table
        self.layout = layout
        self.device = torch.device(device)
        self.chunk_units = chunk_units
        self._communicator = (
            _dcp_communicator(layout) if communicator is None else communicator
        )
        classes = _row_classes(table)
        self._classes = [row_class for row_class, _ in classes]
        self._plan = _launch_plan(table, classes, layout.parity, self.device)
        shape = (chunk_units, table.half_bytes)
        self.keep = torch.empty(shape, dtype=torch.uint8, device=self.device)
        self.send = torch.empty_like(self.keep)
        self.recv = torch.empty_like(self.keep)
        # The kernels move 4-byte words, which every row width is made of.
        self._words = {
            name: getattr(self, name).view(torch.int32)
            for name in ("keep", "send", "recv")
        }
        # The NCCL round of n units, n <= K.
        self._swaps = [
            (
                _p2p_op(torch.distributed.isend, self.send[:n], layout.partner),
                _p2p_op(torch.distributed.irecv, self.recv[:n], layout.partner),
            )
            for n in range(chunk_units + 1)
        ]

    def for_layout(self, layout: PairLayout) -> "DcpPairExchanger":
        """The exchanger of another stage of this rank (``layout``'s partner
        and parity), sharing the table, communicator and buffers: stages run
        one after another on the same stream."""
        if (layout.dcp_rank, layout.block_size) != (
            self.layout.dcp_rank,
            self.layout.block_size,
        ):
            raise NixlPairModeError(
                "DCP pair exchange: a stage layout of another rank or block size"
            )
        stage = copy.copy(self)
        stage.layout = layout
        stage._plan = _launch_plan(
            self.table,
            _row_classes(self.table),
            layout.parity,
            self.device,
        )
        stage._swaps = [
            (
                _p2p_op(torch.distributed.isend, self.send[:n], layout.partner),
                _p2p_op(torch.distributed.irecv, self.recv[:n], layout.partner),
            )
            for n in range(self.chunk_units + 1)
        ]
        return stage

    @property
    def signature(self) -> tuple:
        """What partners must share: the row geometry, in table order (the
        buffers' layout), and the chunking. Never addresses."""
        table = self.table
        arrays = tuple(
            (
                a.layer_name,
                a.kind.value,
                a.page_offset,
                a.page_len,
                a.width,
                a.rows_per_subpage,
                a.subpage_stride,
                a.offset,
            )
            for a in table.arrays
        )
        return (
            table.block_size,
            table.block_stride,
            table.half_bytes,
            self.chunk_units,
            arrays,
        )

    def exchange(
        self,
        units: Sequence[PairUnit],
        side: "torch.cuda.Stream | None" = None,
    ) -> None:
        """Swap the units' rows with the partner and rewrite their blocks in
        interleave-1 order, queued without a host sync.

        Args:
            units: The step's units of this rank's group, distinct blocks in
                metadata order. Every rank of the DCP group passes the same
                units: each chunk of ``chunk_units`` is one round with the
                partner.
            side: None: pack, swap and unpack on the current stream. Else the
                packs run on the current stream and each chunk's swap and
                unpack on ``side`` (see ``_run``).

        """
        if units:
            rows = async_tensor_h2d(_unit_rows(units), self.device, torch.int64)
            self._run(units, rows, self._plan, side)

    def record_event(self) -> torch.cuda.Event:
        """An event on the current stream, after every exchange queued so
        far."""
        event = torch.cuda.Event()
        event.record(current_stream())
        return event

    def warm_up(self) -> None:
        """Compile the kernels and check the partner, once on every rank.

        Partners first swap fixed-size stamps of their DCP ranks and
        signatures, so skewed partners both fail here, naming both sides,
        before any message whose size depends on the geometry. A scratch block
        filled with this rank's byte then goes through pack, NCCL and unpack,
        which compiles the pack and unpack kernels; half ``c`` of each array must
        come back with this rank's byte and the other half with the partner's.
        Logs what decides the NCCL transport, the buffer bytes and the free
        device memory before and after.

        Raises:
            NixlPairModeError: If the partner does not pair, the scratch block
                comes back wrong, or less than 1 GiB of device memory is free.

        """
        free_before = torch.accelerator.get_memory_info(self.device)[0]
        stamp = self._stamp()
        peer = self._swap_stamps(stamp)
        if problem := _pair_problem(stamp, peer):
            raise NixlPairModeError(
                f"DCP pair exchange: {stamp.describe()} cannot pair with its NCCL "
                f"peer, {peer.describe()}: {problem}"
            )

        # The scratch block starts at the table base's offset from 16-byte
        # alignment, so every row keeps its copy width.
        offset = self.table.base_addr % 16
        scratch = torch.full(
            (offset + self.table.block_stride,),
            _fill_byte(self.layout.dcp_rank),
            dtype=torch.uint8,
            device=self.device,
        )
        delta = scratch.data_ptr() + offset - self.table.base_addr
        unit = [PairUnit(0, 0, True)]
        rows = async_tensor_h2d(_unit_rows(unit), self.device, torch.int64)
        self._run(unit, rows, self._plan.rebased(delta))
        swap_ms = self._time_swaps()
        self._check_scratch(scratch[offset:].cpu().numpy())
        del scratch
        free_after = torch.accelerator.get_memory_info(self.device)[0]

        pynccl = getattr(self._communicator, "pynccl_comm", None)
        available = getattr(pynccl, "available", False)
        nccl = pynccl.nccl.ncclGetVersion() if available else "unknown"
        settings = [
            f"{k}={os.environ[k]}" for k in _NCCL_TRANSPORT_ENV if k in os.environ
        ]
        half_mb = self.table.half_bytes / 1e6
        logger.info(
            "NIXL DCP pair exchange: DCP rank %d pairs with %d on %s over NCCL %s "
            "(%s). One unit, %.2f MB each way, swaps in %.3f ms (%.0f GB/s); "
            "NCCL_DEBUG=INFO shows the transport, which should be P2P over "
            "multi-node NVLink, not NET/IB. Buffers: 3 x %d units x %.2f MB = "
            "%.1f MB. Kernels: %s. Free device memory: %.2f GiB before warm-up, "
            "%.2f GiB after.",
            stamp.dcp_rank,
            peer.dcp_rank,
            "this host" if peer.host == stamp.host else "another host",
            nccl,
            ", ".join(settings) or "no NCCL transport settings",
            half_mb,
            swap_ms,
            half_mb / max(swap_ms, 1e-6),
            self.chunk_units,
            half_mb,
            3 * self.chunk_units * half_mb,
            ", ".join(
                f"{c.num_arrays} x {c.width} B rows in {c.vector_bytes} B copies"
                for c in self._classes
            ),
            free_before / (1 << 30),
            free_after / (1 << 30),
        )
        if free_after < _MIN_FREE_BYTES:
            raise NixlPairModeError(
                f"DCP pair exchange: {free_after / (1 << 30):.2f} GiB of device "
                "memory is free after warm-up, under 1 GiB"
            )

    def check_round_trip(self) -> None:
        """Pack, swap and unpack a scratch block filled with this rank's byte
        through the current communicator and check the partner's rows came
        back (as in ``warm_up``, without the stamp swap and the NCCL timing).
        On every rank of the DCP group at once."""
        offset = self.table.base_addr % 16
        scratch = torch.full(
            (offset + self.table.block_stride,),
            _fill_byte(self.layout.dcp_rank),
            dtype=torch.uint8,
            device=self.device,
        )
        delta = scratch.data_ptr() + offset - self.table.base_addr
        unit = [PairUnit(0, 0, True)]
        rows = async_tensor_h2d(_unit_rows(unit), self.device, torch.int64)
        self._run(unit, rows, self._plan.rebased(delta))
        self._check_scratch(scratch[offset:].cpu().numpy())

    def use_send_buffer(self, send: torch.Tensor, communicator: Any) -> None:
        """Swap through ``communicator`` from ``send`` (same shape as the
        built buffer), e.g. a buffer the partner maps for peer copies."""
        if send.shape != self.send.shape or send.dtype != self.send.dtype:
            raise NixlPairModeError(
                f"DCP pair exchange: send buffer {tuple(send.shape)} "
                f"{send.dtype}, expected {tuple(self.send.shape)} {self.send.dtype}"
            )
        self.send = send
        self._words["send"] = send.view(torch.int32)
        self._communicator = communicator
        self._swaps = [
            (
                _p2p_op(torch.distributed.isend, send[:n], self.layout.partner),
                _p2p_op(torch.distributed.irecv, self.recv[:n], self.layout.partner),
            )
            for n in range(self.chunk_units + 1)
        ]

    def _run(
        self,
        units: Sequence[PairUnit],
        rows: torch.Tensor,
        plan: _LaunchPlan,
        side: "torch.cuda.Stream | None" = None,
    ) -> None:
        """Pack, swap and unpack the units chunk by chunk, ``rows`` being
        their ``_unit_rows`` on the device.

        With ``side``, every pack kernel stays on the current stream and only
        the swap (stream memory operations and copy-engine copies) and the
        unpack run on ``side``. The partner's swap waits for this rank's
        "packed" counter, so the pack must never sit behind work that can wait
        for the partner: on the current stream it precedes this step's
        forward, whose collectives and MegaMoE spin on the peers, so it always
        runs, even when every SM is held by a spinning kernel or the device
        serializes kernels (CUPTI tracing). A pack on ``side`` could be
        starved by such a kernel while the partner's host blocks on its side
        stream, which closes a cycle. The unpack only rewrites this rank's
        own blocks; no peer waits for it.

        Each pack first waits for ``side``: the previous chunk's swap must
        have consumed ``send`` and its unpack read ``keep`` and ``recv``.
        """
        if side is None:
            for start in range(0, len(units), self.chunk_units):
                chunk = units[start : start + self.chunk_units]
                chunk_rows = rows[start : start + len(chunk)]
                self._pack(chunk, chunk_rows, plan)
                self._communicate(len(chunk))
                self._unpack(chunk, chunk_rows, plan)
            return
        compute = current_stream()
        rows.record_stream(side)
        for start in range(0, len(units), self.chunk_units):
            chunk = units[start : start + self.chunk_units]
            chunk_rows = rows[start : start + len(chunk)]
            compute.wait_stream(side)
            self._pack(chunk, chunk_rows, plan)
            side.wait_stream(compute)
            with torch.cuda.stream(side):
                self._communicate(len(chunk))
                self._unpack(chunk, chunk_rows, plan)

    def _pack(
        self,
        units: Sequence[PairUnit],
        rows: torch.Tensor,
        plan: _LaunchPlan,
    ) -> None:
        """Fill ``keep`` and ``send`` for one chunk."""
        self._launch(True, rows, len(units), self._words["send"], plan)

    def _unpack(
        self,
        units: Sequence[PairUnit],
        rows: torch.Tensor,
        plan: _LaunchPlan,
    ) -> None:
        """Rewrite one chunk's blocks from ``keep`` and ``recv``."""
        self._launch(False, rows, len(units), self._words["recv"], plan)

    def _launch(
        self,
        pack: bool,
        rows: torch.Tensor,
        num_units: int,
        other: torch.Tensor,
        plan: _LaunchPlan,
    ) -> None:
        _pair_rows_kernel[(plan.num_programs, num_units)](
            rows,
            plan.arrays,
            self._words["keep"],
            other,
            PACK=pack,
            **plan.constants,
            num_warps=_NUM_WARPS,
        )

    def _communicate(self, num_units: int) -> None:
        """Swap the first ``num_units`` rows of ``send`` and ``recv`` with the
        partner."""
        self._communicator.batch_isend_irecv(list(self._swaps[num_units]))

    def _stamp(self) -> _Stamp:
        return _Stamp(
            magic=_STAMP_MAGIC,
            dcp_rank=self.layout.dcp_rank,
            partner=self.layout.partner,
            parity=self.layout.parity,
            block_size=self.table.block_size,
            block_stride=self.table.block_stride,
            half_bytes=self.table.half_bytes,
            chunk_units=self.chunk_units,
            num_arrays=len(self.table.arrays),
            signature=_digest(repr(self.signature)),
            host=_digest(socket.gethostname()),
        )

    def _swap_stamps(self, stamp: _Stamp) -> _Stamp:
        send = torch.tensor(stamp, dtype=torch.int64, device=self.device)
        recv = torch.empty_like(send)
        peer = self.layout.partner
        self._communicator.batch_isend_irecv(
            [
                _p2p_op(torch.distributed.isend, send, peer),
                _p2p_op(torch.distributed.irecv, recv, peer),
            ]
        )
        return _Stamp(*recv.tolist())

    def _time_swaps(self) -> float:
        """Milliseconds of the fastest of a few one-unit NCCL swaps."""
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        best = float("inf")
        for _ in range(_TIMED_SWAPS):
            start.record(current_stream())
            self._communicate(1)
            end.record(current_stream())
            end.synchronize()
            best = min(best, start.elapsed_time(end))
        return best

    def _check_scratch(self, scratch: np.ndarray) -> None:
        """Raise unless the exchanged scratch block holds the partner's byte
        exactly in the rows ``recv`` fills, and this rank's byte elsewhere."""
        expected = np.full_like(scratch, _fill_byte(self.layout.dcp_rank))
        _, recv_rows = self.layout.unpack_rows()
        for array in self.table.arrays:
            starts = self.table.row_offsets(array, [0], recv_rows)[0]
            expected[starts[:, None] + np.arange(array.width)] = _fill_byte(
                self.layout.partner
            )
        wrong = np.flatnonzero(scratch != expected)
        if wrong.size:
            raise NixlPairModeError(
                f"DCP pair exchange: the warm-up block of DCP rank "
                f"{self.layout.dcp_rank} came back with {wrong.size} wrong bytes, "
                f"the first at offset {wrong[0]}: {scratch[wrong[0]]} instead of "
                f"{expected[wrong[0]]}"
            )


def build_dcp_pair_exchanger(
    regions: Sequence[PairRegion],
    *,
    index_kernel_rows: int,
    index_value_bytes: int,
    layout: PairLayout,
    device: torch.device,
    chunk_units: int = 4,
) -> DcpPairExchanger:
    """The exchanger of a D rank's DCP-sharded attention group, from its NIXL
    regions. Not warmed up: every rank calls ``warm_up`` next.

    Indexer pages must have the CUDA fp8 or MXFP4 layout: kernel pages of
    ``index_kernel_rows`` rows that hold their fp8 or E2M1 values, a multiple
    of 16 bytes per row, then their 4 scale bytes per row.

    Args:
        regions: The group's regions, in NIXL region order.
        index_kernel_rows: Rows per kernel page of the indexer cache.
        index_value_bytes: fp8 or E2M1 value bytes of an indexer row.
        layout: The rank's row maps.
        device: The KV cache device.
        chunk_units: Units per NCCL round.

    Returns:
        The exchanger, its communicator the DCP group's.

    """
    if current_platform.is_rocm():
        raise NixlPairModeError(
            "DCP pair exchange supports only the CUDA indexer cache layout"
        )
    table = build_pair_row_table(
        regions,
        index_kernel_rows=index_kernel_rows,
        index_value_bytes=index_value_bytes,
    )
    for array in table.arrays:
        if (array.kind is PairArrayKind.INDEX_VALUE and array.width % 16) or (
            array.kind is PairArrayKind.INDEX_SCALE and array.width != 4
        ):
            raise NixlPairModeError(
                f"DCP pair exchange cannot exchange layer {array.layer_name}: "
                f"{array.width}-byte {array.kind.value} rows are not the CUDA fp8 "
                "or MXFP4 indexer layout"
            )
    return DcpPairExchanger(table, layout, device, chunk_units=chunk_units)


class DcpStagedExchanger:
    """The DCP exchange of one D rank for every P DCP size ``W`` this D DCP
    size can pair with (``dcp_size / W`` a power of two of at least 2).

    Holds one pair exchanger per partner stride (``all_exchange_strides``),
    sharing one set of buffers. A request pulled from P DCP ``W`` runs the
    stages of ``exchange_strides(dcp_size, W)`` in order: one stage at ratio 2
    (the original pair exchange), ``log2(R)`` at ratio ``R``. ``warm_up`` and
    ``exchange`` run on every rank of the DCP group with the same units.
    """

    def __init__(self, stages: Mapping[int, DcpPairExchanger], dcp_size: int):
        strides = all_exchange_strides(dcp_size)
        if sorted(stages) != sorted(strides):
            raise NixlPairModeError(
                f"DCP staged exchange at DCP {dcp_size} needs the strides "
                f"{strides}, got {sorted(stages)}"
            )
        self.stages = dict(stages)
        self.dcp_size = dcp_size
        # dcp_pair_exchange_transport "sm_gather": one inline SM peer gather
        # replaces the stages (``build_sm_peer_gather``).
        self.gather: "SmPeerGather | None" = None
        self.fabric: Any | None = None
        # The one-stage exchange of the default peer (P DCP = half this one).
        self.first = self.stages[dcp_size // 2]

    @property
    def table(self) -> PairRowTable:
        return self.first.table

    @property
    def layout(self) -> PairLayout:
        return self.first.layout

    @property
    def dcp_rank(self) -> int:
        return self.first.layout.dcp_rank

    def warm_up(self) -> None:
        """Warm every stage up, largest stride first, on every rank."""
        for stride in sorted(self.stages, reverse=True):
            self.stages[stride].warm_up()

    def exchange(
        self,
        units: Sequence[PairUnit],
        side: "torch.cuda.Stream | None" = None,
    ) -> None:
        """Run the stages of every P DCP size among ``units``, in the order
        the sizes first appear (the same on every rank). ``side`` as in
        ``DcpPairExchanger.exchange``: a later stage's packs wait for the
        earlier stage's unpacks on ``side``."""
        if self.fabric is not None:
            if self.fabric.closed or side is not None:
                raise NixlPairModeError("DCP FABRIC needs a live inline exchange")
            # This plan is already shared across DCP ranks. Never select by a
            # local property such as which source blocks arrived on this rank.
            if units and all(u.remote_dcp_size == 1 for u in units):
                if any(not (1 <= u.sources <= 8) for u in units):
                    raise NixlPairModeError("Invalid DCP FABRIC source count")
                self.fabric.exchange(units)
                return
            # A mixed plan or another ratio always uses the warmed NCCL stages.
        if self.gather is not None:
            if side is not None:
                raise NixlPairModeError(
                    "DCP peer gather runs inline only, not on a side stream"
                )
            self.gather.exchange(units)
            return
        # Without a side stream, stages are called as before (``exchange(units)``).
        kwargs = {} if side is None else {"side": side}
        by_remote: dict[int, list[PairUnit]] = {}
        for u in units:
            remote = u.remote_dcp_size or self.dcp_size // 2
            by_remote.setdefault(remote, []).append(u)
        for remote, group_units in by_remote.items():
            strides = exchange_strides(self.dcp_size, remote)
            if len(strides) == 1:
                # Ratio 2: the one-stage exchange of the units as planned.
                self.stages[strides[0]].exchange(group_units, **kwargs)
                continue
            for stride in strides:
                self.stages[stride].exchange(
                    stage_units(group_units, self.dcp_rank, stride, remote),
                    **kwargs,
                )

    def close_fabric(self) -> None:
        """Collectively drain all users before unmapping shared storage."""
        if self.fabric is not None:
            self.fabric.close()

    def record_event(self) -> torch.cuda.Event:
        return self.first.record_event()

    def use_send_buffer(self, send: torch.Tensor, communicator: Any) -> None:
        """Every stage swaps through ``communicator`` from ``send``; each
        stage's round trip is checked (largest stride first, as warm_up), on
        every rank of the DCP group at once."""
        for stride in sorted(self.stages, reverse=True):
            stage = self.stages[stride]
            stage.use_send_buffer(send, communicator)
            stage.check_round_trip()


def build_dcp_staged_exchanger(
    regions: Sequence[PairRegion],
    *,
    index_kernel_rows: int,
    index_value_bytes: int,
    dcp_rank: int,
    dcp_size: int,
    block_size: int,
    interleave: int,
    device: torch.device,
    chunk_units: int = 4,
) -> DcpStagedExchanger:
    """The staged exchanger of a D rank: ``build_dcp_pair_exchanger`` at the
    largest stride (P DCP = half this one), then the other strides' stages
    sharing its buffers. Not warmed up."""
    strides = all_exchange_strides(dcp_size)
    if not strides:
        raise NixlPairModeError(
            f"DCP pair exchange needs an even DCP size, got {dcp_size}"
        )

    def layout(stride: int) -> PairLayout:
        # The stage of ``stride`` exists for P DCP ``stride`` (its first stage).
        return pair_layout(dcp_rank, dcp_size, stride, block_size, interleave)

    first = build_dcp_pair_exchanger(
        regions,
        index_kernel_rows=index_kernel_rows,
        index_value_bytes=index_value_bytes,
        layout=layout(strides[0]),
        device=device,
        chunk_units=chunk_units,
    )
    stages = {strides[0]: first}
    for stride in strides[1:]:
        stages[stride] = first.for_layout(layout(stride))
    return DcpStagedExchanger(stages, dcp_size)


# ----------------------------------------------------------------------------
# Peer-copy swap (one host): copy engines + stream memory operations
# ----------------------------------------------------------------------------


class _CudaDriver:
    """The few driver calls the peer-copy swap needs, through ctypes."""

    def __init__(self):
        import ctypes

        lib = ctypes.CDLL("libcuda.so.1")

        def fn(*names: str):
            for name in names:
                f = getattr(lib, name, None)
                if f is not None:
                    f.restype = ctypes.c_int
                    return f
            raise OSError(f"libcuda has none of {names}")

        u64, ptr = ctypes.c_uint64, ctypes.c_void_p
        self._wait = fn("cuStreamWaitValue64_v2", "cuStreamWaitValue64")
        self._wait.argtypes = [ptr, u64, u64, ctypes.c_uint]
        self._write = fn("cuStreamWriteValue64_v2", "cuStreamWriteValue64")
        self._write.argtypes = [ptr, u64, u64, ctypes.c_uint]
        self._copy = fn("cuMemcpyAsync")
        self._copy.argtypes = [u64, u64, ctypes.c_size_t, ptr]

    @staticmethod
    def _check(name: str, rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f"DCP peer-copy swap: {name} returned CUresult {rc}")

    def wait_geq(self, stream: int, addr: int, value: int) -> None:
        # CU_STREAM_WAIT_VALUE_GEQ
        self._check("cuStreamWaitValue64", self._wait(stream, addr, value, 0))

    def write(self, stream: int, addr: int, value: int) -> None:
        # Default flags: a memory barrier orders the stream's earlier writes.
        self._check("cuStreamWriteValue64", self._write(stream, addr, value, 0))

    def copy(self, stream: int, dst: int, src: int, nbytes: int) -> None:
        self._check("cuMemcpyAsync", self._copy(dst, src, nbytes, stream))


class _DeviceBuffer:
    """A uint8 view of raw device memory, for ``torch.as_tensor``."""

    def __init__(self, ptr: int, shape: tuple[int, ...]):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u1",
            "data": (ptr, False),
            "strides": None,
            "version": 3,
        }


class PeerCopySwap:
    """``batch_isend_irecv`` for the pair exchanger when one host holds the
    whole DCP group: each rank copies the partner's ``send`` rows into its
    ``recv`` with a copy engine (the partner's buffer is mapped over CUDA
    IPC), ordered by stream memory operations on per-pair counters.

    Nothing waits on an SM: a rank's stream waits for the partner's "packed"
    and "consumed" counters in front-end stream waits, so the exchange can run
    on a side stream beside a forward whose kernels spin on peers (MegaMoE,
    the DCP collectives) without being able to starve them. Per chunk ``s`` of
    the pair (both ranks issue the same chunks in the same order)::

        write partner.packed[me] = s          (after this rank's pack kernel)
        wait  mine.packed[partner] >= s
        copy  partner.send[:n] -> recv[:n]    (copy engine)
        write partner.consumed[me] = s
        wait  mine.consumed[partner] >= s     (before the next pack overwrites send)

    Args:
        dcp_rank: This rank in the DCP group.
        dcp_size: The group size.
        send_ptrs: Every rank's mapped ``send`` buffer.
        flag_ptrs: Every rank's mapped counters: ``2 * dcp_size`` int64, zeroed.
    """

    def __init__(
        self,
        dcp_rank: int,
        dcp_size: int,
        send_ptrs: Sequence[int],
        flag_ptrs: Sequence[int],
        driver: _CudaDriver | None = None,
    ):
        self.dcp_rank, self.dcp_size = dcp_rank, dcp_size
        self.send_ptrs, self.flag_ptrs = list(send_ptrs), list(flag_ptrs)
        self._cu = driver or _CudaDriver()
        self._seq = [0] * dcp_size

    def _packed(self, owner: int, peer: int) -> int:
        return self.flag_ptrs[owner] + 8 * peer

    def _consumed(self, owner: int, peer: int) -> int:
        return self.flag_ptrs[owner] + 8 * (self.dcp_size + peer)

    def batch_isend_irecv(self, ops: Sequence[Any]) -> None:
        send, recv = ops[0].tensor, ops[1].tensor
        partner, me = ops[0].group_peer, self.dcp_rank
        if send.data_ptr() != self.send_ptrs[me] or ops[1].group_peer != partner:
            raise NixlPairModeError(
                "DCP peer-copy swap: the round must send from this rank's mapped "
                "buffer and receive from the same partner"
            )
        self._seq[partner] += 1
        s = self._seq[partner]
        stream = current_stream().cuda_stream
        cu = self._cu
        cu.write(stream, self._packed(partner, me), s)
        cu.wait_geq(stream, self._packed(me, partner), s)
        cu.copy(stream, recv.data_ptr(), self.send_ptrs[partner], send.numel())
        cu.write(stream, self._consumed(partner, me), s)
        cu.wait_geq(stream, self._consumed(me, partner), s)


def build_peer_copy_swap(
    exchanger: "DcpStagedExchanger", cpu_group: Any
) -> "PeerCopySwap | None":
    """Switch ``exchanger`` to peer-copy swaps when every rank of the DCP group
    (``cpu_group``) is on this host and can map the others' buffers; else
    leave it on NCCL and return None. Collective over the group."""
    import socket

    import torch.distributed as dist

    first = exchanger.first
    ok = True
    reason = ""
    try:
        from vllm import _custom_ops as ops

        driver = _CudaDriver()
        ok = hasattr(ops, "allocate_shared_buffer_and_handle")
        # Probe the stream memory operations and the copy on this device.
        probe = torch.zeros(4, dtype=torch.int64, device=first.device)
        stream = current_stream().cuda_stream
        driver.write(stream, probe.data_ptr(), 7)
        driver.wait_geq(stream, probe.data_ptr(), 7)
        driver.copy(stream, probe.data_ptr() + 8, probe.data_ptr(), 8)
        ok = ok and probe.tolist() == [7, 7, 0, 0]
        if not ok:
            reason = "stream memory operation probe failed"
    except Exception as e:  # noqa: BLE001 - capability probe
        ok, reason, driver = False, repr(e), None
    views: list[Any] = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(views, (socket.gethostname(), ok), group=cpu_group)
    if len({h for h, _ in views}) != 1 or not all(o for _, o in views):
        logger.info(
            "NIXL DCP pair exchange: peer-copy swap off (DCP group on hosts %s, "
            "capable %s%s); NCCL swaps inline.",
            sorted({h for h, _ in views}),
            [o for _, o in views],
            f", {reason}" if reason else "",
        )
        return None
    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    rank = dist.get_rank(cpu_group)
    size = dist.get_world_size(cpu_group)
    shape = tuple(first.send.shape)
    send_ptrs = CustomAllreduce.create_shared_buffer(first.send.numel(), cpu_group)
    flag_ptrs = CustomAllreduce.create_shared_buffer(16 * size, cpu_group)
    device = first.device
    send = torch.as_tensor(_DeviceBuffer(send_ptrs[rank], shape), device=device)
    flags = torch.as_tensor(_DeviceBuffer(flag_ptrs[rank], (16 * size,)), device=device)
    flags.zero_()
    torch.accelerator.synchronize()
    dist.barrier(group=cpu_group)
    swap = PeerCopySwap(rank, size, send_ptrs, flag_ptrs, driver)
    exchanger.use_send_buffer(send, swap)
    torch.accelerator.synchronize()
    logger.info(
        "NIXL DCP pair exchange: peer-copy swaps (copy engines, stream memory "
        "operations) between the %d DCP ranks of this host; exchanges run on a "
        "side stream off the forward's critical path.",
        size,
    )
    return swap


# ----------------------------------------------------------------------------
# SM peer swap (inline, no copy engine, no side stream)
# ----------------------------------------------------------------------------
# Without the copy-engine peer copies on a side stream (transport "peer_copy")
# the swaps are NCCL send/recv inline, measured at 100-190 GB/s, about 1.6 ms
# per decode step at a high-throughput point (all DP ranks wait for it).
# This swap reads the
# partner's CUDA-IPC mapped ``send`` buffer with SM loads (~900 GB/s at 4-unit
# rounds on one host), inline on the current stream, ordered by flag kernels
# with system-scope release / acquire. No copy engine, no stream memory
# operation, no side stream: the exchange stays where the NCCL swap was.
# The round counter ``value`` is not specialized: Triton would otherwise compile
# new variants at value 1 and at multiples of 16 mid-serving (a cold JIT in
# the step); every variant compiles in warm-up's round trips.


@triton.jit(do_not_specialize=["value"])
def _sm_swap_signal_kernel(flag_ptr, value):
    tl.atomic_xchg(flag_ptr, value, sem="release", scope="sys")


@triton.jit(do_not_specialize=["value"])
def _sm_swap_wait_kernel(flag_ptr, value):
    seen = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")
    while seen < value:
        seen = tl.atomic_add(flag_ptr, 0, sem="acquire", scope="sys")


@triton.jit(do_not_specialize=["value"])
def _sm_swap_copy_kernel(src, dst, num_words, ready_ptr, value, BLOCK: tl.constexpr):
    # Every CTA waits for the partner's "packed" counter, then copies its
    # strided share of the partner's send words into recv.
    seen = tl.atomic_add(ready_ptr, 0, sem="acquire", scope="sys")
    while seen < value:
        seen = tl.atomic_add(ready_ptr, 0, sem="acquire", scope="sys")
    tl.debug_barrier()
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, num_words, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < num_words
        tl.store(dst + offs, tl.load(src + offs, mask=mask), mask=mask)


class _I64Buffer:
    """An int64 view of raw (possibly peer-mapped) device memory."""

    def __init__(self, ptr: int, numel: int):
        self.__cuda_array_interface__ = {
            "shape": (numel,),
            "typestr": "<i8",
            "data": (ptr, False),
            "strides": None,
            "version": 3,
        }


_SM_SWAP_BLOCK = 8192
_SM_SWAP_WARPS = 8


class SmPeerSwap:
    """``batch_isend_irecv`` for the pair exchanger when one host holds the
    whole DCP group, with SM loads over NVLink, inline on the current stream.

    Per round ``s`` with the partner (both ranks issue the same rounds in the
    same order, as for NCCL)::

        signal partner.packed[me] = s        (1 CTA, after this rank's pack)
        copy   partner.send[:n] -> recv[:n]  (every CTA first waits
                                             mine.packed[partner] >= s)
        signal partner.consumed[me] = s      (1 CTA, after the copy kernel)
        wait   mine.consumed[partner] >= s   (1 CTA, before a later pack
                                             overwrites send)

    A rank's wait only depends on the partner's kernels of the same round,
    which follow the partner's own finished forward: no cycle through the
    forward's peer-spinning kernels (MegaMoE, DCP collectives).
    """

    def __init__(
        self,
        dcp_rank: int,
        dcp_size: int,
        send_ptrs: Sequence[int],
        flag_ptrs: Sequence[int],
        send_bytes: int,
        device: torch.device,
    ):
        if send_bytes % 8:
            raise NixlPairModeError(
                "SM peer swap: send buffer not a multiple of 8 bytes"
            )
        self.dcp_rank, self.dcp_size = dcp_rank, dcp_size
        self._send = [
            torch.as_tensor(_I64Buffer(p, send_bytes // 8), device=device)
            for p in send_ptrs
        ]
        self._flags = [
            torch.as_tensor(_I64Buffer(p, 2 * dcp_size), device=device)
            for p in flag_ptrs
        ]
        self._seq = [0] * dcp_size
        self._grid = torch.cuda.get_device_properties(device).multi_processor_count

    def batch_isend_irecv(self, ops: Sequence[Any]) -> None:
        send, recv = ops[0].tensor, ops[1].tensor
        partner, me, size = ops[0].group_peer, self.dcp_rank, self.dcp_size
        if send.data_ptr() != self._send[me].data_ptr() or ops[1].group_peer != partner:
            raise NixlPairModeError(
                "SM peer swap: the round must send from this rank's mapped buffer "
                "and receive from the same partner"
            )
        nbytes = send.numel() * send.element_size()
        if (
            nbytes % 8
            or not recv.is_contiguous()
            or recv.numel() * recv.element_size() != nbytes
        ):
            raise NixlPairModeError(
                "SM peer swap: send / recv must be equal, contiguous, 8-byte "
                "multiples"
            )
        self._seq[partner] += 1
        s = self._seq[partner]
        words = nbytes // 8
        mine, theirs = self._flags[me], self._flags[partner]
        _sm_swap_signal_kernel[(1,)](theirs[me:], s, num_warps=1)
        _sm_swap_copy_kernel[(self._grid,)](
            self._send[partner], recv.view(torch.int64), words, mine[partner:], s,
            BLOCK=_SM_SWAP_BLOCK, num_warps=_SM_SWAP_WARPS,
        )
        _sm_swap_signal_kernel[(1,)](theirs[size + me:], s, num_warps=1)
        _sm_swap_wait_kernel[(1,)](mine[size + partner:], s, num_warps=1)


def build_sm_peer_swap(
    exchanger: "DcpStagedExchanger", cpu_group: Any
) -> "SmPeerSwap | None":
    """Transport "sm_swap": switch ``exchanger`` to inline SM
    peer swaps when every rank of the DCP group (``cpu_group``) is on this
    host and the send buffer can be shared; else leave it on NCCL and return
    None. Collective over the group. Each stage's round trip is checked
    through the new swap before it is used (``use_send_buffer``)."""
    import torch.distributed as dist

    first = exchanger.first
    ok = True
    reason = ""
    try:
        from vllm import _custom_ops as ops

        ok = hasattr(ops, "allocate_shared_buffer_and_handle")
        ok = ok and (first.send.numel() * first.send.element_size()) % 8 == 0
        if not ok:
            reason = "no shared-buffer ops or send not 8-byte sized"
    except Exception as e:  # noqa: BLE001 - capability probe
        ok, reason = False, repr(e)
    views: list[Any] = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(views, (socket.gethostname(), ok), group=cpu_group)
    if len({h for h, _ in views}) != 1 or not all(o for _, o in views):
        logger.info(
            "NIXL DCP pair exchange: SM peer swap off (DCP group on hosts %s, "
            "capable %s%s); NCCL swaps inline.",
            sorted({h for h, _ in views}),
            [o for _, o in views],
            f", {reason}" if reason else "",
        )
        return None
    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    rank = dist.get_rank(cpu_group)
    size = dist.get_world_size(cpu_group)
    shape = tuple(first.send.shape)
    send_bytes = first.send.numel() * first.send.element_size()
    send_ptrs = CustomAllreduce.create_shared_buffer(send_bytes, cpu_group)
    flag_ptrs = CustomAllreduce.create_shared_buffer(16 * size, cpu_group)
    device = first.device
    send = torch.as_tensor(_DeviceBuffer(send_ptrs[rank], shape), device=device)
    flags = torch.as_tensor(_DeviceBuffer(flag_ptrs[rank], (16 * size,)), device=device)
    flags.zero_()
    torch.accelerator.synchronize()
    dist.barrier(group=cpu_group)
    swap = SmPeerSwap(rank, size, send_ptrs, flag_ptrs, send_bytes, device)
    exchanger.use_send_buffer(send, swap)
    torch.accelerator.synchronize()
    swap_ms = min(first._time_swaps() for _ in range(2))
    half_mb = first.table.half_bytes / 1e6
    logger.info(
        "NIXL DCP pair exchange: SM peer swaps inline (CUDA-IPC mapped send "
        "buffers, SM loads, flag kernels; no copy engine, no side stream) "
        "between the %d DCP ranks of this host. One unit, %.2f MB each way, "
        "swaps in %.3f ms (%.0f GB/s).",
        size,
        half_mb,
        swap_ms,
        half_mb / max(swap_ms, 1e-6),
    )
    return swap


# ----------------------------------------------------------------------------
# SM peer gather (inline, one stage, no copy engine, no side stream)
# ----------------------------------------------------------------------------
# The staged exchange from P DCP W to D DCP R W
# runs log2(R) pair stages, each pack -> peer read -> unpack. Its end state is
# a single gather: D rank r = p + W s holds, in rows q B/R + k of a unit's
# block, the rows R k + s of P block R j + q, which D rank p + W q pulled into
# the same block j. So every rank packs its block once into R slots of a
# CUDA-IPC mapped buffer (slot s' = rows R k + s'), and rank r copies slot s
# of every peer p + W q into quarter q of its block; quarters of P blocks that
# do not exist (q >= the unit's sources) are zero-filled. Per unit and rank:
# NVLink (R - 1) / R of a block (vs one block over two stages), HBM ~4 blocks
# (vs ~7). All on the current stream before the forward, ordered by 1-CTA
# flag kernels with system-scope release / acquire, as the SM peer swap.
# With two send buffers, the pack of chunk i + 1 runs in the same launch as
# the gather of chunk i (the pack is HBM-bound, the gather NVLink-bound).


@triton.jit
def _gather_part(
    units_ptr,
    arrays_ptr,
    send_ptr,
    peers_ptr,
    unit,
    part,
    buffer_words,
    program,
    PACK: tl.constexpr,
    RATIO: tl.constexpr,
    MY_Q: tl.constexpr,
    QROWS: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    UNIT_WORDS: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    ROW_CLASS: tl.constexpr,
):
    """One tile of one array of one (unit, part). Packing (``part`` = slot
    ``s'``): rows ``R k + s'`` of this rank's block into its send slot ``s'``.
    Gathering (``part`` = quarter ``q``): slot ``MY_Q`` of peer ``q``'s send
    into rows ``q QROWS + k`` of this rank's block, or zeros if the unit has
    no P block ``R j + q``."""
    WIDTH: tl.constexpr = ROW_CLASS[0]
    VEC: tl.constexpr = ROW_CLASS[1]
    ROWS_PER_SUBPAGE: tl.constexpr = ROW_CLASS[2]
    TILE: tl.constexpr = ROW_CLASS[3]
    TILES: tl.constexpr = ROW_CLASS[4]
    FIRST_ARRAY: tl.constexpr = ROW_CLASS[5]
    FIRST_PROGRAM: tl.constexpr = ROW_CLASS[6]
    END_PROGRAM: tl.constexpr = ROW_CLASS[7]
    LANES: tl.constexpr = VEC // 4
    VECTORS_PER_ROW: tl.constexpr = WIDTH // VEC
    NUM_VECTORS: tl.constexpr = QROWS * VECTORS_PER_ROW
    if (program >= FIRST_PROGRAM) & (program < END_PROGRAM):
        array = FIRST_ARRAY + (program - FIRST_PROGRAM) // TILES
        tile = (program - FIRST_PROGRAM) % TILES
        block = tl.load(units_ptr + unit * 2)
        sources = tl.load(units_ptr + unit * 2 + 1)
        page = tl.load(arrays_ptr + array * 3) + block * BLOCK_STRIDE
        page = tl.multiple_of(tl.cast(page, tl.pointer_type(tl.int32)), VEC)
        subpage_words = tl.load(arrays_ptr + array * 3 + 1).to(tl.int32)
        seg = tl.load(arrays_ptr + array * 3 + 2)
        vector = tile * TILE + tl.arange(0, TILE)
        k = vector // VECTORS_PER_ROW
        column = (vector - k * VECTORS_PER_ROW) * LANES
        lanes = tl.arange(0, LANES)[None, :]
        words = tl.multiple_of(vector * LANES, LANES)[:, None] + lanes
        mask = None if NUM_VECTORS % TILE == 0 else (vector < NUM_VECTORS)[:, None]
        if PACK:
            row = RATIO * k + part
        else:
            row = part * QROWS + k
        row_words = _row_words(
            row, column, subpage_words, WIDTH // 4, ROWS_PER_SUBPAGE, RATIO * QROWS
        )
        rows = page + tl.multiple_of(row_words, LANES)[:, None] + lanes
        if PACK:
            # Nothing to pack when this rank pulled no P block for the unit.
            if MY_Q < sources:
                slot = buffer_words + unit.to(tl.int64) * UNIT_WORDS + part * SLOT_WORDS
                dst = tl.multiple_of(send_ptr + (slot + seg), VEC)
                tl.store(dst + words, tl.load(rows, mask=mask), mask=mask)
        else:
            if part < sources:
                peer = tl.cast(tl.load(peers_ptr + part), tl.pointer_type(tl.int32))
                slot = buffer_words + unit.to(tl.int64) * UNIT_WORDS + MY_Q * SLOT_WORDS
                src = tl.multiple_of(peer + (slot + seg), VEC)
                tl.store(rows, tl.load(src + words, mask=mask), mask=mask)
            else:
                tl.store(rows, tl.zeros((TILE, LANES), dtype=tl.int32), mask=mask)


@triton.jit(
    do_not_specialize=[
        "gather_parts", "total_parts", "total_work", "gather_words", "pack_words"
    ]
)
def _gather_kernel(
    gather_units_ptr,  # [n_g, 2] int64: block id, sources
    gather_parts,  # n_g * RATIO: parts below this gather, the rest pack
    total_parts,  # (n_g + n_p) * RATIO
    total_work,  # total_parts * programs per part
    gather_words,  # word offset of the gathered chunk's send buffer
    pack_units_ptr,  # [n_p, 2] int64
    pack_words,  # word offset of the packed chunk's send buffer
    arrays_ptr,  # [num_arrays, 3] int64: block-0 address, sub-page words, slot words
    send_ptr,  # this rank's mapped send buffer, int32
    peers_ptr,  # [RATIO] int64: the send buffer of D rank p + W q
    RATIO: tl.constexpr,
    MY_Q: tl.constexpr,
    QROWS: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    UNIT_WORDS: tl.constexpr,
    SLOT_WORDS: tl.constexpr,
    CLASSES: tl.constexpr,
):
    """Gather one chunk and / or pack the next. A 1-D grid of CTAs strides over
    the work items ``w``: part ``w % total_parts`` (parts below
    ``gather_parts`` gather, the rest pack; parts cycle fastest, so every
    peer is read and packing runs beside gathering at any time), tile
    ``w // total_parts`` of that part."""
    for w in range(tl.program_id(0), total_work, tl.num_programs(0)):
        index = w % total_parts
        program = w // total_parts
        if index < gather_parts:
            for i in tl.static_range(len(CLASSES)):
                _gather_part(
                    gather_units_ptr, arrays_ptr, send_ptr, peers_ptr,
                    index // RATIO, index % RATIO, gather_words, program,
                    False, RATIO, MY_Q, QROWS, BLOCK_STRIDE, UNIT_WORDS, SLOT_WORDS,
                    CLASSES[i],
                )
        else:
            index = index - gather_parts
            for i in tl.static_range(len(CLASSES)):
                _gather_part(
                    pack_units_ptr, arrays_ptr, send_ptr, peers_ptr,
                    index // RATIO, index % RATIO, pack_words, program,
                    True, RATIO, MY_Q, QROWS, BLOCK_STRIDE, UNIT_WORDS, SLOT_WORDS,
                    CLASSES[i],
                )


@triton.jit(do_not_specialize=["consumed", "packed"])
def _gather_sync_kernel(
    signal_consumed_ptr,
    wait_consumed_ptr,
    consumed,
    signal_packed_ptr,
    wait_packed_ptr,
    packed,
    NPEERS: tl.constexpr,
    DO_CONSUMED: tl.constexpr,
    DO_PACKED: tl.constexpr,
):
    """1 CTA: tell every peer this rank read their chunk (``consumed``) and /
    or packed its next one (``packed``), then wait until every peer did the
    same. Flag addresses are int64 tables, one entry per peer."""
    if DO_CONSUMED:
        for i in tl.static_range(NPEERS):
            flag = tl.cast(tl.load(signal_consumed_ptr + i), tl.pointer_type(tl.int64))
            tl.atomic_xchg(flag, consumed, sem="release", scope="sys")
    if DO_PACKED:
        for i in tl.static_range(NPEERS):
            flag = tl.cast(tl.load(signal_packed_ptr + i), tl.pointer_type(tl.int64))
            tl.atomic_xchg(flag, packed, sem="release", scope="sys")
    if DO_CONSUMED:
        for i in tl.static_range(NPEERS):
            flag = tl.cast(tl.load(wait_consumed_ptr + i), tl.pointer_type(tl.int64))
            seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")
            while seen < consumed:
                seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")
    if DO_PACKED:
        for i in tl.static_range(NPEERS):
            flag = tl.cast(tl.load(wait_packed_ptr + i), tl.pointer_type(tl.int64))
            seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")
            while seen < packed:
                seen = tl.atomic_add(flag, 0, sem="acquire", scope="sys")


_GATHER_TILE_VECTORS = 1024
_GATHER_WARPS = 8
_GATHER_CTAS_PER_SM = 4


class _GatherStage(NamedTuple):
    """The gather from P DCP ``remote`` (= ``W``): ratio ``R``, this rank's
    source index ``my_q = r // W``, the launch plan and the flag tables."""

    remote: int
    ratio: int
    my_q: int
    flag_set: int
    arrays: torch.Tensor
    num_programs: int
    constants: dict[str, Any]
    peers: torch.Tensor
    signal_packed: torch.Tensor
    wait_packed: torch.Tensor
    signal_consumed: torch.Tensor
    wait_consumed: torch.Tensor

    def rebased(self, delta: int) -> "_GatherStage":
        arrays = self.arrays.clone()
        arrays[:, 0] += delta
        return self._replace(arrays=arrays)


def _gather_plan(
    table: PairRowTable, ratio: int, tile_vectors: int
) -> tuple[list[tuple[int, int, int]], int, tuple]:
    """Arrays (block-0 address, sub-page words, words within a slot), programs
    per part and the row classes of the gather at ``ratio``."""
    block_size = table.block_size
    if block_size % ratio:
        raise NixlPairModeError(
            f"DCP peer gather: {block_size}-row blocks do not split in {ratio}"
        )
    qrows = block_size // ratio
    unit_bytes = 2 * table.half_bytes
    starts = np.cumsum([0] + [qrows * a.width for a in table.arrays])[:-1].tolist()
    members: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for array, start in zip(table.arrays, starts):
        members.setdefault((array.width, array.rows_per_subpage), []).append(
            (
                table.base_addr + array.page_offset + array.offset,
                array.subpage_stride,
                start,
            )
        )
    entries, constants = [], []
    first_array = first_program = 0
    for (width, rows), group in members.items():
        vector_bytes = _vector_bytes(
            table.block_stride,
            unit_bytes,
            unit_bytes // ratio,
            width,
            *(value for entry in group for value in entry),
        )
        if not vector_bytes:
            raise NixlPairModeError(
                f"DCP peer gather: {width}-byte rows are not 4-byte aligned"
            )
        vectors = qrows * width // vector_bytes
        tile = min(tile_vectors, 1 << (vectors - 1).bit_length())
        tiles = cdiv(vectors, tile)
        end_program = first_program + len(group) * tiles
        constants.append(
            (
                width,
                vector_bytes,
                rows,
                tile,
                tiles,
                first_array,
                first_program,
                end_program,
            )
        )
        entries += [(addr, stride // 4, start // 4) for addr, stride, start in group]
        first_array += len(group)
        first_program = end_program
    return entries, first_program, tuple(constants)


class SmPeerGather:
    """The DCP exchange of one D rank as one gather per chunk (see the module
    comment above): replaces the staged pair swaps of ``DcpStagedExchanger``.

    Per chunk ``s`` of units, every rank of a residue group (the ``R`` ranks
    ``p + W q``) issues the same rounds::

        pack    block rows R k + s' -> send[buffer][unit][slot s']
        signal  peer.packed[me] = s; wait mine.packed[peer] >= s   (1 CTA)
        gather  peer_q.send[buffer][unit][slot my_q] -> block rows q B/R + k
        signal  peer.consumed[me] = s; wait mine.consumed[peer] >= s

    With ``num_buffers`` 2 the pack of chunk ``s + 1`` (into the other buffer)
    shares the gather's launch and its signal shares chunk ``s``'s sync.
    Each wait depends only on the peers' kernels of the same or the previous
    chunk, queued before their forward: no cycle with the forward's
    peer-spinning kernels. Flags are per P DCP size (``flag_set``) so every
    flag only ever sees one increasing sequence.

    Args:
        table: The rank's row table.
        dcp_rank, dcp_size: This rank and its DCP group size.
        send_ptrs: Every rank's mapped send buffer, ``num_buffers *
            chunk_units`` units of a whole block's rows each.
        flag_ptrs: Every rank's mapped flags: ``2 * len(strides) * dcp_size``
            int64, zeroed.
        device: The KV cache device.
        chunk_units: Units per chunk.
        num_buffers: 1 or 2 send buffers (2: pack and gather overlap).
    """

    def __init__(
        self,
        table: PairRowTable,
        dcp_rank: int,
        dcp_size: int,
        send_ptrs: Sequence[int],
        flag_ptrs: Sequence[int],
        device: torch.device,
        *,
        chunk_units: int = 4,
        num_buffers: int = 2,
        tile_vectors: int = _GATHER_TILE_VECTORS,
        num_warps: int = _GATHER_WARPS,
        ctas_per_sm: int = _GATHER_CTAS_PER_SM,
    ):
        if num_buffers not in (1, 2) or chunk_units < 1:
            raise ValueError(f"num_buffers {num_buffers}, chunk_units {chunk_units}")
        self.table = table
        self.dcp_rank, self.dcp_size = dcp_rank, dcp_size
        self.device = torch.device(device)
        self.chunk_units, self.num_buffers = chunk_units, num_buffers
        self.num_warps = num_warps
        # A persistent grid (0: one CTA per work item).
        self.max_ctas = ctas_per_sm * torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        unit_bytes = 2 * table.half_bytes
        self.unit_bytes = unit_bytes
        self._send = torch.as_tensor(
            _I64Buffer(
                send_ptrs[dcp_rank], num_buffers * chunk_units * unit_bytes // 8
            ),
            device=self.device,
        ).view(torch.int32)
        strides = all_exchange_strides(dcp_size)
        n_sets = len(strides)

        def flag(owner: int, kind: int, flag_set: int, peer: int) -> int:
            return flag_ptrs[owner] + 8 * ((kind * n_sets + flag_set) * dcp_size + peer)

        def addrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values or [0], dtype=torch.int64, device=self.device)

        self.stages: dict[int, _GatherStage] = {}
        for flag_set, remote in enumerate(strides):
            ratio = dcp_size // remote
            p, my_q = dcp_rank % remote, dcp_rank // remote
            ranks = [p + remote * q for q in range(ratio)]
            others = [x for x in ranks if x != dcp_rank]
            entries, num_programs, classes = _gather_plan(table, ratio, tile_vectors)
            # kind 0 = packed, 1 = consumed; flags[owner][kind][set][peer].
            self.stages[remote] = _GatherStage(
                remote=remote,
                ratio=ratio,
                my_q=my_q,
                flag_set=flag_set,
                arrays=torch.tensor(entries, dtype=torch.int64, device=self.device),
                num_programs=num_programs,
                constants=dict(
                    RATIO=ratio,
                    MY_Q=my_q,
                    QROWS=table.block_size // ratio,
                    BLOCK_STRIDE=table.block_stride,
                    UNIT_WORDS=unit_bytes // 4,
                    SLOT_WORDS=unit_bytes // ratio // 4,
                    CLASSES=classes,
                ),
                peers=addrs([send_ptrs[x] for x in ranks]),
                signal_packed=addrs([flag(x, 0, flag_set, dcp_rank) for x in others]),
                wait_packed=addrs([flag(dcp_rank, 0, flag_set, x) for x in others]),
                signal_consumed=addrs([flag(x, 1, flag_set, dcp_rank) for x in others]),
                wait_consumed=addrs([flag(dcp_rank, 1, flag_set, x) for x in others]),
            )
        self._seq = {remote: 0 for remote in self.stages}

    def exchange(self, units: Sequence[PairUnit]) -> None:
        """Rewrite the units' blocks in interleave-1 order, queued on the
        current stream without a host sync. Every rank of the DCP group passes
        the same units; P DCP sizes run in the order they first appear."""
        by_remote: dict[int, list[PairUnit]] = {}
        for u in units:
            remote = u.remote_dcp_size or self.dcp_size // 2
            by_remote.setdefault(remote, []).append(u)
        for remote, group_units in by_remote.items():
            stage = self.stages.get(remote)
            if stage is None:
                raise NixlPairModeError(
                    f"DCP peer gather: no stage for P DCP {remote} at DCP "
                    f"{self.dcp_size}"
                )
            rows = async_tensor_h2d(
                [[u.block_id, u.sources] for u in group_units], self.device, torch.int64
            )
            self._run(stage, len(group_units), rows)

    def _launch(self, stage, gather_rows, gather_buf, pack_rows, pack_buf) -> None:
        n_g = 0 if gather_rows is None else gather_rows.shape[0]
        n_p = 0 if pack_rows is None else pack_rows.shape[0]
        chunk_words = self.chunk_units * self.unit_bytes // 4
        any_rows = gather_rows if gather_rows is not None else pack_rows
        total_parts = (n_g + n_p) * stage.ratio
        total_work = total_parts * stage.num_programs
        grid = total_work if self.max_ctas <= 0 else min(total_work, self.max_ctas)
        _gather_kernel[(grid,)](
            any_rows if gather_rows is None else gather_rows,
            n_g * stage.ratio,
            total_parts,
            total_work,
            gather_buf * chunk_words,
            any_rows if pack_rows is None else pack_rows,
            pack_buf * chunk_words,
            stage.arrays,
            self._send,
            stage.peers,
            **stage.constants,
            num_warps=self.num_warps,
        )

    def _sync(self, stage, consumed: int | None, packed: int | None) -> None:
        _gather_sync_kernel[(1,)](
            stage.signal_consumed,
            stage.wait_consumed,
            consumed or 0,
            stage.signal_packed,
            stage.wait_packed,
            packed or 0,
            NPEERS=stage.ratio - 1,
            DO_CONSUMED=consumed is not None,
            DO_PACKED=packed is not None,
            num_warps=1,
        )

    def _run(self, stage: _GatherStage, num_units: int, rows: torch.Tensor) -> None:
        k = self.chunk_units
        chunks = [rows[i : i + k] for i in range(0, num_units, k)]
        first = self._seq[stage.remote] + 1
        self._seq[stage.remote] += len(chunks)
        nb = self.num_buffers

        def buf(i: int) -> int:
            return (first + i) % nb

        if nb == 1:
            for i, chunk in enumerate(chunks):
                self._launch(stage, None, 0, chunk, 0)
                self._sync(stage, None, first + i)
                self._launch(stage, chunk, 0, None, 0)
                self._sync(stage, first + i, None)
            return
        self._launch(stage, None, 0, chunks[0], buf(0))
        self._sync(stage, None, first)
        for i, chunk in enumerate(chunks):
            nxt = chunks[i + 1] if i + 1 < len(chunks) else None
            # Gather chunk i; pack chunk i + 1 into the other buffer, whose
            # readers (chunk i - 1) the previous sync waited for.
            self._launch(stage, chunk, buf(i), nxt, buf(i + 1))
            self._sync(stage, first + i, None if nxt is None else first + i + 1)

    def check_round_trip(self) -> float:
        """Gather a scratch block filled with this rank's byte at every P DCP
        size and check quarter ``q`` came from rank ``p + W q``; returns the
        one-unit gather time (ms) at the largest ratio. On every rank of the
        DCP group at once; compiles every kernel variant."""
        table = self.table
        offset = table.base_addr % 16
        best = float("inf")
        for remote in sorted(self.stages, reverse=True):
            stage = self.stages[remote]
            for timed in range(3):
                scratch = torch.full(
                    (offset + table.block_stride,),
                    _fill_byte(self.dcp_rank),
                    dtype=torch.uint8,
                    device=self.device,
                )
                delta = scratch.data_ptr() + offset - table.base_addr
                rows = async_tensor_h2d([[0, stage.ratio]], self.device, torch.int64)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record(current_stream())
                self._run(stage.rebased(delta), 1, rows)
                end.record(current_stream())
                end.synchronize()
                if remote == min(self.stages):
                    best = min(best, start.elapsed_time(end))
                self._check(scratch[offset:].cpu().numpy(), stage)
            self._warm_chunks(stage, offset)
        return best

    def _warm_chunks(self, stage: _GatherStage, offset: int) -> None:
        """Run ``chunk_units + 1`` scratch blocks (two chunks) through the
        gather at this stage and check each one: compiles the middle sync
        variant (signal consumed AND packed) and the gather + pack launch,
        which a one-unit round trip never reaches. Without it, the first
        served exchange of more than ``chunk_units`` units at a P DCP size
        compiles on the host in the step (33-39 ms measured warm-cache).
        Collective: every rank of the DCP group runs it at once."""
        table = self.table
        n = self.chunk_units + 1
        scratch = torch.full(
            (offset + n * table.block_stride,),
            _fill_byte(self.dcp_rank),
            dtype=torch.uint8,
            device=self.device,
        )
        delta = scratch.data_ptr() + offset - table.base_addr
        rows = async_tensor_h2d(
            [[b, stage.ratio] for b in range(n)], self.device, torch.int64
        )
        self._run(stage.rebased(delta), n, rows)
        host = scratch[offset:].cpu().numpy()
        for b in range(n):
            self._check(
                host[b * table.block_stride : (b + 1) * table.block_stride], stage
            )

    def _check(self, scratch: np.ndarray, stage: _GatherStage) -> None:
        table = self.table
        p = self.dcp_rank % stage.remote
        expected = np.full_like(scratch, _fill_byte(self.dcp_rank))
        qrows = table.block_size // stage.ratio
        for q in range(stage.ratio):
            rows = np.arange(q * qrows, (q + 1) * qrows)
            for array in table.arrays:
                starts = table.row_offsets(array, [0], rows)[0]
                expected[starts[:, None] + np.arange(array.width)] = _fill_byte(
                    p + stage.remote * q
                )
        wrong = np.flatnonzero(scratch != expected)
        if wrong.size:
            raise NixlPairModeError(
                f"DCP peer gather: the check block of DCP rank {self.dcp_rank} at P "
                f"DCP {stage.remote} came back with {wrong.size} wrong bytes, the "
                f"first at offset {wrong[0]}: {scratch[wrong[0]]} instead of "
                f"{expected[wrong[0]]}"
            )


def build_sm_peer_gather(
    exchanger: "DcpStagedExchanger",
    cpu_group: Any,
    *,
    num_buffers: int = 2,
    tile_vectors: int = _GATHER_TILE_VECTORS,
    num_warps: int = _GATHER_WARPS,
    ctas_per_sm: int = _GATHER_CTAS_PER_SM,
) -> "SmPeerGather | None":
    """Transport "sm_gather": make ``exchanger`` run every
    exchange as one inline SM peer gather per chunk (``SmPeerGather``) when
    every rank of the DCP group (``cpu_group``) is on this host, the block
    splits at every ratio, and every rank keeps 1 GiB free after the send
    buffers; else leave it and return None. Collective over the group. The
    round trip at every P DCP size is checked before it is used."""
    import torch.distributed as dist

    first = exchanger.first
    table = first.table
    size = dist.get_world_size(cpu_group)
    nbytes = num_buffers * first.chunk_units * 2 * table.half_bytes
    ok, reason = True, ""
    try:
        from vllm import _custom_ops as ops

        if not hasattr(ops, "allocate_shared_buffer_and_handle"):
            ok, reason = False, "no shared-buffer ops"
        for remote in all_exchange_strides(size):
            _gather_plan(table, size // remote, _GATHER_TILE_VECTORS)
        free = torch.accelerator.get_memory_info(first.device)[0]
        if free - nbytes < _MIN_FREE_BYTES:
            ok, reason = False, (
                f"{free / (1 << 30):.2f} GiB free, "
                f"{nbytes / (1 << 30):.2f} GiB needed + 1 GiB"
            )
    except Exception as e:  # noqa: BLE001 - capability probe
        ok, reason = False, repr(e)
    views: list[Any] = [None] * size
    dist.all_gather_object(views, (socket.gethostname(), ok, reason), group=cpu_group)
    if len({h for h, _, _ in views}) != 1 or not all(o for _, o, _ in views):
        logger.info(
            "NIXL DCP pair exchange: SM peer gather off (DCP group on hosts %s, "
            "capable %s: %s).",
            sorted({h for h, _, _ in views}),
            [o for _, o, _ in views],
            "; ".join(sorted({r for _, _, r in views if r})) or "-",
        )
        return None
    from vllm.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    rank = dist.get_rank(cpu_group)
    n_sets = len(all_exchange_strides(size))
    send_ptrs = CustomAllreduce.create_shared_buffer(nbytes, cpu_group)
    flag_ptrs = CustomAllreduce.create_shared_buffer(16 * n_sets * size, cpu_group)
    flags = torch.as_tensor(
        _DeviceBuffer(flag_ptrs[rank], (16 * n_sets * size,)), device=first.device
    )
    flags.zero_()
    torch.accelerator.synchronize()
    dist.barrier(group=cpu_group)
    gather = SmPeerGather(
        table,
        rank,
        size,
        send_ptrs,
        flag_ptrs,
        first.device,
        chunk_units=first.chunk_units,
        num_buffers=num_buffers,
        tile_vectors=tile_vectors,
        num_warps=num_warps,
        ctas_per_sm=ctas_per_sm,
    )
    gather_ms = gather.check_round_trip()
    torch.accelerator.synchronize()
    exchanger.gather = gather
    free_after = torch.accelerator.get_memory_info(first.device)[0]
    logger.info(
        "NIXL DCP pair exchange: SM peer gather inline (one stage; CUDA-IPC "
        "mapped send buffers, SM loads, flag kernels; no copy engine, no side "
        "stream) between the %d DCP ranks of this host. %d x %d units x %.2f MB "
        "send buffers; one unit gathers in %.3f ms; round trip checked at P DCP "
        "%s. Free device memory %.2f GiB.",
        size,
        num_buffers,
        first.chunk_units,
        2 * table.half_bytes / 1e6,
        gather_ms,
        sorted(gather.stages),
        free_after / (1 << 30),
    )
    return gather


# ----------------------------------------------------------------------------
# Transport selection (kv_connector_extra_config "dcp_pair_exchange_transport")
# ----------------------------------------------------------------------------

#: Transports of the swaps between partner ranks. The pack and unpack are the
#: Triton kernels of ``DcpPairExchanger`` in every case.
#:
#: - ``nccl`` (alias ``triton_pack``): NCCL send/recv inline on the current
#:   stream, before the forward. Works across hosts. Explicitly pins NCCL.
#: - ``peer_copy``: copy-engine copies of the partner's CUDA-IPC mapped send
#:   buffer, ordered by stream memory operations, on a side stream beside the
#:   forward (``PeerCopySwap``). One host must hold the DCP group, else NCCL.
#: - ``sm_swap``: SM loads of the partner's mapped send buffer, inline, ordered
#:   by flag kernels (``SmPeerSwap``). One host, else NCCL.
#: - ``sm_gather``: one inline SM peer gather per chunk in place of the staged
#:   pair swaps (``SmPeerGather``). One host and 1 GiB free after its buffers,
#:   else the staged ``sm_swap`` swaps, else NCCL.
DCP_PAIR_EXCHANGE_TRANSPORTS = (
    "nccl",
    "triton_pack",
    "peer_copy",
    "sm_swap",
    "sm_gather",
)
DEFAULT_DCP_PAIR_EXCHANGE_TRANSPORT = "nccl"


def resolve_transport(transport: Any) -> str:
    """The canonical transport name of a ``dcp_pair_exchange_transport``
    value (``triton_pack`` is ``nccl``). Raises ValueError on any other."""
    if transport not in DCP_PAIR_EXCHANGE_TRANSPORTS:
        raise ValueError(
            "NIXL dcp_pair_exchange_transport must be one of "
            f"{', '.join(DCP_PAIR_EXCHANGE_TRANSPORTS)}; got {transport!r}"
        )
    return "nccl" if transport == "triton_pack" else transport


def install_transport(
    exchanger: DcpStagedExchanger,
    transport: str,
    cpu_group: Any | None,
    *,
    automatic: bool | None = None,
) -> bool:
    """Switch a warmed-up `exchanger` to `transport` (see
    `DCP_PAIR_EXCHANGE_TRANSPORTS`). Collective over the DCP group
    `cpu_group` for every transport but `nccl`. If a worker supplies
    `automatic`, even explicit NCCL votes on the DCP8 registration mode.
    Without a CPU group the exchanger stays on its communicator.

    Returns:
        Whether exchanges run on a side stream (`peer_copy` only).

    """
    transport = resolve_transport(transport)
    if automatic is not None and cpu_group is not None and exchanger.dcp_size == 8:
        from . import dcp_fabric

        exchanger.fabric = dcp_fabric.try_install(
            exchanger, cpu_group, transport, automatic
        )
        if automatic:
            return False
    if transport == "nccl" or cpu_group is None:
        return False
    if transport == "peer_copy":
        return build_peer_copy_swap(exchanger, cpu_group) is not None
    if transport == "sm_gather":
        if build_sm_peer_gather(exchanger, cpu_group) is not None:
            return False
        # The gather cannot run (hosts, shared-buffer ops, block split or free
        # memory): fall back to the staged SM peer swaps, which leave the
        # exchanger on NCCL only if they cannot run either. Both builders
        # decide collectively, so every rank of the group takes the same path.
        logger.info(
            "NIXL DCP pair exchange: SM peer gather unavailable; trying the "
            "staged SM peer swaps."
        )
    else:
        assert transport == "sm_swap"
    build_sm_peer_swap(exchanger, cpu_group)
    return False
