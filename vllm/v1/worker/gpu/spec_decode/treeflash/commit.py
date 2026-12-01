# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Commit of the accepted path of a TreeFlash verify step: byte moves, in
place, from where a tree step leaves the rows of the path in the stock caches
to where a chain verify of that path leaves them."""

from collections.abc import Sequence
from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import CONV_HISTORY, TreeState
from vllm.v1.worker.mamba_utils import _memcpy_u64_tiled

# Programs that share the move of one Mamba2 state.
_STATE_TILES = 64
# 8-byte words per iteration of a state move.
_STATE_COPY_BLOCK = 1024
# Features per program of the conv column move.
_CONV_BLOCK = 512


def address_table(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    """Device table of the tensors' data addresses."""
    return torch.tensor(
        [t.data_ptr() for t in tensors], dtype=torch.int64, device=tensors[0].device
    )


def cache_group_ids(
    kv_cache_config: KVCacheConfig, layer_names: Sequence[str]
) -> list[int]:
    """Index of the KV cache group of each layer."""
    group_of_layer = {
        layer_name: group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        for layer_name in group.layer_names
    }
    return [group_of_layer[layer_name] for layer_name in layer_names]


def _same_layout(cache: torch.Tensor, other: torch.Tensor) -> bool:
    """Whether one set of strides addresses both caches."""
    return (
        cache.dtype == other.dtype
        and cache.shape[1:] == other.shape[1:]
        and cache.stride() == other.stride()
    )


class _StepTable:
    """Device table of where a per-step buffer of each layer is.

    The layers of a cache group share the buffer of a step that the commit
    reads (state indices, slot mapping). Its owner keeps it in place from
    step to step, so the table is written again only when a buffer moved.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        layer_names: Sequence[str],
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        group_ids = cache_group_ids(kv_cache_config, layer_names)
        groups = sorted(set(group_ids))
        # One layer of every cache group, to look the group's buffer up by.
        self.layer_names = [
            layer_names[group_ids.index(group_id)] for group_id in groups
        ]
        self._layer_groups = [groups.index(group_id) for group_id in group_ids]
        self._dtype = dtype
        self._table = torch.zeros(
            (2, len(layer_names)), dtype=torch.int64, device=device
        )
        self._columns = self._table.unbind(0)
        self._rows: list[tuple[int, int]] = []

    def locate(self, buffers: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """Per-layer int64 tables of the address and the first stride of the
        `buffers` of the cache groups, given in the order of `layer_names`."""
        rows = [(buffer.data_ptr(), buffer.stride(0)) for buffer in buffers]
        if rows != self._rows:
            assert all(buffer.dtype == self._dtype for buffer in buffers)
            table = torch.tensor(rows, dtype=torch.int64)[self._layer_groups]
            self._table.copy_(table.t())
            self._rows = rows
        return self._columns


@triton.jit
def _move_ring_rows(
    unit_ptr,  # the rows of one unit (head or group) of a ring, as raw bits
    src_row,  # [NODE_LANES] ring rows of the accepted nodes
    dst_row,  # [NODE_LANES] ring rows of their depths
    moved,  # [NODE_LANES] whether the row of a depth moves
    stride_row,
    stride_col,
    WIDTH: tl.constexpr,
    WIDTH_BLOCK: tl.constexpr,
):
    """The rows of the accepted nodes to the rows of their depths, all loads
    before the stores: the source of a depth can be the row of a later one."""
    col = tl.arange(0, WIDTH_BLOCK)
    mask = moved[:, None] & (col < WIDTH)[None, :]
    elements = unit_ptr + col[None, :].to(tl.int64) * stride_col
    rows = tl.load(elements + src_row[:, None] * stride_row, mask=mask)
    tl.debug_barrier()
    tl.store(elements + dst_row[:, None] * stride_row, rows, mask=mask)


@triton.jit
def _mamba_commit_kernel(
    path_ptr,  # [num_reqs, N] int32, accepted node by depth
    count_ptr,  # [num_reqs] int32, accepted draft nodes
    state_col_ptr,  # [num_reqs, N] int32, state column of every node
    ssm_addr_ptr,  # per layer, int64: the address of its SSM state cache
    conv_addr_ptr,  # and of its conv state cache
    state_indices_addr_ptr,  # and of the step's state indices [num_reqs, N] int32
    state_indices_stride_ptr,  # and the row stride of those
    ring_addr_ptr,  # ReplaySSM, per layer: x, B and dt ring, ring start, count
    ssm_block_bytes,  # bytes between two blocks of an SSM state cache
    state_bytes,  # bytes of one SSM state
    stride_conv_block,  # element strides of a conv state cache
    stride_conv_dim,
    stride_conv_col,
    stride_x_block,  # element strides of the x, B and dt rings
    stride_x_head,
    stride_x_row,
    stride_b_block,
    stride_b_group,
    stride_b_row,
    stride_dt_block,
    stride_dt_head,
    stride_dt_row,
    stride_tracker,  # element stride of the ring trackers from slot to slot
    num_reqs,
    num_state_programs,
    N: tl.constexpr,
    NODE_LANES: tl.constexpr,  # N rounded up to a power of two
    FIRST_ROW_COL: tl.constexpr,
    NULL_BLOCK: tl.constexpr,
    STATE_TILES: tl.constexpr,
    COPY_BLOCK: tl.constexpr,
    CONV_DIM: tl.constexpr,
    CONV_BLOCK: tl.constexpr,
    NUM_CONV_BLOCKS: tl.constexpr,
    REPLAY: tl.constexpr,
    RING_LEN: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    STATE_SIZE: tl.constexpr,
    HEAD_DIM_LANES: tl.constexpr,  # the sizes rounded up to powers of two
    STATE_SIZE_LANES: tl.constexpr,
    NUM_HEADS_LANES: tl.constexpr,
):
    """Programs `[0, num_state_programs)` move one of `STATE_TILES` byte runs
    of the state slots of one layer and request, or with ReplaySSM (`REPLAY`)
    the ring rows of every `STATE_TILES`-th head and group, the others
    `CONV_BLOCK` features of its bfloat16 conv line: two moves in one kernel,
    so that a tree step commits its Mamba2 caches in one launch. See
    `MambaCommit`."""
    pid = tl.program_id(0)
    # Triton merges the variables of the branches by name: no name below is
    # used in two of them.
    if REPLAY:
        if pid < num_state_programs:
            ring_tile = pid % STATE_TILES
            ring_rest = pid // STATE_TILES
            ring_req = ring_rest % num_reqs
            ring_layer = ring_rest // num_reqs
            # The rings and the trackers live in the block of the first slot.
            live = tl.load(
                tl.load(state_indices_addr_ptr + ring_layer).to(
                    tl.pointer_type(tl.int32)
                )
                + ring_req * tl.load(state_indices_stride_ptr + ring_layer)
            ).to(tl.int64)
            addrs = ring_addr_ptr + ring_layer * 5
            ring_start = tl.load(
                tl.load(addrs + 3).to(tl.pointer_type(tl.int32)) + live * stride_tracker
            )
            ring_count = tl.load(
                tl.load(addrs + 4).to(tl.pointer_type(tl.int32)) + live * stride_tracker
            )
            # The step appended its rows from `ring_start + ring_count` on.
            lane = tl.arange(0, NODE_LANES)
            ring_node = tl.load(path_ptr + ring_req * N + lane, mask=lane < N, other=0)
            ring_node = tl.minimum(tl.maximum(ring_node, 0), N - 1)
            ring_moved = (
                (lane >= 1)
                & (lane <= tl.load(count_ptr + ring_req))
                & (ring_node != lane)
                & (live != NULL_BLOCK)
            )
            base = (ring_start + ring_count).to(tl.int64)
            src_row = (base + ring_node) % RING_LEN
            dst_row = (base + lane) % RING_LEN
            # x and B as 16-bit words, dt as 32-bit words.
            x_ring = tl.load(addrs).to(tl.pointer_type(tl.uint16))
            b_ring = tl.load(addrs + 1).to(tl.pointer_type(tl.uint16))
            dt_ring = tl.load(addrs + 2).to(tl.pointer_type(tl.uint32))
            x_block = x_ring + live * stride_x_block
            for head in range(ring_tile, NUM_HEADS, STATE_TILES):
                _move_ring_rows(
                    x_block + head * stride_x_head,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_x_row,
                    1,
                    WIDTH=HEAD_DIM,
                    WIDTH_BLOCK=HEAD_DIM_LANES,
                )
            b_block = b_ring + live * stride_b_block
            for group in range(ring_tile, NUM_GROUPS, STATE_TILES):
                _move_ring_rows(
                    b_block + group * stride_b_group,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_b_row,
                    1,
                    WIDTH=STATE_SIZE,
                    WIDTH_BLOCK=STATE_SIZE_LANES,
                )
            if ring_tile == 0:
                # The rows of all heads: a head is a column of the dt ring.
                _move_ring_rows(
                    dt_ring + live * stride_dt_block,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_dt_row,
                    stride_dt_head,
                    WIDTH=NUM_HEADS,
                    WIDTH_BLOCK=NUM_HEADS_LANES,
                )
    elif pid < num_state_programs:
        tile = pid % STATE_TILES
        ssm_rest = pid // STATE_TILES
        ssm_req = ssm_rest % num_reqs
        ssm_layer = ssm_rest // num_reqs
        slots = tl.load(state_indices_addr_ptr + ssm_layer).to(
            tl.pointer_type(tl.int32)
        ) + ssm_req * tl.load(state_indices_stride_ptr + ssm_layer)
        ssm_cache = tl.load(ssm_addr_ptr + ssm_layer)
        ssm_count = tl.load(count_ptr + ssm_req)
        for depth in tl.static_range(1, N):
            # Entries behind `count` are stale: clamped, they stay in range.
            ssm_node = tl.load(path_ptr + ssm_req * N + depth)
            ssm_node = tl.minimum(tl.maximum(ssm_node, 0), N - 1)
            col = tl.load(state_col_ptr + ssm_req * N + ssm_node)
            col = tl.minimum(tl.maximum(col, 0), N - 1)
            src = tl.load(slots + col).to(tl.int64)
            dst = tl.load(slots + depth).to(tl.int64)
            # The null block (padded and dummy requests) is never touched.
            if (
                (depth <= ssm_count)
                & (col != depth)
                & (src != NULL_BLOCK)
                & (dst != NULL_BLOCK)
            ):
                _memcpy_u64_tiled(
                    ssm_cache + src * ssm_block_bytes,
                    ssm_cache + dst * ssm_block_bytes,
                    state_bytes,
                    tile,
                    COPY_BLOCK_SIZE=COPY_BLOCK,
                    NUM_TILES=STATE_TILES,
                )
                # Every thread finishes a depth before any starts the next.
                tl.debug_barrier()
    if pid >= num_state_programs:
        conv_pid = pid - num_state_programs
        feats = (conv_pid % NUM_CONV_BLOCKS) * CONV_BLOCK + tl.arange(0, CONV_BLOCK)
        conv_rest = conv_pid // NUM_CONV_BLOCKS
        conv_req = conv_rest % num_reqs
        conv_layer = conv_rest // num_reqs
        # The conv line of a request is the block of its first state slot.
        line = tl.load(
            tl.load(state_indices_addr_ptr + conv_layer).to(tl.pointer_type(tl.int32))
            + conv_req * tl.load(state_indices_stride_ptr + conv_layer)
        ).to(tl.int64)
        # Element-wise copies of the raw bits.
        conv_cache = tl.load(conv_addr_ptr + conv_layer).to(tl.pointer_type(tl.uint16))
        k = tl.arange(0, NODE_LANES)
        conv_node = tl.load(path_ptr + conv_req * N + k, mask=k < N, other=0)
        conv_node = tl.minimum(tl.maximum(conv_node, 0), N - 1)
        moved = (
            (k >= 1)
            & (k <= tl.load(count_ptr + conv_req))
            & (conv_node != k)
            & (line != NULL_BLOCK)
        )
        mask = moved[:, None] & (feats < CONV_DIM)[None, :]
        features = (
            conv_cache
            + line * stride_conv_block
            + feats[None, :].to(tl.int64) * stride_conv_dim
        )
        src_col = (FIRST_ROW_COL + conv_node).to(tl.int64)
        dst_col = (FIRST_ROW_COL + k).to(tl.int64)
        rows = tl.load(features + src_col[:, None] * stride_conv_col, mask=mask)
        # Every thread has loaded before any stores.
        tl.debug_barrier()
        tl.store(features + dst_col[:, None] * stride_conv_col, rows, mask=mask)


@triton.jit
def _key_value_commit_kernel(
    path_ptr,  # [num_reqs, N] int32, accepted node by depth
    count_ptr,  # [num_reqs] int32, accepted draft nodes
    cache_addr_ptr,  # per layer, int64: the address of its cache
    slot_mapping_addr_ptr,  # and of the step's slot mapping [num_reqs * N] int64
    stride_page,  # byte strides of a cache
    stride_head,
    stride_token,
    N: tl.constexpr,
    NODE_LANES: tl.constexpr,  # N rounded up to a power of two
    NUM_HEADS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    """Grid `(layers, num_reqs * NUM_HEADS)`: the row of `path[k]` goes to the
    slot of row `k`, for `k = 1 .. count`."""
    layer = tl.program_id(0)
    req = tl.program_id(1) // NUM_HEADS
    head = tl.program_id(1) % NUM_HEADS
    cache = tl.load(cache_addr_ptr + layer).to(tl.pointer_type(tl.uint8))
    slots = (
        tl.load(slot_mapping_addr_ptr + layer).to(tl.pointer_type(tl.int64)) + req * N
    )
    k = tl.arange(0, NODE_LANES)
    node = tl.load(path_ptr + req * N + k, mask=k < N, other=0)
    # Entries behind `count` are stale: clamped, they stay in range.
    node = tl.minimum(tl.maximum(node, 0), N - 1)
    src = tl.load(slots + node)
    dst = tl.load(slots + k, mask=k < N, other=-1)
    # A negative slot pads the rows of dummy batches and is never touched.
    moved = (
        (k >= 1)
        & (k <= tl.load(count_ptr + req))
        & (node != k)
        & (src >= 0)
        & (dst >= 0)
    )
    byte = tl.arange(0, ROW_BLOCK)
    mask = moved[:, None] & (byte < ROW_BYTES)[None, :]
    head_rows = cache + head * stride_head + byte[None, :]
    src_row = (src // PAGE_TOKENS) * stride_page + (src % PAGE_TOKENS) * stride_token
    dst_row = (dst // PAGE_TOKENS) * stride_page + (dst % PAGE_TOKENS) * stride_token
    rows = tl.load(head_rows + src_row[:, None], mask=mask)
    # Every thread has loaded before any stores.
    tl.debug_barrier()
    tl.store(head_rows + dst_row[:, None], rows, mask=mask)


class MambaCommit:
    """Commit of the accepted path into the Mamba2 caches, in one launch.

    A tree step leaves the state of node `i` in slot
    `state_indices[b, state_col[b, i]]` and the conv line of request `b` as
    `[c_1, c_2, x_0, .., x_{N-1}]`. For `k = 1 .. count`:

    * `slot[k] <- slot[state_col[path[k]]]`, `k` ascending: a slot can be the
      source of one depth and the destination of a later one, and
      `state_col[i] >= depth[i]` makes that order safe;
    * conv column `2 + path[k]` to column `2 + k`, all loads before the
      stores: `path[k] >= k`, so a source is never an earlier destination.

    With FlashInfer ReplaySSM the step stored no state: it appended the rows of
    the nodes to the ring of the live slot from row `r = ring_start +
    num_committed` on (mod the ring length), so the ring rows `r + path[k]`
    of x, B and dt go to `r + k` instead, all loads before the stores. The
    ring trackers, which the model state updates after the commit, then see
    the rows of a chain step of the path.
    """

    def __init__(self, tree: TreeState) -> None:
        self.tree = tree
        self._num_reqs = tree.path.shape[0]

    def bind_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
        layer_names: Sequence[str],
        kv_caches: Sequence[tuple[torch.Tensor, ...]],
        trackers: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> None:
        """Take the caches (conv state, SSM state) of the Mamba2 tree layers;
        to be called after every allocation of the caches. With ReplaySSM the
        caches also hold the x, B and dt rings, and `trackers` holds the ring
        start and the committed rows of every layer, indexed by slot: views
        into the cache pages, with the page stride."""
        # The conv states as (blocks, dim, columns), in either layout.
        conv_states = [
            caches[0] if is_conv_state_dim_first() else caches[0].transpose(-1, -2)
            for caches in kv_caches
        ]
        ssm_states = [caches[1] for caches in kv_caches]
        conv_state, ssm_state = conv_states[0], ssm_states[0]
        num_columns = CONV_HISTORY - 1 + self.tree.num_nodes
        ssm_block_bytes = ssm_state.stride(0) * ssm_state.element_size()
        supported = (
            # One launch takes one set of strides for all layers.
            all(_same_layout(t, conv_state) for t in conv_states)
            and all(_same_layout(t, ssm_state) for t in ssm_states)
            # The history columns that stay and a 16-bit column per node.
            and conv_state.shape[2] >= num_columns
            and conv_state.element_size() == 2
            # A state is moved as one run of 8-byte words.
            and ssm_state[0].is_contiguous()
            and ssm_block_bytes % 8 == 0
        )
        if not supported:
            shapes = {(t.dtype, tuple(t.shape[1:])) for t in conv_states + ssm_states}
            raise ValueError(
                "tree_head requires the Mamba2 layers to share one cache "
                f"layout, with at least {num_columns} 16-bit conv state columns "
                f"and contiguous SSM states, got {sorted(shapes, key=str)}"
            )
        self._conv_dim = conv_state.shape[1]
        self._conv_strides = conv_state.stride()
        self._ssm_block_bytes = ssm_block_bytes
        self._state_bytes = ssm_state[0].numel() * ssm_state.element_size()
        self._conv_addr = address_table(conv_states)
        self._ssm_addr = address_table(ssm_states)
        self._bind_rings(kv_caches, trackers)
        # The state indices of a step, int32 [num_reqs, N], per cache group.
        self._state_indices = _StepTable(
            kv_cache_config, layer_names, torch.int32, ssm_state.device
        )
        # The programs of the state slots, then those of the conv lines.
        self._num_conv_blocks = triton.cdiv(self._conv_dim, _CONV_BLOCK)
        num_lines = len(layer_names) * self._num_reqs
        self._num_state_programs = num_lines * _STATE_TILES
        self._grid = (self._num_state_programs + num_lines * self._num_conv_blocks,)

    def _bind_rings(
        self,
        kv_caches: Sequence[tuple[torch.Tensor, ...]],
        trackers: Sequence[tuple[torch.Tensor, torch.Tensor]] | None,
    ) -> None:
        self._replay = trackers is not None
        if trackers is None:
            # Never read: the state slots are moved instead.
            self._ring_addr = self._ssm_addr
            self._ring_strides = [0] * 10
            self._ring_sizes = dict.fromkeys(
                ("RING_LEN", "NUM_HEADS", "HEAD_DIM", "NUM_GROUPS", "STATE_SIZE"), 1
            )
            return
        rings = [caches[2:5] for caches in kv_caches]
        x_ring, b_ring, dt_ring = rings[0]
        tracker_strides = {t.stride(0) for pair in trackers for t in pair}
        supported = (
            all(
                _same_layout(t, first)
                for layer_rings in rings
                for t, first in zip(layer_rings, rings[0])
            )
            and x_ring.element_size() == b_ring.element_size() == 2
            and dt_ring.element_size() == 4
            and x_ring.shape[2] == dt_ring.shape[2] == b_ring.shape[2]
            # One launch reads the trackers of all layers with one stride.
            and len(tracker_strides) == 1
        )
        if not supported:
            shapes = {(t.dtype, tuple(t.shape[1:])) for r in rings for t in r}
            raise ValueError(
                "tree_head requires with ReplaySSM 16-bit x and B rings and an "
                "fp32 dt ring of one length and one layout in all Mamba2 "
                f"layers, got {sorted(shapes, key=str)}"
            )
        self._ring_addr = address_table(
            [
                t
                for (x, b, dt), (start, committed) in zip(rings, trackers)
                for t in (x, b, dt, start, committed)
            ]
        )
        self._ring_strides = [
            *x_ring.stride()[:3],
            *b_ring.stride()[:3],
            *dt_ring.stride()[:3],
            *tracker_strides,
        ]
        self._ring_sizes = {
            "RING_LEN": x_ring.shape[2],
            "NUM_HEADS": x_ring.shape[1],
            "HEAD_DIM": x_ring.shape[3],
            "NUM_GROUPS": b_ring.shape[1],
            "STATE_SIZE": b_ring.shape[3],
        }

    def commit(self, attn_metadata: dict[str, Any]) -> None:
        """Move the accepted path of the verified step, given its `attn_metadata`."""
        tree = self.tree
        state_indices_addr, state_indices_stride = self._state_indices.locate(
            [
                attn_metadata[layer_name].state_indices_tensor_d
                for layer_name in self._state_indices.layer_names
            ]
        )
        stride_conv_block, stride_conv_dim, stride_conv_col = self._conv_strides
        _mamba_commit_kernel[self._grid](
            tree.path,
            tree.count,
            tree.state_col,
            self._ssm_addr,
            self._conv_addr,
            state_indices_addr,
            state_indices_stride,
            self._ring_addr,
            self._ssm_block_bytes,
            self._state_bytes,
            stride_conv_block,
            stride_conv_dim,
            stride_conv_col,
            *self._ring_strides,
            self._num_reqs,
            self._num_state_programs,
            N=tree.num_nodes,
            NODE_LANES=triton.next_power_of_2(tree.num_nodes),
            FIRST_ROW_COL=CONV_HISTORY - 1,
            NULL_BLOCK=NULL_BLOCK_ID,
            STATE_TILES=_STATE_TILES,
            COPY_BLOCK=_STATE_COPY_BLOCK,
            CONV_DIM=self._conv_dim,
            CONV_BLOCK=_CONV_BLOCK,
            NUM_CONV_BLOCKS=self._num_conv_blocks,
            REPLAY=self._replay,
            **self._ring_sizes,
            HEAD_DIM_LANES=triton.next_power_of_2(self._ring_sizes["HEAD_DIM"]),
            STATE_SIZE_LANES=triton.next_power_of_2(self._ring_sizes["STATE_SIZE"]),
            NUM_HEADS_LANES=triton.next_power_of_2(self._ring_sizes["NUM_HEADS"]),
            num_warps=4,
        )


class KeyValueCommit:
    """Commit of the accepted path into the paged key/value caches, in one
    launch: the rows of `path[k]`, which the step stored at position
    `P + path[k]`, go to `P + k` for `k = 1 .. count`.

    The rows are moved as bytes, which is exact for a target that applies no
    positional encoding to its keys and values.
    """

    def __init__(self, tree: TreeState) -> None:
        self.tree = tree
        self._num_reqs = tree.path.shape[0]

    def bind_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
        layer_names: Sequence[str],
        kv_caches: Sequence[torch.Tensor],
    ) -> None:
        """Take the caches `[pages, heads, tokens per page, row]` of the
        attention tree layers; to be called after every allocation."""
        cache = kv_caches[0]
        if cache.dim() != 4 or not all(_same_layout(t, cache) for t in kv_caches):
            shapes = {(t.dtype, tuple(t.shape[1:]), t.stride()) for t in kv_caches}
            raise ValueError(
                "tree_head requires attention KV caches of one layout "
                f"[pages, heads, tokens, row], got {sorted(shapes, key=str)}"
            )
        if cache.stride(3) != 1:
            raise ValueError(
                "tree_head requires attention KV caches with contiguous rows, "
                f"got strides {cache.stride()}"
            )
        _, self._num_heads, self._page_tokens, row_size = cache.shape
        self._row_bytes = row_size * cache.element_size()
        self._byte_strides = [
            stride * cache.element_size() for stride in cache.stride()[:3]
        ]
        self._cache_addr = address_table(kv_caches)
        # The slot mapping of a step, int64 [num_reqs * N], per cache group.
        self._slot_mapping = _StepTable(
            kv_cache_config, layer_names, torch.int64, cache.device
        )
        self._grid = (len(layer_names), self._num_reqs * self._num_heads)

    def commit(self, attn_metadata: dict[str, Any]) -> None:
        """Move the accepted path of the verified step, given its `attn_metadata`."""
        tree = self.tree
        slot_mapping_addr, _ = self._slot_mapping.locate(
            [
                attn_metadata[layer_name].slot_mapping
                for layer_name in self._slot_mapping.layer_names
            ]
        )
        stride_page, stride_head, stride_token = self._byte_strides
        _key_value_commit_kernel[self._grid](
            tree.path,
            tree.count,
            self._cache_addr,
            slot_mapping_addr,
            stride_page,
            stride_head,
            stride_token,
            N=tree.num_nodes,
            NODE_LANES=triton.next_power_of_2(tree.num_nodes),
            NUM_HEADS=self._num_heads,
            PAGE_TOKENS=self._page_tokens,
            ROW_BYTES=self._row_bytes,
            ROW_BLOCK=triton.next_power_of_2(self._row_bytes),
            num_warps=1,
        )
