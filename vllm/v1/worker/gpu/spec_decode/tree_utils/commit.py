# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Commit of the accepted path of a tree verify step.

Stock speculative decoding verifies a chain of drafts: row `k` of the step
continues row `k - 1` and sits at position `P + k`, behind the `P` committed
tokens, and the caches keep what it writes in the places of row `k`. A draft
tree can have several nodes at one depth, and which of them are kept is known
only after the step. So a tree step gives every node cache entries of its
own, and the commit then moves those of the kept nodes to where a chain step
leaves them.

Where a tree step puts its rows. It is a decode step of one request with `N`
rows, the last sampled token (node 0, the root) and the `N - 1` draft tokens:
row `j` is node `j` and writes at position `P + j`, whatever its depth. The
tree layers keep no cache of their own. They write the stock caches:

* attention: the key/value row of node `j` goes to the slot of position
  `P + j`, by the backend's own cache write with the step's slot mapping;
* Mamba2: the conv state of the request gets one column per node, in node
  order, behind the history columns it keeps, and the recurrent (SSM) state
  after node `j` goes to one of the `N` state slots that speculative
  decoding gives a request, slot `state_col[j]` (see `TreeState`).

What the commit does. The sampler picks the accepted path, the nodes
`accepted_path[0] = 0, accepted_path[1], .., accepted_path[num_accepted_drafts]`
from the root down. For `k = 1 .. num_accepted_drafts` the commit moves the
entries of node `accepted_path[k]` to the places of row `k` of a chain, in
place: the key/value slot of position `P + k`, the conv column of row `k`,
state slot `k`. What is then behind row `num_accepted_drafts` (rejected
nodes, old copies of moved ones) is unused, as the rejected drafts of a chain
step are. The commit runs when the runner calls the speculator's
`commit_spec_tree`, before it post-processes the state of the target: that
post-processing and the next step find the accepted tokens where a chain
step leaves them, and need no change.

The moves copy raw bytes inside each cache, one launch per layer kind, and
read `accepted_path` and `num_accepted_drafts` on the device. They are safe
in place: the key/value rows and the conv columns are all read before any is
written, and the states move one depth after the other, each from a slot
`state_col[accepted_path[k]] >= k` that no earlier depth has written.

With FlashInfer ReplaySSM a Mamba2 layer stores no state on a tree step: its
state update appends the x, B and dt rows of the nodes to the ring of the
request's slot, in node order, behind the committed rows. The commit then
moves the ring rows of the kept nodes to the rows of a chain step instead of
state slots, and the ring trackers advance as after a chain step.

Nothing here depends on what proposed the tree, but the two commits are
written for the caches of two layer kinds: `MambaCommit` for Mamba2 layers,
`KeyValueCommit` for attention over a paged key/value cache whose rows carry
no positional encoding (a row is moved to another position as bytes).
"""

from collections.abc import Sequence
from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState
from vllm.v1.worker.mamba_utils import _memcpy_u64_tiled

# Launch tuning of the Mamba2 commit kernel. None of these is a shape of the
# model: every size and stride of the caches is read from the caches
# themselves in `bind_kv_caches`.
# Programs that share the copy of one recurrent state of a Mamba2 layer.
_STATE_TILES = 64
# 8-byte words that such a program copies per iteration.
_STATE_COPY_BLOCK = 1024
# Conv features that one program moves.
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
        """Table for one per-step buffer of `dtype` per cache group of the layers."""
        group_ids = cache_group_ids(kv_cache_config, layer_names)
        groups = sorted(set(group_ids))
        # The cache groups of the layers, as indices into the groups of the
        # cache config, and one layer of each to look the group's buffer up by.
        self.group_ids = groups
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
        `buffers` of the cache groups, given in the order of `group_ids`, which
        is that of `layer_names`."""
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
    src_row,  # [LANES] ring rows of the accepted nodes
    dst_row,  # [LANES] ring rows of their depths
    moved,  # [LANES] whether the row of a depth moves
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
    accepted_path_ptr,  # [num_reqs, N] int32, in: accepted node by depth
    num_accepted_drafts_ptr,  # [num_reqs] int32, in: accepted draft nodes
    state_col_ptr,  # [num_reqs, N] int32, in: state slot of every node
    ssm_addr_ptr,  # [layers] int64, in: address of each SSM state cache
    conv_addr_ptr,  # [layers] int64, in: address of each conv state cache
    # [layers] int64 each, in: per layer, the address of the step's state
    # indices (int32 [num_reqs, N], the state slots of each request) and
    # their row stride in elements.
    state_indices_addr_ptr,
    state_indices_stride_ptr,
    # [layers, 4] int64, in: ReplaySSM, per layer the address of the x, B and
    # dt ring and of the ring trackers (int32 (ring start, committed rows) per
    # block).
    ring_addr_ptr,
    ssm_block_bytes,  # bytes between two blocks of an SSM state cache
    state_bytes,  # bytes of one SSM state
    stride_conv_block,  # element strides of a conv state cache
    stride_conv_dim,
    stride_conv_col,
    stride_x_block,  # element strides of the x, B and dt rings, the trackers
    stride_x_head,
    stride_x_row,
    stride_b_block,
    stride_b_group,
    stride_b_row,
    stride_dt_block,
    stride_dt_head,
    stride_dt_row,
    stride_trackers_block,
    num_reqs,
    num_state_programs,
    N: tl.constexpr,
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
):
    """Moves the Mamba2 cache entries of the accepted path to where a chain
    step leaves them, for every Mamba2 layer and request, in place.

    For `k = 1 .. num_accepted_drafts` the recurrent (SSM) state of node
    `accepted_path[k]`, which the step left in state slot
    `state_col[accepted_path[k]]` of the request, is copied to state slot
    `k`, and the conv column of that node to the column of row `k`. The
    caches are read and written through the addresses in the tables; the
    tables themselves are only read. `MambaCommit` says why the moves are
    safe in place.

    Grid `(num_state_programs + layers * num_reqs * NUM_CONV_BLOCKS,)`: two
    kinds of program in one kernel, so that a tree step commits its Mamba2
    caches in one launch.

    * Programs `[0, num_state_programs)`, `STATE_TILES` per layer and
      request: each copies one of `STATE_TILES` byte runs (tiles) of the
      states of that layer and request, one depth after the other. With
      ReplaySSM (`REPLAY`) each moves instead the ring rows of every
      `STATE_TILES`-th head and group of that layer and request, and the
      first also those of dt.
    * The other programs, `NUM_CONV_BLOCKS` per layer and request: each
      moves `CONV_BLOCK` features of the 16-bit conv state of that layer and
      request, with one vector element per node.

    Constexpr: `N`, the nodes of a tree; `FIRST_ROW_COL`, the conv column of
    the row of node 0; `NULL_BLOCK`, the block id of padded and dummy
    requests; `STATE_TILES` and `COPY_BLOCK`, the programs that share a
    state copy and the 8-byte words each copies per iteration; `CONV_DIM`,
    the conv features of a layer; `CONV_BLOCK`, the features that a conv
    program moves; `NUM_CONV_BLOCKS`, the conv programs per layer and
    request; `REPLAY` and the sizes of the rings: `RING_LEN` rows, the
    `NUM_HEADS` and `HEAD_DIM` of x, the `NUM_GROUPS` and `STATE_SIZE` of B.
    """
    pid = tl.program_id(0)
    # Vector elements (lanes) of the conv branch, one per node: a Triton
    # vector has a power-of-two length, and the lanes from N on are padding
    # that moves nothing.
    LANES: tl.constexpr = triton.next_power_of_2(N)
    # Triton merges the variables of the branches by name: no name below is
    # used in two of them.
    if REPLAY:
        if pid < num_state_programs:
            ring_tile = pid % STATE_TILES
            ring_rest = pid // STATE_TILES
            ring_req = ring_rest % num_reqs
            ring_layer = ring_rest // num_reqs
            # The rings and the trackers of the request are in its block.
            live = tl.load(
                tl.load(state_indices_addr_ptr + ring_layer).to(
                    tl.pointer_type(tl.int32)
                )
                + ring_req * tl.load(state_indices_stride_ptr + ring_layer)
            ).to(tl.int64)
            addrs = ring_addr_ptr + ring_layer * 4
            trackers = (
                tl.load(addrs + 3).to(tl.pointer_type(tl.int32))
                + live * stride_trackers_block
            )
            # The step appended its rows from ring start + committed rows on.
            base = (tl.load(trackers) + tl.load(trackers + 1)).to(tl.int64)
            ring_depth = tl.arange(0, LANES)
            ring_node = tl.load(
                accepted_path_ptr + ring_req * N + ring_depth,
                mask=ring_depth < N,
                other=0,
            )
            ring_node = tl.minimum(tl.maximum(ring_node, 0), N - 1)
            ring_moved = (
                (ring_depth < N)
                & (ring_depth >= 1)
                & (ring_depth <= tl.load(num_accepted_drafts_ptr + ring_req))
                & (ring_node != ring_depth)
                & (live != NULL_BLOCK)
            )
            src_row = (base + ring_node) % RING_LEN
            dst_row = (base + ring_depth) % RING_LEN
            # x and B as 16-bit words, dt as 32-bit words.
            x_block = (
                tl.load(addrs).to(tl.pointer_type(tl.uint16)) + live * stride_x_block
            )
            for head in range(ring_tile, NUM_HEADS, STATE_TILES):
                _move_ring_rows(
                    x_block + head * stride_x_head,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_x_row,
                    1,
                    WIDTH=HEAD_DIM,
                    WIDTH_BLOCK=triton.next_power_of_2(HEAD_DIM),
                )
            b_block = (
                tl.load(addrs + 1).to(tl.pointer_type(tl.uint16))
                + live * stride_b_block
            )
            for group in range(ring_tile, NUM_GROUPS, STATE_TILES):
                _move_ring_rows(
                    b_block + group * stride_b_group,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_b_row,
                    1,
                    WIDTH=STATE_SIZE,
                    WIDTH_BLOCK=triton.next_power_of_2(STATE_SIZE),
                )
            if ring_tile == 0:
                # The rows of all heads: a head is a column of the dt ring.
                _move_ring_rows(
                    tl.load(addrs + 2).to(tl.pointer_type(tl.uint32))
                    + live * stride_dt_block,
                    src_row,
                    dst_row,
                    ring_moved,
                    stride_dt_row,
                    stride_dt_head,
                    WIDTH=NUM_HEADS,
                    WIDTH_BLOCK=triton.next_power_of_2(NUM_HEADS),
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
        ssm_num_accepted_drafts = tl.load(num_accepted_drafts_ptr + ssm_req)
        for depth in tl.static_range(1, N):
            # Entries behind `num_accepted_drafts` are stale: clamped, they
            # stay in range.
            ssm_node = tl.load(accepted_path_ptr + ssm_req * N + depth)
            ssm_node = tl.minimum(tl.maximum(ssm_node, 0), N - 1)
            col = tl.load(state_col_ptr + ssm_req * N + ssm_node)
            col = tl.minimum(tl.maximum(col, 0), N - 1)
            src = tl.load(slots + col).to(tl.int64)
            dst = tl.load(slots + depth).to(tl.int64)
            # The null block (padded and dummy requests) is never touched.
            if (
                (depth <= ssm_num_accepted_drafts)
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
        # The conv state of a request (its conv line) is the block of its
        # first state slot.
        line = tl.load(
            tl.load(state_indices_addr_ptr + conv_layer).to(tl.pointer_type(tl.int32))
            + conv_req * tl.load(state_indices_stride_ptr + conv_layer)
        ).to(tl.int64)
        # Element-wise copies of the raw bits.
        conv_cache = tl.load(conv_addr_ptr + conv_layer).to(tl.pointer_type(tl.uint16))
        k = tl.arange(0, LANES)
        is_node = k < N
        conv_node = tl.load(accepted_path_ptr + conv_req * N + k, mask=is_node, other=0)
        conv_node = tl.minimum(tl.maximum(conv_node, 0), N - 1)
        moved = (
            is_node
            & (k >= 1)
            & (k <= tl.load(num_accepted_drafts_ptr + conv_req))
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
    accepted_path_ptr,  # [num_reqs, N] int32, in: accepted node by depth
    num_accepted_drafts_ptr,  # [num_reqs] int32, in: accepted draft nodes
    cache_addr_ptr,  # [layers] int64, in: address of each layer's cache
    # [layers] int64, in: per layer, the address of the step's slot mapping
    # (int64 [num_reqs * N], the cache slot of every row).
    slot_mapping_addr_ptr,
    stride_page,  # byte strides of a cache
    stride_head,
    stride_token,
    N: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    PAGE_TOKENS: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    """Moves the key/value rows of the accepted path to where a chain step
    leaves them, in the paged key/value cache of every attention layer, in
    place.

    A tree step stored the key/value row of node `j` in the cache slot of
    row `j`. For `k = 1 .. num_accepted_drafts` the row of node
    `accepted_path[k]` is copied, as bytes, to the cache slot of row `k`;
    every row is loaded before any is stored. The caches are read and
    written through the addresses in `cache_addr`; the tables are only read.

    Grid `(layers, num_reqs * NUM_HEADS)`: one program per layer, request
    and key/value head. It has one vector element per depth `k` and moves
    the `ROW_BYTES` bytes of each row.

    Constexpr: `N`, the nodes of a tree; `NUM_HEADS` and `PAGE_TOKENS`, the
    key/value heads and the tokens per page of a cache; `ROW_BYTES`, the
    bytes that one head holds of one token; `ROW_BLOCK`, the power of two
    from `ROW_BYTES` up, the length of the byte vector.
    """
    # A Triton vector has a power-of-two length: the vector elements (lanes)
    # from N on are padding that moves nothing.
    LANES: tl.constexpr = triton.next_power_of_2(N)
    layer = tl.program_id(0)
    req = tl.program_id(1) // NUM_HEADS
    head = tl.program_id(1) % NUM_HEADS
    cache = tl.load(cache_addr_ptr + layer).to(tl.pointer_type(tl.uint8))
    slots = (
        tl.load(slot_mapping_addr_ptr + layer).to(tl.pointer_type(tl.int64)) + req * N
    )
    k = tl.arange(0, LANES)
    is_node = k < N
    node = tl.load(accepted_path_ptr + req * N + k, mask=is_node, other=0)
    # Entries behind `num_accepted_drafts` are stale: clamped, they stay in
    # range.
    node = tl.minimum(tl.maximum(node, 0), N - 1)
    src = tl.load(slots + node)
    dst = tl.load(slots + k, mask=is_node, other=-1)
    # A negative slot pads the rows of dummy batches and is never touched.
    moved = (
        is_node
        & (k >= 1)
        & (k <= tl.load(num_accepted_drafts_ptr + req))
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
    `[c_1, .., c_{H-1}, x_0, .., x_{N-1}]`, for the tree's `N` nodes and conv
    history `H`. For `k = 1 .. num_accepted_drafts`:

    * `slot[k] <- slot[state_col[accepted_path[k]]]`, `k` ascending: a slot can
      be the source of one depth and the destination of a later one, and
      `state_col[i]` being at least the depth of node `i` makes that order
      safe;
    * conv column `H - 1 + accepted_path[k]` to column `H - 1 + k`, all loads
      before the stores: `accepted_path[k] >= k`, so a source is never an
      earlier destination.

    With FlashInfer ReplaySSM the step stored no state: it appended the rows
    of the nodes to the ring of the request's block from row `r = ring_start +
    committed` on (mod the ring length), so the ring rows `r +
    accepted_path[k]` of x, B and dt go to `r + k` instead, all loads before
    the stores. The ring trackers, which the model state advances after the
    commit, then see the rows of a chain step of the path.
    """

    def __init__(self, tree: TreeState) -> None:
        """Commit for the trees of `tree`; `bind_kv_caches` gives it the caches."""
        self.tree = tree
        self._num_reqs = tree.accepted_path.shape[0]

    def bind_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
        layer_names: Sequence[str],
        kv_caches: Sequence[tuple[torch.Tensor, ...]],
        replay: bool = False,
    ) -> None:
        """Take the caches (conv state, SSM state) of the Mamba2 tree layers;
        to be called after every allocation of the caches. With FlashInfer
        ReplaySSM (`replay`) the caches go on with the x, B and dt rings and
        the ring trackers."""
        tree = self.tree
        if tree.conv_history < 1:
            raise ValueError(
                "tree verification requires a conv history of at least 1 row for "
                "Mamba2 layers, a causal conv of 2 or more taps: the conv line "
                "keeps conv history - 1 columns before the rows of the nodes, got "
                f"a conv history of {tree.conv_history}"
            )
        # The conv states as (blocks, dim, columns), in either layout.
        conv_states = [
            caches[0] if is_conv_state_dim_first() else caches[0].transpose(-1, -2)
            for caches in kv_caches
        ]
        ssm_states = [caches[1] for caches in kv_caches]
        conv_state, ssm_state = conv_states[0], ssm_states[0]
        # The columns of the conv line of a tree step.
        num_columns = tree.conv_history - 1 + tree.num_nodes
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
                "tree verification requires the Mamba2 layers to share one cache "
                f"layout, with at least {num_columns} 16-bit conv state columns "
                f"and contiguous SSM states, got {sorted(shapes, key=str)}"
            )
        self._conv_dim = conv_state.shape[1]
        self._conv_strides = conv_state.stride()
        self._ssm_block_bytes = ssm_block_bytes
        self._state_bytes = ssm_state[0].numel() * ssm_state.element_size()
        self._conv_addr = address_table(conv_states)
        self._ssm_addr = address_table(ssm_states)
        self._bind_rings(kv_caches, replay)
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
        self, kv_caches: Sequence[tuple[torch.Tensor, ...]], replay: bool
    ) -> None:
        """Take the ReplaySSM rings and trackers of the layers, if `replay`."""
        self._replay = replay
        if not replay:
            # Never read: the state slots are moved instead.
            self._ring_addr = self._ssm_addr
            self._ring_strides = [0] * 10
            self._ring_sizes = dict.fromkeys(
                ("RING_LEN", "NUM_HEADS", "HEAD_DIM", "NUM_GROUPS", "STATE_SIZE"), 1
            )
            return
        rings = [caches[2:6] for caches in kv_caches]
        x_ring, b_ring, dt_ring, trackers = rings[0]
        supported = (
            all(
                _same_layout(t, first)
                for layer_rings in rings
                for t, first in zip(layer_rings, rings[0])
            )
            and x_ring.element_size() == b_ring.element_size() == 2
            and dt_ring.element_size() == 4
            and x_ring.shape[2] == b_ring.shape[2] == dt_ring.shape[2]
            and trackers.dtype == torch.int32
            and trackers.shape[1:] == (2,)
        )
        if not supported:
            shapes = {(t.dtype, tuple(t.shape[1:])) for r in rings for t in r}
            raise ValueError(
                "tree verification requires with ReplaySSM 16-bit x and B rings, "
                "an fp32 dt ring of one length and int32 ring trackers in one "
                f"layout in all Mamba2 layers, got {sorted(shapes, key=str)}"
            )
        self._ring_addr = address_table([t for r in rings for t in r])
        self._ring_strides = [
            *x_ring.stride()[:3],
            *b_ring.stride()[:3],
            *dt_ring.stride()[:3],
            trackers.stride(0),
        ]
        self._ring_sizes = {
            "RING_LEN": x_ring.shape[2],
            "NUM_HEADS": x_ring.shape[1],
            "HEAD_DIM": x_ring.shape[3],
            "NUM_GROUPS": b_ring.shape[1],
            "STATE_SIZE": b_ring.shape[3],
        }

    def commit(
        self, attn_metadata: dict[str, Any], slot_mappings: torch.Tensor
    ) -> None:
        """Move the accepted path of the verified step: its state indices are
        in `attn_metadata`; `slot_mappings` is not read."""
        tree = self.tree
        state_indices_addr, state_indices_stride = self._state_indices.locate(
            [
                attn_metadata[layer_name].state_indices_tensor_d
                for layer_name in self._state_indices.layer_names
            ]
        )
        stride_conv_block, stride_conv_dim, stride_conv_col = self._conv_strides
        _mamba_commit_kernel[self._grid](
            tree.accepted_path,
            tree.num_accepted_drafts,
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
            FIRST_ROW_COL=tree.conv_history - 1,
            NULL_BLOCK=NULL_BLOCK_ID,
            STATE_TILES=_STATE_TILES,
            COPY_BLOCK=_STATE_COPY_BLOCK,
            CONV_DIM=self._conv_dim,
            CONV_BLOCK=_CONV_BLOCK,
            NUM_CONV_BLOCKS=self._num_conv_blocks,
            REPLAY=self._replay,
            **self._ring_sizes,
            num_warps=4,
        )


class KeyValueCommit:
    """Commit of the accepted path into the paged key/value caches, in one
    launch: the rows of `accepted_path[k]`, which the step stored at position
    `P + accepted_path[k]`, go to `P + k` for `k = 1 .. num_accepted_drafts`.

    The rows are moved as bytes, which is exact for a target that applies no
    positional encoding to its keys and values.
    """

    def __init__(self, tree: TreeState) -> None:
        """Commit for the trees of `tree`; `bind_kv_caches` gives it the caches."""
        self.tree = tree
        self._num_reqs = tree.accepted_path.shape[0]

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
                "tree verification requires attention KV caches of one layout "
                f"[pages, heads, tokens, row], got {sorted(shapes, key=str)}"
            )
        if cache.stride(3) != 1:
            raise ValueError(
                "tree verification requires attention KV caches with contiguous rows, "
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

    def commit(
        self, attn_metadata: dict[str, Any], slot_mappings: torch.Tensor
    ) -> None:
        """Move the accepted path of the verified step: its cache slots are in
        `slot_mappings`, `[num_kv_cache_groups, num_tokens]` with the row of
        cache group `g` at index `g`; `attn_metadata` is not read."""
        tree = self.tree
        slot_mapping_addr, _ = self._slot_mapping.locate(
            [slot_mappings[group_id] for group_id in self._slot_mapping.group_ids]
        )
        stride_page, stride_head, stride_token = self._byte_strides
        _key_value_commit_kernel[self._grid](
            tree.accepted_path,
            tree.num_accepted_drafts,
            self._cache_addr,
            slot_mapping_addr,
            stride_page,
            stride_head,
            stride_token,
            N=tree.num_nodes,
            NUM_HEADS=self._num_heads,
            PAGE_TOKENS=self._page_tokens,
            ROW_BYTES=self._row_bytes,
            ROW_BLOCK=triton.next_power_of_2(self._row_bytes),
            num_warps=1,
        )
