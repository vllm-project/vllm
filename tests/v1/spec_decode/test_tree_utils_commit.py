# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree commit: the accepted path of a tree step, moved in the stock caches.

The commit moves bytes: the caches hold random bit patterns, no kernel of the
target runs, and after a commit every cache is compared with its expected
content as a whole, bit for bit.
"""

from collections.abc import Sequence
from math import prod
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.spec_decode.tree_utils.commit as tree_commit
from tests.models.nemotron_h.utils import (
    HF_CONFIG,
    OTHER_SIZE_TREES,
    prepared_tree,
    random_tree,
    requires_cuda,
    root_path,
)
from vllm.config import CacheConfig
from vllm.config.mamba import MambaBackendEnum
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.utils.torch_utils import get_kv_cache_torch_dtype
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    compute_layer_kv_cache_shape_bytes,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState

pytestmark = requires_cuda

DEVICE = "cuda"
# The test's own choice: two requests per step, so that every launch also
# shows that a request is moved in its own slots only.
NUM_REQS = 2
# The caches have the shapes that vLLM gives them for Nemotron-H, taken from
# the defaults of its config (`HF_CONFIG`).

# Mamba2, in bfloat16. The conv kernel of the model gives the conv history of
# the tree state; a conv line holds the history columns that stay, one less,
# then one column per verify row.
CONV_HISTORY = HF_CONFIG.conv_kernel - 1
FIRST_ROW_COLUMN = CONV_HISTORY - 1

# Key/value, as FlashInfer sees it: pages of vLLM's default block size, the
# fp8 key and value of a token in one row.
PAGE_TOKENS = CacheConfig.DEFAULT_BLOCK_SIZE
# The test's own choice: a block of the cache manager holds 4 pages, and the
# pool 6 blocks, the null block and those of the requests.
PAGES_PER_BLOCK = 4
BLOCK_TOKENS = PAGES_PER_BLOCK * PAGE_TOKENS
NUM_KV_BLOCKS = 6
# Committed context of the two requests: the rows of the first request lie
# across two of its blocks, those of the second, from 6 rows on, across two
# pages of a block.
CONTEXT_LENS = (BLOCK_TOKENS - 3, PAGE_TOKENS - 5)


def cache_config(*groups: list[str]) -> SimpleNamespace:
    """A cache configuration with these layer names per cache group."""
    return SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=names) for names in groups]
    )


# Layers 0 and 2 share a cache group; layer 1 is in a second group, which
# holds the requests in other blocks.
MAMBA_LAYERS = ["mamba.0", "mamba.1", "mamba.2"]
MAMBA_CONFIG = cache_config(MAMBA_LAYERS[::2], MAMBA_LAYERS[1::2])
# The attention layers are in the cache groups behind one of other layers, as
# in a hybrid model: their groups are not the first rows of the slot mappings.
ATTENTION_LAYERS = ["attention.0", "attention.1", "attention.2"]
ATTENTION_GROUPS = [1, 2, 1]
ATTENTION_CONFIG = cache_config(
    MAMBA_LAYERS, ATTENTION_LAYERS[::2], ATTENTION_LAYERS[1::2]
)
# The Mamba2 commit reads no slot mappings.
NO_SLOT_MAPPINGS = torch.empty(0, dtype=torch.int64)

# Draft trees as the parent of every node; node 0 is the root. The trees
# with a name have 8 nodes. On the path 0-2-3-4-5-6-7 of this one the state
# of depth k is in slot k + 1: every slot from 2 to 6 is the source of one
# depth and the destination of the next, and so is every conv column and
# key/value row.
SHIFTED_CHAIN = [-1, 0, 0, 2, 3, 4, 5, 6]
SHIFTED_PATH = [0, 2, 3, 4, 5, 6, 7]
TREES = [
    # Nothing to move: every node is where a chain row of its depth is. The
    # only tree with a path of all 7 drafts.
    pytest.param([-1, 0, 1, 2, 3, 4, 5, 6], id="chain"),
    # Seven paths of one draft, six of them to a node that is not a first child.
    pytest.param([-1, 0, 0, 0, 0, 0, 0, 0], id="star"),
    pytest.param(SHIFTED_CHAIN, id="shifted_chain"),
    # Accepted nodes on and off the path of first children from the root, and
    # paths that skip nodes.
    pytest.param([-1, 0, 0, 2, 2, 4, 5, 0], id="non_adjacent_child"),
    pytest.param([-1, 0, 0, 1, 2, 3, 4, 5], id="interleaved_chains"),
    *(
        pytest.param(random_tree(seed, len(SHIFTED_CHAIN)), id=f"random_{seed}")
        for seed in range(2)
    ),
    # The commits take the number of nodes from the tree state: trees of 5
    # and of 12 nodes.
    *(pytest.param(tree, id=name) for name, tree in OTHER_SIZE_TREES.items()),
]


def accept(tree: TreeState, paths: list[list[int]]) -> None:
    """What the model state writes when request `b` accepts `paths[b]`."""
    for req, path in enumerate(paths):
        tree.accepted_path[req, : len(path)] = torch.tensor(path, dtype=torch.int32)
        tree.num_accepted_drafts[req] = len(path) - 1


def snapshot(caches) -> list:
    return [tuple(cache.clone() for cache in layer_caches) for layer_caches in caches]


def restore(caches, saved) -> None:
    for layer_caches, layer_saved in zip(caches, saved):
        for cache, saved_cache in zip(layer_caches, layer_saved):
            cache.copy_(saved_cache)


def bound_mamba_commit(tree: TreeState, caches) -> MambaCommit:
    """The commit of `caches`, bound as in a server: memory profiling
    allocates and binds a first set of caches, which the commit must drop."""
    commit = MambaCommit(tree)
    for kv_caches in (snapshot(caches), caches):
        commit.bind_kv_caches(MAMBA_CONFIG, MAMBA_LAYERS, kv_caches)
    return commit


def bound_key_value_commit(tree: TreeState, caches) -> KeyValueCommit:
    """As `bound_mamba_commit`, for the key/value caches."""
    commit = KeyValueCommit(tree)
    for kv_caches in (snapshot(caches), caches):
        commit.bind_kv_caches(
            ATTENTION_CONFIG, ATTENTION_LAYERS, [cache for (cache,) in kv_caches]
        )
    return commit


def mamba_step(num_nodes: int, dim_first: bool = False):
    """The Mamba2 caches of the layers and the metadata of a step of the two
    requests with `num_nodes` rows each: per layer the conv state and the SSM
    state, and per cache group the state slots of the requests."""
    # The shapes of the two states, from vLLM's shape function with the
    # arguments the model gives it: the draft tokens are the nodes but the root.
    conv_shape, ssm_shape = MambaStateShapeCalculator.mamba2_state_shape(
        intermediate_size=HF_CONFIG.mamba_num_heads * HF_CONFIG.mamba_head_dim,
        tp_world_size=1,
        n_groups=HF_CONFIG.n_groups,
        num_heads=HF_CONFIG.mamba_num_heads,
        head_dim=HF_CONFIG.mamba_head_dim,
        state_size=HF_CONFIG.ssm_state_size,
        conv_kernel=HF_CONFIG.conv_kernel,
        num_spec=num_nodes - 1,
    )
    # The shape function gives the conv state in the layout of the
    # environment, which need not be the one of this step.
    if dim_first != is_conv_state_dim_first():
        conv_shape = conv_shape[::-1]
    # The test's own choice: the null block, a state slot per row of each
    # request and a block that no request holds.
    num_blocks = 1 + NUM_REQS * num_nodes + 1
    torch.manual_seed(0)
    caches = [
        tuple(
            torch.randint(
                -(2**15),
                2**15,
                (num_blocks, *shape),
                dtype=torch.int16,
                device=DEVICE,
            ).view(torch.bfloat16)
            for shape in (conv_shape, ssm_shape)
        )
        for _ in MAMBA_LAYERS
    ]
    slots = torch.arange(
        1, 1 + NUM_REQS * num_nodes, dtype=torch.int32, device=DEVICE
    ).view(NUM_REQS, num_nodes)
    # The slots of the second group in a buffer with more columns, as a
    # metadata builder may keep them: the slots of a request are not followed
    # by those of the next.
    wide_slots = torch.zeros_like(slots).repeat(1, 2)
    wide_slots[:, :num_nodes] = slots.flip(0, 1)
    group_slots = [slots, wide_slots[:, :num_nodes]]
    attn_metadata = {
        name: SimpleNamespace(state_indices_tensor_d=group_slots[i % 2])
        for i, name in enumerate(MAMBA_LAYERS)
    }
    return caches, attn_metadata


def conv_columns(conv_state: torch.Tensor, line: int, dim_first: bool) -> torch.Tensor:
    """The conv line of a request as `[columns, dim]`, in either layout."""
    return conv_state[line].t() if dim_first else conv_state[line]


def expected_mamba_caches(
    after_step, attn_metadata, state_col, paths, dim_first: bool = False
):
    """The caches after the commit of `paths`, from the definition: per layer
    and request the state of `path[k]`, which the step left in the slot of
    column `state_col[path[k]]`, in the slot of column `k`, and its raw conv
    row, which the step left in column `FIRST_ROW_COLUMN + path[k]`, in
    column `FIRST_ROW_COLUMN + k`.
    Nothing is read from the null block or written to it."""
    expected = snapshot(after_step)
    for name, step_caches, caches in zip(MAMBA_LAYERS, after_step, expected):
        slots = attn_metadata[name].state_indices_tensor_d.tolist()
        for req, path in enumerate(paths):
            step_line = conv_columns(step_caches[0], slots[req][0], dim_first)
            line = conv_columns(caches[0], slots[req][0], dim_first)
            for k, node in enumerate(path):
                if slots[req][0] != NULL_BLOCK_ID:
                    line[FIRST_ROW_COLUMN + k] = step_line[FIRST_ROW_COLUMN + node]
                src, dst = slots[req][state_col[req][node]], slots[req][k]
                if NULL_BLOCK_ID not in (src, dst):
                    caches[1][dst] = step_caches[1][src]
    return expected


def key_value_step(num_nodes: int):
    """The key/value caches of the layers after the write of a step of the
    two requests, and the slot mappings of the step, a row per cache group:
    the cache slots of the `num_nodes` rows of each request, which continue
    its context."""
    # The cache of an attention layer, `[pages, heads, tokens, row bytes]`,
    # from vLLM's shape function for the layer's cache spec.
    kv_cache_shape = compute_layer_kv_cache_shape_bytes(
        AttentionSpec(
            block_size=BLOCK_TOKENS,
            num_kv_heads=HF_CONFIG.num_key_value_heads,
            head_size=HF_CONFIG.head_dim,
            dtype=get_kv_cache_torch_dtype("fp8"),
        ),
        NUM_KV_BLOCKS,
        kernel_block_size=PAGE_TOKENS,
    )
    torch.manual_seed(0)
    caches = [
        (
            torch.randint(
                0,
                256,
                kv_cache_shape,
                dtype=torch.uint8,
                device=DEVICE,
            ),
        )
        for _ in ATTENTION_LAYERS
    ]
    # Per cache group, the blocks of each request.
    group_blocks = [[[1, 4], [2]], [[5, 2], [3]]]
    group_slots = []
    for blocks in group_blocks:
        slots = []
        for request_blocks, context_len in zip(blocks, CONTEXT_LENS):
            for position in range(context_len, context_len + num_nodes):
                block = request_blocks[position // BLOCK_TOKENS]
                slots.append(block * BLOCK_TOKENS + position % BLOCK_TOKENS)
        group_slots.append(torch.tensor(slots, device=DEVICE))
    # The group of the other layers has no cache slots: padding.
    slot_mappings = torch.stack([torch.full_like(group_slots[0], -1), *group_slots])
    return caches, slot_mappings


def expected_key_value_caches(after_step, slot_mappings, paths):
    """The caches after the commit of `paths`, from the definition: per layer
    and request the rows of `path[k]`, which the step wrote at the slot of
    row `path[k]`, at the slot of row `k`. A negative slot is padding."""
    expected = snapshot(after_step)
    for group, (step_cache,), (cache,) in zip(ATTENTION_GROUPS, after_step, expected):
        slots = slot_mappings[group].view(NUM_REQS, -1).tolist()
        for req, path in enumerate(paths):
            for k, node in enumerate(path):
                src, dst = slots[req][node], slots[req][k]
                if src >= 0 and dst >= 0:
                    cache[dst // PAGE_TOKENS, :, dst % PAGE_TOKENS] = step_cache[
                        src // PAGE_TOKENS, :, src % PAGE_TOKENS
                    ]
    return expected


def assert_committed(caches, expected) -> None:
    for layer_caches, layer_expected in zip(caches, expected):
        for cache, want in zip(layer_caches, layer_expected):
            assert torch.equal(cache.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.parametrize(
    ("parent", "dim_first"),
    [
        *(pytest.param(*tree.values, False, id=f"{tree.id}-SD") for tree in TREES),
        # The layout only changes the strides that the commit reads: one tree.
        pytest.param(SHIFTED_CHAIN, True, id="shifted_chain-DS"),
    ],
)
def test_mamba_commit_moves_every_root_path(monkeypatch, parent, dim_first):
    """The acceptance can stop at any node, at the root when no draft is
    accepted: the commit of every root path leaves the states and the conv
    columns of the path where a chain step leaves them, and nothing else
    changes. Both layouts of the conv state are served through its strides."""
    monkeypatch.setattr(tree_commit, "is_conv_state_dim_first", lambda: dim_first)
    num_nodes = len(parent)
    tree = prepared_tree([parent] * NUM_REQS, CONV_HISTORY)
    caches, attn_metadata = mamba_step(num_nodes, dim_first)
    mamba_commit = bound_mamba_commit(tree, caches)
    after_step = snapshot(caches)
    state_col = tree.state_col.tolist()

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        mamba_commit.commit(attn_metadata, NO_SLOT_MAPPINGS)

        assert_committed(
            caches,
            expected_mamba_caches(
                after_step, attn_metadata, state_col, paths, dim_first
            ),
        )


@pytest.mark.parametrize("parent", TREES)
def test_key_value_commit_moves_every_root_path(parent):
    """The commit of every root path leaves the keys and values of the path
    at `P .. P + num_accepted_drafts`, and nothing else changes: not the
    context before `P`, not the rejected rows behind
    `P + num_accepted_drafts`."""
    num_nodes = len(parent)
    tree = prepared_tree([parent] * NUM_REQS, CONV_HISTORY)
    caches, slot_mappings = key_value_step(num_nodes)
    key_value_commit = bound_key_value_commit(tree, caches)
    after_step = snapshot(caches)

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        key_value_commit.commit({}, slot_mappings)

        assert_committed(
            caches, expected_key_value_caches(after_step, slot_mappings, paths)
        )


def test_commit_moves_nothing_for_a_padded_request():
    """The null block is neither read nor written. Request 0 is padding (a
    dummy batch, a padded graph): the null block in every state slot, -1 in
    every cache slot and a stale path with moves, so its conv line, the null
    block's, must stay. Request 1 has the null block in state slot 3 only,
    on the shifted path the source of depth 2 and the destination of depth
    3: neither state is moved, the other depths are. With -1 in every cache
    slot a row would move onto itself, so the guard of the key/value commit
    is not shown here."""
    num_nodes = len(SHIFTED_CHAIN)
    tree = prepared_tree([SHIFTED_CHAIN] * NUM_REQS, CONV_HISTORY)
    paths = [SHIFTED_PATH, SHIFTED_PATH]
    accept(tree, paths)
    mamba_caches, mamba_metadata = mamba_step(num_nodes)
    for metadata in mamba_metadata.values():
        metadata.state_indices_tensor_d[0] = NULL_BLOCK_ID
        metadata.state_indices_tensor_d[1, 3] = NULL_BLOCK_ID
    kv_caches, kv_slot_mappings = key_value_step(num_nodes)
    kv_slot_mappings[:, :num_nodes] = -1
    mamba_commit = bound_mamba_commit(tree, mamba_caches)
    key_value_commit = bound_key_value_commit(tree, kv_caches)
    mamba_step_caches, kv_step_caches = snapshot(mamba_caches), snapshot(kv_caches)

    mamba_commit.commit(mamba_metadata, NO_SLOT_MAPPINGS)
    key_value_commit.commit({}, kv_slot_mappings)

    state_col = tree.state_col.tolist()
    assert_committed(
        mamba_caches,
        expected_mamba_caches(mamba_step_caches, mamba_metadata, state_col, paths),
    )
    assert_committed(
        kv_caches, expected_key_value_caches(kv_step_caches, kv_slot_mappings, paths)
    )


def test_mamba_commit_reads_the_state_slots_of_each_step():
    """The state slots of a step are in buffers of the metadata builders,
    which the commit finds again at every step: a second step whose slots
    are in other buffers and other blocks is committed in those."""
    tree = prepared_tree([SHIFTED_CHAIN] * NUM_REQS, CONV_HISTORY)
    # Only the first request has anything to move.
    paths = [SHIFTED_PATH, [0]]
    accept(tree, paths)
    caches, attn_metadata = mamba_step(len(SHIFTED_CHAIN))
    mamba_commit = bound_mamba_commit(tree, caches)
    mamba_commit.commit(attn_metadata, NO_SLOT_MAPPINGS)
    # The two requests trade their blocks.
    next_metadata = {
        name: SimpleNamespace(
            state_indices_tensor_d=metadata.state_indices_tensor_d.flip(0)
        )
        for name, metadata in attn_metadata.items()
    }
    step_caches = snapshot(caches)

    mamba_commit.commit(next_metadata, NO_SLOT_MAPPINGS)

    state_col = tree.state_col.tolist()
    assert_committed(
        caches, expected_mamba_caches(step_caches, next_metadata, state_col, paths)
    )


# ReplaySSM: the replay window of the rings (vLLM's default
# `replayssm_buffer_len`); a ring holds it and one row per verify row.
REPLAY_WINDOW = 16


def page_states(
    shapes: Sequence[tuple[int, ...]], dtypes: Sequence[torch.dtype], num_blocks: int
) -> tuple[torch.Tensor, ...]:
    """Random bit patterns in the states of Mamba cache pages, each state at
    the offset in the page where `MambaBase.bind_kv_cache` puts it."""
    sizes = [prod(shape) * dtype.itemsize for shape, dtype in zip(shapes, dtypes)]
    pages = torch.randint(
        0, 256, (num_blocks, -(-sum(sizes) // 16) * 16), dtype=torch.uint8
    ).to(DEVICE)
    states = []
    offset = 0
    for shape, dtype, size in zip(shapes, dtypes, sizes):
        states.append(pages[:, offset : offset + size].view(dtype).view(-1, *shape))
        offset += size
    return tuple(states)


def mamba_replay_step(num_nodes: int, padded: bool, ssm_dtype):
    """As `mamba_step`, with FlashInfer ReplaySSM: per layer the states of its
    cache pages (conv state, SSM state, optional scales, rings, ring trackers), and
    per cache group the one state slot of each request. The rows that the
    step appended to the ring of request 0 run across its end. With
    `padded`, request 0 is padding: the null block."""
    base_shapes = MambaStateShapeCalculator.mamba2_state_shape(
        intermediate_size=HF_CONFIG.mamba_num_heads * HF_CONFIG.mamba_head_dim,
        tp_world_size=1,
        n_groups=HF_CONFIG.n_groups,
        num_heads=HF_CONFIG.mamba_num_heads,
        head_dim=HF_CONFIG.mamba_head_dim,
        state_size=HF_CONFIG.ssm_state_size,
        conv_kernel=HF_CONFIG.conv_kernel,
        num_spec=num_nodes - 1,
        mamba_ssm_cache_dtype=ssm_dtype,
    )
    # The conv state as (blocks, columns, dim), the layout of the commit.
    if is_conv_state_dim_first():
        base_shapes = (base_shapes[0][::-1], *base_shapes[1:])
    shapes = MambaStateShapeCalculator.append_replayssm_ring(
        base_shapes,
        n_groups=HF_CONFIG.n_groups,
        tp_world_size=1,
        logical_window=REPLAY_WINDOW,
        backend=MambaBackendEnum.FLASHINFER,
        num_speculative_tokens=num_nodes - 1,
    )
    dtypes = MambaStateDtypeCalculator.append_replayssm_ring(
        MambaStateDtypeCalculator.mamba2_state_dtype(torch.bfloat16, "auto", ssm_dtype),
        torch.bfloat16,
    )
    ring_len = shapes[-4][1]
    torch.manual_seed(0)
    # The null block, a block per request and a block that no request holds.
    caches = [page_states(shapes, dtypes, 1 + NUM_REQS + 1) for _ in MAMBA_LAYERS]
    # The slot of each request, in each cache group.
    group_slots = [[1, 2], [3, 1]]
    if padded:
        for slots in group_slots:
            slots[0] = NULL_BLOCK_ID
    # (ring start, committed rows) of each request: the step's rows of request
    # 0 start 3 rows before the end of the ring.
    request_trackers = [(ring_len - 6, 3), (0, 4)]
    for i, layer_caches in enumerate(caches):
        for live, ring_trackers in zip(group_slots[i % 2], request_trackers):
            layer_caches[-1][live] = torch.tensor(
                ring_trackers, dtype=torch.int32, device=DEVICE
            )
    attn_metadata = {
        name: SimpleNamespace(
            state_indices_tensor_d=torch.tensor(
                group_slots[i % 2], dtype=torch.int32, device=DEVICE
            )[:, None]
        )
        for i, name in enumerate(MAMBA_LAYERS)
    }
    return caches, attn_metadata


def expected_replay_caches(after_step, attn_metadata, paths):
    """The caches after the commit of `paths` with ReplaySSM, from the
    definition: per layer and request the conv columns as without it, and the
    ring rows `r + path[k]` of x, B and dt at `r + k`, `r` being the row of
    the step's first node, behind the committed rows. The SSM states and the
    trackers stay."""
    expected = snapshot(after_step)
    for name, step_caches, caches in zip(MAMBA_LAYERS, after_step, expected):
        slots = attn_metadata[name].state_indices_tensor_d[:, 0].tolist()
        ring_len = step_caches[-4].shape[2]
        for live, path in zip(slots, paths):
            if live == NULL_BLOCK_ID:
                continue
            first_row = sum(step_caches[-1][live].tolist())
            step_line = conv_columns(step_caches[0], live, False)
            line = conv_columns(caches[0], live, False)
            for k, node in enumerate(path):
                line[FIRST_ROW_COLUMN + k] = step_line[FIRST_ROW_COLUMN + node]
                src = (first_row + node) % ring_len
                dst = (first_row + k) % ring_len
                for ring in (-4, -3, -2):
                    caches[ring][live][:, dst] = step_caches[ring][live][:, src]
    return expected


@pytest.mark.parametrize("padded", [False, True], ids=["live", "padded"])
@pytest.mark.parametrize("parent", TREES)
@pytest.mark.parametrize("ssm_dtype", ["bfloat16", "int8"])
def test_mamba_commit_moves_every_root_path_in_the_replayssm_ring(
    monkeypatch, parent, padded, ssm_dtype
):
    """With ReplaySSM the commit of every root path leaves the ring rows of the
    path where a chain step appends them, across the end of the ring, and the
    conv columns as without it; the SSM states, the trackers and the other
    ring rows stay. A padded request moves nothing."""
    monkeypatch.setattr(tree_commit, "is_conv_state_dim_first", lambda: False)
    num_nodes = len(parent)
    tree = prepared_tree([parent] * NUM_REQS, CONV_HISTORY)
    caches, attn_metadata = mamba_replay_step(num_nodes, padded, ssm_dtype)
    commit = MambaCommit(tree)
    # As in a server: a first set of caches, which the commit must drop.
    for kv_caches in (snapshot(caches), caches):
        commit.bind_kv_caches(MAMBA_CONFIG, MAMBA_LAYERS, kv_caches, replay=True)
    after_step = snapshot(caches)

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        commit.commit(attn_metadata, NO_SLOT_MAPPINGS)

        assert_committed(
            caches, expected_replay_caches(after_step, attn_metadata, paths)
        )
