# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash commit: the accepted path of a tree step, moved in the stock caches.

The commit moves bytes: the caches hold random bit patterns, no kernel of the
target runs, and after a commit every cache is compared with its expected
content as a whole, bit for bit.
"""

from types import SimpleNamespace

import pytest
import torch

import vllm.v1.worker.gpu.spec_decode.treeflash.commit as treeflash_commit
from tests.models.nemotron_h.utils import (
    N_NODES,
    SIX_CARRIES,
    random_tree,
    requires_cuda,
    root_path,
    staged_tree,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.gpu.spec_decode.treeflash.commit import (
    KeyValueCommit,
    MambaCommit,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import CONV_HISTORY, TreeState

pytestmark = requires_cuda

DEVICE = "cuda"
# Two requests per step, so that every launch also shows that a request is
# moved in its own slots only. The cache sizes below are Nemotron-H's.
NUM_REQS = 2

# Mamba2, in bfloat16 or float32: states of 2 or 4 MiB and conv lines of two
# history columns and one column per verify row.
NUM_HEADS, HEAD_DIM, STATE_SIZE = 128, 64, 128
CONV_DIM = 10240
FIRST_ROW_COLUMN = CONV_HISTORY - 1
CONV_COLUMNS = FIRST_ROW_COLUMN + N_NODES

# Key/value, as FlashInfer sees it: pages of 64 tokens, 2 heads, the fp8 key
# and value of a token in one row of 256 bytes. A block of the cache manager
# holds 281 pages.
NUM_KV_HEADS, PAGE_TOKENS, ROW_BYTES = 2, 64, 256
PAGES_PER_BLOCK = 281
BLOCK_TOKENS = PAGES_PER_BLOCK * PAGE_TOKENS
NUM_KV_BLOCKS = 6
# Committed context of the two requests: the 8 rows of the first request lie
# across two of its blocks, those of the second across two pages of a block.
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
ATTENTION_LAYERS = ["attention.0", "attention.1", "attention.2"]
ATTENTION_CONFIG = cache_config(ATTENTION_LAYERS[::2], ATTENTION_LAYERS[1::2])

# Draft trees as the parent of every node; node 0 is the root. On the path
# 0-2-3-4-5-6-7 of this one the state of depth k is in slot k + 1: every
# slot from 2 to 6 is the source of one depth and the destination of the
# next, and so is every conv column and key/value row.
SHIFTED_CHAIN = [-1, 0, 0, 2, 3, 4, 5, 6]
SHIFTED_PATH = [0, 2, 3, 4, 5, 6, 7]
TREES = [
    # Nothing to move: every node is where a chain row of its depth is. The
    # only tree with a path of all 7 drafts.
    pytest.param([-1, 0, 1, 2, 3, 4, 5, 6], id="chain"),
    # Seven paths of one draft, six of them off the spine.
    pytest.param([-1, 0, 0, 0, 0, 0, 0, 0], id="star"),
    pytest.param(SHIFTED_CHAIN, id="shifted_chain"),
    # Accepted nodes on and off the spine, and paths that skip nodes.
    pytest.param([-1, 0, 0, 2, 2, 4, 5, 0], id="late_child"),
    pytest.param([-1, 0, 0, 1, 2, 3, 4, 5], id="interleaved_chains"),
    *(pytest.param(random_tree(seed), id=f"random_{seed}") for seed in range(2)),
    # 12 nodes.
    pytest.param(list(SIX_CARRIES), id="six_carries"),
    pytest.param(list(random_tree(0, 12)), id="random12"),
]


def accept(tree: TreeState, paths: list[list[int]]) -> None:
    """What the acceptor writes when request `b` accepts `paths[b]`."""
    for req, path in enumerate(paths):
        tree.path[req, : len(path)] = torch.tensor(path, dtype=torch.int32)
        tree.count[req] = len(path) - 1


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


def mamba_step(
    dim_first: bool = False,
    num_nodes: int = N_NODES,
    ssm_dtype: torch.dtype = torch.bfloat16,
):
    """The Mamba2 caches of the layers and the metadata of a step of the two
    requests: per layer the conv state and the SSM state, and per cache group
    the state slots of the requests."""
    columns = FIRST_ROW_COLUMN + num_nodes
    conv_shape = (CONV_DIM, columns) if dim_first else (columns, CONV_DIM)
    # SSM states as 16-bit words.
    ssm_shape = (NUM_HEADS, HEAD_DIM, STATE_SIZE * ssm_dtype.itemsize // 2)
    # The null block, the state slots of the requests and a block that no
    # request holds.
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
            ).view(dtype)
            for shape, dtype in ((conv_shape, torch.bfloat16), (ssm_shape, ssm_dtype))
        )
        for _ in MAMBA_LAYERS
    ]
    slots = torch.arange(
        1, 1 + NUM_REQS * num_nodes, dtype=torch.int32, device=DEVICE
    ).view(NUM_REQS, num_nodes)
    # The slots of the second group in a buffer with more columns, as a
    # metadata builder may keep them: its rows are not N elements apart.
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
    row, which the step left in column `2 + path[k]`, in column `2 + k`.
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


def key_value_step(num_nodes: int = N_NODES):
    """The key/value caches of the layers after the write of a step of the
    two requests, and the metadata of the step: per cache group the cache
    slots of the N rows of each request, which continue its context."""
    torch.manual_seed(0)
    caches = [
        (
            torch.randint(
                0,
                256,
                (NUM_KV_BLOCKS * PAGES_PER_BLOCK, NUM_KV_HEADS, PAGE_TOKENS, ROW_BYTES),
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
    attn_metadata = {
        name: SimpleNamespace(slot_mapping=group_slots[i % 2])
        for i, name in enumerate(ATTENTION_LAYERS)
    }
    return caches, attn_metadata


def expected_key_value_caches(after_step, attn_metadata, paths):
    """The caches after the commit of `paths`, from the definition: per layer
    and request the rows of `path[k]`, which the step wrote at the slot of
    row `path[k]`, at the slot of row `k`. A negative slot is padding."""
    expected = snapshot(after_step)
    for name, (step_cache,), (cache,) in zip(ATTENTION_LAYERS, after_step, expected):
        slots = attn_metadata[name].slot_mapping.view(NUM_REQS, -1).tolist()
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
    ("parent", "dim_first", "ssm_dtype"),
    [
        *(
            pytest.param(*tree.values, False, torch.bfloat16, id=f"{tree.id}-SD")
            for tree in TREES
        ),
        # The layout only changes the strides that the commit reads: one tree.
        pytest.param(SHIFTED_CHAIN, True, torch.bfloat16, id="shifted_chain-DS"),
        # So does an fp32 state, moved as bytes.
        pytest.param(list(SIX_CARRIES), False, torch.float32, id="six_carries-fp32"),
    ],
)
def test_mamba_commit_moves_every_root_path(monkeypatch, parent, dim_first, ssm_dtype):
    """The acceptance can stop at any node, at the root when no draft is
    accepted: the commit of every root path leaves the states and the conv
    columns of the path where a chain step leaves them, and nothing else
    changes. Both layouts of the conv state are served through its strides."""
    monkeypatch.setattr(treeflash_commit, "is_conv_state_dim_first", lambda: dim_first)
    num_nodes = len(parent)
    tree = staged_tree([parent] * NUM_REQS)
    caches, attn_metadata = mamba_step(dim_first, num_nodes, ssm_dtype)
    mamba_commit = bound_mamba_commit(tree, caches)
    after_step = snapshot(caches)
    state_col = tree.state_col.tolist()

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        mamba_commit.commit(attn_metadata)

        assert_committed(
            caches,
            expected_mamba_caches(
                after_step, attn_metadata, state_col, paths, dim_first
            ),
        )


@pytest.mark.parametrize("parent", TREES)
def test_key_value_commit_moves_every_root_path(parent):
    """The commit of every root path leaves the keys and values of the path
    at `P .. P + count`, and nothing else changes: not the context before
    `P`, not the rejected rows behind `P + count`."""
    num_nodes = len(parent)
    tree = staged_tree([parent] * NUM_REQS)
    caches, attn_metadata = key_value_step(num_nodes)
    key_value_commit = bound_key_value_commit(tree, caches)
    after_step = snapshot(caches)

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        key_value_commit.commit(attn_metadata)

        assert_committed(
            caches, expected_key_value_caches(after_step, attn_metadata, paths)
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
    tree = staged_tree([SHIFTED_CHAIN] * NUM_REQS)
    paths = [SHIFTED_PATH, SHIFTED_PATH]
    accept(tree, paths)
    mamba_caches, mamba_metadata = mamba_step()
    for metadata in mamba_metadata.values():
        metadata.state_indices_tensor_d[0] = NULL_BLOCK_ID
        metadata.state_indices_tensor_d[1, 3] = NULL_BLOCK_ID
    kv_caches, kv_metadata = key_value_step()
    for metadata in kv_metadata.values():
        metadata.slot_mapping[:N_NODES] = -1
    mamba_commit = bound_mamba_commit(tree, mamba_caches)
    key_value_commit = bound_key_value_commit(tree, kv_caches)
    mamba_step_caches, kv_step_caches = snapshot(mamba_caches), snapshot(kv_caches)

    mamba_commit.commit(mamba_metadata)
    key_value_commit.commit(kv_metadata)

    state_col = tree.state_col.tolist()
    assert_committed(
        mamba_caches,
        expected_mamba_caches(mamba_step_caches, mamba_metadata, state_col, paths),
    )
    assert_committed(
        kv_caches, expected_key_value_caches(kv_step_caches, kv_metadata, paths)
    )


def test_mamba_commit_reads_the_state_slots_of_each_step():
    """The state slots of a step are in buffers of the metadata builders,
    which the commit finds again at every step: a second step whose slots
    are in other buffers and other blocks is committed in those."""
    tree = staged_tree([SHIFTED_CHAIN] * NUM_REQS)
    # Only the first request has anything to move.
    paths = [SHIFTED_PATH, [0]]
    accept(tree, paths)
    caches, attn_metadata = mamba_step()
    mamba_commit = bound_mamba_commit(tree, caches)
    mamba_commit.commit(attn_metadata)
    # The two requests trade their blocks.
    next_metadata = {
        name: SimpleNamespace(
            state_indices_tensor_d=metadata.state_indices_tensor_d.flip(0)
        )
        for name, metadata in attn_metadata.items()
    }
    step_caches = snapshot(caches)

    mamba_commit.commit(next_metadata)

    state_col = tree.state_col.tolist()
    assert_committed(
        caches, expected_mamba_caches(step_caches, next_metadata, state_col, paths)
    )


def test_bind_refuses_caches_that_one_launch_cannot_address():
    """A commit kernel takes the strides of one cache for all layers."""
    tree = TreeState(1, torch.device("cpu"), N_NODES)
    names = ["layer.0", "layer.1"]
    config = cache_config(names)
    conv_state = torch.zeros(2, CONV_COLUMNS, 16, dtype=torch.bfloat16)
    ssm_states = [torch.zeros(2, 4, 4, size, dtype=torch.bfloat16) for size in (8, 16)]
    kv_caches = [torch.zeros(2, heads, 4, 8, dtype=torch.uint8) for heads in (2, 4)]

    with pytest.raises(ValueError, match="one cache layout"):
        MambaCommit(tree).bind_kv_caches(
            config, names, [(conv_state, ssm_state) for ssm_state in ssm_states]
        )
    with pytest.raises(ValueError, match="one layout"):
        KeyValueCommit(tree).bind_kv_caches(config, names, kv_caches)


# ReplaySSM: FlashInfer's replay window, then a ring row per verify row, and
# Nemotron-H's 8 groups of B.
REPLAY_WINDOW = 16
NUM_GROUPS = 8


def random_bits(*shape: int, dtype: torch.dtype) -> torch.Tensor:
    """A tensor of random bit patterns."""
    size = dtype.itemsize
    raw = torch.randint(0, 256, (*shape[:-1], shape[-1] * size), dtype=torch.uint8)
    return raw.to(DEVICE).view(dtype)


def mamba_replay_step(num_nodes: int, padded: bool):
    """As `mamba_step`, with FlashInfer ReplaySSM: per layer the conv state,
    the SSM state, the x, B and dt rings, and the ring trackers of its cache
    group, in the slot stride as in a Mamba cache page; per cache group the
    live slot and the second slot of each request.
    The rows that the step appended to the ring of request 0 run across its
    end. With `padded`, request 0 is padding: the null block in both slots."""
    ring_len = REPLAY_WINDOW + num_nodes
    num_blocks = 1 + 2 * NUM_REQS + 1
    torch.manual_seed(0)
    caches = [
        (
            random_bits(
                num_blocks, FIRST_ROW_COLUMN + num_nodes, CONV_DIM, dtype=torch.bfloat16
            ),
            random_bits(
                num_blocks, NUM_HEADS, HEAD_DIM, STATE_SIZE, dtype=torch.bfloat16
            ),
            random_bits(
                num_blocks, NUM_HEADS, ring_len, HEAD_DIM, dtype=torch.bfloat16
            ),
            random_bits(
                num_blocks, NUM_GROUPS, ring_len, STATE_SIZE, dtype=torch.bfloat16
            ),
            random_bits(num_blocks, NUM_HEADS, ring_len, dtype=torch.float32),
        )
        for _ in MAMBA_LAYERS
    ]
    # The live and second slot of each request, in each cache group.
    group_slots = [[[1, 2], [3, 4]], [[4, 3], [2, 1]]]
    if padded:
        for slots in group_slots:
            slots[0] = [NULL_BLOCK_ID, NULL_BLOCK_ID]
    # (ring start, committed rows) of each request: the step's rows of request
    # 0 start 5 rows before the end of the ring.
    request_trackers = [(ring_len - 9, 4), (0, 3)]
    trackers = []
    for slots in group_slots:
        pairs = torch.zeros(num_blocks, 2, dtype=torch.int32, device=DEVICE)
        for (live, _), (ring_start, count) in zip(slots, request_trackers):
            pairs[live] = torch.tensor([ring_start, count], dtype=torch.int32)
        trackers.append((pairs[:, 0], pairs[:, 1]))
    attn_metadata = {
        name: SimpleNamespace(
            state_indices_tensor_d=torch.tensor(
                group_slots[i % 2], dtype=torch.int32, device=DEVICE
            )
        )
        for i, name in enumerate(MAMBA_LAYERS)
    }
    layer_trackers = [trackers[i % 2] for i in range(len(MAMBA_LAYERS))]
    return caches, layer_trackers, attn_metadata


def expected_replay_caches(after_step, trackers, attn_metadata, paths):
    """The caches after the commit of `paths` with ReplaySSM, from the
    definition: per layer and request the conv columns as without it, and the
    ring rows `r + path[k]` of x, B and dt at `r + k`, `r` being the row of
    the step's first node. The SSM states stay."""
    expected = snapshot(after_step)
    for name, step_caches, caches, (start, committed) in zip(
        MAMBA_LAYERS, after_step, expected, trackers
    ):
        slots = attn_metadata[name].state_indices_tensor_d.tolist()
        ring_len = step_caches[2].shape[2]
        for req, path in enumerate(paths):
            live = slots[req][0]
            if live == NULL_BLOCK_ID:
                continue
            first_row = int(start[live]) + int(committed[live])
            step_line = conv_columns(step_caches[0], live, False)
            line = conv_columns(caches[0], live, False)
            for k, node in enumerate(path):
                line[FIRST_ROW_COLUMN + k] = step_line[FIRST_ROW_COLUMN + node]
                src = (first_row + node) % ring_len
                dst = (first_row + k) % ring_len
                for ring in (2, 3, 4):
                    caches[ring][live][:, dst] = step_caches[ring][live][:, src]
    return expected


@pytest.mark.parametrize("padded", [False, True], ids=["", "padded"])
@pytest.mark.parametrize("parent", TREES)
def test_mamba_commit_moves_every_root_path_in_the_replayssm_ring(
    monkeypatch, parent, padded
):
    """With ReplaySSM the commit of every root path leaves the ring rows of the
    path where a chain step appends them, across the end of the ring, and the
    conv columns as without it; the SSM states, the trackers and the other
    ring rows stay. A padded request moves nothing."""
    monkeypatch.setattr(treeflash_commit, "is_conv_state_dim_first", lambda: False)
    num_nodes = len(parent)
    tree = staged_tree([parent] * NUM_REQS)
    caches, trackers, attn_metadata = mamba_replay_step(num_nodes, padded)
    commit = MambaCommit(tree)
    for kv_caches in (snapshot(caches), caches):
        commit.bind_kv_caches(MAMBA_CONFIG, MAMBA_LAYERS, kv_caches, trackers)
    after_step = snapshot(caches)
    trackers_before = [tuple(t.clone() for t in pair) for pair in trackers]

    for node in range(num_nodes):
        paths = [root_path(parent, node), root_path(parent, num_nodes - 1 - node)]
        accept(tree, paths)
        restore(caches, after_step)

        commit.commit(attn_metadata)

        assert_committed(
            caches, expected_replay_caches(after_step, trackers, attn_metadata, paths)
        )
    for pair, pair_before in zip(trackers, trackers_before):
        assert all(torch.equal(t, b) for t, b in zip(pair, pair_before))
