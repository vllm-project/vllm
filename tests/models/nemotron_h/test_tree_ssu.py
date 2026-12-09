# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tree selective state update against the stock chain kernel.

The reference for a node is FlashInfer's `selective_state_update` run as a
chain on the rows of its root path. Both evaluate one fp32 recurrence with
their own `exp` and `log`: within bf16 rounding, with at most 2e-3 of an output
row and 1e-3 of a stored state in other bits (4.9e-4 and 1.3e-4 on these inputs).
With FlashInfer ReplaySSM the reference starts from the committed state that
the ring replays on the checkpoint, kept in fp32 as the kernel keeps it.
"""

import pytest
import torch
import torch.nn.functional as F

from tests.models.nemotron_h.utils import (
    CHAIN,
    CONV_HISTORY,
    DEVICE,
    FOUR_CARRIES,
    HAS_TREE_KERNELS,
    HF_CONFIG,
    INTERLEAVED_CHAINS,
    MAX_NUM_NODES,
    NON_ADJACENT_CHILD,
    OTHER_SIZE_TREES,
    SKIP_REASON,
    SLOTS,
    STAR,
    assert_within_bf16_rounding,
    full_carry_tree,
    prepare_step,
    random_tree,
    root_path,
    state_slots,
)

if not HAS_TREE_KERNELS:
    pytest.skip(SKIP_REASON, allow_module_level=True)

from vllm.config.mamba import MambaBackendEnum, MambaConfig  # noqa: E402
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (  # noqa: E402
    FlashInferSSUBackend,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_ssu import (  # noqa: E402
    _TREE_SSU_KERNEL,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState  # noqa: E402

DTYPE = torch.bfloat16
# The Mamba2 layer of Nemotron-H, from the defaults of its config, so that
# FlashInfer's module is the served one.
NUM_HEADS = HF_CONFIG.mamba_num_heads
HEAD_DIM = HF_CONFIG.mamba_head_dim
STATE_SIZE = HF_CONFIG.ssm_state_size
NUM_GROUPS = HF_CONFIG.n_groups
OUTPUT_MAX_DIFFERING = 2e-3
STATE_MAX_DIFFERING = 1e-3

# `selective_state_update` as the decode branch of `MambaMixer2` reaches it
# with `--mamba-backend flashinfer`.
stock_selective_state_update = FlashInferSSUBackend(
    MambaConfig(backend=MambaBackendEnum.FLASHINFER)
)


def _int32(values: list) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


class TreeStep:
    """The operands of one tree step of `num_nodes` rows per request, at
    fixed addresses."""

    def __init__(
        self, num_nodes: int, num_reqs: int = 1, num_blocks: int | None = None
    ) -> None:
        self.num_nodes = num_nodes
        rows = num_reqs * num_nodes

        def empty(*shape: int, dtype: torch.dtype = DTYPE) -> torch.Tensor:
            return torch.empty(*shape, dtype=dtype, device=DEVICE)

        # The pool: the null block 0, then the state slots.
        self.state = torch.zeros(
            num_blocks or 1 + rows,
            NUM_HEADS,
            HEAD_DIM,
            STATE_SIZE,
            dtype=DTYPE,
            device=DEVICE,
        )
        self.x = empty(rows, NUM_HEADS, HEAD_DIM)
        self.dt = empty(rows, NUM_HEADS)
        self.A = empty(NUM_HEADS, dtype=torch.float32)
        self.B = empty(rows, NUM_GROUPS, STATE_SIZE)
        self.C = empty(rows, NUM_GROUPS, STATE_SIZE)
        self.D = empty(NUM_HEADS)
        self.dt_bias = empty(NUM_HEADS)
        self.state_indices = empty(num_reqs, num_nodes, dtype=torch.int32)
        self.num_accepted_tokens = empty(num_reqs, dtype=torch.int32)
        self.cu_seqlens = torch.arange(
            0, rows + 1, num_nodes, dtype=torch.int32, device=DEVICE
        )
        self.out = empty(rows, NUM_HEADS, HEAD_DIM)
        # The index tables of the step, those of its trees, in a tree state
        # as a server of this model has it.
        self.tree = TreeState(num_reqs, DEVICE, num_nodes, CONV_HISTORY)
        # Per request: the state the step starts from, None on the null block.
        self.start: list[torch.Tensor | None] = []

    def load(
        self,
        trees: list[tuple[int, ...]],
        num_accepted: list[int],
        slots: list[list[int]],
        seed: int,
    ) -> None:
        """Write a step in place: random operands and start states, and per
        request the index tables of its tree, its state slots and the number
        of tokens it accepted in the step before."""
        generator = torch.Generator(DEVICE).manual_seed(seed)

        def randn_(tensor: torch.Tensor) -> None:
            tensor.copy_(torch.randn(tensor.shape, device=DEVICE, generator=generator))

        for tensor in (self.x, self.dt, self.B, self.C, self.D, self.dt_bias):
            randn_(tensor)
        self.A.copy_(-torch.rand(NUM_HEADS, device=DEVICE, generator=generator) - 0.5)
        for request_slots in slots:
            for slot in set(request_slots):
                randn_(self.state[slot])

        prepare_step(self.tree, trees)
        self.state_indices.copy_(_int32(slots))
        self.num_accepted_tokens.copy_(_int32(num_accepted))
        # As the kernels: the slot of the last accepted row, the first slot if
        # there is none.
        start_slots = [s[max(n - 1, 0)] for s, n in zip(slots, num_accepted)]
        self.start = [
            None if slot == NULL_BLOCK_ID else self.state[slot].clone()
            for slot in start_slots
        ]

    def run(self, ring: tuple[torch.Tensor, ...] | None = None) -> None:
        """The state update of the step; with ReplaySSM `ring`, of requests
        whose one slot is the first of their state slots."""
        _TREE_SSU_KERNEL(
            state=self.state,
            x=self.x,
            dt=self.dt,
            A=self.A,
            B=self.B,
            C=self.C,
            D=self.D,
            dt_bias=self.dt_bias,
            state_indices=self.state_indices[:, :1] if ring else self.state_indices,
            num_accepted_tokens=self.num_accepted_tokens,
            cu_seqlens=self.cu_seqlens,
            out=self.out,
            carry_load=self.tree.carry_load,
            carry_save=self.tree.carry_save,
            state_col=self.tree.state_col,
            num_carry_slots=self.tree.num_carry_slots,
            ring=ring,
        )


def _chain(
    step: TreeStep, start: torch.Tensor | None, rows: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock chain kernel on these rows of the step, from the state `start`,
    in a pool of its dtype.

    Returns the output rows and the states it stored for them. A chain that
    starts on the null block (`start` is None) stores none.
    """
    num_rows, num_nodes = len(rows), step.num_nodes
    state = torch.zeros(
        1 + num_nodes,
        NUM_HEADS,
        HEAD_DIM,
        STATE_SIZE,
        dtype=DTYPE if start is None else start.dtype,
        device=DEVICE,
    )
    blocks = [NULL_BLOCK_ID] * num_nodes
    if start is not None:
        blocks = list(range(1, num_nodes + 1))
        state[blocks[0]] = start
    state_indices = _int32([blocks])
    out = torch.empty(num_rows, NUM_HEADS, HEAD_DIM, dtype=DTYPE, device=DEVICE)
    # The operands as the decode branch of `MambaMixer2` expands them.
    stock_selective_state_update(
        state,
        step.x[rows],
        step.dt[rows][:, :, None].expand(-1, -1, HEAD_DIM),
        step.A[:, None, None].expand(-1, HEAD_DIM, STATE_SIZE),
        step.B[rows],
        step.C[rows],
        step.D[:, None].expand(-1, HEAD_DIM),
        step.dt_bias[:, None].expand(-1, HEAD_DIM),
        dt_softplus=True,
        state_batch_indices=state_indices,
        dst_state_batch_indices=state_indices,
        out=out,
        num_accepted_tokens=_int32([1]),
        cu_seqlens=_int32([0, num_rows]),
    )
    return out, state[1 : 1 + num_rows]


def _assert_matches_chain(step: TreeStep, trees: list[tuple[int, ...]]) -> None:
    """Every node has the output row and the stored state of the stock chain
    on its root path."""
    state_indices = step.state_indices.tolist()
    state_col = step.tree.state_col.tolist()
    for request, parent in enumerate(trees):
        first_row = request * step.num_nodes
        for node in range(step.num_nodes):
            rows = [first_row + n for n in root_path(parent, node)]
            chain_out, chain_states = _chain(step, step.start[request], rows)
            assert_within_bf16_rounding(
                step.out[first_row + node], chain_out[-1], OUTPUT_MAX_DIFFERING
            )
            if step.start[request] is not None:
                slot = state_indices[request][state_col[request][node]]
                assert_within_bf16_rounding(
                    step.state[slot], chain_states[-1], STATE_MAX_DIFFERING
                )


@pytest.mark.parametrize(
    ("parent", "num_accepted"),
    [
        pytest.param(CHAIN, 3, id="chain"),
        pytest.param(STAR, 3, id="star"),
        pytest.param(NON_ADJACENT_CHILD, 3, id="non_adjacent_child"),
        pytest.param(FOUR_CARRIES, 3, id="four_carries"),
        pytest.param(INTERLEAVED_CHAINS, 3, id="interleaved_chains"),
        # Seeded random trees, each with another start slot, from the first to
        # the last: 0 accepted tokens read the first slot, as 1 does.
        *(
            pytest.param(random_tree(seed, len(CHAIN)), seed, id=f"random_{seed}")
            for seed in range(len(CHAIN) + 1)
        ),
        # The kernel takes the number of nodes from the index tables and the
        # carry slots from its caller: trees of 5 and of 12 nodes.
        *(pytest.param(tree, 3, id=name) for name, tree in OTHER_SIZE_TREES.items()),
        # The most nodes of a tree state, in the tree that saves 15 states at
        # once, as many as a tree of 31 nodes has carry slots: a block of
        # the kernel holds 143,360 bytes of shared memory, of the 232,448 that
        # compute capability 10.x has. The kernel's own check admits 49 nodes.
        pytest.param(full_carry_tree(MAX_NUM_NODES), 3, id="31_nodes-largest"),
    ],
)
def test_tree_matches_chain_on_every_root_path(
    parent: tuple[int, ...], num_accepted: int
):
    """The recurrence, the carry slots, the slot of a node and the start slot."""
    step = TreeStep(len(parent))
    # Other operands for every start slot.
    slots = state_slots(len(parent))
    step.load([parent], [num_accepted], [slots], seed=num_accepted)
    step.run()
    _assert_matches_chain(step, [parent])


def test_state_slots_beyond_32_bit_offsets():
    """A pool larger than 2^31 elements: the offset of a slot needs 64 bits."""
    first_slot = 2**31 // (NUM_HEADS * HEAD_DIM * STATE_SIZE)
    step = TreeStep(len(INTERLEAVED_CHAINS), num_blocks=first_slot + len(SLOTS))
    slots = [first_slot + slot - 1 for slot in SLOTS]
    step.load([INTERLEAVED_CHAINS], [3], [slots], seed=0)
    step.run()
    _assert_matches_chain(step, [INTERLEAVED_CHAINS])


def test_null_start_slot_starts_from_zeros_and_stores_no_state():
    """A request that reads the null block is not written back, as in the
    stock kernel; its output rows are those of a zero start state."""
    step = TreeStep(len(NON_ADJACENT_CHILD))
    step.load([NON_ADJACENT_CHILD], [1], [[NULL_BLOCK_ID] + SLOTS[1:]], seed=0)
    state_before = step.state.clone()
    step.run()
    assert step.start == [None]
    _assert_matches_chain(step, [NON_ADJACENT_CHILD])
    assert torch.equal(step.state, state_before)


def test_cuda_graph_replay_reads_the_index_tables_and_operands_of_the_step():
    """The decode step is replayed from a CUDA graph captured on a chain: the
    tree, the operands and the slots of a later step reach the kernel through
    the tensors it was captured with."""
    step = TreeStep(len(CHAIN))
    step.load([CHAIN], [1], [SLOTS], seed=0)
    step.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.run()

    step.load([FOUR_CARRIES], [4], [SLOTS[::-1]], seed=1)
    graph.replay()
    _assert_matches_chain(step, [FOUR_CARRIES])


# ReplaySSM: the replay window of the rings (vLLM's default
# `replayssm_buffer_len`); a ring holds it and one row per node.
REPLAY_WINDOW = 16


def _rings(
    step: TreeStep, live: int, ring_start: int, committed: int, seed: int = 1
) -> tuple[torch.Tensor, ...]:
    """The x, B and dt rings of random rows (dt after its softplus) and the
    ring trackers of the pool of `step`, the trackers of the live slot giving
    `committed` rows from `ring_start` on."""
    ring_len = REPLAY_WINDOW + step.num_nodes
    num_blocks = step.state.shape[0]
    generator = torch.Generator(DEVICE).manual_seed(seed)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=DEVICE, generator=generator)

    trackers = torch.zeros(num_blocks, 2, dtype=torch.int32, device=DEVICE)
    trackers[live] = _int32([ring_start, committed])
    return (
        randn(num_blocks, NUM_HEADS, ring_len, HEAD_DIM).to(DTYPE),
        randn(num_blocks, NUM_GROUPS, ring_len, STATE_SIZE).to(DTYPE),
        F.softplus(randn(num_blocks, NUM_HEADS, ring_len)),
        trackers,
    )


def _committed_state(
    step: TreeStep, ring: tuple[torch.Tensor, ...], live: int
) -> torch.Tensor:
    """The fp32 state of the live slot advanced by the ring rows of its
    trackers, by the recurrence of the kernel's docstring."""
    x_ring, b_ring, dt_ring, trackers = ring
    ring_start, committed = trackers[live].tolist()
    state = step.state[live].float()
    for i in range(committed):
        row = (ring_start + i) % x_ring.shape[2]
        dt = dt_ring[live, :, row, None, None]
        x = x_ring[live, :, row, :, None].float()
        B = b_ring[live, :, row].float().repeat_interleave(NUM_HEADS // NUM_GROUPS, 0)
        state = state * torch.exp(step.A[:, None, None] * dt) + dt * x * B[:, None]
    return state


@pytest.mark.parametrize(
    ("parent", "ring_start", "committed"),
    [
        # 4 committed rows and 8 more fit the window: no checkpoint.
        pytest.param(NON_ADJACENT_CHILD, 3, 4, id="non_adjacent_child"),
        # A checkpoint, and committed rows across the end of the ring.
        pytest.param(FOUR_CARRIES, 20, 9, id="four_carries-checkpoint"),
        # Node rows across the end of the ring.
        pytest.param(random_tree(3, 12), 25, 2, id="random12-wrap"),
    ],
)
def test_replay_starts_from_the_committed_state_and_appends_the_ring(
    parent: tuple[int, ...], ring_start: int, committed: int
):
    """With ReplaySSM every node has the output row of the stock chain on its
    root path from the committed state: the checkpoint in the live slot
    advanced by the ring rows of its trackers. No node state is stored. The
    rows of the nodes go to the ring from `ring_start + committed` on: x and B
    bit for bit, dt as the softplus of the node. Only a step that the trackers
    checkpoint leaves the committed state in the live slot. Nothing else
    changes."""
    num_nodes = len(parent)
    step = TreeStep(num_nodes)
    slots = state_slots(num_nodes)
    live = slots[0]
    step.load([parent], [1], [slots], seed=committed)
    ring = _rings(step, live, ring_start, committed)
    rings_before = [t.clone() for t in ring]
    pool = step.state.clone()
    start = _committed_state(step, ring, live)

    step.run(ring)

    for node in range(num_nodes):
        chain_out, _ = _chain(step, start, root_path(parent, node))
        assert_within_bf16_rounding(step.out[node], chain_out[-1], OUTPUT_MAX_DIFFERING)
    if committed + num_nodes > REPLAY_WINDOW:
        assert_within_bf16_rounding(
            step.state[live], start.to(DTYPE), STATE_MAX_DIFFERING
        )
        step.state[live] = pool[live]
    assert torch.equal(step.state, pool)
    ring_len = REPLAY_WINDOW + num_nodes
    rows = [(ring_start + committed + i) % ring_len for i in range(num_nodes)]
    x_ring, b_ring, dt_ring, trackers = ring
    assert torch.equal(x_ring[live][:, rows], step.x.transpose(0, 1))
    assert torch.equal(b_ring[live][:, rows], step.B.transpose(0, 1))
    dt = F.softplus(step.dt.float() + step.dt_bias.float(), threshold=20.0)
    torch.testing.assert_close(dt_ring[live][:, rows], dt.t(), rtol=1e-5, atol=1e-6)
    # The other rows and blocks of the rings, and the trackers, stay.
    for after, before in zip(ring[:3], rings_before):
        after[live][:, rows] = before[live][:, rows]
        assert torch.equal(after, before)
    assert torch.equal(trackers, rings_before[3])


@pytest.mark.parametrize(
    "parent",
    [
        pytest.param(FOUR_CARRIES, id="four_carries"),
        *(pytest.param(tree, id=name) for name, tree in OTHER_SIZE_TREES.items()),
    ],
)
def test_replay_of_no_committed_rows_matches_the_tree_kernel(parent):
    """With no committed rows the committed state is the checkpoint itself:
    the output rows are those of the kernel without ReplaySSM from the live
    slot, bit for bit."""
    step = TreeStep(len(parent))
    slots = state_slots(len(parent))
    step.load([parent], [1], [slots], seed=0)
    pool = step.state.clone()
    step.run()
    expected = step.out.clone()
    step.state.copy_(pool)
    step.out.fill_(float("nan"))

    step.run(_rings(step, slots[0], 5, 0))

    assert torch.equal(step.out, expected)
    assert torch.equal(step.state, pool)


def test_replay_of_a_padded_request_writes_nothing():
    """A request on the null block (padding) starts from zeros and writes no
    state and no ring row, even with trackers that would replay and
    checkpoint."""
    step = TreeStep(len(NON_ADJACENT_CHILD))
    step.load([NON_ADJACENT_CHILD], [1], [[NULL_BLOCK_ID] + SLOTS[1:]], seed=0)
    ring = _rings(step, NULL_BLOCK_ID, 3, 9)
    rings_before = [t.clone() for t in ring]
    pool = step.state.clone()

    step.run(ring)

    _assert_matches_chain(step, [NON_ADJACENT_CHILD])
    assert torch.equal(step.state, pool)
    for after, before in zip(ring, rings_before):
        assert torch.equal(after, before)


def test_cuda_graph_replay_reads_the_live_slot_and_ring_trackers_of_the_step():
    """With ReplaySSM, a decode step replayed from a CUDA graph reads the live
    slot, the ring trackers and the ring rows of a later step through the
    tensors it was captured with: its outputs and checkpoint are those of the
    later step's committed state."""
    num_nodes = len(FOUR_CARRIES)
    step = TreeStep(num_nodes)
    slots = state_slots(num_nodes)
    step.load([FOUR_CARRIES], [1], [slots], seed=0)
    ring = _rings(step, slots[0], 0, 2)
    step.run(ring)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.run(ring)

    slots = slots[::-1]
    live = slots[0]
    step.load([FOUR_CARRIES], [1], [slots], seed=1)
    for captured, later in zip(ring, _rings(step, live, 20, 9, seed=2)):
        captured.copy_(later)
    start = _committed_state(step, ring, live)
    graph.replay()

    for node in range(num_nodes):
        chain_out, _ = _chain(step, start, root_path(FOUR_CARRIES, node))
        assert_within_bf16_rounding(step.out[node], chain_out[-1], OUTPUT_MAX_DIFFERING)
    # 9 committed rows and the nodes overflow the window: a checkpoint.
    assert_within_bf16_rounding(step.state[live], start.to(DTYPE), STATE_MAX_DIFFERING)
