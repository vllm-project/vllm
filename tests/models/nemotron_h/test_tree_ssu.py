# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tree selective state update against the stock chain kernel.

The reference for a node is FlashInfer's `selective_state_update` run as a
chain on the rows of its root path. Both evaluate one fp32 recurrence with
their own `exp` and `log`: within bf16 rounding, with at most 2e-3 of an output
row and 1e-3 of a stored bf16 state in other bits (4.9e-4 and 1.3e-4 on these
inputs). Trees of 8 and 12 nodes and the largest, with bf16 and fp32 states.
"""

import pytest
import torch
import torch.nn.functional as F

from tests.models.nemotron_h.utils import (
    CHAIN,
    DEVICE,
    FOUR_CARRIES,
    HAS_TREE_KERNELS,
    INTERLEAVED_CHAINS,
    LATE_CHILD,
    N_NODES,
    SIX_CARRIES,
    SKIP_REASON,
    STAR,
    assert_state_matches,
    assert_within_bf16_rounding,
    random_tree,
    root_path,
    stage,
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
    TreeSelectiveStateUpdateKernel,
)
from vllm.platforms import current_platform  # noqa: E402
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (  # noqa: E402
    MAX_NUM_NODES,
    TreeState,
)

DTYPE = torch.bfloat16
# The Mamba2 layer of Nemotron-H, so that FlashInfer's module is the served one.
NUM_HEADS, HEAD_DIM, STATE_SIZE, NUM_GROUPS = 128, 64, 128, 8
OUTPUT_MAX_DIFFERING = 2e-3
STATE_MAX_DIFFERING = 1e-3
# The state slots of a request, in an order that is not the order of the rows.
SLOTS = [5, 2, 7, 1, 8, 3, 6, 4]

# `selective_state_update` as the decode branch of `MambaMixer2` reaches it
# with `--mamba-backend flashinfer`.
stock_selective_state_update = FlashInferSSUBackend(
    MambaConfig(backend=MambaBackendEnum.FLASHINFER)
)


def _int32(values: list) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


class TreeStep:
    """The operands of one tree step, at fixed addresses."""

    def __init__(
        self,
        num_reqs: int = 1,
        num_blocks: int | None = None,
        num_nodes: int = N_NODES,
        state_dtype: torch.dtype = DTYPE,
    ) -> None:
        rows = num_reqs * num_nodes

        def empty(*shape: int, dtype: torch.dtype = DTYPE) -> torch.Tensor:
            return torch.empty(*shape, dtype=dtype, device=DEVICE)

        # The pool: the null block 0, then the state slots.
        self.state = torch.zeros(
            num_blocks or 1 + rows,
            NUM_HEADS,
            HEAD_DIM,
            STATE_SIZE,
            dtype=state_dtype,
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
        # The plan of the step: the tables of the staged trees.
        self.tree = TreeState(num_reqs, DEVICE, num_nodes)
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
        request the plan of its tree, its state slots and the number of tokens
        it accepted in the step before."""
        generator = torch.Generator(DEVICE).manual_seed(seed)

        def randn_(tensor: torch.Tensor) -> None:
            tensor.copy_(torch.randn(tensor.shape, device=DEVICE, generator=generator))

        for tensor in (self.x, self.dt, self.B, self.C, self.D, self.dt_bias):
            randn_(tensor)
        self.A.copy_(-torch.rand(NUM_HEADS, device=DEVICE, generator=generator) - 0.5)
        for request_slots in slots:
            for slot in set(request_slots):
                randn_(self.state[slot])

        stage(self.tree, trees)
        self.state_indices.copy_(_int32(slots))
        self.num_accepted_tokens.copy_(_int32(num_accepted))
        # As the kernels: the slot of the last accepted row, the first slot if
        # there is none.
        start_slots = [s[max(n - 1, 0)] for s, n in zip(slots, num_accepted)]
        self.start = [
            None if slot == NULL_BLOCK_ID else self.state[slot].clone()
            for slot in start_slots
        ]

    def run(self) -> None:
        _TREE_SSU_KERNEL(
            state=self.state,
            x=self.x,
            dt=self.dt,
            A=self.A,
            B=self.B,
            C=self.C,
            D=self.D,
            dt_bias=self.dt_bias,
            state_indices=self.state_indices,
            num_accepted_tokens=self.num_accepted_tokens,
            cu_seqlens=self.cu_seqlens,
            out=self.out,
            carry_load=self.tree.carry_load,
            carry_save=self.tree.carry_save,
            state_col=self.tree.state_col,
        )


def _chain(
    step: TreeStep, start: torch.Tensor | None, rows: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock chain kernel on these rows of the step, from the state `start`.

    Returns the output rows and the states it stored for them. A chain that
    starts on the null block (`start` is None) stores none.
    """
    num_rows, num_nodes = len(rows), step.tree.num_nodes
    state = step.state.new_zeros(1 + num_nodes, NUM_HEADS, HEAD_DIM, STATE_SIZE)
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
    num_nodes = step.tree.num_nodes
    for request, parent in enumerate(trees):
        first_row = request * num_nodes
        for node in range(num_nodes):
            rows = [first_row + n for n in root_path(parent, node)]
            chain_out, chain_states = _chain(step, step.start[request], rows)
            assert_within_bf16_rounding(
                step.out[first_row + node], chain_out[-1], OUTPUT_MAX_DIFFERING
            )
            if step.start[request] is not None:
                slot = state_indices[request][state_col[request][node]]
                assert_state_matches(
                    step.state[slot], chain_states[-1], STATE_MAX_DIFFERING
                )


@pytest.mark.parametrize(
    ("parent", "num_accepted"),
    [
        pytest.param(CHAIN, 3, id="chain"),
        pytest.param(STAR, 3, id="star"),
        pytest.param(LATE_CHILD, 3, id="late_child"),
        pytest.param(FOUR_CARRIES, 3, id="four_carries"),
        pytest.param(INTERLEAVED_CHAINS, 3, id="interleaved_chains"),
        # Seeded random trees, each with another start slot, from the first to
        # the last: 0 accepted tokens read the first slot, as 1 does.
        *(
            pytest.param(random_tree(seed), seed, id=f"random_{seed}")
            for seed in range(N_NODES + 1)
        ),
        # 12 nodes, as many carries as a tree of 12 can need.
        pytest.param(SIX_CARRIES, 7, id="six_carries"),
        *(
            pytest.param(random_tree(seed, 12), seed, id=f"random12_{seed}")
            for seed in range(0, 13, 3)
        ),
        pytest.param(
            random_tree(0, MAX_NUM_NODES),
            30,
            id="random_max",
            marks=pytest.mark.skipif(
                current_platform.is_device_capability_family(120),
                reason="31 nodes need 143 KB of shared memory, 12.x has 99 KB",
            ),
        ),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32], ids=str)
def test_tree_matches_chain_on_every_root_path(
    parent: tuple[int, ...], num_accepted: int, state_dtype: torch.dtype
):
    """The recurrence, the carry plan, the slot of a node and the start slot."""
    num_nodes = len(parent)
    step = TreeStep(num_nodes=num_nodes, state_dtype=state_dtype)
    slots = SLOTS if num_nodes == N_NODES else state_slots(num_nodes)
    # Other operands for every start slot.
    step.load([parent], [num_accepted], [slots], seed=num_accepted)
    step.run()
    _assert_matches_chain(step, [parent])


def test_state_slots_beyond_32_bit_offsets():
    """A pool larger than 2^31 elements: the offset of a slot needs 64 bits."""
    first_slot = 2**31 // (NUM_HEADS * HEAD_DIM * STATE_SIZE)
    step = TreeStep(num_blocks=first_slot + N_NODES)
    slots = [first_slot + slot - 1 for slot in SLOTS]
    step.load([INTERLEAVED_CHAINS], [3], [slots], seed=0)
    step.run()
    _assert_matches_chain(step, [INTERLEAVED_CHAINS])


def test_null_start_slot_starts_from_zeros_and_stores_no_state():
    """A request that reads the null block is not written back, as in the
    stock kernel; its output rows are those of a zero start state."""
    step = TreeStep()
    step.load([LATE_CHILD], [1], [[NULL_BLOCK_ID] + SLOTS[1:]], seed=0)
    state_before = step.state.clone()
    step.run()
    assert step.start == [None]
    _assert_matches_chain(step, [LATE_CHILD])
    assert torch.equal(step.state, state_before)


def test_cuda_graph_replay_reads_the_plan_and_operands_of_the_step():
    """The decode step is replayed from a CUDA graph captured on a chain: the
    tree, the operands and the slots of a later step reach the kernel through
    the tensors it was captured with."""
    step = TreeStep()
    step.load([CHAIN], [1], [SLOTS], seed=0)
    step.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step.run()

    step.load([FOUR_CARRIES], [4], [SLOTS[::-1]], seed=1)
    graph.replay()
    _assert_matches_chain(step, [FOUR_CARRIES])


def test_unsupported_layer_is_refused_at_warmup():
    """The layer sizes of another model are refused at start-up, not served."""
    layer = dict(
        num_heads=NUM_HEADS,
        head_dim=24,
        state_size=STATE_SIZE,
        num_groups=NUM_GROUPS,
        num_nodes=N_NODES,
        state_dtype=DTYPE,
    )
    with pytest.raises(ValueError, match="head_dim % 16 == 0"):
        TreeSelectiveStateUpdateKernel().warmup(**layer)


# ReplaySSM: FlashInfer's replay window, then a ring row per node.
REPLAY_WINDOW = 16


def _run_replay(
    step: TreeStep, live: int, second: int, ring_start: int, committed: int
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """The state update of `step` with ReplaySSM rings of random rows and
    the given trackers of the live slot. Returns the x, dt and B rings after
    and before it, and the trackers."""
    num_nodes = step.tree.num_nodes
    ring_len = REPLAY_WINDOW + num_nodes
    num_blocks = step.state.shape[0]
    generator = torch.Generator(DEVICE).manual_seed(1)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device=DEVICE, generator=generator)

    x_ring = randn(num_blocks, NUM_HEADS, ring_len, HEAD_DIM).to(DTYPE)
    dt_ring = randn(num_blocks, NUM_HEADS, ring_len)
    b_ring = randn(num_blocks, NUM_GROUPS, ring_len, STATE_SIZE).to(DTYPE)
    # (ring_start, num_committed) of each slot, read in the slot stride as the
    # trackers in a Mamba cache page.
    trackers = torch.zeros(num_blocks, 2, dtype=torch.int32, device=DEVICE)
    trackers[live] = _int32([ring_start, committed])
    rings_before = [ring.clone() for ring in (x_ring, dt_ring, b_ring)]
    _TREE_SSU_KERNEL(
        state=step.state,
        x=step.x,
        dt=step.dt,
        A=step.A,
        B=step.B,
        C=step.C,
        D=step.D,
        dt_bias=step.dt_bias,
        state_indices=_int32([[live, second]]),
        num_accepted_tokens=step.num_accepted_tokens,
        cu_seqlens=step.cu_seqlens,
        out=step.out,
        carry_load=step.tree.carry_load,
        carry_save=step.tree.carry_save,
        state_col=step.tree.state_col,
        ring=(x_ring, b_ring, dt_ring, trackers[:, 0], trackers[:, 1]),
    )
    return [x_ring, dt_ring, b_ring], rings_before, trackers


def _reference_run(
    step: TreeStep, parent: tuple[int, ...], slots: list[int], seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The output rows of the tree from the state in `slots[0]`, without
    ReplaySSM, and the pool as it was before."""
    step.load([parent], [1], [slots], seed=seed)
    pool = step.state.clone()
    step.run()
    expected_out = step.out.clone()
    step.state.copy_(pool)
    # Every output row must be written again.
    step.out.fill_(float("nan"))
    return expected_out, pool


@pytest.mark.parametrize(
    ("parent", "ring_start", "committed"),
    [
        # 4 committed rows and 8 more fit the window: no checkpoint.
        pytest.param(LATE_CHILD, 3, 4, id="late_child"),
        # A checkpoint, and node rows across the end of the ring.
        pytest.param(SIX_CARRIES, 20, 9, id="six_carries-checkpoint"),
        pytest.param(random_tree(3, 12), 27, 0, id="random12-wrap"),
    ],
)
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32], ids=str)
def test_replay_starts_from_the_second_slot_and_appends_the_ring(
    parent: tuple[int, ...], ring_start: int, committed: int, state_dtype: torch.dtype
):
    """With ReplaySSM the output rows are the tree's from the state in the
    request's second slot, bit for bit, and no node state is stored. The rows
    of the nodes go to the ring from `ring_start + committed` on: x and B bit
    for bit, dt as the softplus of the node. Only a step that the trackers
    checkpoint copies the start state to the live slot. Nothing else changes."""
    num_nodes = len(parent)
    ring_len = REPLAY_WINDOW + num_nodes
    step = TreeStep(num_nodes=num_nodes, state_dtype=state_dtype)
    slots = state_slots(num_nodes)
    second, live = slots[0], slots[1]
    expected_out, pool = _reference_run(step, parent, slots, seed=committed)

    rings, rings_before, trackers = _run_replay(
        step, live, second, ring_start, committed
    )

    assert torch.equal(step.out, expected_out)
    expected_pool = pool.clone()
    if committed + num_nodes > REPLAY_WINDOW:
        expected_pool[live] = pool[second]
    assert torch.equal(step.state, expected_pool)
    rows = [(ring_start + committed + i) % ring_len for i in range(num_nodes)]
    x_ring, dt_ring, b_ring = rings
    assert torch.equal(x_ring[live][:, rows], step.x.transpose(0, 1))
    assert torch.equal(b_ring[live][:, rows], step.B.transpose(0, 1))
    dt = F.softplus(step.dt.float() + step.dt_bias.float(), threshold=20.0)
    torch.testing.assert_close(dt_ring[live][:, rows], dt.t(), rtol=1e-5, atol=1e-6)
    # The other rows and the other blocks of the rings stay.
    for ring, before in zip(rings, rings_before):
        ring[live][:, rows] = before[live][:, rows]
        assert torch.equal(ring, before)
    assert trackers[live].tolist() == [ring_start, committed]


def test_replay_of_a_padded_request_writes_nothing():
    """A request on the null block (padding) starts from zeros and writes no
    state and no ring row, even with trackers that would checkpoint."""
    step = TreeStep()
    slots = [NULL_BLOCK_ID] + SLOTS[1:]
    expected_out, pool = _reference_run(step, LATE_CHILD, slots, seed=0)

    rings, rings_before, _ = _run_replay(step, NULL_BLOCK_ID, SLOTS[1], 3, 9)

    assert torch.equal(step.out, expected_out)
    assert torch.equal(step.state, pool)
    for ring, before in zip(rings, rings_before):
        assert torch.equal(ring, before)


def test_tree_beyond_shared_memory_is_refused_at_warmup():
    """A tree whose parked states do not fit the shared memory of a block is
    refused at start-up: 15 parked rows of 256 fp32 values per thread."""
    layer = dict(
        num_heads=NUM_HEADS,
        head_dim=HEAD_DIM,
        state_size=256,
        num_groups=NUM_GROUPS,
        num_nodes=MAX_NUM_NODES,
        state_dtype=DTYPE,
    )
    with pytest.raises(ValueError, match="bytes of shared memory per block"):
        TreeSelectiveStateUpdateKernel().warmup(**layer)
