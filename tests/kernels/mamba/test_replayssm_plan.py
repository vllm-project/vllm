# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU planning of Triton ReplaySSM standard decode (plan_replayssm_decode).

Each decode step's write_pos/is_flush comes from per-slot ring counters that
prefill resets and each planned step advances. These tests drive the counters
through whole decode runs and compare every step with the closed form the
runner used to compute on the CPU from each request's admission length.
"""

import pytest
import torch

from vllm.config.mamba import MambaConfig
from vllm.model_executor.layers.mamba.ops.replayssm import ReplayDecodePlan
from vllm.model_executor.layers.mamba.ops.replayssm_plan import (
    maybe_plan_replay_decode,
    plan_replayssm_decode,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    Mamba2ReplayBatchMetadata,
    Mamba2ReplayDecodeContext,
    TritonReplayWorkspace,
    TritonSSUBackend,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton GPU kernel"
)

DEVICE = "cuda"
NUM_SLOTS = 8  # slot 0 is NULL_BLOCK_ID (padding)


def _closed_form(
    num_computed: int, decode_base: int, buffer_len: int, align_block_size: int
) -> tuple[int, int]:
    """The previous CPU derivation of one standard-decode row's plan."""
    base = decode_base
    if align_block_size:
        base = max(base, (num_computed // align_block_size) * align_block_size)
    write_pos = (num_computed - base) % buffer_len
    is_flush = write_pos == buffer_len - 1
    if align_block_size and (num_computed + 1) % align_block_size == 0:
        is_flush = True
    return write_pos, int(is_flush)


class _Planner:
    def __init__(self, buffer_len: int, align_block_size: int = 0):
        self.buffer_len = buffer_len
        self.align_block_size = align_block_size
        self.ring_pos = torch.zeros(NUM_SLOTS, dtype=torch.int32, device=DEVICE)
        self.write_pos = torch.full((NUM_SLOTS,), -1, dtype=torch.int32, device=DEVICE)
        self.is_flush = torch.full((NUM_SLOTS,), -1, dtype=torch.int8, device=DEVICE)

    def reset(self, slots: list[int]) -> None:
        """What a prefill of these slots does."""
        self.ring_pos[torch.tensor(slots, dtype=torch.int32, device=DEVICE)] = 0

    def step(
        self, slots: list[int], seq_lens: list[int]
    ) -> tuple[list[int], list[int]]:
        state_indices = torch.tensor(slots, dtype=torch.int32, device=DEVICE)
        plan_replayssm_decode(
            self.ring_pos,
            state_indices.unsqueeze(-1),
            self.write_pos,
            self.is_flush,
            buffer_len=self.buffer_len,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE),
            align_block_size=self.align_block_size,
        )
        n = len(slots)
        return self.write_pos[:n].tolist(), self.is_flush[:n].tolist()


@pytest.mark.parametrize(
    "buffer_len,align_block_size",
    [(16, 0), (4, 0), (6, 0), (16, 16), (16, 32), (6, 16), (4, 64)],
)
@pytest.mark.parametrize("prompt_len", [100, 112, 127, 128])
def test_plan_matches_closed_form_over_decode_run(
    buffer_len, align_block_size, prompt_len
):
    planner = _Planner(buffer_len, align_block_size)
    planner.reset([3])
    for num_computed in range(prompt_len, prompt_len + 3 * max(64, buffer_len)):
        got = planner.step([3], [num_computed + 1])
        expected = _closed_form(num_computed, prompt_len, buffer_len, align_block_size)
        assert got == ([expected[0]], [expected[1]]), num_computed


@pytest.mark.parametrize("align_block_size", [0, 16])
def test_rows_plan_independently(align_block_size):
    """Rows at different points of their runs; NULL padding rows are no-ops."""
    buffer_len = 16
    planner = _Planner(buffer_len, align_block_size)
    bases = {1: 100, 4: 105, 6: 200}
    planner.reset(list(bases))
    # Advance each slot to its own num_computed with single-row steps.
    targets = {1: 103, 4: 105, 6: 214}
    for slot, base in bases.items():
        for num_computed in range(base, targets[slot]):
            planner.step([slot], [num_computed + 1])
    untouched_before = planner.ring_pos[[0, 2]].clone()

    slots = [1, 4, 6, NULL_BLOCK_ID, NULL_BLOCK_ID]
    seq_lens = [targets[1] + 1, targets[4] + 1, targets[6] + 1, 0, 0]
    write_pos, is_flush = planner.step(slots, seq_lens)

    expected = [
        _closed_form(targets[s], bases[s], buffer_len, align_block_size)
        for s in (1, 4, 6)
    ]
    assert write_pos == [wp for wp, _ in expected] + [0, 0]
    assert is_flush == [fl for _, fl in expected] + [0, 0]
    assert torch.equal(planner.ring_pos[[0, 2]], untouched_before)


def test_prefill_reset_reanchors_resumed_request():
    """A preempted request re-runs prefill on readmission, so its ring
    restarts at the resume point rather than the original prompt end."""
    planner = _Planner(16)
    planner.reset([2])
    for num_computed in range(100, 105):
        planner.step([2], [num_computed + 1])
    assert planner.step([2], [106]) == ([5], [0])

    planner.reset([2])  # readmitted with 105 tokens of context
    assert planner.step([2], [106]) == ([0], [0])


def test_align_block_start_ignores_stale_slot_counter():
    """A prefix-cache hit lands on a block boundary without prefilling the
    slot, so its counter may be stale; the block start restarts it."""
    planner = _Planner(16, align_block_size=16)
    planner.ring_pos[5] = 9  # left over from the slot's previous owner
    assert planner.step([5], [113]) == ([0], [0])
    assert planner.step([5], [114]) == ([1], [0])


def test_stale_counter_beyond_buffer_flushes():
    planner = _Planner(16)
    planner.ring_pos[1] = 40
    assert planner.step([1], [500]) == ([15], [1])
    assert planner.ring_pos[1].item() == 0


@pytest.mark.parametrize("align_block_size", [0, 16])
def test_negative_stale_counter_clamps_to_zero(align_block_size):
    planner = _Planner(16, align_block_size=align_block_size)
    planner.ring_pos[1] = -1075363957
    planner.ring_pos[2] = -1
    # Unaligned seq_lens so align_block_size > 0 does not reset pos first.
    assert planner.step([1, 2], [20, 21]) == ([0, 0], [0, 0])
    assert planner.ring_pos[[1, 2]].tolist() == [1, 1]


def test_single_token_prompt_tail_appends_after_chunk_reset():
    """A one-token final prefill chunk runs as decode on the ring that the
    preceding chunk's prefill left empty."""
    planner = _Planner(16)
    planner.ring_pos[2] = 7
    planner.reset([2])  # earlier prompt chunk
    assert planner.step([2], [100]) == ([0], [0])
    assert planner.step([2], [101]) == ([1], [0])


@pytest.mark.parametrize("two_dimensional", [False, True], ids=["gdn", "mamba2"])
def test_shared_plan_graph_replay(two_dimensional):
    planner = _Planner(16)
    planner.ring_pos[1] = 7
    planner.ring_pos[2] = 15
    plan = ReplayDecodePlan(planner.write_pos[:3], planner.is_flush[:3], None, 0)
    table = torch.tensor(
        [[1, 3], [NULL_BLOCK_ID, 3], [3, 3]], device=DEVICE, dtype=torch.int32
    )
    # Only decode rows participate. GDN passes the strided live slot column.
    indices = table[:2] if two_dimensional else table[:2, 0]

    def step():
        for cursor in (planner.ring_pos, None):
            maybe_plan_replay_decode(plan, cursor, indices, logical_window=16)

    step()
    assert plan.write_pos.tolist() == [7, 0, -1]
    assert planner.ring_pos[:4].tolist() == [0, 8, 15, 0]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    table[0, 0] = 2
    graph.replay()
    assert plan.write_pos.tolist() == [15, 0, -1]
    assert plan.is_flush.tolist() == [1, 0, -1]
    assert planner.ring_pos[:4].tolist() == [0, 8, 0, 0]
    table[0, 0] = 1
    graph.replay()
    assert plan.write_pos.tolist() == [8, 0, -1]
    assert plan.is_flush.tolist() == [0, 0, -1]
    assert planner.ring_pos[:4].tolist() == [0, 9, 0, 0]


def test_backend_advances_only_the_group_planner_cursor():
    backend = TritonSSUBackend(MambaConfig())
    backend.initialize_replayssm(["layers.0.mixer"], torch.device(DEVICE))
    slots = torch.tensor([[2], [NULL_BLOCK_ID]], device=DEVICE, dtype=torch.int32)
    plan = ReplayDecodePlan(
        torch.empty(2, device=DEVICE, dtype=torch.int32),
        torch.empty(2, device=DEVICE, dtype=torch.int8),
        None,
        0,
    )
    workspace = TritonReplayWorkspace(torch.empty(2, 1, 16, device=DEVICE))
    batch = Mamba2ReplayBatchMetadata(slots, None, 1, 16, plan, workspace)
    x = torch.ones(2, 1, 64, device=DEVICE)
    dt = x[..., :1].expand_as(x)
    A = torch.zeros(1, 1, 1, device=DEVICE).expand(1, 64, 64)
    for planner in (True, False):
        cursor = torch.tensor(
            [3, 4, 7 if planner else 0], dtype=torch.int32, device=DEVICE
        )
        ctx = Mamba2ReplayDecodeContext(
            batch,
            torch.zeros(3, 1, 16, 64, device=DEVICE),
            torch.zeros(3, 1, 16, 64, device=DEVICE),
            torch.zeros(3, 1, 16, device=DEVICE),
            cursor if planner else None,
            state_scale=None,
            layer_name="layers.0.mixer",
        )
        out = torch.zeros_like(x)
        backend.replay_update(
            torch.zeros(3, 1, 64, 64, device=DEVICE),
            x,
            dt,
            A,
            x,
            x,
            None,
            None,
            dt_softplus=False,
            out=out,
            ctx=ctx,
        )
        assert cursor.tolist() == [3, 4, 8 if planner else 0]
        assert plan.write_pos.tolist() == [7, 0]
        assert plan.is_flush.tolist() == [0, 0]
        assert torch.equal(ctx.x_cache[2, :, 7], x[0])
        assert torch.all(out[0] == 64)


def test_request_replay_checks_each_index_space():
    def ids(values):
        return torch.tensor(values, dtype=torch.int32, device=DEVICE)

    pos = ids([1, 2, 3, 1])
    write = torch.empty(7, dtype=torch.int32, device=DEVICE)
    flush = torch.empty_like(write, dtype=torch.int8)
    plan_replayssm_decode(
        pos,
        ids([42, 0, 56, 4, 5, 6, 7]),
        write,
        flush,
        buffer_len=4,
        request_indices=ids([0, 1, 2, 3, 1, -1, 4]),
        ring_block_indices=ids([13, 2, 3, 0, 14, 5, 6]),
        num_states=56,
        num_rings=14,
    )
    assert pos.tolist() == [2, 2, 3, 1]
    assert write.tolist() == [1, -1, -1, -1, -1, -1, -1]
    assert not flush.any()
