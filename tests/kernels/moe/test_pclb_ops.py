# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PCLB ops against the CPU references in ``pclb_reference.py``.

Routed ids, counts, quotas and plans are compared exactly. Router thresholds
come from ``__fdividef``, whose hardware reciprocal the CPU reference only
emulates, so they are compared to within one and the routing is then checked
exactly against the kernel's own threshold table. The planner's forecast takes
a hardware ``rsqrtf``, so plans are compared exactly where the histogram cosine
cannot matter (a fresh forecast, or no decay with a constant swap cost) and by
their invariants elsewhere. The data-parallel router runs against eight fake
EP ranks whose boards share one allocation. MoE layers that take logical ids
on decode steps run Triton and DeepGEMM experts, eagerly and in CUDA graphs,
and must compute exactly what routing home computes, padding rows included.
The start-up checks that pick those layers run on the CPU.
"""

import importlib
from collections.abc import Callable, Iterator
from dataclasses import replace
from types import SimpleNamespace
from typing import NamedTuple, get_args
from unittest.mock import MagicMock

import pytest
import torch

import vllm.distributed.eplb.pclb.runtime as pclb_runtime
from tests.kernels.moe import pclb_reference as ref
from tests.kernels.moe.utils import make_dummy_moe_config, modular_triton_fused_moe
from vllm.config import CUDAGraphMode
from vllm.config.parallel import All2AllBackend
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import (
    PclbTopology,
    board_layout,
    router_workspace_numel,
)
from vllm.distributed.eplb.pclb.runtime import (
    PclbLayer,
    PclbRuntime,
    layer_logical_decode_blocker,
    logical_decode_blocker,
)
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.layers.fused_moe import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEParallelConfig,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    DeepGemmMegaMoEExperts,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    determine_expert_map,
)
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import DeepGemmExperts
from vllm.model_executor.layers.fused_moe.experts.triton_deep_gemm_moe import (
    TritonOrDeepGemmExperts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported, per_block_cast_to_fp8

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and ops.pclb_ops_available()
):
    pytest.skip(
        "PCLB ops need an SM100-family GPU and a CUDA >= 12.9 build",
        allow_module_level=True,
    )

EP_SIZE = 8
DEVICE = "cuda"
# Routed expert counts the kernels are built for; the tensor-parallel router
# only takes 256.
NUM_EXPERTS = [256, 384]
TP_NUM_EXPERTS = [256]
MODE_NUM_EXPERTS = [("tp", 256), ("dp", 256), ("dp", 384)]
# Replica slots per rank the kernels are built for.
REPLICA_SLOTS_PER_RANK = [2, 1]
TP_BLOCK_M = 128
DP_BLOCK_M = 16
DP_MIN_QUOTA = 32
DP_TIMEOUT_US = 200_000


class PlannerArgs(NamedTuple):
    """Trailing ``plan_and_pull`` arguments, in op order."""

    block_m: int
    mtile: bool
    whole_expert: bool
    min_quota: int
    swap_cost: int
    swap_cost_floor: int
    ema_decay: float


# Tensor-parallel defaults and the DeepSeek-V4.1 data-parallel recipe.
PLANNER_ARGS = {
    "tp": PlannerArgs(128, True, True, 128, 320, 128, 0.88),
    "dp": PlannerArgs(16, False, False, 32, 48, 24, 0.80),
}


def _expert_weights(num_experts: int, generator: torch.Generator) -> torch.Tensor:
    """Zipf-like expert popularity in a random expert order."""
    ranks = torch.randperm(num_experts, generator=generator).double()
    return (ranks + 1.0) ** -1.1


def _topk_ids(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    *,
    seed: int,
    dtype: torch.dtype = torch.int32,
    num_padding: int = 0,
) -> torch.Tensor:
    """Skewed CPU top-k ids of distinct experts per token, with
    ``num_padding`` ids of -1 or ``num_experts`` that must pass through."""
    generator = torch.Generator().manual_seed(seed)
    if num_tokens == 0:
        return torch.empty(0, top_k, dtype=dtype)
    weights = _expert_weights(num_experts, generator).expand(num_tokens, -1)
    ids = torch.multinomial(weights, top_k, generator=generator)
    flat = ids.view(-1)
    pad = torch.randperm(flat.numel(), generator=generator)[:num_padding]
    flat[pad[::2]] = -1
    flat[pad[1::2]] = num_experts
    return ids.to(dtype)


def _histogram(num_ids: int, num_experts: int, *, seed: int) -> torch.Tensor:
    """Skewed int64 histogram of ``num_ids`` routed ids."""
    generator = torch.Generator().manual_seed(seed)
    weights = _expert_weights(num_experts, generator)
    picks = torch.multinomial(weights, num_ids, True, generator=generator)
    return torch.bincount(picks, minlength=num_experts)


def _on_device(ids: torch.Tensor, row_offset: int = 0) -> torch.Tensor:
    """Copy ``ids`` to the GPU, ``row_offset`` rows into a larger buffer so
    the kernels also see unaligned starts."""
    buf = torch.full(
        (ids.shape[0] + row_offset, ids.shape[1]), -7, dtype=ids.dtype, device=DEVICE
    )
    view = buf[row_offset:]
    view.copy_(ids)
    return view


def _hot_replicas(hist: torch.Tensor, k_slots: int) -> torch.Tensor:
    """A ``cur_all`` row copying the hottest experts to the coldest ranks,
    with ``k_slots`` replica slots per rank.

    A later replica on another rank duplicates the first copied expert, so the
    kernels must ignore it, and one more replica holds no expert.
    """
    num_experts = hist.numel()
    eh = num_experts // EP_SIZE
    row = ref.initial_cur_all(num_experts, EP_SIZE, k_slots).tolist()
    loads = hist.view(EP_SIZE, eh).sum(1)
    replicas = [
        k_slots * r + k for r in torch.argsort(loads).tolist() for k in range(k_slots)
    ]
    hot = torch.argsort(hist, descending=True, stable=True).tolist()
    for q in replicas[:-1]:
        row[q] = next(e for e in hot if e // eh != q // k_slots and e not in row)
    first = row[replicas[0]]
    duplicate = next(q for q in reversed(replicas[1:]) if q // k_slots != first // eh)
    row[duplicate] = first
    blank = next(q for q in replicas[1:] if q != duplicate)
    row[blank] = -1
    copies = [
        q for q, e in enumerate(row) if e == first and q // k_slots != first // eh
    ]
    assert len(copies) == 2 and row.count(-1) == 1, row
    return torch.tensor(row, dtype=torch.int32)


def _random_counts(num_physical: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 1000, (num_physical,), generator=generator).to(torch.int32)


def _slot_experts(cur_all_row: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Expert held by every physical slot."""
    topo = ref.Topology(EP_SIZE, num_experts, cur_all_row.numel() // EP_SIZE)
    held = torch.full((topo.num_physical,), -1, dtype=torch.int64)
    held[topo.home_slots()] = torch.arange(num_experts)
    for q, expert in enumerate(cur_all_row.tolist()):
        held[topo.replica_slot(q)] = expert
    return held


def _assert_home_or_replica(
    routed: torch.Tensor, ids: torch.Tensor, cur_all_row: torch.Tensor, num_experts
) -> None:
    """Every id lands on a slot holding its expert; others pass through."""
    flat_in = ids.reshape(-1).to(torch.int64)
    flat_out = routed.cpu().reshape(-1).to(torch.int64)
    valid = (flat_in >= 0) & (flat_in < num_experts)
    assert torch.equal(flat_out[~valid], flat_in[~valid])
    held = _slot_experts(cur_all_row, num_experts)
    assert torch.equal(held[flat_out[valid]], flat_in[valid])


def _assert_split_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Split entries match exactly except ``__fdividef`` thresholds, which
    may differ by one."""
    actual = actual.cpu().to(torch.int64)
    expected = expected.to(torch.int64)
    assert torch.equal(actual == 0, expected == 0)
    assert torch.equal(actual & 1023, expected & 1023)
    thr_diff = (actual >> ref.ALT_BITS) - (expected >> ref.ALT_BITS)
    assert thr_diff.abs().le(1).all()


def _workspace(num_experts: int) -> torch.Tensor:
    numel = router_workspace_numel(num_experts, EP_SIZE)
    return torch.zeros(numel, dtype=torch.int32, device=DEVICE)


def _assert_workspace_restored(workspace: torch.Tensor, num_experts: int) -> None:
    """The histogram scratch and the arrival counter are zero again."""
    workspace = workspace.cpu()
    assert not workspace[num_experts : 2 * num_experts].any()
    assert int(workspace[2 * num_experts]) == 0


def test_pclb_supported_matches_instantiations():
    assert ops.pclb_supported(8, 256)
    assert ops.pclb_supported(8, 384)
    assert not ops.pclb_supported(4, 256)
    assert not ops.pclb_supported(8, 288)


@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 1000, 8192])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("row_offset", [0, 1])
def test_route_home_matches_reference(
    num_experts, dtype, num_tokens, top_k, row_offset
):
    """route_home is a pure table lookup that passes other ids through."""
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=1, dtype=dtype, num_padding=9)
    num_physical = num_experts + 2 * EP_SIZE
    generator = torch.Generator().manual_seed(2)
    home_map = torch.randperm(num_physical, generator=generator)[:num_experts]
    home_map = home_map.to(torch.int32)
    routed = _on_device(ids, row_offset)

    ops.route_home(routed, home_map.to(DEVICE))

    assert torch.equal(routed.cpu(), ref.route_home(ids, home_map))


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 64, 128])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("active_weight", [0, 100])
def test_route_tp_decode_matches_reference(
    k_slots, dtype, num_tokens, top_k, active_weight
):
    """route_tp_decode makes the reference's whole-expert moves, so every
    tensor-parallel rank routes the batch identically, and counts every id."""
    num_experts = TP_NUM_EXPERTS[0]
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=11, dtype=dtype, num_padding=5)
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts), k_slots)
    cnt = _random_counts(topo.num_physical, seed=13)
    routed = _on_device(ids, row_offset=1)
    cnt_dev = cnt.to(DEVICE)

    ops.route_tp_decode(routed, cur_all.to(DEVICE), cnt_dev, active_weight)

    expected_ids, expected_cnt = ref.route_tp_decode(
        ids, cur_all, cnt, active_weight, replica_slots_per_rank=k_slots
    )
    assert torch.equal(routed.cpu(), expected_ids)
    assert torch.equal(cnt_dev.cpu(), expected_cnt)
    _assert_home_or_replica(routed, ids, cur_all, num_experts)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_route_tp_decode_moves_whole_experts(k_slots):
    """With rank 0 overloaded, the experts that have replicas on idle ranks
    move there with all of their tokens; the rest stay home."""
    num_experts = TP_NUM_EXPERTS[0]
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    generator = torch.Generator().manual_seed(14)
    ids = torch.stack(
        [torch.randperm(12, generator=generator)[:6] for _ in range(64)]
    ).to(torch.int32)
    cur_all = ref.initial_cur_all(num_experts, EP_SIZE, k_slots)
    rank1_replica, rank2_replica = k_slots, 2 * k_slots  # replica 0 of ranks 1, 2
    cur_all[rank1_replica] = 3
    cur_all[rank2_replica] = 7
    routed = _on_device(ids)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)

    ops.route_tp_decode(routed, cur_all.to(DEVICE), cnt, 0)

    expected = topo.home_slots()[ids.long()]
    expected[ids == 3] = topo.replica_slot(rank1_replica)
    expected[ids == 7] = topo.replica_slot(rank2_replica)
    assert torch.equal(routed.cpu().long(), expected)


class _TpResult(NamedTuple):
    ids: torch.Tensor
    cnt_row: torch.Tensor
    workspace: torch.Tensor


def _route_tp(
    ids: torch.Tensor,
    cur_all: torch.Tensor,
    cnt: torch.Tensor,
    *,
    block_m: int,
    mtile: bool,
    row_offset: int = 0,
) -> _TpResult:
    """Run route_tp on GPU copies of the inputs."""
    routed = _on_device(ids, row_offset)
    cnt_dev = cnt.to(DEVICE)
    workspace = _workspace(cnt.numel() - cur_all.numel())
    ops.route_tp(routed, cur_all.to(DEVICE), cnt_dev, workspace, block_m, mtile)
    return _TpResult(routed.cpu(), cnt_dev.cpu(), workspace.cpu())


def _check_route_tp(
    ids: torch.Tensor,
    cur_all: torch.Tensor,
    num_experts: int,
    *,
    block_m: int,
    mtile: bool,
    row_offset: int = 0,
) -> None:
    """Compare route_tp with the reference and with a second launch, as on
    another TP rank, and check that it restores its workspace."""
    k_slots = cur_all.numel() // EP_SIZE
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    cnt = _random_counts(topo.num_physical, seed=6)
    actual = _route_tp(
        ids, cur_all, cnt, block_m=block_m, mtile=mtile, row_offset=row_offset
    )
    expected = ref.route_tp(
        ids,
        cur_all,
        cnt,
        block_m=block_m,
        mtile=mtile,
        replica_slots_per_rank=k_slots,
    )

    assert torch.equal(actual.cnt_row, expected.cnt_row)
    table = actual.workspace[: topo.num_replica_slots]
    if expected.table is None:
        assert not table.any()
        assert torch.equal(actual.ids, expected.ids)
    else:
        _assert_split_close(table, expected.table)
        by_table = ref.apply_tp_table(
            ids, cur_all, table, num_experts, replica_slots_per_rank=k_slots
        )
        assert torch.equal(actual.ids, by_table)
    _assert_home_or_replica(actual.ids, ids, cur_all, num_experts)
    _assert_workspace_restored(actual.workspace, num_experts)

    other_rank = _route_tp(ids, cur_all, cnt, block_m=block_m, mtile=mtile)
    assert torch.equal(other_rank.ids, actual.ids)
    assert torch.equal(other_rank.cnt_row, actual.cnt_row)
    assert torch.equal(other_rank.workspace[: topo.num_replica_slots], table)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 16, 17, 1000, 2048, 8192])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("row_offset", [0, 1])
def test_route_tp_matches_reference(
    k_slots, num_experts, dtype, num_tokens, top_k, row_offset
):
    """The tensor-parallel router counts the layer exactly, solves the replica
    table from the histogram alone and routes each id by its position and
    expert, so every TP rank routes identically."""
    ids = _topk_ids(num_tokens, top_k, num_experts, seed=7, dtype=dtype, num_padding=9)
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts), k_slots)
    _check_route_tp(
        ids,
        cur_all,
        num_experts,
        block_m=TP_BLOCK_M,
        mtile=True,
        row_offset=row_offset,
    )


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_tokens", [1000, 12288])
def test_route_tp_token_mode_matches_reference(k_slots, num_experts, dtype, num_tokens):
    """Without tiles the router balances tokens. With 12288 tokens a
    replicated expert exceeds the 4095 tokens the warp's packed water-fill
    can hold, so the unpacked water-fill runs."""
    ids = _topk_ids(num_tokens, 8, num_experts, seed=8, dtype=dtype, num_padding=9)
    hist = ref.expert_histogram(ids, num_experts)
    cur_all = _hot_replicas(hist, k_slots)
    eh = num_experts // EP_SIZE
    replicated = [
        e
        for q, e in enumerate(cur_all.tolist())
        if 0 <= e < num_experts and e // eh != q // k_slots
    ]
    assert (int(hist[replicated].max()) >= 4096) == (num_tokens > 8192)
    _check_route_tp(ids, cur_all, num_experts, block_m=DP_BLOCK_M, mtile=False)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_tp_without_replicas_routes_home_and_counts(k_slots, dtype):
    """With only idle replicas (copies of each rank's own experts) the router
    takes its single-pass path: every id goes home, the layer is still
    counted and the replica table is left alone."""
    num_experts = 256
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    ids = _topk_ids(3000, 8, num_experts, seed=9, dtype=dtype, num_padding=9)
    cur_all = ref.initial_cur_all(num_experts, EP_SIZE, k_slots)
    cnt = _random_counts(topo.num_physical, seed=10)

    actual = _route_tp(ids, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)

    home_map = ref.home_slot_map(num_experts, EP_SIZE, k_slots)
    assert torch.equal(actual.ids, ref.route_home(ids, home_map))
    expected = ref.route_tp(
        ids,
        cur_all,
        cnt,
        block_m=TP_BLOCK_M,
        mtile=True,
        replica_slots_per_rank=k_slots,
    )
    assert expected.table is None
    assert torch.equal(actual.cnt_row, expected.cnt_row)
    assert not actual.workspace[: topo.num_replica_slots].any()
    _assert_workspace_restored(actual.workspace, num_experts)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
def test_route_tp_does_not_depend_on_the_grid(k_slots, num_experts):
    """Padding rows change the launch grid but neither the histogram nor the
    positions of the real ids, so the real rows must route identically."""
    ids = _topk_ids(1000, 8, num_experts, seed=11)
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts), k_slots)
    padded = torch.cat([ids, torch.full((15000, 8), -1, dtype=ids.dtype)])
    cnt = torch.zeros(num_experts + k_slots * EP_SIZE, dtype=torch.int32)

    small = _route_tp(ids, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)
    large = _route_tp(padded, cur_all, cnt, block_m=TP_BLOCK_M, mtile=True)

    assert torch.equal(large.ids[: ids.shape[0]], small.ids)
    assert torch.equal(large.cnt_row, small.cnt_row)


class _FakeBoards:
    """The PCLB boards of all EP ranks in one allocation.

    The data-parallel router of one rank publishes to its own board and reads
    the others, so each rank's view of the world is set up by writing the
    others' boards directly.
    """

    def __init__(self, num_layers: int, num_experts: int, k_slots: int = 2) -> None:
        self.layout = board_layout(
            num_layers, num_experts, replica_slots_per_rank=k_slots
        )
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.k_slots = k_slots
        # Keep every board 256-byte aligned like a separate allocation.
        stride = -(-self.layout.num_words // 64) * 64
        self.words = torch.zeros(EP_SIZE, stride, dtype=torch.int32, device=DEVICE)
        base = self.words.data_ptr()
        self.ptrs = torch.tensor(
            [base + 4 * stride * rank for rank in range(EP_SIZE)],
            dtype=torch.int64,
            device=DEVICE,
        )

    def hist_row(self, rank: int, layer: int, board_epoch: int) -> torch.Tensor:
        """The histogram ``rank`` publishes for ``layer`` under the epoch."""
        row = (board_epoch & 1) * self.num_layers + layer
        start = self.layout.dp_hist_offset + row * self.num_experts
        return self.words[rank, start : start + self.num_experts]

    def epoch(self, rank: int, layer: int) -> int:
        return int(self.words[rank, self.layout.dp_epoch_offset + layer])

    def publish(
        self, rank: int, layer: int, board_epoch: int, hist: torch.Tensor
    ) -> None:
        self.hist_row(rank, layer, board_epoch).copy_(hist)
        self.words[rank, self.layout.dp_epoch_offset + layer] = board_epoch

    def set_directory(self, layer: int, dir_epoch: int, entries: torch.Tensor) -> None:
        """Publish every rank's int64 ``[K]`` replica directory entries."""
        directory = ref.board_directory(
            self.words, self.layout.dir_offset, self.num_layers, self.k_slots
        )
        directory[:, dir_epoch & 1, layer] = entries.to(DEVICE)


def _dir_words(residents: torch.Tensor, dir_epoch: int) -> torch.Tensor:
    """int64 directory entries of ``residents``, in their shape."""
    words = [ref.dir_entry(dir_epoch, e) for e in residents.flatten().tolist()]
    return torch.tensor(words, dtype=torch.int64).view(residents.shape)


def _directory(residents: torch.Tensor, dir_epoch: int) -> torch.Tensor:
    """int64 ``[R, K]`` directory entries of a ``cur_all`` row."""
    return _dir_words(residents, dir_epoch).view(EP_SIZE, -1)


def _route_dp(
    ids: torch.Tensor,
    boards: _FakeBoards,
    cnt: torch.Tensor,
    *,
    rank: int,
    layer: int,
    board_epoch: int,
    dir_epoch: int,
    timeout_us: int = DP_TIMEOUT_US,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run route_dp as ``rank``; return the ids, counts, split and workspace."""
    routed = _on_device(ids)
    cnt_dev = cnt.to(DEVICE)
    # The router rewrites the whole split row.
    split = torch.full_like(cnt_dev, 12345)
    workspace = _workspace(boards.num_experts)
    ops.route_dp(
        routed,
        boards.ptrs,
        split,
        cnt_dev,
        workspace,
        rank,
        layer,
        boards.num_layers,
        board_epoch,
        dir_epoch,
        DP_BLOCK_M,
        DP_MIN_QUOTA,
        timeout_us,
    )
    return routed.cpu(), cnt_dev.cpu(), split.cpu(), workspace.cpu()


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_dp_matches_reference(k_slots, num_experts, dtype):
    """Each rank routes its own tokens by the global histogram: the ranks
    together move exactly the global quota of every replicated expert, write
    the same split row and take the global totals as their counts."""
    num_layers, layer, board_epoch, dir_epoch = 3, 1, 9, 4
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    boards = _FakeBoards(num_layers, num_experts, k_slots)
    tokens = [700, 0, 1, 33, 256, 1000, 64, 2048]
    ids = [
        _topk_ids(n, 8, num_experts, seed=20 + rank, dtype=dtype, num_padding=5)
        for rank, n in enumerate(tokens)
    ]
    hists = torch.stack([ref.expert_histogram(i, num_experts) for i in ids])
    residents = _hot_replicas(hists.sum(0), k_slots)
    entries = _directory(residents, dir_epoch)
    # A replica published for another step is not routed to.
    stale = 3 * k_slots + k_slots - 1  # the last replica of rank 3
    entries[3, k_slots - 1] = ref.dir_entry(dir_epoch + 2, int(residents[stale]))
    boards.set_directory(layer, dir_epoch, entries)
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, board_epoch, hists[rank])

    moved = torch.zeros(num_experts, dtype=torch.int64)
    splits = []
    for rank, rank_ids in enumerate(ids):
        cnt = _random_counts(topo.num_physical, seed=rank)
        routed, cnt_out, split, workspace = _route_dp(
            rank_ids,
            boards,
            cnt,
            rank=rank,
            layer=layer,
            board_epoch=board_epoch,
            dir_epoch=dir_epoch,
        )
        expected = ref.route_dp(
            rank_ids,
            hists,
            entries,
            cnt,
            rank=rank,
            dir_epoch=dir_epoch,
            block_m=DP_BLOCK_M,
            min_quota=DP_MIN_QUOTA,
        )
        assert expected.split is not None

        assert torch.equal(routed, expected.ids)
        assert torch.equal(cnt_out, expected.cnt_row)
        assert torch.equal(workspace[:num_experts], expected.split_exact)
        _assert_split_close(split, expected.split_row)
        _assert_workspace_restored(workspace, num_experts)
        published = boards.hist_row(rank, layer, board_epoch).cpu()
        assert torch.equal(published, hists[rank].to(torch.int32))
        assert boards.epoch(rank, layer) == board_epoch

        flat_in = rank_ids.reshape(-1).to(torch.int64)
        flat_out = routed.reshape(-1).to(torch.int64)
        valid = (flat_in >= 0) & (flat_in < num_experts)
        homes = topo.home_slots()[flat_in.clamp(0, num_experts - 1)]
        to_replica = valid & (flat_out != homes)
        moved += torch.bincount(flat_in[to_replica], minlength=num_experts)
        splits.append(split)

    assert expected.split is not None
    assert torch.equal(moved, expected.split.global_moves)
    assert expected.split.global_moves.any()
    assert all(torch.equal(split, splits[0]) for split in splits)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_route_dp_routes_home_when_a_peer_times_out(k_slots):
    """If a peer does not publish within the timeout, the layer routes home
    and its counts are dropped instead of waiting forever."""
    num_experts, num_layers, layer, epoch = 256, 2, 0, 3
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    boards = _FakeBoards(num_layers, num_experts, k_slots)
    ids = _topk_ids(512, 8, num_experts, seed=30, num_padding=5)
    hist = ref.expert_histogram(ids, num_experts)
    hists = hist.expand(EP_SIZE, -1)
    entries = _directory(_hot_replicas(hist, k_slots), epoch)
    boards.set_directory(layer, epoch, entries)
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, epoch if rank != 6 else epoch - 1, hist)
    cnt = _random_counts(topo.num_physical, seed=31)

    routed, cnt_out, split, workspace = _route_dp(
        ids,
        boards,
        cnt,
        rank=0,
        layer=layer,
        board_epoch=epoch,
        dir_epoch=epoch,
        timeout_us=2000,
    )

    expected = ref.route_dp(
        ids,
        hists,
        entries,
        cnt,
        rank=0,
        dir_epoch=epoch,
        block_m=DP_BLOCK_M,
        min_quota=DP_MIN_QUOTA,
        peers_ready=False,
    )
    assert torch.equal(routed, expected.ids)
    assert torch.equal(cnt_out, expected.cnt_row)
    assert not split.any()
    assert not workspace[:num_experts].any()
    assert boards.epoch(0, layer) == epoch


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_route_dp_publishes_an_empty_batch(k_slots):
    """A rank without tokens still publishes an empty histogram, so its peers
    never wait for it, and it takes the global counts."""
    num_experts, num_layers, layer, epoch = 384, 2, 1, 5
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    boards = _FakeBoards(num_layers, num_experts, k_slots)
    hists = torch.stack(
        [_histogram(500, num_experts, seed=40 + rank) for rank in range(EP_SIZE)]
    )
    hists[2] = 0
    residents = _hot_replicas(hists.sum(0), k_slots)
    boards.set_directory(layer, epoch, _directory(residents, epoch))
    for rank in range(EP_SIZE):
        boards.publish(rank, layer, epoch, hists[rank])
    # Rank 2 last published two steps ago, into the same histogram buffer.
    boards.publish(2, layer, epoch - 2, torch.ones(num_experts, dtype=torch.int32))
    empty = torch.empty(0, 6, dtype=torch.int32)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32)

    _, cnt_out, _, workspace = _route_dp(
        empty, boards, cnt, rank=2, layer=layer, board_epoch=epoch, dir_epoch=epoch
    )

    assert boards.epoch(2, layer) == epoch
    assert not boards.hist_row(2, layer, epoch).any()
    assert torch.equal(cnt_out, ref.home_count_rows(hists.sum(0), EP_SIZE, k_slots))
    _assert_workspace_restored(workspace, num_experts)


class _PlannerState(NamedTuple):
    """The mutable tensors of ``plan_and_pull``, in op order."""

    cnt: torch.Tensor
    ema: torch.Tensor
    own_cur: torch.Tensor
    cur_all: torch.Tensor
    plan: torch.Tensor
    stats: torch.Tensor
    scratch: torch.Tensor
    own_dir: torch.Tensor

    @classmethod
    def initial(
        cls, num_layers: int, num_experts: int, rank: int, k_slots: int = 2
    ) -> "_PlannerState":
        """CPU state of a fresh runtime with ``k_slots`` replica slots per
        rank, with stale values in the count columns of the replica slots and
        in the scratch."""
        topo = ref.Topology(EP_SIZE, num_experts, k_slots)
        cur_all = ref.initial_cur_all(num_experts, EP_SIZE, k_slots)
        cur_all = cur_all.repeat(num_layers, 1)
        cnt = torch.full((num_layers, topo.num_physical), 99, dtype=torch.int32)
        cnt[:, topo.home_slots()] = 0
        return cls(
            cnt=cnt,
            ema=torch.zeros(num_layers, num_experts, dtype=torch.float32),
            own_cur=cur_all[:, k_slots * rank : k_slots * (rank + 1)].clone(),
            cur_all=cur_all,
            plan=torch.zeros(num_layers, 8, dtype=torch.int32),
            stats=torch.zeros(8, dtype=torch.int32),
            scratch=torch.full((num_layers,), 7, dtype=torch.int32),
            own_dir=torch.zeros(2, num_layers, k_slots, dtype=torch.int64),
        )

    @property
    def k_slots(self) -> int:
        return self.own_cur.shape[1]

    def to(self, device: str) -> "_PlannerState":
        return _PlannerState(*(t.to(device, copy=True) for t in self))

    def add_counts(self, hists: torch.Tensor) -> None:
        """Count a step's ``[NL, E]`` histograms at the home slots."""
        home = ref.Topology(EP_SIZE, hists.shape[1], self.k_slots).home_slots()
        self.cnt[:, home.to(self.cnt.device)] += hists.to(self.cnt)


class _PeerSlabs:
    """Every EP rank's per-layer expert slabs, on one GPU.

    Tensor ``t`` of rank ``r`` in layer ``l`` is an ``[LP, SLOT_BYTES[t]]``
    uint8 slab of random bytes. The pull copies home rows of other ranks'
    slabs into the replica rows of ``rank``'s slabs.
    """

    # The second slot size is not a multiple of 16 bytes.
    SLOT_BYTES = (4096, 1036)

    def __init__(
        self, num_layers: int, num_experts: int, rank: int, k_slots: int = 2
    ) -> None:
        topo = ref.Topology(EP_SIZE, num_experts, k_slots)
        generator = torch.Generator(device=DEVICE).manual_seed(0)
        self.rank = rank
        self.k_slots = k_slots
        self.experts_per_rank = topo.experts_per_rank
        self.slabs = [
            [
                [
                    torch.randint(
                        0,
                        256,
                        (topo.physical_slots_per_rank, nbytes),
                        dtype=torch.uint8,
                        device=DEVICE,
                        generator=generator,
                    )
                    for nbytes in self.SLOT_BYTES
                ]
                for _ in range(EP_SIZE)
            ]
            for _ in range(num_layers)
        ]
        eh = self.experts_per_rank
        self.mirror_ptrs = torch.tensor(
            [
                [[slab.data_ptr() for slab in tensors] for tensors in layer]
                for layer in self.slabs
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        self.dst_ptrs = torch.tensor(
            [
                [
                    [slab[eh + k].data_ptr() for slab in layer[rank]]
                    for k in range(k_slots)
                ]
                for layer in self.slabs
            ],
            dtype=torch.int64,
            device=DEVICE,
        )
        self.slot_nbytes = torch.tensor(
            self.SLOT_BYTES, dtype=torch.int64, device=DEVICE
        )

    def replica_rows(self) -> list[list[list[torch.Tensor]]]:
        """Snapshot of ``rank``'s replica rows, ``[layer][k][tensor]``."""
        eh = self.experts_per_rank
        return [
            [
                [slab[eh + k].clone() for slab in layer[self.rank]]
                for k in range(self.k_slots)
            ]
            for layer in self.slabs
        ]

    def assert_pulled(
        self, tasks: list[ref.PullTask], before: list[list[list[torch.Tensor]]]
    ) -> None:
        """Replica rows hold the pulled home rows; the others are untouched."""
        eh = self.experts_per_rank
        expected = [[list(rows) for rows in layer] for layer in before]
        for task in tasks:
            for t, slab in enumerate(self.slabs[task.layer][task.owner]):
                expected[task.layer][task.slot][t] = slab[task.row]
        for layer, rows in enumerate(expected):
            for k, tensors in enumerate(rows):
                for t, row in enumerate(tensors):
                    actual = self.slabs[layer][self.rank][t][eh + k]
                    assert torch.equal(actual, row), (layer, k, t)


def _plan_and_pull(
    state: _PlannerState,
    slabs: _PeerSlabs,
    *,
    rank: int,
    active_layers: int,
    next_dir_epoch: int,
    args: PlannerArgs,
) -> None:
    ops.plan_and_pull(
        *state,
        slabs.mirror_ptrs,
        slabs.dst_ptrs,
        slabs.slot_nbytes,
        rank,
        active_layers,
        next_dir_epoch,
        *args,
    )


def _step_histograms(step: int, num_layers: int, num_experts: int) -> torch.Tensor:
    """Per-layer histograms of 8192 tokens with top-8 routing. The expert
    popularity holds for two steps, then shifts."""
    return torch.stack(
        [
            _histogram(8192 * 8, num_experts, seed=1000 * (step // 2) + layer)
            for layer in range(num_layers)
        ]
    )


def _check_plan_matches_reference(
    num_experts: int, args: PlannerArgs, num_steps: int, k_slots: int
) -> None:
    num_layers, rank = 4, 3
    active_layers = num_layers - 1
    expected = _PlannerState.initial(num_layers, num_experts, rank, k_slots)
    actual = expected.to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, rank, k_slots)
    moved = False
    for step in range(num_steps):
        hists = _step_histograms(step, num_layers, num_experts)
        expected.add_counts(hists)
        actual.add_counts(hists)
        before = slabs.replica_rows()
        residents = expected.cur_all.clone()

        _plan_and_pull(
            actual,
            slabs,
            rank=rank,
            active_layers=active_layers,
            next_dir_epoch=step + 1,
            args=args,
        )

        tasks = ref.plan_and_pull(
            *expected,
            rank=rank,
            active_layers=active_layers,
            next_dir_epoch=step + 1,
            **args._asdict(),
        )
        for name, want, got in zip(_PlannerState._fields, expected, actual):
            assert torch.equal(got.cpu(), want), f"{name} differs at step {step}"
        slabs.assert_pulled(tasks, before)
        moved = moved or not torch.equal(expected.cur_all, residents)
    # Whether this rank pulls a replica depends on the data; any move counts.
    assert moved, "the planner moved no replica"


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_matches_reference_from_a_fresh_forecast(
    num_experts, mode, k_slots
):
    """Without a forecast the planner's histogram cosine is zero, so the whole
    plan, including the cosine-scaled swap cost, is exact."""
    _check_plan_matches_reference(
        num_experts, PLANNER_ARGS[mode], num_steps=1, k_slots=k_slots
    )


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_matches_reference_over_steps(num_experts, mode, k_slots):
    """Without decay and with a constant swap cost the cosine cannot change
    the plan, so chained steps, where replicas persist and move again, stay
    exact."""
    args = PLANNER_ARGS[mode]
    args = args._replace(ema_decay=0.0, swap_cost=args.swap_cost_floor)
    _check_plan_matches_reference(num_experts, args, num_steps=5, k_slots=k_slots)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize(("mode", "num_experts"), MODE_NUM_EXPERTS)
def test_plan_and_pull_invariants(num_experts, mode, k_slots):
    """With the PLANNER_ARGS settings over chained steps, each balanced layer
    consumes its counts, follows the forecast update and re-places at most
    four replicas, at most two of them from one source rank, never onto an
    expert's home rank and never as a second replica of an expert; the plan,
    the published directory and the pulled bytes follow the new replicas."""
    args = PLANNER_ARGS[mode]
    num_layers, rank = 4, 5
    active = num_layers - 1
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    eh = topo.experts_per_rank
    home = topo.home_slots()
    is_home = torch.zeros(topo.num_physical, dtype=torch.bool)
    is_home[home] = True
    state = _PlannerState.initial(num_layers, num_experts, rank, k_slots).to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, rank, k_slots)
    for step in range(5):
        state.add_counts(_step_histograms(step, num_layers, num_experts))
        old = state.to("cpu")
        before = slabs.replica_rows()
        epoch = step + 1

        _plan_and_pull(
            state,
            slabs,
            rank=rank,
            active_layers=active,
            next_dir_epoch=epoch,
            args=args,
        )

        new = state.to("cpu")
        kept = 0
        for name in ("cnt", "ema", "own_cur", "cur_all", "plan", "scratch"):
            assert torch.equal(getattr(new, name)[active:], getattr(old, name)[active:])
        assert not new.cnt[:active, home].any()
        assert torch.equal(new.cnt[:, ~is_home], old.cnt[:, ~is_home])
        assert not new.scratch[:active].any()
        assert torch.equal(new.own_dir[(epoch & 1) ^ 1], old.own_dir[(epoch & 1) ^ 1])
        for layer in range(active):
            forecast = ref.forecast(
                old.cnt[layer, home].to(torch.int64), old.ema[layer], args.ema_decay
            )
            torch.testing.assert_close(
                new.ema[layer], forecast.ema, rtol=1e-5, atol=1e-5
            )

            row = new.cur_all[layer].tolist()
            old_row = old.cur_all[layer].tolist()
            changed = [q for q in range(topo.num_replica_slots) if row[q] != old_row[q]]
            sources = [row[q] // eh for q in changed]
            assert len(changed) <= 4
            assert all(sources.count(src) <= 2 for src in sources)
            assert all(row[q] // eh != q // k_slots for q in changed)
            replicated = [
                e
                for q, e in enumerate(row)
                if 0 <= e < num_experts and e // eh != q // k_slots
            ]
            assert len(replicated) == len(set(replicated))
            kept += not changed

            for k in range(k_slots):
                want = row[k_slots * rank + k]
                have = int(old.own_cur[layer, k])
                plan = new.plan[layer, 4 * k : 4 * k + 4].tolist()
                assert plan == [want, int(want != have), want // eh, want % eh]
                assert int(new.own_cur[layer, k]) == want
                entry = int(new.own_dir[epoch & 1, layer, k])
                assert entry == ref.dir_entry(epoch, want)

        stats = (new.stats - old.stats).tolist()
        assert stats[0] == active
        assert stats[1] == kept
        assert stats[3] == k_slots * active
        assert stats[2] + stats[4] == k_slots * active
        assert stats[5:] == [0, 0, 0]
        slabs.assert_pulled(ref.pull_tasks(new.plan, active, k_slots), before)


def _plan_and_pull_decode(
    state: _PlannerState,
    slabs: _PeerSlabs,
    split: torch.Tensor,
    *,
    rank: int,
    next_dir_epoch: int = 1,
    active_weight: float = 0.0,
    window_steps: int = 32,
) -> None:
    ops.plan_and_pull_decode(
        state.cnt,
        state.ema,
        state.own_cur,
        state.cur_all,
        split,
        state.plan,
        state.stats,
        state.scratch,
        state.own_dir,
        slabs.mirror_ptrs,
        slabs.dst_ptrs,
        slabs.slot_nbytes,
        rank,
        state.cnt.shape[0],
        next_dir_epoch,
        1,  # min_quota
        0,  # swap_cost
        0,  # swap_cost_floor
        0.35,
        active_weight,
        window_steps,
    )


def _moved_experts(cur_all: torch.Tensor, num_experts: int) -> set[int]:
    """Experts that some replica holds on a rank other than their own."""
    eh = num_experts // EP_SIZE
    k_slots = cur_all.shape[1] // EP_SIZE
    return {
        e
        for row in cur_all.tolist()
        for q, e in enumerate(row)
        if 0 <= e < num_experts and e // eh != q // k_slots
    }


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", TP_NUM_EXPERTS)
def test_plan_and_pull_decode_moves_whole_experts(num_experts, k_slots):
    """A decode re-plan relieves the loaded rank with whole experts: each split
    entry sends all tokens of an expert to a replica that now holds it, from
    the expert's home slot, and the replica rows hold the owners' weights. The
    hot experts live on rank 3, where an expert's home slot differs from its
    id, so an entry written at the expert id would land on another slot. This
    rank, which takes a hot expert, stamps its new replicas in its directory
    under the new epoch."""
    num_layers, rank, dir_epoch = 2, 1, 4
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    state = _PlannerState.initial(num_layers, num_experts, rank, k_slots)
    hists = torch.full((num_layers, num_experts), 2, dtype=torch.int64)
    first_hot = 3 * (num_experts // EP_SIZE)
    hot = set(range(first_hot, first_hot + 12))
    hists[:, first_hot : first_hot + 12] = 300
    state.add_counts(hists)
    dev = state.to(DEVICE)
    split = torch.full_like(dev.cnt, 0x5A5A)
    slabs = _PeerSlabs(num_layers, num_experts, rank, k_slots)
    before = slabs.replica_rows()

    _plan_and_pull_decode(dev, slabs, split, rank=rank, next_dir_epoch=dir_epoch)

    own_cur = dev.own_cur.cpu()
    own_dir = dev.own_dir.cpu()
    assert not torch.equal(own_cur, state.own_cur)
    assert torch.equal(own_dir[dir_epoch & 1], _dir_words(own_cur, dir_epoch))
    assert not own_dir[(dir_epoch & 1) ^ 1].any()
    assert not dev.cnt.cpu()[:, topo.home_slots()].any()
    cur_all = dev.cur_all.cpu()
    split_cpu = split.cpu().to(torch.int64)
    replica_slots = [topo.replica_slot(q) for q in range(topo.num_replica_slots)]
    assert not split_cpu[:, replica_slots].any()
    moved = set()
    for layer in range(num_layers):
        held = _slot_experts(cur_all[layer], num_experts)
        for expert, slot in enumerate(topo.home_slots().tolist()):
            entry = int(split_cpu[layer, slot])
            if entry:
                assert entry >> ref.ALT_BITS == ref.THR_ONE
                assert int(held[entry & 1023]) == expert
                moved.add(expert)
    assert moved and moved <= hot
    slabs.assert_pulled(ref.pull_tasks(dev.plan.cpu(), num_layers, k_slots), before)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
def test_plan_and_pull_decode_charges_active_experts(k_slots):
    """With equal token loads, only the active-expert cost makes the rank that
    spreads its tokens over many experts the straggler."""
    num_experts, num_layers, rank = 256, 1, 0
    eh = num_experts // EP_SIZE
    hists = torch.zeros(num_layers, num_experts, dtype=torch.int64)
    hists[:, :16] = 32
    for r in range(1, EP_SIZE):
        hists[:, r * eh + 5] = 512
    moved = {}
    for weight in (0.0, 10.0):
        state = _PlannerState.initial(num_layers, num_experts, rank, k_slots)
        state.add_counts(hists)
        dev = state.to(DEVICE)
        split = torch.zeros_like(dev.cnt)
        slabs = _PeerSlabs(num_layers, num_experts, rank, k_slots)
        _plan_and_pull_decode(dev, slabs, split, rank=rank, active_weight=weight)
        moved[weight] = _moved_experts(dev.cur_all.cpu(), num_experts)

    assert not moved[0.0]
    assert moved[10.0] and all(e < 16 for e in moved[10.0])


def _capture_refusal_calls(
    num_experts: int,
) -> tuple[dict[str, Callable[[], None]], list[torch.Tensor]]:
    """One valid call of each op that must refuse capture, and the tensors
    it would modify."""
    num_layers = 2
    topo = ref.Topology(EP_SIZE, num_experts)
    ids = _on_device(_topk_ids(64, 8, num_experts, seed=50))
    cur_all = _hot_replicas(
        _histogram(512, num_experts, seed=51), topo.replica_slots_per_rank
    ).to(DEVICE)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)
    split = torch.zeros_like(cnt)
    workspace = _workspace(num_experts)
    boards = _FakeBoards(num_layers, num_experts)
    state = _PlannerState.initial(num_layers, num_experts, 0).to(DEVICE)
    slabs = _PeerSlabs(num_layers, num_experts, 0)
    calls = {
        "route_tp": lambda: ops.route_tp(
            ids, cur_all, cnt, workspace, TP_BLOCK_M, True
        ),
        "route_dp": lambda: ops.route_dp(
            ids,
            boards.ptrs,
            split,
            cnt,
            workspace,
            0,
            0,
            num_layers,
            1,
            1,
            DP_BLOCK_M,
            DP_MIN_QUOTA,
            DP_TIMEOUT_US,
        ),
        "plan_and_pull": lambda: _plan_and_pull(
            state,
            slabs,
            rank=0,
            active_layers=num_layers,
            next_dir_epoch=1,
            args=PLANNER_ARGS["tp"],
        ),
        "plan_and_pull_decode": lambda: _plan_and_pull_decode(
            state, slabs, split.expand(num_layers, -1).contiguous(), rank=0
        ),
    }
    return calls, [ids, cnt, split, workspace, boards.words, *state]


@pytest.mark.parametrize(
    "op",
    [
        "route_tp",
        "route_dp",
        "plan_and_pull",
        "plan_and_pull_decode",
    ],
)
def test_balancing_ops_refuse_cuda_graph_capture(op):
    """The balancing ops take per-launch host values (a barrier generation or
    epochs) that a replayed graph would repeat, so they raise under capture
    and leave their tensors untouched."""
    calls, tensors = _capture_refusal_calls(256)
    snapshot = [t.clone() for t in tensors]
    graph = torch.cuda.CUDAGraph()

    with pytest.raises(RuntimeError), torch.cuda.graph(graph):
        calls[op]()

    for before, after in zip(snapshot, tensors):
        assert torch.equal(before, after)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_decode_routes_replay_in_cuda_graph(k_slots, dtype):
    """Decode steps capture route_home and route_tp_decode into CUDA graphs,
    and each replay must route the ids of that step; route_tp_decode also
    counts them."""
    num_experts, num_tokens, top_k, weight = 256, 32, 8, 100
    topo = ref.Topology(EP_SIZE, num_experts, k_slots)
    home_map = ref.home_slot_map(num_experts, EP_SIZE, k_slots)
    cur_all = _hot_replicas(_histogram(4096, num_experts, seed=64), k_slots)
    home_map_dev = home_map.to(DEVICE)
    cur_all_dev = cur_all.to(DEVICE)
    static_ids = torch.zeros(num_tokens, top_k, dtype=dtype, device=DEVICE)
    home_ids = torch.empty_like(static_ids)
    tp_ids = torch.empty_like(static_ids)
    tp_cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)

    def route() -> None:
        home_ids.copy_(static_ids)
        ops.route_home(home_ids, home_map_dev)
        tp_ids.copy_(static_ids)
        ops.route_tp_decode(tp_ids, cur_all_dev, tp_cnt, weight)

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route()

    for seed in (61, 62):
        ids = _topk_ids(
            num_tokens, top_k, num_experts, seed=seed, dtype=dtype, num_padding=3
        )
        static_ids.copy_(ids)
        tp_cnt.zero_()
        graph.replay()

        zeros = torch.zeros_like(tp_cnt, device="cpu")
        assert torch.equal(home_ids.cpu(), ref.route_home(ids, home_map))
        expected_ids, expected_cnt = ref.route_tp_decode(
            ids, cur_all, zeros, weight, replica_slots_per_rank=k_slots
        )
        assert torch.equal(tp_ids.cpu(), expected_ids)
        assert torch.equal(tp_cnt.cpu(), expected_cnt)


def _ep_config(
    dp_size: int, all2all_backend: str, sp_size: int = 1
) -> FusedMoEParallelConfig:
    """The MoE parallel config of EP rank 0 of eight tensor-parallel
    (``dp_size`` 1) or data-parallel EP ranks, as
    ``FusedMoEParallelConfig.make`` builds it."""
    return FusedMoEParallelConfig(
        tp_size=1,
        pcp_size=1,
        dp_size=dp_size,
        ep_size=EP_SIZE,
        tp_rank=0,
        pcp_rank=0,
        dp_rank=0,
        ep_rank=0,
        sp_size=sp_size,
        use_ep=True,
        all2all_backend=all2all_backend,
        enable_eplb=True,
    )


TP_EP = _ep_config(1, "allgather_reducescatter")
DP_EP = _ep_config(EP_SIZE, "allgather_reducescatter")


def _import_class(path: str, package: str | None = None) -> type:
    """Import the class at the dotted ``path``, skipping the test if its
    module needs the optional ``package`` and it is not installed."""
    if package is not None:
        pytest.importorskip(package)
    module, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module), name)


@pytest.mark.parametrize(
    ("prepare_finalize", "experts", "parallel_config"),
    [
        # Inkling: tensor-parallel EP with DeepGEMM experts.
        pytest.param(
            MoEPrepareAndFinalizeNoDPEPModular,
            TritonOrDeepGemmExperts,
            TP_EP,
            id="tp-triton_or_deep_gemm",
        ),
        pytest.param(
            MoEPrepareAndFinalizeNoDPEPModular,
            DeepGemmExperts,
            TP_EP,
            id="tp-deep_gemm",
        ),
        pytest.param(
            MoEPrepareAndFinalizeNoDPEPModular, TritonExperts, TP_EP, id="tp-triton"
        ),
        # Hy-4: data-parallel EP with allgather_reducescatter and DeepGEMM.
        pytest.param(
            MoEPrepareAndFinalizeNaiveDPEPModular,
            TritonOrDeepGemmExperts,
            DP_EP,
            id="dp-triton_or_deep_gemm",
        ),
        pytest.param(
            MoEPrepareAndFinalizeNaiveDPEPModular,
            DeepGemmExperts,
            DP_EP,
            id="dp-deep_gemm",
        ),
        pytest.param(
            MoEPrepareAndFinalizeNaiveDPEPModular, TritonExperts, DP_EP, id="dp-triton"
        ),
    ],
)
def test_broadcast_kernels_take_logical_decode_ids(
    prepare_finalize, experts, parallel_config
):
    """These kernels hand every EP rank every token, and DeepGEMM and Triton
    experts keep each rank's own by looking the expert map up by expert id, so
    the layers take logical ids with the logical expert map on decode steps."""
    assert logical_decode_blocker(prepare_finalize, experts, parallel_config) is None


_PREPARE_FINALIZE = "vllm.model_executor.layers.fused_moe.prepare_finalize"
# Every other prepare and finalize stage, with the optional package its module
# needs: the all-to-all stages send each token to the ranks of its physical
# slots, and PassThroughPrepareAndFinalize subclasses
# MoEPrepareAndFinalizeNoDPEPModular but leaves the dispatch to its experts.
OTHER_PREPARE_FINALIZE = [
    ("deepep_ht.DeepEPHTPrepareAndFinalize", "deep_ep"),
    ("deepep_ll.DeepEPLLPrepareAndFinalize", "deep_ep"),
    ("deepep_v2.DeepEPV2PrepareAndFinalize", "deep_ep"),
    ("moonep.MoonEPPrepareAndFinalize", None),
    ("mori.MoriPrepareAndFinalize", "mori"),
    ("mori_epv2.MoriEPv2PrepareAndFinalize", None),
    ("nixl_ep.NixlEPPrepareAndFinalize", "nixl_ep"),
    ("flashinfer_nvlink_one_sided.FlashInferNVLinkOneSidedPrepareAndFinalize", None),
    ("flashinfer_nvlink_two_sided.FlashInferNVLinkTwoSidedPrepareAndFinalize", None),
    ("passthrough.PassThroughPrepareAndFinalize", None),
    ("batched.BatchedPrepareAndFinalize", None),
    ("no_dp_ep.MoEPrepareAndFinalizeNoDPEPMonolithic", None),
    ("naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPMonolithic", None),
]


@pytest.mark.parametrize("parallel_config", [TP_EP, DP_EP], ids=["tp", "dp"])
@pytest.mark.parametrize(
    ("path", "package"),
    OTHER_PREPARE_FINALIZE,
    ids=[path.split(".")[1] for path, _ in OTHER_PREPARE_FINALIZE],
)
def test_other_prepare_finalize_stages_keep_physical_decode_ids(
    path, package, parallel_config
):
    """Only the two broadcast stages, compared by exact class, let a layer
    take logical ids: every other stage keeps physical ids, even under the
    parallel configs that let the broadcast stages through."""
    prepare_finalize = _import_class(f"{_PREPARE_FINALIZE}.{path}", package)
    reason = logical_decode_blocker(prepare_finalize, TritonExperts, parallel_config)
    assert reason is not None and prepare_finalize.__name__ in reason


# The all2all backends other than allgather_reducescatter; ParallelConfig
# replaces the removed "naive" and "pplx" with allgather_reducescatter.
DISPATCHING_BACKENDS = [
    backend
    for backend in get_args(All2AllBackend)
    if backend not in ("allgather_reducescatter", "naive", "pplx")
]


@pytest.mark.parametrize("backend", DISPATCHING_BACKENDS)
def test_dispatching_backends_keep_physical_decode_ids(backend):
    """With data-parallel EP, only allgather_reducescatter hands every EP
    rank every token."""
    reason = logical_decode_blocker(
        MoEPrepareAndFinalizeNaiveDPEPModular,
        TritonExperts,
        _ep_config(EP_SIZE, backend),
    )
    assert reason is not None and f"all2all_backend={backend}" in reason


@pytest.mark.parametrize(
    ("prepare_finalize", "parallel_config"),
    [
        pytest.param(MoEPrepareAndFinalizeNoDPEPModular, DP_EP, id="no_dp_ep-dp"),
        pytest.param(
            MoEPrepareAndFinalizeNoDPEPModular,
            _ep_config(1, "passthrough"),
            id="no_dp_ep-passthrough",
        ),
        pytest.param(
            MoEPrepareAndFinalizeNaiveDPEPModular,
            _ep_config(EP_SIZE, "allgather_reducescatter", sp_size=2),
            id="naive_dp_ep-sequence_parallel",
        ),
    ],
)
def test_broadcast_stages_need_a_broadcast_config(prepare_finalize, parallel_config):
    """MoEPrepareAndFinalizeNoDPEPModular hands every EP rank every token only
    without data parallelism and without a passthrough backend, and
    MoEPrepareAndFinalizeNaiveDPEPModular only without sequence parallelism."""
    reason = logical_decode_blocker(prepare_finalize, TritonExperts, parallel_config)
    assert reason is not None and prepare_finalize.__name__ in reason


_EXPERTS = "vllm.model_executor.layers.fused_moe.experts"
# Experts other than exactly DeepGemmExperts, TritonExperts and
# TritonOrDeepGemmExperts, including subclasses of TritonExperts
# (TritonWNA16Experts, AiterMxfp8Experts), another fallback pair
# (TritonOrCutlassExperts) and experts that consume the expert mask (the AITER
# ones).
OTHER_EXPERTS = [
    "triton_moe.TritonWNA16Experts",
    "triton_cutlass_moe.TritonOrCutlassExperts",
    "deep_gemm_moe.DeepGemmFP4Experts",
    "flashinfer_cutlass_moe.FlashInferExperts",
    "trtllm_fp8_moe.TrtLlmFp8ExpertsModular",
    "trtllm_nvfp4_moe.TrtLlmNvFp4ExpertsModular",
    "cutlass_moe.CutlassExpertsFp8",
    "fused_batched_moe.BatchedTritonExperts",
    "rocm_aiter_moe.AiterExperts",
    "aiter_mxfp8_moe.AiterMxfp8Experts",
]


@pytest.mark.parametrize(
    ("prepare_finalize", "parallel_config"),
    [
        (MoEPrepareAndFinalizeNoDPEPModular, TP_EP),
        (MoEPrepareAndFinalizeNaiveDPEPModular, DP_EP),
    ],
    ids=["tp", "dp"],
)
@pytest.mark.parametrize(
    "path", OTHER_EXPERTS, ids=[path.split(".")[1] for path in OTHER_EXPERTS]
)
def test_other_experts_keep_physical_decode_ids(
    path, prepare_finalize, parallel_config
):
    """Only DeepGEMM and Triton experts, compared by exact class, are known
    to look the expert map up by expert id."""
    experts = _import_class(f"{_EXPERTS}.{path}")
    reason = logical_decode_blocker(prepare_finalize, experts, parallel_config)
    assert reason is not None and experts.__name__ in reason


def test_mega_moe_layers_keep_physical_decode_ids():
    """deep_gemm_mega_moe dispatches the tokens itself, by physical id."""
    layer = object.__new__(DeepGemmMegaMoEExperts)
    reason = layer_logical_decode_blocker(layer)
    assert reason == "deep_gemm_mega_moe dispatches by physical id"


def test_uninspectable_layers_keep_physical_decode_ids():
    """Every EP rank must reach the collective that agrees on the layers, so
    a layer whose MoE kernel cannot be inspected keeps physical ids instead
    of raising."""
    reason = layer_logical_decode_blocker(torch.nn.Module())
    assert reason is not None and "could not be inspected" in reason


def _route_home_on_cpu(topk_ids: torch.Tensor, home_map: torch.Tensor) -> None:
    topk_ids.copy_(ref.route_home(topk_ids, home_map))


def _home_route_runtime(
    topology: PclbTopology,
    rank: int,
    *,
    decode_layers: int = 0,
    device: str = DEVICE,
) -> PclbRuntime:
    """A tensor-parallel PclbRuntime of EP rank ``rank`` that balances no
    layer on prefill steps and re-places the replicas of the first
    ``decode_layers`` on decode steps. It holds only the state that routing
    and the start-up checks read, since the real constructor needs eight EP
    ranks. On the CPU, where the PCLB ops do not run, it routes home with the
    reference."""
    num_layers = topology.num_layers
    runtime = object.__new__(PclbRuntime)
    runtime.topology = topology
    runtime._rank = rank
    runtime.home_map = torch.tensor(
        topology.home_slot_map(), dtype=torch.int32, device=device
    )
    runtime.logical_expert_map = torch.tensor(
        topology.logical_expert_map(rank), dtype=torch.int32, device=device
    )
    runtime.cur_all = torch.tensor(
        [topology.initial_replica_residents()] * num_layers,
        dtype=torch.int32,
        device=device,
    )
    runtime.cnt = torch.zeros(
        num_layers, topology.num_physical, dtype=torch.int32, device=device
    )
    runtime.cur_all_rows = list(runtime.cur_all.unbind(0))
    runtime.cnt_rows = list(runtime.cnt.unbind(0))
    runtime._route_home = (
        _route_home_on_cpu
        if device == "cpu"
        else torch.ops._moe_C.pclb_route_home.default
    )
    runtime._route_tp_decode = torch.ops._moe_C.pclb_route_tp_decode.default
    runtime._active_layers = 0
    runtime._decode_layers = decode_layers
    runtime._decode_active_tokens = 0
    runtime._step_active = False
    runtime._nvtx = False
    return runtime


def _physical_expert_map(
    topology: PclbTopology,
    rank: int,
    *,
    num_slots: int | None = None,
    device: str = DEVICE,
) -> torch.Tensor:
    """The expert map of EP rank ``rank``'s routed experts, over the PCLB
    slots or ``num_slots`` physical experts."""
    num_slots = topology.num_physical if num_slots is None else num_slots
    _, expert_map, _ = determine_expert_map(EP_SIZE, rank, num_slots)
    assert expert_map is not None
    return expert_map.to(device)


class _RoutedExperts(torch.nn.Module):
    """What PCLB reads of a layer's RoutedExperts: its EP expert map, which
    RoutedExperts registers as a non-persistent buffer and reads back from
    ``_buffers``, its fused shared experts and its modular MoE kernel, which
    broadcasts the tokens to Triton experts."""

    def __init__(
        self,
        expert_map: torch.Tensor,
        *,
        num_fused_shared_experts: int = 0,
        persistent: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("_expert_map", expert_map, persistent=persistent)
        self.global_num_experts = expert_map.numel()
        self.expert_map_manager = SimpleNamespace(
            num_fused_shared_experts=num_fused_shared_experts
        )
        self.quant_method = SimpleNamespace(
            moe_kernel=modular_triton_fused_moe(
                make_dummy_moe_config(), FUSED_MOE_UNQUANTIZED_CONFIG
            )
        )

    @property
    def expert_map(self) -> torch.Tensor | None:
        return self._buffers["_expert_map"]


def _moe_layer(
    routed_experts: _RoutedExperts,
    parallel_config: FusedMoEParallelConfig = TP_EP,
) -> SimpleNamespace:
    """What PCLB reads of a MoERunner: its routed experts, its MoE config and
    its EPLB state."""
    return SimpleNamespace(
        routed_experts=routed_experts,
        moe_config=replace(
            make_dummy_moe_config(), moe_parallel_config=parallel_config
        ),
        eplb_state=EplbLayerState(),
    )


def _cpu_moe_layer(topology: PclbTopology, rank: int) -> SimpleNamespace:
    """A tensor-parallel EP layer of EP rank ``rank`` that can take logical
    ids, on the CPU."""
    expert_map = _physical_expert_map(topology, rank, device="cpu")
    return _moe_layer(_RoutedExperts(expert_map))


@pytest.fixture
def ep_group() -> Iterator[GroupCoordinator]:
    """A one-rank gloo EP group for the collective that agrees on the
    layers."""
    torch.distributed.init_process_group(
        "gloo", store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    try:
        yield GroupCoordinator(
            group_ranks=[[0]],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_device_communicator=False,
            group_name="pclb_test",
        )
    finally:
        torch.distributed.destroy_process_group()


def test_broadcast_layers_take_logical_decode_ids():
    """The gate inspects the stages of a layer's modular MoE kernel by class:
    a tensor-parallel EP layer whose kernel broadcasts the tokens to Triton
    experts takes logical ids."""
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=256, num_layers=1)
    assert layer_logical_decode_blocker(_cpu_moe_layer(topology, 0)) is None


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS_PER_RANK)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_pclb_expert_maps_take_logical_decode_ids(num_experts, rank, k_slots):
    """The routed experts' own expert map over the PCLB slots maps the home
    slot of each expert to the local slot that the logical expert map gives
    the expert, so their layer can take logical ids."""
    topology = PclbTopology(
        ep_size=EP_SIZE,
        num_experts=num_experts,
        num_layers=1,
        replica_slots_per_rank=k_slots,
    )
    runtime = _home_route_runtime(topology, rank, device="cpu")
    assert runtime._expert_map_blocker(_cpu_moe_layer(topology, rank)) is None


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("another_rank", "does not follow the PCLB layout"),
        ("int64", "does not cover the PCLB expert slots"),
        ("without_replica_slots", "does not cover the PCLB expert slots"),
        ("fused_shared_experts", "fused shared experts"),
        ("persistent", "non-persistent"),
        ("uninspectable", "could not be inspected"),
    ],
)
def test_other_expert_maps_keep_physical_decode_ids(case, reason):
    """The logical expert map stands in only for an int32 expert map over the
    PCLB slots without fused shared experts that maps each expert's home slot
    to the slot it gives the expert, and only if the map is non-persistent: a
    weight reload would copy a persistent one into the shared logical expert
    map. A layer that cannot be inspected keeps physical ids instead of
    raising before the collective that agrees on the layers."""
    rank = 3
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=256, num_layers=1)
    runtime = _home_route_runtime(topology, rank, device="cpu")
    expert_map = _physical_expert_map(topology, rank, device="cpu")
    layers: dict[str, Callable[[], object]] = {
        "another_rank": lambda: _moe_layer(
            _RoutedExperts(_physical_expert_map(topology, rank + 1, device="cpu"))
        ),
        "int64": lambda: _moe_layer(_RoutedExperts(expert_map.long())),
        "without_replica_slots": lambda: _moe_layer(
            _RoutedExperts(
                _physical_expert_map(
                    topology, rank, num_slots=topology.num_experts, device="cpu"
                )
            )
        ),
        "fused_shared_experts": lambda: _moe_layer(
            _RoutedExperts(expert_map, num_fused_shared_experts=1)
        ),
        "persistent": lambda: _moe_layer(_RoutedExperts(expert_map, persistent=True)),
        "uninspectable": torch.nn.Module,
    }

    blocker = runtime._expert_map_blocker(layers[case]())

    assert blocker is not None and reason in blocker


def test_ep_ranks_agree_on_the_logical_decode_layers(ep_group, caplog_vllm):
    """A layer takes logical ids on decode steps if its MoE kernel and its
    expert map allow them on every EP rank, unless decode steps re-place its
    replicas. EP rank 0 logs how many layers take them."""
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=256, num_layers=4)
    runtime = _home_route_runtime(topology, 0, decode_layers=1, device="cpu")
    expert_map = _physical_expert_map(topology, 0, device="cpu")
    layers = [
        _cpu_moe_layer(topology, 0),
        _cpu_moe_layer(topology, 0),
        _moe_layer(_RoutedExperts(expert_map), DP_EP),
        _moe_layer(_RoutedExperts(expert_map.long())),
    ]

    logical = runtime._agree_on_logical_decode(layers, ep_group)

    assert logical == [False, True, False, False]
    assert "1 of 4 MoE layers" in caplog_vllm.text


def test_attach_hands_logical_decode_layers_their_experts_buffers():
    """PclbRuntime.attach hands a layer that takes logical ids on decode steps
    the buffers of its routed experts, so its decode steps keep the ids and
    point the experts at the logical expert map. The other layer routes home,
    and its experts keep their own map."""
    num_experts, rank = 256, 3
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=num_experts, num_layers=2)
    runtime = _home_route_runtime(topology, rank, device="cpu")
    runtime.logical_decode_layers = [False, True]
    layers = [_cpu_moe_layer(topology, rank) for _ in range(2)]
    physical_maps = [layer.routed_experts.expert_map for layer in layers]
    ids = _topk_ids(16, 8, num_experts, seed=14)
    logical_ids = ids.clone()

    runtime.attach(SimpleNamespace(moe_layers=layers))

    home_ids = layers[0].eplb_state.pclb.map_ids(ids.clone())
    assert layers[1].eplb_state.pclb.map_ids(logical_ids) is logical_ids
    home_map = ref.home_slot_map(num_experts, EP_SIZE)
    assert torch.equal(home_ids, ref.route_home(ids, home_map))
    assert layers[0].routed_experts.expert_map is physical_maps[0]
    assert torch.equal(logical_ids, ids)
    assert layers[1].routed_experts.expert_map is runtime.logical_expert_map


MOE_TOKENS = 64
MOE_TOP_K = 8
MOE_HIDDEN = 256
MOE_INTERMEDIATE = 128
# The last rows of a decode batch are CUDA graph or data-parallel padding.
MOE_PADDING_ROWS = 8
FP8_BLOCK = [128, 128]
# Triton experts on bf16 weights and DeepGEMM experts on 128x128-block FP8
# weights take logical ids.
MOE_EXPERTS = [
    pytest.param(False, id="triton"),
    pytest.param(
        True,
        id="deep_gemm",
        marks=pytest.mark.skipif(
            not is_deep_gemm_supported(), reason="Requires DeepGEMM"
        ),
    ),
]


def _decode_topk_ids(num_experts: int, seed: int) -> torch.Tensor:
    """Top-k ids of a decode batch whose padding rows hold -1, as the routers
    write them under VLLM_MOE_SKIP_PADDING."""
    ids = _topk_ids(MOE_TOKENS, MOE_TOP_K, num_experts, seed=seed)
    # Not E: physical_map[E] is a real slot, logical_map[E] is -1; no router emits E.
    ids[-MOE_PADDING_ROWS:] = -1
    return ids


def _block_fp8(weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """128x128-block FP8 ``[E, N, K]`` expert weights and their scales, in
    powers of two for DeepGEMM's UE8M0 scales."""
    blocks = [per_block_cast_to_fp8(w, FP8_BLOCK, use_ue8m0=True) for w in weights]
    return torch.stack([w for w, _ in blocks]), torch.stack([s for _, s in blocks])


def _rank_experts(topology: PclbTopology, rank: int) -> torch.Tensor:
    """The experts in EP rank ``rank``'s slots: its home experts, then the
    initial experts of its replica slots."""
    eh = topology.experts_per_rank
    residents = topology.initial_replica_residents()
    k_slots = topology.replica_slots_per_rank
    replicas = residents[k_slots * rank : k_slots * (rank + 1)]
    experts = [*range(rank * eh, (rank + 1) * eh), *replicas]
    return torch.tensor(experts, device=DEVICE)


class _MoEInputs(NamedTuple):
    """Weights of every logical expert of a MoE layer, bf16 or 128x128-block
    FP8 with their scales, and the hidden states and float32 top-k weights
    of its tokens."""

    w1: torch.Tensor
    w2: torch.Tensor
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    w1_scale: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None

    @classmethod
    def random(
        cls, num_experts: int, seed: int, *, deep_gemm: bool = False
    ) -> "_MoEInputs":
        """Random inputs, with FP8 weights for DeepGEMM if ``deep_gemm``."""
        generator = torch.Generator(device=DEVICE).manual_seed(seed)

        def randn(*shape: int) -> torch.Tensor:
            values = torch.randn(
                shape, generator=generator, device=DEVICE, dtype=torch.bfloat16
            )
            return values / 10

        inputs = cls(
            w1=randn(num_experts, 2 * MOE_INTERMEDIATE, MOE_HIDDEN),
            w2=randn(num_experts, MOE_HIDDEN, MOE_INTERMEDIATE),
            hidden_states=randn(MOE_TOKENS, MOE_HIDDEN),
            topk_weights=torch.rand(
                MOE_TOKENS, MOE_TOP_K, generator=generator, device=DEVICE
            ),
        )
        if not deep_gemm:
            return inputs
        w1, w1_scale = _block_fp8(inputs.w1)
        w2, w2_scale = _block_fp8(inputs.w2)
        return inputs._replace(w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale)

    def experts(
        self, index: torch.Tensor
    ) -> tuple[FusedMoEKernel, tuple[torch.Tensor, torch.Tensor]]:
        """The modular MoE kernel of the experts at ``index``, with DeepGEMM
        experts for FP8 weights and Triton experts otherwise, and their w1
        and w2."""
        moe_config = make_dummy_moe_config()
        weights = (self.w1[index], self.w2[index])
        if self.w1_scale is None or self.w2_scale is None:
            kernel = modular_triton_fused_moe(moe_config, FUSED_MOE_UNQUANTIZED_CONFIG)
            return kernel, weights
        quant_config = fp8_w8a8_moe_quant_config(
            w1_scale=self.w1_scale[index],
            w2_scale=self.w2_scale[index],
            block_shape=FP8_BLOCK,
        )
        fused_experts = DeepGemmExperts(moe_config, quant_config)
        kernel = FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), fused_experts)
        return kernel, weights


def _run_experts(
    kernel: FusedMoEKernel,
    inputs: _MoEInputs,
    weights: tuple[torch.Tensor, torch.Tensor],
    topk_ids: torch.Tensor,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    output = kernel.apply(
        inputs.hidden_states,
        *weights,
        inputs.topk_weights,
        topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        apply_router_weight_on_input=False,
    )
    assert isinstance(output, torch.Tensor)
    return output


def _cuda_kernels(run: Callable[[], object]) -> list[str]:
    """Names of the kernels that ``run`` executes on the GPU, including those
    of a replayed CUDA graph."""
    activities = [torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        run()
        torch.accelerator.synchronize()
    return [
        event.name
        for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]


def _pclb_kernels(kernels: list[str]) -> list[str]:
    return [name for name in kernels if "pclb_" in name]


@pytest.mark.usefixtures("workspace_init", "default_vllm_config")
@pytest.mark.parametrize("deep_gemm", MOE_EXPERTS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("rank", [0, 3, 7])
def test_logical_decode_matches_routing_home_across_cuda_graphs(
    num_experts, rank, deep_gemm
):
    """A layer that takes logical ids on decode steps picks its ids and its
    experts' expert map in one call, from whether a prefill step is active.
    Prefill steps route home and restore the experts' own map; decode steps
    hand the logical ids to the experts with the logical expert map and
    launch no PCLB kernel. The model runner captures decode graphs without
    begin_step, so the switch to the logical map happens during the capture,
    and replays keep the captured map whatever later steps switch to. Every
    step must compute exactly what routing home computes."""
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=num_experts, num_layers=1)
    runtime = _home_route_runtime(topology, rank)
    physical = _physical_expert_map(topology, rank)
    experts = torch.nn.Module()
    experts.register_buffer("_expert_map", physical, persistent=False)
    layer = PclbLayer(runtime, 0, experts._buffers)
    inputs = _MoEInputs.random(num_experts, seed=rank, deep_gemm=deep_gemm)
    kernel, weights = inputs.experts(_rank_experts(topology, rank))
    # A kernel that every run of the experts launches.
    experts_kernel = "ep_gather" if deep_gemm else "fused_moe"
    home_map = ref.home_slot_map(num_experts, EP_SIZE)
    static_ids = torch.zeros(MOE_TOKENS, MOE_TOP_K, dtype=torch.int32, device=DEVICE)
    out = torch.empty_like(inputs.hidden_states)

    def step() -> None:
        # The router passes each step's ids in a new tensor, and the experts
        # read their expert map when they run, as RoutedExperts does.
        topk_ids = layer.map_ids(static_ids.clone())
        out.copy_(
            _run_experts(
                kernel,
                inputs,
                weights,
                topk_ids,
                topology.num_physical,
                experts._expert_map,
            )
        )

    def next_ids(seed: int) -> torch.Tensor:
        ids = _decode_topk_ids(num_experts, seed)
        static_ids.copy_(ids)
        return ids

    def expected(ids: torch.Tensor) -> torch.Tensor:
        home_ids = ref.route_home(ids, home_map).to(DEVICE)
        return _run_experts(
            kernel, inputs, weights, home_ids, topology.num_physical, physical
        )

    # A prefill step that balances no layer routes home.
    runtime._step_active = True
    ids = next_ids(seed=1)
    kernels = _pclb_kernels(_cuda_kernels(step))
    assert len(kernels) == 1 and "pclb_route_home" in kernels[0]
    assert experts._expert_map is physical
    assert torch.equal(out, expected(ids))

    runtime._step_active = False
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    assert experts._expert_map is runtime.logical_expert_map

    ids = next_ids(seed=2)
    kernels = _cuda_kernels(graph.replay)
    assert any(experts_kernel in name for name in kernels)
    assert not _pclb_kernels(kernels)
    assert torch.equal(out, expected(ids))

    runtime._step_active = True
    ids = next_ids(seed=3)
    kernels = _pclb_kernels(_cuda_kernels(step))
    assert len(kernels) == 1 and "pclb_route_home" in kernels[0]
    assert experts._expert_map is physical
    assert torch.equal(out, expected(ids))

    # A replay runs no Python and keeps the logical map it captured.
    runtime._step_active = False
    ids = next_ids(seed=4)
    graph.replay()
    assert experts._expert_map is physical
    assert torch.equal(out, expected(ids))

    ids = next_ids(seed=5)
    kernels = _cuda_kernels(step)
    assert any(experts_kernel in name for name in kernels)
    assert not _pclb_kernels(kernels)
    assert experts._expert_map is runtime.logical_expert_map
    assert torch.equal(out, expected(ids))


@pytest.mark.usefixtures("workspace_init", "default_vllm_config")
@pytest.mark.parametrize("deep_gemm", MOE_EXPERTS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
def test_logical_decode_matches_routing_home_on_every_rank(num_experts, deep_gemm):
    """With data-parallel EP, the experts of every EP rank run on the tokens
    of all ranks, gathered with their ids, and the ranks' outputs are summed.
    Through its logical expert map, each rank must compute from the logical
    ids exactly what it computes from the home slots through its own map,
    and the ranks together must compute every expert of every token once."""
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=num_experts, num_layers=1)
    inputs = _MoEInputs.random(num_experts, seed=11, deep_gemm=deep_gemm)
    ids = _decode_topk_ids(num_experts, seed=12)
    logical_ids = ids.to(DEVICE)
    home_ids = ref.route_home(ids, ref.home_slot_map(num_experts, EP_SIZE))
    home_ids = home_ids.to(DEVICE)
    num_physical = topology.num_physical
    total = torch.zeros(MOE_TOKENS, MOE_HIDDEN, device=DEVICE)

    for rank in range(EP_SIZE):
        kernel, weights = inputs.experts(_rank_experts(topology, rank))
        logical_map = torch.tensor(
            topology.logical_expert_map(rank), dtype=torch.int32, device=DEVICE
        )
        physical_map = _physical_expert_map(topology, rank)

        logical = _run_experts(
            kernel, inputs, weights, logical_ids, num_physical, logical_map
        )
        home = _run_experts(
            kernel, inputs, weights, home_ids, num_physical, physical_map
        )

        assert torch.equal(logical, home), f"rank {rank}"
        total += logical.float()

    kernel, weights = inputs.experts(torch.arange(num_experts, device=DEVICE))
    every_expert = _run_experts(kernel, inputs, weights, logical_ids, num_experts, None)
    # Each rank rounds its own sum of experts to bf16 before the ranks' sum.
    # Without an expert map, the experts leave the padding rows undefined.
    tokens = MOE_TOKENS - MOE_PADDING_ROWS
    torch.testing.assert_close(
        total[:tokens], every_expert[:tokens].float(), atol=2e-3, rtol=1.6e-2
    )


def test_decode_steps_mix_replaced_logical_and_home_layers():
    """With decode re-placement of the first MoE layer only, a decode step
    routes that layer over its replicas with route_tp_decode and counts its
    experts, hands the second layer its logical ids, unchanged, with the
    logical expert map, and routes the third, which cannot take logical ids,
    home. Only the first layer counts."""
    num_experts, rank = 256, 2
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=num_experts, num_layers=3)
    runtime = _home_route_runtime(topology, rank, decode_layers=1)
    ids = _topk_ids(MOE_TOKENS, MOE_TOP_K, num_experts, seed=13)
    k_slots = topology.replica_slots_per_rank
    cur_all = _hot_replicas(ref.expert_histogram(ids, num_experts), k_slots)
    runtime.cur_all_rows[0].copy_(cur_all)
    buffers: dict[str, torch.Tensor | None] = {
        "_expert_map": _physical_expert_map(topology, rank)
    }
    logical_ids = _on_device(ids)

    replaced_ids = PclbLayer(runtime, 0).map_ids(_on_device(ids))
    assert PclbLayer(runtime, 1, buffers).map_ids(logical_ids) is logical_ids
    home_ids = PclbLayer(runtime, 2).map_ids(_on_device(ids))

    home_map = ref.home_slot_map(num_experts, EP_SIZE)
    zeros = torch.zeros(topology.num_physical, dtype=torch.int32)
    expected_ids, expected_cnt = ref.route_tp_decode(
        ids, cur_all, zeros, 0, replica_slots_per_rank=k_slots
    )
    assert not torch.equal(expected_ids, ref.route_home(ids, home_map))
    assert torch.equal(replaced_ids.cpu(), expected_ids)
    assert torch.equal(runtime.cnt[0].cpu(), expected_cnt)
    assert torch.equal(logical_ids.cpu(), ids)
    assert buffers["_expert_map"] is runtime.logical_expert_map
    assert torch.equal(home_ids.cpu(), ref.route_home(ids, home_map))
    assert not runtime.cnt[1:].any()


def _step_runtime(*, tp: bool) -> PclbRuntime:
    """A PclbRuntime holding only what step classification reads and writes,
    with no decode re-placement."""
    topology = PclbTopology(ep_size=EP_SIZE, num_experts=256, num_layers=2)
    runtime = object.__new__(PclbRuntime)
    runtime._tp = tp
    runtime._rank = 0
    runtime.device = torch.device("cpu")
    runtime._prefill_min_tokens = 2048 if tp else 256
    runtime._step_active = False
    runtime._piecewise_warned = False
    runtime._prev_was_prefill = False
    runtime._plan_pending = False
    runtime._decode = None
    runtime.n_prefill = runtime.n_decode = 0
    runtime.board_epoch = runtime.dir_epoch = 0
    runtime.copy_stream = "copy stream"
    runtime.cnt = torch.zeros(2, topology.num_physical, dtype=torch.int32)
    runtime.own_cur = torch.zeros(2, 2, dtype=torch.int32)
    runtime._dir = torch.zeros(2, 2, 2, dtype=torch.int64)
    return runtime


def test_graph_replays_are_decode_steps_and_dp_steps_need_synced_counts(
    monkeypatch,
):
    """A replayed CUDA graph, full or piecewise, holds the decode path it was
    captured with, so its step is a decode step whatever its size, and the
    first one after a prefill step waits for the copy stream; a piecewise
    replay warns once. With data-parallel EP, a step without DP-synchronized
    token counts raises: ranks that classified it differently would mix
    logical and physical expert ids."""
    main_stream = MagicMock()
    warnings: list[tuple] = []
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: main_stream)
    monkeypatch.setattr(
        pclb_runtime.logger, "warning", lambda *a, **k: warnings.append(a)
    )
    none, piecewise, full = (
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
    )

    runtime = _step_runtime(tp=True)
    for mode, num_tokens, prefill in [
        (none, 4096, True),
        (none, 100, False),
        (full, 4096, False),
        (piecewise, 4096, False),
    ]:
        runtime._step_active = False  # every step ends with none active
        runtime._begin_step(num_tokens, None, mode)
        assert runtime._step_active is prefill, (mode, num_tokens)
    runtime._begin_step(4096, None, none)
    runtime._step_active = False
    main_stream.reset_mock()
    runtime._begin_step(4096, None, piecewise)
    main_stream.wait_stream.assert_called_once_with("copy stream")
    assert len(warnings) == 1

    runtime = _step_runtime(tp=False)
    for mode in (none, piecewise, full):
        with pytest.raises(RuntimeError, match="DP-synchronized token counts"):
            runtime._begin_step(300, None, mode)
    counts = torch.tensor([300, 10, 0, 0, 0, 0, 0, 0])
    runtime._begin_step(10, counts, none)
    assert runtime._step_active  # the largest rank's tokens decide
    capturing[0] = True
    runtime._begin_step(300, None, none)
    assert not runtime._step_active
