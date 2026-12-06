# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Functional tests for PCLB CUDA ops."""

from collections.abc import Callable

import pytest
import torch

from vllm.distributed.eplb.pclb import ops
from vllm.distributed.eplb.pclb.layout import (
    PclbTopology,
    board_layout,
    router_workspace_numel,
)
from vllm.platforms import current_platform

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and ops.pclb_ops_available()
):
    pytest.skip("PCLB ops require SM100 and CUDA >= 12.9", allow_module_level=True)

EP_SIZE = 8
DEVICE = "cuda"
NUM_EXPERTS = [256, 384]
REPLICA_SLOTS = [2, 1]


def _topk_ids(
    num_tokens: int,
    top_k: int,
    num_experts: int,
    *,
    seed: int,
    dtype: torch.dtype = torch.int32,
    num_padding: int = 0,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    probs = (torch.randperm(num_experts, generator=g).double() + 1.0) ** -1.25
    ids = torch.multinomial(probs.expand(max(num_tokens, 1), -1), top_k, generator=g)[
        :num_tokens
    ].to(dtype)
    if num_padding and num_tokens:
        ids[: min(num_padding, num_tokens)] = -1
    return ids


def _hist(ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    flat = ids.reshape(-1).to(torch.int64)
    return torch.bincount(
        flat[(flat >= 0) & (flat < num_experts)], minlength=num_experts
    ).to(torch.int32)


def _hot_cur_all(hist: torch.Tensor, k_slots: int) -> torch.Tensor:
    topo = PclbTopology(EP_SIZE, hist.numel(), 1, k_slots)
    eh = topo.experts_per_rank
    loads = hist.view(EP_SIZE, eh).sum(1)
    hot = torch.argsort(hist, descending=True, stable=True).tolist()
    row = topo.initial_replica_residents()
    used: set[int] = set()
    for r in torch.argsort(loads).tolist():
        for k in range(k_slots):
            e = next(x for x in hot if x // eh != r and x not in used)
            used.add(e)
            row[k_slots * r + k] = e
    return torch.tensor(row, dtype=torch.int32)


def _home_expected(ids: torch.Tensor, topo: PclbTopology) -> torch.Tensor:
    home_map = torch.tensor(topo.home_slot_map(), dtype=torch.int64)
    flat = ids.reshape(-1).to(torch.int64)
    valid = (flat >= 0) & (flat < topo.num_experts)
    return (
        torch.where(valid, home_map[flat.clamp(0, topo.num_experts - 1)], flat)
        .to(ids.dtype)
        .view_as(ids)
    )


def _assert_valid_routing(
    routed: torch.Tensor,
    orig: torch.Tensor,
    cur_all_row: torch.Tensor,
    topo: PclbTopology,
) -> None:
    r_flat = routed.cpu().reshape(-1).to(torch.int64)
    o_flat = orig.cpu().reshape(-1).to(torch.int64)
    valid = (o_flat >= 0) & (o_flat < topo.num_experts)
    assert torch.equal(r_flat[~valid], o_flat[~valid])
    eh, k = topo.experts_per_rank, topo.replica_slots_per_rank
    held = torch.tensor(
        [
            e
            for r in range(EP_SIZE)
            for e in (
                *range(r * eh, (r + 1) * eh),
                *cur_all_row.cpu()[r * k : (r + 1) * k].tolist(),
            )
        ],
        dtype=torch.int64,
    )
    assert ((r_flat[valid] >= 0) & (r_flat[valid] < topo.num_physical)).all()
    assert torch.equal(held[r_flat[valid]], o_flat[valid])


def _peak_rank_load(ids: torch.Tensor, topo: PclbTopology, physical: bool) -> int:
    flat = ids.cpu().reshape(-1).to(torch.int64)
    limit = topo.num_physical if physical else topo.num_experts
    denom = topo.physical_slots_per_rank if physical else topo.experts_per_rank
    return int(
        torch.bincount(
            flat[(flat >= 0) & (flat < limit)] // denom, minlength=EP_SIZE
        ).max()
    )


def _workspace(num_experts: int) -> torch.Tensor:
    return torch.zeros(
        router_workspace_numel(num_experts, EP_SIZE), dtype=torch.int32, device=DEVICE
    )


def _assert_workspace_clean(ws: torch.Tensor, num_experts: int) -> None:
    ws_cpu = ws.cpu()
    assert not ws_cpu[num_experts : 2 * num_experts].any()
    assert int(ws_cpu[2 * num_experts]) == 0


def test_pclb_supported_matches_instantiations():
    assert ops.pclb_supported(8, 256) and ops.pclb_supported(8, 384)
    assert not ops.pclb_supported(4, 256) and not ops.pclb_supported(8, 288)


@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 1000])
def test_route_home(num_experts, dtype, top_k, num_tokens):
    topo = PclbTopology(EP_SIZE, num_experts, 1, 2)
    home_map = torch.tensor(topo.home_slot_map(), dtype=torch.int32, device=DEVICE)
    ids = _topk_ids(
        num_tokens,
        top_k,
        num_experts,
        seed=1,
        dtype=dtype,
        num_padding=min(7, max(num_tokens - 1, 0)),
    )
    routed = ids.to(DEVICE)
    torch.ops._moe_C.pclb_route_home.default(routed, home_map)
    assert torch.equal(routed.cpu(), _home_expected(ids, topo))
    if num_tokens >= 3:
        sub = ids.to(DEVICE)[1:]
        torch.ops._moe_C.pclb_route_home.default(sub, home_map)
        assert torch.equal(sub.cpu(), _home_expected(ids[1:], topo))


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("top_k", [6, 8])
@pytest.mark.parametrize("mtile", [True, False])
def test_route_tp(k_slots, dtype, top_k, mtile):
    num_experts = 256
    topo = PclbTopology(EP_SIZE, num_experts, 1, k_slots)
    ids = _topk_ids(4097, top_k, num_experts, seed=7, dtype=dtype, num_padding=9)
    hist = _hist(ids, num_experts)
    cur_all = _hot_cur_all(hist, k_slots)
    home_slots = torch.tensor(topo.home_slot_map(), dtype=torch.int64)
    base_cnt = torch.arange(topo.num_physical, dtype=torch.int32)

    def run(cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        routed, cnt, ws = ids.to(DEVICE), base_cnt.to(DEVICE), _workspace(num_experts)
        torch.ops._moe_C.pclb_route_tp.default(
            routed, cur.to(DEVICE), cnt, ws, 128 if mtile else 16, mtile
        )
        return routed.cpu(), cnt.cpu(), ws.cpu()

    r1, c1, w1 = run(cur_all)
    r2, c2, _ = run(cur_all)
    assert torch.equal(r1, r2) and torch.equal(c1, c2)
    _assert_valid_routing(r1, ids, cur_all, topo)
    _assert_workspace_clean(w1, num_experts)
    expected_cnt = base_cnt.clone()
    expected_cnt[home_slots] += hist
    assert torch.equal(c1, expected_cnt)
    assert _peak_rank_load(r1, topo, True) < _peak_rank_load(ids, topo, False)

    idle = torch.tensor(topo.initial_replica_residents(), dtype=torch.int32)
    r_idle, c_idle, w_idle = run(idle)
    _assert_valid_routing(r_idle, ids, idle, topo)
    _assert_workspace_clean(w_idle, num_experts)
    assert not w_idle[: EP_SIZE * k_slots].any()
    assert torch.equal(c_idle, expected_cnt)
    assert _peak_rank_load(r_idle, topo, True) == _peak_rank_load(ids, topo, False)


class _FakeBoards:
    def __init__(self, num_layers: int, num_experts: int, k_slots: int) -> None:
        self.layout = board_layout(num_layers, num_experts, k_slots)
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.k_slots = k_slots
        # Keep each rank's board 16-byte aligned for vectorized peer loads.
        stride_words = (self.layout.num_words + 3) & ~3
        self.words = torch.zeros(
            (EP_SIZE, stride_words), dtype=torch.int32, device=DEVICE
        )
        base = self.words.data_ptr()
        self.ptrs = torch.tensor(
            [base + r * stride_words * 4 for r in range(EP_SIZE)],
            dtype=torch.int64,
            device=DEVICE,
        )

    def publish_dir(self, layer: int, epoch: int, cur_all_row: torch.Tensor) -> None:
        d, dir_words = self.layout.dir_offset, 2 * self.num_layers * self.k_slots * 2
        for r in range(EP_SIZE):
            view = (
                self.words[r, d : d + dir_words]
                .view(torch.int64)
                .view(2, self.num_layers, self.k_slots)
            )
            own = cur_all_row[r * self.k_slots : (r + 1) * self.k_slots].to(
                device=DEVICE, dtype=torch.int64
            )
            view[epoch & 1, layer] = own | (epoch << 32)

    def publish_hist(
        self, rank: int, layer: int, epoch: int, hist: torch.Tensor
    ) -> None:
        off = (
            self.layout.dp_hist_offset
            + ((epoch & 1) * self.num_layers + layer) * self.num_experts
        )
        self.words[rank, off : off + self.num_experts] = hist.to(DEVICE)
        self.words[rank, self.layout.dp_epoch_offset + layer] = epoch


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_route_dp(k_slots, num_experts, dtype):
    num_layers, layer, epoch = 2, 1, 3
    topo = PclbTopology(EP_SIZE, num_experts, num_layers, k_slots)
    per_rank_ids = [
        _topk_ids(
            0 if r == 2 else 1025,
            6,
            num_experts,
            seed=20 + r,
            dtype=dtype,
            num_padding=5,
        )
        for r in range(EP_SIZE)
    ]
    hists = [_hist(x, num_experts) for x in per_rank_ids]
    global_hist = torch.stack(hists).sum(0)
    cur_all = _hot_cur_all(global_hist, k_slots)
    home_slots = torch.tensor(topo.home_slot_map(), dtype=torch.int64)
    route_dp = torch.ops._moe_C.pclb_route_dp.default

    routed_all: list[torch.Tensor] = []
    for me in range(EP_SIZE):
        boards = _FakeBoards(num_layers, num_experts, k_slots)
        boards.publish_dir(layer, epoch, cur_all)
        for peer in range(EP_SIZE):
            if peer != me:
                boards.publish_hist(peer, layer, epoch, hists[peer])
        ids_dev = per_rank_ids[me].to(DEVICE)
        cur_row = torch.full((EP_SIZE * k_slots,), -1, dtype=torch.int32, device=DEVICE)
        cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)
        stats = torch.zeros(8, dtype=torch.int32, device=DEVICE)
        ws = _workspace(num_experts)
        route_dp(
            ids_dev,
            boards.ptrs,
            cur_row,
            cnt,
            stats,
            ws,
            me,
            layer,
            num_layers,
            epoch,
            epoch,
            16,
            32,
            200_000,
        )
        _assert_valid_routing(ids_dev, per_rank_ids[me], cur_all, topo)
        _assert_workspace_clean(ws, num_experts)
        assert torch.equal(cnt.cpu()[home_slots], global_hist)
        assert torch.equal(cur_row.cpu(), cur_all)
        assert int(stats[5].item()) == 0
        routed_all.append(ids_dev.cpu())

    assert _peak_rank_load(torch.cat(routed_all), topo, True) < _peak_rank_load(
        torch.cat(per_rank_ids), topo, False
    )

    boards = _FakeBoards(num_layers, num_experts, k_slots)
    boards.publish_dir(layer, epoch, cur_all)
    ids_dev = per_rank_ids[0].to(DEVICE)
    cur_row = cur_all.to(DEVICE)
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)
    stats = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    ws = _workspace(num_experts)
    route_dp(
        ids_dev,
        boards.ptrs,
        cur_row,
        cnt,
        stats,
        ws,
        0,
        layer,
        num_layers,
        epoch,
        epoch,
        16,
        32,
        10,
    )
    assert torch.equal(ids_dev.cpu(), _home_expected(per_rank_ids[0], topo))
    assert int(stats[5].item()) == 1
    _assert_workspace_clean(ws, num_experts)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
def test_dp_timeout_resyncs_cur_all_and_ema(k_slots: int):
    """After one rank times out, the next synchronized step resyncs cur_all & ema."""
    num_layers, num_experts, layer = 1, 256, 0
    topo = PclbTopology(EP_SIZE, num_experts, num_layers, k_slots)
    eh = topo.experts_per_rank
    route_dp = torch.ops._moe_C.pclb_route_dp.default
    plan_and_pull = torch.ops._moe_C.pclb_plan_and_pull.default

    # Step 1: heavily skewed toward rank 0 so non-timed-out ranks commit swaps.
    per_rank_ids_1 = [
        _topk_ids(512, 6, num_experts, seed=100 + r, dtype=torch.int32)
        for r in range(EP_SIZE)
    ]
    per_rank_ids_1[0][:, 0] = 0
    per_rank_ids_1[0][:, 1] = 1
    hists_1 = [_hist(x, num_experts) for x in per_rank_ids_1]
    init_res = topo.initial_replica_residents()

    ema_r = [
        torch.zeros((1, num_experts), dtype=torch.float32, device=DEVICE)
        for _ in range(EP_SIZE)
    ]
    cur_all_r = [
        torch.tensor([init_res], dtype=torch.int32, device=DEVICE)
        for _ in range(EP_SIZE)
    ]
    own_cur_r = [
        cur_all_r[r][:, r * k_slots : (r + 1) * k_slots].clone() for r in range(EP_SIZE)
    ]
    own_dir_r = [
        torch.zeros((2, 1, k_slots), dtype=torch.int64, device=DEVICE)
        for _ in range(EP_SIZE)
    ]
    stats_r = [torch.zeros(8, dtype=torch.int32, device=DEVICE) for _ in range(EP_SIZE)]
    plan_buf = torch.zeros((1, 8), dtype=torch.int32, device=DEVICE)
    dummy_ptrs = torch.zeros((1, EP_SIZE, 1), dtype=torch.int64, device=DEVICE)
    dummy_dst = torch.zeros((1, k_slots, 1), dtype=torch.int64, device=DEVICE)
    dummy_nb = torch.zeros(1, dtype=torch.int64, device=DEVICE)

    # Step 1: rank 0 times out; ranks 1..7 observe all peers and commit swaps.
    for r in range(EP_SIZE):
        boards = _FakeBoards(num_layers, num_experts, k_slots)
        boards.publish_dir(layer, 1, torch.tensor(init_res, dtype=torch.int32))
        if r != 0:
            for peer in range(EP_SIZE):
                if peer != r:
                    boards.publish_hist(peer, layer, 1, hists_1[peer])
        cnt = torch.zeros((1, topo.num_physical), dtype=torch.int32, device=DEVICE)
        ws = _workspace(num_experts)
        route_dp(
            per_rank_ids_1[r].to(DEVICE),
            boards.ptrs,
            cur_all_r[r][0],
            cnt[0],
            stats_r[r],
            ws,
            r,
            layer,
            num_layers,
            1,
            1,
            16,
            32,
            10 if r == 0 else 200_000,
        )
        plan_and_pull(
            cnt,
            ema_r[r],
            own_cur_r[r],
            cur_all_r[r],
            plan_buf,
            stats_r[r],
            own_dir_r[r],
            dummy_ptrs,
            dummy_dst,
            dummy_nb,
            r,
            1,
            2,
            16,
            False,
            False,
            32,
            0,
            0,
        )

    # Verify rank 0 timed out, flushed EMA, set bit 63, and diverged from peers.
    assert int(stats_r[0][5].item()) == 1
    assert all(int(stats_r[r][5].item()) == 0 for r in range(1, EP_SIZE))
    assert not torch.equal(cur_all_r[0], cur_all_r[1])
    assert not torch.equal(ema_r[0], ema_r[1])
    assert (own_dir_r[0][2 & 1, 0] < 0).all()
    assert (own_dir_r[1][2 & 1, 0] >= 0).all()

    # Step 2: all ranks arrive with their published step-1 own_dir entries.
    per_rank_ids_2 = [
        _topk_ids(512, 6, num_experts, seed=200 + r, dtype=torch.int32)
        for r in range(EP_SIZE)
    ]
    hists_2 = [_hist(x, num_experts) for x in per_rank_ids_2]
    for r in range(EP_SIZE):
        boards = _FakeBoards(num_layers, num_experts, k_slots)
        d, dir_words = boards.layout.dir_offset, 2 * num_layers * k_slots * 2
        for peer in range(EP_SIZE):
            view = (
                boards.words[peer, d : d + dir_words]
                .view(torch.int64)
                .view(2, num_layers, k_slots)
            )
            view[2 & 1, layer] = own_dir_r[peer][2 & 1, layer]
            if peer != r:
                boards.publish_hist(peer, layer, 2, hists_2[peer])
        cnt = torch.zeros((1, topo.num_physical), dtype=torch.int32, device=DEVICE)
        ws = _workspace(num_experts)
        route_dp(
            per_rank_ids_2[r].to(DEVICE),
            boards.ptrs,
            cur_all_r[r][0],
            cnt[0],
            stats_r[r],
            ws,
            r,
            layer,
            num_layers,
            2,
            2,
            16,
            32,
            200_000,
        )
        assert int(cnt[0, eh].item()) == 1
        plan_and_pull(
            cnt,
            ema_r[r],
            own_cur_r[r],
            cur_all_r[r],
            plan_buf,
            stats_r[r],
            own_dir_r[r],
            dummy_ptrs,
            dummy_dst,
            dummy_nb,
            r,
            1,
            3,
            16,
            False,
            False,
            32,
            0,
            0,
        )

    # Every rank has bit-identical cur_all, EMA, and cleared bit 63 after step 2.
    for r in range(1, EP_SIZE):
        assert torch.equal(cur_all_r[r], cur_all_r[0])
        assert torch.equal(ema_r[r], ema_r[0])
        assert (own_dir_r[r][3 & 1, 0] >= 0).all()
    assert (own_dir_r[0][3 & 1, 0] >= 0).all()


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
@pytest.mark.parametrize(
    ("mode", "num_experts"), [("tp", 256), ("dp", 256), ("dp", 384)]
)
def test_plan_and_pull(k_slots, mode, num_experts):
    num_layers, active, rank, epoch = 3, 2, 1, 5
    topo = PclbTopology(EP_SIZE, num_experts, num_layers, k_slots)
    eh = topo.experts_per_rank
    home_slots = torch.tensor(topo.home_slot_map(), dtype=torch.int64)

    hists = torch.full((num_layers, num_experts), 8, dtype=torch.int32)
    hists[:, :eh] = 4096
    cnt = torch.zeros((num_layers, topo.num_physical), dtype=torch.int32, device=DEVICE)
    cnt[:, home_slots] = hists.to(DEVICE)
    ema = torch.zeros((num_layers, num_experts), dtype=torch.float32, device=DEVICE)
    cur_all = torch.tensor(
        [topo.initial_replica_residents()] * num_layers,
        dtype=torch.int32,
        device=DEVICE,
    )
    own_cur = cur_all[:, rank * k_slots : (rank + 1) * k_slots].clone()
    plan = torch.zeros((num_layers, 8), dtype=torch.int32, device=DEVICE)
    stats = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    own_dir = torch.zeros((2, num_layers, k_slots), dtype=torch.int64, device=DEVICE)

    slot_sizes = [1024, 60]
    g = torch.Generator(device=DEVICE).manual_seed(42)
    slabs = [
        torch.randint(
            0,
            256,
            (num_layers, EP_SIZE, topo.physical_slots_per_rank, sz),
            dtype=torch.uint8,
            device=DEVICE,
            generator=g,
        )
        for sz in slot_sizes
    ]
    for s in slabs:
        s[:, :, eh : eh + k_slots] = s[:, :, :k_slots]
    mirror_ptrs = torch.tensor(
        [
            [[slabs[t][ly, r].data_ptr() for t in range(2)] for r in range(EP_SIZE)]
            for ly in range(num_layers)
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    dst_ptrs = torch.tensor(
        [
            [
                [slabs[t][ly, rank, eh + k].data_ptr() for t in range(2)]
                for k in range(k_slots)
            ]
            for ly in range(num_layers)
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    slot_nbytes = torch.tensor(slot_sizes, dtype=torch.int64, device=DEVICE)
    inactive_before = cur_all[active:].clone()

    tp = mode == "tp"
    torch.ops._moe_C.pclb_plan_and_pull.default(
        cnt,
        ema,
        own_cur,
        cur_all,
        plan,
        stats,
        own_dir,
        mirror_ptrs,
        dst_ptrs,
        slot_nbytes,
        rank,
        active,
        epoch,
        128 if tp else 16,
        tp,
        tp,
        32,
        0,
        0,
    )

    assert not cnt[:active, home_slots].any()
    assert torch.equal(cur_all[active:], inactive_before)
    cur_cpu, own_cpu, dir_cpu = cur_all.cpu(), own_cur.cpu(), own_dir.cpu()
    moved_any = False
    for ly in range(active):
        row = cur_cpu[ly].tolist()
        replicated = [e for q, e in enumerate(row) if e // eh != q // k_slots]
        assert len(replicated) == len(set(replicated))
        moved_any = moved_any or bool(replicated)
        for k in range(k_slots):
            want = row[rank * k_slots + k]
            assert int(own_cpu[ly, k]) == want
            assert int(dir_cpu[epoch & 1, ly, k]) == ((epoch << 32) | want)
            owner, local_idx = divmod(want, eh)
            for t in range(2):
                assert torch.equal(
                    slabs[t][ly, rank, eh + k], slabs[t][ly, owner, local_idx]
                )
    assert moved_any
    s = stats.cpu().tolist()
    assert s[0] == active and s[2] > 0 and s[2] + s[4] == k_slots * active


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cuda_graph_safety(k_slots, dtype):
    num_experts = 256
    topo = PclbTopology(EP_SIZE, num_experts, 1, k_slots)
    home_map = torch.tensor(topo.home_slot_map(), dtype=torch.int32, device=DEVICE)
    static_ids = torch.zeros(32, 8, dtype=dtype, device=DEVICE)
    out_ids = torch.empty_like(static_ids)

    def run_home() -> None:
        out_ids.copy_(static_ids)
        torch.ops._moe_C.pclb_route_home.default(out_ids, home_map)

    run_home()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_home()
    for seed in (61, 62):
        ids = _topk_ids(32, 8, num_experts, seed=seed, dtype=dtype, num_padding=3)
        static_ids.copy_(ids)
        graph.replay()
        assert torch.equal(out_ids.cpu(), _home_expected(ids, topo))

    cur_all = torch.tensor(
        topo.initial_replica_residents(), dtype=torch.int32, device=DEVICE
    )
    cnt = torch.zeros(topo.num_physical, dtype=torch.int32, device=DEVICE)
    ws = _workspace(num_experts)
    boards = _FakeBoards(1, num_experts, k_slots)
    dummy_ptrs = torch.zeros((1, EP_SIZE, 1), dtype=torch.int64, device=DEVICE)
    dummy_dst = torch.zeros((1, k_slots, 1), dtype=torch.int64, device=DEVICE)
    dummy_nb = torch.tensor([64], dtype=torch.int64, device=DEVICE)
    calls: list[Callable[[], None]] = [
        lambda: torch.ops._moe_C.pclb_route_tp.default(
            static_ids, cur_all, cnt, ws, 128, True
        ),
        lambda: torch.ops._moe_C.pclb_route_dp.default(
            static_ids,
            boards.ptrs,
            cur_all.clone(),
            cnt,
            torch.zeros(8, dtype=torch.int32, device=DEVICE),
            ws,
            0,
            0,
            1,
            1,
            1,
            16,
            32,
            200_000,
        ),
        lambda: torch.ops._moe_C.pclb_plan_and_pull.default(
            cnt.unsqueeze(0),
            torch.zeros((1, num_experts), dtype=torch.float32, device=DEVICE),
            cur_all[:k_slots].unsqueeze(0).clone(),
            cur_all.unsqueeze(0).clone(),
            torch.zeros((1, 8), dtype=torch.int32, device=DEVICE),
            torch.zeros(8, dtype=torch.int32, device=DEVICE),
            torch.zeros((2, 1, k_slots), dtype=torch.int64, device=DEVICE),
            dummy_ptrs,
            dummy_dst,
            dummy_nb,
            0,
            1,
            1,
            128,
            True,
            True,
            32,
            0,
            0,
        ),
    ]
    for fn in calls:
        g = torch.cuda.CUDAGraph()
        with (
            pytest.raises(RuntimeError, match="cannot be captured in a CUDA graph"),
            torch.cuda.graph(g),
        ):
            fn()


def _run_single_layer_plan(
    hist: torch.Tensor,
    *,
    ema: torch.Tensor,
    cur_all: torch.Tensor,
    own_cur: torch.Tensor,
    topo: PclbTopology,
    epoch: int,
    block_m: int,
    mtile: bool,
    whole_expert: bool,
    min_quota: int,
    swap_cost: int,
    swap_cost_floor: int,
) -> list[int]:
    eh, k_slots = topo.experts_per_rank, topo.replica_slots_per_rank
    home_slots = torch.tensor(topo.home_slot_map(), dtype=torch.long, device=DEVICE)
    cnt = torch.zeros((1, topo.num_physical), dtype=torch.int32, device=DEVICE)
    cnt[0, home_slots] = hist
    plan = torch.zeros((1, 8), dtype=torch.int32, device=DEVICE)
    stats = torch.zeros(8, dtype=torch.int32, device=DEVICE)
    own_dir = torch.zeros((2, 1, k_slots), dtype=torch.int64, device=DEVICE)
    dummy_ptrs = torch.zeros((1, EP_SIZE, 1), dtype=torch.int64, device=DEVICE)
    dummy_dst = torch.zeros((1, k_slots, 1), dtype=torch.int64, device=DEVICE)
    dummy_nb = torch.zeros(1, dtype=torch.int64, device=DEVICE)
    torch.ops._moe_C.pclb_plan_and_pull.default(
        cnt,
        ema,
        own_cur,
        cur_all,
        plan,
        stats,
        own_dir,
        dummy_ptrs,
        dummy_dst,
        dummy_nb,
        0,
        1,
        epoch,
        block_m,
        mtile,
        whole_expert,
        min_quota,
        swap_cost,
        swap_cost_floor,
    )
    return [
        e for q, e in enumerate(cur_all[0].cpu().tolist()) if e // eh != q // k_slots
    ]


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
def test_plan_linear_gate(k_slots: int):
    """Verify linear gate 0.5 * max(0, 2*cos - 1) across cos in [0, 1]."""
    num_experts = 256
    topo = PclbTopology(EP_SIZE, num_experts, 1, k_slots)
    eh = topo.experts_per_rank

    def _run_pair(
        h1: list[tuple[int, int]], h2: list[tuple[int, int]], exp_deff: float
    ):
        ema = torch.zeros((1, num_experts), dtype=torch.float32, device=DEVICE)
        cur_all = torch.tensor(
            [topo.initial_replica_residents()], dtype=torch.int32, device=DEVICE
        )
        own_cur = cur_all[:, :k_slots].clone()
        t1 = torch.zeros(num_experts, dtype=torch.int32, device=DEVICE)
        for idx, val in h1:
            t1[idx] = val
        t2 = torch.zeros(num_experts, dtype=torch.int32, device=DEVICE)
        for idx, val in h2:
            t2[idx] = val
        _run_single_layer_plan(
            t1,
            ema=ema,
            cur_all=cur_all,
            own_cur=own_cur,
            topo=topo,
            epoch=1,
            block_m=16,
            mtile=False,
            whole_expert=False,
            min_quota=32,
            swap_cost=0,
            swap_cost_floor=0,
        )
        assert torch.allclose(ema[0].cpu(), t1.float().cpu(), atol=1e-4)
        _run_single_layer_plan(
            t2,
            ema=ema,
            cur_all=cur_all,
            own_cur=own_cur,
            topo=topo,
            epoch=2,
            block_m=16,
            mtile=False,
            whole_expert=False,
            min_quota=32,
            swap_cost=0,
            swap_cost_floor=0,
        )
        expected = exp_deff * t1.float().cpu() + t2.float().cpu()
        assert torch.allclose(ema[0].cpu(), expected, atol=1e-2)

    # cos = 1.0 -> deff = 0.5
    _run_pair([(0, 3000), (1, 4000)], [(0, 3000), (1, 4000)], 0.5)
    # cos = 0.8 -> deff = 0.3
    _run_pair([(0, 3000), (1, 4000)], [(1, 5000)], 0.3)
    # cos = 0.6 -> deff = 0.1
    _run_pair([(0, 3000), (1, 4000)], [(0, 3000)], 0.1)
    # cos = 1/sqrt(5) ~= 0.447 <= 0.5 -> deff = 0.0 (stale EMA flushed)
    _run_pair([(0, 1000), (1, 2000)], [(0, 1000)], 0.0)
    # cos = 0.0 -> deff = 0.0 (orthogonal domain shift)
    _run_pair([(0, 2000)], [(eh + 3, 2000)], 0.0)


@pytest.mark.parametrize("k_slots", REPLICA_SLOTS)
@pytest.mark.parametrize("mode", ["dp", "tp"])
def test_plan_heavy_hitter_tiebreak(k_slots: int, mode: str):
    """Craft an exact single-swap tie so only the heavy-hitter key picks e=5."""
    num_experts = 256
    topo = PclbTopology(EP_SIZE, num_experts, 1, k_slots)
    eh = topo.experts_per_rank
    ema = torch.zeros((1, num_experts), dtype=torch.float32, device=DEVICE)
    cur_all = torch.tensor(
        [topo.initial_replica_residents()], dtype=torch.int32, device=DEVICE
    )
    own_cur = cur_all[:, :k_slots].clone()
    hist = torch.zeros(num_experts, dtype=torch.int32, device=DEVICE)

    if mode == "dp":
        # Rank 0 load = 2700, ranks 1..7 = 1700 => diff_tr = 1000, gap = 500.
        # e=2 (1100) and e=5 (1600) both tie at rel = 500; swap_cost = 400
        # commits exactly 1 swap (gain=500 > 400; 2nd swap gains <= 166 < 400).
        hist[2] = 1100
        hist[5] = 1600
        for r in range(1, EP_SIZE):
            hist[r * eh] = 1700
        replicated = _run_single_layer_plan(
            hist,
            ema=ema,
            cur_all=cur_all,
            own_cur=own_cur,
            topo=topo,
            epoch=1,
            block_m=16,
            mtile=False,
            whole_expert=False,
            min_quota=32,
            swap_cost=400,
            swap_cost_floor=400,
        )
    else:
        # TP whole-expert path (mtile=True, whole_expert=True, block_m=128):
        # Rank 0 load = 1408, ranks 1..7 = 128 => diff_tr = 1280.
        # e=2 (512) and e=5 (768) tie on whole-expert nd = min(g, 1280 - g) = 512
        # and give identical (peak=896, l2). swap_cost = 400 commits 1 swap.
        hist[0] = 128
        hist[2] = 512
        hist[5] = 768
        for r in range(1, EP_SIZE):
            hist[r * eh] = 128
        replicated = _run_single_layer_plan(
            hist,
            ema=ema,
            cur_all=cur_all,
            own_cur=own_cur,
            topo=topo,
            epoch=1,
            block_m=128,
            mtile=True,
            whole_expert=True,
            min_quota=128,
            swap_cost=400,
            swap_cost_floor=400,
        )

    assert replicated == [5]
