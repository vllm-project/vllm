# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels `moe_experts` route on the ring placement
(`KernelConfig.ring_expert_copies`, `AkrExperts.attach_ring`) at TP8 + EP8:
the 8 ranks' routed outputs at decode widths sum to the expert-parallel sum,
and every rank runs exactly the picked experts `ring_policy.owners` gives it,
some of them on the next rank. The fused-EP launch on the ring's storage takes
`ring_routes`' plan (the same ids as a reference) and gives the outputs of the
experts' own rows, before and after re-plans."""

import numpy as np
import pytest
import ray
import torch

from tests.models.ergo.amd import mono_reference as M
from tests.utils import (
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

TP, LAYER = 8, 0
H, INTER, LOCAL, TOPK = 8192, 4096, 32, 8
ROWS = (21, 28)
EPS = 1e-6


def _ring_kernel(row_skip: bool = False) -> str | None:
    """Why the experts kernel cannot run the ring placement (on a w2 in the
    row layout, with `row_skip`), or None."""
    import inspect

    try:
        from amd_kernels.moe.mxfp4_relu2_norm_h8192_i4096_e32_top8 import host
    except ImportError:
        return "needs amd_kernels"
    if "ring_tables" not in inspect.signature(host.mxfp4_experts).parameters:
        return "this amd_kernels has no ring placement in its experts kernel"
    if row_skip and not M.w2_rows_ready():
        return "this amd_kernels has no row-skip layout of w2"
    return None


def _experts(rank: int, device) -> dict[str, torch.Tensor]:
    """This rank's 32 routed experts in vLLM's tensors (AITER's shuffled
    MXFP4 bytes; random bytes are a valid shuffle) and expert norm scales."""
    g = torch.Generator(device=device).manual_seed(100 + rank)

    def rnd(shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, generator=g, device=device, dtype=torch.uint8
        )

    return {
        "w13": rnd((LOCAL, INTER, H // 2)),
        "w13s": rnd((LOCAL * INTER, H // 32), 119, 122),
        "w2": rnd((LOCAL, H, INTER // 2)),
        "w2s": rnd((LOCAL * H, INTER // 32), 119, 122),
        "enorm": 1 + 0.1 * torch.randn(LOCAL, H, generator=g, device=device),
    }


def _drift(rp, rank: int) -> None:
    """Re-plans on counts that favour other experts than the load-time ones,
    so copies sit away from their experts' own indices."""
    from vllm.models.ergo.amd.ring_policy import WINDOW

    for k in range(4):
        plan = None
        if rank == 0:
            e = np.arange(rp.world * rp.block)
            total = sum((e * 13 + 7 * j) % rp.block for j in range(k + 1))
            plan = rp.sched.replan({LAYER: total}, 2 * WINDOW * (k + 1), WINDOW)
        rp.install(plan, lambda: 0, 0)


def _check(rank: int, device, hot: int, row_skip: bool) -> None:
    from amd_kernels.moe import (
        prepare_relu2_norm_expert_weights,
        relu2_norm_expert_weights,
    )

    from vllm.distributed import get_tp_group
    from vllm.models.ergo.amd import ring_policy as RP
    from vllm.models.ergo.amd.mono.ring import RingPool
    from vllm.models.ergo.amd.ops.moe import AkrExperts

    tp = get_tp_group()
    own = _experts(rank, device)
    if row_skip:
        # as at load: w2 is re-laid in place before the ring copies it
        prepare_relu2_norm_expert_weights(
            own["w13"], own["w13s"], own["w2"], own["w2s"], TOPK,
            shuffled=True, tokens=max(ROWS), w2_rows=True,
        )  # fmt: skip
    rp = RingPool({LAYER: own}, tp, hot, device)
    try:
        if not rp.static:
            _drift(rp, rank)
        rows = {"w2_rows": True} if row_skip else {}
        weights = relu2_norm_expert_weights(
            own["w13"], own["w13s"], own["w2"], own["w2s"], TOPK, shuffled=True, **rows
        )
        akr = AkrExperts(weights, own["enorm"], TOPK, rank * LOCAL, None)
        assert akr.ring_supported()
        copies = np.zeros(RP.EXPERTS, bool)
        for b, slots in enumerate(rp.sched.slots[LAYER]):
            copies[b * LOCAL + np.array(list(slots), int)] = True
        moved = 0
        for n in ROWS:
            g = torch.Generator(device=device).manual_seed(n)
            x = torch.randn(n, H, generator=g, device=device).bfloat16()
            # skewed routing, the same on every rank (TP-replicated tokens)
            odds = -torch.log(torch.arange(1, RP.EXPERTS + 1, device=device).float())
            noise = torch.rand(n, RP.EXPERTS, generator=g, device=device)
            ids = (odds - torch.log(-torch.log(noise))).topk(TOPK, 1).indices.int()
            wt = torch.rand(n, TOPK, generator=g, device=device)
            akr.ring = None
            ep = akr(x, None, wt, ids, EPS).float()
            akr.attach_ring(rp, LAYER)
            tables = akr.ring_tables
            assert tables is not None
            counts = tables[RP.T_COUNT + LAYER * RP.EXPERTS :][: RP.EXPERTS]
            counts.zero_()
            ring = akr(x, None, wt, ids, EPS).float()
            torch.accelerator.synchronize()
            picked = np.zeros(RP.EXPERTS, bool)
            picked[ids.flatten().cpu().numpy()] = True
            holder = RP.owners(picked, copies, LOCAL)
            # each rank runs (and counts) exactly the picks the plan gives it
            ran = counts.cpu().numpy() > 0
            assert (ran == (picked & (holder == rank))).all(), n
            moved += int((holder[picked] != np.flatnonzero(picked) // LOCAL).any())
            ep, ring = tp.all_reduce(ep), tp.all_reduce(ring)
            cos = torch.nn.functional.cosine_similarity(
                ring.double().flatten(), ep.double().flatten(), dim=0
            )
            assert cos >= 0.99999, (n, cos)
            rows = torch.nn.functional.cosine_similarity(
                ring.double(), ep.double(), dim=1
            )
            assert rows.min() >= 0.9999, (n, rows.min())
        # non-vacuity: the plan moved picks to the next rank
        assert moved > 0
    finally:
        rp.close()


def _routes_reference(ids, copy, rows: int, min_rows: int) -> np.ndarray:
    """`ring_routes` in numpy: the smallest busiest load the copies allow, the
    moves to the next rank, quotas hottest first, the same hash."""
    flat = ids.reshape(-1)
    c = np.bincount(flat[flat >= 0], minlength=TP * LOCAL)
    held = copy >= 0
    load = c.reshape(TP, LOCAL).sum(1)
    cap = (c * held).reshape(TP, LOCAL).sum(1)

    def moves(t):
        arcs = [[load[(b - np.arange(n)) % TP].sum() - n * t for n in range(1, TP + 1)]
                for b in range(TP)]  # fmt: skip
        return np.maximum(np.max(arcs, axis=1), 0)

    t = -(-load.sum() // TP)
    while (moves(t) > cap).any():
        t += 1
    left = moves(t) if len(ids) >= min_rows else np.zeros(TP, int)
    q = np.zeros(TP * LOCAL, np.int64)
    for e in sorted(np.flatnonzero(held), key=lambda e: (-c[e], e)):
        q[e] = min(left[e // LOCAL], c[e])
        left[e // LOCAL] -= q[e]
    e = np.where(flat >= 0, flat, 0)
    h = (np.arange(flat.size, dtype=np.uint64) * 0x9E3779B1 & 0xFFFFFFFF) >> 8
    out = np.where(
        h % np.maximum(c[e], 1) < q[e], copy[e], e // LOCAL * rows + e % LOCAL
    )
    return np.where(flat >= 0, out, -1).reshape(ids.shape)


def _check_fused_ep(rank: int, device) -> None:
    import importlib

    from amd_kernels.moe import prepare_relu2_norm_expert_parallel

    from vllm.distributed import get_ep_group, get_tp_group
    from vllm.models.ergo.amd import ring_policy as RP
    from vllm.models.ergo.amd.mono.ring import RingPool
    from vllm.models.ergo.amd.ops.moe import RING_ROUTES_MIN_ROWS, ring_routes

    tp, ep = get_tp_group(), get_ep_group()
    rp = RingPool({LAYER: _experts(rank, device)}, tp, 8, device)
    try:
        rows = rp.block + rp.slots
        rt = prepare_relu2_norm_expert_parallel(
            ep.rank_in_group, ep.world_size, ep.cpu_group, device,
            hidden=H, inter=INTER, top_k=TOPK, experts_per_rank=rows, max_tokens=1,
        )  # fmt: skip
        assert not isinstance(rt, str), rt
        ext = rp.ext[LAYER]
        w = importlib.import_module(type(rt).__module__).ExpertWeights.from_shuffled(
            ext["w13"], ext["w13s"], ext["w2"], ext["w2s"]
        )
        rp.norm_tables[LAYER] = norm = ep.all_gather(
            ext["enorm"].view(rows, -1).contiguous(), dim=0
        ).contiguous()
        moved = 0
        for k, n in enumerate((RING_ROUTES_MIN_ROWS - 1, 300, 1024)):
            if k == 2:
                _drift(rp, rank)  # new copies: the copy table and their norm rows
            g = torch.Generator(device=device).manual_seed(17 * rank + n)
            x = torch.randn(n, H, generator=g, device=device).bfloat16()
            # each rank its own skew: blocks 0 and 1 hot
            odds = torch.rand(RP.EXPERTS, generator=g, device=device)
            odds[: 2 * LOCAL] += 2
            noise = torch.rand(n, RP.EXPERTS, generator=g, device=device)
            ids = (odds - torch.log(-torch.log(noise))).topk(TOPK, 1).indices.int()
            ids[::5, -1] = -1  # not routed
            wt = torch.rand(n, TOPK, generator=g, device=device)
            planned = ring_routes(ids, rp, LAYER)
            half = int(rp.tables[RP.T_PHASE])
            copy = rp.copies[half, LAYER].cpu().numpy()
            want = _routes_reference(
                ids.cpu().numpy(), copy, rows, RING_ROUTES_MIN_ROWS
            )
            assert (planned.cpu().numpy() == want).all(), n
            moved += int(((planned >= 0) & (planned % rows >= LOCAL)).sum())
            own = torch.where(ids >= 0, ids // LOCAL * rows + ids % LOCAL, ids)
            out = [
                rt(x, None, w, wt, i, norm, EPS, rows_hint=n) for i in (planned, own)
            ]
            cos = torch.nn.functional.cosine_similarity(
                out[0].double().flatten(), out[1].double().flatten(), dim=0
            )
            assert cos >= 0.99999, (n, cos)
        # non-vacuity: routes went to copies
        assert moved > 0
    finally:
        rp.close()


def _worker(monkeypatch, tp_size, pp_size, rank, port, check, *args) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        with torch.inference_mode():
            check(rank, device, *args)


def _remote(check, *args):
    @ray.remote(num_gpus=1, max_calls=1)
    def run(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        _worker(
            monkeypatch, tp_size, pp_size, rank, distributed_init_port, check, *args
        )

    return run


@pytest.mark.skipif(not M.on_gfx950(), reason="the experts kernel targets gfx950")
@pytest.mark.parametrize("hot", [8, 32])
@pytest.mark.parametrize("row_skip", [False, True], ids=["ep", "row_skip"])
def test_moe_experts_route_on_the_ring(
    monkeypatch: pytest.MonkeyPatch, hot: int, row_skip: bool
) -> None:
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    if (reason := _ring_kernel(row_skip)) is not None:
        pytest.skip(reason)
    multi_process_parallel(monkeypatch, TP, 1, _remote(_check, hot, row_skip))


@pytest.mark.skipif(not M.on_gfx950(), reason="the fused-EP kernel targets gfx950")
def test_fused_ep_routes_on_the_ring(monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.accelerator.device_count() < TP:
        pytest.skip(f"needs {TP} GPUs")
    if (reason := _ring_kernel()) is not None:
        pytest.skip(reason)
    multi_process_parallel(monkeypatch, TP, 1, _remote(_check_fused_ep))
