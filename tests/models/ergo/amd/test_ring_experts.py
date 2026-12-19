# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's amd_kernels `moe_experts` route on the ring placement
(`KernelConfig.ring_expert_copies`, `AkrExperts.attach_ring`) at TP8 + EP8:
the 8 ranks' routed outputs at decode widths sum to the expert-parallel sum,
and every rank runs exactly the picked experts `ring_policy.owners` gives it,
some of them on the next rank."""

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


def _worker(monkeypatch, tp_size, pp_size, rank, port, hot, row_skip) -> None:
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        with torch.inference_mode():
            _check(rank, device, hot, row_skip)


def _remote(hot: int, row_skip: bool):
    @ray.remote(num_gpus=1, max_calls=1)
    def run(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
        _worker(
            monkeypatch, tp_size, pp_size, rank, distributed_init_port, hot, row_skip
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
    multi_process_parallel(monkeypatch, TP, 1, _remote(hot, row_skip))
