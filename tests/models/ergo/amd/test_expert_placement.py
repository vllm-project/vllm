# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's static expert placement (`amd_kernels.ergo_expert_placement`): the
plan checks, the expert-row relabelling at load, that a relabelled MoE
computes the same output (bit-exact when experts stay on their rank), the
shipped plan, the opt-in expert counting (`amd_kernels.ergo_expert_counts`)
and the planner from counts to plan. CPU only."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config.kernel import AmdKernelsConfig
from vllm.distributed.eplb import initial_placement
from vllm.models.ergo.amd import expert_counts
from vllm.models.ergo.amd import expert_placement_plan as planner
from vllm.models.ergo.amd.expert_placement_plan import imbalance, make_plan
from vllm.models.ergo.amd.moe import (
    expert_counter,
    expert_placement,
    place_expert_rows,
)

E, RANKS, LAYERS = 256, 8, range(1, 64)
SHIPPED = "ergo_ep8_agentx_c64.npz"
PREFIX = "model.layers.{}.feed_forward"


def _config(path, enable_eplb=False, counts=None):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(
            amd_kernels=SimpleNamespace(
                ergo_expert_placement=path, ergo_expert_counts=counts
            )
        ),
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
    )


def _save(tmp_path, rows, layer_ids=(3,), world=RANKS, name="plan.npz"):
    path = str(tmp_path / name)
    np.savez(
        path,
        phys2log=np.asarray(rows),
        layer_ids=np.asarray(layer_ids),
        world_size=np.int64(world),
    )
    return path


def _perm(seed, within_rank=False):
    g = torch.Generator().manual_seed(seed)
    if not within_rank:
        return torch.randperm(E, generator=g)
    per = E // RANKS
    return torch.cat([r * per + torch.randperm(per, generator=g) for r in range(RANKS)])


# ---------------------------------------------------------------- plan checks


def test_off_by_default():
    assert AmdKernelsConfig().ergo_expert_placement is None
    assert expert_placement(_config(None), PREFIX.format(3), E, RANKS) is None


def test_not_a_compile_factor():
    on = AmdKernelsConfig(ergo_expert_placement=SHIPPED, ergo_expert_counts="/x")
    assert on.compile_factors() == AmdKernelsConfig().compile_factors()


def test_plan_row(tmp_path):
    row = _perm(0).numpy()
    path = _save(tmp_path, [row])
    perm = expert_placement(_config(path), PREFIX.format(3), E, RANKS)
    assert perm.dtype == torch.int64
    assert torch.equal(perm, torch.from_numpy(row).long())


@pytest.mark.parametrize(
    "case, match",
    [
        ("duplicate", "has no slot"),
        ("redundant", "physical experts"),
        ("world", "EP size"),
        ("layer", "missing"),
        ("range", "outside"),
    ],
)
def test_bad_plans(tmp_path, case, match):
    row = np.arange(E)
    rows, world, layer = [row], RANKS, 3
    if case == "duplicate":
        rows = [np.r_[row[:-1], 0]]
    elif case == "redundant":
        rows = [np.r_[row, row[:RANKS]]]
    elif case == "world":
        world = 4
    elif case == "layer":
        layer = 4
    elif case == "range":
        rows = [np.r_[row[:-1], E]]
    path = _save(tmp_path, rows, (layer,), world, name=f"{case}.npz")
    with pytest.raises(ValueError, match=match):
        expert_placement(_config(path), PREFIX.format(3), E, RANKS)


def test_needs_ep_without_eplb(tmp_path):
    path = _save(tmp_path, [np.arange(E)])
    with pytest.raises(ValueError, match="EPLB"):
        expert_placement(_config(path, enable_eplb=True), PREFIX.format(3), E, RANKS)
    with pytest.raises(ValueError, match="expert parallelism"):
        expert_placement(_config(path), PREFIX.format(3), E, 1)


def test_shipped_plan():
    path = initial_placement.resolve(SHIPPED)
    assert os.path.exists(path)
    for layer in LAYERS:
        perm = expert_placement(_config(SHIPPED), PREFIX.format(layer), E, RANKS)
        assert sorted(perm.tolist()) == list(range(E))


# ---------------------------------------------------------------- relabelling


def test_place_rows():
    w = torch.randn(E, 3, 5)
    perm = _perm(1)
    assert torch.equal(place_expert_rows(w, torch.arange(E)), w)
    out = place_expert_rows(w, perm)
    assert torch.equal(out, w[perm])
    # a rank's stacked expert weights: only its rows are filled
    rows = torch.arange(2 * E // RANKS, 3 * E // RANKS)
    part = place_expert_rows(w, perm, rows)
    assert torch.equal(part[rows], w[perm[rows]])


def _moe(x, gate, bias, up, down, norm_scale, top_k=8, ranks=RANKS):
    """A reference of Ergo's routed experts on `ranks` EP ranks: sigmoid
    router with a selection bias, ReLU² experts, a per-expert output RMSNorm,
    the weighted sum of each rank's experts, then the ranks' partial sums in
    rank order."""
    scores = torch.sigmoid(x @ gate.t())
    _, ids = torch.topk(scores + bias, top_k, dim=-1)
    w = scores.gather(-1, ids)
    w = w / w.sum(-1, keepdim=True)
    per = gate.shape[0] // ranks
    out = torch.zeros_like(x)
    for t in range(x.shape[0]):
        partial = [torch.zeros(x.shape[1]) for _ in range(ranks)]
        for k in range(top_k):
            e = int(ids[t, k])
            y = torch.relu(x[t] @ up[e]) ** 2 @ down[e]
            y = y * torch.rsqrt(y.pow(2).mean() + 1e-6) * norm_scale[e]
            partial[e // per] = partial[e // per] + w[t, k] * y
        for p in partial:
            out[t] = out[t] + p
    return out


@pytest.mark.parametrize("within_rank", [True, False])
def test_relabelled_moe(within_rank):
    torch.manual_seed(0)
    h, f, n_tok = 16, 8, 12
    weights = dict(
        gate=torch.randn(E, h),
        bias=torch.randn(E) * 0.1,
        up=torch.randn(E, h, f) * 0.3,
        down=torch.randn(E, f, h) * 0.3,
        norm_scale=torch.rand(E, h) + 0.5,
    )
    x = torch.randn(n_tok, h)
    perm = _perm(2, within_rank)
    placed = {k: place_expert_rows(v, perm) for k, v in weights.items()}
    ref, out = _moe(x, **weights), _moe(x, **placed)
    if within_rank:
        # every expert stays on its rank: the same sums in the same order
        assert torch.equal(out, ref)
    else:
        # the ranks' partial sums are added in another order
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- planner


def test_planner_balances_held_out_steps():
    rng = np.random.default_rng(0)
    # a few hot experts that checkpoint order puts on the same rank
    heat = np.ones(E)
    heat[:6] = 40.0
    counts = rng.poisson(heat * 4, size=(40, 2, E))
    plan, report = make_plan(counts, RANKS, iters=2000)
    assert plan.shape == (2, E)
    for row, (_, _, held_lin, held_plan) in zip(plan, report, strict=True):
        assert sorted(row.tolist()) == list(range(E))
        assert held_plan < held_lin
    # the plan's own imbalance agrees with the report
    rank_of = np.empty(E, dtype=np.int64)
    rank_of[plan[0]] = np.arange(E) // (E // RANKS)
    assert imbalance(counts[28:, 0], rank_of, RANKS) == pytest.approx(report[0][3])


# ---------------------------------------------------------------- counting


def _ids(rng, rows, heat, top_k=8, pad=0):
    """`[rows, top_k]` distinct expert ids drawn by `heat`, the last `pad`
    rows -1."""
    p = heat / heat.sum()
    ids = np.stack([rng.choice(E, top_k, replace=False, p=p) for _ in range(rows)])
    ids[rows - pad :] = -1
    return torch.from_numpy(ids).to(torch.int32)


def _ref(ids, perm=None):
    """Counts by checkpoint expert of expert ids `ids` (id j = checkpoint
    expert perm[j])."""
    ids = ids.flatten().long()
    c = torch.bincount(ids[ids >= 0], minlength=E).numpy()
    if perm is None:
        return c
    out = np.zeros(E, dtype=np.int64)
    out[perm.numpy()] = c
    return out


def test_counting_off():
    sys.modules.pop("vllm.models.ergo.amd.expert_counts", None)
    assert expert_counter(_config(None)) is None
    assert "vllm.models.ergo.amd.expert_counts" not in sys.modules
    sys.modules["vllm.models.ergo.amd.expert_counts"] = expert_counts


def test_counting(tmp_path):
    rng = np.random.default_rng(0)
    heat = np.ones(E)
    heat[:5] = 30.0
    perm = _perm(3)
    c = expert_counts.ExpertCounter(str(tmp_path), rank=0, tp_rank=0)
    c.register(1, E, None)
    c.register(2, E, perm)
    other_tp = expert_counts.ExpertCounter(str(tmp_path / "tp1"), rank=1, tp_rank=1)
    other_tp.register(1, E, None)
    ref = np.zeros((3, 2, E), dtype=np.int64)
    for step in range(3):
        for i, layer in enumerate((1, 2)):
            ids = _ids(rng, 40, heat, pad=3)
            c.count(layer, ids, sharded=step % 2 == 0)
            ref[step, i] = _ref(ids, perm if layer == 2 else None)
        # rows every TP rank routes alike: TP rank 0 counts them
        other_tp.count(1, ids, sharded=False)
    z = np.load(c.flush())
    assert z["counts"].shape == (3, 2, E)
    assert np.array_equal(z["layer_ids"], [1, 2])
    assert np.array_equal(z["counts"], ref)
    # TP rank 1 keeps the steps in line but counts none of these rows
    assert other_tp.step == 2 and other_tp.buf.sum() == 0
    # cleared after the write
    assert c.flush() is None


def test_counting_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(expert_counts, "MAX_STEPS", 2)
    c = expert_counts.ExpertCounter(str(tmp_path), rank=0, tp_rank=0)
    c.register(5, E, None)
    for step in range(3):
        c.count(5, torch.full((4, 8), step, dtype=torch.int32), sharded=True)
    c.flush()
    counts, layer_ids = planner.load_counts([str(tmp_path)])
    assert counts.shape == (3, 1, E) and layer_ids.tolist() == [5]
    assert [int(counts[s, 0, s]) for s in range(3)] == [32, 32, 32]


def test_counts_to_plan(tmp_path):
    """Two ranks count their token shards, the planner makes a plan of the
    summed counts, and the model loads it."""
    rng = np.random.default_rng(1)
    heat = np.ones(E)
    heat[[0, 1, 2, 3, 40, 41]] = 25.0
    ranks = [
        expert_counts.ExpertCounter(str(tmp_path), rank=r, tp_rank=r) for r in (0, 1)
    ]
    for c in ranks:
        for layer in (1, 2):
            c.register(layer, E, None)
    total = np.zeros((30, 2, E), dtype=np.int64)
    for step in range(30):
        for i, layer in enumerate((1, 2)):
            for c in ranks:
                ids = _ids(rng, 16, heat)
                c.count(layer, ids, sharded=True)
                total[step, i] += _ref(ids)
    for c in ranks:
        c.flush()
    counts, layer_ids = planner.load_counts([str(tmp_path)])
    assert np.array_equal(counts, total) and layer_ids.tolist() == [1, 2]
    out = str(tmp_path / "plan.npz")
    planner.main(
        ["--counts", str(tmp_path), "--ep-size", "8", "--iters", "500", "--out", out]
    )
    linear = np.arange(E) // (E // RANKS)
    for i, layer in enumerate((1, 2)):
        perm = expert_placement(_config(out), PREFIX.format(layer), E, RANKS)
        assert sorted(perm.tolist()) == list(range(E))
        rank_of = np.empty(E, dtype=np.int64)
        rank_of[perm.numpy()] = linear
        assert imbalance(total[:, i], rank_of, RANKS) < imbalance(
            total[:, i], linear, RANKS
        )
