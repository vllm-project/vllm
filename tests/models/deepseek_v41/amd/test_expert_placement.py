# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's EPLB initial placement on the AITER MegaMoE experts: the
shipped plan, the MegaMoE loader placing replicas, the AITER profile
registration, the planner that made the shipped plan and the opt-in
expert-load counting that feeds it. CPU, except the counting kernel test."""

import os
import types

import numpy as np
import pytest
import torch

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb import initial_placement
from vllm.models.deepseek_v4.amd import mega_moe
from vllm.models.deepseek_v4.amd.model import _initial_placement_row

SHIPPED = os.path.join(initial_placement.PLANS_DIR, "expert_plan_S49.npz")
# the expert load the shipped plan was fitted on, summed over the DP ranks
COUNTS = os.path.join(
    os.path.dirname(__file__), "data", "expert_counts_agentx_c1024.npz"
)
# the expert load of the prefill instances the shipped prefill plans were
# fitted on
PREFILL_COUNTS = os.path.join(
    os.path.dirname(__file__), "data", "expert_counts_agentx_prefill.npz"
)


def _experts(
    monkeypatch,
    plan: str | None,
    rank: int,
    redundant: int = 0,
    fuse_shared: bool = False,
    registered: list[int] | None = None,
):
    """One MegaMoE layer (layer 7) of EP rank `rank` of 8; `registered`
    collects the experts-per-rank the AITER profile registration was asked
    for."""
    monkeypatch.setattr(
        mega_moe,
        "get_ep_group",
        lambda: types.SimpleNamespace(rank_in_group=rank, world_size=8),
    )
    calls = registered if registered is not None else []
    monkeypatch.setattr(
        mega_moe, "_register_aiter_profile", lambda epr, *a: calls.append(epr)
    )
    parallel_config = types.SimpleNamespace(
        enable_eplb=plan is not None or redundant > 0,
        eplb_config=EPLBConfig(initial_placement=plan),
    )
    prefix = "model.layers.7.ffn.experts"
    cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8192),
    )
    return mega_moe.DeepseekV4AiterMegaMoEExperts(
        cfg,
        num_experts=384 + redundant,
        num_logical_experts=384,
        phys2log=_initial_placement_row(
            parallel_config, prefix, 384, 384 + redundant, 8
        ),
        top_k=6,
        hidden_size=64,
        intermediate_size=64,
        swiglu_limit=10.0,
        fuse_shared_expert=fuse_shared,
        prefix=prefix,
    )


@pytest.mark.parametrize(
    ("plan", "redundant", "fuse_shared", "expected"),
    [
        (None, 0, False, []),
        ("expert_plan_S49.npz", 8, False, [49]),
        (None, 0, True, [49]),
        ("expert_plan_S49.npz", 8, True, [50]),
    ],
)
def test_aiter_profile_keyed_on_aiter_slots(
    monkeypatch, plan, redundant, fuse_shared, expected
):
    """The profile registration asks for the experts per rank AITER sees,
    the fused shared expert's slot included."""
    registered: list[int] = []
    _experts(monkeypatch, plan, 0, redundant, fuse_shared, registered)
    assert registered == expected


def test_shipped_plan_resolves_and_fits():
    plan = initial_placement.load(initial_placement.resolve("expert_plan_S49.npz"))
    assert plan.path == SHIPPED and plan.world == 8
    # the DSpark draft rows the planner also writes are not loaded
    assert sorted(plan.layers) == list(range(40))
    for layer in range(40):
        assert len(plan.row(layer, 384, 392, 8)) == 392
    with pytest.raises(ValueError, match="set num_redundant_experts to 8"):
        plan.row(0, 384, 384, 8)


def test_megamoe_loader_places_replicas(monkeypatch):
    """Each rank allocates S slots and gets every logical expert its slots
    hold; without a plan the default placement is unchanged."""
    row = initial_placement.load(SHIPPED).row(7, 384, 392, 8)
    for rank in (0, 5):
        ex = _experts(monkeypatch, "expert_plan_S49.npz", rank, redundant=8)
        assert ex.num_routed_local_experts == 49 and ex.w13_weight.shape[0] == 49
        local = row[rank * 49 : (rank + 1) * 49]
        for e in range(384):
            w = torch.full((64, 32), e % 251, dtype=torch.uint8)
            got = ex.weight_loader(
                ex.w13_weight, w, "w13", "w1", e, return_success=True
            )
            assert got == (e in local)
        want = torch.tensor(local % 251, dtype=torch.uint8)
        assert torch.equal(ex.w13_weight.data[:, :64, 0], want[:, None].expand(49, 64))
    default = _experts(monkeypatch, None, 2)
    assert default.phys2log is None and default.num_routed_local_experts == 48
    w = torch.zeros(64, 32, dtype=torch.uint8)
    assert default.weight_loader(default.w2_weight, w, "w2", "w2", 96, True)
    assert not default.weight_loader(default.w2_weight, w, "w2", "w2", 95, True)


def test_model_reports_the_loaded_placement(monkeypatch):
    """EPLB starts from the placement the experts loaded in."""
    from vllm.models.deepseek_v41.amd.model import DeepseekV4MixtureOfExperts

    layers = [
        types.SimpleNamespace(experts=types.SimpleNamespace(phys2log=r))
        for r in (np.arange(392) % 384, np.arange(392)[::-1] % 384)
    ]
    model = types.SimpleNamespace(moe_mlp_layers=layers)
    got = DeepseekV4MixtureOfExperts.initial_physical_to_logical_map(model)
    assert got is not None
    assert got.dtype == torch.int64 and got.shape == (2, 392)
    for layer in layers:
        layer.experts.phys2log = None
    assert DeepseekV4MixtureOfExperts.initial_physical_to_logical_map(model) is None


def test_aiter_profile_registration(monkeypatch):
    mc = pytest.importorskip(
        "aiter.ops.flydsl.kernels.mega_moe.mega_moe_config",
        reason="needs AITER's MegaMoE config",
    )
    if not any(p.name == "v41_flash_ep8" for p in mc._NETWORKS):
        pytest.skip("this AITER has no v41_flash_ep8 profile")
    monkeypatch.setattr(mc, "_NETWORKS", mc._NETWORKS)
    mc.build_mega_moe_bundle_plan.cache_clear()
    register = mega_moe._register_aiter_profile
    base = mc._match_network(49, 5120, 2304)
    assert register(17, 5120, 2304) is False
    assert register(49, 7168, 2048) is False
    if base is not None:  # AITER already covers it
        assert register(49, 5120, 2304) is False
        return
    assert register(49, 5120, 2304) is True
    prof = mc._match_network(49, 5120, 2304)
    assert prof is not None and prof.experts_per_rank == 49
    assert register(49, 5120, 2304) is False  # idempotent
    tuned = mc.select_mega_moe_config(
        4096, 32768, experts_per_rank=49, model_dim=5120, inter_dim=2304
    )
    ref = mc.select_mega_moe_config(
        4096, 32768, experts_per_rank=48, model_dim=5120, inter_dim=2304
    )
    assert tuned.stage2 == ref.stage2
    mc.build_mega_moe_bundle_plan.cache_clear()


def test_shipped_plan_balances_measured_load():
    """Routes drawn from the measured per-layer expert popularity through
    EPLB's replica hash: the per-rank load max/mean drops well below the
    default placement's."""
    from vllm.models.deepseek_v41.amd import expert_placement_plan as PL

    plan = initial_placement.load(SHIPPED)
    with np.load(COUNTS) as z:
        decode = z["counts_decode"].astype(np.float64)
    rng = np.random.default_rng(0)
    plan_ratio, default_ratio = [], []
    for layer in (0, 11, 22, 33, 39):
        row = plan.row(layer, 384, 392, 8)
        plan_ratio.append(PL.step_imbalance(decode[layer], row, layer, 324, 6, 20, rng))
        default_ratio.append(
            PL.step_imbalance(decode[layer], np.arange(384), layer, 324, 6, 20, rng)
        )
    assert np.mean(plan_ratio) < 1.08 < np.mean(default_ratio) - 0.3


def test_planner_reproduces_shipped_plan(tmp_path, capsys):
    """The planner CLI on the measured counts writes the shipped plan's
    arrays, bit for bit."""
    from vllm.models.deepseek_v41.amd import expert_placement_plan

    out = str(tmp_path / "plan.npz")
    expert_placement_plan.main(["--counts", COUNTS, "--out", out, "--slots", "49"])
    assert "wrote" in capsys.readouterr().out
    with np.load(out) as got, np.load(SHIPPED) as want:
        for k in ("phys2log", "layer_ids", "draft_phys2log", "draft_layer_ids"):
            assert got[k].dtype == want[k].dtype and np.array_equal(got[k], want[k])
        assert int(got["world_size"]) == int(want["world_size"]) == 8


@pytest.mark.parametrize("ranks", [4, 2])
def test_planner_reproduces_shipped_prefill_plans(tmp_path, ranks):
    """`--ranks`: the prefill-instance plans are the planner's output on the
    prefill counts, bit for bit, with no redundant experts."""
    from vllm.models.deepseek_v41.amd import expert_placement_plan

    out = str(tmp_path / "plan.npz")
    slots = 384 // ranks
    expert_placement_plan.main(
        ["--counts", PREFILL_COUNTS, "--out", out, "--mode", "all"]
        + ["--ranks", str(ranks), "--slots", str(slots)]
    )
    plan = initial_placement.load(
        initial_placement.resolve(f"expert_plan_EP{ranks}_prefill.npz")
    )
    assert plan.world == ranks and plan.num_redundant_experts(384, ranks) == 0
    with np.load(out) as got, np.load(plan.path) as want:
        for k in ("phys2log", "layer_ids", "world_size"):
            assert got[k].dtype == want[k].dtype and np.array_equal(got[k], want[k])
    with np.load(PREFILL_COUNTS) as z:
        prefill = z["counts_prefill"]
    for layer in range(40):
        row = plan.row(layer, 384, 384, ranks)
        assert expert_placement_plan.rank_imbalance(prefill[layer], row, ranks) < 1.001


def test_planner_rules(tmp_path):
    """Replicas go to the hottest experts, at most one per rank; every expert
    keeps a slot; the plan balances both objectives."""
    from vllm.models.deepseek_v41.amd import expert_placement_plan as PL

    rng = np.random.default_rng(7)
    decode = (rng.zipf(1.6, size=(2, 384)) * 100).astype(np.int64)
    prefill = rng.permutation(decode.T).T  # other hot experts in prefill
    counts = dict(
        counts_decode=decode,
        counts_prefill=prefill,
        layer_ids=np.array([0, 1]),
        draft_counts_decode=decode[:1, :128],
        draft_counts_prefill=prefill[:1, :128],
        draft_layer_ids=np.array([40]),
    )
    plan = PL.make_plan(counts, 52)
    assert plan["phys2log"].shape == (2, 8 * 52)
    assert plan["draft_phys2log"].shape == (1, 8 * PL.default_draft_slots(52))
    for row, d, p in zip(plan["phys2log"], decode, prefill):
        nrep = np.bincount(row, minlength=384)
        assert nrep.min() == 1 and nrep.max() <= 8
        for r in range(8):
            assert len(set(row[r * 52 : (r + 1) * 52])) == 52
        hot = np.argmax(np.maximum(d / d.sum(), p / p.sum()))
        assert nrep[hot] == nrep.max() > 1
        ident = np.arange(384)
        for load in (d, p):
            assert PL.rank_imbalance(load, row) < PL.rank_imbalance(load, ident)
            assert PL.rank_imbalance(load, row) < 1.1
    f = str(tmp_path / "p.npz")
    np.savez(f, **plan)
    assert len(initial_placement.load(f).row(1, 384, 8 * 52, 8)) == 8 * 52
    with pytest.raises(ValueError, match="slots for 384 experts"):
        PL.replicate(np.ones((1, 384)), 8 * 384 + 1)


def test_expert_counts_opt_in(monkeypatch):
    """`VLLM_DSV41_EXPERT_COUNTS` picks the counting model state and the
    MegaMoE count hook; unset, neither runs."""
    from vllm.models.deepseek_v41.amd.model import DeepseekV41LLMForCausalLM
    from vllm.models.deepseek_v41.amd.model_state import DeepseekV41RocmModelState
    from vllm.models.deepseek_v41.amd.vl_model import DeepseekV41ForCausalLM

    monkeypatch.delenv("VLLM_DSV41_EXPERT_COUNTS", raising=False)
    rocm_state = DeepseekV41RocmModelState
    assert DeepseekV41LLMForCausalLM.get_model_state_cls() is rocm_state
    assert not _experts(monkeypatch, None, 0)._count_experts
    monkeypatch.setenv("VLLM_DSV41_EXPERT_COUNTS", "/tmp/counts")
    for model in (DeepseekV41LLMForCausalLM, DeepseekV41ForCausalLM):
        cls = model.get_model_state_cls()
        assert cls.__name__ == "ExpertCountsModelState"
        assert issubclass(cls, rocm_state)
    assert _experts(monkeypatch, None, 0)._count_experts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_expert_counts_graph_replay(tmp_path, monkeypatch):
    """Counts under CUDA graph replay and eager steps equal the bincount of
    the routed ids on real rows, split by step kind; what ran before the
    capture is dropped; the planner reads the dump."""
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.models.deepseek_v41.amd import expert_counts as EC
    from vllm.models.deepseek_v41.amd import expert_placement_plan

    monkeypatch.setattr(EC, "_S", EC._State())
    EC.configure(str(tmp_path), 3)
    layers = [
        ("model.layers.0.ffn.experts", 384, 6),
        ("model.layers.39.ffn.experts", 384, 6),
        ("model.layers.40.ffn.experts", 128, 3),
    ]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    max_rows = 4096
    is_padding = torch.ones(max_rows, dtype=torch.bool, device=dev)
    ref = {name: np.zeros((2, n), np.int64) for name, n, _ in layers}

    def rand_ids(m, n, k):
        ids = torch.rand(m, n, device=dev, generator=g).argsort(1)[:, :k].int()
        ids[torch.rand(m, device=dev, generator=g) < 0.1] = -1
        return ids

    def run(ids_list):
        for (name, n, _), ids in zip(layers, ids_list):
            EC.count(name, n, ids)

    def expect(kind, real, ids_list):
        for (name, n, _), ids in zip(layers, ids_list):
            x = ids[:real].cpu().numpy().ravel()
            ref[name][kind] += np.bincount(x[x >= 0], minlength=n)

    cfg = VllmConfig()
    with torch.inference_mode(), set_forward_context(None, cfg, is_padding=is_padding):
        EC.step_begin(True)
        is_padding.fill_(False)
        run([rand_ids(64, n, k) for _, n, k in layers])  # dropped: before capture
        rows = 192
        static = [rand_ids(rows, n, k) for _, n, k in layers]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run(static)
        steps = [0, 0]
        for step in range(12):
            kind = int(step % 3 == 2)
            EC.step_begin(bool(kind))
            steps[kind] += 1
            if step % 4 == 3:  # eager, prefill-sized
                m = int(torch.randint(500, max_rows, (1,)).item())
                real = int(torch.randint(1, m + 1, (1,)).item())
                ids_list = [rand_ids(m, n, k) for _, n, k in layers]
            else:
                m, real = rows, int(torch.randint(0, rows + 1, (1,)).item())
                for (_, n, k), ids in zip(layers, static):
                    ids.copy_(rand_ids(rows, n, k))
                ids_list = static
            is_padding[:real].fill_(False)
            is_padding[real:].fill_(True)
            if ids_list is static:
                graph.replay()
            else:
                run(ids_list)
            expect(kind, real, ids_list)
        torch.accelerator.synchronize()
    assert EC._S.buf is not None
    path = EC._write(EC._S.buf.cpu().numpy())
    assert path == str(tmp_path / "expert_counts_dp3.npz")
    with np.load(path) as z:
        assert list(z["layer_ids"]) == [0, 39] and list(z["draft_layer_ids"]) == [40]
        for i, name in enumerate(n for n, _, _ in layers[:2]):
            assert np.array_equal(z["counts_decode"][i], ref[name][0])
            assert np.array_equal(z["counts_prefill"][i], ref[name][1])
        assert np.array_equal(z["draft_counts_decode"][0], ref[layers[2][0]][0])
        assert np.array_equal(z["draft_counts_prefill"][0], ref[layers[2][0]][1])
        assert (int(z["steps_decode"]), int(z["steps_prefill"])) == tuple(steps)
    counts = expert_placement_plan.load_counts([str(tmp_path)])
    assert counts["counts_decode"].shape == (2, 384)
