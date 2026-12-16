# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for load-time zero-data EP expert dispersion."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from safetensors.torch import save_file

from vllm.config.parallel import EPLBConfig, ParallelConfig, PCLBConfig
from vllm.distributed.eplb.init_disperse import (
    _PERM_CACHE,
    build_init_disperse_permutations,
    compute_dispersion_grams,
    disperse_from_gram,
    home_rank_to_bijection,
    permute_moe_weights,
)


def _make_clustered_gates(
    n_layers: int,
    num_experts: int,
    hidden_size: int,
    n_clusters: int = 8,
    seed: int = 123,
) -> list[np.ndarray]:
    """Build synthetic multi-layer gate weights sharing a low-rank domain
    subspace with contiguous expert clusters (worst case for linear EP)."""
    rng = np.random.default_rng(seed)
    # Shared cross-layer semantic cluster directions plus common-mode axis.
    common = rng.normal(0.0, 1.0, size=(1, hidden_size)).astype(np.float32)
    common /= np.linalg.norm(common)
    basis = rng.normal(0.0, 1.0, size=(n_clusters, hidden_size)).astype(np.float32)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)

    cluster_size = num_experts // n_clusters
    gates: list[np.ndarray] = []
    for li in range(n_layers):
        # Smooth depth drift so adjacent layers align more closely than far ones.
        drift = rng.normal(0.0, 0.15, size=(n_clusters, hidden_size)).astype(np.float32)
        layer_dirs = basis + 0.05 * li * drift
        w = np.empty((num_experts, hidden_size), dtype=np.float32)
        for e in range(num_experts):
            cid = min(e // cluster_size, n_clusters - 1)
            noise = rng.normal(0.0, 0.35, size=(hidden_size,)).astype(np.float32)
            noise /= np.linalg.norm(noise)
            w[e] = 0.4 * common[0] + 1.0 * layer_dirs[cid] + 0.6 * noise
        gates.append(w)
    return gates


def test_dispersion_correlation_matrix_properties():
    """Shared-covariance routing correlation matrices must be symmetric, PSD,
    unit-diagonal, bounded in [-1, 1], positive within semantic clusters, and
    negative across opposing clusters."""
    gates = _make_clustered_gates(
        n_layers=3, num_experts=32, hidden_size=64, n_clusters=4
    )
    grams = compute_dispersion_grams(gates)
    assert grams.shape == (3, 32, 32)
    for g in grams:
        assert np.allclose(g, g.T, atol=1e-12)
        assert np.allclose(np.diag(g), 1.0, atol=1e-12)
        assert g.min() >= -1.0 - 1e-9
        assert g.max() <= 1.0 + 1e-9
        assert np.linalg.eigvalsh(g).min() >= -1e-6
        # Same-cluster pairs must correlate higher than cross-cluster pairs.
        intra = g[:8, :8][~np.eye(8, dtype=bool)].mean()
        inter = g[:8, 8:].mean()
        assert intra > 0.3
        assert inter < 0.0


def test_compute_dispersion_grams_matches_rectified_probe_formula():
    """Multi-layer grams must match centered ReLU responses across unit probes."""
    rng = np.random.default_rng(7)
    gates = [rng.normal(size=(12, 32)).astype(np.float32) for _ in range(3)]
    grams = compute_dispersion_grams(gates)

    u = np.stack([g - g.mean(axis=0, keepdims=True) for g in gates]).astype(np.float64)
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    probes = u.reshape(-1, 32)
    expected = np.stack([np.corrcoef(np.maximum(0.0, v @ probes.T)) for v in u])
    np.testing.assert_allclose(grams, expected, atol=1e-5)


@pytest.mark.parametrize("n_layers", [1, 4])
def test_compute_dispersion_grams_and_anticluster_reduction(n_layers):
    """Parameter-free shared-covariance cubic dispersion must produce symmetric
    Grams and disperse contiguous domain clusters across EP ranks far below
    linear EP."""
    num_experts, ep_size, hidden_size = 32, 4, 64
    gates = _make_clustered_gates(
        n_layers=n_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        n_clusters=ep_size,
    )
    grams = compute_dispersion_grams(gates)
    assert grams.shape == (n_layers, num_experts, num_experts)

    ident_home = np.repeat(np.arange(ep_size, dtype=np.int32), num_experts // ep_size)
    for li in range(n_layers):
        g = grams[li]
        assert np.allclose(g, g.T, atol=1e-10)
        assert np.allclose(np.diag(g), 1.0, atol=1e-10)

        home = disperse_from_gram(g, ep_size=ep_size, layer_seed=li, n_restarts=4)
        counts = np.bincount(home, minlength=ep_size)
        assert np.all(counts == num_experts // ep_size)

        # Intra-rank Gram sum must strictly beat contiguous linear placement.
        def intra_sum(gram_mat: np.ndarray, assign: np.ndarray) -> float:
            return float(
                sum(
                    gram_mat[np.ix_(assign == r, assign == r)].sum()
                    for r in range(ep_size)
                )
            )

        assert intra_sum(g, home) < intra_sum(g, ident_home)

        # Each contiguous semantic cluster (size 8) should spread evenly across
        # the 4 EP ranks rather than concentrating on a single rank.
        for c in range(ep_size):
            c_ranks = home[c * 8 : (c + 1) * 8]
            assert np.bincount(c_ranks, minlength=ep_size).max() <= 3


@pytest.mark.parametrize("placement", ["linear", "round_robin"])
@pytest.mark.parametrize("num_experts,ep_size", [(32, 8), (30, 8), (16, 4)])
def test_home_rank_to_bijection_matches_expert_map(placement, num_experts, ep_size):
    """Bijection must map every checkpoint expert to the exact EP rank chosen by
    disperse_from_gram under both linear and round_robin placement strategies."""
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    rng = np.random.default_rng(99)
    x = rng.normal(size=(num_experts, 32))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    home = disperse_from_gram(x @ x.T, ep_size=ep_size, layer_seed=3, n_restarts=4)
    n2o = home_rank_to_bijection(home, ep_size=ep_size, placement=placement)

    assert np.array_equal(np.sort(n2o), np.arange(num_experts, dtype=np.int32))

    # Verify every new global id lands on the target EP rank of its source expert.
    for r in range(ep_size):
        _, emap, _ = determine_expert_map(
            ep_size=ep_size,
            ep_rank=r,
            global_num_experts=num_experts,
            expert_placement_strategy=placement,
        )
        assert emap is not None
        local_new_ids = torch.nonzero(emap >= 0, as_tuple=False).flatten().numpy()
        for e_new in local_new_ids:
            e_old = int(n2o[e_new])
            assert int(home[e_old]) == r


@pytest.mark.parametrize("scoring", ["sigmoid", "sqrtsoftplus"])
def test_permuted_moe_numerical_equivalence(scoring):
    """Synchronously permuting gate.weight/bias and expert FFN weights must be
    numerically invariant for MoE outputs (pure permutation symmetry)."""
    torch.manual_seed(0)
    num_tokens, hidden, inter, num_experts, top_k, ep_size = 16, 32, 16, 16, 4, 4

    x = torch.randn(num_tokens, hidden)
    gate_w = torch.randn(num_experts, hidden)
    gate_b = torch.randn(num_experts)
    w1 = torch.randn(num_experts, inter, hidden)
    w3 = torch.randn(num_experts, inter, hidden)
    w2 = torch.randn(num_experts, hidden, inter)

    grams = compute_dispersion_grams([gate_w.numpy()])
    home = disperse_from_gram(grams[0], ep_size=ep_size, layer_seed=0, n_restarts=4)
    n2o = torch.from_numpy(home_rank_to_bijection(home, ep_size=ep_size)).long()

    def run_moe(gw, gb, ew1, ew3, ew2):
        logits = x @ gw.T
        if scoring == "sigmoid":
            scores = torch.sigmoid(logits)
        else:
            scores = torch.sqrt(F.softplus(logits))
        biased = scores + gb.unsqueeze(0)
        topk_idx = torch.topk(biased, k=top_k, dim=-1).indices
        topk_w = torch.gather(scores, 1, topk_idx)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(x)
        for ti in range(num_tokens):
            for ki in range(top_k):
                e = int(topk_idx[ti, ki])
                h = F.silu(x[ti] @ ew1[e].T) * (x[ti] @ ew3[e].T)
                out[ti] += topk_w[ti, ki] * (h @ ew2[e].T)
        return out

    out_orig = run_moe(gate_w, gate_b, w1, w3, w2)
    out_perm = run_moe(gate_w[n2o], gate_b[n2o], w1[n2o], w3[n2o], w2[n2o])
    torch.testing.assert_close(out_perm, out_orig, atol=1e-5, rtol=1e-5)


class _FakeEPGroup:
    """In-process multi-rank mock of GroupCoordinator for broadcast/all_gather."""

    def __init__(self, world_size: int, rank: int, shared: dict):
        self.world_size = world_size
        self.rank_in_group = rank
        self._shared = shared

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.rank_in_group == src:
            self._shared["bcast"] = tensor.clone()
        else:
            tensor.copy_(self._shared["bcast"])
        return tensor

    def all_gather(self, tensor: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self._shared.setdefault("gather", {})[self.rank_in_group] = tensor.clone()
        return torch.cat(
            [self._shared["gather"][r] for r in range(self.world_size)], dim=dim
        )


def test_build_init_disperse_permutations_distributed_sharding(monkeypatch, tmp_path):
    """Sharded multi-rank solve must produce identical bijections on every EP
    rank and match a single-process reference solve bit-for-bit."""
    n_layers, num_experts, hidden, ep_size = 5, 16, 32, 4
    gates = _make_clustered_gates(n_layers, num_experts, hidden, n_clusters=ep_size)

    tensors = {
        f"layers.{li}.ffn.gate.weight": torch.from_numpy(gates[li])
        for li in range(n_layers)
    }
    shard = "model-00001-of-00001.safetensors"
    save_file(tensors, str(tmp_path / shard))
    with open(tmp_path / "model.safetensors.index.json", "w") as f:
        json.dump({"weight_map": {k: shard for k in tensors}}, f)

    # Disabled path must short-circuit and return None.
    assert (
        build_init_disperse_permutations(
            model_dir=str(tmp_path),
            gate_key_template="layers.{}.ffn.gate.weight",
            layer_ids=list(range(n_layers)),
            num_routed_experts=num_experts,
            ep_size=ep_size,
            enabled=False,
        )
        is None
    )

    shared: dict = {}
    import vllm.distributed.eplb.init_disperse as mod

    grams_ref = compute_dispersion_grams(gates)
    rows_per_rank = (n_layers + ep_size - 1) // ep_size
    shared["gather"] = {}
    for r in range(ep_size):
        lt = torch.zeros((rows_per_rank, num_experts), dtype=torch.int32)
        for k, row in enumerate(range(r, n_layers, ep_size)):
            home = disperse_from_gram(
                grams_ref[row], ep_size=ep_size, layer_seed=row, n_restarts=4
            )
            lt[k].copy_(torch.from_numpy(home_rank_to_bijection(home, ep_size=ep_size)))
        shared["gather"][r] = lt

    reference = shared["gather"].copy()
    per_rank_results = []
    for r in range(ep_size):
        _PERM_CACHE.clear()
        fake_group = _FakeEPGroup(ep_size, r, shared)
        monkeypatch.setattr(mod, "get_ep_group", lambda g=fake_group: g)
        perms = build_init_disperse_permutations(
            model_dir=str(tmp_path),
            gate_key_template="layers.{}.ffn.gate.weight",
            layer_ids=list(range(n_layers)),
            num_routed_experts=num_experts,
            ep_size=ep_size,
            enabled=True,
            n_restarts=4,
            device="cpu",
        )
        assert perms is not None
        for lid, n2o in perms[0].items():
            expected = reference[lid % ep_size][lid // ep_size]
            assert torch.equal(n2o, expected)
        per_rank_results.append(perms)

    n2o_0, o2n_0 = per_rank_results[0]
    for r in range(1, ep_size):
        n2o_r, o2n_r = per_rank_results[r]
        for li in range(n_layers):
            assert torch.equal(n2o_0[li], n2o_r[li])
            assert torch.equal(o2n_0[li], o2n_r[li])
            # Verify inverse consistency: o2n[n2o[i]] == i.
            assert torch.equal(
                o2n_0[li][n2o_0[li]], torch.arange(num_experts, dtype=torch.int64)
            )


def test_per_layer_filter_preserves_gate_expert_and_scale_alignment(tmp_path):
    """Two layers place different checkpoint experts in local slot zero."""
    from vllm.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator,
    )

    checkpoint = {}
    perms = {}
    local_expert_ids = {}
    for layer, order in enumerate(([2, 0, 1], [1, 2, 0])):
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe"
        n2o = torch.tensor(order)
        perms[prefix] = n2o, n2o.argsort()
        local_expert_ids[prefix] = {order[0]}
        checkpoint[f"{prefix}.gate.weight"] = torch.arange(3).reshape(3, 1)
        checkpoint[f"{prefix}.gate.e_score_correction_bias"] = torch.arange(3) + 10
        for e in range(3):
            key = f"{prefix}.experts.{e}.w1"
            checkpoint[f"{key}.weight_packed"] = torch.tensor([e])
            checkpoint[f"{key}.weight_scale"] = torch.tensor([20 + e])
    path = str(tmp_path / "model.safetensors")
    save_file(checkpoint, path)
    weights = safetensors_weights_iterator(
        [path], False, local_expert_ids=local_expert_ids
    )
    loaded = dict(permute_moe_weights(weights, perms))
    for prefix, (n2o, _) in perms.items():
        assert torch.equal(loaded[f"{prefix}.gate.weight"].flatten(), n2o)
        assert torch.equal(loaded[f"{prefix}.gate.e_score_correction_bias"], n2o + 10)
        for slot, old in enumerate(n2o.tolist()):
            key = f"{prefix}.experts.{slot}.w1"
            assert loaded[f"{key}.weight_scale"].item() == 20 + old
            if slot == 0:
                assert loaded[f"{key}.weight_packed"].item() == old
            else:
                assert f"{key}.weight_packed" not in loaded


def test_pclb_predict_load_config_validation_and_autotune_hash(monkeypatch):
    """predict_load must enforce kK=0 (rejecting kk and num_redundant_experts > 0),
    require EP, and not invalidate FlashInfer autotune cache keys."""
    from vllm.config.utils import hash_config
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        _normalize_parallel_config_for_hash,
    )

    monkeypatch.setattr("vllm.config.parallel.current_platform.device_count", lambda: 8)

    assert EPLBConfig().pclb.predict_load is False

    # Static EP (enable_eplb=False, kK=0) succeeds.
    pc_static = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=False,
        eplb_config=EPLBConfig(pclb=PCLBConfig(predict_load=True)),
    )
    assert pc_static.eplb_config.pclb.predict_load is True
    assert pc_static.eplb_config.num_redundant_experts == 0

    # enable_eplb=True with kK=0 also succeeds when experts divide ep_size.
    pc_eplb_k0 = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            pclb=PCLBConfig(predict_load=True), num_redundant_experts=0
        ),
    )
    assert pc_eplb_k0.eplb_config.pclb.predict_load is True
    assert pc_eplb_k0.eplb_config.num_redundant_experts == 0

    # Passing unsupported kk field must fail validation.
    with pytest.raises(ValidationError):
        PCLBConfig(predict_load=True, kk=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PCLBConfig(predict_load=True, kk=2)  # type: ignore[call-arg]

    # Passing num_redundant_experts > 0 with predict_load=True must fail.
    for enable_eplb in (False, True):
        with pytest.raises(ValueError, match="kK=0"):
            ParallelConfig(
                data_parallel_size=2,
                enable_expert_parallel=True,
                enable_eplb=enable_eplb,
                eplb_config=EPLBConfig(
                    pclb=PCLBConfig(predict_load=True), num_redundant_experts=2
                ),
            )

    # predict_load without enable_expert_parallel must fail.
    with pytest.raises(ValueError, match="enable_expert_parallel"):
        ParallelConfig(
            data_parallel_size=2,
            enable_expert_parallel=False,
            eplb_config=EPLBConfig(pclb=PCLBConfig(predict_load=True)),
        )

    # Auto-computing non-zero min_redundant with predict_load=True must fail.
    pc_auto = ParallelConfig(
        data_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(pclb=PCLBConfig(predict_load=True)),
    )
    with pytest.raises(ValueError, match="kK=0"):
        pc_auto.compute_eplb_num_redundant_experts(num_logical_experts=30)

    # Enabling predict_load does not change kernel shapes, so the normalized
    # FlashInfer autotune cache key must stay identical.
    base_pc = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=False,
        eplb_config=EPLBConfig(pclb=PCLBConfig(predict_load=False)),
    )
    assert hash_config(_normalize_parallel_config_for_hash(base_pc)) == hash_config(
        _normalize_parallel_config_for_hash(pc_static)
    )


def test_default_loader_disables_ep_weight_filter_when_predict_load_enabled(
    monkeypatch,
):
    """Layer-uniform EP weight filtering must be bypassed when per-layer
    predict_load dispersion is active."""
    from vllm.config.load import LoadConfig

    monkeypatch.setattr("vllm.config.parallel.current_platform.device_count", lambda: 8)

    try:
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    except ImportError as exc:
        pytest.skip(f"Skipping DefaultModelLoader import without CUDA ext: {exc}")

    pc = ParallelConfig(
        data_parallel_size=2,
        enable_expert_parallel=True,
        enable_ep_weight_filter=True,
        enable_eplb=False,
        eplb_config=EPLBConfig(pclb=PCLBConfig(predict_load=True)),
    )
    fake_vllm_cfg = SimpleNamespace(parallel_config=pc)
    fake_model_cfg = SimpleNamespace(is_moe=True, get_num_experts=lambda: 16)

    import vllm.config as vllm_config_mod

    monkeypatch.setattr(
        vllm_config_mod, "get_current_vllm_config", lambda: fake_vllm_cfg
    )

    loader = DefaultModelLoader(LoadConfig())
    loader._init_ep_weight_filter(torch.nn.Linear(2, 2), fake_model_cfg)
    assert loader.local_expert_ids is None
    assert not loader.ep_filter_enabled
