# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for load-time zero-data EP expert dispersion."""

from __future__ import annotations

import json
from datetime import timedelta
from itertools import product

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig, ParallelConfig
from vllm.distributed.eplb.init_disperse import (
    _compute_probe_grams,
    _gram_to_correlation,
    _solve_layer,
)
from vllm.distributed.eplb.initial_placement import (
    EpWeightPlan,
    ExpertLayout,
    InitialPlacement,
    get_expert_layout,
    linear_rank_capacities,
)


def test_rectified_probe_formula():
    rng = np.random.default_rng(7)
    gates = rng.normal(size=(3, 12, 32)).astype(np.float32)
    raw = _compute_probe_grams(list(torch.from_numpy(gates)), torch.device("cpu"))
    grams = np.stack([_gram_to_correlation(g) for g in raw.numpy()])

    u = (gates - gates.mean(axis=1, keepdims=True)).astype(np.float64)
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    probes = u.reshape(-1, 32)
    expected = np.stack([np.corrcoef(np.maximum(0.0, v @ probes.T)) for v in u])
    np.testing.assert_allclose(grams, expected, atol=1e-5)


@pytest.mark.parametrize("n_layers", [1, 4])
def test_dispersion_reduces_intra_rank_correlation(n_layers):
    """Four contiguous clusters should spread across the four linear EP ranks."""
    rng = torch.Generator().manual_seed(123)
    basis = torch.eye(4, 64).repeat_interleave(8, dim=0)
    gates = [
        basis + 0.075 * torch.randn(32, 64, generator=rng) for _ in range(n_layers)
    ]
    grams = _compute_probe_grams(gates, torch.device("cpu"))
    linear = np.arange(32) // 8
    for lid, raw in enumerate(grams.numpy()):
        g = _gram_to_correlation(raw)
        np.testing.assert_allclose(g, g.T, atol=1e-12)
        np.testing.assert_allclose(np.diag(g), 1.0, atol=1e-12)
        assert np.abs(g).max() <= 1.0 + 1e-9
        assert np.linalg.eigvalsh(g).min() >= -1e-6
        assert g[:8, :8][~np.eye(8, dtype=bool)].mean() > 0.3
        assert g[:8, 8:].mean() < 0

        order = _solve_layer(raw, (8,) * 4, lid)
        np.testing.assert_array_equal(np.sort(order), np.arange(32))
        same_rank = linear[:, None] == linear
        assert g[np.ix_(order, order)][same_rank].sum() < g[same_rank].sum()
        for slots in order.reshape(4, 8):
            assert np.bincount(slots // 8).max() <= 3


def test_inkling_dispersion_matches_padded_ep_slots():
    """Each group of identical experts fits once per rank on the padded layout."""
    from vllm.model_executor.layers.fused_moe.expert_map_manager import (
        determine_expert_map,
    )

    groups = np.repeat(np.arange(22), [12] * 14 + [11] * 8)
    caps = linear_rank_capacities(256, 12, padded=True)
    layout = ExpertLayout(torch.nn.Module(), [2], caps, ("model.layers.{}.mlp",))
    order = _solve_layer(np.equal.outer(groups, groups), caps, 2)
    plan = EpWeightPlan.from_placement(InitialPlacement({2: order}, 12), layout)
    for rank in range(12):
        _, expert_map, _ = determine_expert_map(12, rank, 264)
        assert expert_map is not None
        loaded = plan.new_to_old[2][expert_map[:256] >= 0]
        assert plan.local_expert_ids(rank)["model.layers.2.mlp"] == set(loaded.tolist())
        assert np.unique(groups[loaded.numpy()]).size == len(loaded)


def _checkpoint_gates():
    rng = torch.Generator().manual_seed(42)
    return [torch.randn(15, 32, generator=rng) for _ in range(3)]


def _solve_on_rank(rank, path):
    from vllm.config import ModelConfig
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    class Checkpoint(torch.nn.Module):
        ep_weight_plan: EpWeightPlan | None = None

        def get_expert_layout(self, ep_size):
            caps = linear_rank_capacities(15, ep_size)
            return ExpertLayout(self, [0, 1, 2], caps, ("layers.{}.ffn",))

        def load_weights(self, weights):
            if self.ep_weight_plan is not None:
                weights = self.ep_weight_plan.permute_moe_weights(weights)
            self.loaded = dict(weights)

    class Loader(DefaultModelLoader):
        def create_model(self, vllm_config, model_config, prefix=""):
            return Checkpoint()

    indexed = ModelConfig(model=str(path), tokenizer_mode="skip")
    plain = ModelConfig(model=str(path / "tensors"), tokenizer_mode="skip")
    config = VllmConfig(
        parallel_config=ParallelConfig(
            eplb_config=EPLBConfig(initial_placement="covariance"),
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
        )
    )
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"file://{path}/store",
            backend="gloo",
            timeout=timedelta(seconds=60),
        )
        try:
            initialize_model_parallel(tensor_model_parallel_size=2, backend="gloo")
            gates = _checkpoint_gates()
            grams = _compute_probe_grams(gates, torch.device("cpu")).numpy()
            expected = [_solve_layer(g, (8, 7), i) for i, g in enumerate(grams)]
            for model_config, filtered in product((plain, indexed), (False, True)):
                config.parallel_config.enable_ep_weight_filter = filtered
                model = Loader(config.load_config).load_model(config, model_config)
                plan = model.ep_weight_plan
                for lid, reference in enumerate(expected):
                    order = plan.new_to_old[lid]
                    np.testing.assert_array_equal(order.numpy(), reference)
                    prefix = f"layers.{lid}.ffn"
                    assert torch.equal(
                        model.loaded[f"{prefix}.gate.weight"],
                        gates[lid][order],
                    )
                    bias = model.loaded[f"{prefix}.gate.bias_vl"]
                    assert bias.tolist() == [*order.tolist(), 15]
                    assert (
                        model.loaded[f"{prefix}.shared_experts.w1.weight"].item() == -1
                    )
                    for slot, old in enumerate(order.tolist()):
                        key = f"{prefix}.experts.{slot}.w1.weight"
                        if filtered and slot // 8 != rank:
                            assert key not in model.loaded
                        else:
                            assert model.loaded[key].item() == old
            # A draft loads inside the target's config context with its own config.
            draft = VllmConfig()
            model = Loader(draft.load_config).load_model(draft, plain)
            assert model.ep_weight_plan is None
            assert torch.equal(model.loaded["layers.0.ffn.gate.weight"], gates[0])
        finally:
            cleanup_dist_env_and_memory()


def test_distributed_covariance_loading(monkeypatch, tmp_path):
    """Uneven Gloo shards match a single-process solve on every rank."""
    from transformers import DeepseekV2Config

    config = DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"],
        n_routed_experts=15,
        num_experts_per_tok=2,
        num_hidden_layers=3,
    )
    config.save_pretrained(tmp_path)
    config.save_pretrained(tmp_path / "tensors")
    tensors = {}
    for i, gate in enumerate(_checkpoint_gates()):
        prefix = f"layers.{i}.ffn"
        tensors[f"{prefix}.gate.weight"] = gate
        tensors[f"{prefix}.gate.bias_vl"] = torch.arange(16)
        tensors[f"{prefix}.shared_experts.w1.weight"] = torch.tensor(-1)
        for expert in range(15):
            tensors[f"{prefix}.experts.{expert}.w1.weight"] = torch.tensor(expert)
    shard = "tensors/shard.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard)})
    )
    save_file(tensors, str(tmp_path / shard))
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    torch.multiprocessing.spawn(_solve_on_rank, args=(tmp_path,), nprocs=2)


def test_per_layer_filter_preserves_gate_expert_and_scale_alignment(tmp_path):
    """Kimi gates and experts may independently use short or long prefixes."""
    from vllm.model_executor.model_loader.default_loader import _load_router_weights
    from vllm.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator,
    )
    from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration

    prefixes = (
        "language_model.model.layers.{}.block_sparse_moe",
        "language_model.layers.{}.block_sparse_moe",
    )
    orders = {0: np.array([2, 0, 1]), 1: np.array([1, 2, 0])}
    layout = ExpertLayout(torch.nn.Module(), list(orders), (1, 1, 1), prefixes)
    plan = EpWeightPlan.from_placement(InitialPlacement(orders, 3), layout)
    checkpoint = {}
    for layer in orders:
        gate = prefixes[layer].format(layer)
        ffn = prefixes[1 - layer].format(layer)
        checkpoint[f"{gate}.gate.weight"] = torch.arange(3).reshape(3, 1)
        checkpoint[f"{gate}.gate.e_score_correction_bias"] = torch.arange(3) + 10
        for e in range(3):
            key = f"{ffn}.experts.{e}.w1"
            checkpoint[f"{key}.weight_packed"] = torch.tensor([e])
            checkpoint[f"{key}.weight_scale"] = torch.tensor([20 + e])
    path = str(tmp_path / "shard.safetensors")
    save_file(checkpoint, path)
    gates = _load_router_weights([path], layout)
    weights = safetensors_weights_iterator(
        [path], False, local_expert_ids=plan.local_expert_ids(0)
    )
    mapper = KimiK3ForConditionalGeneration.hf_to_vllm_mapper
    loaded = dict(plan.permute_moe_weights(mapper.apply(weights)))
    for layer, ids in orders.items():
        n2o = torch.from_numpy(ids)
        prefix = prefixes[0].format(layer)
        np.testing.assert_array_equal(gates[layer].flatten(), np.arange(3))
        assert torch.equal(loaded[f"{prefix}.gate.weight"].flatten(), n2o)
        assert torch.equal(loaded[f"{prefix}.gate.e_score_correction_bias"], n2o + 10)
        for slot, old in enumerate(n2o.tolist()):
            key = f"{prefix}.experts.{slot}.w1"
            assert loaded[f"{key}.weight_scale"].item() == 20 + old
            if slot == 0:
                assert loaded[f"{key}.weight_packed"].item() == old
            else:
                assert f"{key}.weight_packed" not in loaded


@pytest.mark.parametrize(
    "eplb,rebalance,options",
    [
        (False, True, {}),
        (True, False, {"num_redundant_experts": None}),
        (True, True, {"num_redundant_experts": 0}),
    ],
)
def test_covariance_initial_placement(monkeypatch, eplb, rebalance, options):
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    pc = ParallelConfig(
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=eplb,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(
            initial_placement="covariance", rebalance=rebalance, **options
        ),
    )
    pc.compute_eplb_num_redundant_experts(16)
    assert pc.eplb_config.num_redundant_experts == 0


def test_covariance_requires_compatible_ep():
    config = EPLBConfig(initial_placement="covariance")
    with pytest.raises(ValueError, match="enable_expert_parallel"):
        ParallelConfig(eplb_config=config)
    with pytest.raises(ValueError, match="num_redundant_experts"):
        ParallelConfig(
            enable_expert_parallel=True,
            eplb_config=EPLBConfig(
                initial_placement="covariance", num_redundant_experts=1
            ),
        )
    with pytest.raises(ValueError, match="expert_placement_strategy"):
        ParallelConfig(
            tensor_parallel_size=2,
            enable_expert_parallel=True,
            distributed_executor_backend="mp",
            expert_placement_strategy="round_robin",
            eplb_config=config,
        )
    with pytest.raises(ValueError, match="Elastic EP does not support covariance"):
        ParallelConfig(
            enable_expert_parallel=True, enable_elastic_ep=True, eplb_config=config
        )


@pytest.mark.parametrize("load_format", ["dummy", "tensorizer"])
def test_covariance_rejects_unsupported_loader(load_format):
    from vllm.config import LoadConfig

    pc = ParallelConfig(
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        eplb_config=EPLBConfig(initial_placement="covariance"),
    )
    with pytest.raises(ValueError, match="requires a safetensors checkpoint"):
        VllmConfig(parallel_config=pc, load_config=LoadConfig(load_format=load_format))


def test_single_rank_skips_dispersion():
    pc = ParallelConfig(
        enable_expert_parallel=True,
        eplb_config=EPLBConfig(initial_placement="covariance"),
    )
    cfg = VllmConfig(parallel_config=pc)
    assert get_expert_layout(torch.nn.Module(), cfg) is None
