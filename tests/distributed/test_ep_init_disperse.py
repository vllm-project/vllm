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
from numpy.testing import assert_array_equal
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
        order = _solve_layer(raw, (8,) * 4, lid)
        assert_array_equal(np.sort(order), np.arange(32))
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
    plan = EpWeightPlan(torch.from_numpy(order[None]), layout, 12)
    for rank in range(12):
        _, expert_map, _ = determine_expert_map(12, rank, 264)
        assert expert_map is not None
        loaded = plan.new_to_old[2][expert_map[:256] >= 0]
        assert plan.local_expert_ids(rank)["model.layers.2.mlp"] == set(loaded.tolist())
        assert np.unique(groups[loaded.numpy()]).size == len(loaded)


_KIMI_PREFIXES = (
    "language_model.model.layers.{}.block_sparse_moe",
    "language_model.layers.{}.block_sparse_moe",
)
_PAYLOADS = ("weight", "weight_packed")


def _checkpoint_gates():
    """Produce distinct, non-self-inverse permutations on the three layers."""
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
    from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration

    class Checkpoint(torch.nn.Module):
        ep_weight_plan: EpWeightPlan | None = None

        def get_expert_layout(self, ep_size):
            caps = linear_rank_capacities(15, ep_size)
            return ExpertLayout(self, [0, 1, 2], caps, _KIMI_PREFIXES)

        def load_weights(self, weights):
            weights = KimiK3ForConditionalGeneration.hf_to_vllm_mapper.apply(weights)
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
    config.parallel_config.compute_eplb_num_redundant_experts(15)
    assert_array_equal(config.parallel_config.eplb_config.num_redundant_experts, 0)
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
                loaded = model.loaded
                for lid, reference in enumerate(expected):
                    order = model.ep_weight_plan.new_to_old[lid]
                    assert_array_equal(order.numpy(), reference)
                    prefix = _KIMI_PREFIXES[0].format(lid)
                    gate = f"{prefix}.gate"
                    assert_array_equal(loaded[f"{gate}.weight"], gates[lid][order])
                    assert_array_equal(loaded[f"{gate}.bias_vl"], [*reference, 15])
                    assert_array_equal(
                        loaded[f"{gate}.e_score_correction_bias"], reference + 10
                    )
                    assert_array_equal(loaded[f"{prefix}.shared_experts.w1.weight"], -1)
                    for slot, old in enumerate(reference):
                        key = f"{prefix}.experts.{slot}.w1"
                        assert_array_equal(loaded[f"{key}.weight_scale"], 20 + old)
                        payload = f"{key}.{_PAYLOADS[old % 2]}"
                        remote = filtered and slot // 8 != rank
                        assert_array_equal(loaded.get(payload), None if remote else old)
            # A draft loads inside the target's config context with its own config.
            draft = VllmConfig()
            model = Loader(draft.load_config).load_model(draft, plain)
            assert model.ep_weight_plan is None
            prefix = _KIMI_PREFIXES[0].format(0)
            assert_array_equal(model.loaded[f"{prefix}.gate.weight"], gates[0])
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
        # Kimi gates and experts may independently use short or long prefixes.
        prefix = _KIMI_PREFIXES[i % 2].format(i)
        ffn = _KIMI_PREFIXES[1 - i % 2].format(i)
        tensors[f"{prefix}.gate.weight"] = gate
        tensors[f"{prefix}.gate.bias_vl"] = torch.arange(16)
        tensors[f"{prefix}.gate.e_score_correction_bias"] = torch.arange(15) + 10
        tensors[f"{ffn}.shared_experts.w1.weight"] = torch.tensor(-1)
        for expert in range(15):
            key = f"{ffn}.experts.{expert}.w1"
            tensors[f"{key}.{_PAYLOADS[expert % 2]}"] = torch.tensor(expert)
            tensors[f"{key}.weight_scale"] = torch.tensor(20 + expert)
    shard = "tensors/shard.safetensors"
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, shard)})
    )
    save_file(tensors, str(tmp_path / shard))
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    torch.multiprocessing.spawn(_solve_on_rank, args=(tmp_path,), nprocs=2)


def test_single_rank_skips_dispersion():
    pc = ParallelConfig(
        enable_expert_parallel=True,
        eplb_config=EPLBConfig(
            initial_placement="covariance", num_redundant_experts=None
        ),
    )
    assert pc.eplb_config.num_redundant_experts == 0
    cfg = VllmConfig(parallel_config=pc)
    assert get_expert_layout(torch.nn.Module(), cfg) is None
