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

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.parallel import EPLBConfig, ParallelConfig
from vllm.distributed.eplb.init_disperse import (
    _compute_probe_grams,
    _gram_to_correlation,
    _solve_layer,
)
from vllm.distributed.eplb.initial_placement import (
    EpWeightPlan,
    ExpertLayout,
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


_KIMI_PREFIXES = (
    "language_model.model.layers.{}.block_sparse_moe",
    "language_model.layers.{}.block_sparse_moe",
)
_PAYLOADS = ("weight", "weight_packed")


def _checkpoint_gates():
    """Produce distinct, non-self-inverse permutations on the three layers."""
    rng = torch.Generator().manual_seed(42)
    return [torch.randn(15, 32, generator=rng) for _ in range(3)]


def _covariance_parallel_config():
    return ParallelConfig(
        eplb_config=EPLBConfig(initial_placement="covariance"),
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        distributed_timeout_seconds=10,
        cpu_distributed_timeout_seconds=10,
    )


class _Checkpoint(torch.nn.Module):
    _language_model_names = ("language_model",)
    ep_weight_plan: EpWeightPlan | None = None

    def __init__(self):
        from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration

        super().__init__()
        self.hf_to_vllm_mapper = KimiK3ForConditionalGeneration.hf_to_vllm_mapper

    def get_expert_layout(self, ep_size):
        caps = linear_rank_capacities(15, ep_size)
        return ExpertLayout(self, [0, 1, 2], caps, _KIMI_PREFIXES)

    def load_weights(self, weights):
        weights = self.hf_to_vllm_mapper.apply(weights)
        if self.ep_weight_plan is not None:
            weights = self.ep_weight_plan.permute_moe_weights(weights)
        self.loaded = dict(weights)


def test_kimi_load_weights_keeps_gate_bias_and_experts_aligned(monkeypatch):
    """Exercise Kimi's mapper and loader with a non-self-inverse permutation."""
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    from torch import nn

    from vllm.models.kimi_k3.nvidia.model import KimiK3ForConditionalGeneration
    from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

    moe = nn.Module()
    moe.gate = nn.Linear(1, 3, bias=False)
    moe.gate.e_score_correction_bias = nn.Parameter(torch.zeros(3))
    moe.experts = nn.ModuleList(
        nn.ModuleDict({"w1": nn.Linear(1, 1, bias=False)}) for _ in range(3)
    )
    # Only the checkpoint-facing module tree is needed for the native loader.
    model = object.__new__(KimiK3ForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = KimiK3Config(text_config={"num_hidden_layers": 1, "num_experts": 3})
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.layers = nn.ModuleList([nn.Module()])
    model.language_model.model.layers[0].block_sparse_moe = moe
    layout = model.get_expert_layout(ep_size=2)
    assert layout is not None
    model.ep_weight_plan = EpWeightPlan(torch.tensor([[2, 0, 1]]), layout)

    prefix = _KIMI_PREFIXES[1].format(0)
    weights = {
        f"{prefix}.gate.weight": torch.tensor([[1.0], [2.0], [3.0]]),
        f"{prefix}.gate.e_score_correction_bias": torch.tensor([11.0, 12.0, 13.0]),
    }
    for i in range(3):
        weights[f"{prefix}.experts.{i}.w1.weight"] = torch.tensor([[21.0 + i]])
    model.load_weights(weights.items())

    assert moe.gate.weight.flatten().tolist() == [3, 1, 2]
    assert moe.gate.e_score_correction_bias.tolist() == [13, 11, 12]
    assert [expert.w1.weight.item() for expert in moe.experts] == [23, 21, 22]


def _check_router_preparation(rank, path, load_config):
    from vllm.model_executor.model_loader.covariance import primary_weights
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    path = path / f"routers-{rank}"
    path.mkdir()
    loader = DefaultModelLoader(load_config)
    source = loader.Source(str(path), revision=None)
    layout = ExpertLayout(torch.nn.Module(), [0, 1], (4, 4), _KIMI_PREFIXES)
    names = [f"{_KIMI_PREFIXES[0].format(i)}.gate.weight" for i in layout.layer_ids]
    shard = "gates.safetensors"
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names, shard)})
    )

    first, second, _ = _checkpoint_gates()
    routers = {0: first[:9], 1: second[:8]}
    save_file({names[i]: w for i, w in routers.items()}, path / shard)
    primary_weights(loader, source, layout)
    loaded = layout.owner.ep_weight_plan
    grams = _compute_probe_grams([first[:8], second[:8]], torch.device("cpu"))
    for lid, gram in enumerate(grams.numpy()):
        expected = _solve_layer(gram, (4, 4), lid)
        assert_array_equal(loaded.new_to_old[lid], expected)


def _solve_on_rank(rank, path):
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    class Loader(DefaultModelLoader):
        def create_model(self, vllm_config, model_config, prefix=""):
            return _Checkpoint()

    indexed = ModelConfig(model=str(path), tokenizer_mode="skip")
    plain = ModelConfig(model=str(path / "tensors"), tokenizer_mode="skip")
    config = VllmConfig(parallel_config=_covariance_parallel_config())
    config.parallel_config.compute_eplb_num_redundant_experts(15)
    assert_array_equal(config.parallel_config.eplb_config.num_redundant_experts, 0)
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"file://{path}/store",
            backend="gloo",
            timeout=timedelta(seconds=10),
        )
        try:
            initialize_model_parallel(tensor_model_parallel_size=2, backend="gloo")
            _check_router_preparation(rank, path, config.load_config)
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
    """Both Gloo ranks agree on placement and checkpoint rows."""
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
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    torch.multiprocessing.spawn(_solve_on_rank, args=(tmp_path,), nprocs=2)
