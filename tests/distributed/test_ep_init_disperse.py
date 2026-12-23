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
    compute_initial_placement,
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
    model.ep_weight_plan = EpWeightPlan(torch.tensor([[2, 0, 1]]), layout, 2)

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


def test_encoder_only_skips_dispersion(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_TARGET_DEVICE", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    from vllm.transformers_utils.configs.kimi_k3 import KimiK3Config

    KimiK3Config(
        architectures=["KimiK3ForConditionalGeneration"],
        text_config={"num_hidden_layers": 3, "num_experts": 15},
    ).save_pretrained(tmp_path)
    vision = "vision_tower.weight"
    gate = f"{_KIMI_PREFIXES[1].format(1)}.gate.weight"
    weight_map = {vision: "vision.safetensors", gate: "text.safetensors"}
    save_file({vision: torch.ones(1, 1)}, tmp_path / weight_map[vision])
    save_file({gate: _checkpoint_gates()[1]}, tmp_path / weight_map[gate])
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", mm_encoder_only=True
    )
    config = VllmConfig(
        model_config=model_config, parallel_config=_covariance_parallel_config()
    )
    model = _Checkpoint()
    assert not torch.distributed.is_initialized()
    with set_current_vllm_config(config):
        DefaultModelLoader(config.load_config).load_weights(model, model_config)
    assert model.ep_weight_plan is None
    assert model.loaded.keys() == {vision}
    assert_array_equal(model.loaded[vision], [[1]])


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

    def load(routers):
        save_file({names[i]: w for i, w in routers.items()}, path / shard)
        primary_weights(loader, source, layout)
        return layout.owner.ep_weight_plan

    first, second, _ = _checkpoint_gates()
    for shape in (None, (7, 32), (8, 16), (8,), (8, 0)):
        routers = {0: first[:8]}
        message = "No router weight for layer 1"
        if shape is not None:
            routers[1] = torch.zeros(shape)
            message = (
                "Router weight for layer 1: expected a 2-D tensor with "
                f"at least 8 rows and hidden size 32, got shape {shape}"
            )
        with pytest.raises(ValueError) as exc:
            load(routers)
        assert str(exc.value) == message
        with pytest.raises(ValueError) as exc:
            compute_initial_placement(routers if rank == 0 else {}, layout)
        assert str(exc.value) == message

    # A valid shape can still fail when the probe copies the gate.
    routers = {0: first[:8], 1: torch.empty(8, 32, device="meta")}
    with pytest.raises(RuntimeError, match="meta tensor"):
        compute_initial_placement(routers if rank == 0 else {}, layout)

    routers = {0: first[:9], 1: second[:8]}
    loaded = load(routers)
    direct = compute_initial_placement(routers if rank == 0 else {}, layout)
    grams = _compute_probe_grams([first[:8], second[:8]], torch.device("cpu"))
    for lid, gram in enumerate(grams.numpy()):
        expected = _solve_layer(gram, (4, 4), lid)
        assert_array_equal(loaded.new_to_old[lid], expected)
        assert_array_equal(direct.new_to_old[lid], expected)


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
    """Both Gloo ranks agree on placement and router preparation failures."""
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


def test_resident_placement_requires_dp_only_target(monkeypatch):
    from vllm.config import SpeculativeConfig
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)

    def parallel(tp, dp):
        return ParallelConfig(
            enable_eplb=True,
            enable_expert_parallel=True,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            _data_parallel_master_port_list=[12345],
            distributed_executor_backend="mp",
            eplb_config=EPLBConfig(
                initial_placement="covariance",
                policy="covariance",
                communicator="torch_gloo",
                num_redundant_experts=2,
            ),
        )

    class Target(torch.nn.Module):
        def get_expert_layout(self, ep_size):
            return ExpertLayout(
                self, [0], (2,) * ep_size, _KIMI_PREFIXES, num_resident_slots=2
            )

    with pytest.raises(ValueError, match="DP-only"):
        parallel(2, 1)
    cfg = VllmConfig(
        parallel_config=parallel(1, 2),
        speculative_config=SpeculativeConfig(method="ngram", num_speculative_tokens=2),
    )
    with pytest.raises(ValueError, match="without a draft"):
        get_expert_layout(Target(), cfg)


def test_resident_factory_filters_dormant_and_committed_slots():
    from tests.single_rank_group import SingleRankGroup, override_parallel_groups

    class OneLayerGroup(SingleRankGroup):
        world_size = 2
        device = torch.device("cpu")

        def broadcast_object(self, obj, src):
            return obj

        def all_gather(self, input_, dim=0):
            # Rank 0 owns the only layer, rank 1 contributes padding.
            return torch.cat((input_, torch.zeros_like(input_)), dim)

    layout = ExpertLayout(
        torch.nn.Module(), [2], (2, 2), _KIMI_PREFIXES, num_resident_slots=2
    )
    with override_parallel_groups(OneLayerGroup()):
        plan = compute_initial_placement({2: torch.eye(4)}, layout)
        a, b, c, d = plan.new_to_old[2].tolist()
        assert plan.rank_capacities == (3, 3)
        assert_array_equal(plan.resident_map, [[a, b, c, c, d, a]])
        assert plan.local_expert_ids(0) == {
            p.format(2): {a, b, c} for p in _KIMI_PREFIXES
        }
        layout.owner.ep_weight_plan = plan
        plan.resident_map[0, 2] = d
        reload = compute_initial_placement({2: torch.eye(4)}, layout)
        assert reload.resident_map is plan.resident_map
        assert reload.local_expert_ids(0) == {
            p.format(2): {a, b, d} for p in _KIMI_PREFIXES
        }


def test_resident_reload_rejects_different_logical_count():
    layout = ExpertLayout(
        torch.nn.Module(), [0], (3, 3), _KIMI_PREFIXES, num_resident_slots=2
    )
    layout.owner.ep_weight_plan = EpWeightPlan(torch.arange(6).view(1, 6), layout, 2)
    changed = ExpertLayout(
        layout.owner, [0], (2, 2), _KIMI_PREFIXES, num_resident_slots=4
    )
    with pytest.raises(ValueError, match="different resident layout"):
        EpWeightPlan(torch.arange(4).view(1, 4), changed, 2)


def test_resident_megamoe_loads_dormant_weights_and_scales(
    default_vllm_config, monkeypatch
):
    from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
    from vllm.platforms.cpu import CpuPlatform
    from vllm.platforms.interface import DeviceCapability
    from vllm.utils import deep_gemm

    monkeypatch.setattr(deep_gemm, "_import_deep_gemm", lambda: None)
    monkeypatch.setattr(mega, "current_platform", CpuPlatform)
    monkeypatch.setattr(
        CpuPlatform, "get_device_capability", lambda device_id: DeviceCapability(10, 0)
    )
    layout = ExpertLayout(
        torch.nn.Module(), [0], (2, 2), ("layers.{}.ffn",), num_resident_slots=2
    )
    plan = EpWeightPlan(torch.tensor([[2, 0, 3, 1]]), layout, 2)
    assert plan.resident_map is not None
    assert_array_equal(plan.resident_map, [[2, 0, 3, 3, 1, 2]])
    experts = mega.DeepGemmMegaMoEExperts(
        default_vllm_config,
        num_experts=6,
        num_local_experts=3,
        experts_start_idx=0,
        num_logical_experts=4,
        top_k=1,
        hidden_size=128,
        intermediate_size=128,
        activation=mega.MegaMoEActivation(),
        weight_format=mega.MEGA_MOE_MXFP4,
    )
    experts.resident_local_experts = plan.resident_map[0, :3]
    for spare in (3, 1):
        plan.resident_map[0, 2] = spare
        ids = plan.local_expert_ids(0)["layers.0.ffn"]
        assert ids == {2, 0, spare}
        shards = {
            f"{i}.{proj}.{name}": torch.full((128, k), i + offset, dtype=torch.uint8)
            for name, k, offset in (("weight", 64, 1), ("weight_scale", 4, 10))
            for proj in ("w1", "w2", "w3")
            for i in ids
        }
        loaded = set(experts.load_weights(shards.items()))
        for proj in ("w13", "w2"):
            assert {f"{proj}_weight", f"{proj}_weight_scale"} <= loaded
            weight = experts.get_parameter(f"{proj}_weight")
            scale = experts.get_parameter(f"{proj}_weight_scale")
            for slot, i in enumerate((2, 0, spare)):
                assert weight[slot].eq(i + 1).all()
                assert scale[slot].T.view(torch.uint8).eq(i + 10).all()
