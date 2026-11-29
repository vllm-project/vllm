# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import load_file
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import vllm.utils.gpu_sync_debug as gpu_sync_debug
from vllm.config import ModelConfig, VllmConfig
from vllm.config.lora import LoRAConfig
from vllm.lora.layers import (
    BaseLayerWithLoRA,
    ColumnParallelLinearWithLoRA,
    MergedColumnParallelLinearWithLoRA,
    ReplicatedLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.model_manager import (
    DEFAULT_LANGUAGE_WRAPPER_KEY,
    AdapterLRUCache,
    LoRAMapping,
    LoRAModelManager,
    LRUCacheLoRAModelManager,
)
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager, WorkerLoRAManager
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.platforms import current_platform

from .utils import create_peft_lora

EMBEDDING_MODULES = {
    "embed_tokens": "input_embeddings",
    "lm_head": "output_embeddings",
}

DEVICE_TYPE = current_platform.device_type
DEVICES = (
    [f"{DEVICE_TYPE}:{i}" for i in range(min(torch.accelerator.device_count(), 2))]
    if (current_platform.is_cuda_alike() or current_platform.is_xpu())
    else ["cpu"]
)

DEFAULT_DTYPE = torch.get_default_dtype()


@pytest.mark.parametrize(
    "mixed,declared_3d", [(False, False), (False, True), (True, False)]
)
def test_reject_fused_moe_lora_before_registration(mixed, declared_3d):
    """Missing format flags should produce guidance without caching the adapter."""
    module_name = "model.layers.0.mlp.experts"
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.lora_config = LoRAConfig(max_cpu_loras=1)
    manager._registered_adapters = AdapterLRUCache(1, manager.deactivate_adapter)
    manager._enable_mixed_moe_lora_format = mixed
    manager.is_pooling_model = False
    manager.modules = {module_name: FusedMoEWithLoRA.__new__(FusedMoEWithLoRA)}
    adapter = LoRAModel(
        1,
        8,
        {
            module_name: LoRALayerWeights(
                module_name, 8, 16, torch.zeros(16, 4), torch.zeros(4, 16)
            )
        },
    )
    adapter.is_3d_lora_weight = declared_3d

    with pytest.raises(ValueError, match="enable_mixed_moe_lora_format=True") as exc:
        manager.add_adapter(adapter)
    assert "is_3d_lora_weight=True" in str(exc.value)
    assert module_name in str(exc.value)
    assert manager.list_adapters() == {}


@pytest.mark.parametrize(
    "wrapper,mixed,declared_3d,weight_name",
    [
        (FusedMoE3DWithLoRA, False, False, "experts"),
        (FusedMoEWithLoRA, True, True, "experts"),
        (FusedMoEWithLoRA, False, False, "experts.0.down_proj"),
        (FusedMoEWithLoRA, True, False, "experts.0.down_proj"),
        (FusedMoEWithLoRA, False, False, "q_proj"),
    ],
)
def test_moe_format_validation_allows_supported_layouts(
    wrapper, mixed, declared_3d, weight_name
):
    """Preserve native 3D, mixed-format, per-expert and attention-only adapters."""
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager._enable_mixed_moe_lora_format = mixed
    manager.is_pooling_model = False
    manager.modules = {"experts": wrapper.__new__(wrapper)}
    adapter = LoRAModel(
        1,
        8,
        {
            weight_name: LoRALayerWeights(
                weight_name, 8, 16, torch.zeros(8, 4), torch.zeros(4, 8)
            )
        },
    )
    adapter.is_3d_lora_weight = declared_3d

    manager._validate_moe_lora_format(adapter)


@pytest.mark.parametrize("device", DEVICES)
def test_from_lora_tensors(qwen3_lora_files, device):
    tensors = load_file(os.path.join(qwen3_lora_files, "adapter_model.safetensors"))

    peft_helper = PEFTHelper.from_local_dir(
        qwen3_lora_files, max_position_embeddings=4096
    )
    lora_model = LoRAModel.from_lora_tensors(
        1,
        tensors,
        peft_helper=peft_helper,
        device=device,
    )
    for module_name, lora in lora_model.loras.items():
        assert lora.module_name == module_name
        assert lora.rank == 8
        assert lora.lora_alpha == 32
        assert lora.lora_a is not None
        assert lora.lora_b is not None
        assert lora.lora_a.device == torch.device(device)
        assert lora.lora_b.device == torch.device(device)
        assert lora.lora_a.shape[0] == lora.lora_b.shape[1], (
            f"{lora.lora_a.shape=}, {lora.lora_b.shape=}"
        )
        assert lora.lora_a.shape[0] == 8


@pytest.mark.parametrize("is_pooling_model", [False, True])
@pytest.mark.parametrize(
    "lm_prefix,module_name,text_name",
    [
        (
            "language_model",
            "language_model.model.layers.0.self_attn.o_proj",
            "model.layers.0.self_attn.o_proj",
        ),
        ("language_model", "language_model.lm_head", "lm_head"),
        (
            "model.text_model",
            "model.text_model.layers.0.self_attn.o_proj",
            "model.layers.0.self_attn.o_proj",
        ),
    ],
)
def test_text_only_lora_binds_to_multimodal_language_model(
    lm_prefix, module_name, text_name, is_pooling_model
):
    """An adapter trained on the text-only *ForCausalLM must apply to the
    language model of a multimodal wrapper instead of silently doing nothing."""
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.is_pooling_model = is_pooling_model
    manager.supports_mm = True
    manager.mm_mapping = MultiModelKeys.from_string_field(language_model=lm_prefix)

    def weights(name: str) -> LoRALayerWeights:
        return LoRALayerWeights(name, 8, 16, torch.zeros(8, 4), torch.zeros(4, 8))

    text_lora = weights(text_name)
    adapter = LoRAModel(1, 8, {text_name: text_lora})
    assert manager._get_lora_layer_weights(adapter, module_name) is text_lora
    assert manager._get_lora_layer_weights(adapter, "visual.blocks.0.proj") is None

    exact_lora = weights(module_name)
    adapter = LoRAModel(1, 8, {text_name: text_lora, module_name: exact_lora})
    assert manager._get_lora_layer_weights(adapter, module_name) is exact_lora


def create_lora(
    lora_id: int, model: nn.Module, sub_modules: list[str], device: torch.device
) -> LoRAModel:
    loras: dict[str, LoRALayerWeights] = {}
    for name in sub_modules:
        w = model.get_submodule(name).weight
        loras[name] = LoRALayerWeights(
            name,
            8,
            16,
            torch.rand([8, w.shape[1]], device=device),
            torch.rand([w.shape[0], 8], device=device),
        )
    return LoRAModel(lora_id, 8, loras)


def create_packed_lora(
    lora_id: int,
    model: nn.Module,
    module_name,
    replaced_module_names,
    device: torch.device,
    empty_replaced_module_name=None,
) -> LoRAModel:
    w = model.get_submodule(module_name).weight
    loras: dict[str, LoRALayerWeights] = {}
    for replaced_module_name in replaced_module_names:
        if replaced_module_name == empty_replaced_module_name:
            continue
        loras[replaced_module_name] = LoRALayerWeights(
            replaced_module_name,
            8,
            16,
            torch.rand([8, w.shape[1]], device=device),
            torch.rand([w.shape[0] // len(replaced_module_names), 8], device=device),
        )
    return LoRAModel(lora_id, 8, loras)


def test_replace_submodules(default_vllm_config, dist_init, dummy_model):
    model = dummy_model
    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )
    model = manager.model
    assert isinstance(model.get_submodule("dense1"), ColumnParallelLinearWithLoRA)
    assert isinstance(
        model.get_submodule("layer1.dense1"), ColumnParallelLinearWithLoRA
    )
    assert isinstance(model.get_submodule("dense2"), RowParallelLinearWithLoRA)
    assert isinstance(model.get_submodule("layer1.dense2"), RowParallelLinearWithLoRA)


def test_wrap_replicated_linear_subclasses(default_vllm_config, dist_init, dummy_model):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class CustomReplicatedLinear(ReplicatedLinear):
        pass

    model = dummy_model
    model.add_module("custom_gate", CustomReplicatedLinear(10, 10, bias=False))

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    assert isinstance(
        manager.model.get_submodule("custom_gate"), ReplicatedLinearWithLoRA
    )


def test_wrap_gate_linear(default_vllm_config, dist_init, dummy_model):
    model = dummy_model
    model.add_module("router_gate", GateLinear(10, 4, bias=False))

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    assert isinstance(
        manager.model.get_submodule("router_gate"), ReplicatedLinearWithLoRA
    )


def test_dedup_shared_module_across_paths(default_vllm_config, dist_init, dummy_model):
    """A module reachable from two attribute paths (e.g. a MoE gate held
    both directly on the block and inside its inner runner) must produce a
    single LoRA wrapper. Both paths must end up pointing to that same
    wrapper instance, and only the canonical path should live in
    `manager.modules` — otherwise activate_adapter would call `reset_lora`
    on the alias and clobber weights set under the canonical name.
    """
    from vllm.model_executor.layers.linear import ReplicatedLinear

    class AliasContainer(nn.Module):
        def __init__(self, gate: nn.Module):
            super().__init__()
            self.gate = gate  # canonical path: "moe.gate"

            # Inner submodule holding the SAME gate instance under another
            # path. This mirrors how MoERunner.runner.gate references the
            # block's gate in qwen3_moe.
            class _Runner(nn.Module):
                def __init__(self, g):
                    super().__init__()
                    self.gate = g  # alias path: "moe.runner.gate"

            self.runner = _Runner(gate)

    gate = ReplicatedLinear(10, 4, bias=False)
    model = dummy_model
    model.add_module("moe", AliasContainer(gate))

    assert model.moe.gate is model.moe.runner.gate

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    canonical = manager.model.get_submodule("moe.gate")
    alias = manager.model.get_submodule("moe.runner.gate")

    # Same wrapper instance on both paths so forward through either side
    # sees the LoRA-augmented module.
    assert isinstance(canonical, ReplicatedLinearWithLoRA)
    assert alias is canonical

    # Only the canonical path is tracked as a LoRA target. Tracking the
    # alias would cause activate_adapter to reset_lora on it after the
    # canonical entry already populated the weights.
    assert "moe.gate" in manager.modules
    assert "moe.runner.gate" not in manager.modules


def test_lm_head_exempt_from_dedup(default_vllm_config, dist_init, dummy_model):
    """The dedup logic must NOT collapse `lm_head` even when it is reachable
    from another attribute path (tied-embedding models do
    `self.lm_head = self.model.embed_tokens`, sharing the same nn.Module
    instance). The lm_head branch additionally rewires `logits_processor`
    into a `LogitsProcessorWithLoRA`, so skipping it would silently break
    LoRA on lm_head.
    """
    from vllm.lora.layers import LogitsProcessorWithLoRA

    # Add a non-lm_head alias to the same module instance as lm_head. The
    # dedup keys on id(module); without the lm_head exemption the alias
    # would consume the wrapped_by_id slot first and lm_head would be
    # silently skipped, so logits_processor would never be wrapped.
    model = dummy_model
    model.add_module("embed_tokens", model.lm_head)
    assert model.embed_tokens is model.lm_head

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    # lm_head's special handling still ran: logits_processor got wrapped
    # and the lm_head entry is tracked under self.modules.
    assert isinstance(
        manager.model.get_submodule("logits_processor"), LogitsProcessorWithLoRA
    )
    assert "lm_head" in manager.modules


def test_skip_unsupported_matched_modules(default_vllm_config, dist_init, dummy_model):
    class UnsupportedContainer(nn.Module):
        def __init__(self):
            super().__init__()
            # This name matches a supported target suffix ("dense1"),
            # but nn.Linear is not currently a LoRA-wrappable layer type.
            self.dense1 = nn.Linear(10, 10, bias=False)

    model = dummy_model
    model.add_module("unsupported", UnsupportedContainer())

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=8, max_loras=8, lora_dtype=DEFAULT_DTYPE
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    # Should not crash and should keep unsupported matched modules unchanged.
    assert isinstance(manager.model.get_submodule("unsupported.dense1"), nn.Linear)
    assert "unsupported.dense1" not in manager.modules


def test_target_modules_fail_closed_on_unsupported_matched_modules(
    default_vllm_config, dist_init, dummy_model
):
    class UnsupportedContainer(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense1 = nn.Linear(10, 10, bias=False)

    model = dummy_model
    model.add_module("unsupported", UnsupportedContainer())

    with pytest.raises(ValueError, match="unsupported.dense1"):
        LoRAModelManager(
            model,
            1,
            1,
            1,
            LoRAConfig(
                max_lora_rank=8,
                max_cpu_loras=8,
                max_loras=8,
                lora_dtype=DEFAULT_DTYPE,
                target_modules=["dense1"],
            ),
            torch.device(DEVICES[0]),
            default_vllm_config,
        )


def test_get_dummy_lora_warmup_rank_for_fully_sharded_moe():
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.lora_config = LoRAConfig(
        max_lora_rank=64,
        max_cpu_loras=1,
        max_loras=1,
        lora_dtype=DEFAULT_DTYPE,
        fully_sharded_loras=True,
    )

    class DummyModule(BaseLayerWithLoRA):
        def __init__(self, tp_size: int, fully_sharded: bool):
            super().__init__()
            self.tp_size = tp_size
            self.fully_sharded = fully_sharded

    manager.modules = {
        "model.layers.0.self_attn.q_proj": DummyModule(
            tp_size=32,
            fully_sharded=True,
        ),
        "model.layers.0.mlp.experts": DummyModule(
            tp_size=32,
            fully_sharded=True,
        ),
    }

    assert manager.get_dummy_lora_warmup_rank(8) == 32


def _bare_manager(modules=None, packed_modules=None):
    manager = LoRAModelManager.__new__(LoRAModelManager)
    manager.modules = modules or {}
    manager.packed_modules = packed_modules or {}
    manager.is_pooling_model = False
    manager._is_3d_moe_model = True
    manager._enable_mixed_moe_lora_format = False
    return manager


@pytest.fixture
def count_pins(monkeypatch):
    pinned = []

    def fake_pin(self):
        pinned.append(self)
        return self.clone()

    monkeypatch.setattr("vllm.lora.model_manager.PIN_MEMORY", True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", fake_pin)
    return pinned


@pytest.mark.parametrize("v_only", [False, True])
def test_pin_memory_for_packed_lora(count_pins, v_only):
    def make(name):
        return LoRALayerWeights(name, 4, 4, torch.zeros(4, 8), torch.zeros(8, 4))

    subloras = [None, None, make("v_proj")] if v_only else [make("q_proj")] * 3
    lora_model = LoRAModel(1, 4, {"qkv_proj": PackedLoRALayerWeights.pack(subloras)})

    _bare_manager()._create_merged_loras_inplace(lora_model)

    assert len(count_pins) == 2 * sum(t is not None for t in subloras)


def test_3d_moe_lora_pinned_once(count_pins):
    num_experts, rank = 2, 4
    module = MagicMock(spec=FusedMoE3DWithLoRA)
    module.w13_lora_a_stacked = (torch.zeros(1, num_experts, rank, 8),)
    module.global_num_experts = num_experts
    module.ep_rank = 0

    gate_up = LoRALayerWeights(
        "experts.base_layer",
        rank,
        rank,
        torch.randn(rank * num_experts, 8),
        torch.randn(16, rank * num_experts),
    )
    down = LoRALayerWeights(
        "experts",
        rank,
        rank,
        torch.randn(rank * num_experts, 16),
        torch.randn(8, rank * num_experts),
    )
    lora_model = LoRAModel(1, rank, {"experts.base_layer": gate_up, "experts": down})

    _bare_manager(modules={"experts": module})._create_merged_loras_inplace(lora_model)

    assert list(lora_model.loras) == ["experts"]
    assert len(count_pins) == 4


@pytest.mark.parametrize("ep_size", [1, 2, 3])
def test_dummy_3d_moe_lora_is_sized_by_global_experts(ep_size):
    global_experts, rank = 6, 4
    local = global_experts // ep_size

    class FusedMoE3DWithLoRA(BaseLayerWithLoRA):
        w2_input_size, w2_output_size = 16, 8
        w13_input_size, w13_output_size = 8, 32

        def __init__(self):
            super().__init__()
            self.w2_lora_a_stacked = (torch.zeros(1, local, rank, 16),)
            self.w13_lora_a_stacked = (torch.zeros(1, local, rank, 8),)
            self.global_num_experts = global_experts

    manager = _bare_manager()
    manager.model = nn.ModuleDict({"experts": FusedMoE3DWithLoRA()})
    manager.supported_lora_modules = ["experts"]
    manager._match_target_modules = lambda name: True
    manager._get_punica_wrapper = lambda name: object()
    dummy = manager.create_dummy_lora(1, rank, EMBEDDING_MODULES)

    assert dummy.loras["experts"].lora_a.shape[0] == rank * global_experts
    assert dummy.loras["experts.base_layer"].lora_a.shape[0] == rank * global_experts


@pytest.mark.parametrize("device", DEVICES)
def test_lora_model_manager(default_vllm_config, dist_init, dummy_model, device):
    model = dummy_model
    model_lora1 = create_lora(
        1, model, ["layer1.dense1", "dense2", "lm_head"], device=device
    )
    model_lora2 = create_lora(2, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora3 = create_lora(3, model, ["dense1", "dense2", "lm_head"], device=device)
    manager = LoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=3, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    assert all(x is None for x in manager.lora_index_to_id)
    assert manager.add_adapter(model_lora1)
    assert manager.activate_adapter(1)
    assert manager.lora_index_to_id[0] == 1
    assert not manager.add_adapter(model_lora1)
    assert not manager.activate_adapter(1)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2
    assert not manager.add_adapter(model_lora2)
    assert not manager.activate_adapter(2)
    assert manager.add_adapter(model_lora3)
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2
    with pytest.raises(ValueError):
        assert manager.activate_adapter(3)
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2
    assert manager.remove_adapter(model_lora2.id)
    assert manager.lora_index_to_id[1] is None
    assert not manager.remove_adapter(model_lora2.id)
    assert manager.remove_adapter(model_lora1.id)
    assert not manager.remove_adapter(model_lora1.id)
    assert manager.add_adapter(model_lora1)
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] is None
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(3)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] is None
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 2
    assert manager.device == device
    assert (
        manager.punica_wrapper_mapping.get(DEFAULT_LANGUAGE_WRAPPER_KEY).device
        == device
    )
    assert hasattr(manager, "supported_lora_modules")
    assert sorted(manager.supported_lora_modules) == [
        "dense1",
        "dense2",
        "lm_head",
        "output",
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_lora_lru_cache_model_manager(
    default_vllm_config, dist_init, dummy_model, device
):
    model = dummy_model
    model_lora1 = create_lora(
        1, model, ["layer1.dense1", "dense2", "lm_head"], device=device
    )
    model_lora2 = create_lora(2, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora3 = create_lora(3, model, ["dense1", "dense2", "lm_head"], device=device)
    manager = LRUCacheLoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=3, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    assert all(x is None for x in manager.lora_index_to_id)
    assert manager.add_adapter(model_lora1)
    assert manager.activate_adapter(1)
    assert manager.lora_index_to_id[0] == 1
    assert not manager.add_adapter(model_lora1)
    assert not manager.activate_adapter(1)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2
    assert not manager.add_adapter(model_lora2)
    assert not manager.activate_adapter(2)
    assert manager.add_adapter(model_lora3)
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2
    assert manager.activate_adapter(3)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 2
    assert manager.remove_adapter(model_lora2.id)
    assert manager.lora_index_to_id[1] is None
    assert not manager.remove_adapter(model_lora2.id)
    assert manager.remove_adapter(model_lora1.id)
    assert not manager.remove_adapter(model_lora1.id)
    assert manager.add_adapter(model_lora1)
    assert manager.activate_adapter(1)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 1
    assert manager.add_adapter(model_lora2)
    assert manager.deactivate_adapter(3)
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] == 1
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id[0] == 2
    assert manager.lora_index_to_id[1] == 1
    assert manager.activate_adapter(3)
    assert manager.lora_index_to_id[0] == 2
    assert manager.lora_index_to_id[1] == 3
    assert manager.pin_adapter(2)
    assert manager.lora_index_to_id[0] == 2
    assert manager.lora_index_to_id[1] == 3
    assert manager.activate_adapter(1)
    assert manager.lora_index_to_id[0] == 2
    assert manager.lora_index_to_id[1] == 1
    assert manager.deactivate_adapter(2)
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] == 1
    assert manager.activate_adapter(3)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 1
    assert manager.pin_adapter(3)
    assert manager.pin_adapter(1)
    with pytest.raises(RuntimeError):
        assert manager.pin_adapter(2)
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 1
    with pytest.raises(RuntimeError):
        assert manager.activate_adapter(2)

    assert manager.deactivate_adapter(3)
    assert manager.pin_adapter(2)
    assert manager.lora_index_to_id[0] == 2
    assert manager.lora_index_to_id[1] == 1
    assert manager.remove_adapter(3)
    with pytest.raises(ValueError):
        assert manager.pin_adapter(3)
    assert (
        manager.punica_wrapper_mapping.get(DEFAULT_LANGUAGE_WRAPPER_KEY).device
        == device
    )
    assert manager.device == device


@pytest.mark.parametrize("device", DEVICES)
def test_lru_lora_model_manager(default_vllm_config, dist_init, dummy_model, device):
    # This tests just the LRU cache functionality, everything else is
    # tested in test_lora_model_manager
    model = dummy_model
    model_lora1 = create_lora(
        1, model, ["layer1.dense1", "dense2", "lm_head"], device=device
    )
    model_lora2 = create_lora(2, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora3 = create_lora(3, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora4 = create_lora(4, model, ["dense1", "dense2", "lm_head"], device=device)
    manager = LRUCacheLoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=2, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    assert all(x is None for x in manager.lora_index_to_id)

    # Add up to capacity
    assert manager.add_adapter(model_lora1)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(1)
    assert manager.activate_adapter(2)

    assert set(manager.list_adapters()) == {1, 2}
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2

    # Add over capacity
    assert manager.add_adapter(model_lora3)
    assert manager.add_adapter(model_lora4)
    assert manager.activate_adapter(3)
    assert manager.activate_adapter(4)

    assert set(manager.list_adapters()) == {3, 4}
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 4

    # Add 3 again to move it to the top and then add 2
    # should return false since it's in already
    assert not manager.add_adapter(model_lora3)
    assert not manager.activate_adapter(3)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(2)

    assert set(manager.list_adapters()) == {3, 2}
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 2

    # Remove manually
    assert manager.remove_adapter(3)
    assert not manager.remove_adapter(3)

    assert set(manager.list_adapters()) == {2}
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] == 2

    assert manager.add_adapter(model_lora3)
    assert manager.activate_adapter(3)
    assert manager.add_adapter(model_lora4)
    assert manager.activate_adapter(4)

    assert set(manager.list_adapters()) == {3, 4}
    assert manager.lora_index_to_id[0] == 3
    assert manager.lora_index_to_id[1] == 4

    assert manager.remove_oldest_adapter()
    assert set(manager.list_adapters()) == {4}
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] == 4

    assert manager.remove_oldest_adapter()
    assert set(manager.list_adapters()) == set()
    assert all(x is None for x in manager.lora_index_to_id)

    assert not manager.remove_oldest_adapter()
    assert set(manager.list_adapters()) == set()
    assert all(x is None for x in manager.lora_index_to_id)

    # pinning
    assert manager.add_adapter(model_lora3)
    assert manager.activate_adapter(3)
    assert manager.add_adapter(model_lora4)
    assert manager.activate_adapter(4)
    assert set(manager.list_adapters()) == {3, 4}
    with pytest.raises(ValueError):
        assert manager.pin_adapter(1)
    assert manager.pin_adapter(3)
    # Remove manually
    assert manager.remove_adapter(3)
    assert not manager.remove_adapter(3)

    assert set(manager.list_adapters()) == {4}
    assert manager.lora_index_to_id[0] is None
    assert manager.lora_index_to_id[1] == 4

    assert manager.add_adapter(model_lora1)
    assert manager.pin_adapter(1)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(2)

    assert set(manager.list_adapters()) == {1, 2}
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] == 2

    assert manager.remove_oldest_adapter()
    assert set(manager.list_adapters()) == {1}
    assert manager.lora_index_to_id[0] == 1
    assert manager.lora_index_to_id[1] is None

    with pytest.raises(RuntimeError):
        assert manager.remove_oldest_adapter()

    assert set(manager.list_adapters()) == {1}
    assert (
        manager.punica_wrapper_mapping.get(DEFAULT_LANGUAGE_WRAPPER_KEY).device
        == device
    )
    assert manager.device == device


@pytest.mark.parametrize("device", DEVICES)
def test_set_adapter_mapping_refreshes_after_slot_reassignment(
    default_vllm_config, dist_init, dummy_model, device
):
    # An out-of-band add_lora() can LRU-evict and reassign GPU slots while the
    # running batch -- and therefore its LoRAMapping -- is unchanged. The
    # punica metadata must still be re-derived, otherwise in-flight requests
    # are routed to the evicted layout and decode with the wrong adapter.
    model = dummy_model
    model_lora1 = create_lora(1, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora2 = create_lora(2, model, ["dense1", "dense2", "lm_head"], device=device)
    model_lora3 = create_lora(3, model, ["dense1", "dense2", "lm_head"], device=device)
    manager = LRUCacheLoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=3, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    punica_wrapper = manager.punica_wrapper_mapping[DEFAULT_LANGUAGE_WRAPPER_KEY]

    assert manager.add_adapter(model_lora1)
    assert manager.activate_adapter(1)
    assert manager.add_adapter(model_lora2)
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id == [1, 2]

    # Two in-flight requests, one token each, on adapters 1 and 2.
    manager.set_adapter_mapping(LoRAMapping((1, 2), (1, 2)))
    assert punica_wrapper.token_lora_indices.tolist() == [0, 1]

    # Out-of-band add_lora() with both slots held by the running batch:
    # activating 3 evicts 1; re-activating the batch's adapters lands them
    # in swapped slots while the batch itself is unchanged.
    assert manager.add_adapter(model_lora3)
    assert manager.activate_adapter(3)
    assert manager.activate_adapter(1)
    assert manager.activate_adapter(2)
    assert manager.lora_index_to_id == [2, 1]

    # Identical mapping, but the metadata must follow the new slot layout.
    manager.set_adapter_mapping(LoRAMapping((1, 2), (1, 2)))
    assert punica_wrapper.token_lora_indices.tolist() == [1, 0]

    manager.remove_all_adapters()
    assert manager._last_mapping is None
    assert manager._last_slot_layout is None


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager(dist_init, dummy_model, device, tmp_path):
    lora_config = LoRAConfig(
        max_lora_rank=8, max_cpu_loras=4, max_loras=4, lora_dtype=DEFAULT_DTYPE
    )

    dummy_lora_files = f"{tmp_path}/lora_adapter"
    os.makedirs(dummy_lora_files, exist_ok=True)
    create_peft_lora(
        dummy_model,
        save_dir=dummy_lora_files,
        target_modules=["layer1.dense1", "dense2"],
        lora_dtype=DEFAULT_DTYPE,
    )

    model_config = ModelConfig(max_model_len=16)
    vllm_config = VllmConfig(model_config=model_config, lora_config=lora_config)

    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = 2
    worker_adapter_manager = LRUCacheWorkerLoRAManager(
        vllm_config, device, EMBEDDING_MODULES
    )

    worker_adapter_manager.max_num_seqs = 4
    worker_adapter_manager.max_num_batched_tokens = 2

    worker_adapter_manager.create_lora_manager(dummy_model, vllm_config)

    mapping = LoRAMapping([], [])
    worker_adapter_manager.set_active_adapters(
        [LoRARequest("1", 1, dummy_lora_files), LoRARequest("2", 2, dummy_lora_files)],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("3", 3, dummy_lora_files),
            LoRARequest("4", 4, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2, 3, 4}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 3
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[3] == 4

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("2", 2, dummy_lora_files),
            LoRARequest("5", 5, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2, 4, 5}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 5
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[3] == 4

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("1", 1, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2, 4, 5}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 5
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[3] == 4

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("6", 6, dummy_lora_files),
            LoRARequest("7", 7, dummy_lora_files),
            LoRARequest("8", 8, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 6, 7, 8}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 7
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 8
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[3] == 6

    # Over capacity
    with pytest.raises(RuntimeError):
        worker_adapter_manager.set_active_adapters(
            [
                LoRARequest("10", 10, dummy_lora_files),
                LoRARequest("11", 11, dummy_lora_files),
                LoRARequest("12", 12, dummy_lora_files),
                LoRARequest("13", 13, dummy_lora_files),
                LoRARequest("14", 14, dummy_lora_files),
            ],
            mapping,
        )

    assert worker_adapter_manager.device == device
    punica_wrapper = worker_adapter_manager._adapter_manager.punica_wrapper_mapping.get(
        DEFAULT_LANGUAGE_WRAPPER_KEY
    )
    assert punica_wrapper is not None
    assert punica_wrapper.device == device


@pytest.mark.parametrize("device", DEVICES)
def test_worker_adapter_manager(dist_init, dummy_model_gate_up, device, tmp_path):
    # Should remove every LoRA not specified in the request.
    lora_config = LoRAConfig(
        max_lora_rank=8, max_cpu_loras=4, max_loras=4, lora_dtype=DEFAULT_DTYPE
    )

    model_config = ModelConfig(max_model_len=16)
    vllm_config = VllmConfig(model_config=model_config, lora_config=lora_config)

    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = 2

    worker_adapter_manager = WorkerLoRAManager(vllm_config, device, EMBEDDING_MODULES)
    worker_adapter_manager.vocab_size = dummy_model_gate_up.unpadded_vocab_size
    worker_adapter_manager.create_lora_manager(dummy_model_gate_up, vllm_config)

    dummy_lora_files = f"{tmp_path}/lora_adapter"
    os.makedirs(dummy_lora_files, exist_ok=True)
    create_peft_lora(
        dummy_model_gate_up,
        save_dir=dummy_lora_files,
        target_modules=["layer1.dense1", "dense2"],
        lora_dtype=DEFAULT_DTYPE,
    )

    mapping = LoRAMapping([], [])
    worker_adapter_manager.set_active_adapters(
        [LoRARequest("1", 1, dummy_lora_files), LoRARequest("2", 2, dummy_lora_files)],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("3", 3, dummy_lora_files),
            LoRARequest("4", 4, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 3, 4}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 3
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 4

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("2", 2, dummy_lora_files),
            LoRARequest("5", 5, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1, 2, 5}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 2
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 5

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("1", 1, dummy_lora_files),
            LoRARequest("1", 1, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {1}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 1
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] is None
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] is None

    worker_adapter_manager.set_active_adapters(
        [
            LoRARequest("6", 6, dummy_lora_files),
            LoRARequest("7", 7, dummy_lora_files),
            LoRARequest("8", 8, dummy_lora_files),
        ],
        mapping,
    )
    assert worker_adapter_manager.list_adapters() == {6, 7, 8}
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[0] == 8
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[1] == 6
    assert worker_adapter_manager._adapter_manager.lora_index_to_id[2] == 7

    # Over capacity
    with pytest.raises(RuntimeError):
        worker_adapter_manager.set_active_adapters(
            [
                LoRARequest("10", 10, dummy_lora_files),
                LoRARequest("11", 11, dummy_lora_files),
                LoRARequest("12", 12, dummy_lora_files),
                LoRARequest("13", 13, dummy_lora_files),
                LoRARequest("14", 14, dummy_lora_files),
            ],
            mapping,
        )

    assert worker_adapter_manager.device == device
    punica_wrapper = worker_adapter_manager._adapter_manager.punica_wrapper_mapping.get(
        DEFAULT_LANGUAGE_WRAPPER_KEY
    )
    assert punica_wrapper.device == device


@pytest.mark.parametrize("device", DEVICES)
def test_packed_loras(default_vllm_config, dist_init, dummy_model_gate_up, device):
    model = dummy_model_gate_up
    model_lora = create_packed_lora(
        1,
        model,
        module_name="gate_up_proj",
        replaced_module_names=["gate_proj", "up_proj"],
        device=device,
    )
    model_lora1 = create_packed_lora(
        2,
        model,
        module_name="gate_up_proj",
        replaced_module_names=["gate_proj", "up_proj"],
        device=device,
        empty_replaced_module_name="gate_proj",
    )

    manager = LoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=2, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    model = manager.model

    assert isinstance(
        model.get_submodule("gate_up_proj"), MergedColumnParallelLinearWithLoRA
    )
    # Verify packed lora is correct
    model_lora_clone = model_lora.clone(1)
    model_lora_clone1 = model_lora1.clone(1)
    assert manager.add_adapter(model_lora)
    assert manager.add_adapter(model_lora1)

    assert model_lora.get_lora("gate_proj") is None
    assert model_lora.get_lora("up_proj") is None
    assert model_lora1.get_lora("up_proj") is None
    packed_lora = model_lora.get_lora("gate_up_proj")
    assert packed_lora and isinstance(packed_lora, PackedLoRALayerWeights)

    gate_lora = model_lora_clone.get_lora("gate_proj")
    assert gate_lora is not None
    torch.testing.assert_close(packed_lora.lora_a[0], gate_lora.lora_a)
    torch.testing.assert_close(packed_lora.lora_b[0], gate_lora.lora_b)
    up_lora = model_lora_clone.get_lora("up_proj")
    assert up_lora is not None
    torch.testing.assert_close(packed_lora.lora_a[1], up_lora.lora_a)
    torch.testing.assert_close(packed_lora.lora_b[1], up_lora.lora_b)

    packed_lora1 = model_lora1.get_lora("gate_up_proj")
    assert packed_lora1 and isinstance(packed_lora1, PackedLoRALayerWeights)

    assert packed_lora1.lora_a[0] is None
    assert packed_lora1.lora_b[0] is None
    up_lora1 = model_lora_clone1.get_lora("up_proj")
    assert up_lora1 is not None
    torch.testing.assert_close(packed_lora1.lora_a[1], up_lora1.lora_a)
    torch.testing.assert_close(packed_lora1.lora_b[1], up_lora1.lora_b)


@pytest.mark.parametrize("device", DEVICES)
def test_packed_loras_layer_override(
    default_vllm_config, dist_init, dummy_model_gate_up, device
):
    model = dummy_model_gate_up
    model.gate_up_proj.lora_packed_modules = ["gate_proj", "gate_proj"]
    model_lora = create_packed_lora(
        1,
        model,
        module_name="gate_up_proj",
        replaced_module_names=["gate_proj", "up_proj"],
        device=device,
        empty_replaced_module_name="up_proj",
    )
    gate_lora = model_lora.get_lora("gate_proj")
    assert gate_lora is not None

    manager = LoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8, max_cpu_loras=2, max_loras=2, lora_dtype=DEFAULT_DTYPE
        ),
        device=device,
        vllm_config=default_vllm_config,
    )
    assert manager.add_adapter(model_lora)

    packed_lora = model_lora.get_lora("gate_up_proj")
    assert isinstance(packed_lora, PackedLoRALayerWeights)
    for i in range(2):
        torch.testing.assert_close(packed_lora.lora_a[i], gate_lora.lora_a)
        torch.testing.assert_close(packed_lora.lora_b[i], gate_lora.lora_b)


def _test_target_modules(
    model,
    target_modules: list[str] | None,
    device: str,
    expected_lora: list[tuple[str, type]],
    expected_no_lora: list[tuple[str, type]],
    vllm_config,
):
    """Create a LoRAModelManager and assert which modules have LoRA applied."""
    LoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=8,
            max_cpu_loras=2,
            max_loras=2,
            lora_dtype=DEFAULT_DTYPE,
            target_modules=target_modules,
        ),
        device=device,
        vllm_config=vllm_config,
    )
    for module_path, lora_cls in expected_lora:
        assert isinstance(model.get_submodule(module_path), lora_cls)
    for module_path, lora_cls in expected_no_lora:
        assert not isinstance(model.get_submodule(module_path), lora_cls)


@pytest.mark.parametrize("device", DEVICES)
def test_target_modules_config(default_vllm_config, dist_init, dummy_model, device):
    """Test that target_modules config restricts which modules get LoRA applied."""
    _test_target_modules(
        dummy_model,
        ["dense1"],
        device,
        expected_lora=[
            ("dense1", ColumnParallelLinearWithLoRA),
            ("layer1.dense1", ColumnParallelLinearWithLoRA),
        ],
        expected_no_lora=[
            ("dense2", RowParallelLinearWithLoRA),
            ("layer1.dense2", RowParallelLinearWithLoRA),
        ],
        vllm_config=default_vllm_config,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_target_modules_multiple(default_vllm_config, dist_init, dummy_model, device):
    """Test that multiple target_modules work correctly."""
    _test_target_modules(
        dummy_model,
        ["dense1", "dense2"],
        device,
        expected_lora=[
            ("dense1", ColumnParallelLinearWithLoRA),
            ("layer1.dense1", ColumnParallelLinearWithLoRA),
            ("dense2", RowParallelLinearWithLoRA),
            ("layer1.dense2", RowParallelLinearWithLoRA),
        ],
        expected_no_lora=[],
        vllm_config=default_vllm_config,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_target_modules_none_uses_all(
    default_vllm_config, dist_init, dummy_model, device
):
    """Test that target_modules=None uses all supported modules."""
    _test_target_modules(
        dummy_model,
        None,
        device,
        expected_lora=[
            ("dense1", ColumnParallelLinearWithLoRA),
            ("layer1.dense1", ColumnParallelLinearWithLoRA),
            ("dense2", RowParallelLinearWithLoRA),
            ("layer1.dense2", RowParallelLinearWithLoRA),
        ],
        expected_no_lora=[],
        vllm_config=default_vllm_config,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_target_modules_match_packed_runtime_modules(
    default_vllm_config, dist_init, dummy_model_gate_up, device
):
    """Packed runtime modules should be selected by their adapter-visible names."""
    _test_target_modules(
        dummy_model_gate_up,
        ["gate_proj"],
        device,
        expected_lora=[("gate_up_proj", MergedColumnParallelLinearWithLoRA)],
        expected_no_lora=[
            ("dense1", ColumnParallelLinearWithLoRA),
            ("dense2", RowParallelLinearWithLoRA),
            ("layer1.dense1", ColumnParallelLinearWithLoRA),
            ("layer1.dense2", RowParallelLinearWithLoRA),
        ],
        vllm_config=default_vllm_config,
    )


def _slot_manager(model, vllm_config, device, max_loras=2):
    return LRUCacheLoRAModelManager(
        model,
        2,
        2,
        2,
        LoRAConfig(
            max_lora_rank=16,
            max_cpu_loras=4,
            max_loras=max_loras,
            lora_dtype=DEFAULT_DTYPE,
        ),
        device=device,
        vllm_config=vllm_config,
    )


class _RecordSlotWrites(TorchDispatchMode):
    """Count actual storage writes, including same-value padding resets."""

    def __init__(self, tensors):
        super().__init__()
        self.written = {t.untyped_storage().data_ptr(): 0 for t in tensors}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func._schema.is_mutable and isinstance(args[0], torch.Tensor):
            target = args[0]
            pointer = target.untyped_storage().data_ptr()
            if pointer in self.written:
                self.written[pointer] += target.numel()
        return func(*args, **(kwargs or {}))


def _assert_slot_holds(manager, adapter_id, module_name, lora_a, lora_b):
    """The slot equals (lora_a, lora_b), zero-padded to max_lora_rank."""
    (view_a,), (view_b,) = manager.get_adapter_slot_weights(adapter_id, [module_name])[
        module_name
    ]
    rank = lora_a.shape[0]
    torch.testing.assert_close(view_a[:rank], lora_a.to(view_a))
    torch.testing.assert_close(view_b[:, :rank], lora_b.to(view_b))
    assert not view_a[rank:].any() and not view_b[:, rank:].any()


@pytest.mark.parametrize("device", DEVICES)
def test_adapter_slot_views_alias_the_forward_buffers(
    default_vllm_config, dist_init, dummy_model, device
):
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    lora = create_lora(1, manager.model, ["dense1", "dense2", "lm_head"], device)
    expected = lora.clone(1)
    assert manager.get_adapter_slot(1) is None
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    slot = manager.get_adapter_slot(1)
    assert slot == manager.lora_index_to_id.index(1)

    for name in ("dense1", "dense2", "lm_head"):
        weights = expected.loras[name]
        _assert_slot_holds(manager, 1, name, weights.lora_a, weights.lora_b)

    # A write through the view lands in the buffer the forward reads.
    (view_a,), _ = manager.get_adapter_slot_weights(1, ["dense1"])["dense1"]
    view_a.fill_(3.0)
    assert (manager.modules["dense1"].lora_a_stacked[0][slot, 0] == 3.0).all()

    with pytest.raises(ValueError, match="not active"):
        manager.get_adapter_slot_weights(2)
    with pytest.raises(KeyError, match="not a LoRA module"):
        manager.get_adapter_slot_weights(1, ["dense3"])


@pytest.mark.parametrize("device", DEVICES)
def test_updated_adapter_weights_survive_eviction(
    default_vllm_config, dist_init, dummy_model, device
):
    manager = _slot_manager(dummy_model, default_vllm_config, device, max_loras=1)
    lora1 = create_lora(1, manager.model, ["dense1", "dense2"], device)
    lora2 = create_lora(2, manager.model, ["dense1", "dense2"], device)
    manager.add_adapter(lora1)
    manager.add_adapter(lora2)
    manager.activate_adapter(1)

    new_a = torch.rand_like(lora1.loras["dense1"].lora_a)
    new_b = torch.rand_like(lora1.loras["dense1"].lora_b)
    untouched = lora1.loras["dense2"]
    untouched_a, untouched_b = untouched.lora_a.clone(), untouched.lora_b.clone()
    manager.update_adapter_weights(1, {"dense1": (new_a, new_b)})
    _assert_slot_holds(manager, 1, "dense1", new_a, new_b)

    # The only slot goes to adapter 2, then adapter 1 is reloaded from cache.
    manager.activate_adapter(2)
    assert manager.get_adapter_slot(1) is None
    manager.activate_adapter(1)
    _assert_slot_holds(manager, 1, "dense1", new_a, new_b)
    _assert_slot_holds(manager, 1, "dense2", untouched_a, untouched_b)

    # An inactive adapter is updated in the cache and picks it up on activation.
    newer_a = torch.rand_like(new_a)
    manager.update_adapter_weights(2, {"dense1": (newer_a, new_b)})
    torch.testing.assert_close(lora2.loras["dense1"].lora_a, newer_a)


@pytest.mark.parametrize("device", DEVICES)
def test_gpu_only_update_requires_a_pinned_adapter(
    default_vllm_config, dist_init, dummy_model, device
):
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    lora = create_lora(1, manager.model, ["dense1"], device)
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    cached = lora.loras["dense1"]
    cached_a, cached_b = cached.lora_a.clone(), cached.lora_b.clone()
    new_a = torch.rand_like(cached_a)
    new_b = torch.rand_like(cached_b)

    with pytest.raises(ValueError, match="pinned"):
        manager.update_adapter_weights(
            1, {"dense1": (new_a, new_b)}, update_cpu_cache=False
        )
    manager.pin_adapter(1)
    views = manager.get_adapter_slot_weights(1, ["dense1"])["dense1"]
    for value in (1.0, 2.0):
        new_a.fill_(value)
        new_b.fill_(value)
        with _RecordSlotWrites([t for side in views for t in side]) as writes:
            manager.update_adapter_weights(
                1, {"dense1": (new_a, new_b)}, update_cpu_cache=False
            )
        # Repeated writes touch the actual rank once, leaving padding alone.
        assert sum(writes.written.values()) == new_a.numel() + new_b.numel()
        _assert_slot_holds(manager, 1, "dense1", new_a, new_b)
    # The cached copy is left as it was.
    torch.testing.assert_close(cached.lora_a, cached_a)
    torch.testing.assert_close(cached.lora_b, cached_b)


@pytest.mark.parametrize("device", DEVICES)
def test_gpu_only_embedding_update_preserves_rank_padding(
    default_vllm_config, dist_init, dummy_model, device
):
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    class ScaledEmbedding(VocabParallelEmbedding):
        embed_scale = 2.0

    with torch.device(device):
        dummy_model.add_module("embed_tokens", ScaledEmbedding(67, 10))
    dummy_model.embedding_modules = {
        "lm_head": "lm_head",
        "embed_tokens": "embed_tokens",
    }
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    a = torch.ones(8, 67, device=device)
    b = torch.ones(10, 8, device=device)
    cached = LoRALayerWeights("embed_tokens", 8, 8, a.clone(), b.clone())
    manager.add_adapter(LoRAModel(1, 8, {"embed_tokens": cached}))
    manager.activate_adapter(1)
    manager.pin_adapter(1)
    (view_a,), (view_b,) = manager.get_adapter_slot_weights(1, ["embed_tokens"])[
        "embed_tokens"
    ]
    for value in (3.0, 4.0):
        a.fill_(value)
        b.fill_(value)
        with _RecordSlotWrites([view_a, view_b]) as writes:
            manager.update_adapter_weights(
                1, {"embed_tokens": (a, b)}, update_cpu_cache=False
            )
        # B is copied and scaled once; no rank padding or padded vocab is written.
        assert sum(writes.written.values()) == a.numel() + 2 * b.numel()
        torch.testing.assert_close(view_a[:8], a)
        torch.testing.assert_close(view_b[:, :8], b * ScaledEmbedding.embed_scale)
        assert not view_a[8:].any() and not view_b[:, 8:].any()
    torch.testing.assert_close(cached.lora_a, torch.ones_like(a))
    torch.testing.assert_close(cached.lora_b, torch.ones_like(b))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("update_cpu_cache", [False, True])
def test_update_adapter_weights_validates_before_writing(
    default_vllm_config, dist_init, dummy_model, device, update_cpu_cache
):
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    lora = create_lora(1, manager.model, ["dense1", "dense2"], device)
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    manager.pin_adapter(1)
    good = lora.loras["dense1"]
    good_a, good_b = good.lora_a.clone(), good.lora_b.clone()
    bad = lora.loras["dense2"]
    with pytest.raises(ValueError, match="dense2 slice 0 A"):
        manager.update_adapter_weights(
            1,
            {
                "dense1": (torch.rand_like(good.lora_a), torch.rand_like(good.lora_b)),
                "dense2": (bad.lora_a[:4], bad.lora_b),
            },
            update_cpu_cache=update_cpu_cache,
        )
    # dense1 came first in the mapping and must not have been written.
    _assert_slot_holds(manager, 1, "dense1", good_a, good_b)
    torch.testing.assert_close(good.lora_a, good_a)
    torch.testing.assert_close(good.lora_b, good_b)

    with pytest.raises(ValueError, match="not registered"):
        manager.update_adapter_weights(7, {})
    with pytest.raises(ValueError, match="no weights for output"):
        manager.update_adapter_weights(1, {"output": (good.lora_a, good.lora_b)})


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("update_cpu_cache", [False, True])
def test_update_snapshots_aliases_before_reset(
    default_vllm_config, dist_init, dummy_model, device, update_cpu_cache
):
    """Resubmitting a slot view must not erase its own input."""
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    lora = create_lora(1, manager.model, ["dense1"], device)
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    manager.pin_adapter(1)
    (a,), (b,) = manager.get_adapter_slot_weights(1, ["dense1"])["dense1"]
    source_a, source_b = a[:8], b[:, :8]
    expected_a, expected_b = source_a.clone(), source_b.clone()
    manager.update_adapter_weights(
        1, {"dense1": (source_a, source_b)}, update_cpu_cache=update_cpu_cache
    )
    _assert_slot_holds(manager, 1, "dense1", expected_a, expected_b)


@pytest.mark.parametrize(
    "layout", ["gated", "non_gated", "3d", "3d_interleaved", "shared"]
)
@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA sync check")
def test_moe_slot_write_does_not_sync_with_cpu(moe_lora_layer, monkeypatch, layout):
    layer = moe_lora_layer(layout, device="cuda")
    views_a, views_b = layer.slot_weights(0)
    source_a, source_b = (
        [torch.ones_like(a) for a in views_a],
        [torch.ones_like(b) for b in views_b],
    )
    if layout == "non_gated":
        source_a.append(source_a[0])
        source_b.append(source_b[0])
    monkeypatch.setattr(gpu_sync_debug, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gpu_sync_debug, "_sync_check_enabled", True)

    @gpu_sync_debug.with_gpu_sync_check
    def write_and_reset():
        with torch.inference_mode():
            layer.set_lora(0, source_a, source_b)
            layer.reset_lora(0)

    write_and_reset()
    assert layer.adapter_enabled[0] == 0


@pytest.mark.parametrize(
    "layout", ["gated", "non_gated", "3d", "3d_interleaved", "shared"]
)
@pytest.mark.parametrize("parallel", ["none", "tp", "sharded", "ep"])
@pytest.mark.parametrize("update_cpu_cache", [False, True])
def test_moe_slot_updates_follow_loading_layout_and_cache_policy(
    default_vllm_config,
    dist_init,
    dummy_model,
    moe_lora_layer,
    layout,
    parallel,
    update_cpu_cache,
):
    """Updates use the same TP/EP/shared layout as loading, and survive eviction."""
    layer = moe_lora_layer(layout, parallel)
    manager = _slot_manager(dummy_model, default_vllm_config, "cpu")
    manager.modules["experts"] = layer
    shapes_a = [(4, 8, 16), (4, 8, 32)]
    shapes_b = [(4, 64 if layout.startswith("3d") else 32, 8), (4, 16, 8)]
    if layout in ("gated", "shared"):
        shapes_a.append(shapes_a[0])
        shapes_b.append(shapes_b[0])
    if layout == "shared":
        shapes_a[0] = shapes_a[2] = (1, 8, 16)
        shapes_b[1] = (1, 16, 8)
    new_a = [torch.randn(shape) for shape in shapes_a]
    new_b = [torch.randn(shape) for shape in shapes_b]

    # EP's cache contains local experts; callers can still supply global tensors.
    def cached(t):
        return (t[2:] if parallel == "ep" and t.shape[0] == 4 else t).clone()

    old_a, old_b = (
        [torch.zeros_like(cached(t)) for t in new_a],
        [torch.zeros_like(cached(t)) for t in new_b],
    )
    if layout == "non_gated":
        old_a.append(old_a[0])
        old_b.append(old_b[0])
    weights = PackedLoRALayerWeights(
        "experts",
        8,
        [8] * len(old_a),
        old_a,
        old_b,
        scaling=[1.0] * len(old_a),
    )
    lora = LoRAModel(1, 8, {"experts": weights})
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    if not update_cpu_cache:
        manager.pin_adapter(1)
    with _RecordSlotWrites([layer.adapter_enabled]) as writes:
        manager.update_adapter_weights(
            1, {"experts": (new_a, new_b)}, update_cpu_cache=update_cpu_cache
        )
    if not update_cpu_cache:
        assert sum(writes.written.values()) == 0
    actual = manager.get_adapter_slot_weights(1, ["experts"])["experts"]
    # Independently load the expected weights through the existing layer API.
    reference = moe_lora_layer(layout, parallel)
    expected_a, expected_b = [cached(t) for t in new_a], [cached(t) for t in new_b]
    if layout == "non_gated":
        expected_a.append(expected_a[0])
        expected_b.append(expected_b[0])
    reference.set_lora(0, expected_a, expected_b)
    for views, expected in zip(actual, reference.slot_weights(0)):
        for view, value in zip(views, expected):
            torch.testing.assert_close(view, value)
    assert layer.adapter_enabled[manager.get_adapter_slot(1)] == 1
    malformed_a = [new_a[0][..., :-1], *new_a[1:]]
    with pytest.raises(ValueError, match="experts slice 0 A"):
        manager.update_adapter_weights(
            1,
            {"experts": (malformed_a, new_b)},
            update_cpu_cache=update_cpu_cache,
        )
    for views, expected in zip(actual, reference.slot_weights(0)):
        for view, value in zip(views, expected):
            torch.testing.assert_close(view, value)
    if update_cpu_cache:
        # A partial B update must retain every other factor, including
        # non-gated w1's aliased placeholder and shared-outer factors.
        replacement = torch.zeros_like(new_b[0])
        manager.update_adapter_weights(
            1,
            {
                "experts": (
                    [None] * len(new_a),
                    [replacement] + [None] * (len(new_b) - 1),
                )
            },
        )
        expected_b[0].zero_()
        reference.set_lora(0, expected_a, expected_b)
        manager.deactivate_adapter(1)
        manager.activate_adapter(1)
        for views, expected in zip(layer.slot_weights(0), reference.slot_weights(0)):
            for view, value in zip(views, expected):
                torch.testing.assert_close(view, value)
    else:
        assert all(not t.any() for t in weights.lora_a + weights.lora_b)


@pytest.mark.parametrize("device", DEVICES)
def test_update_one_slice_of_a_packed_module(
    default_vllm_config, dist_init, dummy_model_gate_up, device
):
    manager = _slot_manager(dummy_model_gate_up, default_vllm_config, device)
    lora = create_packed_lora(
        1,
        manager.model,
        module_name="gate_up_proj",
        replaced_module_names=["gate_proj", "up_proj"],
        device=device,
    )
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    packed = lora.loras["gate_up_proj"]
    gate_a, gate_b = packed.lora_a[0].clone(), packed.lora_b[0].clone()
    up_a, up_b = torch.rand_like(packed.lora_a[1]), torch.rand_like(packed.lora_b[1])

    manager.update_adapter_weights(1, {"gate_up_proj": ([None, up_a], [None, up_b])})
    views_a, views_b = manager.get_adapter_slot_weights(1, ["gate_up_proj"])[
        "gate_up_proj"
    ]
    # The merged packed weights are cached on CPU, as in serving.
    for view, expected in (
        (views_a[0][:8], gate_a),
        (views_b[0][:, :8], gate_b),
        (views_a[1][:8], up_a),
        (views_b[1][:, :8], up_b),
    ):
        torch.testing.assert_close(view, expected.to(view))

    with pytest.raises(ValueError, match="2 LoRA slices"):
        manager.update_adapter_weights(1, {"gate_up_proj": (up_a, up_b)})
    manager.pin_adapter(1)
    source_a = [views_a[1][:8], views_a[0][:8]]
    source_b = [views_b[1][:, :8], views_b[0][:, :8]]
    expected_a = [t.clone() for t in source_a]
    expected_b = [t.clone() for t in source_b]
    manager.update_adapter_weights(
        1, {"gate_up_proj": (source_a, source_b)}, update_cpu_cache=False
    )
    for views, expected in ((views_a, expected_a), (views_b, expected_b)):
        for view, value in zip(views, expected):
            torch.testing.assert_close(view[: value.shape[0], : value.shape[1]], value)
    with pytest.raises(ValueError, match="needs every slice"):
        manager.update_adapter_weights(
            1, {"gate_up_proj": ([None, up_a], [None, up_b])}, update_cpu_cache=False
        )

    # The GPU-only API also refuses an adapter whose gate slice was never loaded.
    missing = LoRAModel(
        2,
        8,
        {"up_proj": LoRALayerWeights("up_proj", 8, 8, up_a, up_b)},
    )
    manager.add_adapter(missing)
    manager.activate_adapter(2)
    manager.pin_adapter(2)
    with pytest.raises(ValueError, match="needs every slice"):
        manager.update_adapter_weights(
            2, {"gate_up_proj": ([None, up_a], [None, up_b])}, update_cpu_cache=False
        )
    absent_a, absent_b = manager.get_adapter_slot_weights(2, ["gate_up_proj"])[
        "gate_up_proj"
    ]
    assert not absent_a[0].any() and not absent_b[0].any()


@pytest.mark.parametrize("device", DEVICES)
def test_update_skips_modules_of_other_pipeline_ranks(
    default_vllm_config, dist_init, dummy_model, device
):
    # This rank does not hold layer1, as on a later pipeline-parallel stage.
    dummy_model.layer1 = PPMissingLayer()
    manager = _slot_manager(dummy_model, default_vllm_config, device)
    lora = create_lora(1, manager.model, ["dense1"], device)
    manager.add_adapter(lora)
    manager.activate_adapter(1)
    new_a = torch.rand_like(lora.loras["dense1"].lora_a)
    new_b = torch.rand_like(lora.loras["dense1"].lora_b)
    elsewhere = (torch.rand(8, 100), torch.rand(10, 8))

    manager.update_adapter_weights(
        1, {"dense1": (new_a, new_b), "layer1.dense1": elsewhere}
    )
    _assert_slot_holds(manager, 1, "dense1", new_a, new_b)
    with pytest.raises(KeyError, match="not a LoRA module"):
        manager.update_adapter_weights(1, {"layer2.dense1": elsewhere})


@pytest.mark.parametrize("device", DEVICES)
def test_update_adapter_loaded_under_inference_mode(
    default_vllm_config, dist_init, dummy_model, device
):
    """The model runner loads adapters in inference mode; RPCs run outside it."""
    with torch.inference_mode():
        manager = _slot_manager(dummy_model, default_vllm_config, device)
        lora = create_lora(1, manager.model, ["dense1"], device)
        manager.add_adapter(lora)
        manager.activate_adapter(1)
    new_a = torch.rand_like(lora.loras["dense1"].lora_a)
    new_b = torch.rand_like(lora.loras["dense1"].lora_b)
    manager.update_adapter_weights(1, {"dense1": (new_a, new_b)})
    _assert_slot_holds(manager, 1, "dense1", new_a, new_b)
