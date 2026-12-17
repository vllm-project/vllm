# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from dataclasses import replace
from types import SimpleNamespace

import msgspec
import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from tests.kernels.moe.utils import make_dummy_moe_config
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
from vllm.lora.load_event import LoRALoadEvent
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights, PackedLoRALayerWeights
from vllm.lora.model_manager import (
    DEFAULT_LANGUAGE_WRAPPER_KEY,
    AdapterLRUCache,
    LoRAMapping,
    LoRAModelManager,
    LRUCacheLoRAModelManager,
    from_layer,
)
from vllm.lora.peft_helper import PEFTHelper
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import (
    MAX_PENDING_LOAD_TIMINGS,
    LRUCacheWorkerLoRAManager,
    WorkerLoRAManager,
)
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.platforms import current_platform
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin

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


@pytest.mark.parametrize(
    "alias_name,target_modules",
    [("gate", None), ("routed_input_transform", ["gate"])],
    ids=["same_alias_name", "divergent_alias_name"],
)
@pytest.mark.parametrize("runner_first", [False, True])
def test_dedup_shared_module_across_paths(
    default_vllm_config,
    dist_init,
    dummy_model,
    monkeypatch,
    runner_first,
    alias_name,
    target_modules,
):
    """A module reachable from two attribute paths (e.g. a MoE gate held
    both directly on the block and inside its inner runner) must produce a
    single LoRA wrapper. Both paths must end up pointing to that same
    wrapper instance, and only the canonical path should live in
    `manager.modules` — otherwise activate_adapter would call `reset_lora`
    on the alias and clobber weights set under the canonical name.

    The alias attribute name can differ from the canonical one: NemotronH's
    latent MoE holds `fc1_latent_proj` on the block and
    `routed_input_transform` inside its runner, which does not match the
    target filter. The rewire therefore has to run before that filter, or
    the forward path through the alias silently bypasses LoRA
    (vllm-project/vllm#70628).
    """
    from tests.kernels.moe.utils import make_dummy_moe_config
    from vllm.model_executor.layers.linear import ReplicatedLinear

    # Holds the SAME gate instance under another path, mirroring how
    # MoERunner references the block's gate in qwen3_moe (same name) and the
    # latent projection in NemotronH (different name).
    class _Runner(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.moe_config = make_dummy_moe_config()
            setattr(self, alias_name, g)

    class AliasContainer(nn.Module):
        def __init__(self, gate: nn.Module):
            super().__init__()
            self.gate = gate  # canonical path: "moe.gate"
            self.runner = _Runner(gate)
            if runner_first:
                self._modules["gate"] = self._modules.pop("gate")

    monkeypatch.setattr("vllm.lora.model_manager.MoERunner", _Runner)
    gate = ReplicatedLinear(10, 4, bias=False)
    model = dummy_model
    model.add_module("moe", AliasContainer(gate))

    assert model.moe.gate is getattr(model.moe.runner, alias_name)

    manager = LoRAModelManager(
        model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=8,
            max_cpu_loras=8,
            max_loras=8,
            lora_dtype=DEFAULT_DTYPE,
            target_modules=target_modules,
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )

    canonical = manager.model.get_submodule("moe.gate")
    alias = getattr(manager.model.get_submodule("moe.runner"), alias_name)

    # Same wrapper instance on both paths so forward through either side
    # sees the LoRA-augmented module.
    assert isinstance(canonical, ReplicatedLinearWithLoRA)
    assert alias is canonical

    # Only the canonical path is tracked as a LoRA target. Tracking the
    # alias would cause activate_adapter to reset_lora on it after the
    # canonical entry already populated the weights.
    assert "moe.gate" in manager.modules
    assert f"moe.runner.{alias_name}" not in manager.modules


def test_alias_held_by_a_wrapped_runner(
    default_vllm_config, dist_init, dummy_model, monkeypatch
):
    """When LoRA wraps the MoE runner that holds an alias, the alias must be
    rewired on the runner the wrapper forwards to, not on the wrapper: the
    runner's forward reads its own attribute, so it would bypass LoRA."""

    class _Runner(nn.Module):
        def __init__(self, gate: nn.Module):
            super().__init__()
            self.moe_config = replace(make_dummy_moe_config(), is_lora_enabled=True)
            self.gate = gate

    class _RunnerWithLoRA(BaseLayerWithLoRA):
        def __init__(self, base_layer: nn.Module):
            super().__init__()
            self.base_layer = base_layer

        def set_mapping(self, punica_wrapper) -> None:
            pass

    class _Block(nn.Module):
        def __init__(self, gate: nn.Module):
            super().__init__()
            self.gate = gate
            self.runner = _Runner(gate)

    def wrap_runner(layer, *args, **kwargs):
        if isinstance(layer, _Runner):
            return _RunnerWithLoRA(layer)
        return from_layer(layer, *args, **kwargs)

    monkeypatch.setattr("vllm.lora.model_manager.MoERunner", _Runner)
    monkeypatch.setattr("vllm.lora.model_manager.from_layer", wrap_runner)
    model = dummy_model
    model.add_module("moe", _Block(ReplicatedLinear(10, 4, bias=False)))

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
    runner = manager.model.get_submodule("moe.runner")
    assert isinstance(canonical, ReplicatedLinearWithLoRA)
    assert isinstance(runner, _RunnerWithLoRA)
    assert runner.base_layer.gate is canonical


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
            max_lora_rank=8,
            max_cpu_loras=8,
            max_loras=8,
            lora_dtype=DEFAULT_DTYPE,
            enable_embedding_modules=True,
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


@pytest.mark.parametrize("target_modules", [["lm_head"], ["dense1", "lm_head"], None])
def test_dummy_lora_covers_lm_head(
    default_vllm_config, dist_init, dummy_model, target_modules
):
    """The warmup dummy LoRA must include lm_head. Its LoRA wrapper is
    registered as `lm_head` but mounted at `logits_processor`, so it is not
    found by walking the module tree. With an lm_head-only target the dummy
    LoRA was empty and adding it raised StopIteration.
    """
    from vllm.lora.layers import LogitsProcessorWithLoRA

    rank = 8
    manager = LoRAModelManager(
        dummy_model,
        1,
        1,
        1,
        LoRAConfig(
            max_lora_rank=rank,
            max_cpu_loras=8,
            max_loras=8,
            lora_dtype=DEFAULT_DTYPE,
            target_modules=target_modules,
            enable_embedding_modules=target_modules is None,
        ),
        torch.device(DEVICES[0]),
        default_vllm_config,
    )
    lm_head = manager.modules["lm_head"]
    assert isinstance(lm_head, LogitsProcessorWithLoRA)

    dummy = manager.create_dummy_lora(1, rank, EMBEDDING_MODULES)

    assert set(dummy.loras) == set(manager.modules)
    lm_head_lora = dummy.loras["lm_head"]
    assert lm_head_lora.lora_a.shape == (rank, lm_head.lora_a_stacked[0].shape[-1])
    assert lm_head_lora.lora_b.shape == (lm_head.lora_b_stacked[0].shape[-2], rank)

    assert manager.add_adapter(dummy)
    assert manager.activate_adapter(1)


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
    manager.lora_config = LoRAConfig()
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


@pytest.mark.parametrize(
    ("num_experts", "ep_size", "ep_rank", "local_experts"),
    [(2, 1, 0, slice(0, 2)), (5, 2, 1, slice(3, 5))],
)
def test_3d_moe_lora_pinned_once(
    count_pins, num_experts, ep_size, ep_rank, local_experts
):
    rank = 4
    module = FusedMoE3DWithLoRA.__new__(FusedMoE3DWithLoRA)
    nn.Module.__init__(module)
    module.moe_config = SimpleNamespace(
        num_experts=num_experts,
        moe_parallel_config=SimpleNamespace(ep_rank=ep_rank, ep_size=ep_size),
    )
    module.w13_lora_a_stacked = (torch.zeros(1, 2, rank, 8),)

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
    expected_gate_a = gate_up.lora_a.reshape(num_experts, rank, 8)[local_experts]
    expected_down_b = down.lora_b.reshape(8, rank, num_experts)[
        ..., local_experts
    ].permute(2, 0, 1)

    _bare_manager(modules={"experts": module})._create_merged_loras_inplace(lora_model)

    assert list(lora_model.loras) == ["experts"]
    assert len(count_pins) == 4
    torch.testing.assert_close(lora_model.loras["experts"].lora_a[0], expected_gate_a)
    torch.testing.assert_close(lora_model.loras["experts"].lora_b[1], expected_down_b)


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

    manager = _bare_manager(modules={"experts": FusedMoE3DWithLoRA()})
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
            max_lora_rank=8,
            max_cpu_loras=3,
            max_loras=2,
            lora_dtype=DEFAULT_DTYPE,
            enable_embedding_modules=True,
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
def test_pin_adapter_failure_does_not_leak_cpu_pin(
    default_vllm_config, dist_init, dummy_model, device
):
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

    assert manager.add_adapter(model_lora1)
    assert manager.add_adapter(model_lora2)
    assert manager.add_adapter(model_lora3)

    # Fill and pin all GPU slots (max_loras=2), leaving adapter 3 only in CPU cache.
    assert manager.pin_adapter(1)
    assert manager.pin_adapter(2)

    # Pinning adapter 3 fails because no GPU slot can be evicted.
    with pytest.raises(RuntimeError, match="All items are pinned"):
        manager.pin_adapter(3)

    # Adapter 3 must remain evictable from the CPU cache after the failed pin.
    assert manager.remove_oldest_adapter()
    assert set(manager.list_adapters()) == {1, 2}

    # Unregistered adapters still fail with ValueError.
    with pytest.raises(ValueError, match="not registered"):
        manager.pin_adapter(999)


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


def _lru_lora_manager(
    dummy_model, device, tmp_path, max_cpu_loras: int = 3, max_loras: int = 2
) -> tuple[LRUCacheWorkerLoRAManager, str]:
    """An LRU worker LoRA manager over dummy_model, and the path of a rank-8
    adapter for it."""
    lora_files = f"{tmp_path}/lora_adapter"
    os.makedirs(lora_files, exist_ok=True)
    create_peft_lora(
        dummy_model,
        save_dir=lora_files,
        target_modules=["layer1.dense1", "dense2"],
        lora_dtype=DEFAULT_DTYPE,
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=16),
        lora_config=LoRAConfig(
            max_lora_rank=8,
            max_cpu_loras=max_cpu_loras,
            max_loras=max_loras,
            lora_dtype=DEFAULT_DTYPE,
        ),
    )
    vllm_config.scheduler_config.max_num_seqs = 4
    vllm_config.scheduler_config.max_num_batched_tokens = 2
    manager = LRUCacheWorkerLoRAManager(vllm_config, device, EMBEDDING_MODULES)
    manager.create_lora_manager(dummy_model, vllm_config)
    return manager, lora_files


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager_activates_in_id_order(
    dist_init, dummy_model, device, tmp_path
):
    """A batch's adapters are activated in lora_int_id order, whatever the
    iteration order of the request set."""
    manager, lora_files = _lru_lora_manager(
        dummy_model, device, tmp_path, max_cpu_loras=4, max_loras=4
    )

    # Names whose set order disagrees with id order, so the test cannot pass
    # by luck of the hash seed.
    suffix = 0
    while True:
        batch = {LoRARequest(f"adapter-{i}-{suffix}", i, lora_files) for i in (1, 2, 3)}
        if [r.lora_int_id for r in batch] != [1, 2, 3]:
            break
        suffix += 1

    manager.set_active_adapters(batch, None)

    adapter_manager = manager._adapter_manager
    assert list(adapter_manager._registered_adapters.order) == [1, 2, 3]
    assert list(adapter_manager._active_adapters.order) == [1, 2, 3]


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
def test_target_modules_none_uses_defaults(
    default_vllm_config, dist_init, dummy_model, device
):
    """The default wraps supported linear layers and leaves lm_head unwrapped."""
    from vllm.lora.layers import LogitsProcessorWithLoRA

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
        expected_no_lora=[("logits_processor", LogitsProcessorWithLoRA)],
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


def _without_timings(event: LoRALoadEvent | None) -> LoRALoadEvent | None:
    return None if event is None else msgspec.structs.replace(event, load_times=[])


def _lora_runner(dummy_model, device, tmp_path) -> tuple[LoRAModelRunnerMixin, str]:
    manager, lora_files = _lru_lora_manager(dummy_model, device, tmp_path)
    runner = LoRAModelRunnerMixin.__new__(LoRAModelRunnerMixin)
    runner.lora_config = manager.lora_config
    runner.lora_manager = manager
    return runner, lora_files


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager_load_events(
    dist_init, dummy_model, device, tmp_path
):
    """take_load_event reports both cache tiers, pinning and ranks, returns
    None while nothing changed, and forgets names once an adapter is evicted."""
    manager, lora_files = _lru_lora_manager(dummy_model, device, tmp_path)

    def request(i: int) -> LoRARequest:
        return LoRARequest(f"adapter-{i}", i, lora_files)

    def take() -> LoRALoadEvent | None:
        return _without_timings(manager.take_load_event())

    assert take() == LoRALoadEvent()
    assert take() is None

    manager.add_adapter(request(1))
    manager.add_adapter(request(2))
    assert take() == LoRALoadEvent(
        gpu_adapters=["adapter-1", "adapter-2"],
        cpu_adapters=["adapter-1", "adapter-2"],
        ranks={"adapter-1": 8, "adapter-2": 8},
    )

    # GPU slots are full, so adapter-1 drops to the CPU tier.
    manager.add_adapter(request(3))
    assert take() == LoRALoadEvent(
        gpu_adapters=["adapter-2", "adapter-3"],
        cpu_adapters=["adapter-1", "adapter-2", "adapter-3"],
        ranks={"adapter-1": 8, "adapter-2": 8, "adapter-3": 8},
    )

    manager.pin_adapter(1)
    event = take()
    assert event is not None
    assert "adapter-1" in event.gpu_adapters
    assert event.pinned_adapters == ["adapter-1"]

    # CPU capacity is 3, so the oldest unpinned adapter is evicted.
    manager.add_adapter(request(4))
    event = take()
    assert event is not None
    assert "adapter-4" in event.gpu_adapters
    assert len(event.cpu_adapters) == 3
    assert {"adapter-1", "adapter-4"} <= set(event.cpu_adapters)

    manager.remove_all_adapters()
    assert take() == LoRALoadEvent()


@pytest.mark.parametrize("device", DEVICES)
def test_model_runner_mixin_does_not_report_warmup_loras(
    dist_init, dummy_model, device, tmp_path
):
    """Dummy LoRAs activated by warmup and dummy runs are not reported."""
    runner, lora_files = _lora_runner(dummy_model, device, tmp_path)
    assert runner.take_lora_load_event() == LoRALoadEvent()

    with runner.maybe_setup_dummy_loras(runner.lora_config):
        runner._set_active_loras(
            (1, 2),
            (1, 2),
            {LoRARequest(f"warmup_{i}", i, "/not/a/real/path") for i in (1, 2)},
        )
    assert runner.take_lora_load_event() is None

    assert runner.add_lora(LoRARequest("adapter-7", 7, lora_files))
    event = runner.take_lora_load_event()
    assert event is not None
    assert [(t.adapter_name, t.transition) for t in event.load_times] == [
        ("adapter-7", "load"),
        ("adapter-7", "activate"),
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_model_runner_mixin_takes_lora_load_events(
    dist_init, dummy_model, device, tmp_path
):
    """Adapter RPCs and step-time activation each produce an event. Changes
    between two takes collapse into the latest snapshot with every timing."""
    runner, lora_files = _lora_runner(dummy_model, device, tmp_path)
    assert runner.take_lora_load_event() == LoRALoadEvent()

    def take() -> LoRALoadEvent | None:
        return _without_timings(runner.take_lora_load_event())

    assert runner.add_lora(LoRARequest("adapter-1", 1, lora_files))
    assert take() == LoRALoadEvent(
        gpu_adapters=["adapter-1"],
        cpu_adapters=["adapter-1"],
        ranks={"adapter-1": 8},
    )

    assert runner.add_lora(LoRARequest("adapter-1", 1, lora_files))
    assert take() is None

    assert runner.pin_lora(1)
    assert take() == LoRALoadEvent(
        gpu_adapters=["adapter-1"],
        cpu_adapters=["adapter-1"],
        pinned_adapters=["adapter-1"],
        ranks={"adapter-1": 8},
    )

    assert runner.remove_lora(1)
    assert take() == LoRALoadEvent()

    runner._set_active_loras((2,), (2,), {LoRARequest("adapter-2", 2, lora_files)})
    assert take() == LoRALoadEvent(
        gpu_adapters=["adapter-2"],
        cpu_adapters=["adapter-2"],
        ranks={"adapter-2": 8},
    )

    runner.maybe_remove_all_loras(runner.lora_config)
    assert take() == LoRALoadEvent()

    assert runner.add_lora(LoRARequest("adapter-3", 3, lora_files))
    assert runner.pin_lora(3)
    event = runner.take_lora_load_event()
    assert _without_timings(event) == LoRALoadEvent(
        gpu_adapters=["adapter-3"],
        cpu_adapters=["adapter-3"],
        pinned_adapters=["adapter-3"],
        ranks={"adapter-3": 8},
    )
    assert event is not None
    assert [(t.adapter_name, t.transition) for t in event.load_times] == [
        ("adapter-3", "load"),
        ("adapter-3", "activate"),
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager_load_timings_are_bounded(
    dist_init, dummy_model, device, tmp_path
):
    """Between drains the timing buffer keeps the newest
    MAX_PENDING_LOAD_TIMINGS transitions."""
    manager, lora_files = _lru_lora_manager(
        dummy_model, device, tmp_path, max_cpu_loras=2, max_loras=1
    )

    # Each add evicts the previous adapter from the single GPU slot and the
    # two-entry CPU cache, so it is timed as a load and an activation.
    num_adds = MAX_PENDING_LOAD_TIMINGS // 2 + 10
    for i in range(1, num_adds + 1):
        manager.add_adapter(LoRARequest(f"adapter-{i}", i, lora_files))

    timings = manager.drain_load_timings()
    assert len(timings) == MAX_PENDING_LOAD_TIMINGS
    assert (timings[-1].adapter_name, timings[-1].transition) == (
        f"adapter-{num_adds}",
        "activate",
    )
    assert manager.drain_load_timings() == []


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager_load_event_keeps_lru_order(
    dist_init, dummy_model, device, tmp_path
):
    """Taking a load event does not refresh LRU recency."""
    manager, lora_files = _lru_lora_manager(dummy_model, device, tmp_path)

    for i in (3, 1, 2):
        manager.add_adapter(LoRARequest(f"adapter-{i}", i, lora_files))
    registered = manager._adapter_manager._registered_adapters
    active = manager._adapter_manager._active_adapters
    registered_order = list(registered.order)
    active_order = list(active.order)
    assert registered_order == [3, 1, 2]

    event = manager.take_load_event()
    assert event is not None
    assert event.ranks == {"adapter-1": 8, "adapter-2": 8, "adapter-3": 8}

    assert list(registered.order) == registered_order
    assert list(active.order) == active_order

    # adapter-3 is still the least recently used, so it is evicted next.
    manager.add_adapter(LoRARequest("adapter-4", 4, lora_files))
    assert set(manager.list_adapters()) == {1, 2, 4}


@pytest.mark.parametrize("device", DEVICES)
def test_lru_cache_worker_adapter_manager_load_timings(
    dist_init, dummy_model, device, tmp_path
):
    """Every disk load and every CPU-to-GPU activation is timed once, a warm
    re-add is not, and draining empties the buffer."""
    manager, lora_files = _lru_lora_manager(dummy_model, device, tmp_path)

    def request(i: int) -> LoRARequest:
        return LoRARequest(f"adapter-{i}", i, lora_files)

    def transitions() -> list[tuple[str, str]]:
        timings = manager.drain_load_timings()
        assert all(t.seconds >= 0 for t in timings)
        return [(t.adapter_name, t.transition) for t in timings]

    assert transitions() == []

    manager.add_adapter(request(1))
    assert transitions() == [("adapter-1", "load"), ("adapter-1", "activate")]

    manager.add_adapter(request(1))
    assert transitions() == []

    manager.add_adapter(request(2))
    manager.add_adapter(request(3))  # evicts adapter-1 from its GPU slot
    assert transitions() == [
        ("adapter-2", "load"),
        ("adapter-2", "activate"),
        ("adapter-3", "load"),
        ("adapter-3", "activate"),
    ]

    # adapter-1 is still in the CPU cache: activation only.
    manager.add_adapter(request(1))
    assert transitions() == [("adapter-1", "activate")]

    manager.pin_adapter(2)
    assert transitions() == [("adapter-2", "activate")]

    manager.pin_adapter(1)
    assert transitions() == []
    assert manager.drain_load_timings() == []
