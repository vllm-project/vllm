# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 reports its MegaMoE layers to EPLB only with `--enable-eplb`."""

from types import SimpleNamespace

from torch import nn

from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM, KimiMoE

NUM_EXPERTS = 896
EP_SIZE = 16


class FakeMegaMoEExperts(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.num_map_updates = 0

    def update_expert_map(self) -> None:
        self.num_map_updates += 1


def make_moe(use_mega_moe: bool, num_redundant_experts: int = 0) -> KimiMoE:
    """A KimiMoE carrying only the expert counts its constructor sets."""
    moe = KimiMoE.__new__(KimiMoE)
    nn.Module.__init__(moe)
    moe.use_mega_moe = use_mega_moe
    moe.experts = FakeMegaMoEExperts()
    num_physical_experts = NUM_EXPERTS + num_redundant_experts
    moe.n_routed_experts = NUM_EXPERTS
    moe.n_logical_experts = NUM_EXPERTS
    moe.n_shared_experts = 1
    moe.n_redundant_experts = num_redundant_experts
    moe.n_physical_experts = num_physical_experts
    moe.n_local_physical_experts = num_physical_experts // EP_SIZE
    return moe


def make_model(mlps: list[nn.Module], enable_eplb: bool) -> KimiLinearForCausalLM:
    model = KimiLinearForCausalLM.__new__(KimiLinearForCausalLM)
    nn.Module.__init__(model)
    # A pipeline-parallel placeholder layer has no `mlp`.
    layers = [SimpleNamespace(mlp=mlp) for mlp in mlps] + [SimpleNamespace()]
    model.model = SimpleNamespace(layers=layers)
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb)
    )
    model.set_moe_parameters(vllm_config)
    return model


def test_without_eplb_the_model_reports_no_moe_layers():
    model = make_model([nn.Identity(), make_moe(True), make_moe(True)], False)

    assert model.num_moe_layers == 0
    assert model.moe_layers == []
    assert model.num_logical_experts == 0
    assert model.num_physical_experts == 0
    assert not is_mixture_of_experts(model)


def test_with_eplb_the_model_registers_every_megamoe_layer():
    dense = nn.Identity()
    first = make_moe(True, num_redundant_experts=16)
    not_mega = make_moe(False, num_redundant_experts=16)
    last = make_moe(True, num_redundant_experts=16)
    model = make_model([dense, first, not_mega, last], True)

    assert is_mixture_of_experts(model)
    assert model.num_moe_layers == 2
    assert model.moe_layers == [first.experts, last.experts]
    assert model.moe_mlp_layers == [first, last]
    assert model.num_expert_groups == 1
    assert model.num_logical_experts == NUM_EXPERTS
    assert model.num_routed_experts == NUM_EXPERTS
    assert model.num_physical_experts == NUM_EXPERTS + 16
    assert model.num_local_physical_experts == (NUM_EXPERTS + 16) // EP_SIZE
    assert model.num_redundant_experts == 16
    assert model.num_shared_experts == 1


def test_with_eplb_but_no_megamoe_layer_the_model_reports_none():
    model = make_model([nn.Identity(), make_moe(False)], True)

    assert model.num_moe_layers == 0
    assert not is_mixture_of_experts(model)


def test_update_physical_experts_metadata_updates_every_layer():
    first = make_moe(True)
    last = make_moe(True)
    model = make_model([first, last], True)
    num_local = NUM_EXPERTS // EP_SIZE
    # One more EP rank with the same local expert count: 56 redundant experts.
    num_physical = num_local * (EP_SIZE + 1)

    model.update_physical_experts_metadata(num_physical, num_local)

    assert model.num_physical_experts == num_physical
    assert model.num_redundant_experts == num_physical - NUM_EXPERTS
    for moe in (first, last):
        assert moe.n_physical_experts == num_physical
        assert moe.n_local_physical_experts == num_local
        assert moe.n_redundant_experts == num_physical - NUM_EXPERTS
        assert moe.experts.num_map_updates == 1
