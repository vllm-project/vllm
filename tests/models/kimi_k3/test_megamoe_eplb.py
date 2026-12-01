# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 reports its MegaMoE layers to EPLB only with `--enable-eplb`.

The same holds for the MTP drafter (`KimiK3MTP`) under draft EPLB, which is
on whenever the target's is (`draft_enable_eplb` defaults to true).
"""

from types import SimpleNamespace

import pytest
from torch import nn

import vllm.models.kimi_k3.nvidia.model as kimi_model
import vllm.models.kimi_k3.nvidia.mtp as kimi_mtp_model
from vllm.model_executor.models.interfaces import is_mixture_of_experts
from vllm.models.kimi_k3.nvidia.model import (
    KimiLinearForCausalLM,
    KimiMoE,
    mega_moe_expert_counts,
)
from vllm.models.kimi_k3.nvidia.mtp import KimiK3MTP

NUM_EXPERTS = 896
EP_SIZE = 16


def parallel_config(num_redundant_experts, enable_eplb=True, elastic=False):
    return SimpleNamespace(
        enable_eplb=enable_eplb,
        enable_elastic_ep=elastic,
        eplb_config=SimpleNamespace(num_redundant_experts=num_redundant_experts),
    )


@pytest.mark.parametrize(
    ("ep_size", "num_redundant", "register", "expected"),
    [
        (16, 0, True, (0, 896, 56)),
        (16, 16, True, (16, 912, 57)),
        (24, 16, True, (16, 912, 38)),
        # A layer the model does not register (the MTP block's) gets no replicas.
        (16, 16, False, (0, 896, 56)),
        (16, None, True, (0, 896, 56)),
    ],
)
def test_mega_moe_expert_counts(ep_size, num_redundant, register, expected):
    config = parallel_config(num_redundant)
    assert mega_moe_expert_counts(NUM_EXPERTS, ep_size, config, register) == expected


def test_mega_moe_expert_counts_rejects_an_indivisible_layout():
    with pytest.raises(ValueError, match="must be divisible by EP size 24"):
        mega_moe_expert_counts(NUM_EXPERTS, 24, parallel_config(0), True)


class FakeMegaMoEExperts(nn.Module):
    pass


def make_moe(registers_with_eplb: bool, num_redundant_experts: int = 0) -> KimiMoE:
    """A KimiMoE carrying only the expert counts its constructor sets."""
    moe = KimiMoE.__new__(KimiMoE)
    nn.Module.__init__(moe)
    moe.use_mega_moe = True
    moe.registers_with_eplb = registers_with_eplb
    moe.experts = FakeMegaMoEExperts()
    (
        moe.n_redundant_experts,
        moe.n_physical_experts,
        moe.n_local_physical_experts,
    ) = mega_moe_expert_counts(
        NUM_EXPERTS,
        EP_SIZE,
        parallel_config(num_redundant_experts),
        registers_with_eplb,
    )
    moe.n_routed_experts = NUM_EXPERTS
    moe.n_logical_experts = NUM_EXPERTS
    moe.n_shared_experts = 1
    return moe


def make_model(mlps, enable_eplb, elastic=False) -> KimiLinearForCausalLM:
    model = KimiLinearForCausalLM.__new__(KimiLinearForCausalLM)
    nn.Module.__init__(model)
    # A pipeline-parallel placeholder layer has no `mlp`.
    layers = [SimpleNamespace(mlp=mlp) for mlp in mlps] + [SimpleNamespace()]
    model.model = SimpleNamespace(layers=layers)
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config(0, enable_eplb=enable_eplb, elastic=elastic)
    )
    model.set_moe_parameters(vllm_config)
    return model


def test_without_eplb_the_model_reports_no_moe_layers():
    model = make_model([nn.Identity(), make_moe(False), make_moe(False)], False)

    assert model.num_moe_layers == 0
    assert model.moe_layers == []
    assert model.num_logical_experts == 0
    assert model.num_physical_experts == 0
    assert not is_mixture_of_experts(model)


def test_with_eplb_the_model_registers_every_megamoe_layer():
    dense = nn.Identity()
    first = make_moe(True, num_redundant_experts=16)
    unregistered = make_moe(False, num_redundant_experts=16)
    last = make_moe(True, num_redundant_experts=16)
    model = make_model([dense, first, unregistered, last], True)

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
    assert unregistered.n_physical_experts == NUM_EXPERTS


def test_with_eplb_but_no_megamoe_layer_the_model_warns(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        kimi_model, "logger", SimpleNamespace(warning_once=warnings.append)
    )
    model = make_model([nn.Identity(), make_moe(False)], True)

    assert model.num_moe_layers == 0
    assert not is_mixture_of_experts(model)
    assert len(warnings) == 1 and "--enable-eplb has no effect" in warnings[0]


def test_elastic_ep_is_rejected():
    with pytest.raises(NotImplementedError, match="elastic EP"):
        make_model([make_moe(True)], True, elastic=True)


def test_the_physical_expert_count_cannot_change():
    model = make_model([make_moe(True)], True)
    num_local = NUM_EXPERTS // EP_SIZE

    with pytest.raises(NotImplementedError):
        model.update_physical_experts_metadata(num_local * (EP_SIZE + 1), num_local)


def make_mtp_drafter(mlps, enable_eplb, elastic=False) -> KimiK3MTP:
    draft = KimiK3MTP.__new__(KimiK3MTP)
    nn.Module.__init__(draft)
    # The spec layers are keyed by their absolute layer index.
    layers = {
        str(NUM_EXPERTS + idx): SimpleNamespace(mtp_block=SimpleNamespace(mlp=mlp))
        for idx, mlp in enumerate(mlps)
    }
    draft.model = SimpleNamespace(layers=layers)
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config(0, enable_eplb=enable_eplb, elastic=elastic)
    )
    draft.set_moe_parameters(vllm_config)
    return draft


def test_without_eplb_the_drafter_reports_no_moe_layers():
    draft = make_mtp_drafter([make_moe(False)], False)

    assert draft.num_moe_layers == 0
    assert draft.moe_layers == []
    assert not is_mixture_of_experts(draft)


def test_with_eplb_the_drafter_registers_its_mtp_block():
    target = make_model([make_moe(True, num_redundant_experts=16)], True)
    registered = make_moe(True, num_redundant_experts=16)
    draft = make_mtp_drafter([nn.Identity(), registered], True)

    assert is_mixture_of_experts(draft)
    assert draft.num_moe_layers == 1
    assert draft.moe_mlp_layers == [registered]
    assert draft.moe_layers == [registered.experts]
    assert draft.num_logical_experts == NUM_EXPERTS
    assert draft.num_routed_experts == NUM_EXPERTS
    assert draft.num_physical_experts == NUM_EXPERTS + 16
    assert draft.num_local_physical_experts == (NUM_EXPERTS + 16) // EP_SIZE
    assert draft.num_redundant_experts == 16
    assert draft.num_shared_experts == 1
    assert draft.num_expert_groups == target.num_expert_groups
    # The drafter's layout must match the target's so one EPLB state can
    # balance both models.
    assert draft.num_redundant_experts == target.num_redundant_experts
    assert draft.num_physical_experts == target.num_physical_experts
    assert draft.num_local_physical_experts == target.num_local_physical_experts


def test_with_eplb_but_no_megamoe_layer_the_drafter_warns(monkeypatch):
    warnings: list[str] = []
    monkeypatch.setattr(
        kimi_mtp_model, "logger", SimpleNamespace(warning_once=warnings.append)
    )
    draft = make_mtp_drafter([make_moe(False)], True)

    assert draft.num_moe_layers == 0
    assert not is_mixture_of_experts(draft)
    assert len(warnings) == 1 and "no effect on the Kimi K3 MTP drafter" in warnings[0]


def test_the_drafter_elastic_ep_is_rejected():
    with pytest.raises(NotImplementedError, match="elastic EP"):
        make_mtp_drafter([make_moe(True)], True, elastic=True)


def test_the_drafter_physical_expert_count_cannot_change():
    draft = make_mtp_drafter([make_moe(True)], True)
    num_local = NUM_EXPERTS // EP_SIZE

    with pytest.raises(NotImplementedError):
        draft.update_physical_experts_metadata(num_local * (EP_SIZE + 1), num_local)
