# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""When `--cpu-offload-per-expert` puts routed expert slots in tiers: only with
the flag, a budget, UVA and a platform that implements the tiers, and only
with EPLB, which places the experts."""

import pytest

import vllm.config.parallel as parallel_config_module
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig
from vllm.config.parallel import EPLBConfig
from vllm.model_executor.layers.fused_moe import expert_slot_tiers as est
from vllm.platforms.interface import Platform, PlatformEnum


def _config(gb=1.0, per_expert=True, **kwargs) -> OffloadConfig:
    uva = UVAOffloadConfig(cpu_offload_gb=gb, cpu_offload_per_expert=per_expert)
    return OffloadConfig(uva=uva, **kwargs)


class _TierPlatform(Platform):
    """A platform with EPLB and expert slot tiers; `tiers` is what it returns
    for every layer."""

    _enum = PlatformEnum.OOT
    tiers: object = None

    @classmethod
    def supports_eplb(cls) -> bool:
        return True

    @classmethod
    def supports_expert_slot_tiers(cls) -> bool:
        return True

    @classmethod
    def get_expert_slot_tiers(cls, *args, **kwargs):
        return cls.tiers


class _NoTierPlatform(_TierPlatform):
    @classmethod
    def supports_expert_slot_tiers(cls) -> bool:
        return False


@pytest.fixture
def tiered(monkeypatch):
    monkeypatch.setattr(est, "current_platform", _TierPlatform())
    monkeypatch.setattr(parallel_config_module, "current_platform", _TierPlatform())
    monkeypatch.setattr(
        "vllm.utils.platform_utils.is_uva_available", lambda: True, raising=True
    )
    monkeypatch.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", raising=False)
    return monkeypatch


def _vllm_config(offload: OffloadConfig, eplb: bool, **parallel) -> VllmConfig:
    parallel_config = ParallelConfig(
        enable_eplb=eplb,
        enable_expert_parallel=eplb,
        eplb_config=EPLBConfig(communicator="torch_gloo", use_async=False),
        **parallel,
    )
    return VllmConfig(parallel_config=parallel_config, offload_config=offload)


def test_selected_only_with_the_flag_a_budget_and_a_platform(tiered):
    assert est.selects_expert_tiers(_config())
    assert not est.selects_expert_tiers(_config(gb=0))
    assert not est.selects_expert_tiers(_config(per_expert=False))
    assert not est.selects_expert_tiers(
        _config(prefetch=PrefetchOffloadConfig(offload_group_size=4))
    )
    tiered.setattr(est, "current_platform", _NoTierPlatform())
    assert not est.selects_expert_tiers(_config())


def test_refused_when_uva_is_disabled_or_unavailable(tiered):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    tiered.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    with pytest.raises(ValueError, match="VLLM_WEIGHT_OFFLOADING_DISABLE_UVA"):
        create_offloader(_config())
    # Without the flag the regular offloader takes it, with its copy fallback.
    offloader = create_offloader(_config(per_expert=False))
    assert isinstance(offloader, UVAOffloader) and not offloader.uva_offloading
    tiered.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA")
    tiered.setattr("vllm.utils.platform_utils.is_uva_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        est.selects_expert_tiers(_config())


def test_the_offloader_leaves_the_budget_to_the_slots(tiered):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    offloader = create_offloader(_config(gb=8))
    assert isinstance(offloader, UVAOffloader)
    assert offloader.cpu_offload_max_bytes == 0


def test_needs_eplb_before_any_weight_loads(tiered):
    with pytest.raises(ValueError, match="--enable-eplb"):
        _vllm_config(_config(), eplb=False)


def test_refuses_elastic_ep(tiered):
    # Elastic EP reshards experts by data_ptr(); tiered slots have none.
    with pytest.raises(ValueError, match="elastic EP"):
        _vllm_config(_config(), eplb=True, enable_elastic_ep=True)


def test_one_ep_rank_needs_tiers(tiered):
    _vllm_config(_config(), eplb=True)  # one rank, tiers: allowed
    with pytest.raises(ValueError, match="EPLB requires"):
        _vllm_config(_config(per_expert=False), eplb=True)
    # The flag on a platform without tiers falls back to module order, and
    # EPLB on one rank would have nothing to do.
    tiered.setattr(est, "current_platform", _NoTierPlatform())
    with pytest.raises(ValueError, match="EPLB requires"):
        _vllm_config(_config(), eplb=True)


def test_the_platform_decides_per_layer(tiered):
    tiers = object()
    tiered.setattr(_TierPlatform, "tiers", tiers)
    with set_current_vllm_config(_vllm_config(_config(), eplb=True)):
        assert est.maybe_expert_slot_tiers("layer", None, None, None, {}) is tiers
    with set_current_vllm_config(_vllm_config(_config(per_expert=False), eplb=False)):
        assert est.maybe_expert_slot_tiers("layer", None, None, None, {}) is None
