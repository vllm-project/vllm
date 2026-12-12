# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 wiring of the SM107 MegaMoE extensions of `flashinfer_moe_ep_cutedsl`
(alias `kimi_k3_mega_moe`), CPU only:

- the backend selects the native SM107 experts only on an SM107 device; elsewhere,
  and for every other backend, the stock paths are unchanged;
- sequence parallelism and the shared-expert contract follow the native MegaMoE
  paths; EP sizes that do not divide the expert count get redundant slots;
- the DeepGEMM warmup skips the SM107 experts;
- DWDP (`ParallelConfig.dwdp`) runs only on this path, and the die topology is
  registered for it;
- the former environment switches of the backend (K31_P2_PF_BUCKETS,
  VLLM_K31_EP_DIE_DECODE, VLLM_K31_EP_FUSED_DECODE, K31_COMPACT_SCALES_AUTO_PREFILL,
  K31_EP_SKIP_EXPERT_SCALES, VLLM_K31_DIE_PROBE_FAIL_GPUS) are read nowhere, and
  the backend package reads no environment variable beyond stock vLLM settings.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.specialized_backend.env_lint import (
    REPO_ROOT,
    env_switches,
    scan_env_reads,
)
from vllm.config.kernel import FLASHINFER_MOE_EP_CUTEDSL, normalize_moe_backend
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
    experts as X,
)
from vllm.models.kimi_k3.nvidia import model as kimi_model

pytestmark = pytest.mark.cpu_test

PKG = (
    REPO_ROOT
    / "vllm"
    / "model_executor"
    / "layers"
    / "fused_moe"
    / "flashinfer_moe_ep_sm107"
)
FORMER_SWITCHES = (
    "K31_P2_PF_BUCKETS",
    "VLLM_K31_EP_DIE_DECODE",
    "VLLM_K31_EP_FUSED_DECODE",
    "K31_COMPACT_SCALES_AUTO_PREFILL",
    "K31_EP_SKIP_EXPERT_SCALES",
    "VLLM_K31_DIE_PROBE_FAIL_GPUS",
)


def _cfg(backend, dp=1, a2a="allgather_reducescatter"):
    return SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend=backend),
        parallel_config=SimpleNamespace(
            all2all_backend=a2a, enable_eplb=False, data_parallel_size=dp
        ),
    )


@pytest.mark.parametrize("sm107", [True, False])
@pytest.mark.parametrize(
    "backend",
    [
        FLASHINFER_MOE_EP_CUTEDSL,
        normalize_moe_backend("kimi_k3_mega_moe"),
        "deep_gemm_mega_moe",
        "auto",
    ],
)
def test_backend_selects_sm107_experts_on_sm107_only(monkeypatch, backend, sm107):
    monkeypatch.setattr(X, "is_sm107_device", lambda: sm107)
    cfg = _cfg(backend)
    uses = kimi_model.uses_sm107_mega_moe(cfg)
    assert uses == (backend == FLASHINFER_MOE_EP_CUTEDSL and sm107)
    native = kimi_model.kimi_native_mega_moe(cfg)
    assert native == (uses or backend == "deep_gemm_mega_moe")
    # MegaMoE calls the shared expert directly (the sequence-parallel contract)
    assert kimi_model.can_shard_sequence_parallel_shared_expert(cfg) == native


@pytest.mark.parametrize("dwdp", ["dense", "expert"])
def test_dwdp_needs_the_sm107_path(monkeypatch, dwdp):
    monkeypatch.setattr(X, "is_sm107_device", lambda: False)
    cfg = _cfg(FLASHINFER_MOE_EP_CUTEDSL)
    cfg.parallel_config.dwdp = dwdp
    with pytest.raises(NotImplementedError, match="SM107 MegaMoE only"):
        kimi_model.configure_sm107_mega_moe(cfg)
    cfg.parallel_config.dwdp = "off"
    assert kimi_model.configure_sm107_mega_moe(cfg) is False


def test_sm107_path_registers_the_die_topology(monkeypatch):
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107 import (
        die_local,
        dwdp,
    )

    monkeypatch.setattr(X, "is_sm107_device", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    registered = []
    monkeypatch.setattr(die_local, "register_die_topology", registered.append)
    monkeypatch.setattr(dwdp, "LOCAL", False)
    cfg = _cfg(FLASHINFER_MOE_EP_CUTEDSL)
    cfg.parallel_config.dwdp = "dense"
    assert kimi_model.configure_sm107_mega_moe(cfg) is True
    assert dwdp.dense_enabled() and not registered  # no CUDA: no die probes
    dwdp.configure(SimpleNamespace())


@pytest.mark.parametrize(("ep", "physical"), [(16, 896), (12, 900), (8, 896)])
def test_redundant_slots_pad_the_expert_count(monkeypatch, ep, physical):
    monkeypatch.setattr(X, "is_sm107_device", lambda: True)
    cfg = _cfg(FLASHINFER_MOE_EP_CUTEDSL)
    assert kimi_model._sm107_physical_experts(cfg, 896, ep) == physical
    assert kimi_model._sm107_physical_experts(_cfg("deep_gemm_mega_moe"), 896, 12) == (
        896
    )


def test_eplb_redundant_slots_come_from_the_eplb_config(monkeypatch):
    monkeypatch.setattr(X, "is_sm107_device", lambda: True)
    cfg = _cfg(FLASHINFER_MOE_EP_CUTEDSL)
    cfg.parallel_config.enable_eplb = True
    cfg.parallel_config.eplb_config = SimpleNamespace(num_redundant_experts=32)
    assert kimi_model._sm107_physical_experts(cfg, 896, 16) == 928


def test_eplb_packs_per_rank_from_die_streams():
    """Two die packs only when every SM107 MegaMoE layer streams its local experts by
    die (EPLB then agrees the MIN over the EP group)."""
    packs = kimi_model.KimiLinearForCausalLM.eplb_packs_per_rank.fget
    on, off = SimpleNamespace(die_streams=True), SimpleNamespace(die_streams=False)
    assert packs(SimpleNamespace(moe_layers=[on, on])) == 2
    assert packs(SimpleNamespace(moe_layers=[on, off])) == 1
    assert packs(SimpleNamespace(moe_layers=[])) == 1
    assert packs(SimpleNamespace()) == 1  # other backends: no MoE metadata


def test_moe_metadata_over_sm107_experts(monkeypatch):
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.experts import (
        Sm107MegaMoEExperts,
    )

    layer = Sm107MegaMoEExperts.__new__(Sm107MegaMoEExperts)
    torch.nn.Module.__init__(layer)
    layer.num_logical_experts, layer.num_experts = 896, 928
    layer.num_local_experts, layer.num_redundant_experts = 58, 32
    inner = torch.nn.Module()
    inner.block = torch.nn.ModuleList([torch.nn.Linear(1, 1), layer])
    model = SimpleNamespace(
        model=inner,
        config=SimpleNamespace(num_expert_group=1, num_shared_experts=1),
    )
    kimi_model.KimiLinearForCausalLM._init_moe_metadata(model)
    assert model.moe_layers == [layer] and model.num_moe_layers == 1
    assert (model.num_logical_experts, model.num_physical_experts) == (896, 928)
    assert model.num_local_physical_experts == 58
    assert model.num_redundant_experts == 32 and model.expert_weights == []


def _shard_cfg(backend=FLASHINFER_MOE_EP_CUTEDSL, tp=8, dp=1, pp=1, dcp=1, ep=True):
    cfg = _cfg(backend, dp=dp)
    cfg.parallel_config.tensor_parallel_size = tp
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.parallel_config.decode_context_parallel_size = dcp
    cfg.parallel_config.enable_expert_parallel = ep
    return cfg


@pytest.mark.parametrize("prefill_worker", [True, False])
def test_moe_token_shard_policy(monkeypatch, prefill_worker):
    """The routed MoE token shard: SM107 MegaMoE P/D prefill workers at TP > 1, DP 1,
    PP 1 and DCP below 8; everything else (DeepGEMM MegaMoE included) unchanged."""
    monkeypatch.setattr(X, "is_sm107_device", lambda: True)
    monkeypatch.setattr(X, "pd_prefill_worker", lambda cfg: prefill_worker)
    shard = kimi_model.use_moe_token_shard
    assert shard(_shard_cfg()) is prefill_worker
    assert shard(_shard_cfg(dcp=4)) is prefill_worker
    assert shard(_shard_cfg(dcp=8)) is False
    assert shard(_shard_cfg(tp=1)) is False
    assert shard(_shard_cfg(dp=4)) is False
    assert shard(_shard_cfg(pp=2)) is False
    assert shard(_shard_cfg(ep=False)) is False
    assert shard(_shard_cfg("deep_gemm_mega_moe")) is False
    monkeypatch.setattr(X, "is_sm107_device", lambda: False)
    assert shard(_shard_cfg()) is False


def test_shared_gate_up_destripes_after_the_sp_decode_stripes_it():
    """The SP decode's fused shared expert stripes the stock shared gate_up weight in
    place (`sp_mlp.stripe_shared_gate_up` sets `KimiMLP.gate_up_striped`); the stock
    forwards then de-stripe its GEMM output back to `[gate | up]`. Unstriped (the
    default everywhere else) the output is untouched."""
    from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep_sm107.weights import (  # noqa: E501
        GATE_UP_INTERLEAVE as S,
    )

    rows, inter = 3, 4 * S
    gate, up = torch.randn(rows, inter), torch.randn(rows, inter)
    striped = torch.stack(
        (gate.unflatten(-1, (inter // S, S)), up.unflatten(-1, (inter // S, S))),
        dim=-2,
    ).flatten(-3)
    mlp = kimi_model.KimiMLP.__new__(kimi_model.KimiMLP)
    torch.nn.Module.__init__(mlp)
    assert kimi_model.KimiMLP.gate_up_striped is False
    mlp.gate_up_proj = lambda x: (striped, None)
    assert torch.equal(mlp._gate_up(None), striped)
    mlp.gate_up_striped = True
    assert torch.equal(mlp._gate_up(None), torch.cat((gate, up), dim=-1))


def test_mxfp4_mapping_is_unchanged_for_deep_gemm():
    mapping = kimi_model.make_kimi_k3_mega_moe_expert_params_mapping(2)
    assert ("experts.w13_weight", "experts.1.w3.weight_packed", 1, "w3") in mapping
    assert ("experts.w2_weight_scale", "experts.0.w2.weight_scale", 0, "w2") in mapping
    assert len(mapping) == 2 * 3 * 2


def test_deep_gemm_warmup_skips_sm107_experts(monkeypatch):
    from vllm.model_executor.warmup import deep_gemm_warmup as warmup

    monkeypatch.setattr(X, "check_sm107_megamoe_supported", lambda: None)
    block = kimi_model.KimiMoE.__new__(kimi_model.KimiMoE)
    torch.nn.Module.__init__(block)
    block.use_mega_moe = True
    block.experts = X.Sm107MegaMoEExperts.__new__(X.Sm107MegaMoEExperts)
    assert not warmup._mega_moe_may_use_deep_gemm(block)
    block.experts = torch.nn.Identity()
    assert warmup._mega_moe_may_use_deep_gemm(block)
    block.use_mega_moe = False
    assert not warmup._mega_moe_may_use_deep_gemm(block)


def test_backend_package_reads_no_switches():
    switches, scanned = env_switches(PKG)
    assert scanned >= 10, f"only {scanned} sources under {PKG}"
    assert not switches, switches


def test_former_switches_read_nowhere():
    reads, scanned = scan_env_reads(REPO_ROOT / "vllm")
    assert scanned > 1000
    left = {k: sorted(v) for k, v in reads.items() if k in FORMER_SWITCHES}
    assert not left, left
