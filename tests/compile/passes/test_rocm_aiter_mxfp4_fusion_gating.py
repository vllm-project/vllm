# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gating and registration of the ROCm AITER MXFP4 activation-quant fusion pass.

Covers the gate inline in PostGradPassManager.configure and the compile ranges the pass
is limited to; the pass itself is in test_rocm_aiter_act_mul_mxfp4_fusion.py.
"""

import importlib
import itertools
from typing import Any

import pytest
import torch

from vllm.compilation.passes import pass_manager as pass_manager_module
from vllm.compilation.passes.inductor_pass import pass_context
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    PassConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.config.utils import Range
from vllm.platforms import current_platform


@pytest.fixture
def gfx950(monkeypatch, rocm_aiter_fusion):
    """Sets the CDNA version the fusion gate sees; returns the setter, 4 for gfx950."""
    rocm_platform = importlib.import_module("vllm.platforms.rocm")

    def set_cdna(cdna_version: int) -> None:
        monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: cdna_version)

    set_cdna(4)
    return set_cdna


@pytest.fixture
def bound_on_gfx950(monkeypatch):
    """Binds on_gfx950 in the pass manager module to a plain False.

    The name is bound at import only when AITER was on then, so a test that turns AITER
    on later reaches configure() without it; False keeps the Muse sandwich-norm branch
    off, which no test in this file covers.
    """
    monkeypatch.setattr(pass_manager_module, "on_gfx950", lambda: False, raising=False)


@pytest.fixture
def aiter_on(monkeypatch, bound_on_gfx950):
    """Sets what rocm_aiter_ops.is_enabled() answers; returns the setter."""
    from vllm._aiter_ops import rocm_aiter_ops

    def set_enabled(enabled: bool) -> None:
        monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: enabled)

    set_enabled(True)
    return set_enabled


# --- when a pass is registered ------------------------------------------------


@pytest.mark.parametrize(
    ("aiter", "fuse", "cdna_version", "registered"),
    [
        (True, True, 4, True),  # the only combination that registers the pass
        (True, True, 3, False),  # gfx942 has no asm MXFP4 GEMM to rewrite
        (True, False, 4, False),  # the pass config switch is off
        (False, True, 4, False),  # AITER off, no AITER kernels to fuse into
        (True, True, 0, False),  # a part with no CDNA version
    ],
)
def test_pass_needs_aiter_pass_config_and_gfx950(
    configure_manager, gfx950, aiter, fuse, cdna_version, registered
):
    # Input: aiter and fuse_act_quant on or off, CDNA version 4, 3 or 0, no model.
    # Expected: the pass is registered only when all three hold.
    # Why: the asm MXFP4 GEMM exists only on gfx950.
    gfx950(cdna_version)
    passes = configure_manager(aiter=aiter, fuse_act_quant=fuse)

    assert bool(_act_mxfp4_passes(passes)) is registered


# Every fusion switch of PassConfig that PostGradPassManager.configure reads.
FUSION_SWITCHES = [
    "fuse_act_quant",
    "fuse_norm_quant",
    "fuse_attn_quant",
    "eliminate_noops",
    "fuse_allreduce_rms",
    "enable_qk_norm_rope_fusion",
    "fuse_rope_kvcache_cat_mla",
    "fuse_act_padding",
    "fuse_mla_dual_rms_norm",
    "fuse_rope_kvcache",
    "fuse_qk_norm_rope_kvcache",
]


def _pass_config_with_only(**switches: bool) -> PassConfig:
    """A PassConfig with every fusion switch off except the ones given."""
    return PassConfig(**{**dict.fromkeys(FUSION_SWITCHES, False), **switches})


class _StandInPass:
    """A pass the manager registers in place of the real one, which needs ROCm."""

    def __init__(self, config) -> None:
        self.config = config


class _ActMulMxfp4Pass(_StandInPass):
    """Stands in for the act MXFP4 pass; the tests only count its registration."""


class _UuidStandInPass(_StandInPass):
    """A stand-in that answers uuid() with a constant."""

    def uuid(self) -> str:
        return "stand-in"


def _act_mxfp4_passes(passes: list) -> list[_ActMulMxfp4Pass]:
    """The act MXFP4 stand-ins among the passes a manager registered."""
    return [p for p in passes if isinstance(p, _ActMulMxfp4Pass)]


def _bind_fusion_passes(monkeypatch, *, act_mxfp4: type = _ActMulMxfp4Pass) -> None:
    """Points the fusion pass names configure() uses at stand-ins.

    `act_mxfp4` is the class the act MXFP4 name points at.
    """
    for name, stand_in in (
        ("RocmAiterActMulMxfp4GemmFusionPass", act_mxfp4),
        ("ActivationQuantFusionPass", _UuidStandInPass),
        ("RocmAiterSiluMulFp8GroupQuantFusionPass", _UuidStandInPass),
    ):
        monkeypatch.setattr(pass_manager_module, name, stand_in, raising=False)


@pytest.fixture
def configure_manager(monkeypatch, gfx950, bound_on_gfx950, rocm_aiter_fusion):
    """Returns configure(*, aiter, rdna, **switches) -> the registered passes.

    `aiter` and `rdna` patch is_enabled() and is_rdna_aiter_enabled(); no model config.
    """
    from vllm._aiter_ops import rocm_aiter_ops

    _bind_fusion_passes(monkeypatch)

    def configure(*, aiter: bool = True, rdna: bool = False, **switches: bool):
        monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: aiter)
        monkeypatch.setattr(rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: rdna)
        config = VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.VLLM_COMPILE,
                pass_config=_pass_config_with_only(**switches),
            )
        )
        manager = pass_manager_module.PostGradPassManager()
        with set_current_vllm_config(config):
            manager.configure(config)
        return manager.passes

    return configure


def test_act_mxfp4_pass_is_not_registered_on_rdna_aiter(configure_manager):
    # Input: fuse_act_quant on, gfx950, AITER reporting RDNA only. Expected: the pass
    # is registered only under is_enabled(), since gfx12 has no asm MXFP4 GEMM path.
    def act_passes(**platform):
        return _act_mxfp4_passes(configure_manager(fuse_act_quant=True, **platform))

    assert len(act_passes(aiter=True)) == 1
    assert act_passes(aiter=False, rdna=True) == []


# --- the compile ranges the pass is limited to ---------------------------------


def _vllm_config(
    monkeypatch,
    max_num_batched_tokens: int,
    *,
    mxfp4: bool | None = True,
    user_endpoints: list[int] | None = None,
    **switches: bool,
) -> VllmConfig:
    """A VllmConfig with the given batch limit, model and fusion switches.

    `mxfp4` is what is_mxfp4_quantized() answers, None gives a config with no model.
    """
    monkeypatch.setattr(
        ModelConfig, "is_mxfp4_quantized", lambda self: mxfp4, raising=False
    )
    # VllmConfig rejects model_config=None, so no model is the omitted argument.
    kwargs: dict[str, Any] = {}
    if mxfp4 is not None:
        kwargs["model_config"] = ModelConfig(dtype=torch.bfloat16)
    return VllmConfig(
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=min(max_num_batched_tokens, 128),
        ),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=_pass_config_with_only(**switches),
            compile_ranges_endpoints=user_endpoints,
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("aiter", "fuse", "cdna4", "mxfp4", "model_config_none"),
    list(itertools.product([False, True], repeat=5)),
)
def test_compile_ranges_split_with_the_pass_registration_and_an_mxfp4_model(
    gfx950,
    configure_manager,
    monkeypatch,
    aiter,
    fuse,
    cdna4,
    mxfp4,
    model_config_none,
):
    from vllm._aiter_ops import MXFP4_PRESHUFFLE_MAX_M, rocm_aiter_ops

    # Input: all 32 flag combinations, batch limit 8192. Expected: a split at
    # MXFP4_PRESHUFFLE_MAX_M exactly when the pass is registered and the model is MXFP4.
    # Why: keeps pass_manager.py and config/vllm.py in lock-step.
    gfx950(4 if cdna4 else 3)
    registered = bool(
        _act_mxfp4_passes(configure_manager(aiter=aiter, fuse_act_quant=fuse))
    )

    # The split half sets its own AITER answer.
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: aiter)
    config = _vllm_config(
        monkeypatch,
        8192,
        mxfp4=(None if model_config_none else mxfp4),
        fuse_act_quant=fuse,
    )
    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is not None, "_set_compile_ranges always sets the endpoints"
    expected_split = registered and mxfp4 and not model_config_none
    assert (MXFP4_PRESHUFFLE_MAX_M in endpoints) is expected_split


@pytest.mark.parametrize(
    ("max_num_batched_tokens", "expected"),
    [(8192, [64, 8192]), (65, [64, 65]), (64, [64]), (32, [32])],
)
def test_compile_ranges_split_only_when_the_batch_limit_is_above_the_preshuffle_limit(
    gfx950, aiter_on, monkeypatch, max_num_batched_tokens, expected
):
    # Input: an MXFP4 model, gfx950, AITER on, batch limit 8192, 65, 64 or 32 tokens.
    # Expected: the limit is the last endpoint, 64 first only when the limit is above.
    # Why: at 64 or less, an extra 64 would duplicate the limit or add a dead range.
    config = _vllm_config(monkeypatch, max_num_batched_tokens, fuse_act_quant=True)

    assert config.compilation_config.compile_ranges_endpoints == expected


def test_no_split_for_a_model_that_is_not_mxfp4_with_everything_else_on(
    gfx950, aiter_on, monkeypatch
):
    # Input: AITER on, gfx950, fuse_act_quant, limit 8192, a non-MXFP4 model.
    # Expected: only the batch limit; the split costs a compile only MXFP4 pays for.
    config = _vllm_config(monkeypatch, 8192, mxfp4=False, fuse_act_quant=True)

    assert config.compilation_config.compile_ranges_endpoints == [8192]


def test_no_split_without_a_model_config(gfx950, aiter_on, monkeypatch):
    # Input: AITER on, gfx950, fuse_act_quant, limit 8192, no model config at all.
    # Expected: only the batch limit, nothing is known about the model's quantization.
    config = _vllm_config(monkeypatch, 8192, mxfp4=None, fuse_act_quant=True)

    assert config.compilation_config.compile_ranges_endpoints == [8192]


def test_user_endpoint_at_the_preshuffle_limit_does_not_duplicate_the_split(
    gfx950, aiter_on, monkeypatch
):
    # Input: the pass on for an MXFP4 model, limit 8192, user endpoints [64]. Expected:
    # the ranges (1, 64) and (65, 8192), a repeated endpoint counts once.
    config = _vllm_config(monkeypatch, 8192, user_endpoints=[64], fuse_act_quant=True)

    assert config.compilation_config.get_compile_ranges() == [
        Range(1, 64),
        Range(65, 8192),
    ]


def test_act_mxfp4_pass_applies_only_to_ranges_above_the_preshuffle_limit(
    rocm_aiter_fusion, monkeypatch
):
    # Input: ranges ending at, starting at or just above the 64-token limit. Expected:
    # the fusion only above 64 tokens; at or below, the GEMM splits the activation out.
    config = _vllm_config(monkeypatch, 8192, fuse_act_quant=True)
    with set_current_vllm_config(config):
        fusion_pass = rocm_aiter_fusion.RocmAiterActMulMxfp4GemmFusionPass(config)

    assert not fusion_pass.is_applicable_for_range(Range(1, 64))
    assert not fusion_pass.is_applicable_for_range(Range(64, 64))
    assert fusion_pass.is_applicable_for_range(Range(65, 65))
    assert fusion_pass.is_applicable_for_range(Range(65, 8192))


def test_pass_manager_runs_the_act_pass_only_for_ranges_above_the_limit(
    gfx950, aiter_on, rocm_aiter_fusion, monkeypatch
):
    # Input: the real pass in a real pass manager, MXFP4 model, limit 8192, run for
    # (1, 64) and then (65, 8192). Expected: the body runs only for (65, 8192).
    # Why: the manager must apply the range rule too, or 64-token batches get rewritten.
    config = _vllm_config(monkeypatch, 8192, mxfp4=True, fuse_act_quant=True)
    calls = []
    monkeypatch.setattr(
        rocm_aiter_fusion.RocmAiterActMulMxfp4GemmFusionPass,
        "__call__",
        lambda self, graph: calls.append(graph),
    )
    with set_current_vllm_config(config):
        fusion_pass = rocm_aiter_fusion.RocmAiterActMulMxfp4GemmFusionPass(config)
    # Later passes need a compiled graph, so the manager's other steps are stubbed.
    manager = pass_manager_module.PostGradPassManager()
    manager.passes = [fusion_pass]
    manager.post_cleanup = lambda graph: None
    manager.ir_lowering = lambda graph: None
    manager.clone_elimination = lambda graph: None
    manager.fix_functionalization = lambda graph: None
    # Only configure() binds this, which the manager's __call__ reads; None skips noop.
    manager.post_lowering_noop_elimination = None
    graph = torch.fx.Graph()

    with pass_context(Range(1, 64)):
        manager(graph)
    assert calls == []

    with pass_context(Range(65, 8192)):
        manager(graph)
    assert len(calls) == 1


@pytest.mark.skipif(
    current_platform.is_rocm(),
    reason="checks the real AITER state of a non-ROCm host; ROCm can have AITER on",
)
def test_real_aiter_state_on_a_plain_host_gives_no_split_and_no_pass(monkeypatch):
    # Input: fuse_act_quant, an MXFP4 model, limit 8192 and the real is_enabled(), off
    # on CPU and CUDA hosts. Expected: no 64 endpoint and no act MXFP4 pass.
    _bind_fusion_passes(monkeypatch)
    config = _vllm_config(monkeypatch, 8192, mxfp4=True, fuse_act_quant=True)
    assert config.compilation_config.compile_ranges_endpoints == [8192]

    manager = pass_manager_module.PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)
    names = [type(pass_).__name__ for pass_ in manager.passes]
    assert "RocmAiterActMulMxfp4GemmFusionPass" not in names


def test_aiter_forced_off_gives_no_split_and_no_pass_without_a_gfx950_patch(
    monkeypatch,
):
    # Input: AITER off, an MXFP4 model, limit 8192.
    # Expected: no 64 endpoint, and no act MXFP4 pass among the registered passes.
    # Why: on a ROCm host vllm.platforms.rocm is already loaded before any test runs,
    # and building a VllmConfig asks the CDNA version even with AITER off and the
    # AITER package installed, so the module's presence cannot be the check; the
    # registered passes are.
    from vllm._aiter_ops import MXFP4_PRESHUFFLE_MAX_M, rocm_aiter_ops

    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: False)
    # configure() asks the RDNA answer as well.
    monkeypatch.setattr(rocm_aiter_ops, "is_rdna_aiter_enabled", lambda: False)
    _bind_fusion_passes(monkeypatch)
    config = _vllm_config(monkeypatch, 8192, mxfp4=True, fuse_act_quant=True)
    manager = pass_manager_module.PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)

    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is not None, "_set_compile_ranges always sets the endpoints"
    assert MXFP4_PRESHUFFLE_MAX_M not in endpoints
    assert _act_mxfp4_passes(manager.passes) == []


def test_pass_manager_uuid_and_compile_ranges_differ_with_the_gate_and_the_model(
    gfx950, aiter_on, rocm_aiter_fusion, monkeypatch
):
    # Input: an MXFP4 model and a plain one, limit 8192, the gate open and closed.
    # Expected: uuids differ with the gate, compile ranges differ with the model,
    # so a graph without the fusion is never replayed from the cache as fused.
    # The act MXFP4 pass is the real one; the two passes next to it answer uuid().
    _bind_fusion_passes(
        monkeypatch, act_mxfp4=rocm_aiter_fusion.RocmAiterActMulMxfp4GemmFusionPass
    )
    config = _vllm_config(monkeypatch, 8192, mxfp4=True, fuse_act_quant=True)

    def uuid_with_the_gate(cdna_version: int) -> str:
        gfx950(cdna_version)
        manager = pass_manager_module.PostGradPassManager()
        with set_current_vllm_config(config):
            manager.configure(config)
        with pass_context(Range(1, 8192)):
            return manager.uuid()

    assert uuid_with_the_gate(4) != uuid_with_the_gate(3)

    # The gate open again, so the two configs differ only in the model.
    gfx950(4)
    mxfp4_config = _vllm_config(monkeypatch, 8192, mxfp4=True, fuse_act_quant=True)
    plain_config = _vllm_config(monkeypatch, 8192, mxfp4=False, fuse_act_quant=True)
    assert mxfp4_config.compilation_config.compile_ranges_endpoints == [64, 8192]
    assert plain_config.compilation_config.compile_ranges_endpoints == [8192]
