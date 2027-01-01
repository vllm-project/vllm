# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import Counter

import pytest
import torch

import vllm.config.compilation as compilation
import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import (
    CompilationConfig,
    VllmConfig,
    get_cached_compilation_config,
    set_current_vllm_config,
)
from vllm.model_executor import custom_op as classic_custom_op
from vllm.model_executor.custom_op import CustomOp, op_registry
from vllm.model_executor.hw_agnostic import custom_op as hw_agnostic_custom_op
from vllm.model_executor.layers.activation import (
    GeluAndMul,
    ReLUSquaredActivation,
    SiluAndMul,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    dispatch_topk_sigmoid_func,
    dispatch_topk_softmax_func,
    vllm_topk_sigmoid,
    vllm_topk_softmax,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.platforms import current_platform

RMS_NORM_SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]


# Registered subclass for test
@CustomOp.register("relu3")
class Relu3(ReLUSquaredActivation):
    pass


# Dummy class used as a registry value. Only the keys matter here.
class DummyOp:
    pass


# Names held by only one registry. The real hw-agnostic layers use rms_norm and
# silu_and_mul, which the classic stack also has, so those cannot show which
# registry a name came from. The oot registries stay empty without a plugin, so
# the tests fill them in.
HW_ONLY_IN_TREE = "hw_only_op"
HW_ONLY_OOT = "HwOnlyOotOp"
CLASSIC_OOT_ONLY = "ClassicOotOnlyOp"


@pytest.mark.parametrize(
    "env, compilation_mode, backend, ops_enabled, default_on",
    [
        # Default values based on compile level
        # - All by default (no Inductor compilation)
        (None, 0, "eager", [True] * 4, True),
        (None, 1, "eager", [True] * 4, True),
        (None, 2, "eager", [True] * 4, True),
        (None, 3, "eager", [True] * 4, True),
        # - None by default (with Inductor)
        (None, 0, "inductor", [True] * 4, True),
        # - None by default (with Inductor)
        (None, 1, "inductor", [False] * 4, False),
        (None, 2, "inductor", [False] * 4, False),
        (None, 3, "inductor", [False] * 4, False),
        # Explicitly enabling/disabling
        #
        # Default: all
        #
        # All but SiluAndMul
        ("+rms_norm,-silu_and_mul", 0, "inductor", [1, 0, 1, 1], True),
        # Only ReLU3
        ("none,-rms_norm,+relu3", 1, "eager", [0, 0, 0, 1], False),
        # All but SiluAndMul
        ("all,-silu_and_mul", 2, "inductor", [1, 0, 1, 1], True),
        # All but ReLU3 (even if ReLU2 is on)
        ("-relu3,+relu2", 3, "eager", [1, 1, 1, 0], True),
        # RMSNorm and SiluAndMul
        ("none,-relu3,+rms_norm,+silu_and_mul", 3, "eager", [1, 1, 0, 0], False),
        # All but RMSNorm
        ("-rms_norm", 3, "eager", [0, 1, 1, 1], True),
        #
        # Default: none
        #
        # Only ReLU3
        ("none,+relu3", 3, "inductor", [0, 0, 0, 1], False),
        # All but RMSNorm
        ("all,-rms_norm", 3, "inductor", [0, 1, 1, 1], True),
    ],
)
def test_enabled_ops(
    env: str | None,
    compilation_mode: int,
    backend: str,
    ops_enabled: list[int],
    default_on: bool,
):
    custom_ops = env.split(",") if env else []
    vllm_config = VllmConfig(
        compilation_config=CompilationConfig(
            backend=backend, mode=compilation_mode, custom_ops=custom_ops
        )
    )
    get_cached_compilation_config.cache_clear()
    with set_current_vllm_config(vllm_config):
        assert CustomOp.default_on() == default_on

        ops_enabled = [bool(x) for x in ops_enabled]

        assert RMSNorm(1024).enabled() == ops_enabled[0]
        assert op_registry["rms_norm"].enabled() == ops_enabled[0]

        assert SiluAndMul().enabled() == ops_enabled[1]
        assert op_registry["silu_and_mul"].enabled() == ops_enabled[1]

        assert GeluAndMul().enabled() == ops_enabled[2]
        assert op_registry["gelu_and_mul"].enabled() == ops_enabled[2]

        # If registered, subclasses should follow their own name
        assert Relu3().enabled() == ops_enabled[3]
        assert op_registry["relu3"].enabled() == ops_enabled[3]

        # Unregistered subclass
        class SiluAndMul2(SiluAndMul):
            pass

        # Subclasses should not require registration
        assert SiluAndMul2().enabled() == SiluAndMul().enabled()


@pytest.mark.parametrize(
    "module_path",
    [
        "vllm.model_executor.custom_op",
        "vllm.model_executor.hw_agnostic.custom_op",
    ],
)
def test_register_oot_preserves_canonical_name(
    monkeypatch: pytest.MonkeyPatch, module_path: str
):
    """OOT overrides via `register_oot` keep the target op's canonical `name`
    so `CompilationConfig.custom_ops` (`+op_name`/`-op_name`) still applies."""
    import importlib

    mod = importlib.import_module(module_path)
    monkeypatch.setattr(mod, "op_registry", dict(mod.op_registry))
    monkeypatch.setattr(mod, "op_registry_oot", dict(mod.op_registry_oot))

    @mod.CustomOp.register("test_oot_op")
    class TestOotOp(mod.CustomOp):
        pass

    @mod.CustomOp.register("test_other_op")
    class TestOtherOp(mod.CustomOp):
        pass

    @TestOotOp.register_oot
    class SubclassImpl(TestOotOp):
        pass

    assert mod.op_registry_oot["TestOotOp"] is SubclassImpl
    assert SubclassImpl.name == "test_oot_op"

    for custom_ops, expected in (
        (["all", "-test_oot_op"], False),
        (["none", "+test_oot_op"], True),
    ):
        vllm_config = VllmConfig(
            compilation_config=CompilationConfig(
                backend="eager", mode=0, custom_ops=custom_ops
            )
        )
        get_cached_compilation_config.cache_clear()
        with set_current_vllm_config(vllm_config):
            op = TestOotOp()
            assert isinstance(op, SubclassImpl)
            assert op.enabled() is expected
            recorded = (
                vllm_config.compilation_config.enabled_custom_ops
                if expected
                else vllm_config.compilation_config.disabled_custom_ops
            )
            assert "test_oot_op" in recorded

    # Cross-inherited override takes the target op's canonical name.
    mod.op_registry_oot.pop("TestOotOp")

    @TestOotOp.register_oot()
    class CrossInheritedImpl(TestOtherOp):
        pass

    assert CrossInheritedImpl.name == "test_oot_op"

    # Base-class decorator keeps inherited canonical name, or falls back to key.
    mod.op_registry_oot.pop("TestOotOp")

    @mod.CustomOp.register_oot(name="TestOotOp")
    class NamedKeySubclassImpl(TestOotOp):
        pass

    assert NamedKeySubclassImpl.name == "test_oot_op"

    mod.op_registry_oot.pop("TestOotOp")

    @mod.CustomOp.register_oot(name="TestOotOp")
    class UnrelatedImpl(mod.CustomOp):
        pass

    assert UnrelatedImpl.name == "TestOotOp"

    # Explicit `name` declared on the replacement class is preserved.
    mod.op_registry_oot.pop("TestOotOp")

    @TestOotOp.register_oot()
    class ExplicitNameImpl(TestOotOp):
        name = "explicit_custom_name"

    assert ExplicitNameImpl.name == "explicit_custom_name"

    # PluggableLayer.register_oot preserves canonical `name` consistently.
    @mod.PluggableLayer.register("test_oot_layer")
    class TestOotLayer(mod.PluggableLayer):
        pass

    @TestOotLayer.register_oot
    class TestOotLayerImpl(TestOotLayer):
        pass

    assert mod.op_registry_oot["TestOotLayer"] is TestOotLayerImpl
    assert TestOotLayerImpl.name == "test_oot_layer"


@pytest.mark.parametrize(
    "env", ["all,none", "all,+rms_norm,all", "+rms_norm,-rms_norm"]
)
def test_enabled_ops_invalid(env: str):
    with pytest.raises(Exception):  # noqa
        vllm_config = VllmConfig(
            compilation_config=CompilationConfig(custom_ops=env.split(","))
        )
        with set_current_vllm_config(vllm_config):
            RMSNorm(1024).enabled()


def _add_hw_only_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(hw_agnostic_custom_op.op_registry, HW_ONLY_IN_TREE, DummyOp)
    monkeypatch.setitem(hw_agnostic_custom_op.op_registry_oot, HW_ONLY_OOT, DummyOp)
    monkeypatch.setitem(classic_custom_op.op_registry_oot, CLASSIC_OOT_ONLY, DummyOp)
    # Read the flag live, even if the envs cache is enabled.
    envs.disable_envs_cache()


@pytest.mark.parametrize("hw_agnostic", [False, True])
def test_get_known_op_names_reads_registry_keys(
    monkeypatch: pytest.MonkeyPatch, hw_agnostic: bool
):
    _add_hw_only_ops(monkeypatch)
    monkeypatch.setenv("VLLM_USE_HW_AGNOSTIC", "1" if hw_agnostic else "0")

    names = classic_custom_op.get_known_op_names()

    # Classic keys always count, from both of its registries.
    assert "rms_norm" in names
    assert CLASSIC_OOT_ONLY in names

    # hw-agnostic keys count only when the flag is on, from both registries.
    hw_names = {HW_ONLY_IN_TREE, HW_ONLY_OOT}
    if hw_agnostic:
        assert hw_names <= names
    else:
        assert hw_names.isdisjoint(names)


@pytest.mark.parametrize(
    "hw_agnostic,expected",
    [
        (False, "doesn't exist (or wasn't imported/registered)"),
        (True, "not present in model"),
    ],
)
def test_custom_op_log_check_uses_hw_agnostic_names(
    monkeypatch: pytest.MonkeyPatch, hw_agnostic: bool, expected: str
):
    _add_hw_only_ops(monkeypatch)
    monkeypatch.setenv("VLLM_USE_HW_AGNOSTIC", "1" if hw_agnostic else "0")

    compilation_config = CompilationConfig(custom_ops=["all", f"+{HW_ONLY_IN_TREE}"])
    # The op is registered but unused by this model, so the warning wording
    # shows whether the hw-agnostic keys were visible.
    compilation_config.enabled_custom_ops = Counter({"rms_norm": 1})

    warnings: list[tuple] = []
    monkeypatch.setattr(
        compilation.logger, "warning_once", lambda *args: warnings.append(args)
    )

    compilation_config.custom_op_log_check()

    assert len(warnings) == 1
    # args are (message, op_name, missing_str, enable_str, op)
    assert warnings[0][2] == expected


@pytest.mark.parametrize(
    "use_rocm_aiter", [True, False] if current_platform.is_rocm() else [False]
)
def test_topk_softmax_dispatch(use_rocm_aiter: bool):
    topk_func = dispatch_topk_softmax_func(use_rocm_aiter)

    if current_platform.is_rocm() and use_rocm_aiter:
        assert topk_func == rocm_aiter_ops.topk_softmax
    else:
        assert topk_func == vllm_topk_softmax


def _topk_gating_launch(
    num_tokens: int = 4,
    num_experts: int = 512,
    topk: int = 10,
    num_shared_experts: int = 0,
    weights_width: int | None = None,
    ids_width: int | None = None,
    contiguous: bool = True,
) -> dict:
    """Tensors for one top-k launch, as the topk dispatch functions see them."""
    width = topk + num_shared_experts
    weights = torch.empty(num_tokens, weights_width or width)
    ids = torch.empty(num_tokens, ids_width or width, dtype=torch.int32)
    ids = ids[:, :topk]
    if contiguous:
        gating = torch.empty(num_tokens, num_experts + num_shared_experts)
    else:
        gating = torch.empty(num_experts + num_shared_experts + 3, num_tokens).t()
    return dict(topk_weights=weights, topk_indices=ids, gating_output=gating)


@pytest.mark.parametrize(
    "launch, num_shared_experts, scoring_func, expect_gating",
    [
        pytest.param({}, 0, "", True, id="plain-softmax"),
        pytest.param({"num_tokens": 4096}, 0, "", True, id="max-tokens"),
        pytest.param({"num_tokens": 4097}, 0, "", False, id="too-many-tokens"),
        pytest.param({"contiguous": False}, 0, "", False, id="non-contiguous"),
        pytest.param({}, 0, "sigmoid", False, id="scoring-without-shared"),
        pytest.param({"num_shared_experts": 1}, 1, "sigmoid", True, id="one-shared"),
        pytest.param({"num_shared_experts": 8}, 8, "sigmoid", True, id="eight-shared"),
        pytest.param(
            {"num_shared_experts": 3}, 3, "sigmoid", False, id="unsupported-count"
        ),
        pytest.param({"num_shared_experts": 1}, 1, "", False, id="no-shared-scoring"),
        pytest.param(
            {"num_shared_experts": 1}, 1, "softmax", False, id="wrong-shared-scoring"
        ),
        pytest.param(
            {"num_shared_experts": 1, "weights_width": 10},
            1,
            "sigmoid",
            False,
            id="weights-too-narrow",
        ),
        pytest.param(
            {"num_shared_experts": 1, "ids_width": 12},
            1,
            "sigmoid",
            False,
            id="row-stride-mismatch",
        ),
        pytest.param(
            {"num_tokens": 4097, "num_shared_experts": 1},
            1,
            "sigmoid",
            False,
            id="shared-too-many-tokens",
        ),
    ],
)
@pytest.mark.parametrize("gating_enabled", [True, False])
def test_topk_softmax_dispatch_aiter_topk_gating(
    monkeypatch: pytest.MonkeyPatch,
    launch: dict,
    num_shared_experts: int,
    scoring_func: str,
    expect_gating: bool,
    gating_enabled: bool,
):
    """AITER launches use topk_gating only where it is enabled, and only when it
    supports them.

    Every other AITER launch must reach the legacy topk_softmax, so this is the
    one place the choice is made.
    """
    monkeypatch.setattr(
        rocm_aiter_ops, "is_topk_gating_enabled", lambda: gating_enabled
    )
    topk_func = dispatch_topk_softmax_func(
        True,
        **_topk_gating_launch(**launch),
        num_shared_experts=num_shared_experts,
        shared_expert_scoring_func=scoring_func,
    )
    if expect_gating and gating_enabled:
        assert topk_func == rocm_aiter_ops.topk_gating
    else:
        assert topk_func == rocm_aiter_ops.topk_softmax


@pytest.mark.parametrize(
    "cdna, fused_moe_enabled, expected",
    [
        pytest.param(3, True, True, id="cdna3"),
        pytest.param(4, True, True, id="cdna4"),
        pytest.param(2, True, False, id="cdna2"),
        pytest.param(3, False, False, id="cdna3-aiter-moe-off"),
        pytest.param(4, False, False, id="cdna4-aiter-moe-off"),
    ],
)
def test_topk_gating_enabled_by_cdna(
    monkeypatch: pytest.MonkeyPatch,
    cdna: int,
    fused_moe_enabled: bool,
    expected: bool,
):
    """topk_gating is on for CDNA3 and CDNA4 with AITER MoE enabled, nowhere else."""
    monkeypatch.setattr("vllm._aiter_ops.is_aiter_found_and_supported", lambda: True)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_fused_moe_enabled", lambda: fused_moe_enabled
    )
    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: cdna)
    assert bool(rocm_aiter_ops.is_topk_gating_enabled()) is expected


def test_topk_sigmoid_dispatch():
    topk_func = dispatch_topk_sigmoid_func()
    assert topk_func == vllm_topk_sigmoid


@pytest.mark.parametrize(
    "launch, expect_gating",
    [
        pytest.param({}, True, id="plain-sigmoid"),
        pytest.param({"num_tokens": 4096}, True, id="max-tokens"),
        pytest.param({"num_tokens": 4097}, False, id="too-many-tokens"),
        pytest.param({"contiguous": False}, False, id="non-contiguous"),
    ],
)
@pytest.mark.parametrize("gating_enabled", [True, False])
def test_topk_sigmoid_dispatch_aiter_topk_gating(
    monkeypatch: pytest.MonkeyPatch,
    launch: dict,
    expect_gating: bool,
    gating_enabled: bool,
):
    monkeypatch.setattr(
        rocm_aiter_ops, "is_topk_gating_enabled", lambda: gating_enabled
    )
    topk_func = dispatch_topk_sigmoid_func(True, **_topk_gating_launch(**launch))
    if expect_gating and gating_enabled:
        assert topk_func == rocm_aiter_ops.topk_sigmoid_gating
    else:
        assert topk_func == vllm_topk_sigmoid
