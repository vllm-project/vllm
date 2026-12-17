# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import os

import pytest
import torch

from tests.compile.backend import TestBackend
from vllm.compilation.passes.utility.noop_elimination import NoOpEliminationPass
from vllm.compilation.passes.utility.post_cleanup import PostCleanupPass
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    PassConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.kernels.linear.zentorch_utils import has_zentorch_op
from vllm.model_executor.layers.activation import GeluAndMul, SiluAndMul
from vllm.model_executor.layers.utils import dispatch_cpu_unquantized_gemm

# A module-level skip, not a skipif mark: the classes below look up zentorch ops
# when the module is imported, which fails where zentorch is not installed.
if not has_zentorch_op(["zentorch_linear_gated_act"]):
    pytest.skip(
        "Requires an AMD Zen CPU with zentorch_linear_gated_act",
        allow_module_level=True,
    )

HIDDEN, INTER = 256, 128
# activation -> (vLLM activation module, its kwargs, its custom op name)
ACTIVATIONS = {
    "silu": (SiluAndMul, {}, "silu_and_mul"),
    "gelu": (GeluAndMul, {"approximate": "none"}, "gelu_and_mul"),
    "gelu_tanh": (GeluAndMul, {"approximate": "tanh"}, "gelu_and_mul"),
}


def _act(activation: str) -> torch.nn.Module:
    cls, kwargs, _ = ACTIVATIONS[activation]
    return cls(**kwargs)


@pytest.fixture(autouse=True)
def _clear_zendnn_weight_cache():
    # ZenDNN caches reordered weights by data pointer; a freed weight's address
    # reused by the next test's weight would otherwise hit a stale entry.
    import zentorch

    zentorch._C.clear_weight_cache()
    yield


class GateUpActModel(torch.nn.Module):
    """bf16 gate/up projection through vLLM's zentorch CPU linear."""

    gate_up_op = torch.ops.zentorch.zentorch_linear_unary.default

    def __init__(self, activation: str) -> None:
        super().__init__()
        self.gate_up = torch.nn.Module()
        self.gate_up.weight = torch.nn.Parameter(
            torch.randn(2 * INTER, HIDDEN, dtype=torch.bfloat16) / HIDDEN**0.5,
            requires_grad=False,
        )
        dispatch_cpu_unquantized_gemm(self.gate_up, remove_weight=False)
        self.act = _act(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up.cpu_linear(x, self.gate_up.weight, None)
        return self.act(gate_up)


class QGateUpActModel(torch.nn.Module):
    """Quantized gate/up projection through zentorch_dynamic_qlinear: a DA8W8
    weight called as the int8 kernel (with zentorch_op_name) or
    ZentorchWNA16LinearKernel (without) does, or a DA8W4 weight in that
    kernel's s4 [N, K/2] layout with bf16 [G, N] group scales."""

    gate_up_op = torch.ops.zentorch.zentorch_dynamic_qlinear.default

    def __init__(
        self,
        activation: str,
        zentorch_op_name: str | None,
        kind: str = "da8w8",
        prepacked: bool = False,
    ) -> None:
        super().__init__()
        zt = torch.ops.zentorch
        values = torch.randint(-8, 8, (2 * INTER, HIDDEN), dtype=torch.int8)
        self.kwargs = {"zentorch_op_name": zentorch_op_name} if zentorch_op_name else {}
        if kind == "da8w8":
            self.weight = values
            self.weight_scales = torch.rand(2 * INTER) / (8 * HIDDEN**0.5)
            if prepacked:
                # As zentorch's vLLM plugin prepacks DA8W8 weights at load time.
                self.weight = zt.zentorch_weight_prepack_for_dynamic_qlinear(values)
        else:
            # As ZentorchWNA16LinearKernel repacks a symmetric int4 checkpoint.
            groups = HIDDEN // 32
            packed = zt.zentorch_woq_repack_weight(values)
            self.weight = packed.view(torch.int8)
            self.weight_scales = (torch.rand(groups, 2 * INTER) / (8 * HIDDEN**0.5)).to(
                torch.bfloat16
            )
            if prepacked:
                self.weight = zt.zentorch_weight_prepack_for_s4_linear(
                    packed.view(torch.int32).clone(), HIDDEN // groups
                )
        if prepacked:
            self.kwargs["is_weight_prepacked"] = True
        self.act = _act(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = torch.ops.zentorch.zentorch_dynamic_qlinear(
            x, self.weight, self.weight_scales, None, **self.kwargs
        )
        return self.act(gate_up)


MODELS = [
    pytest.param(GateUpActModel, {}, id="bf16"),
    pytest.param(
        QGateUpActModel,
        {"zentorch_op_name": "zentorch::zentorch_dynamic_qlinear"},
        id="qlinear-w8a8-call",
    ),
    pytest.param(QGateUpActModel, {"zentorch_op_name": None}, id="qlinear-wna16-call"),
    pytest.param(
        QGateUpActModel, {"zentorch_op_name": None, "kind": "da8w4"}, id="qlinear-da8w4"
    ),
]


@pytest.mark.parametrize("num_tokens", [7, 256])
@pytest.mark.parametrize("model_class,model_kwargs", MODELS)
@pytest.mark.parametrize("activation", list(ACTIVATIONS))
@pytest.mark.parametrize("weight_prepack", [True, False])
@pytest.mark.parametrize("enable_act_custom_op", [True, False])
def test_zentorch_gated_act_fusion(
    num_tokens: int,
    model_class: type[torch.nn.Module],
    model_kwargs: dict,
    activation: str,
    weight_prepack: bool,
    enable_act_custom_op: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.compilation.passes.fusion.zentorch_gated_act_fusion import (
        GATED_ACT_OP,
        ZentorchGatedActFusionPass,
        prepacked_fusion_supported,
    )

    kind = "bf16"
    if model_class is QGateUpActModel:
        kind = model_kwargs.get("kind", "da8w8")
        if (
            kind == "da8w4"
            and weight_prepack
            and not has_zentorch_op(["zentorch_weight_prepack_for_s4_linear"])
        ):
            pytest.skip("this zentorch cannot prepack DA8W4 weights")
        model_kwargs = {**model_kwargs, "prepacked": weight_prepack}
    # A prepacked weight is fused only where this zentorch/ZenDNN supports it.
    fused = not weight_prepack or prepacked_fusion_supported(kind)

    monkeypatch.setenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "1" if weight_prepack else "0")
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    x = torch.rand(num_tokens, HIDDEN)

    custom_ops = ["none"]
    if enable_act_custom_op:
        custom_ops.append(f"+{ACTIVATIONS[activation][2]}")
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            pass_config=PassConfig(fuse_zentorch_gated_act=True, eliminate_noops=True),
        ),
    )

    with set_current_vllm_config(config):
        fusion_pass = ZentorchGatedActFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config), fusion_pass, PostCleanupPass(config)
        )
        model = model_class(activation, **model_kwargs)

        torch._dynamo.mark_dynamic(x, 0)
        result = model(x)
        result2 = torch.compile(model, backend=backend)(x)

        torch.testing.assert_close(result, result2, atol=2e-2, rtol=2e-2)
        assert fusion_pass.matched_count == int(fused)
        assert backend.op_count(GATED_ACT_OP) == int(fused)
        if fused:
            backend.check_before_ops([model.gate_up_op])


def test_prepacked_fusion_probe():
    """The probe falls back where a prepacked kind cannot run fused."""
    from vllm.compilation.passes.fusion.zentorch_gated_act_fusion import (
        PREPACKED_KINDS,
        prepacked_fusion_supported,
    )

    supported = {kind: prepacked_fusion_supported(kind) for kind in PREPACKED_KINDS}
    if os.environ.get("ZENDNNL_MATMUL_WEIGHT_CACHE") != "0":
        assert supported["bf16"], supported
    if not has_zentorch_op(["zentorch_weight_prepack_for_s4_linear"]):
        assert not supported["da8w4"], supported


def test_explicit_enable_needs_the_op(monkeypatch: pytest.MonkeyPatch):
    """An explicit fuse_zentorch_gated_act=True is turned off, not a crash at
    import, on a zentorch without zentorch_linear_gated_act."""
    from vllm.model_executor.kernels.linear import zentorch_utils

    monkeypatch.setattr(zentorch_utils, "has_zentorch_op", lambda op_names: False)
    assert not PassConfig(fuse_zentorch_gated_act=True).fuse_zentorch_gated_act


@pytest.mark.parametrize("enable_fusion", [True, False])
def test_zen_cpu_platform_installs_pass(
    enable_fusion: bool, monkeypatch: pytest.MonkeyPatch
):
    """The CPU platform compiles in DYNAMO_TRACE_ONCE mode with plain Inductor,
    so the pass must reach Inductor through inductor_compile_config."""
    from torch._inductor.utils import run_and_get_code

    from vllm.compilation.passes.fusion.zentorch_gated_act_fusion import (
        ZenCpuPostGradPass,
    )

    # The Zen CI sets VLLM_CPU_CI_ENV, under which the CPU platform compiles with
    # the eager backend; force it off so the pass reaches Inductor. A plain weight
    # (prepack off) keeps this test independent of the prepacked-weight probe,
    # which test_zentorch_gated_act_fusion covers.
    monkeypatch.setenv("VLLM_CPU_CI_ENV", "0")
    monkeypatch.setenv("VLLM_ZENTORCH_WEIGHT_PREPACK", "0")
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)

    config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_zentorch_gated_act=enable_fusion)
        )
    )
    compilation_config = config.compilation_config
    assert compilation_config.mode == CompilationMode.DYNAMO_TRACE_ONCE
    post_pass = compilation_config.inductor_compile_config.get(
        "post_grad_custom_post_pass"
    )
    if enable_fusion:
        assert isinstance(post_pass, ZenCpuPostGradPass)
        # The config is pickled to the engine and worker processes; deepcopy
        # goes through the same __getstate__.
        restored = copy.deepcopy(post_pass)
        assert restored.uuid() == post_pass.uuid()
    else:
        assert post_pass is None

    with set_current_vllm_config(config):
        model = GateUpActModel("silu")
    x = torch.rand(16, HIDDEN)
    result = model(x)

    compiled = torch.compile(
        model,
        backend="inductor",
        options=dict(compilation_config.inductor_compile_config),
    )
    # A cache hit would skip the pass, so force a fresh Inductor compile.
    with torch._inductor.config.patch(force_disable_caches=True):
        result2, codes = run_and_get_code(compiled, x)

    torch.testing.assert_close(result, result2, atol=2e-2, rtol=2e-2)
    fused = any("zentorch_linear_gated_act" in code for code in codes)
    assert fused == enable_fusion
    if enable_fusion:
        assert isinstance(post_pass, ZenCpuPostGradPass)
        assert post_pass._passes is not None
        assert post_pass._passes[0].matched_count == 1
