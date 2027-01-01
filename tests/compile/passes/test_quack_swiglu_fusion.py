# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
from vllm.config.utils import Range
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.quack_swiglu import quack_swiglu_available

# The config tests below run everywhere; tests that build the pass or run the
# kernel need QuACK on SM90/SM100/SM103.
requires_quack = pytest.mark.skipif(
    not quack_swiglu_available(), reason="needs SM90/SM100/SM103 and quack-kernels"
)


class LinearSiluMul(torch.nn.Module):
    def __init__(self, hidden: int, inter: int, dtype: torch.dtype):
        super().__init__()
        self.w = torch.nn.Parameter(
            torch.randn(2 * inter, hidden, dtype=dtype) * 0.02, requires_grad=False
        )
        self.act = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(torch.nn.functional.linear(x, self.w))


class SkinnySiluMul(LinearSiluMul):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(torch.ops.vllm.cuda_skinny_unquantized_gemm(x, self.w))


@pytest.fixture
def restore_torch_defaults():
    device, dtype = torch.get_default_device(), torch.get_default_dtype()
    yield
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)


@requires_quack
@pytest.mark.parametrize("num_tokens", [16, 64, 300])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("enable_silu_mul_custom_op", [True, False])
@pytest.mark.parametrize("model_cls", [LinearSiluMul, SkinnySiluMul])
def test_quack_swiglu_fusion(
    num_tokens, dtype, enable_silu_mul_custom_op, model_cls, restore_torch_defaults
):
    import vllm.model_executor.layers.utils  # noqa: F401  (registers the skinny op)
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackSwigluFusionPass,
    )

    torch.set_default_device("cuda")
    torch.set_default_dtype(dtype)
    hidden, inter = 1024, 3072
    custom_ops = ["none"] + (["+silu_and_mul"] if enable_silu_mul_custom_op else [])
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            backend="eager",
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, eliminate_noops=True),
        ),
    )
    with set_current_vllm_config(config):
        fusion = QuackSwigluFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config), fusion, PostCleanupPass(config)
        )
        model = model_cls(hidden, inter, dtype)
        x = torch.randn(num_tokens, hidden)
        torch._dynamo.mark_dynamic(x, 0)
        ref = model(x)
        out = torch.compile(model, backend=backend)(x)

        assert fusion.matched_count == 1
        backend.check_after_ops([torch.ops.vllm.quack_gemm_swiglu.default])
        # The fused op rounds once after SiLU in FP32; the reference rounds the
        # GEMM output to BF16 first. Differences are within a few BF16 ulps.
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_quack
def test_pass_only_applies_to_large_batch_ranges():
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackSwigluFusionPass,
    )

    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True, quack_swiglu_min_tokens=16
            ),
        ),
    )
    with set_current_vllm_config(config):
        fusion = QuackSwigluFusionPass(config)
    assert not fusion.is_applicable_for_range(Range(1, 15))
    assert not fusion.is_applicable_for_range(Range(8, 8))
    assert fusion.is_applicable_for_range(Range(16, 8192))
    assert fusion.is_applicable_for_range(Range(512, 512))
    # The batch dimension is split at the threshold.
    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is not None and 15 in endpoints


def _default_split() -> int:
    # The split endpoint for the default quack_swiglu_min_tokens (16 on
    # SM100/SM103, 128 on SM90).
    from vllm.model_executor.layers.quack_swiglu import default_min_tokens

    return default_min_tokens() - 1


def _endpoints(**pass_kwargs) -> list[int]:
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, **pass_kwargs),
        ),
    )
    return config.compilation_config.compile_ranges_endpoints or []


@pytest.fixture
def quack_available(monkeypatch):
    import vllm.model_executor.layers.quack_swiglu as mod

    monkeypatch.setattr(mod, "quack_swiglu_available", lambda: True)


def test_min_tokens_two_still_splits(quack_available):
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True, quack_swiglu_min_tokens=2
            ),
        ),
    )
    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is not None and 1 in endpoints


def test_min_tokens_default_depends_on_tp_size():
    """The default scales with tensor parallelism on SM90 only; an explicit
    quack_swiglu_min_tokens always wins."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.quack_swiglu import (
        default_min_tokens,
        resolved_min_tokens,
    )
    from vllm.platforms import current_platform

    def cfg(tp, value=None):
        return SimpleNamespace(
            compilation_config=SimpleNamespace(
                pass_config=PassConfig(quack_swiglu_min_tokens=value)
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        )

    for tp in (1, 2, 4):
        assert resolved_min_tokens(cfg(tp)) == default_min_tokens(tp)
        assert resolved_min_tokens(cfg(tp, value=64)) == 64
    if current_platform.is_device_capability(90):
        assert (default_min_tokens(1), default_min_tokens(2)) == (128, 512)
    else:
        assert default_min_tokens(1) == default_min_tokens(2) == 16


@requires_quack
def test_default_min_tokens_resolved_in_one_place():
    """With quack_swiglu_min_tokens unset, the range split and the pass both
    use the device default, and the config field itself stays unset."""
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackSwigluFusionPass,
    )
    from vllm.model_executor.layers.quack_swiglu import default_min_tokens

    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True),
        ),
    )
    assert config.compilation_config.pass_config.quack_swiglu_min_tokens is None
    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is not None and default_min_tokens() - 1 in endpoints
    with set_current_vllm_config(config):
        fusion = QuackSwigluFusionPass(config)
    assert fusion.min_tokens == default_min_tokens()


def test_no_range_when_quack_unavailable(monkeypatch):
    import vllm.model_executor.layers.quack_swiglu as mod

    monkeypatch.setattr(mod, "quack_swiglu_available", lambda: False)
    assert _default_split() not in _endpoints()


def test_no_range_with_batch_invariance(quack_available, monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert _default_split() not in _endpoints()


@pytest.mark.parametrize("quantization", [None, "fp8"])
def test_no_range_for_quantized_models(quack_available, quantization):
    from types import SimpleNamespace

    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True),
        ),
    )
    # Only model_config.quantization is read by this branch.
    config.model_config = SimpleNamespace(quantization=quantization)  # type: ignore[assignment]
    config.compilation_config.compile_ranges_endpoints = None
    config._set_compile_ranges()
    endpoints = config.compilation_config.compile_ranges_endpoints or []
    assert (_default_split() in endpoints) == (quantization is None)


def test_flag_off_adds_no_range_and_no_pass():
    config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    assert not config.compilation_config.pass_config.fuse_gemm_swiglu_quack
    endpoints = config.compilation_config.compile_ranges_endpoints or []
    assert _default_split() not in endpoints


@requires_quack
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_pass_manager_respects_batch_invariance(monkeypatch, batch_invariant):
    from vllm import envs
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackSwigluFusionPass,
    )
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True),
        ),
    )
    manager = PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)
    has_pass = any(isinstance(p, QuackSwigluFusionPass) for p in manager.passes)
    assert has_pass == (not batch_invariant)


def test_op_registered_without_the_pass():
    # Runs without QuACK or a Blackwell GPU: registration must not need either.
    # A graph loaded from the compile cache calls the op without constructing
    # the pass, so importing the linear layers must register it.
    import subprocess
    import sys

    code = (
        "import torch, vllm.model_executor.layers.linear; "
        "assert hasattr(torch.ops.vllm, 'quack_gemm_swiglu')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
