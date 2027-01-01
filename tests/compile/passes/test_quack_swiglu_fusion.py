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
# kernel need QuACK on SM100/SM103.
requires_quack = pytest.mark.skipif(
    not quack_swiglu_available(), reason="needs SM100/SM103 and quack-kernels"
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


def test_no_range_when_quack_unavailable(monkeypatch):
    import vllm.model_executor.layers.quack_swiglu as mod

    monkeypatch.setattr(mod, "quack_swiglu_available", lambda: False)
    assert 15 not in _endpoints()


def test_no_range_with_batch_invariance(quack_available, monkeypatch):
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert 15 not in _endpoints()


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
    assert (15 in endpoints) == (quantization is None)


def test_flag_off_adds_no_range_and_no_pass():
    config = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE),
    )
    assert not config.compilation_config.pass_config.fuse_gemm_swiglu_quack
    endpoints = config.compilation_config.compile_ranges_endpoints or []
    assert 15 not in endpoints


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


class Nvfp4MLP(torch.nn.Module):
    """NVFP4 gate_up (cute-dsl) -> SiLU-and-mul -> NVFP4 quant -> down_proj,
    the way vLLM's NVFP4 linear kernel lowers it."""

    def __init__(self, hidden: int, inter: int):
        super().__init__()
        from vllm import _custom_ops as ops

        def gscale(t):
            return (448.0 * 6.0 / t.float().abs().max()).reshape(1)

        w = torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.02
        wd = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.02
        self.gw, self.gd = gscale(w), gscale(wd)
        self.w, self.w_sf = ops.scaled_fp4_quant(w, self.gw, is_sf_swizzled_layout=True)
        self.wd, self.wd_sf = ops.scaled_fp4_quant(
            wd, self.gd, is_sf_swizzled_layout=True
        )
        self.w_sf = self.w_sf.view(torch.float8_e4m3fn)
        self.wd_sf = self.wd_sf.view(torch.float8_e4m3fn)
        self.gx = torch.full((1,), 448.0 * 6.0 / 4.0, dtype=torch.float32)
        self.gh = torch.full((1,), 448.0 * 6.0 / 0.5, dtype=torch.float32)
        self.act = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from vllm import _custom_ops as ops
        from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

        xq, xsf = ops.scaled_fp4_quant(x, self.gx, is_sf_swizzled_layout=True)
        gate_up = flashinfer_scaled_fp4_mm(
            xq,
            self.w,
            xsf.view(torch.float8_e4m3fn),
            self.w_sf,
            1.0 / (self.gx * self.gw),
            torch.bfloat16,
            backend="cute-dsl",
        )
        hq, hsf = ops.scaled_fp4_quant(
            self.act(gate_up), self.gh, is_sf_swizzled_layout=True
        )
        return flashinfer_scaled_fp4_mm(
            hq,
            self.wd,
            hsf.view(torch.float8_e4m3fn),
            self.wd_sf,
            1.0 / (self.gh * self.gd),
            torch.bfloat16,
            backend="cute-dsl",
        )


def _nvfp4_available() -> bool:
    from vllm.model_executor.layers.quack_swiglu import (
        quack_nvfp4_swiglu_available,
    )

    return quack_nvfp4_swiglu_available()


@pytest.mark.skipif(not _nvfp4_available(), reason="needs FlashInfer")
@pytest.mark.parametrize("num_tokens", [128, 300])
@pytest.mark.parametrize("enable_silu_mul_custom_op", [True, False])
def test_quack_nvfp4_swiglu_fusion(
    num_tokens, enable_silu_mul_custom_op, restore_torch_defaults, monkeypatch
):
    from vllm.compilation.passes.fusion.act_quant_fusion import (
        ActivationQuantFusionPass,
    )
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackNvfp4SwigluFusionPass,
    )

    torch.set_default_device("cuda")
    torch.set_default_dtype(torch.bfloat16)
    hidden, inter = 1024, 3072
    custom_ops = ["none"] + (["+silu_and_mul"] if enable_silu_mul_custom_op else [])
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=custom_ops,
            backend="eager",
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True, fuse_act_quant=True, eliminate_noops=True
            ),
        ),
    )
    with set_current_vllm_config(config):
        fusion = QuackNvfp4SwigluFusionPass(config)
        backend = TestBackend(
            NoOpEliminationPass(config),
            ActivationQuantFusionPass(config),
            fusion,
            PostCleanupPass(config),
        )
        model = Nvfp4MLP(hidden, inter)
        x = torch.randn(num_tokens, hidden)
        torch._dynamo.mark_dynamic(x, 0)
        ref = model(x)
        # Register the gate_up operand (the load hook's job), and fail if the
        # fused op runs the original two ops instead of the QuACK kernel.
        from vllm.model_executor.layers import quack_swiglu

        quack_swiglu._build_nvfp4_weight(model.w, model.w_sf)

        def no_fallback(*args, **kwargs):
            raise AssertionError("quack_nvfp4_gemm_swiglu ran the original ops")

        monkeypatch.setattr(quack_swiglu, "_nvfp4_two_ops", no_fallback)
        try:
            out = torch.compile(model, backend=backend)(x)
        finally:
            quack_swiglu._NVFP4_WEIGHTS.pop(
                (model.w.data_ptr(), model.w_sf.data_ptr()), None
            )

        assert fusion.matched_count == 1
        backend.check_after_ops([torch.ops.vllm.quack_nvfp4_gemm_swiglu.default])
        # SiLU-and-mul and the FP4 quantization run on the FP32 accumulator,
        # so ~1% of the intermediate FP4 codes differ from the unfused path.
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 0.05


def test_nvfp4_pass_adds_no_compile_range():
    """The NVFP4 variant dispatches by M inside the op, so it must not split the
    batch dimension (an extra range alone costs decode TPOT)."""
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(
                fuse_gemm_swiglu_quack=True,
                # Pin the BF16 path's threshold, so a split at 127 can only come
                # from the NVFP4 variant (the BF16 default differs per arch).
                quack_swiglu_min_tokens=16,
                quack_swiglu_nvfp4_min_tokens=128,
            ),
        ),
    )
    endpoints = config.compilation_config.compile_ranges_endpoints
    assert endpoints is None or 127 not in endpoints


def test_nvfp4_op_registered_without_the_pass():
    # A graph loaded from the compile cache calls quack_nvfp4_gemm_swiglu
    # without constructing the pass; importing the linear layers registers it.
    import subprocess
    import sys

    code = (
        "import torch, vllm.model_executor.layers.linear; "
        "assert hasattr(torch.ops.vllm, 'quack_nvfp4_gemm_swiglu')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_nvfp4_unavailable_off_blackwell(monkeypatch):
    """NVFP4 block-scaled GEMMs need SM100/SM103, even where the BF16 QuACK
    path is available."""
    from vllm.model_executor.layers import quack_swiglu

    monkeypatch.setattr(quack_swiglu, "quack_swiglu_available", lambda: True)
    monkeypatch.setattr(
        quack_swiglu.current_platform,
        "is_device_capability_family",
        lambda family, device_id=0: family == 90,
    )
    assert not quack_swiglu.quack_nvfp4_swiglu_available()


@pytest.mark.parametrize("flashinfer", [True, False])
def test_nvfp4_pass_needs_flashinfer(monkeypatch, flashinfer):
    """The NVFP4 pattern traces torch.ops.vllm.flashinfer_mm_fp4, which only
    exists with FlashInfer: without it the pass must not be registered."""
    import vllm.utils.flashinfer as fi
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackNvfp4SwigluFusionPass,
    )
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    if flashinfer and not _nvfp4_available():
        pytest.skip("needs FlashInfer")
    monkeypatch.setattr(fi, "has_flashinfer", lambda: flashinfer)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True),
        ),
    )
    manager = PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)
    has_pass = any(isinstance(p, QuackNvfp4SwigluFusionPass) for p in manager.passes)
    assert has_pass == flashinfer


@pytest.mark.parametrize("batch_invariant", [False, True])
def test_nvfp4_pass_respects_batch_invariance(monkeypatch, batch_invariant):
    from vllm import envs
    from vllm.compilation.passes.fusion.quack_swiglu_fusion import (
        QuackNvfp4SwigluFusionPass,
    )
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    if not _nvfp4_available():
        pytest.skip("needs FlashInfer")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", batch_invariant)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True),
        ),
    )
    manager = PostGradPassManager()
    with set_current_vllm_config(config):
        manager.configure(config)
    has_pass = any(isinstance(p, QuackNvfp4SwigluFusionPass) for p in manager.passes)
    assert has_pass == (not batch_invariant)
