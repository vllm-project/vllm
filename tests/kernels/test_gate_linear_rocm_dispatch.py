# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Platform-agnostic eligibility tests for GateLinear's ROCm router GEMMs.

These assert the dispatch flags directly, so they run device-free by mocking
the platform predicates. `allow_cublas_router_gemm` selects the
bf16xbf16->fp32 `torch.mm` epilogue, while `allow_fp32_router_gemm` selects
the gfx950 low-M kernel with fp32 weights and output.

The ROCm branch is guarded on `not bias` because `torch.mm` has no bias
term; a biased gate must fall back so the bias is not silently dropped.
"""

import inspect

import pytest
import torch

import vllm.model_executor.layers.fused_moe.router.gate_linear as gate_linear_mod
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear


def _make_gate(
    monkeypatch,
    *,
    is_rocm: bool,
    is_cuda: bool = False,
    bias: bool = False,
    params_dtype: torch.dtype = torch.bfloat16,
    out_dtype: torch.dtype | None = torch.float32,
    input_size: int = 2048,
    output_size: int = 64,
    on_gfx950: bool = False,
    on_gfx1250: bool = False,
    parallel_world_size: int = 1,
) -> GateLinear:
    """Build a GateLinear with platform predicates mocked, no GPU needed."""
    for target in (
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.parameter",
    ):
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_rank",
            lambda: 0,
        )
        monkeypatch.setattr(
            f"{target}.get_tensor_model_parallel_world_size",
            lambda: parallel_world_size,
        )

    platform = gate_linear_mod.current_platform
    monkeypatch.setattr(platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(platform, "is_rocm", lambda: is_rocm)
    monkeypatch.setattr(platform, "is_device_capability", lambda *a, **k: False)
    monkeypatch.setattr(platform, "is_device_capability_family", lambda *a, **k: False)
    if is_rocm:
        import vllm.platforms.rocm as rocm_platform

        monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: on_gfx950)
        monkeypatch.setattr(rocm_platform, "on_gfx1250", lambda: on_gfx1250)
        # get_cdna_version checks gfx90a/gfx942 first, so patch it too, or the
        # host's own arch leaks in on MI250/MI300 boxes.
        monkeypatch.setattr(
            rocm_platform,
            "get_cdna_version",
            lambda: 4 if on_gfx950 else 5 if on_gfx1250 else 0,
        )

    return GateLinear(
        input_size=input_size,
        output_size=output_size,
        bias=bias,
        out_dtype=out_dtype,
        params_dtype=params_dtype,
    )


def test_rocm_no_bias_bf16_fp32_enables_fused_gemm(monkeypatch):
    gate = _make_gate(monkeypatch, is_rocm=True, bias=False)
    assert not gate.allow_specialized_router_gemm
    assert gate.allow_cublas_router_gemm


def test_rocm_bias_disables_fused_gemm(monkeypatch):
    # torch.mm cannot add a bias, so a biased gate must not take the fused path.
    gate = _make_gate(monkeypatch, is_rocm=True, bias=True)
    assert not gate.allow_cublas_router_gemm


def test_rocm_fp32_weight_disables_fused_gemm(monkeypatch):
    gate = _make_gate(monkeypatch, is_rocm=True, params_dtype=torch.float32)
    assert not gate.allow_cublas_router_gemm


def test_rocm_non_fp32_out_dtype_disables_fused_gemm(monkeypatch):
    gate = _make_gate(monkeypatch, is_rocm=True, out_dtype=torch.bfloat16)
    assert not gate.allow_cublas_router_gemm


def test_non_rocm_non_cuda_disables_fused_gemm(monkeypatch):
    # Neither the CUDA specialized path nor the ROCm branch applies.
    gate = _make_gate(monkeypatch, is_rocm=False, is_cuda=False)
    assert not gate.allow_cublas_router_gemm


def test_rocm_set_out_dtype_enables_fused_gemm(monkeypatch):
    gate = _make_gate(monkeypatch, is_rocm=True, bias=False, out_dtype=None)
    assert not gate.allow_cublas_router_gemm
    gate.set_out_dtype(torch.float32)
    assert gate.allow_cublas_router_gemm


def test_rocm_set_out_dtype_respects_bias_guard(monkeypatch):
    gate = _make_gate(monkeypatch, is_rocm=True, bias=True, out_dtype=None)
    gate.set_out_dtype(torch.float32)
    assert not gate.allow_cublas_router_gemm


@pytest.mark.parametrize(
    ("input_size", "output_size"),
    [
        (3072, 256),
        (4096, 8),
        (4096, 192),
        (6144, 128),
        (6144, 256),
        (8192, 256),
        (2048, 64),
        (2560, 512),
        (7168, 384),
    ],
)
def test_rocm_gfx950_enables_fp32_router_gemm(
    monkeypatch, input_size: int, output_size: int
) -> None:
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        params_dtype=torch.float32,
        input_size=input_size,
        output_size=output_size,
        on_gfx950=True,
    )
    assert gate.allow_fp32_router_gemm
    assert not gate.allow_cublas_router_gemm


@pytest.mark.parametrize("ep_size", [2, 4, 8])
def test_rocm_fp32_router_gemm_is_replicated_across_ep_sizes(
    monkeypatch, ep_size: int
) -> None:
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        params_dtype=torch.float32,
        input_size=6144,
        output_size=128,
        on_gfx950=True,
        parallel_world_size=ep_size,
    )
    assert gate.weight.shape == (128, 6144)
    assert gate.allow_fp32_router_gemm


@pytest.mark.parametrize(
    ("input_size", "output_size", "params_dtype", "bias", "on_gfx950"),
    [
        pytest.param(6144, 128, torch.float32, False, False, id="gfx942"),
        pytest.param(6144, 128, torch.bfloat16, False, True, id="bf16-weight"),
        pytest.param(6144, 128, torch.float32, True, True, id="bias"),
    ],
)
def test_rocm_fp32_router_gemm_rejects_unsupported_configs(
    monkeypatch,
    input_size: int,
    output_size: int,
    params_dtype: torch.dtype,
    bias: bool,
    on_gfx950: bool,
) -> None:
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        params_dtype=params_dtype,
        bias=bias,
        input_size=input_size,
        output_size=output_size,
        on_gfx950=on_gfx950,
    )
    assert not gate.allow_fp32_router_gemm


def test_rocm_gfx1250_bf16_weight_routes_to_router_gemm(monkeypatch) -> None:
    # BF16 router weights (e.g. DeepSeek-V4) reach rocm_fp32_router_gemm
    # through the tier-6 dispatch, as on gfx950.
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        input_size=7168,
        output_size=384,
        on_gfx1250=True,
    )
    assert gate.cdna_version == 5
    assert gate.allow_cublas_router_gemm


def test_rocm_gfx1250_takes_fp32_weight_tier(monkeypatch) -> None:
    # FP32-weight routers take the FP32 tier on gfx1250 (the native Triton
    # kernel) instead of the F.linear path.
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        params_dtype=torch.float32,
        input_size=6144,
        output_size=128,
        on_gfx1250=True,
    )
    assert gate.allow_fp32_router_gemm


@pytest.mark.parametrize("tuned", [True, False])
def test_rocm_gfx1250_fp32_weight_bf16x3_tier_follows_aiter_configs(
    monkeypatch, tuned: bool
) -> None:
    # gfx1250 takes AITER's gemm_a16w32 only for router shapes with tuned
    # gfx1250 configs; other shapes keep the native FP32 tier.
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm as rocm_bf16x3,
    )

    monkeypatch.setattr(rocm_bf16x3, "shape_supported", lambda n, k: tuned)
    gate = _make_gate(
        monkeypatch,
        is_rocm=True,
        params_dtype=torch.float32,
        input_size=6144,
        output_size=128,
        on_gfx1250=True,
    )
    assert gate.allow_rocm_bf16x3_router_gemm == tuned
    assert gate.allow_fp32_router_gemm


def test_rocm_gfx1250_router_gemm_without_aiter_falls_back(monkeypatch) -> None:
    # Without aiter the gfx1250 path declines and the dispatcher uses torch.mm.
    import vllm._aiter_ops as aiter_ops
    import vllm.platforms.rocm as rocm_platform
    from vllm.model_executor.layers.fused_moe.router import rocm_fp32_router_gemm

    monkeypatch.setattr(rocm_fp32_router_gemm.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm_fp32_router_gemm, "get_cdna_version", lambda: 5)
    monkeypatch.setattr(rocm_platform, "get_cdna_version", lambda: 5)
    x = torch.zeros(4, 64, dtype=torch.bfloat16)
    w = torch.zeros(8, 64, dtype=torch.bfloat16)

    monkeypatch.setattr(aiter_ops, "is_aiter_found_and_supported", lambda: False)
    with pytest.raises(RuntimeError, match="needs aiter"):
        rocm_fp32_router_gemm._validate_inputs(x, w)
    assert not rocm_fp32_router_gemm.can_use_rocm_fp32_router_gemm(x, w)


# ---------------------------------------------------------------------------
# ROCm BF16x3 tier (fp32 router weights)
# ---------------------------------------------------------------------------
def _make_bf16x3_gate(monkeypatch, *, supported=True, **kwargs):
    """Build a gate with the ROCm bf16x3 platform check mocked."""
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm as rocm_bf16x3,
    )

    monkeypatch.setattr(rocm_bf16x3, "platform_supported", lambda: supported)
    kwargs.setdefault("params_dtype", torch.float32)
    return _make_gate(monkeypatch, is_rocm=True, **kwargs)


def test_rocm_bf16x3_enabled_for_fp32_weight(monkeypatch):
    gate = _make_bf16x3_gate(monkeypatch)
    assert gate.allow_rocm_bf16x3_router_gemm
    # Built by process_weights_after_loading, not lazily in forward().
    # Registered up front but still None, so named_buffers() skips it.
    assert gate._bf16x3_weight is None
    assert "_bf16x3_weight" in gate._buffers


def test_rocm_bf16x3_disabled_by_bias(monkeypatch):
    # torch.mm has no bias term.
    gate = _make_bf16x3_gate(monkeypatch, bias=True)
    assert not gate.allow_rocm_bf16x3_router_gemm


def test_rocm_bf16x3_disabled_for_bf16_weight(monkeypatch):
    # A bf16 weight belongs to the cuBLAS tier; there is nothing to split.
    gate = _make_bf16x3_gate(monkeypatch, params_dtype=torch.bfloat16)
    assert not gate.allow_rocm_bf16x3_router_gemm


def test_rocm_bf16x3_disabled_for_non_fp32_out_dtype(monkeypatch):
    gate = _make_bf16x3_gate(monkeypatch, out_dtype=torch.bfloat16)
    assert not gate.allow_rocm_bf16x3_router_gemm


def test_rocm_bf16x3_disabled_on_unsupported_arch(monkeypatch):
    # Only gfx950 and gfx1250 are benchmarked; gfx942 has a different
    # fp32:bf16 MFMA ratio.
    gate = _make_bf16x3_gate(monkeypatch, supported=False)
    assert not gate.allow_rocm_bf16x3_router_gemm
    assert not gate._rocm_bf16x3_weight_eligible


def test_rocm_bf16x3_no_split_built_when_tier_disabled(monkeypatch):
    """An ineligible out_dtype must not allocate a split that is never read;
    it is 1.5x the router weight on every layer."""
    gate = _make_bf16x3_gate(monkeypatch, out_dtype=torch.bfloat16)
    gate.quant_method.process_weights_after_loading(gate)
    assert gate._bf16x3_weight is None


def test_rocm_bf16x3_set_out_dtype_enables_tier(monkeypatch):
    gate = _make_bf16x3_gate(monkeypatch, out_dtype=None)
    assert not gate.allow_rocm_bf16x3_router_gemm
    gate.set_out_dtype(torch.float32)
    assert gate.allow_rocm_bf16x3_router_gemm


def test_rocm_bf16x3_dispatch_is_a_custom_op():
    """The num_tokens branch must stay opaque to Dynamo; see the op's impl."""
    assert hasattr(torch.ops.vllm, "rocm_bf16x3_router_gemm_dispatch")
    x = torch.zeros(8192, 6144, dtype=torch.bfloat16, device="meta")
    w = torch.zeros(128, 6144, dtype=torch.float32, device="meta")
    split = torch.zeros(3, 128, 6144, dtype=torch.bfloat16, device="meta")
    out = torch.ops.vllm.rocm_bf16x3_router_gemm_dispatch(x, w, split)
    assert out.shape == (8192, 128)
    assert out.dtype == torch.float32


def test_rocm_bf16x3_is_reachable_for_low_m_shapes(monkeypatch):
    """The gfx950 low-M fp32 tier claims these shapes too and returns
    unconditionally, so bf16x3 is only reachable if checked first."""
    gate = _make_bf16x3_gate(
        monkeypatch, input_size=6144, output_size=128, on_gfx950=True
    )
    assert gate.allow_fp32_router_gemm
    assert gate.allow_rocm_bf16x3_router_gemm

    source = inspect.getsource(type(gate).forward)
    assert source.index("allow_rocm_bf16x3_router_gemm") < source.index(
        "allow_fp32_router_gemm"
    )


@pytest.mark.parametrize(
    ("m", "has_aiter", "aiter_enabled", "path"),
    [
        (1, True, True, "aiter"),
        (32, True, True, "aiter"),
        (2047, True, True, "aiter"),
        (2048, True, True, "bf16x3"),
        (0, True, True, "linear"),
        (64, False, True, "linear"),
        (2048, False, True, "bf16x3"),
        (64, True, False, "linear"),
        (2047, True, False, "linear"),
        (2048, True, False, "bf16x3"),
    ],
)
def test_rocm_bf16x3_dispatch_uses_aiter_below_min_tokens(
    monkeypatch, m: int, has_aiter: bool, aiter_enabled: bool, path: str
) -> None:
    """Below MIN_TOKENS the dispatch runs AITER's gemm_a16w32 when AITER is
    enabled and the installed AITER has it; with no rows, without it, or with
    AITER disabled, the previous path."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm as rocm_bf16x3,
    )

    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: aiter_enabled)
    # The torch.mm path at MIN_TOKENS and above is gfx950 only.
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: True)

    calls: list[str] = []

    def fake(name):
        def run(x, *args):
            calls.append(name)
            return torch.zeros(x.shape[0], 128, dtype=torch.float32)

        return run

    aiter = fake("aiter") if has_aiter else None
    monkeypatch.setattr(gate_linear_mod, "_aiter_gemm_a16w32", lambda: aiter)
    monkeypatch.setattr(rocm_bf16x3, "bf16x3_router_gemm", fake("bf16x3"))
    x = torch.randn(m, 256, dtype=torch.bfloat16)
    w = torch.randn(128, 256, dtype=torch.float32)
    split = torch.zeros(3, 128, 256, dtype=torch.bfloat16)
    out = gate_linear_mod.rocm_bf16x3_router_gemm_dispatch_impl(x, w, split)
    assert out.shape == (m, 128) and out.dtype == torch.float32
    assert calls == ([] if path == "linear" else [path])


def test_rocm_bf16x3_dispatch_gfx1250_uses_aiter_at_every_m(monkeypatch) -> None:
    """gfx1250 has no measured torch.mm path: AITER's gemm_a16w32 serves
    MIN_TOKENS and above too."""
    import vllm.platforms.rocm as rocm_platform
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.router import (
        bf16x3_router_gemm_rocm as rocm_bf16x3,
    )

    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(rocm_platform, "on_gfx950", lambda: False)
    calls: list[str] = []

    def fake(name):
        def run(x, *args):
            calls.append(name)
            return torch.zeros(x.shape[0], 128, dtype=torch.float32)

        return run

    monkeypatch.setattr(gate_linear_mod, "_aiter_gemm_a16w32", lambda: fake("aiter"))
    monkeypatch.setattr(rocm_bf16x3, "bf16x3_router_gemm", fake("bf16x3"))
    w = torch.randn(128, 256, dtype=torch.float32)
    split = torch.zeros(3, 128, 256, dtype=torch.bfloat16)
    for m in (1, rocm_bf16x3.MIN_TOKENS, 4096):
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        gate_linear_mod.rocm_bf16x3_router_gemm_dispatch_impl(x, w, split)
    assert calls == ["aiter"] * 3
