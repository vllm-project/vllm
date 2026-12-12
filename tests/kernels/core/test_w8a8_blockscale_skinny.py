# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm._custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    RocmGfx1151SkinnyFp8BlockScaledMMKernel,
    init_fp8_linear_kernel,
)
from vllm.model_executor.kernels.linear.fp8.aiter import (
    AiterFp8BlockLinearKernel,
)
from vllm.model_executor.kernels.linear.fp8.base import (
    Fp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8.rocm_gfx1151 import (
    _is_validated_shape_family,
    _select_native_launch_config,
    _supports_blockscale_shape,
)
from vllm.model_executor.kernels.linear.fp8.triton import TritonFp8BlockLinearKernel
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    create_fp8_quant_key,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm GPU required", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1151

pytestmark = pytest.mark.skipif(not on_gfx1151(), reason="gfx1151 only")
_ACTIVATION_GROUP_128 = GroupShape(1, 128)
_WEIGHT_GROUP_128 = GroupShape(128, 128)
_SMOKE_SHAPES = [
    (1, 512, 1024),
    (2, 1024, 2048),
    (3, 2176, 1152),
    (4, 2048, 4096),
    (4, 4096, 8192),
    (5, 3072, 4224),
    (6, 4096, 4096),
    (8, 8192, 4096),
]


def _fp8_dtype() -> torch.dtype:
    return current_platform.fp8_dtype()


def _make_case(m: int, n: int, k: int = 4096, pad_cols: int = 0):
    device = "cuda"
    fp8 = _fp8_dtype()

    # Keep values safely representable and avoid synthetic quant-path NaNs.
    a_f32 = torch.randn(m, k, device=device, dtype=torch.float32) * 0.1
    w_f32 = torch.randn(n, k, device=device, dtype=torch.float32) * 0.1

    # Explicitly build a block-scaled payload with the exact logical layouts
    # used by the single-weight design.
    a_scale = torch.rand(m, k // 128, device=device, dtype=torch.float32) * 0.05 + 0.01
    w_scale = (
        torch.rand(n // 128, k // 128, device=device, dtype=torch.float32) * 0.05 + 0.01
    )

    a_q = torch.clamp(a_f32 / a_scale.repeat_interleave(128, dim=1), -200.0, 200.0).to(
        fp8
    )
    w_q = torch.clamp(
        w_f32 / w_scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1),
        -200.0,
        200.0,
    ).to(fp8)

    weight = w_q.contiguous()
    if pad_cols:
        # Mirror _maybe_pad_fp8_weight in the real kpack-fix ROCm loader.
        # The returned [N,K] view retains the padded physical row pitch.
        weight = torch.nn.functional.pad(weight, (0, pad_cols))[:, :k]
        assert weight.shape == (n, k)
        assert weight.stride() == (k + pad_cols, 1)
        assert not weight.is_contiguous()

    return a_q.contiguous(), weight, a_scale.contiguous(), w_scale.contiguous()


def _make_block_config(
    n: int = 1536,
    k: int = 4096,
    out_dtype: torch.dtype = torch.bfloat16,
    activation_group_shape: GroupShape = _ACTIVATION_GROUP_128,
    weight_group_shape: GroupShape = _WEIGHT_GROUP_128,
) -> Fp8LinearLayerConfig:
    return Fp8LinearLayerConfig(
        activation_quant_key=create_fp8_quant_key(
            static=False, group_shape=activation_group_shape
        ),
        weight_quant_key=create_fp8_quant_key(
            static=True, group_shape=weight_group_shape
        ),
        input_dtype=torch.bfloat16,
        out_dtype=out_dtype,
        weight_shape=(n, k),
    )


def _blockscale_reference(
    a: torch.Tensor,
    w: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    a_dequant = a.float() * a_scale.repeat_interleave(128, dim=1)
    w_dequant = w.float() * w_scale.repeat_interleave(128, dim=0).repeat_interleave(
        128, dim=1
    )
    return (a_dequant @ w_dequant.t()).to(torch.bfloat16)


def _aiter_blockscale(
    a: torch.Tensor,
    w: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    return rocm_aiter_ops.triton_gemm_a8w8_blockscale(
        a, w, a_scale, w_scale, [128, 128], output_dtype=torch.bfloat16
    )


def _capture_graph_output(fn):
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        fn()
    torch.cuda.current_stream().wait_stream(warmup)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()

    graph.replay()
    torch.accelerator.synchronize()
    return graph, out


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize(
    "n", [512, 1024, 1536, 2048, 2176, 3072, 4096, 6144, 8192, 12288, 16384]
)
def test_wvsplitk_blockscale_matches_reference_on_padded_rows(
    m: int, n: int, pad_cols: int
):
    a, w, a_scale, w_scale = _make_case(m, n, pad_cols=pad_cols)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    ref = _blockscale_reference(a, w, a_scale, w_scale)
    got = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)

    torch.testing.assert_close(got, ref, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(got).all()
    # Both physically contiguous and production-padded native AITER layouts.
    assert w.stride() == (4096 + pad_cols, 1)
    assert a_scale.shape == (m, 32)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize("m", [1, 4, 5])
@pytest.mark.parametrize("n", [1536, 4096])
def test_wvsplitk_blockscale_matches_aiter_on_production_shapes(
    m: int, n: int, pad_cols: int
):
    a, w, a_scale, w_scale = _make_case(m, n, k=4096, pad_cols=pad_cols)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _aiter_blockscale(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()
    assert w.stride() == (4096 + pad_cols, 1)


@pytest.mark.parametrize("m", [1, 2, 4, 8])
@pytest.mark.parametrize("n", [1024, 2048, 4096, 8192])
@pytest.mark.parametrize("k", [1024, 2048, 4096, 8192])
def test_wvsplitk_blockscale_matches_reference_on_representative_shape_matrix(
    m: int, n: int, k: int
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=256)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _blockscale_reference(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()
    assert w.stride() == (k + 256, 1)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize("m,n,k", _SMOKE_SHAPES)
def test_wvsplitk_blockscale_matches_reference_on_representative_k_shapes(
    m: int, n: int, k: int, pad_cols: int
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _blockscale_reference(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()
    assert a_scale.shape == (m, k // 128)
    assert w_scale.shape == (n // 128, k // 128)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize("m", [4, 5])
def test_wvsplitk_blockscale_matches_aiter_on_recovered_exact_row(
    pad_cols: int, m: int
):
    a, w, a_scale, w_scale = _make_case(m, 4096, k=12288, pad_cols=pad_cols)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _aiter_blockscale(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()
    assert w.stride() == (12288 + pad_cols, 1)


@pytest.mark.parametrize(
    "m,n,k,waves,y_tile,k_waves,staging",
    [
        (4, 1536, 4096, 8, 2, 2, "preconverted-bf16"),
        (5, 4096, 8192, 8, 2, 2, "direct"),
        (4, 1536, 16384, 8, 2, 4, "direct"),
        (5, 4096, 12288, 16, 8, 4, "packed-fp8"),
    ],
)
def test_configured_splitk_kernel_matches_reference_on_diagnostic_shapes(
    m: int,
    n: int,
    k: int,
    waves: int,
    y_tile: int,
    k_waves: int,
    staging: str,
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=256)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _blockscale_reference(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScaleConfigured(
        w,
        a,
        a_scale,
        w_scale,
        cu,
        waves=waves,
        y_tile=y_tile,
        k_waves=k_waves,
        grid_size=cu,
        staging=staging,
        pipeline=False,
    )

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    "m,n,k,waves,y_tile,k_waves,staging",
    [
        (4, 1536, 4096, 16, 2, 1, "preconverted-bf16"),
        (5, 4096, 4096, 8, 2, 2, "preconverted-bf16"),
        (4, 1536, 8192, 8, 2, 2, "direct"),
    ],
)
def test_configured_pipeline_kernel_matches_reference_on_diagnostic_shapes(
    m: int,
    n: int,
    k: int,
    waves: int,
    y_tile: int,
    k_waves: int,
    staging: str,
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=256)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    expected = _blockscale_reference(a, w, a_scale, w_scale)
    actual = ops.wvSplitKQBlockScaleConfigured(
        w,
        a,
        a_scale,
        w_scale,
        cu,
        waves=waves,
        y_tile=y_tile,
        k_waves=k_waves,
        grid_size=cu,
        staging=staging,
        pipeline=True,
    )

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()


def test_native_auto_launch_respects_resources_across_production_shapes():
    props = torch.cuda.get_device_properties("cuda")
    for m in range(1, 9):
        for n in (512, 1024, 1536, 2048, 2176, 3072, 4096, 6144, 8192, 12288, 16384):
            for k in (1024, 2048, 4096, 6144, 8192, 12288, 16384):
                config = _select_native_launch_config(
                    m=m,
                    n=n,
                    k=k,
                    launch_budget=props.multi_processor_count,
                    lds_capacity=props.shared_memory_per_block,
                )
                waves = int(config["waves"])
                y_tile = int(config["y_tile"])
                k_waves = int(config["k_waves"])
                assert waves in (4, 8, 16)
                assert y_tile in (2, 4, 8)
                assert k_waves in (1, 2, 4)
                assert waves % k_waves == 0
                assert waves >= 8 or y_tile != 8
                assert n % y_tile == 0 and k // 128 >= k_waves
                assert 1 <= int(config["grid_size"]) <= props.multi_processor_count
                assert config["pipeline"] in (0, 1)
                staging_bytes = {
                    "direct": 0,
                    "packed-fp8": 1,
                    "preconverted-bf16": 2,
                }[str(config["staging"])]
                partial_bytes = waves * m * y_tile * 4 if k_waves > 1 else 0
                assert (
                    m * k * staging_bytes + partial_bytes
                    <= props.shared_memory_per_block
                )


@pytest.mark.parametrize("m", [0, 9, 16])
def test_select_native_launch_config_rejects_m_outside_native_capability(m: int):
    with pytest.raises(ValueError, match="1 <= M <= 8"):
        _select_native_launch_config(
            m=m, n=1536, k=4096, launch_budget=20, lds_capacity=65536
        )


@pytest.mark.parametrize("n,k", [(0, 4096), (1536, 0), (515, 4096), (1536, 1000)])
def test_select_native_launch_config_rejects_invalid_blockscale_shapes(n: int, k: int):
    with pytest.raises(RuntimeError, match="N and K must be positive multiples of 128"):
        _select_native_launch_config(
            m=5, n=n, k=k, launch_budget=20, lds_capacity=65536
        )


@pytest.mark.parametrize(
    "m,n,k,launch_budget,match",
    [
        (8, 1 << 29, 128, 20, "M\\*N"),
        (8, 128, 1 << 29, 20, "M\\*K"),
        (1, 1 << 20, 1 << 25, 20, "block scale count"),
        (1, 128, (1 << 31) - 128, 20, "K loop"),
        (1, 128, 128, (1 << 31) - 1, "persistent grid stride"),
        (1, 128, 128, 1 << 31, "launch budget"),
    ],
)
def test_native_metadata_rejects_int_index_overflow(
    m: int, n: int, k: int, launch_budget: int, match: str
):
    # The scalar metadata endpoint rejects these without allocating tensors.
    with pytest.raises(RuntimeError, match=match):
        _select_native_launch_config(
            m=m, n=n, k=k, launch_budget=launch_budget, lds_capacity=65536
        )


@pytest.mark.parametrize(
    "name,value,match",
    [
        ("waves", (1 << 32) + 16, "waves must"),
        ("y_tile", (1 << 32) + 2, "y_tile must"),
        ("k_waves", (1 << 32) + 1, "k_waves must"),
        ("grid_size", (1 << 32) + 1, "grid_size must"),
        ("staging_code", 1 << 32, "invalid skinny launch staging code"),
    ],
)
def test_configured_native_rejects_int64_launch_aliases(name, value, match):
    a, w, a_scale, w_scale = _make_case(1, 512, 1024)
    out = torch.empty((1, 512), device=a.device, dtype=torch.bfloat16)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count
    config = {"waves": 16, "y_tile": 2, "k_waves": 1, "grid_size": 1, "staging_code": 0}
    config[name] = value
    with pytest.raises(RuntimeError, match=match):
        torch.ops._rocm_C.wvSplitKQBlockScaleConfigured(
            w, a, a_scale, w_scale, out, cu, **config, pipeline=False
        )


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (1, 512, 1024),
        (4, 1536, 4096),
        (5, 4096, 6144),
        (4, 4096, 12288),
        (5, 4096, 12288),
        (5, 8192, 16384),
        (6, 1536, 4096),
        (7, 4096, 4096),
        (8, 4096, 4096),
        (6, 1536, 6144),
        (7, 1536, 6144),
        (8, 1536, 6144),
        (6, 4096, 8192),
        (7, 4096, 8192),
    ],
)
def test_native_auto_metadata_and_provider_agree(
    default_vllm_config, m: int, n: int, k: int, pad_cols: int
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    props = torch.cuda.get_device_properties(a.device)
    config = _select_native_launch_config(
        m=m,
        n=n,
        k=k,
        launch_budget=props.multi_processor_count,
        lds_capacity=props.shared_memory_per_block,
    )
    expected = ops.wvSplitKQBlockScale(
        w, a, a_scale, w_scale, props.multi_processor_count
    )
    configured = ops.wvSplitKQBlockScaleConfigured(
        w,
        a,
        a_scale,
        w_scale,
        props.multi_processor_count,
        waves=int(config["waves"]),
        y_tile=int(config["y_tile"]),
        k_waves=int(config["k_waves"]),
        grid_size=int(config["grid_size"]),
        staging=str(config["staging"]),
        pipeline=bool(config["pipeline"]),
    )
    with set_current_vllm_config(default_vllm_config):
        provider = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
            _make_block_config(n=n, k=k), fallback_type=TritonFp8BlockLinearKernel
        )
        actual = provider.apply_block_scaled_mm(a, w, a_scale, w_scale)
    torch.testing.assert_close(configured, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("m", [1, 4, 5])
@pytest.mark.parametrize("n", [1536, 4096])
def test_wvsplitk_blockscale_native_graph_replay_changes_inputs_on_production_shapes(
    m: int, n: int
):
    k = 4096
    pad_cols = 256
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    a_buf = a.clone()
    as_buf = a_scale.clone()

    graph, out = _capture_graph_output(
        lambda: ops.wvSplitKQBlockScale(w, a_buf, as_buf, w_scale, cu)
    )
    first = out.clone()

    a2, _, as2, _ = _make_case(m, n, k=k, pad_cols=pad_cols)
    a_buf.copy_(a2)
    as_buf.copy_(as2)
    graph.replay()
    second = out.clone()

    assert not torch.equal(first, second)
    ref2 = _blockscale_reference(a2, w, as2, w_scale)
    torch.testing.assert_close(second, ref2, rtol=7e-2, atol=1.5e-1)


@pytest.mark.parametrize(
    "m,k,expects_native,fallback_type",
    [
        (1, 4096, True, AiterFp8BlockLinearKernel),
        (4, 4096, True, AiterFp8BlockLinearKernel),
        (5, 4096, True, AiterFp8BlockLinearKernel),
        (6, 4096, True, AiterFp8BlockLinearKernel),
        (7, 4096, True, AiterFp8BlockLinearKernel),
        (8, 4096, True, AiterFp8BlockLinearKernel),
        (7, 8192, True, AiterFp8BlockLinearKernel),
        (8, 8192, False, AiterFp8BlockLinearKernel),
        (6, 12288, False, AiterFp8BlockLinearKernel),
        (9, 4096, False, AiterFp8BlockLinearKernel),
        pytest.param(8, 8192, True, TritonFp8BlockLinearKernel, id="generic_direct_M8"),
        pytest.param(
            6, 12288, True, TritonFp8BlockLinearKernel, id="generic_direct_M6"
        ),
        pytest.param(
            9, 4096, False, TritonFp8BlockLinearKernel, id="generic_fallback_M9"
        ),
    ],
)
@pytest.mark.parametrize("n", [1536, 4096])
def test_gfx1151_skinny_provider_graph_replay_preserves_dispatch_and_math(
    default_vllm_config,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    k: int,
    expects_native: bool,
    n: int,
    fallback_type,
):
    pad_cols = 256
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    layer = torch.nn.Module()
    layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
    layer.register_parameter(
        "weight_scale_inv", torch.nn.Parameter(w_scale, requires_grad=False)
    )
    kernel = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
        _make_block_config(n=n, k=k), fallback_type=fallback_type
    )
    kernel.process_weights_after_loading(layer)
    w = layer.weight
    w_scale = layer.weight_scale_inv
    a_buf = a.clone()
    as_buf = a_scale.clone()
    skinny_calls = []
    parent_calls = []

    original_skinny = ops.wvSplitKQBlockScale

    def traced_skinny(B, A, As, Bs, cu_count, **kwargs):
        assert B is w and Bs is w_scale
        skinny_calls.append((A.shape[0], B.shape[0]))
        return original_skinny(B, A, As, Bs, cu_count, **kwargs)

    original_parent = fallback_type.apply_block_scaled_mm
    baseline = original_parent(kernel._fallback, a_buf, w, as_buf, w_scale)

    def traced_parent(self, A, B, As, Bs):
        assert B is w and Bs is w_scale
        parent_calls.append((A.shape[0], B.shape[0]))
        return original_parent(self, A, B, As, Bs)

    monkeypatch.setattr(ops, "wvSplitKQBlockScale", traced_skinny)
    monkeypatch.setattr(fallback_type, "apply_block_scaled_mm", traced_parent)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        kernel.apply_block_scaled_mm(a_buf, w, as_buf, w_scale)
    torch.cuda.current_stream().wait_stream(warmup)
    torch.accelerator.synchronize()

    skinny_calls.clear()
    parent_calls.clear()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = kernel.apply_block_scaled_mm(a_buf, w, as_buf, w_scale)

    expected_skinny_calls = [(m, n)] if expects_native else []
    expected_parent_calls = [] if expects_native else [(m, n)]
    assert skinny_calls == expected_skinny_calls
    assert parent_calls == expected_parent_calls

    graph.replay()
    torch.accelerator.synchronize()
    first = out.clone()
    torch.testing.assert_close(first, baseline, rtol=3e-2, atol=3e-2)

    a2, _, as2, _ = _make_case(m, n, k=k, pad_cols=pad_cols)
    a_buf.copy_(a2)
    as_buf.copy_(as2)
    graph.replay()
    second = out.clone()

    assert not torch.equal(first, second)
    ref2 = _blockscale_reference(a2, w, as2, w_scale)
    torch.testing.assert_close(second, ref2, rtol=7e-2, atol=1.5e-1)


@pytest.mark.parametrize(
    "m,k,fallback_type",
    [
        (4, 4096, AiterFp8BlockLinearKernel),
        (6, 4096, AiterFp8BlockLinearKernel),
        pytest.param(8, 8192, TritonFp8BlockLinearKernel, id="generic_direct_compile"),
    ],
)
@pytest.mark.parametrize("unaligned", [False, True])
def test_gfx1151_skinny_torch_compile_preserves_original_fallback(
    default_vllm_config, m: int, k: int, fallback_type, unaligned: bool
):
    a, w, a_scale, w_scale = _make_case(m, 1536, k=k, pad_cols=256)
    if unaligned:
        storage = torch.empty(a.numel() + 1, dtype=a.dtype, device=a.device)
        unaligned_a = storage[1:].view_as(a)
        unaligned_a.copy_(a)
        a = unaligned_a
    config = _make_block_config(n=1536, k=k)
    with set_current_vllm_config(default_vllm_config):
        fallback = fallback_type(config)
        skinny = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
            config, fallback_type=fallback_type
        )
        compiled_fallback = torch.compile(
            fallback.apply_block_scaled_mm, backend="eager", fullgraph=True
        )
        compiled_skinny = torch.compile(
            skinny.apply_block_scaled_mm, backend="eager", fullgraph=True
        )
        expected = compiled_fallback(a, w, a_scale, w_scale)
        actual = compiled_skinny(a, w, a_scale, w_scale)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "m,k",
    [(4, 4096), (6, 4096), pytest.param(8, 8192, id="generic_direct_scale")],
)
def test_gfx1151_skinny_preserves_triton_fallback_scale_format(
    default_vllm_config,  # noqa: ARG001
    m: int,
    k: int,
):
    n = 1536
    a, weight, a_scale, _ = _make_case(m, n, k)
    scale = torch.full((n // 128, k // 128), 127, dtype=torch.uint8, device="cuda")
    scale = scale.view(torch.float8_e8m0fnu)

    def prepare(kernel):
        layer = torch.nn.Module()
        layer.register_parameter(
            "weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        layer.register_parameter(
            "weight_scale_inv", torch.nn.Parameter(scale, requires_grad=False)
        )
        kernel.process_weights_after_loading(layer)
        return layer.weight, layer.weight_scale_inv

    config = _make_block_config(n=n, k=k)
    fallback = TritonFp8BlockLinearKernel(config)
    skinny = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
        config, fallback_type=TritonFp8BlockLinearKernel
    )
    baseline_weight, baseline_scale = prepare(fallback)
    candidate_weight, candidate_scale = prepare(skinny)
    assert candidate_weight.stride() == baseline_weight.stride()
    assert candidate_scale.dtype == baseline_scale.dtype == torch.float8_e8m0fnu
    assert candidate_scale.data_ptr() == baseline_scale.data_ptr() == scale.data_ptr()
    assert not skinny._can_use_skinny_inputs(
        a, candidate_weight, a_scale, candidate_scale
    )
    baseline = fallback.apply_block_scaled_mm(
        a, baseline_weight, a_scale, baseline_scale
    )
    actual = skinny.apply_block_scaled_mm(a, candidate_weight, a_scale, candidate_scale)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    reference = _blockscale_reference(
        a, weight, a_scale, torch.ones_like(a_scale[:1]).expand(n // 128, -1)
    )
    torch.testing.assert_close(actual, reference, rtol=7e-2, atol=1.5e-1)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize(
    "m,n,k",
    [(1, 512, 1024), (6, 1536, 4096), (8, 3072, 4224), (4, 8192, 8192)],
)
def test_aiter_blockscale_matches_reference_on_representative_shapes(
    m: int, n: int, k: int, pad_cols: int
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    actual = _aiter_blockscale(a, w, a_scale, w_scale)
    expected = _blockscale_reference(a, w, a_scale, w_scale)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    "n,k,expected",
    [
        (1536, 4096, True),
        (512, 1024, True),
        (500, 4096, False),
        (1536, 1000, False),
        (0, 4096, False),
        (1536, 0, False),
    ],
)
def test_supports_blockscale_shape_matches_alignment_contract(
    n: int, k: int, expected: bool
):
    assert _supports_blockscale_shape(n, k) is expected


@pytest.mark.parametrize(
    "m,n,k,expected",
    [
        (0, 512, 1024, False),
        (1, 512, 1024, True),
        (5, 16384, 8192, True),
        (6, 1536, 4096, True),
        (6, 4096, 12288, True),
        (7, 1536, 4096, True),
        (8, 1536, 4096, True),
        (9, 1536, 4096, False),
        (1, 384, 4096, False),
        (1, 16512, 4096, False),
        (1, 500, 4096, False),
        (1, 512, 896, False),
        (1, 1536, 4096, True),
        (1, 1536, 8192, True),
        (1, 4096, 12288, True),
        (1, 4096, 1536, False),
        (4, 4096, 12288, True),
        (5, 4096, 12288, True),
        (5, 16384, 16384, True),
        (1, 512, 16512, False),
        (1, 512, 1000, False),
    ],
)
def test_validated_shape_family_covers_native_capability_not_resource_eligibility(
    m: int, n: int, k: int, expected: bool
):
    assert _is_validated_shape_family(m, n, k) is expected


@pytest.mark.parametrize(
    "n,k",
    [
        (512, 1024),
        (1536, 4096),
        (1536, 8192),
        (2048, 4096),
        (4096, 4096),
        (4096, 1024),
        (4096, 12288),
        (16384, 16384),
    ],
)
def test_gfx1151_skinny_can_implement_supported_runtime_shapes(
    monkeypatch: pytest.MonkeyPatch,
    n: int,
    k: int,
):
    with monkeypatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        rocm_aiter_ops.refresh_env_variables()
        supported, reason = RocmGfx1151SkinnyFp8BlockScaledMMKernel.can_implement(
            _make_block_config(n=n, k=k)
        )
    rocm_aiter_ops.refresh_env_variables()
    assert supported, reason


def test_gfx1151_skinny_can_implement_preserves_parent_fallback_rejections():
    config = _make_block_config(activation_group_shape=GroupShape(1, 64))
    parent_supported, parent_reason = AiterFp8BlockLinearKernel.can_implement(config)
    supported, reason = RocmGfx1151SkinnyFp8BlockScaledMMKernel.can_implement(config)

    assert not parent_supported
    assert not supported
    assert reason == parent_reason


@pytest.mark.parametrize(
    "config,match",
    [
        (_make_block_config(n=384), "validated gfx1151 skinny N/K region"),
        (_make_block_config(n=500), "positive multiples of 128"),
        (_make_block_config(n=16512), "validated gfx1151 skinny N/K region"),
        (_make_block_config(k=896), "validated gfx1151 skinny N/K region"),
        (_make_block_config(k=1000), "positive multiples of 128"),
        (_make_block_config(k=16512), "validated gfx1151 skinny N/K region"),
        (_make_block_config(k=1536), "validated gfx1151 skinny N/K region"),
        (_make_block_config(out_dtype=torch.float16), "bfloat16 output"),
        (
            _make_block_config(weight_group_shape=GroupShape(64, 128)),
            "128x128 weight blocks",
        ),
        (
            _make_block_config(activation_group_shape=GroupShape(1, 64)),
            "group_shape=(1,128)",
        ),
    ],
)
def test_gfx1151_skinny_can_implement_rejects_unsupported_configs(
    monkeypatch: pytest.MonkeyPatch, config: Fp8LinearLayerConfig, match: str
):
    with monkeypatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        rocm_aiter_ops.refresh_env_variables()
        supported, reason = RocmGfx1151SkinnyFp8BlockScaledMMKernel.can_implement(
            config
        )
    rocm_aiter_ops.refresh_env_variables()
    assert not supported
    assert reason is not None and match in reason


@pytest.mark.parametrize(
    "weight_shape,expect_skinny",
    [
        ((512, 1024), True),
        ((1536, 4096), True),
        ((1536, 8192), True),
        ((2048, 4096), True),
        ((4096, 4096), True),
        ((4096, 1024), True),
        ((4096, 12288), True),
        ((16384, 16384), True),
        ((4096, 1536), False),
        ((1536, 4224), False),
        ((3072, 4224), False),
        ((512, 896), False),
        ((500, 4096), False),
        ((16512, 4096), False),
    ],
)
def test_init_fp8_block_kernel_selects_generic_gfx1151_skinny(
    default_vllm_config,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    weight_shape: tuple[int, int],
    expect_skinny: bool,
):
    with monkeypatch.context() as m:
        m.setenv("VLLM_ROCM_USE_AITER", "1")
        m.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
        rocm_aiter_ops.refresh_env_variables()
        with set_current_vllm_config(default_vllm_config):
            kernel = init_fp8_linear_kernel(
                activation_quant_key=create_fp8_quant_key(
                    static=False, group_shape=_ACTIVATION_GROUP_128
                ),
                weight_quant_key=create_fp8_quant_key(
                    static=True, group_shape=_WEIGHT_GROUP_128
                ),
                input_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                weight_shape=weight_shape,
            )
    rocm_aiter_ops.refresh_env_variables()
    assert isinstance(kernel, RocmGfx1151SkinnyFp8BlockScaledMMKernel) is expect_skinny


@pytest.fixture
def rdna_aiter_enabled(monkeypatch):
    try:
        with monkeypatch.context() as environment:
            environment.setenv("VLLM_ROCM_USE_AITER", "1")
            environment.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
            environment.setenv("VLLM_DISABLED_KERNELS", "")
            rocm_aiter_ops.refresh_env_variables()
            yield
    finally:
        rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize(
    "backend,expected_type",
    [
        ("auto", RocmGfx1151SkinnyFp8BlockScaledMMKernel),
        ("aiter", AiterFp8BlockLinearKernel),
        ("triton", TritonFp8BlockLinearKernel),
    ],
)
def test_gfx1151_factory_backends_prepare_and_compute_real_blockscale(
    rdna_aiter_enabled, backend, expected_type
):
    with torch.random.fork_rng(devices=[torch.accelerator.current_device_index()]):
        torch.manual_seed(0)
        a, w, a_scale, w_scale = _make_case(6, 1536)
    config = VllmConfig(kernel_config=KernelConfig(linear_backend=backend))
    with set_current_vllm_config(config):
        kernel = init_fp8_linear_kernel(
            activation_quant_key=create_fp8_quant_key(
                static=False, group_shape=_ACTIVATION_GROUP_128
            ),
            weight_quant_key=create_fp8_quant_key(
                static=True, group_shape=_WEIGHT_GROUP_128
            ),
            input_dtype=torch.bfloat16,
            out_dtype=torch.bfloat16,
            weight_shape=w.shape,
        )
        assert type(kernel) is expected_type
        layer = torch.nn.Module()
        layer.register_parameter("weight", torch.nn.Parameter(w, requires_grad=False))
        layer.register_parameter(
            "weight_scale_inv", torch.nn.Parameter(w_scale, requires_grad=False)
        )
        kernel.process_weights_after_loading(layer)
        storage = (layer.weight.data_ptr(), layer.weight_scale_inv.data_ptr())
        actual = kernel.apply_block_scaled_mm(
            a, layer.weight, a_scale, layer.weight_scale_inv
        )
    expected = _blockscale_reference(a, layer.weight, a_scale, layer.weight_scale_inv)
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    assert storage == (layer.weight.data_ptr(), layer.weight_scale_inv.data_ptr())


@pytest.mark.parametrize(
    "m,n,k,e8m0_scales,fallback_type",
    [
        (6, 4096, 12288, False, AiterFp8BlockLinearKernel),
        (8, 1536, 8192, False, TritonFp8BlockLinearKernel),
        (6, 1536, 8192, True, TritonFp8BlockLinearKernel),
    ],
)
def test_gfx1151_factory_preserves_original_preparation_and_fallback(
    rdna_aiter_enabled, monkeypatch, m, n, k, e8m0_scales, fallback_type
):
    with torch.random.fork_rng(devices=[torch.accelerator.current_device_index()]):
        torch.manual_seed(0)
        a, w, a_scale, w_scale = _make_case(m, n, k=k)
    if e8m0_scales:
        w_scale = torch.full_like(w_scale, 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    outputs, layers = [], []
    config = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    for skinny_enabled in (False, True):
        disabled = (
            "" if skinny_enabled else RocmGfx1151SkinnyFp8BlockScaledMMKernel.__name__
        )
        with monkeypatch.context() as environment, set_current_vllm_config(config):
            environment.setenv("VLLM_DISABLED_KERNELS", disabled)
            kernel = init_fp8_linear_kernel(
                activation_quant_key=create_fp8_quant_key(
                    static=False, group_shape=_ACTIVATION_GROUP_128
                ),
                weight_quant_key=create_fp8_quant_key(
                    static=True, group_shape=_WEIGHT_GROUP_128
                ),
                input_dtype=torch.bfloat16,
                out_dtype=torch.bfloat16,
                weight_shape=w.shape,
            )
            if skinny_enabled:
                assert type(kernel) is RocmGfx1151SkinnyFp8BlockScaledMMKernel
                assert type(kernel._fallback) is fallback_type
                assert kernel.quant_fp8 is kernel._fallback.quant_fp8
            else:
                assert type(kernel) is fallback_type
            layer = torch.nn.Module()
            layer.register_parameter(
                "weight", torch.nn.Parameter(w.clone(), requires_grad=False)
            )
            layer.register_parameter(
                "weight_scale_inv",
                torch.nn.Parameter(w_scale.clone(), requires_grad=False),
            )
            scale_ptr = layer.weight_scale_inv.data_ptr()
            kernel.process_weights_after_loading(layer)
            if e8m0_scales:
                assert layer.weight_scale_inv.dtype == torch.float8_e8m0fnu
                assert layer.weight_scale_inv.data_ptr() == scale_ptr
            storage = (layer.weight.data_ptr(), layer.weight_scale_inv.data_ptr())
            outputs.append(
                kernel.apply_block_scaled_mm(
                    a, layer.weight, a_scale, layer.weight_scale_inv
                )
            )
            assert storage == (
                layer.weight.data_ptr(),
                layer.weight_scale_inv.data_ptr(),
            )
            layers.append(layer)
    assert layers[0].weight.stride() == layers[1].weight.stride()
    assert torch.equal(
        layers[0].weight.view(torch.uint8), layers[1].weight.view(torch.uint8)
    )
    assert torch.equal(
        layers[0].weight_scale_inv.view(torch.uint8),
        layers[1].weight_scale_inv.view(torch.uint8),
    )
    if e8m0_scales or fallback_type is AiterFp8BlockLinearKernel:
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
    else:
        torch.testing.assert_close(outputs[1], outputs[0], rtol=3e-2, atol=3e-2)
    assert torch.isfinite(outputs[1]).all()


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize(
    "m,n,k,should_use_native",
    [
        (1, 512, 1024, True),
        (1, 1536, 4096, True),
        (5, 1536, 4096, True),
        (5, 1536, 8192, True),
        (6, 1536, 4096, True),
        (7, 1536, 4096, True),
        (5, 4096, 4096, True),
        (6, 4096, 4096, True),
        (7, 4096, 4096, True),
        (8, 4096, 4096, True),
        (6, 1536, 6144, True),
        (7, 1536, 6144, True),
        (8, 1536, 6144, True),
        (6, 4096, 8192, True),
        (7, 4096, 8192, True),
        (8, 4096, 8192, False),
        (2, 4096, 12288, True),
        (4, 4096, 12288, True),
        (5, 4096, 12288, True),
        (6, 4096, 12288, False),
        (5, 16384, 16384, True),
        (6, 16384, 16384, False),
        (9, 1536, 4096, False),
    ],
)
def test_gfx1151_skinny_dispatches_added_m_with_aiter_fallback(
    default_vllm_config,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
    m: int,
    n: int,
    k: int,
    should_use_native: bool,
    pad_cols: int,
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)
    calls = []
    parent_calls = []

    def traced_skinny(B, A, As, Bs, cu_count, **kwargs):
        calls.append((A.shape[0], B.shape[0]))
        return torch.empty(
            (A.shape[0], B.shape[0]), dtype=torch.bfloat16, device=A.device
        )

    def traced_parent(self, A, B, As, Bs):
        parent_calls.append((A.shape[0], B.shape[0]))
        return torch.empty(
            (A.shape[0], B.shape[0]), dtype=torch.bfloat16, device=A.device
        )

    monkeypatch.setattr(ops, "wvSplitKQBlockScale", traced_skinny)
    monkeypatch.setattr(
        AiterFp8BlockLinearKernel, "apply_block_scaled_mm", traced_parent
    )
    kernel = RocmGfx1151SkinnyFp8BlockScaledMMKernel(_make_block_config(n=n, k=k))
    actual = kernel.apply_block_scaled_mm(
        A=a,
        B=w,
        As=a_scale,
        Bs=w_scale,
    )
    expected_calls = [(m, n)] if should_use_native else []
    assert calls == expected_calls
    expected_parent_calls = [] if should_use_native else [(m, n)]
    assert parent_calls == expected_parent_calls
    assert actual.shape == (m, n)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize(
    "m,n,k",
    [
        (6, 4096, 12288),
        (8, 4096, 8192),
        (9, 1536, 4096),
    ],
)
def test_gfx1151_skinny_provider_fallback_matches_aiter_on_runtime_fallback_shapes(
    default_vllm_config,  # noqa: ARG001
    m: int,
    n: int,
    k: int,
    pad_cols: int,
):
    a, w, a_scale, w_scale = _make_case(m, n, k=k, pad_cols=pad_cols)

    skinny_provider = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
        _make_block_config(n=n, k=k)
    )
    aiter_provider = AiterFp8BlockLinearKernel(_make_block_config(n=n, k=k))

    actual = skinny_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)
    expected = aiter_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)


@pytest.mark.parametrize(
    "m,k",
    [
        (6, 4096),
        (7, 8192),
        (8, 6144),
        pytest.param(8, 8192, id="generic_direct_first_M8"),
        pytest.param(6, 12288, id="generic_direct_first_M6"),
        pytest.param(7, 16384, id="generic_direct_first_M7"),
    ],
)
def test_gfx1151_skinny_first_cuda_call_initializes_added_m_admission(
    default_vllm_config, m: int, k: int
):
    a, w, a_scale, w_scale = _make_case(m, 1536, k=k, pad_cols=256)
    with set_current_vllm_config(default_vllm_config):
        kernel = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
            _make_block_config(n=1536, k=k), fallback_type=TritonFp8BlockLinearKernel
        )
        actual = kernel.apply_block_scaled_mm(a, w, a_scale, w_scale)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count
    expected = ops.wvSplitKQBlockScale(w, a, a_scale, w_scale, cu)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("pad_cols", [0, 256])
@pytest.mark.parametrize("m", [4, 5])
def test_gfx1151_skinny_recovered_long_k_matches_aiter(
    default_vllm_config,  # noqa: ARG001
    pad_cols: int,
    m: int,
):
    a, w, a_scale, w_scale = _make_case(m, 4096, k=12288, pad_cols=pad_cols)

    skinny_provider = RocmGfx1151SkinnyFp8BlockScaledMMKernel(
        _make_block_config(n=4096, k=12288)
    )
    aiter_provider = AiterFp8BlockLinearKernel(_make_block_config(n=4096, k=12288))

    actual = skinny_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)
    expected = aiter_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)

    torch.testing.assert_close(actual, expected, rtol=7e-2, atol=1.5e-1)
    graph, output = _capture_graph_output(
        lambda: skinny_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)
    )
    a.copy_(-a.float())
    a_scale.mul_(1.5)
    graph.replay()
    expected = aiter_provider.apply_block_scaled_mm(a, w, a_scale, w_scale)
    torch.testing.assert_close(output, expected, rtol=7e-2, atol=1.5e-1)


def test_plain_aiter_blockscale_kernel_never_calls_native_skinny(
    default_vllm_config,  # noqa: ARG001
    monkeypatch: pytest.MonkeyPatch,
):
    a, w, a_scale, w_scale = _make_case(1, 1536)
    calls = []

    def traced_skinny(*args):
        calls.append(args)
        raise AssertionError("plain AITER backend must not call native skinny")

    def traced_aiter(A, B, As, Bs, group_shape, output_dtype):
        return torch.empty(
            (A.shape[0], B.shape[0]), dtype=output_dtype, device=A.device
        )

    monkeypatch.setattr(ops, "wvSplitKQBlockScale", traced_skinny)
    monkeypatch.setattr(rocm_aiter_ops, "triton_gemm_a8w8_blockscale", traced_aiter)
    kernel = AiterFp8BlockLinearKernel(_make_block_config(n=1536))
    actual = kernel.apply_block_scaled_mm(A=a, B=w, As=a_scale, Bs=w_scale)
    assert calls == []
    assert actual.shape == (1, 1536)


@pytest.mark.parametrize("n", [1536, 4096])
def test_invalid_weight_layout_is_rejected(n: int):
    """HIP must reject unsupported strides, not misinterpret their bytes."""
    a, w, a_scale, w_scale = _make_case(1, n)
    cu = torch.cuda.get_device_properties(a.device).multi_processor_count

    # Unit K-stride is required for 16-byte weight vector loads.
    nonunit_k = torch.empty((n, 8192), device=w.device, dtype=w.dtype)[:, ::2]
    assert nonunit_k.shape == w.shape
    assert nonunit_k.stride(1) == 2
    with pytest.raises(RuntimeError, match="unit K stride"):
        ops.wvSplitKQBlockScale(nonunit_k, a, a_scale, w_scale, cu)

    # A row pitch smaller than K cannot describe valid non-overlapping rows.
    overlapping = torch.as_strided(w, (n, 4096), (4080, 1))
    with pytest.raises(RuntimeError, match="unit K stride"):
        ops.wvSplitKQBlockScale(overlapping, a, a_scale, w_scale, cu)

    # Non-vector-aligned row pitch is similarly unsupported.
    unaligned = torch.nn.functional.pad(w, (0, 1))[:, :4096]
    assert unaligned.stride() == (4097, 1)
    with pytest.raises(RuntimeError, match="unit K stride"):
        ops.wvSplitKQBlockScale(unaligned, a, a_scale, w_scale, cu)
