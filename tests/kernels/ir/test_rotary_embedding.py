# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

import vllm.kernels  # noqa: F401
from tests.ir.ir_test_utils import assert_close, clone_args, supported_providers
from tests.kernels.utils import assert_rope_close
from vllm import ir
from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.platforms import current_platform

rope_native = ir.ops.rotary_embedding.impls["native"].impl_fn
rope_query_only_native = ir.ops.rotary_embedding_query_only.impls["native"].impl_fn

IS_GPGPU_DEVICE = current_platform.is_cuda_alike() or current_platform.is_xpu()
DEVICE = current_platform.device_type

HEAD_SIZES = [64, 128, 256]
N_TOKENS = [7, 83]


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _inputs(n_tokens, head_size, dtype, is_neox, rotary_dim=None):
    return ir.ops.rotary_embedding.generate_inputs(
        num_tokens=n_tokens,
        num_heads=8,
        num_kv_heads=2,
        head_size=head_size,
        rotary_dim=rotary_dim or head_size,
        dtype=dtype,
        is_neox=is_neox,
        device=current_platform.device_type,
    )


def _assert_inplace_matches_out_of_place(provider, actual, expected, args):
    """Compare the in-place and out-of-place (query, key) results bitwise. On ROCm the
    two vllm_c kernels may round differently, so each must instead be within one ulp
    of the exact rotation."""
    if not (current_platform.is_rocm() and provider == "vllm_c"):
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
        return
    positions, query, key, hs, cos_sin_cache, neox = args
    for out_q, out_k in (actual, expected):
        assert_rope_close(out_q, query, positions, cos_sin_cache, hs, neox)
        assert_rope_close(out_k, key, positions, cos_sin_cache, hs, neox)


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="vllm_c rotary kernel is CUDA/ROCm only",
)
def test_rotary_embedding_registration():
    expected = {
        "native": True,
        "vllm_c": True,
        "aiter": is_aiter_found_and_supported(),
    }
    actual = {
        provider: impl.supported
        for provider, impl in ir.ops.rotary_embedding.impls.items()
    }
    assert actual == expected
    assert {
        provider: impl.supported
        for provider, impl in ir.ops.rotary_embedding_query_only.impls.items()
    } == {"native": True, "vllm_c": True}


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize("key_present", [True, False])
def test_vllm_c_falls_back_for_cpu_tensors(key_present, default_vllm_config):
    with torch.device("cpu"):
        rope = RotaryEmbedding(64, 64, 16, 10000, True, torch.float32)
        positions = torch.arange(7)
        query = torch.randn(7, 128)
        key = torch.randn(7, 64) if key_present else None

    expected = rope.forward_static(
        positions, query, key, 64, 64, rope.cos_sin_cache, True
    )
    op = ir.ops.rotary_embedding if key_present else ir.ops.rotary_embedding_query_only
    with op.set_priority(["vllm_c", "native"]):
        actual = rope.forward_native(positions, query, key)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="AITER rotary is only available on ROCm",
)
@pytest.mark.parametrize(("head_size", "rotary_dim"), [(128, 64), (96, 96)])
def test_aiter_unsupported_shapes_fall_back(head_size, rotary_dim):
    """AITER's Triton RoPE needs full rotary and a power-of-2 head size (e.g.
    Phi-3-mini uses 96); other shapes must fall back instead of failing."""
    impl = ir.ops.rotary_embedding.impls["aiter"]
    if not impl.supported:
        pytest.skip("AITER rotary is not supported on this platform")

    args = _inputs(7, head_size, torch.bfloat16, True, rotary_dim=rotary_dim)
    assert not impl.supports_args(*args)

    expected = rope_native(*clone_args(args))
    with ir.ops.rotary_embedding.set_priority(["aiter", "vllm_c", "native"]):
        assert ir.ops.rotary_embedding.dispatch(*args).provider == "vllm_c"
        actual = ir.ops.rotary_embedding(*clone_args(args))
    assert_close(ir.ops.rotary_embedding, actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("n_tokens", N_TOKENS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.skipif(
    not IS_GPGPU_DEVICE,
    reason="Currently only kernels on CUDA, ROCm and XPU",
)
class TestRotaryEmbedding:
    @pytest.mark.parametrize("rotary_ratio", [1.0, 0.5])
    def test_native_matches_forward_static(
        self, dtype, n_tokens, head_size, is_neox, rotary_ratio
    ):
        rotary_dim = int(head_size * rotary_ratio)
        positions, query, key, hs, cos_sin_cache, neox = _inputs(
            n_tokens, head_size, dtype, is_neox, rotary_dim
        )

        q_ir, k_ir = rope_native(
            positions, query.clone(), key.clone(), hs, cos_sin_cache, neox
        )
        q_ref, k_ref = RotaryEmbedding.forward_static(
            positions, query.clone(), key.clone(), hs, rotary_dim, cos_sin_cache, neox
        )

        torch.testing.assert_close(q_ir, q_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(k_ir, k_ref, rtol=1e-3, atol=1e-3)

        q_only = rope_query_only_native(
            positions, query.clone(), hs, cos_sin_cache, neox
        )
        torch.testing.assert_close(q_only, q_ir, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize("provider", supported_providers(ir.ops.rotary_embedding))
    def test_impls_match_native(self, dtype, n_tokens, head_size, is_neox, provider):
        impl = ir.ops.rotary_embedding.impls[provider]
        args = _inputs(n_tokens, head_size, dtype, is_neox)
        if not impl.supports_args(*args):
            pytest.skip(f"{provider} does not support args")

        ref_q, ref_k = rope_native(*clone_args(args))
        out_q, out_k = impl.impl_fn(*clone_args(args))
        assert_close(ir.ops.rotary_embedding, out_q, ref_q)
        assert_close(ir.ops.rotary_embedding, out_k, ref_k)

        with ir.ops.rotary_embedding.set_priority([provider, "native"]):
            chosen = ir.ops.rotary_embedding.dispatch(*args).provider
            assert chosen == provider, (
                f"Dispatch chose the {chosen} provider, but {provider} was expected."
            )
            disp_q, disp_k = ir.ops.rotary_embedding(*clone_args(args))
        direct_q, direct_k = impl.impl_fn(*clone_args(args))
        _assert_inplace_matches_out_of_place(
            provider, (disp_q, disp_k), (direct_q, direct_k), args
        )

    @pytest.mark.parametrize("rotary_ratio", [1.0, 0.5])
    @pytest.mark.parametrize("provider", supported_providers(ir.ops.rotary_embedding))
    def test_functional_overload_matches_native(
        self, dtype, n_tokens, head_size, is_neox, provider, rotary_ratio
    ):
        """The functional path (used by Inductor lowering) leaves inputs intact."""
        impl = ir.ops.rotary_embedding.impls[provider]
        args = _inputs(
            n_tokens, head_size, dtype, is_neox, int(head_size * rotary_ratio)
        )
        if not impl.supports_args(*args):
            pytest.skip(f"{provider} does not support args")
        # Strided q/k views, as produced by splitting a fused qkv tensor.
        positions, query, key, hs, cos_sin_cache, neox = args
        qkv = torch.cat([query, key, key], dim=-1)
        q_view, k_view, _ = qkv.split(
            [query.shape[-1], key.shape[-1], key.shape[-1]], -1
        )
        qkv_before = qkv.clone()

        ref_q, ref_k = rope_native(*clone_args(args))
        out_q, out_k = impl.func_impl_fn(
            positions, q_view, k_view, hs, cos_sin_cache, neox
        )
        assert_close(ir.ops.rotary_embedding, out_q, ref_q)
        assert_close(ir.ops.rotary_embedding, out_k, ref_k)
        torch.testing.assert_close(qkv, qkv_before, rtol=0.0, atol=0.0)

    @pytest.mark.parametrize(
        "provider", supported_providers(ir.ops.rotary_embedding_query_only)
    )
    def test_query_only_impls_match_native(
        self, dtype, n_tokens, head_size, is_neox, provider
    ):
        positions, query, _, hs, cos_sin_cache, neox = _inputs(
            n_tokens, head_size, dtype, is_neox
        )
        args = (positions, query, hs, cos_sin_cache, neox)
        ref = rope_query_only_native(*clone_args(args))
        out = ir.ops.rotary_embedding_query_only.impls[provider].impl_fn(
            *clone_args(args)
        )
        assert_close(ir.ops.rotary_embedding_query_only, out, ref)

    def test_default_overload_not_inplace(self, dtype, n_tokens, head_size, is_neox):
        provider = "vllm_c"
        impl = ir.ops.rotary_embedding.impls[provider]
        if not impl.supported:
            pytest.skip(f"{provider} impl not supported on this platform")

        args = _inputs(n_tokens, head_size, dtype, is_neox)
        positions, query, key, hs, cos_sin_cache, neox = args
        q_default, k_default = query.clone(), key.clone()
        q_ptr, k_ptr = q_default.data_ptr(), k_default.data_ptr()

        with ir.ops.rotary_embedding.set_priority([provider, "native"]):
            out_q, out_k = ir.ops.rotary_embedding(
                positions, q_default, k_default, hs, cos_sin_cache, neox
            )

        assert out_q.data_ptr() != q_ptr
        assert out_k.data_ptr() != k_ptr
        torch.testing.assert_close(q_default, query, rtol=0.0, atol=0.0)
        torch.testing.assert_close(k_default, key, rtol=0.0, atol=0.0)

        q_inplace, k_inplace = query.clone(), key.clone()
        with ir.ops.rotary_embedding.set_priority([provider, "native"]):
            ip_q, ip_k = ir.ops.rotary_embedding.maybe_inplace(
                positions, q_inplace, k_inplace, hs, cos_sin_cache, neox
            )
        assert ip_q.data_ptr() == q_inplace.data_ptr()
        assert ip_k.data_ptr() == k_inplace.data_ptr()
        _assert_inplace_matches_out_of_place(
            provider, (ip_q, ip_k), (out_q, out_k), args
        )

    @pytest.mark.parametrize("provider", supported_providers(ir.ops.rotary_embedding))
    def test_torch_opcheck(self, dtype, n_tokens, head_size, is_neox, provider):
        if not ir.ops.rotary_embedding.impls[provider].supported:
            pytest.skip(f"{provider} impl not supported on this platform")

        args = _inputs(n_tokens, head_size, dtype, is_neox)
        with ir.ops.rotary_embedding.set_priority([provider, "native"]):
            torch.library.opcheck(torch.ops.vllm_ir.rotary_embedding.default, args)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@pytest.mark.parametrize("key_present", [True, False])
def test_forward_cuda_is_inplace_with_out_of_place_provider(
    key_present, default_vllm_config
):
    """forward_cuda mutates q/k even when dispatch picks a non-inplace impl."""
    rope = RotaryEmbedding(128, 128, 4096, 10000, True, torch.bfloat16).to(
        current_platform.device_type
    )
    positions, query, key, *_ = _inputs(7, 128, torch.bfloat16, True)
    expected = rope.forward_native(
        positions, query.clone(), key.clone() if key_present else None
    )
    key_arg = key.clone() if key_present else None
    query_arg = query.clone()
    with (
        ir.ops.rotary_embedding.set_priority(["native"]),
        ir.ops.rotary_embedding_query_only.set_priority(["native"]),
    ):
        out_q, out_k = rope.forward_cuda(positions, query_arg, key_arg)
    assert out_q is query_arg and out_k is key_arg
    torch.testing.assert_close(query_arg, expected[0])
    if key_present:
        torch.testing.assert_close(key_arg, expected[1])


@pytest.mark.skipif(not IS_GPGPU_DEVICE, reason="CUDA, ROCm and XPU only")
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("provider", supported_providers(ir.ops.rotary_embedding))
def test_functional_overload_per_head_strides(provider, is_neox):
    """Per-head q/k with different head strides (DeepSeek indexer layout)."""
    impl = ir.ops.rotary_embedding.impls[provider]
    n_tokens, n_heads, head_dim, rope_dim = 7, 4, 128, 64
    q_full = torch.randn(
        n_tokens, n_heads, head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    k_full = torch.randn(n_tokens, head_dim, dtype=torch.bfloat16, device=DEVICE)
    q_pe = q_full[..., :rope_dim]
    k_pe = k_full[:, :rope_dim].unsqueeze(1)
    _, _, _, _, cos_sin_cache, _ = _inputs(n_tokens, rope_dim, torch.bfloat16, True)
    positions = torch.randint(0, 4096, (n_tokens,), device=DEVICE)
    args = (positions, q_pe, k_pe, rope_dim, cos_sin_cache, is_neox)
    if not impl.supports_args(*args):
        pytest.skip(f"{provider} does not support args")
    q_before, k_before = q_full.clone(), k_full.clone()

    ref_q, ref_k = rope_native(*clone_args(args))
    out_q, out_k = impl.func_impl_fn(*args)
    assert out_q.shape == q_pe.shape and out_k.shape == k_pe.shape
    assert_close(ir.ops.rotary_embedding, out_q, ref_q)
    assert_close(ir.ops.rotary_embedding, out_k, ref_k)
    torch.testing.assert_close(q_full, q_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_full, k_before, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not IS_GPGPU_DEVICE, reason="CUDA, ROCm and XPU only")
@pytest.mark.parametrize("rotary_ratio", [1.0, 0.5])
@pytest.mark.parametrize(
    "provider", supported_providers(ir.ops.rotary_embedding_query_only)
)
def test_query_only_functional_overload(provider, rotary_ratio):
    impl = ir.ops.rotary_embedding_query_only.impls[provider]
    head_size = 128
    positions, query, key, hs, cos_sin_cache, neox = _inputs(
        13, head_size, torch.bfloat16, True, int(head_size * rotary_ratio)
    )
    qkv = torch.cat([query, key], dim=-1)
    q_view = qkv[:, : query.shape[-1]]
    qkv_before = qkv.clone()

    ref = rope_query_only_native(positions, query.clone(), hs, cos_sin_cache, neox)
    out = impl.func_impl_fn(positions, q_view, hs, cos_sin_cache, neox)
    assert_close(ir.ops.rotary_embedding_query_only, out, ref)
    torch.testing.assert_close(qkv, qkv_before, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("positions_shape", [(0,), (0, 4), (2, 0)])
def test_rotary_embedding_empty_batch(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    is_neox: bool,
    positions_shape: tuple[int, ...],
) -> None:
    """Empty (0-token) batches return empty tensors without reshape ambiguity errors."""
    from vllm.kernels.vllm_c import (
        rotary_embedding_functional,
        rotary_embedding_query_only_functional,
    )

    head_size = 64
    rotary_dim = 32
    num_heads, num_kv_heads = 8, 2
    target_device = DEVICE if IS_GPGPU_DEVICE else "cpu"
    _, _, _, _, cos_sin_cache, _ = ir.ops.rotary_embedding.generate_inputs(
        num_tokens=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        rotary_dim=rotary_dim,
        dtype=dtype,
        is_neox=is_neox,
        device=target_device,
    )
    positions = torch.empty(positions_shape, dtype=torch.int64, device=target_device)
    query = torch.empty(
        (*positions_shape, num_heads * head_size), dtype=dtype, device=target_device
    )
    key = torch.empty(
        (*positions_shape, num_kv_heads * head_size), dtype=dtype, device=target_device
    )

    q_static, k_static = RotaryEmbedding.forward_static(
        positions, query, key, head_size, rotary_dim, cos_sin_cache, is_neox
    )
    assert q_static.shape == query.shape and q_static.dtype == dtype
    assert k_static is not None and k_static.shape == key.shape

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

    with set_current_vllm_config(
        VllmConfig(device_config=DeviceConfig(device=target_device))
    ):
        rope = RotaryEmbedding(head_size, rotary_dim, 4096, 10000, is_neox, dtype).to(
            target_device
        )
    q_native_layer, k_native_layer = rope.forward_native(positions, query, key)
    assert q_native_layer.shape == query.shape
    assert k_native_layer is not None and k_native_layer.shape == key.shape
    q_only_layer, k_none_layer = rope.forward_native(positions, query, None)
    assert q_only_layer.shape == query.shape and k_none_layer is None

    out_q, out_k = rope_native(positions, query, key, head_size, cos_sin_cache, is_neox)
    assert out_q.shape == query.shape and out_k.shape == key.shape
    out_q_only = rope_query_only_native(
        positions, query, head_size, cos_sin_cache, is_neox
    )
    assert out_q_only.shape == query.shape

    # Also verify per-head strided layout (*positions_shape, num_heads, head_size).
    query_3d = torch.empty(
        (*positions_shape, num_heads, head_size), dtype=dtype, device=target_device
    )
    key_3d = torch.empty(
        (*positions_shape, num_kv_heads, head_size), dtype=dtype, device=target_device
    )
    out_q_3d, out_k_3d = rope_native(
        positions, query_3d, key_3d, head_size, cos_sin_cache, is_neox
    )
    assert out_q_3d.shape == query_3d.shape and out_k_3d.shape == key_3d.shape

    # Verify functional Inductor lowerings reshape 0-token tensors cleanly
    # before invoking the C++ out-of-place kernel.
    recorded_shapes: list[tuple[torch.Size, torch.Size | None]] = []

    def _stub_rotary_embedding_out(
        pos: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor | None,
        q_out: torch.Tensor,
        k_out: torch.Tensor | None,
        hs: int,
        cache: torch.Tensor,
        neox: bool,
    ) -> None:
        recorded_shapes.append((q.shape, None if k is None else k.shape))

    import vllm._custom_ops as custom_ops

    monkeypatch.setattr(
        custom_ops, "rotary_embedding_out", _stub_rotary_embedding_out, raising=False
    )
    func_q, func_k = rotary_embedding_functional(
        positions, query, key, head_size, cos_sin_cache, is_neox
    )
    assert func_q.shape == query.shape and func_k.shape == key.shape
    func_q_only = rotary_embedding_query_only_functional(
        positions, query_3d, head_size, cos_sin_cache, is_neox
    )
    assert func_q_only.shape == query_3d.shape
    assert recorded_shapes == [
        (
            torch.Size([0, num_heads, head_size]),
            torch.Size([0, num_kv_heads, head_size]),
        ),
        (torch.Size([0, num_heads, head_size]), None),
    ]


@pytest.mark.parametrize("positions_shape", [(0,), (3, 0)])
def test_multimodal_and_long_rope_empty_batch(
    positions_shape: tuple[int, ...],
) -> None:
    """Multimodal and scaled Python RoPE layers handle 0-token batches."""
    from types import SimpleNamespace

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding.bailing_mrope import (
        BailingMRotaryEmbedding,
    )
    from vllm.model_executor.layers.rotary_embedding.ernie45_vl_rope import (
        Ernie4_5_VLRotaryEmbedding,
    )
    from vllm.model_executor.layers.rotary_embedding.mrope import MRotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.phi3_long_rope_scaled_rope import (
        Phi3LongRoPEScaledRotaryEmbedding,
    )

    target_device = DEVICE if IS_GPGPU_DEVICE else "cpu"
    dtype = torch.float16
    head_size = 64
    num_heads, num_kv_heads = 4, 2
    positions = torch.empty(positions_shape, dtype=torch.int64, device=target_device)
    query = torch.empty((0, num_heads * head_size), dtype=dtype, device=target_device)
    key = torch.empty((0, num_kv_heads * head_size), dtype=dtype, device=target_device)

    vllm_cfg = VllmConfig(device_config=DeviceConfig(device=target_device))
    vllm_cfg.model_config = SimpleNamespace(max_model_len=256)  # type: ignore[assignment]
    with set_current_vllm_config(vllm_cfg):
        for interleaved in (False, True):
            mrope = MRotaryEmbedding(
                head_size,
                head_size,
                4096,
                10000,
                True,
                dtype,
                mrope_section=[8, 12, 12],
                mrope_interleaved=interleaved,
            ).to(target_device)
            mq, mk = mrope.forward_native(positions, query, key)
            assert mq.shape == query.shape and mk is not None and mk.shape == key.shape
            if len(positions_shape) == 1:
                tq, tk = mrope._forward_text_rope(positions, query, key)
                assert tq.shape == query.shape and tk.shape == key.shape

        bailing = BailingMRotaryEmbedding(
            head_size,
            head_size,
            4096,
            10000,
            True,
            dtype,
            mrope_section=[16, 8, 8],
        ).to(target_device)
        bq, bk = bailing.forward_native(positions, query, key)
        assert bq.shape == query.shape and bk is not None and bk.shape == key.shape

        ernie = Ernie4_5_VLRotaryEmbedding(
            head_size,
            head_size,
            4096,
            10000,
            True,
            dtype,
            mrope_section=[12, 12, 8],
            mrope_interleaved=False,
        ).to(target_device)
        eq, ek = ernie.forward_native(positions, query, key)
        assert eq.shape == query.shape and ek is not None and ek.shape == key.shape

        if len(positions_shape) == 1:
            phi3 = Phi3LongRoPEScaledRotaryEmbedding(
                head_size,
                head_size,
                256,
                512,
                10000,
                True,
                dtype,
                short_factor=[1.0] * (head_size // 2),
                long_factor=[1.0] * (head_size // 2),
            ).to(target_device)
            pq, pk = phi3.forward(positions, query, key)
            assert pq.shape == query.shape and pk is not None and pk.shape == key.shape


def test_rotary_embedding_torch_compile_dynamic_empty_batch() -> None:
    """Piecewise dynamic torch.compile handles non-empty followed by 0-token batches."""
    target_device = DEVICE if IS_GPGPU_DEVICE else "cpu"
    dtype = torch.float16
    head_size = 64
    num_heads, num_kv_heads = 8, 2
    _, _, _, _, cos_sin_cache, _ = ir.ops.rotary_embedding.generate_inputs(
        num_tokens=1,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        rotary_dim=head_size,
        dtype=dtype,
        is_neox=True,
        device=target_device,
    )
    compiled_rope = torch.compile(rope_native, dynamic=True)
    compiled_q_only = torch.compile(rope_query_only_native, dynamic=True)

    for n_tok in (7, 0):
        pos = torch.zeros((n_tok,), dtype=torch.int64, device=target_device)
        q = torch.zeros(
            (n_tok, num_heads * head_size), dtype=dtype, device=target_device
        )
        k = torch.zeros(
            (n_tok, num_kv_heads * head_size), dtype=dtype, device=target_device
        )
        out_q, out_k = compiled_rope(pos, q, k, head_size, cos_sin_cache, True)
        assert out_q.shape == q.shape and out_k.shape == k.shape
        out_q_only = compiled_q_only(pos, q, head_size, cos_sin_cache, True)
        assert out_q_only.shape == q.shape
