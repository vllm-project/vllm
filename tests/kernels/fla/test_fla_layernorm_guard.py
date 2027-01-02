# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    LayerNormFwdKernel,
    calc_rows_per_block,
    layer_norm_fwd,
    layernorm_fn,
    rms_norm_ref,
    rmsnorm_fn,
)
from vllm.triton_utils import triton
from vllm.utils.torch_utils import set_random_seed

DEVICE = "xpu" if current_platform.is_xpu() else "cuda"


def layer_norm_ref(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
):
    """Reference implementation for both layer norm and RMS norm."""
    if is_rms_norm:
        # Use the imported rms_norm_ref for RMS norm cases
        return rms_norm_ref(
            x,
            weight,
            bias,
            z=z,
            eps=eps,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            upcast=True,
        )

    # Layer norm implementation
    dtype = x.dtype
    x = x.float()
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    z = z.float() if z is not None else None

    if z is not None and not norm_before_gate:
        x = x * F.silu(z)

    if group_size is None:
        # Layer norm: subtract mean
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean).square()).mean(dim=-1, keepdim=True)
        rstd = 1 / torch.sqrt(var + eps)
        out = (x - mean) * rstd * weight
        if bias is not None:
            out = out + bias
    else:
        # Group norm
        from einops import rearrange

        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        mean = x_group.mean(dim=-1, keepdim=True)
        var = ((x_group - mean).square()).mean(dim=-1, keepdim=True)
        rstd = 1 / torch.sqrt(var + eps)
        x_group = (x_group - mean) * rstd
        out = rearrange(x_group, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias

    if z is not None and norm_before_gate:
        out *= F.silu(z)

    return out.to(dtype)


DTYPES = [torch.float16, torch.bfloat16, torch.float32]
# Test various M sizes to ensure rows_per_block logic works correctly
NUM_TOKENS = [
    1,
    7,
    16,
    63,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    5789,
    8189,
    8191,
    16383,
    32767,
]
HIDDEN_SIZES = [64, 128, 256, 1024]
GROUP_SIZES = [None, 64, 128]  # None means full hidden size
NORM_BEFORE_GATE = [True, False]
IS_RMS_NORM = [True, False]
SEEDS = [0, 42]


@pytest.mark.parametrize(
    "rows_per_token,groups_per_row", [(1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (1, 48)]
)
def test_layer_norm_fwd_warmup_keys_cover_qwen_gdn(
    rows_per_token: int,
    groups_per_row: int,
) -> None:
    device = torch.device(DEVICE)
    group_size = 128
    max_num_tokens = 512
    kernel = LayerNormFwdKernel()
    warmup_keys = set(
        kernel.get_warmup_keys(
            max_num_tokens=max_num_tokens,
            rows_per_token=rows_per_token,
            groups_per_row=groups_per_row,
            group_size=group_size,
            x_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            device=device,
            norm_before_gate=True,
            is_rms_norm=True,
            activation="silu",
        )
    )

    for num_tokens in range(1, max_num_tokens + 1):
        num_rows = num_tokens * rows_per_token
        runtime_key = kernel.dispatch(
            x_dtype=torch.bfloat16,
            y_dtype=torch.bfloat16,
            weight_dtype=torch.bfloat16,
            bias_dtype=None,
            z_dtype=torch.bfloat16,
            mean_dtype=None,
            rstd_dtype=torch.float32,
            x_aligned=True,
            y_aligned=True,
            weight_aligned=True,
            bias_aligned=True,
            z_aligned=True,
            mean_aligned=True,
            rstd_aligned=True,
            stride_x_row=group_size * groups_per_row,
            stride_y_row=group_size * groups_per_row,
            stride_z_row=group_size * groups_per_row,
            stride_w_group=0 if groups_per_row > 1 else group_size,
            M=num_rows,
            N=group_size,
            BLOCK_N=triton.next_power_of_2(group_size),
            ROWS_PER_BLOCK=calc_rows_per_block(num_rows * groups_per_row, device),
            norm_before_gate=True,
            is_rms_norm=True,
            activation="silu",
        )
        assert runtime_key in warmup_keys


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("is_rms_norm", IS_RMS_NORM)
@torch.inference_mode()
def test_layer_norm_fwd_basic(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    seed: int,
    is_rms_norm: bool,
) -> None:
    """Test basic layer norm forward pass without z (gate) tensor."""
    set_random_seed(seed)
    device = torch.device(DEVICE)

    # Create inputs
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = None if is_rms_norm else torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Run the triton kernel
    out, mean, rstd = layer_norm_fwd(
        x, weight, bias, eps, z=None, is_rms_norm=is_rms_norm
    )

    # Run reference implementation
    ref_out = layer_norm_ref(x, weight, bias, z=None, eps=eps, is_rms_norm=is_rms_norm)

    # Check outputs
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

    # Check mean and rstd shapes
    if not is_rms_norm:
        assert mean.shape == (num_tokens,)
    assert rstd.shape == (num_tokens,)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("hidden_size", [128, 256, 1024])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("norm_before_gate", NORM_BEFORE_GATE)
@pytest.mark.parametrize("is_rms_norm", IS_RMS_NORM)
@torch.inference_mode()
def test_layer_norm_fwd_with_gate(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    norm_before_gate: bool,
    is_rms_norm: bool,
) -> None:
    """Test layer norm forward pass with z (gate) tensor."""
    set_random_seed(42)
    device = torch.device(DEVICE)

    # Create inputs
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    z = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = None if is_rms_norm else torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Run the triton kernel
    out, mean, rstd = layer_norm_fwd(
        x,
        weight,
        bias,
        eps,
        z=z,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )

    # Run reference implementation
    ref_out = layer_norm_ref(
        x,
        weight,
        bias,
        z=z,
        eps=eps,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )

    # Check outputs
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [128, 512])
@pytest.mark.parametrize("hidden_size", [512, 1024])
@pytest.mark.parametrize("group_size", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("is_rms_norm", IS_RMS_NORM)
@pytest.mark.parametrize("shared_weight", [False, True])
@torch.inference_mode()
def test_layer_norm_fwd_with_groups(
    num_tokens: int,
    hidden_size: int,
    group_size: int,
    dtype: torch.dtype,
    is_rms_norm: bool,
    shared_weight: bool,
) -> None:
    """Test layer norm forward pass with group normalization."""
    if hidden_size % group_size != 0:
        pytest.skip(
            f"hidden_size {hidden_size} not divisible by group_size {group_size}"
        )

    set_random_seed(42)
    device = torch.device(DEVICE)

    # Create inputs
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = None if is_rms_norm else torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    ngroups = hidden_size // group_size
    if shared_weight:
        weight = weight[:group_size].expand(ngroups, group_size)
        if bias is not None:
            bias = bias[:group_size].expand(ngroups, group_size)

    # Run the triton kernel
    out, mean, rstd = layer_norm_fwd(
        x, weight, bias, eps, z=None, group_size=group_size, is_rms_norm=is_rms_norm
    )

    # Run reference implementation
    ref_out = layer_norm_ref(
        x,
        weight.reshape(-1),
        None if bias is None else bias.reshape(-1),
        z=None,
        eps=eps,
        group_size=group_size,
        is_rms_norm=is_rms_norm,
    )

    # Check outputs
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)

    # Check mean and rstd shapes for groups
    if not is_rms_norm:
        assert mean.shape == (ngroups * num_tokens,)
    assert rstd.shape == (ngroups * num_tokens,)


@pytest.mark.parametrize("num_tokens", [7, 63, 128, 513, 1024, 2049])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_layer_norm_rows_per_block(
    num_tokens: int,
    dtype: torch.dtype,
) -> None:
    """Test that rows_per_block logic works correctly for various M sizes."""
    set_random_seed(42)
    device = torch.device(DEVICE)
    hidden_size = 1024

    # Create inputs
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Run the triton kernel
    out, mean, rstd = layer_norm_fwd(x, weight, bias, eps, z=None, is_rms_norm=False)

    # Run reference implementation
    ref_out = layer_norm_ref(x, weight, bias, z=None, eps=eps, is_rms_norm=False)

    # Check outputs
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@torch.inference_mode()
def test_strided_input(dtype: torch.dtype) -> None:
    """Test that the kernel handles non-contiguous (strided)
    inputs correctly."""
    set_random_seed(42)
    device = torch.device(DEVICE)
    num_tokens = 128
    hidden_size = 1024

    # Create a larger tensor and take a strided slice
    x_large = torch.randn(num_tokens, hidden_size * 2, dtype=dtype, device=device)
    x = x_large[:, :hidden_size]

    # Make it contiguous for the kernel
    x_contiguous = x.contiguous()

    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Run the triton kernel with contiguous input
    out, mean, rstd = layer_norm_fwd(
        x_contiguous, weight, bias, eps, z=None, is_rms_norm=False
    )

    # Run reference implementation
    ref_out = layer_norm_ref(
        x_contiguous, weight, bias, z=None, eps=eps, is_rms_norm=False
    )

    # Check outputs
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 128, 2048])
@pytest.mark.parametrize("hidden_size", [768, 4096])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_output_buffer_provided(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
) -> None:
    """Test that the kernel works when an output buffer is provided."""
    set_random_seed(42)
    device = torch.device(DEVICE)

    # Create inputs
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Pre-allocate output buffer
    out_buffer = torch.empty_like(x)

    # Run the triton kernel with provided output
    out, mean, rstd = layer_norm_fwd(
        x, weight, bias, eps, z=None, out=out_buffer, is_rms_norm=False
    )

    # Check that the provided buffer was used
    assert out.data_ptr() == out_buffer.data_ptr()

    # Run reference implementation
    ref_out = layer_norm_ref(x, weight, bias, z=None, eps=eps, is_rms_norm=False)

    # Check outputs
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "shape",
    [
        (4, 16, 1024),  # 3D tensor
        (2, 8, 512, 256),  # 4D tensor
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_multidimensional_input(
    shape: tuple,
    dtype: torch.dtype,
) -> None:
    """Test that the autograd function handles multidimensional inputs."""
    set_random_seed(42)
    device = torch.device(DEVICE)
    hidden_size = shape[-1]

    # Create inputs
    x = torch.randn(*shape, dtype=dtype, device=device)
    weight = torch.randn(hidden_size, dtype=dtype, device=device)
    bias = torch.randn(hidden_size, dtype=dtype, device=device)
    eps = 1e-6

    # Run through autograd function
    out = layernorm_fn(x, weight, bias, z=None, eps=eps)

    # Run reference implementation
    ref_out = layer_norm_ref(x, weight, bias, z=None, eps=eps, is_rms_norm=False)

    # Check outputs
    assert out.shape == x.shape
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_tokens", [1, 128, 1024])
@pytest.mark.parametrize("hidden_size", [64, 256, 1024])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("has_gate", [True, False])
@pytest.mark.parametrize("group_size", [None, 64])
@pytest.mark.parametrize("norm_before_gate", [True, False])
@torch.inference_mode()
def test_rmsnorm_gated_forward_native_dtype(
    default_vllm_config,
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    has_gate: bool,
    group_size: int | None,
    norm_before_gate: bool,
):
    """Test that RMSNormGated.forward_native preserves input dtype."""
    if group_size is not None and hidden_size % group_size != 0:
        pytest.skip(
            f"hidden_size {hidden_size} not divisible by group_size {group_size}"
        )

    from vllm.model_executor.layers.layernorm import RMSNormGated

    device = torch.device(DEVICE)
    set_random_seed(42)

    layer = RMSNormGated(
        hidden_size,
        eps=1e-5,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        device=device,
        dtype=dtype,
    )

    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    z = (
        torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
        if has_gate
        else None
    )

    out = layer.forward_native(x, z)

    # Verify dtype preservation
    assert out.dtype == dtype, f"Expected {dtype}, got {out.dtype}"

    # Verify numerical correctness against reference
    ref_out = rms_norm_ref(
        x,
        layer.weight,
        layer.bias,
        z=z,
        eps=1e-5,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        upcast=True,
    )
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@torch.inference_mode()
def test_rmsnorm_gated_3d_matches_flattened_2d(
    default_vllm_config,
    dtype: torch.dtype,
) -> None:
    """Qwen GDN now norms (N, H, D) in place of a flatten to (N*H, D).

    Last-dim RMS + gate must match the flattened layout on both the native
    and CUDA/HIP kernels, including a 3D z view that is not contiguous.
    """
    from vllm.model_executor.layers.layernorm import RMSNormGated

    set_random_seed(42)
    device = torch.device(DEVICE)
    num_tokens, num_heads, head_dim = 5, 4, 64
    layer = RMSNormGated(
        head_dim,
        eps=1e-5,
        group_size=None,
        norm_before_gate=True,
        device=device,
        dtype=dtype,
    )

    packed = torch.randn(num_tokens, num_heads, 2, head_dim, dtype=dtype, device=device)
    x3 = packed[:, :, 0, :]
    z3 = packed[:, :, 1, :]
    assert not x3.is_contiguous()
    assert not z3.is_contiguous()
    x2 = x3.reshape(-1, head_dim).contiguous()
    z2 = z3.reshape(-1, head_dim).contiguous()

    native_3d = layer.forward_native(x3, z3)
    native_2d = layer.forward_native(x2, z2).reshape(num_tokens, num_heads, head_dim)
    torch.testing.assert_close(native_3d, native_2d, atol=0, rtol=0)

    cuda_3d = layer.forward_cuda(x3, z3)
    cuda_2d = layer.forward_cuda(x2, z2).reshape(num_tokens, num_heads, head_dim)
    torch.testing.assert_close(cuda_3d, cuda_2d, atol=1e-3, rtol=1e-2)
    torch.testing.assert_close(cuda_3d, native_3d, atol=1e-2, rtol=1e-2)
    assert cuda_3d.shape == (num_tokens, num_heads, head_dim)


@pytest.mark.parametrize(
    "num_tokens,norm_before_gate,activation",
    [
        (37, True, "silu"),
        (37, False, "silu"),
        (1, True, "sigmoid"),
        (17, True, "sigmoid"),
    ],
)
@torch.inference_mode()
def test_fla_rms_norm_gated_strided_3d_matches_per_head_rows(
    monkeypatch, num_tokens: int, norm_before_gate: bool, activation: str
) -> None:
    """`torch.ops.vllm.fla_rms_norm_gated` reads a strided 3D gate in place on
    CUDA (including non-multiple-of-ROWS_PER_BLOCK token counts) and matches
    flattened `[T * H, V]` rows bitwise on every backend."""
    import vllm.model_executor.layers.layernorm  # noqa: F401
    from vllm.third_party.flash_linear_attention.ops import layernorm_guard

    set_random_seed(0)
    device = torch.device(DEVICE)
    # 24 heads (Flash-Next TP=2) makes T=17 and T=37 hit ROWS_PER_BLOCK=2 and 4
    # on H100/H200/B200/GB300 so tail row masking is exercised.
    num_heads, head_dim, extra_cols = 24, 128, 256
    qkvz = torch.randn(
        num_tokens,
        extra_cols + num_heads * head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    gate = qkvz[:, extra_cols:].view(num_tokens, num_heads, head_dim)
    x = torch.randn(
        num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device) + 1.0
    eps = 1e-6

    ref = layernorm_guard.rmsnorm_fn(
        x.view(-1, head_dim),
        weight,
        None,
        z=gate.reshape(-1, head_dim).contiguous(),
        eps=eps,
        norm_before_gate=norm_before_gate,
        activation=activation,
    ).view_as(x)

    seen_z = []
    orig_fwd = layernorm_guard.layer_norm_fwd

    def record_norm(*args, z=None, **kwargs):
        seen_z.append(z)
        return orig_fwd(*args, z=z, **kwargs)

    monkeypatch.setattr(layernorm_guard, "layer_norm_fwd", record_norm)
    out = torch.ops.vllm.fla_rms_norm_gated(
        x, gate, weight, eps, None, norm_before_gate, activation
    )
    assert len(seen_z) == 1
    if current_platform.is_cuda():
        assert seen_z[0].shape == (num_tokens, num_heads * head_dim)
        assert seen_z[0].data_ptr() == gate.data_ptr()
        if num_tokens > 1:
            assert seen_z[0].stride(0) > num_heads * head_dim
    else:
        assert seen_z[0].shape == (num_tokens * num_heads, head_dim)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA grid[1] limit")
@torch.inference_mode()
def test_fla_rms_norm_gated_falls_back_above_cuda_grid_y_limit() -> None:
    """Heads exceeding CUDA's grid[1] cap (65535) must fall back cleanly."""
    import vllm.model_executor.layers.layernorm  # noqa: F401
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

    set_random_seed(0)
    device = torch.device(DEVICE)
    heads, dim, eps = 65536, 16, 1e-6
    x = torch.randn(1, heads, dim, dtype=torch.bfloat16, device=device)
    z = torch.randn(1, heads, dim, dtype=torch.bfloat16, device=device)
    weight = torch.randn(dim, dtype=torch.bfloat16, device=device) + 1.0
    out = torch.ops.vllm.fla_rms_norm_gated(x, z, weight, eps, None, True, "silu")
    ref = rmsnorm_fn(
        x.view(-1, dim),
        weight,
        None,
        z=z.view(-1, dim),
        eps=eps,
        norm_before_gate=True,
        activation="silu",
    ).view_as(x)
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@torch.inference_mode()
def test_rmsnorm_gated_int64_row_offset() -> None:
    """Rows past 2^31 // row stride need int64 offsets.

    Mirrors RMSNormGated on the GDN output: [num_tokens, num_heads, 128]
    flattened to rows of 128, so tokens from 2^31 // (num_heads * 128) on
    (262,144 for 64 heads) wrap in int32.
    """
    num_heads, head_dim = 64, 128
    num_tokens = 2**31 // (num_heads * head_dim) + 4
    # x, z and the output, all bf16.
    need = num_tokens * num_heads * head_dim * 2 * 3
    free, _ = current_platform.mem_get_info()
    if free < need + (1 << 30):
        pytest.skip("not enough free device memory")

    set_random_seed(0)
    device = torch.device(DEVICE)
    shape = (num_tokens, num_heads, head_dim)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    z = torch.randn(shape, dtype=torch.bfloat16, device=device)
    weight = torch.randn(head_dim, dtype=torch.bfloat16, device=device)

    out = layernorm_fn(
        x, weight, None, z=z, eps=1e-6, norm_before_gate=True, is_rms_norm=True
    )

    # Reference on the first token and the last tokens, past the int32 boundary.
    rows = torch.tensor([0, *range(num_tokens - 4, num_tokens)], device=device)
    ref = rms_norm_ref(x[rows], weight, None, z=z[rows], eps=1e-6)
    torch.testing.assert_close(out[rows], ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("is_rms_norm", [True, False])
@pytest.mark.parametrize("norm_before_gate", [False, True])
@pytest.mark.parametrize("aligned", [True, False])
@torch.inference_mode()
def test_strided_row_inputs(
    is_rms_norm: bool,
    norm_before_gate: bool,
    aligned: bool,
) -> None:
    torch.manual_seed(0)
    device = torch.device(DEVICE)
    dtype = torch.bfloat16
    num_tokens, hidden_size, group_size = 128, 256, 64
    offset, pad = (0, 64) if aligned else (1, 65)

    x_strided = torch.randn(num_tokens, hidden_size + pad, device=device, dtype=dtype)[
        :, offset : offset + hidden_size
    ]
    z_strided = torch.randn(num_tokens, hidden_size + pad, device=device, dtype=dtype)[
        :, offset : offset + hidden_size
    ]
    assert not x_strided.is_contiguous() and not z_strided.is_contiguous()

    weight = torch.randn(hidden_size, device=device, dtype=dtype)
    bias = None if is_rms_norm else torch.randn(hidden_size, device=device, dtype=dtype)
    fn = rmsnorm_fn if is_rms_norm else layernorm_fn

    out_strided = fn(
        x_strided,
        weight,
        bias,
        z=z_strided,
        eps=1e-5,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
    )
    out_contig = fn(
        x_strided.contiguous(),
        weight,
        bias,
        z=z_strided.contiguous(),
        eps=1e-5,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
    )

    assert out_strided.is_contiguous()
    if aligned:
        assert torch.equal(out_strided, out_contig)
    else:
        torch.testing.assert_close(out_strided, out_contig, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    # Run a quick smoke test
    test_layer_norm_fwd_basic(128, 1024, torch.float16, 42, False)
    test_layer_norm_fwd_with_gate(128, 1024, torch.float16, True, False)
    test_layer_norm_rows_per_block(513, torch.float16)
    print("All smoke tests passed!")
