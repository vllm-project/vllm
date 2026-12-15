# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FLA l2norm Triton kernels, including inputs with > 2^31 elements."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops import l2norm as l2norm_mod
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)


def _skip_if_low_memory(need: int) -> None:
    torch.accelerator.empty_cache()
    free, _ = current_platform.mem_get_info()
    if free < need + (1 << 30):
        pytest.skip("not enough free device memory")


@torch.inference_mode()
@pytest.mark.parametrize(
    ("shape", "dtype", "use_default_fla_norm"),
    [
        ((33, 96), torch.bfloat16, 0),
        ((4, 8, 513), torch.float16, 0),
        ((17, 768), torch.bfloat16, 1),
        ((17, 768), torch.float32, 1),
    ],
)
def test_l2norm_fwd_accuracy(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    use_default_fla_norm: int,
) -> None:
    """Verify both `l2norm_fwd_kernel2` and `l2norm_fwd_kernel1` against fp32 ref."""
    monkeypatch.setattr(l2norm_mod, "USE_DEFAULT_FLA_NORM", use_default_fla_norm)
    device = torch.device(current_platform.device_type)
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(shape, device=device, generator=gen, dtype=dtype)
    actual = l2norm_fwd(x, eps=1e-6)
    xf = x.float()
    expected = (xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)
    atol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=atol)


@torch.inference_mode()
@pytest.mark.parametrize(
    ("num_rows", "dim", "use_default_fla_norm"),
    [
        # numel = 2^31 + 128 > INT32_MAX; exercises l2norm_fwd_kernel2
        (16_777_217, 128, 0),
        # numel = 2^31 + 1024 > INT32_MAX; exercises l2norm_fwd_kernel1 (D > 512)
        (2_097_153, 1024, 1),
    ],
)
def test_l2norm_fwd_int64_offsets(
    monkeypatch: pytest.MonkeyPatch,
    num_rows: int,
    dim: int,
    use_default_fla_norm: int,
) -> None:
    """Rows past element 2^31 must use int64 offsets without wrapping."""
    # Input and output tensors, both bf16.
    _skip_if_low_memory(num_rows * dim * 2 * 2)
    monkeypatch.setattr(l2norm_mod, "USE_DEFAULT_FLA_NORM", use_default_fla_norm)

    device = torch.device(current_platform.device_type)
    x = torch.ones((num_rows, dim), dtype=torch.bfloat16, device=device)
    tail = torch.linspace(0.5, 2.0, 4 * dim, dtype=torch.bfloat16, device=device)
    x[-4:, :] = tail.view(4, dim)

    y = l2norm_fwd(x, eps=1e-6)
    ref = l2norm_fwd(x[-4:].contiguous(), eps=1e-6)
    torch.testing.assert_close(y[-4:], ref, atol=0, rtol=0)

    del x, y, ref
    torch.accelerator.empty_cache()
