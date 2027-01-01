# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from pathlib import Path

import pytest
import torch

from vllm.models.minicpm5_moe.nvidia.attention import (
    _attention_gate_kernel,
    apply_attention_gate,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed


def _has_nvidia_triton_compiler() -> bool:
    if not HAS_TRITON or current_platform.is_rocm() or current_platform.is_xpu():
        return False
    from triton.backends import backends

    backend = backends.get("nvidia")
    if backend is None or backend.compiler is None:
        return False
    nvidia_dir = Path(inspect.getfile(backend.compiler)).resolve().parent
    return (nvidia_dir / "bin" / "ptxas").is_file() and (
        nvidia_dir / "lib" / "libdevice.10.bc"
    ).is_file()


requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="MiniCPM5 _attention_gate_kernel requires an NVIDIA CUDA device",
)
requires_nvidia_triton_compiler = pytest.mark.skipif(
    not _has_nvidia_triton_compiler(),
    reason="Requires Triton with the NVIDIA ptxas and libdevice compiler backend",
)

_TOLS = {
    torch.float16: (2e-3, 2e-3),
    torch.bfloat16: (1e-2, 1e-2),
}


def _make_interleaved_out_and_gate(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = num_heads * head_dim
    out = torch.randn(num_tokens, width, dtype=dtype, device=device)
    qkv = torch.randn(num_tokens, 2 * width + head_dim, dtype=dtype, device=device) * 3
    gate = qkv[:, : 2 * width].view(num_tokens, num_heads, 2 * head_dim)[..., head_dim:]
    return out, gate


@requires_nvidia_triton_compiler
def test_attention_gate_kernel_reuses_cubin_across_token_counts(tmp_path, monkeypatch):
    """_attention_gate_kernel must not specialize or recompile on N = out.numel()."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))

    n_idx = _attention_gate_kernel.arg_names.index("N")
    width = 8 * 64
    head_dim = 64
    base_constexprs = {
        "WIDTH": width,
        "HEAD_DIM": head_dim,
        "OUT_STRIDE_0": width,
        "OUT_STRIDE_1": 1,
        "GATE_STRIDE_0": 2 * width + head_dim,
        "GATE_STRIDE_1": 2 * head_dim,
        "GATE_STRIDE_2": 1,
        "BLOCK": 1024,
    }
    target = GPUTarget("cuda", 90, 32)

    for num_tokens in (1, 16, 37, 143):
        numel = num_tokens * width
        signature = {"OUT": "*bf16", "GATE": "*bf16", "RESULT": "*bf16"}
        constexprs = dict(base_constexprs)
        if n_idx in _attention_gate_kernel.constexprs:
            constexprs["N"] = numel
        else:
            signature["N"] = "i32"
        src = ASTSource(
            fn=_attention_gate_kernel,
            signature=signature,
            constexprs=constexprs,
        )
        triton_compile(src, target=target)

    cubins = list(tmp_path.rglob("*.cubin"))
    assert len(cubins) == 1, (
        f"Expected 1 compiled .cubin across distinct token counts, got {len(cubins)}"
    )
    assert n_idx not in _attention_gate_kernel.constexprs
    assert "N" in _attention_gate_kernel.do_not_specialize


@pytest.mark.parametrize("num_tokens", [0, 1, 17, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_apply_attention_gate_cpu_strided_fallback(num_tokens: int, dtype: torch.dtype):
    """CPU fallback handles strided interleaved gate views and empty batches."""
    set_random_seed(7)
    out, gate = _make_interleaved_out_and_gate(
        num_tokens, num_heads=8, head_dim=64, dtype=dtype, device="cpu"
    )
    if num_tokens > 0:
        assert not gate.is_contiguous()

    result = apply_attention_gate(out, gate)
    expected = out * gate.reshape(out.shape).sigmoid()
    torch.testing.assert_close(result, expected, atol=0.0, rtol=0.0)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_apply_attention_gate_cuda_correctness(dtype: torch.dtype):
    """CUDA kernel matches reference across non-power-of-2 token counts."""
    set_random_seed(7)
    atol, rtol = _TOLS[dtype]

    for num_tokens in (0, 1, 17, 64, 143, 519):
        out, gate = _make_interleaved_out_and_gate(
            num_tokens, num_heads=8, head_dim=64, dtype=dtype, device="cuda"
        )
        if num_tokens > 0:
            assert not gate.is_contiguous()

        result = apply_attention_gate(out, gate)
        expected = out * gate.reshape(out.shape).sigmoid()
        if num_tokens > 0:
            assert result.data_ptr() != out.data_ptr()
        torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)
