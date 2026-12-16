# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-FP8 norm-quant fusions of the AMD Qwen3.5 model: the Gemma norms and
the GDN gated norm quantize for an AITER block-FP8 consumer what its own input
quant would, and otherwise return the unquantized norm."""

import importlib.util

import pytest
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_rocm()
    and current_platform.supports_fp8()
    and not current_platform.is_fp8_fnuz()
    and importlib.util.find_spec("aiter") is not None
):
    pytest.skip("Requires ROCm + OCP FP8 + aiter", allow_module_level=True)

from vllm._aiter_ops import rocm_aiter_ops  # noqa: E402
from vllm.model_executor.layers.fusion.quant_activation import (  # noqa: E402
    QuantizedActivation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
)
from vllm.models.qwen3_5.amd.model import (  # noqa: E402
    Qwen3_5RMSNorm,
    _fused_gdn_gated_rms_norm,
)
from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (  # noqa: E402
    fused_gdn_gated_rms_norm,
)

HIDDEN = 5120
HEAD_DIM = 128


@pytest.fixture(autouse=True)
def enable_aiter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


class _Linear(torch.nn.Module):
    """A linear exposing an input quant key, as expose_input_quant_key does."""

    def __init__(self, k: int, key=kFp8Dynamic128Sym):
        super().__init__()
        self.input_size_per_partition = k
        if key is not None:
            self._input_quant_key = key


def _norm(n: int = HIDDEN) -> Qwen3_5RMSNorm:
    norm = Qwen3_5RMSNorm(n, eps=1e-6).to("cuda", torch.bfloat16)
    with torch.no_grad():
        norm.weight.normal_(0.0, 0.1)
    return norm


def _codes(t: torch.Tensor) -> torch.Tensor:
    """FP8 bytes as signed magnitudes in code steps (+0 == -0)."""
    b = t.view(torch.uint8).int()
    return torch.where(b >= 128, -(b & 0x7F), b)


@pytest.mark.parametrize("write_y", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 37, 512])
@torch.inference_mode()
def test_forward_fused_matches_norm_then_aiter_quant(num_tokens, write_y):
    norm = _norm()
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda")
    res = torch.randn_like(x)

    qa, y, res_out = norm.forward_fused(x, res, _Linear(HIDDEN), write_y=write_y)

    ref_y, ref_res = norm(x, res)
    ref_q, ref_s = rocm_aiter_ops.group_fp8_quant(ref_y, 128)
    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kFp8Dynamic128Sym
    assert qa.orig_shape == x.shape and qa.orig_dtype == x.dtype
    assert torch.equal(qa.data.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(qa.scale, ref_s.view(num_tokens, HIDDEN // 128))
    assert torch.equal(res_out, ref_res)
    if write_y:
        assert torch.equal(y, ref_y)
    else:
        assert y is None


@pytest.mark.parametrize(
    "case", ["no_linear", "no_key", "token_key", "lora", "k_unaligned", "fp16"]
)
@torch.inference_mode()
def test_forward_fused_falls_back_to_unquantized(case):
    n = 5000 if case == "k_unaligned" else HIDDEN
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    norm = _norm(n).to(dtype)
    x = torch.randn(4, n, dtype=dtype, device="cuda")
    res = torch.randn_like(x)
    linear: _Linear | None = {
        "no_linear": None,
        "no_key": _Linear(n, key=None),
        "token_key": _Linear(n, key=kFp8DynamicTokenSym),
    }.get(case, _Linear(n))
    if case == "lora":
        linear.requires_unquantized_input = True

    qa, y, res_out = norm.forward_fused(x, res, linear)

    ref_y, ref_res = norm(x, res)
    assert qa is None
    assert torch.equal(y, ref_y) and torch.equal(res_out, ref_res)


@torch.inference_mode()
def test_forward_fused_without_residual_or_with_deferred_allreduce():
    """The first layer's norm (no residual) has no fused-add kernel to quantize
    in; a norm that absorbs the TP all-reduce keeps doing that instead."""
    norm = _norm()
    x = torch.randn(4, HIDDEN, dtype=torch.bfloat16, device="cuda")

    qa, y, res_out = norm.forward_fused(x, None, _Linear(HIDDEN))
    assert qa is None and torch.equal(y, norm(x)) and res_out is x

    sentinel = (torch.empty(0), torch.empty(0))
    norm.reduce_inputs = True
    norm.forward_reduced = lambda x, residual: sentinel
    qa, *rest = norm.forward_fused(x, torch.randn_like(x), _Linear(HIDDEN))
    assert qa is None and tuple(rest) == sentinel


def _gdn_inputs(num_tokens: int, num_heads: int):
    g = torch.Generator(device="cuda").manual_seed(num_tokens + num_heads)
    qkv_width = 2 * (num_heads // 3) * HEAD_DIM + num_heads * HEAD_DIM
    qkvz = torch.randn(
        num_tokens,
        qkv_width + num_heads * HEAD_DIM,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    x = torch.randn(
        num_tokens,
        num_heads * HEAD_DIM,
        generator=g,
        dtype=torch.bfloat16,
        device="cuda",
    )
    weight = (torch.rand(HEAD_DIM, generator=g, device="cuda") + 0.5).to(torch.bfloat16)
    kwargs = dict(
        z=qkvz[:, qkv_width:],
        weight=weight,
        eps=1e-6,
        num_v_heads=num_heads,
        head_v_dim=HEAD_DIM,
        norm_before_gate=True,
        activation="silu",
    )
    return x, kwargs


# 48/24 value heads per rank: TP1/2 of Qwen3.6-27B.
@pytest.mark.parametrize("num_heads", [48, 24])
@pytest.mark.parametrize("num_tokens", [1, 37, 300])
@torch.inference_mode()
def test_gdn_gated_norm_quantizes_for_block_fp8_out_proj(num_tokens, num_heads):
    """Within one FP8 step of the bf16 gated norm followed by AITER's group
    quant: the fused kernel quantizes the fp32 norm output, not its bf16
    rounding."""
    x, kwargs = _gdn_inputs(num_tokens, num_heads)
    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, out=ref, **kwargs)
    ref_q, ref_s = rocm_aiter_ops.group_fp8_quant(ref, 128)

    out = x.clone()
    qa = _fused_gdn_gated_rms_norm(
        x=out, out=out, out_proj=_Linear(num_heads * HEAD_DIM), **kwargs
    )

    assert isinstance(qa, QuantizedActivation)
    assert qa.quant_key == kFp8Dynamic128Sym
    assert qa.orig_shape == x.shape and qa.orig_dtype == x.dtype
    assert qa.scale.shape == (num_tokens, num_heads) and qa.scale.is_contiguous()
    torch.testing.assert_close(
        qa.scale, ref_s.view(num_tokens, num_heads), rtol=2**-8, atol=0
    )
    dist = (_codes(qa.data) - _codes(ref_q)).abs()
    assert dist.max().item() <= 1
    assert (dist > 0).float().mean().item() <= 0.05
    # x is the input, not scratch space, on the quantized path.
    assert torch.equal(out, x)


@pytest.mark.parametrize("key", [None, kFp8DynamicTokenSym])
@torch.inference_mode()
def test_gdn_gated_norm_unquantized_for_other_out_proj(key):
    x, kwargs = _gdn_inputs(37, 48)
    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(x=x, out=ref, **kwargs)

    out = x.clone()
    got = _fused_gdn_gated_rms_norm(
        x=out, out=out, out_proj=_Linear(48 * HEAD_DIM, key=key), **kwargs
    )

    assert got is out
    assert torch.equal(got, ref)


@torch.inference_mode()
def test_gdn_gated_norm_quant_empty_batch():
    x, kwargs = _gdn_inputs(0, 48)
    qa = _fused_gdn_gated_rms_norm(
        x=x, out=x, out_proj=_Linear(48 * HEAD_DIM), **kwargs
    )
    assert isinstance(qa, QuantizedActivation)
    assert qa.data.shape == (0, 48 * HEAD_DIM) and qa.scale.shape == (0, 48)
