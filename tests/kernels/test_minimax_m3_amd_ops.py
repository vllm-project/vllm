# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference-vs-optimized unit tests for the MiniMax-M3 AMD/ROCm fused kernels.

Each optimized kernel added for the ROCm port has a slow PyTorch reference; the
tests assert the two agree within tolerance:

  * Gemma RMSNorm (plain + fused-add-residual)  -> fp32 PyTorch normalize
  * Fused-add Gemma RMSNorm + MXFP8 epilogue     -> norm, then mxfp8_e4m3_quantize
                                                   (bitwise)
  * Fused-add Gemma RMSNorm + group-128 FP8      -> norm, then AITER group quant
                                                   (bitwise)
  * SwiGLU-OAI (split layout)                    -> fp32 PyTorch elementwise
  * Fused MXFP8 activation quant (Triton)        -> _mxfp8_e4m3_quantize_torch
  * Native MXFP8 linear (dot_scaled)             -> dequant-to-bf16 @ matmul
  * Native MXFP8 linear on the fused norm output -> norm, then the linear
                                                   (bitwise)
  * Native MXFP8 MoE (dot_scaled grouped GEMM)   -> dequant-to-bf16 MoE math
  * Strided K/V sparse-PA cache insert           -> contiguous-copy insert

The native MXFP8 GEMMs also guard the `dot_scaled` rhs-scale orientation: the
scale is loaded `[N, K//32]` and passed WITHOUT transpose; a stray `.T`
makes the shape `[K//32, N]` and Triton raises before producing output, so any
regression there fails these tests loudly.

Hardware scope: the whole module is ROCm-only (these are the AMD path; NVIDIA
uses the FlashInfer kernels). The norm/activation/quant kernels run on any ROCm
arch; the native MXFP8 `dot_scaled` linear/MoE tests are additionally gated to
CDNA4 gfx95x (`@requires_gfx950`) since gfx942 uses the BF16 emulation path.

Run:  pytest tests/kernels/test_minimax_m3_amd_ops.py -v
"""

import importlib.util

import pytest
import torch

from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("MiniMax-M3 AMD fused ops require ROCm.", allow_module_level=True)
if not torch.cuda.is_available():
    pytest.skip("Requires a GPU.", allow_module_level=True)

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (  # noqa: E402
    _mxfp8_e4m3_quantize_torch,
    _mxfp8_e4m3_quantize_triton,
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.models.minimax_m3.amd.model import (  # noqa: E402
    MiniMAXGemmaRMSNorm,
    MiniMaxM3MLP,
    _can_fuse_input_norm_mxfp8,
    _kv_insert_operand,
)
from vllm.models.minimax_m3.amd.ops import (  # noqa: E402
    gemma_fused_add_rmsnorm,
    gemma_fused_add_rmsnorm_fp8_group_quant,
    gemma_fused_add_rmsnorm_fp8_group_quant_and_bf16,
    gemma_fused_add_rmsnorm_mxfp8,
    gemma_fused_add_rmsnorm_mxfp8_and_bf16,
    gemma_rmsnorm,
    swiglu_oai_quantize_mxfp8,
    swiglu_oai_split,
)
from vllm.models.minimax_m3.amd.ops.gemma_rmsnorm import _num_warps  # noqa: E402

DEVICE = "cuda"
EPS = 1e-6


def _gcn_arch() -> str:
    try:
        return torch.cuda.get_device_properties(0).gcnArchName
    except Exception:  # pragma: no cover - no device / non-AMD
        return ""


# The pure-Triton norm/activation/quant kernels run on any ROCm arch (CDNA3
# gfx942 and CDNA4 gfx950). The native MXFP8 ``dot_scaled`` GEMMs (linear + MoE)
# use CDNA4 hardware microscaling and are gated to gfx95x in the source
# (``RocmDotScaledMxfp8LinearKernel.is_supported``; the MoE oracle routes gfx942
# to the BF16 emulation path instead) — so those tests are gfx950-only.
requires_gfx950 = pytest.mark.skipif(
    "gfx95" not in _gcn_arch(),
    reason="native MXFP8 dot_scaled is a CDNA4 (gfx95x) feature; "
    "gfx942 uses the BF16 emulation path instead.",
)


def _relerr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.float()
    b = b.float()
    return ((a - b).norm() / (b.norm() + 1e-8)).item()


# --------------------------------------------------------------------------- #
# Gemma RMSNorm
# --------------------------------------------------------------------------- #
def _ref_gemma_rmsnorm(x, w, eps, residual=None):
    orig_dtype = x.dtype
    xf = x.float()
    res_out = None
    if residual is not None:
        xf = xf + residual.float()
        res_out = xf.to(orig_dtype)
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xf = xf * (1.0 + w.float())
    out = xf.to(orig_dtype)
    return out if residual is None else (out, res_out)


@pytest.mark.parametrize("shape", [(1, 4096), (37, 6144), (128, 2048)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", [0, 1234])
@torch.inference_mode()
def test_gemma_rmsnorm(shape, dtype, seed):
    torch.manual_seed(seed)
    x = torch.randn(*shape, device=DEVICE, dtype=dtype)
    w = torch.randn(shape[-1], device=DEVICE, dtype=dtype) * 0.1
    got = gemma_rmsnorm(x, w, EPS)
    ref = _ref_gemma_rmsnorm(x, w, EPS)
    assert got.shape == x.shape
    assert _relerr(got, ref) < 5e-3


@pytest.mark.parametrize("shape", [(1, 6144), (64, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gemma_fused_add_rmsnorm(shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(*shape, device=DEVICE, dtype=dtype)
    res = torch.randn(*shape, device=DEVICE, dtype=dtype)
    w = torch.randn(shape[-1], device=DEVICE, dtype=dtype) * 0.1
    got_out, got_res = gemma_fused_add_rmsnorm(x, res, w, EPS)
    ref_out, ref_res = _ref_gemma_rmsnorm(x, w, EPS, residual=res)
    assert _relerr(got_out, ref_out) < 5e-3
    # residual_out is the pre-norm sum (x + res): bit-for-bit identical cast.
    assert torch.equal(got_res, ref_res)


@torch.inference_mode()
def test_gemma_rmsnorm_per_head_strided():
    """q_norm/k_norm normalize a non-contiguous `qkv.split` slice over head_dim."""
    torch.manual_seed(0)
    T, H, D, kv = 7, 48, 128, 8
    total = (H + 2 * kv) * D
    qkv = torch.randn(T, total, device=DEVICE, dtype=torch.bfloat16)
    q = qkv[..., : H * D]  # non-contiguous view (row stride == total)
    q_by_head = q.view(T, H, D)
    assert not q_by_head.is_contiguous()
    w = torch.randn(D, device=DEVICE, dtype=torch.bfloat16) * 0.1
    got = gemma_rmsnorm(q_by_head, w, EPS)
    ref = _ref_gemma_rmsnorm(q_by_head, w, EPS)
    assert got.shape == q_by_head.shape
    assert _relerr(got, ref) < 5e-3


def test_num_warps_monotonic():
    assert _num_warps(128) <= _num_warps(2048) <= _num_warps(8192)


def _mxfp8_edge_case_inputs(n: int, dtype: torch.dtype):
    """(x, residual, weight) whose normed output covers the MXFP8 block cases.

    Through the weight, every row gets a huge block (scale above 1.0), an
    all-zero block, and a tiny block (`1 + w == 2**-8`). Rows: 32 ordinary
    rows with a residual, then an all-zero row, a row of tiny values, a row
    whose first block dwarfs the rest, and a row of partly-zero blocks.
    """
    torch.manual_seed(0)
    w = torch.randn(n, device=DEVICE, dtype=dtype) * 0.1
    w[:32] = 300.0
    w[32:64] = -1.0 + 2**-8
    w[64:96] = -1.0

    ordinary = torch.randn(32, n, device=DEVICE, dtype=dtype)
    zero = torch.zeros(1, n, device=DEVICE, dtype=dtype)
    tiny = torch.full((1, n), torch.finfo(dtype).tiny * 16, device=DEVICE, dtype=dtype)
    dominated = torch.randn(1, n, device=DEVICE, dtype=dtype) * 1e-2
    dominated[:, :32] = 1e4
    partly_zero = torch.randn(1, n, device=DEVICE, dtype=dtype)
    partly_zero[:, ::2] = 0.0
    partly_zero[:, 128:192] = 0.0
    x = torch.cat([ordinary, zero, tiny, dominated, partly_zero])

    res = torch.zeros_like(x)
    res[:32] = torch.randn(32, n, device=DEVICE, dtype=dtype)
    return x, res, w


@pytest.mark.parametrize("n", [2048, 3072, 6144])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_mxfp8_bitwise_eq_unfused(n, dtype):
    """The MXFP8 epilogue writes the same values, E8M0 scales and residual as
    `gemma_fused_add_rmsnorm` followed by `mxfp8_e4m3_quantize`."""
    x, res, w = _mxfp8_edge_case_inputs(n, dtype)
    m = x.shape[0]
    # A leading batch dim is flattened into the quantized rows.
    x, res = x.unsqueeze(0), res.unsqueeze(0)

    got_q, got_scale, got_res = gemma_fused_add_rmsnorm_mxfp8(x, res, w, EPS)
    normed, ref_res = gemma_fused_add_rmsnorm(x, res, w, EPS)
    ref_q, ref_scale = mxfp8_e4m3_quantize(normed.reshape(m, n))

    assert got_q.shape == (m, n) and got_q.dtype == torch.float8_e4m3fn
    assert got_scale.shape == (m, n // 32) and got_scale.dtype == torch.uint8
    assert got_res.shape == x.shape
    # Both scale clamps are reached: E8M0 0 (all-zero/tiny) and above 1.0.
    assert (ref_scale == 0).any() and (ref_scale > 127).any()
    assert not ref_q.float().isnan().any()
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_scale, ref_scale)
    assert torch.equal(got_res, ref_res)


@pytest.mark.parametrize("n", [2048, 6144])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_mxfp8_and_bf16_bitwise_eq_unfused(n, dtype):
    """The variant that also stores the normed rows matches the unfused norm
    (bf16 output) and norm + `mxfp8_e4m3_quantize` (values, scales)."""
    x, res, w = _mxfp8_edge_case_inputs(n, dtype)
    m = x.shape[0]

    got_q, got_scale, got_normed, got_res = gemma_fused_add_rmsnorm_mxfp8_and_bf16(
        x, res, w, EPS
    )
    normed, ref_res = gemma_fused_add_rmsnorm(x, res, w, EPS)
    ref_q, ref_scale = mxfp8_e4m3_quantize(normed)

    assert got_normed.shape == x.shape and got_normed.dtype == dtype
    assert torch.equal(got_normed, normed)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_scale, ref_scale)
    assert torch.equal(got_res, ref_res)
    assert got_q.shape == (m, n)


requires_aiter = pytest.mark.skipif(
    importlib.util.find_spec("aiter") is None, reason="needs AITER"
)


def _aiter_group_fp8_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The quant of the unfused path: AITER's block-FP8 linear quantizes its
    bf16 input with QuantFP8, i.e. this."""
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.group_fp8_quant(x, 128)


# 5120: Qwen3.6-27B hidden size, not a power of two.
@requires_gfx950
@requires_aiter
@pytest.mark.parametrize("n", [2048, 5120, 6144])
@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_fp8_group_quant_bitwise_eq_unfused(n):
    """The group-128 FP8 epilogue writes the same values, row-major scales and
    residual as `gemma_fused_add_rmsnorm` followed by AITER's group quant."""
    x, res, w = _mxfp8_edge_case_inputs(n, torch.bfloat16)
    m = x.shape[0]
    # A leading batch dim is flattened into the quantized rows.
    x, res = x.unsqueeze(0), res.unsqueeze(0)

    got_q, got_scale, got_res = gemma_fused_add_rmsnorm_fp8_group_quant(x, res, w, EPS)
    normed, ref_res = gemma_fused_add_rmsnorm(x, res, w, EPS)
    ref_q, ref_scale = _aiter_group_fp8_quant(normed.reshape(m, n))

    assert got_q.shape == (m, n) and got_q.dtype == torch.float8_e4m3fn
    assert got_scale.shape == (m, n // 128) and got_scale.dtype == torch.float32
    assert got_scale.is_contiguous()
    assert got_res.shape == x.shape
    # All-zero groups reach the amax floor.
    assert (ref_q.float().view(m, -1, 128) == 0).all(-1).any()
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_scale, ref_scale.view(m, n // 128))
    assert torch.equal(got_res, ref_res)


@requires_gfx950
@requires_aiter
@pytest.mark.parametrize("n", [2048, 5120])
@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_fp8_group_quant_and_bf16_bitwise_eq_unfused(n):
    """The variant that also stores the normed rows matches the unfused norm
    (bf16 output) and norm + AITER's group quant (values, scales)."""
    x, res, w = _mxfp8_edge_case_inputs(n, torch.bfloat16)
    m = x.shape[0]

    got_q, got_scale, got_normed, got_res = (
        gemma_fused_add_rmsnorm_fp8_group_quant_and_bf16(x, res, w, EPS)
    )
    normed, ref_res = gemma_fused_add_rmsnorm(x, res, w, EPS)
    ref_q, ref_scale = _aiter_group_fp8_quant(normed)

    assert got_normed.shape == x.shape and got_normed.dtype == torch.bfloat16
    assert torch.equal(got_normed, normed)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_scale, ref_scale.view(m, n // 128))
    assert torch.equal(got_res, ref_res)


@pytest.mark.parametrize("return_normed", [True, False])
@pytest.mark.parametrize("tp_size", [1, 4])
@torch.inference_mode()
def test_allreduce_gemma_rms_norm_mxfp8(monkeypatch, tp_size, return_normed):
    """The fused post-attention norm equals all-reduce + norm + quant, and
    defers (None) to a fused all-reduce + norm kernel when one applies."""
    from vllm.model_executor.layers import fused_allreduce_gemma_rms_norm as far

    reduced_inputs = []

    def _fake_all_reduce(t):
        reduced_inputs.append(t)
        return t * 2  # distinguishable from the un-reduced partial

    monkeypatch.setattr(far, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(far, "tensor_model_parallel_all_reduce", _fake_all_reduce)
    monkeypatch.setattr(far, "_can_use_flashinfer", lambda *a: (False, 0))
    monkeypatch.setattr(far, "_can_use_aiter_fused_ar_rms", lambda *a: False)

    n, m = 6144, 37
    torch.manual_seed(0)
    x = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    norm = MiniMAXGemmaRMSNorm(n, eps=EPS).to(DEVICE, torch.bfloat16)
    norm.weight.data.normal_(0, 0.1)

    got = far.allreduce_gemma_rms_norm_mxfp8(x, res, norm, return_normed)
    assert got is not None
    x_q, x_scale, normed, res_out = got
    reduced = x * 2 if tp_size > 1 else x
    assert len(reduced_inputs) == (1 if tp_size > 1 else 0)
    ref_normed, ref_res = gemma_fused_add_rmsnorm(reduced, res, norm.weight, EPS)
    ref_q, ref_scale = mxfp8_e4m3_quantize(ref_normed)
    assert torch.equal(x_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(x_scale, ref_scale)
    assert torch.equal(res_out, ref_res)
    if return_normed:
        assert normed is not None and torch.equal(normed, ref_normed)
    else:
        assert normed is None

    # A fused all-reduce + norm kernel (no quant epilogue) keeps priority.
    if tp_size > 1:
        monkeypatch.setattr(far, "_can_use_aiter_fused_ar_rms", lambda *a: True)
        assert far.allreduce_gemma_rms_norm_mxfp8(x, res, norm, return_normed) is None


@requires_gfx950
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_shared_expert_gate_up_on_post_norm_quant(default_vllm_config):
    """gate_up_proj on the post-attention norm's MXFP8 output equals the
    unfused norm -> linear (shared expert gate_up shape, TP4)."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    n, k, m = 1536, 6144, 32
    layer, scheme = _quark_mxfp8_linear(n, k)
    assert _can_fuse_input_norm_mxfp8(layer)
    scheme.process_weights_after_loading(layer)
    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    w = torch.randn(k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    x_q, x_scale, normed, _ = gemma_fused_add_rmsnorm_mxfp8_and_bf16(x, res, w, EPS)
    qa = QuantizedActivation(x_q, x_scale, x.dtype, x.shape, kMxfp8Dynamic)
    assert torch.equal(
        scheme.apply_weights(layer, qa), scheme.apply_weights(layer, normed)
    )


@torch.inference_mode()
def test_mlp_prequant_handoff():
    """`set_prequant` replaces gate_up_proj's input only when the shared
    expert is called with the very tensor that was quantized, and only once."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    mlp = object.__new__(MiniMaxM3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.fuse_act_quant_mxfp8 = False
    seen = []

    def _gate_up(x):
        seen.append(x)
        return torch.zeros(4, 16, device=DEVICE, dtype=torch.bfloat16), None

    mlp.gate_up_proj = _gate_up
    mlp.down_proj = lambda x: (x, None)
    mlp.swiglu_alpha, mlp.swiglu_beta, mlp.swiglu_limit = 1.702, 1.0, 7.0

    x = torch.randn(4, 8, device=DEVICE, dtype=torch.bfloat16)
    other = x.clone()  # a different tensor than the one that was quantized
    qa = QuantizedActivation(
        x.to(torch.float8_e4m3fn),
        torch.zeros(4, 1, device=DEVICE, dtype=torch.uint8),
        x.dtype,
        x.shape,
        kMxfp8Dynamic,
    )
    mlp.set_prequant(x, qa)
    mlp(x)
    assert seen[-1] is qa
    mlp(x)  # consumed by the first forward
    assert seen[-1] is x
    mlp.set_prequant(x, qa)
    mlp(other)
    assert seen[-1] is other
    mlp(qa)  # a quantized input passes through untouched
    assert seen[-1] is qa


# --------------------------------------------------------------------------- #
# SwiGLU-OAI (split layout)
# --------------------------------------------------------------------------- #
def _ref_swiglu(gate_up, alpha, beta, limit):
    d = gate_up.shape[-1] // 2
    gate = gate_up[..., :d].float()
    up = gate_up[..., d:].float()
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return (gate * torch.sigmoid(alpha * gate) * (up + beta)).to(gate_up.dtype)


@pytest.mark.parametrize("m,inter", [(1, 768), (64, 1536), (128, 1024)])
@pytest.mark.parametrize("limit", [7.0, None])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_swiglu_oai_split(m, inter, limit, dtype):
    torch.manual_seed(0)
    gate_up = torch.randn(m, 2 * inter, device=DEVICE, dtype=dtype)
    got = swiglu_oai_split(gate_up, alpha=1.702, beta=1.0, limit=limit)
    ref = _ref_swiglu(gate_up, 1.702, 1.0, limit)
    assert got.shape == (m, inter)
    assert _relerr(got, ref) < 5e-3


@torch.inference_mode()
def test_swiglu_oai_row_offset_past_int32_boundary():
    """Check both SwiGLU-OAI kernels with strided rows past 2**31 and 2**32."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        MXFP8_SCALE_DTYPE,
        MXFP8_VALUE_DTYPE,
    )
    from vllm.models.minimax_m3.amd.ops.swiglu_oai import (
        _swiglu_oai_kernel,
        _swiglu_oai_quant_kernel,
    )
    from vllm.triton_utils import triton

    inter = 64
    stride_bf16 = (2**31 // 3) + 64
    stride_fp8 = (1 << 30) + 64
    need_bytes = max(4 * stride_fp8 + 256, 2 * (3 * stride_bf16 + 2 * inter))
    free, _ = torch.accelerator.get_memory_info()
    if free < need_bytes + (2 << 30):
        pytest.skip(f"needs {(need_bytes >> 30) + 2} GiB free VRAM for 2**31 boundary")

    torch.manual_seed(0)
    backing = torch.empty(need_bytes, device=DEVICE, dtype=torch.uint8)

    # 1) Input rows across 2**31 (rows 0..2 below, row 3 above) for both kernels.
    rows4 = torch.randn(4, 2 * inter, device=DEVICE, dtype=torch.bfloat16)
    gate_up = backing.view(torch.bfloat16).as_strided((4, 2 * inter), (stride_bf16, 1))
    assert gate_up.stride(0) * 2 < 2**31 < gate_up.stride(0) * 3
    gate_up.copy_(rows4)

    expected_act = _ref_swiglu(rows4, 1.702, 1.0, 7.0)
    got_split = swiglu_oai_split(gate_up, alpha=1.702, beta=1.0, limit=7.0)
    assert got_split.shape == (4, inter)
    assert _relerr(got_split, expected_act) < 5e-3

    fp8_max = float(torch.finfo(MXFP8_VALUE_DTYPE).max)
    tiny = float(torch.finfo(torch.float32).tiny)
    for block_m in (16, 64):
        expected_q, expected_s = swiglu_oai_quantize_mxfp8(
            rows4, alpha=1.702, beta=1.0, limit=7.0, block_m=block_m
        )
        aq = torch.empty((4, inter), dtype=MXFP8_VALUE_DTYPE, device=DEVICE)
        asc = torch.empty(
            (4, inter // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=DEVICE
        )
        _swiglu_oai_quant_kernel[(triton.cdiv(4, block_m), inter // MXFP8_BLOCK_SIZE)](
            gate_up,
            aq,
            asc,
            4,
            inter,
            gate_up.stride(0),
            gate_up.stride(1),
            aq.stride(0),
            aq.stride(1),
            asc.stride(0),
            asc.stride(1),
            1.702,
            1.0,
            7.0,
            HAS_LIMIT=True,
            BLOCK_M=block_m,
            FP8_MAX=fp8_max,
            TINY=tiny,
            num_warps=4,
        )
        assert torch.equal(asc, expected_s)
        assert torch.equal(aq, expected_q)

    # 2) Output rows across 2**31 (_swiglu_oai_kernel) and across both 2**31 and
    #    2**32 wrap-around aliasing (_swiglu_oai_quant_kernel).
    out_strided = backing.view(torch.bfloat16).as_strided((4, inter), (stride_bf16, 1))
    out_strided.zero_()
    _swiglu_oai_kernel[(4, 1)](
        rows4,
        out_strided,
        inter,
        rows4.stride(0),
        rows4.stride(1),
        out_strided.stride(0),
        out_strided.stride(1),
        1.702,
        1.0,
        7.0,
        HAS_LIMIT=True,
        BLOCK_I=256,
        num_warps=4,
    )
    assert torch.equal(out_strided, got_split)

    rows5 = torch.randn(5, 2 * inter, device=DEVICE, dtype=torch.bfloat16)
    aq_strided = backing.view(MXFP8_VALUE_DTYPE).as_strided((5, inter), (stride_fp8, 1))
    assert aq_strided.stride(0) * 1 < 2**31 < aq_strided.stride(0) * 2
    assert aq_strided.stride(0) * 4 > 2**32
    for block_m in (16, 64):
        expected_q5, expected_s5 = swiglu_oai_quantize_mxfp8(
            rows5, alpha=1.702, beta=1.0, limit=7.0, block_m=block_m
        )
        aq_strided.zero_()
        asc5 = torch.empty(
            (5, inter // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=DEVICE
        )
        _swiglu_oai_quant_kernel[(triton.cdiv(5, block_m), inter // MXFP8_BLOCK_SIZE)](
            rows5,
            aq_strided,
            asc5,
            5,
            inter,
            rows5.stride(0),
            rows5.stride(1),
            aq_strided.stride(0),
            aq_strided.stride(1),
            asc5.stride(0),
            asc5.stride(1),
            1.702,
            1.0,
            7.0,
            HAS_LIMIT=True,
            BLOCK_M=block_m,
            FP8_MAX=fp8_max,
            TINY=tiny,
            num_warps=4,
        )
        assert torch.equal(asc5, expected_s5)
        assert torch.equal(aq_strided, expected_q5)


@torch.inference_mode()
def test_swiglu_oai_quantize_mxfp8_uses_e4m3_range_for_scale():
    # Keep a small value in two MX blocks next to their maxima. The scale must
    # use E4M3's finite range (448), otherwise that value underflows to zero.
    # Keep the third block empty to cover the reference's finite tiny clamp.
    m, inter = 3, 96
    gate = torch.full((m, inter), 2.0, device=DEVICE, dtype=torch.float16)
    up = torch.full((m, inter), 2**-10, device=DEVICE, dtype=torch.float16)
    up[:, :64:32] = 1.0
    up[:, 64:] = 0.0
    gate_up = torch.cat((gate, up), dim=-1)

    got_q, got_s = swiglu_oai_quantize_mxfp8(gate_up, alpha=0.0, beta=0.0, limit=None)
    ref_q, ref_s = _mxfp8_e4m3_quantize_torch(up, is_sf_swizzled_layout=False)

    assert torch.equal(got_s, ref_s)
    assert torch.equal(got_q, ref_q)


@pytest.mark.parametrize("m", [1, 8, 32, 128, 192])
@pytest.mark.parametrize("inter", [768, 3072])
@pytest.mark.parametrize("block_m", [8, 16, 64])
@torch.inference_mode()
def test_swiglu_oai_quantize_mxfp8_vs_unfused(m, inter, block_m):
    """Fused swiglu + quant against swiglu -> bf16 -> quant. It skips the bf16
    rounding of the activation, so a few E4M3 codes (and, rarely, a block scale)
    differ; against the fp32 activation it is at least as accurate."""
    torch.manual_seed(m + inter)
    gate_up = (torch.randn(m, 2 * inter, device=DEVICE) * 8).to(torch.bfloat16)
    alpha, beta, limit = 1.702, 1.0, 7.0

    got_q, got_s = swiglu_oai_quantize_mxfp8(
        gate_up, alpha, beta, limit, block_m=block_m
    )
    act_bf16 = swiglu_oai_split(gate_up, alpha, beta, limit)
    ref_q, ref_s = mxfp8_e4m3_quantize(act_bf16)
    assert got_q.shape == ref_q.shape and got_s.shape == ref_s.shape

    assert (got_s != ref_s).float().mean().item() < 1e-3
    assert (got_q.view(torch.uint8) != ref_q.view(torch.uint8)).float().mean() < 0.05

    act_f32 = _ref_swiglu(gate_up.float(), alpha, beta, limit).float()
    got_err = _relerr(dequant_mxfp8_to_bf16(got_q, got_s), act_f32)
    ref_err = _relerr(dequant_mxfp8_to_bf16(ref_q, ref_s), act_f32)
    assert got_err <= ref_err * 1.001 + 1e-6


@requires_gfx950
@pytest.mark.parametrize("m", [1, 8, 16, 17, 32, 128])
@pytest.mark.parametrize("n,k", [(6144, 768), (6144, 3072)])  # shared expert, dense
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_mlp_down_proj_on_swiglu_quant(default_vllm_config, m, n, k):
    """down_proj on the fused swiglu + quant output stays within MXFP8 quant
    noise of the unfused swiglu -> linear, and the fused-quant GEMM keeps its
    own path where it already quantizes in-kernel (M <= 16, K <= 1024)."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    layer, scheme = _quark_mxfp8_linear(n, k)
    assert _can_fuse_input_norm_mxfp8(layer)
    scheme.process_weights_after_loading(layer)
    mlp = object.__new__(MiniMaxM3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.down_proj = layer
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )

    in_gemm = mlp._down_proj_quantizes_in_gemm(m)
    triton = isinstance(scheme.ocp_mx_linear, RocmDotScaledMxfp8LinearKernel)
    assert in_gemm == (triton and m <= 16 and k <= 1024)

    gate_up = (torch.randn(m, 2 * k, device=DEVICE) * 4).to(torch.bfloat16)
    act = swiglu_oai_split(gate_up, 1.702, 1.0, 7.0)
    act_q, act_s = swiglu_oai_quantize_mxfp8(gate_up, 1.702, 1.0, 7.0, block_m=16)
    qa = QuantizedActivation(act_q, act_s, act.dtype, act.shape, kMxfp8Dynamic)
    got = scheme.apply_weights(layer, qa)
    ref = scheme.apply_weights(layer, act)
    assert got.shape == ref.shape == (m, n)
    assert _relerr(got, ref) < 3e-2


# --------------------------------------------------------------------------- #
# Fused MXFP8 activation quant (Triton vs torch reference)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(64, 4096), (1, 6144), (333, 2048)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_mxfp8_quant_triton_matches_torch(shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(*shape, device=DEVICE, dtype=dtype)
    xq_t, s_t = _mxfp8_e4m3_quantize_torch(x, is_sf_swizzled_layout=False)
    xq_k, s_k = _mxfp8_e4m3_quantize_triton(x)
    assert s_k.shape == s_t.shape == (shape[0], shape[1] // 32)
    # Both paths use the E4M3-aware scale calculation; allow a 1-step
    # difference at exact powers of two due to floating-point rounding.
    assert (s_k.int() - s_t.int()).abs().max().item() <= 1
    # Dequantized values agree to fp8 granularity.
    deq_t = dequant_mxfp8_to_bf16(xq_t, s_t)
    deq_k = dequant_mxfp8_to_bf16(xq_k, s_k)
    assert _relerr(deq_k, deq_t) < 1e-2


# --------------------------------------------------------------------------- #
# Native MXFP8 linear (dot_scaled) vs dequant-to-bf16 matmul
# --------------------------------------------------------------------------- #
@requires_gfx950
@pytest.mark.parametrize("m,n,k", [(64, 256, 128), (37, 512, 256), (1, 6144, 4096)])
@torch.inference_mode()
def test_mxfp8_native_linear(m, n, k):
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        _mxfp8_dot_scaled_linear,
    )

    torch.manual_seed(0)
    w_bf16 = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(w_bf16, is_sf_swizzled_layout=False)
    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16) * 0.5

    got = _mxfp8_dot_scaled_linear(x, w_fp8, w_scale)
    # Reference: consume the SAME quantized weights (isolates activation-quant
    # noise) -> dequant to bf16, plain matmul.
    w_deq = dequant_mxfp8_to_bf16(w_fp8, w_scale)
    ref = torch.nn.functional.linear(x, w_deq).to(x.dtype)
    assert got.shape == (m, n)
    # Only the activation is re-quantized inside the kernel -> small MX noise.
    assert _relerr(got, ref) < 5e-2


# --------------------------------------------------------------------------- #
# Native MXFP8 MoE (dot_scaled grouped GEMM) vs dequant-to-bf16 MoE math
# --------------------------------------------------------------------------- #
def _ref_moe(x, w13, w2, topk_weights, topk_ids, alpha, beta, limit):
    T, H = x.shape
    inter = w2.shape[-1]
    top_k = topk_ids.shape[1]
    out = torch.zeros(T, H, device=x.device, dtype=torch.float32)
    for t in range(T):
        for j in range(top_k):
            e = int(topk_ids[t, j].item())
            g1 = x[t].float() @ w13[e].float().T  # [2I]
            gate = g1[:inter]
            up = g1[inter:]
            if limit is not None:
                gate = gate.clamp(max=limit)
                up = up.clamp(min=-limit, max=limit)
            act = gate * torch.sigmoid(alpha * gate) * (up + beta)
            g2 = act @ w2[e].float().T  # [H]
            out[t] += topk_weights[t, j].float() * g2
    return out.to(x.dtype)


@requires_gfx950
@pytest.mark.parametrize(
    "T,H,inter,E,top_k", [(8, 256, 512, 8, 2), (1, 512, 256, 16, 4)]
)
@torch.inference_mode()
def test_mxfp8_native_moe(T, H, inter, E, top_k):
    from vllm.model_executor.layers.fused_moe.experts.mxfp8_native_moe import (
        fused_moe_mxfp8_native,
    )

    torch.manual_seed(0)
    alpha, beta, limit = 1.702, 1.0, 7.0
    w13_bf16 = torch.randn(E, 2 * inter, H, device=DEVICE, dtype=torch.bfloat16) * 0.1
    w2_bf16 = torch.randn(E, H, inter, device=DEVICE, dtype=torch.bfloat16) * 0.1
    w13_fp8, w13_scale = _mxfp8_e4m3_quantize_torch(
        w13_bf16, is_sf_swizzled_layout=False
    )
    w2_fp8, w2_scale = _mxfp8_e4m3_quantize_torch(w2_bf16, is_sf_swizzled_layout=False)

    x = torch.randn(T, H, device=DEVICE, dtype=torch.bfloat16) * 0.5
    logits = torch.randn(T, E, device=DEVICE, dtype=torch.float32)
    topk_weights, topk_ids = logits.softmax(dim=-1).topk(top_k, dim=-1)
    topk_weights = topk_weights.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    got = fused_moe_mxfp8_native(
        x,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        topk_weights,
        topk_ids,
        alpha=alpha,
        beta=beta,
        limit=limit,
        global_num_experts=E,
        expert_map=None,
    )
    # Reference consumes the dequantized weights (same bits the kernel reads).
    w13_deq = dequant_mxfp8_to_bf16(w13_fp8, w13_scale)
    w2_deq = dequant_mxfp8_to_bf16(w2_fp8, w2_scale)
    ref = _ref_moe(x, w13_deq, w2_deq, topk_weights, topk_ids, alpha, beta, limit)
    assert got.shape == (T, H)
    assert _relerr(got, ref) < 5e-2


# --------------------------------------------------------------------------- #
# Native MXFP8 grouped GEMM (dot_scaled) vs pure-PyTorch grouped matmul
# --------------------------------------------------------------------------- #
def _ref_grouped_gemm(a_deq, w_deq, topk_ids, a_div, num_valid, mul_weight=None):
    """Pure-PyTorch reference for `_grouped_gemm_mxfp8`.

    For each routed (expanded) token `tid in [0, num_valid)` the kernel writes
    `out[tid] = a[tid // a_div] @ w[expert(tid)].T` (fp32 accumulate), optionally
    scaled by `mul_weight[tid]`. The expert for `tid` is `topk_ids.flatten()
    [tid]` (row-major expansion: `tid = token*top_k + slot`). This is computed
    here with plain `torch.matmul` on the dequantized operands — independent of
    the Triton `dot_scaled` path and of the (separate) aiter backend.
    """
    eids = topk_ids.reshape(-1)
    n = w_deq.shape[1]
    out = torch.empty(num_valid, n, dtype=torch.float32, device=a_deq.device)
    for tid in range(num_valid):
        e = int(eids[tid].item())
        out[tid] = a_deq[tid // a_div].float() @ w_deq[e].float().T
        if mul_weight is not None:
            out[tid] *= float(mul_weight[tid].item())
    return out


@requires_gfx950
@pytest.mark.parametrize("T,N,K,E,top_k", [(8, 256, 128, 8, 2), (5, 512, 256, 16, 4)])
@pytest.mark.parametrize("weighted", [False, True])
@torch.inference_mode()
def test_mxfp8_grouped_gemm_native(T, N, K, E, top_k, weighted):
    """Directly exercise `_grouped_gemm_mxfp8` against a non-Triton reference.

    Covers both call modes used by `fused_moe_mxfp8_native`:
      * `weighted=False` -> g1: `a_div=top_k` (a-row shared across the top_k
        expansions of a token), no per-token weight.
      * `weighted=True`  -> g2: `a_div=1` (one a-row per expansion), output
        scaled by `topk_weights`.
    """
    from vllm.model_executor.layers.fused_moe.experts.mxfp8_native_moe import (
        _grouped_gemm_mxfp8,
    )
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )

    torch.manual_seed(0)
    block_m = 64
    a_div = 1 if weighted else top_k
    m_routed = T * top_k
    # a-rows: g1 reads one row per token (a_div=top_k); g2 one per expansion.
    a_rows = m_routed if weighted else T
    a_bf16 = torch.randn(a_rows, K, device=DEVICE, dtype=torch.bfloat16) * 0.5
    w_bf16 = torch.randn(E, N, K, device=DEVICE, dtype=torch.bfloat16) * 0.1
    a_fp8, a_scale = _mxfp8_e4m3_quantize_torch(a_bf16, is_sf_swizzled_layout=False)
    w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(w_bf16, is_sf_swizzled_layout=False)

    logits = torch.randn(T, E, device=DEVICE, dtype=torch.float32)
    topk_weights, topk_ids = logits.softmax(dim=-1).topk(top_k, dim=-1)
    topk_weights = topk_weights.to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)
    mul = topk_weights.reshape(-1) if weighted else None

    sorted_ids, expert_ids, num_post = moe_align_block_size(
        topk_ids, block_m, E, None, ignore_invalid_experts=False
    )
    got = _grouped_gemm_mxfp8(
        a_fp8,
        a_scale,
        w_fp8,
        w_scale,
        sorted_ids,
        expert_ids,
        num_post,
        m_routed,
        top_k,
        block_m,
        torch.bfloat16,
        a_div=a_div,
        mul_weight_by=mul,
    )
    # Reference: dequant the SAME bits the kernel reads, plain torch matmul.
    a_deq = dequant_mxfp8_to_bf16(a_fp8, a_scale)
    w_deq = dequant_mxfp8_to_bf16(w_fp8, w_scale)
    ref = _ref_grouped_gemm(a_deq, w_deq, topk_ids, a_div, m_routed, mul)
    assert got.shape == (m_routed, N)
    assert _relerr(got, ref) < 5e-2


# --------------------------------------------------------------------------- #
# MXFP8 linear emulation: BF16-at-load (default) vs per-step dequant + switch
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(512, 2048), (1, 6144)])
@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dequant_at_load", [True, False])
@torch.inference_mode()
def test_mxfp8_linear_emulation_bf16_at_load(
    shape, act_dtype, dequant_at_load, monkeypatch
):
    """EmulationMxfp8LinearKernel load-time BF16 dequant (default) and the
    `VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD=0` per-step fallback must produce the
    same result; the dtype-match (BF16/FP16 activations) must also hold."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    monkeypatch.setenv(
        "VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "1" if dequant_at_load else "0"
    )
    N, K = shape
    torch.manual_seed(0)
    w_bf16 = torch.randn(N, K, device=DEVICE, dtype=torch.bfloat16)
    w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(w_bf16, is_sf_swizzled_layout=False)
    assert w_scale.shape == (N, K // 32)

    # Reference: dequant once, plain linear in the activation dtype.
    w_ref = dequant_mxfp8_to_bf16(w_fp8, w_scale).to(act_dtype)
    x = torch.randn(7, K, device=DEVICE, dtype=act_dtype)
    out_ref = torch.nn.functional.linear(x, w_ref)

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w_fp8.clone(), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(w_scale.clone(), requires_grad=False)

    kernel = EmulationMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(N, K)))
    kernel.process_weights_after_loading(layer)

    if dequant_at_load:
        # weights converted to BF16 at load (>= 2-byte)
        assert layer.weight.element_size() >= 2
    else:
        # opt-out: weights stay 1-byte MXFP8, dequant happens per-step
        assert layer.weight.element_size() == 1

    out = kernel.apply_weights(layer, x)
    assert out.dtype == act_dtype  # dtype-match preserved (no tl.dot/F.linear crash)
    assert _relerr(out.float(), out_ref.float()) < 2e-2


# --------------------------------------------------------------------------- #
# Native MXFP8 linear: the K % 128 != 0 weight is dequantized once at load
# --------------------------------------------------------------------------- #
@requires_gfx950
# (5120, 576) and (5120, 288): DSv4.1 shared-expert down_proj at TP4 and TP8.
@pytest.mark.parametrize("shape", [(5120, 576), (5120, 288), (256, 2048)])
@torch.inference_mode()
def test_mxfp8_rocm_native_unaligned_k_dequantizes_at_load(shape):
    """`dot_scaled` tiles K by 128, so an unaligned weight must not reach it.

    `process_weights_after_loading` converts those to BF16 once; a weight that
    never went through it has to fall back per step rather than take the
    invalid path, which is what keying the dispatch on the weight dtype alone
    would do.
    """
    from vllm.model_executor.kernels.linear.mxfp8 import rocm_native
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    N, K = shape
    aligned = K % 128 == 0
    torch.manual_seed(0)
    w_bf16 = torch.randn(N, K, device=DEVICE, dtype=torch.bfloat16) * 0.1
    w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(w_bf16, is_sf_swizzled_layout=False)
    x = torch.randn(7, K, device=DEVICE, dtype=torch.bfloat16) * 0.5
    out_ref = torch.nn.functional.linear(x, dequant_mxfp8_to_bf16(w_fp8, w_scale))
    # dot_scaled re-quantizes the activation, the dequant paths do not.
    tol = 5e-2 if aligned else 2e-3

    def make_layer():
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w_fp8.clone(), requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(w_scale.clone(), requires_grad=False)
        return layer

    kernel = rocm_native.RocmDotScaledMxfp8LinearKernel(
        Mxfp8LinearLayerConfig(weight_shape=(N, K))
    )
    layer = make_layer()
    kernel.process_weights_after_loading(layer)
    assert (layer.weight.element_size() >= 2) is not aligned
    assert _relerr(kernel.apply_weights(layer, x).float(), out_ref.float()) < tol

    # An unaligned weight that is still FP8 must not reach dot_scaled.
    unprocessed = make_layer()
    unprocessed.weight_scale = torch.nn.Parameter(
        w_scale[:N, : K // 32].contiguous(), requires_grad=False
    )
    calls = []
    real = rocm_native._mxfp8_dot_scaled_linear

    def _spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    rocm_native._mxfp8_dot_scaled_linear = _spy
    try:
        out = kernel.apply_weights(unprocessed, x)
    finally:
        rocm_native._mxfp8_dot_scaled_linear = real
    assert bool(calls) is aligned
    assert _relerr(out.float(), out_ref.float()) < tol


# --------------------------------------------------------------------------- #
# input_layernorm -> qkv_proj with the MXFP8 activation quant fused into the norm
# --------------------------------------------------------------------------- #
def _quark_mxfp8_linear(n: int, k: int, block32: bool = False):
    """A Quark MXFP8 linear layer (weights loaded, not yet processed)."""
    from vllm.model_executor.layers.quantization.quark.schemes.quark_ocp_mx import (
        QuarkOCP_MX,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
        kMxfp8Static,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    torch.manual_seed(0)
    w_bf16 = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    w_fp8, w_scale = _mxfp8_e4m3_quantize_torch(w_bf16, is_sf_swizzled_layout=False)
    if block32:
        w_scale = w_scale[::32].repeat_interleave(32, dim=0)
    scheme = QuarkOCP_MX(
        weight_quant_key=kMxfp8Static, activation_quant_key=kMxfp8Dynamic
    )
    with torch.device(DEVICE):
        layer = torch.nn.Module()
        scheme.create_weights(
            layer=layer,
            output_partition_sizes=[n],
            input_size_per_partition=k,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
    layer.weight.data.copy_(w_fp8)
    layer.weight_scale.data.copy_(w_scale)
    # As QuarkLinearMethod.create_weights does.
    layer.scheme = scheme
    return layer, scheme


@requires_gfx950
@pytest.mark.parametrize(
    "n,k,block32",
    [
        (2560, 6144, False),  # MiniMax-M3.1 qkv_proj, TP4
        (256, 2048, True),  # 32x32 block scales: the block32 GEMM
        (5120, 576, False),  # K % 128 != 0: BF16 weight after load
    ],
)
@pytest.mark.parametrize("m", [1, 37])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_fused_input_norm_mxfp8_qkv_proj(default_vllm_config, n, k, block32, m):
    """The linear on the fused norm's MXFP8 output equals the linear on the
    unfused norm output, wherever the producer turns the fusion on."""
    layer, scheme = _quark_mxfp8_linear(n, k, block32)
    fused = _can_fuse_input_norm_mxfp8(layer)
    assert fused == (k % 128 == 0)
    scheme.process_weights_after_loading(layer)

    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    norm_w = torch.randn(k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    normed, _ = gemma_fused_add_rmsnorm(x, res, norm_w, EPS)
    x_q, x_scale, _ = gemma_fused_add_rmsnorm_mxfp8(x, res, norm_w, EPS)
    qa = QuantizedActivation(x_q, x_scale, x.dtype, x.shape, kMxfp8Dynamic)

    got = scheme.apply_weights(layer, qa)
    ref = scheme.apply_weights(layer, normed)
    assert got.shape == ref.shape == (m, n) and got.dtype == ref.dtype
    if fused:
        assert torch.equal(got, ref)
    else:
        # A QuantizedActivation reaching a BF16 weight is dequantized back.
        assert _relerr(got, ref) < 5e-2


@pytest.fixture(params=["flydsl", "triton"])
def aiter_mxfp8_linear(request, monkeypatch):
    """MXFP8 linears select the AITER FlyDSL or Triton kernel (the param): AITER
    linear on and every shape tuned for that one only. Yields the kernel class."""
    pytest.importorskip("aiter.ops.flydsl.batched_gemm_a8w8")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
        AiterTritonMxfp8LinearKernel,
    )

    flydsl = request.param == "flydsl"
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    rocm_aiter_ops.refresh_env_variables()
    monkeypatch.setattr(
        rocm_aiter_ops, "is_mxfp8_bpreshuffle_gemm_tuned", lambda n, k: flydsl
    )
    monkeypatch.setattr(
        rocm_aiter_ops, "is_triton_gemm_afp8wfp8_tuned", lambda n, k: not flydsl
    )
    yield AiterFlyDSLMxfp8LinearKernel if flydsl else AiterTritonMxfp8LinearKernel
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@requires_gfx950
@pytest.mark.parametrize(
    "n,k",
    [(2560, 6144), (1536, 6144), (6144, 768), (6144, 3072)],  # qkv, shared, dense
)
@pytest.mark.parametrize("m", [1, 16, 37])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_fused_mxfp8_inputs_on_aiter_kernels(
    default_vllm_config, aiter_mxfp8_linear, n, k, m
):
    """With an AITER kernel selected, the producers still fuse the MXFP8
    quant and the linear on their output equals the unfused norm -> linear;
    swiglu fuses at every M, since AITER does not quantize in the GEMM."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        layer, scheme = _quark_mxfp8_linear(n, k)
    finally:
        torch.set_default_dtype(prev_dtype)
    assert isinstance(scheme.ocp_mx_linear, aiter_mxfp8_linear)
    assert _can_fuse_input_norm_mxfp8(layer)
    scheme.process_weights_after_loading(layer)
    mlp = object.__new__(MiniMaxM3MLP)
    torch.nn.Module.__init__(mlp)
    mlp.down_proj = layer
    assert not mlp._down_proj_quantizes_in_gemm(m)

    x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    norm_w = torch.randn(k, device=DEVICE, dtype=torch.bfloat16) * 0.1
    normed, _ = gemma_fused_add_rmsnorm(x, res, norm_w, EPS)
    x_q, x_scale, _ = gemma_fused_add_rmsnorm_mxfp8(x, res, norm_w, EPS)
    qa = QuantizedActivation(x_q, x_scale, x.dtype, x.shape, kMxfp8Dynamic)
    got = scheme.apply_weights(layer, qa)
    ref = scheme.apply_weights(layer, normed)
    assert got.shape == ref.shape == (m, n)
    assert torch.equal(got, ref)


@requires_gfx950
@pytest.mark.parametrize("n,k", [(2560, 6144), (6144, 2048), (1536, 6144), (6144, 768)])
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
@torch.inference_mode()
def test_mono_weights_same_on_aiter_flydsl_kernel(
    default_vllm_config, monkeypatch, n, k
):
    """The mono kernels' weight copies are the same whether the linear runs on
    the Triton kernel (row-major weight) or the AITER FlyDSL one (preshuffled)."""
    pytest.importorskip("aiter.ops.flydsl.batched_gemm_a8w8")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.aiter import (
        AiterFlyDSLMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.rocm_native import (
        RocmDotScaledMxfp8LinearKernel,
    )
    from vllm.models.minimax_m3.amd.mono.weights import (
        _ptpc_fp8_from_mxfp8,
        mxfp8_a_tiles,
    )

    def _processed(aiter: bool):
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1" if aiter else "0")
        rocm_aiter_ops.refresh_env_variables()
        monkeypatch.setattr(
            rocm_aiter_ops, "is_mxfp8_bpreshuffle_gemm_tuned", lambda n, k: aiter
        )
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            layer, scheme = _quark_mxfp8_linear(n, k)
        finally:
            torch.set_default_dtype(prev_dtype)
        scheme.process_weights_after_loading(layer)
        return layer, scheme.ocp_mx_linear

    try:
        aiter_layer, aiter_kernel = _processed(True)
        triton_layer, triton_kernel = _processed(False)
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()
    assert isinstance(aiter_kernel, AiterFlyDSLMxfp8LinearKernel)
    assert isinstance(triton_kernel, RocmDotScaledMxfp8LinearKernel)

    def _bytes(ts):
        return [t.contiguous().view(torch.uint8) for t in ts]

    got = _ptpc_fp8_from_mxfp8(aiter_layer, n, k, "aiter")
    ref = _ptpc_fp8_from_mxfp8(triton_layer, n, k, "triton")
    assert all(torch.equal(a, b) for a, b in zip(_bytes(got), _bytes(ref)))
    if k % 256 == 0:
        got = mxfp8_a_tiles(aiter_layer, n, k, "aiter")
        ref = mxfp8_a_tiles(triton_layer, n, k, "triton")
        assert all(torch.equal(a, b) for a, b in zip(_bytes(got), _bytes(ref)))


@requires_gfx950
@pytest.mark.skip_global_cleanup
@override_parallel_groups(SingleRankGroup())
def test_fused_input_norm_mxfp8_off_under_batch_invariance(
    default_vllm_config, monkeypatch
):
    import vllm.envs as envs

    layer, _ = _quark_mxfp8_linear(2560, 6144)
    assert _can_fuse_input_norm_mxfp8(layer)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert not _can_fuse_input_norm_mxfp8(layer)


# ── EP expert_mask handling for the FlyDSL (AITER_MXFP8) MoE ────────────────
# The map/mask choice lives in ``RoutedExperts.expert_map``: it hands AITER
# experts (``consumes_expert_mask``) the precomputed 0/1 ``expert_mask`` and
# everyone else the canonical -1 index map, keyed on the resolved experts kernel
# rather than the global VLLM_ROCM_USE_AITER switch. ``AiterMxfp8Experts.apply``
# forwards that mask to aiter unchanged (it no longer rebuilds it via
# ``(expert_map >= 0)``, which collapsed an already-0/1 mask to all-ones and
# produced EP garbage).
def _capture_expert_mask(expert_mask, *, global_num_experts):
    """Drive the real `AiterMxfp8Experts.apply` mask branch and capture the
    `expert_mask` it forwards to `rocm_aiter_ops.fused_moe`."""
    from types import SimpleNamespace
    from unittest import mock

    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp8_moe import (
        AiterMxfp8Experts,
    )

    experts = object.__new__(AiterMxfp8Experts)  # bypass heavy __init__
    experts.quant_config = SimpleNamespace(gemm1_clamp_limit=None)
    experts.w1_scale_val = None
    experts.w2_scale_val = None

    captured = {}

    def _fake_fused_moe(hidden_states, w1, w2, tw, ti, *, expert_mask, **kw):
        captured["expert_mask"] = expert_mask
        return torch.zeros_like(hidden_states)

    w1 = torch.zeros(1, device=DEVICE)
    w2 = torch.zeros(1, device=DEVICE)
    out = torch.zeros(4, 8, device=DEVICE, dtype=torch.bfloat16)
    hidden = torch.zeros(4, 8, device=DEVICE, dtype=torch.bfloat16)
    tw = torch.ones(4, 2, device=DEVICE)
    ti = torch.zeros(4, 2, dtype=torch.int32, device=DEVICE)

    with mock.patch.object(rocm_aiter_ops, "fused_moe", side_effect=_fake_fused_moe):
        experts.apply(
            output=out,
            hidden_states=hidden,
            w1=w1,
            w2=w2,
            topk_weights=tw,
            topk_ids=ti,
            activation=MoEActivation.SILU,
            global_num_experts=global_num_experts,
            expert_map=expert_mask,
            a1q_scale=None,
            a2_scale=None,
            workspace13=None,
            workspace2=None,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
    return captured["expert_mask"]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_aiter_mxfp8_apply_forwards_expert_mask_unchanged():
    """AiterMxfp8Experts.apply forwards the precomputed 0/1 mask to aiter as-is
    (no re-derivation that would collapse an already-0/1 mask to all-ones)."""
    # 0/1 local-expert mask over global ids + trailing sentinel (rank owns 0..3).
    ep_mask = torch.tensor(
        [1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.int32, device=DEVICE
    )
    got = _capture_expert_mask(ep_mask, global_num_experts=8)
    assert torch.equal(got.cpu().to(torch.int32), ep_mask.cpu().to(torch.int32))
    assert got.sum().item() == 4  # the 4 local experts, not all 9


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_routed_experts_expert_map_delegates_to_kernel():
    """RoutedExperts.expert_map returns the 0/1 mask only for kernels that set
    `consumes_expert_mask` (AITER), and the canonical -1 map otherwise -- keyed
    on the resolved kernel, not the global aiter switch."""
    from types import SimpleNamespace

    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    canonical = torch.tensor([0, 1, 2, 3, -1, -1, -1, -1], dtype=torch.int32)
    mask = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=torch.int32)

    def resolve(consumes_mask, *, has_moe_kernel=True):
        moe_kernel = (
            SimpleNamespace(
                fused_experts=SimpleNamespace(consumes_expert_mask=consumes_mask)
            )
            if has_moe_kernel
            else None
        )
        layer = SimpleNamespace(
            _expert_map=canonical,
            expert_mask=mask,
            quant_method=SimpleNamespace(moe_kernel=moe_kernel),
        )
        # mypy types a property read on the class as its getter function.
        return RoutedExperts.expert_map.fget(layer)  # type: ignore[attr-defined]

    assert torch.equal(resolve(True), mask)  # AITER kernel -> 0/1 mask
    assert torch.equal(resolve(False), canonical)  # non-AITER -> canonical map
    assert torch.equal(resolve(False, has_moe_kernel=False), canonical)  # non-modular


# --------------------------------------------------------------------------- #
# Strided K/V operand for the AITER sparse-PA cache insert
# --------------------------------------------------------------------------- #
def _fused_qkv_kv_slices(num_tokens, num_kv_heads, head_dim, num_q_heads=16):
    """K/V as the sparse-PA insert sees them: column slices of a fused qkv."""
    kv = num_kv_heads * head_dim
    row = num_q_heads * head_dim + 2 * kv + 2 * head_dim
    qkv = torch.randn((num_tokens, row), dtype=torch.bfloat16, device=DEVICE)
    k_start = num_q_heads * head_dim
    k = qkv[:, k_start : k_start + kv].view(num_tokens, num_kv_heads, head_dim)
    v = qkv[:, k_start + kv : k_start + 2 * kv].view(num_tokens, num_kv_heads, head_dim)
    return k, v


def _asm_kv_cache(pages, num_kv_heads, head_dim):
    """Page-16 K/V cache views matching `_ensure_aiter_sparse_pa_kv_cache`."""
    x = 16 // torch.tensor([], dtype=torch.bfloat16).element_size()
    key = torch.zeros(
        (pages, num_kv_heads, head_dim // x, 16, x),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    value = torch.zeros(
        (pages, num_kv_heads, 16 // x, head_dim, x),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    return key, value


@pytest.mark.parametrize("num_tokens", [1, 8, 129, 1024])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_kv_insert_operand_matches_contiguous(num_tokens, num_kv_heads):
    """A strided K/V slice must insert bit-identically to a contiguous copy."""
    reshape_and_cache = pytest.importorskip("aiter").reshape_and_cache
    head_dim = 128
    pages = num_tokens // 16 + 4
    slots = torch.randperm(pages * 16, device=DEVICE)[:num_tokens].to(torch.int32)

    torch.manual_seed(num_tokens)
    k, v = _fused_qkv_kv_slices(num_tokens, num_kv_heads, head_dim)
    assert num_tokens == 1 or not k.is_contiguous()

    caches = []
    for operand in (lambda t: t.contiguous(), _kv_insert_operand):
        key_cache, value_cache = _asm_kv_cache(pages, num_kv_heads, head_dim)
        reshape_and_cache(
            operand(k),
            operand(v),
            key_cache,
            value_cache,
            slots,
            kv_cache_dtype="auto",
            asm_layout=True,
        )
        caches.append((key_cache, value_cache))

    (ref_k, ref_v), (got_k, got_v) = caches
    assert torch.equal(ref_k, got_k)
    assert torch.equal(ref_v, got_v)


def test_kv_insert_operand_copies_unsupported_layouts():
    """Only a row-strided slice passes through; anything else is copied."""
    k, _ = _fused_qkv_kv_slices(32, 2, 128)
    assert _kv_insert_operand(k) is k

    inner_strided = k[:, :, ::2]
    assert _kv_insert_operand(inner_strided).is_contiguous()

    flat = k.reshape(32, -1)
    assert _kv_insert_operand(flat).is_contiguous()
