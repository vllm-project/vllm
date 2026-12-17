# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from https://github.com/sgl-project/sglang/pull/2575
import itertools
import types

import pytest
import torch

import vllm._custom_ops as ops
from tests.kernels.quant_utils import (
    native_per_token_group_quant_fp8,
    native_w8a8_block_matmul,
)
from tests.kernels.utils import fp8_ulp_distance
from tests.single_rank_group import SingleRankGroup, override_parallel_groups
from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.kernels.linear import (
    AiterFp8BlockLinearKernel,
    AiterPreshuffledFp8BlockLinearKernel,
    CutlassFp8BlockLinearKernel,
    Fp8LinearLayerConfig,
)
from vllm.model_executor.kernels.linear.fp8.b12x import (
    B12xFp8BlockLinearKernel,
    _run_b12x_fp8_block_scaled_mm,
)
from vllm.model_executor.kernels.linear.fp8.cutlass import cutlass_scaled_mm
from vllm.model_executor.kernels.linear.fp8.flashinfer import (
    FlashInferTrtllmFp8BlockLinearKernel,
    _flashinfer_fp8_blockscale_gemm_impl,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    w8a8_triton_block_scaled_mm,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_and_maybe_dequant_weights,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    scaled_dequantize,
)
from vllm.model_executor.utils import weights_already_processed
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_gemm_nt,
    get_tma_aligned_size,
    is_deep_gemm_e8m0_used,
    per_block_cast_to_fp8,
    should_use_deepgemm_for_fp8_linear,
)
from vllm.utils.flashinfer import (
    flashinfer_fp8_blockscale_gemm,
    has_flashinfer_fp8_blockscale_gemm,
)
from vllm.utils.import_utils import has_deep_gemm
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype, set_random_seed

capability = current_platform.get_device_capability()
if capability is None or capability < (9, 0):
    pytest.skip("FP8 Triton requires CUDA 9.0 or higher", allow_module_level=True)

vllm_config = VllmConfig()

# Test configurations
DTYPES = [torch.bfloat16]  # [torch.half, torch.bfloat16, torch.float32]
# Quantization test configs
NUM_TOKENS = [7, 2050]
D = [512, 4096, 5120, 13824]
GROUP_SIZE = [64, 128, 512]
COLUMN_MAJOR_SCALES = [True, False]
TMA_ALIGNED_SCALES = [True, False]
# Matmul test configs
M = [1, 7, 8, 83, 4096]
N = [128, 512, 576, 7168, 13824]
K = [256, 3884, 4096, 13824, 16384]
# Deepseek-V3's intermediate size 18432, so N is 18432*2/8=4608 at TP8
# and its hidden size is 7168.
BLOCK_SIZE = [[128, 128]]
OUT_DTYPES = [torch.bfloat16]  # [torch.float32, torch.half, torch.bfloat16]
SEEDS = [0]

# Skip all tests if CUDA is not available
pytest.importorskip("torch.cuda")


@pytest.fixture(autouse=True)
def setup_cuda():
    torch.set_default_device("cuda")


@pytest.mark.parametrize(
    "num_tokens,d,dtype,group_size,column_major_scales,tma_aligned_scales,seed",
    itertools.product(
        NUM_TOKENS,
        D,
        DTYPES,
        GROUP_SIZE,
        COLUMN_MAJOR_SCALES,
        TMA_ALIGNED_SCALES,
        SEEDS,
    ),
)
@torch.inference_mode()
def test_per_token_group_quant_fp8(
    num_tokens, d, dtype, group_size, column_major_scales, tma_aligned_scales, seed
):
    torch.manual_seed(seed)
    x = torch.rand(num_tokens, d, dtype=dtype)

    ref_out, ref_scale = native_per_token_group_quant_fp8(x, group_size)
    out, scale = per_token_group_quant_fp8(
        x,
        group_size,
        column_major_scales=column_major_scales,
        tma_aligned_scales=tma_aligned_scales,
    )

    if current_platform.is_rocm():
        # On gfx950 the Triton and PyTorch FP8 kernels can round in opposite
        # directions when an element lands at the midpoint between two adjacent
        # e4m3fn values (1-ULP tie-breaking). Verify: (1) no element is more
        # than 1 FP8 ULP away, and (2) fewer than 0.05% of elements have any
        # mismatch. Observed worst case across all parameter combos: 0.049%,
        # max ULP = 1.
        ulp = fp8_ulp_distance(out, ref_out)
        assert (ulp <= 1).all(), (
            f"FP8 mismatch > 1 ULP: {int((ulp > 1).sum())} elements"
        )
        assert float((ulp > 0).float().mean()) < 5e-4, (
            f"Too many 1-ULP mismatches: {int((ulp > 0).sum())}/{ulp.numel()}"
        )
    else:
        assert torch.allclose(
            out.to(torch.float32), ref_out.to(torch.float32), rtol=0.15
        )
    assert torch.allclose(scale, ref_scale)

    if column_major_scales:
        assert scale.stride()[-2] == 1
        if tma_aligned_scales:
            assert scale.stride()[-1] == get_tma_aligned_size(num_tokens, 4)


@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@torch.inference_mode()
def test_w8a8_block_fp8_matmul(M, N, K, block_size, out_dtype, seed):
    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(current_platform.fp8_dtype())
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    A_fp8 = A_fp32.clamp(min=fp8_min, max=fp8_max).to(current_platform.fp8_dtype())

    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(current_platform.fp8_dtype())

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    As = torch.rand(M, k_tiles, dtype=torch.float32) * factor_for_scale
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)
    out = w8a8_triton_block_scaled_mm(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.parametrize(
    "M,N,K",
    [
        (2**31 // 34816 + 128, 34816, 256),  # M * N passes 2**31: C offsets
        (2**31 // 17408 + 128, 256, 17408),  # M * K passes 2**31: A offsets
        (64, 2**31 // 256 + 128, 256),  # N * K passes 2**31: B offsets
    ],
    ids=["C", "A", "B"],
)
@torch.inference_mode()
def test_w8a8_block_fp8_matmul_rows_past_int32_offsets(M, N, K):
    """Rows of A, B or C whose element offset does not fit in int32."""
    # The checked block (the last 64 rows of A and C, the last 128 rows of B)
    # lies past the int32 bound in the tensor this case makes large.
    assert max((M - 64) * K, (N - 128) * K, (M - 64) * N) >= 2**31
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1250

        if on_gfx1250():
            pytest.skip("gfx1250 takes the torch fallback, not this kernel")
    need = M * K + N * K + 2 * M * N + 4 * M * (K // 128) + 2**30
    free, _ = torch.accelerator.get_memory_info()
    if free < need:
        pytest.skip(f"needs {need / 2**30:.1f} GiB of free device memory")
    block_size = [128, 128]
    fp8_dtype = current_platform.fp8_dtype()

    torch.manual_seed(0)
    # Only the checked block needs random data; this keeps the peak memory near
    # the size of A, B and C themselves.
    A_fp8 = torch.zeros(M, K, dtype=fp8_dtype)
    A_fp8[-64:] = torch.randn(64, K, dtype=torch.bfloat16).to(fp8_dtype)
    B_fp8 = torch.zeros(N, K, dtype=fp8_dtype)
    B_fp8[-128:] = torch.randn(128, K, dtype=torch.bfloat16).to(fp8_dtype)
    As = torch.rand(M, K // 128, dtype=torch.float32) * 1e-2
    Bs = torch.rand(N // 128, K // 128, dtype=torch.float32) * 1e-2

    out = w8a8_triton_block_scaled_mm(A_fp8, B_fp8, As, Bs, block_size, torch.bfloat16)
    # The reference sees only the checked block, so its own offsets stay small.
    ref = native_w8a8_block_matmul(
        A_fp8[-64:], B_fp8[-128:], As[-64:], Bs[-1:], block_size, torch.bfloat16
    )

    rel_diff = torch.mean(
        torch.abs(out[-64:, -128:].to(torch.float32) - ref.to(torch.float32))
    ) / torch.mean(torch.abs(ref.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUTLASS only supported on CUDA platform."
)
@pytest.mark.parametrize(
    # 65/66/67 cover all M%4 residue classes above the SM100 swapAB
    # threshold (m <= 64); 1026 crosses multiple 128-row SF atoms.
    "M",
    [32, 65, 66, 67, 1026],
)
@torch.inference_mode()
def test_w8a8_block_fp8_cutlass_matmul(M):
    # Test simple case where weight.shape % 128 != 0,
    # like in DSV3 kv_a_proj_with_mqa
    N = 576
    K = 7168
    block_size = [128, 128]
    out_dtype = torch.bfloat16
    seed = 0

    if current_platform.is_device_capability_family(120):
        # The SM12x blockwise mainloop needs N % 128 == 0 and K % 128 == 0,
        # so the kernel selector must not route this shape to CUTLASS.
        config = Fp8LinearLayerConfig(
            weight_quant_key=kFp8Static128BlockSym,
            activation_quant_key=kFp8Dynamic128Sym,
            weight_shape=(N, K),
            input_dtype=out_dtype,
            out_dtype=out_dtype,
        )
        can_impl, _ = CutlassFp8BlockLinearKernel.can_implement(config)
        assert not can_impl
        pytest.skip("SM12x CUTLASS block FP8 needs N and K divisible by 128.")

    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max

    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    A_fp8, As = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=False
    )
    # CUTLASS uses column-major format for scales
    A_fp8_cutlass, As_cutlass = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True
    )

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)
    out = cutlass_scaled_mm(A_fp8_cutlass, B_fp8, As_cutlass, Bs, block_size, out_dtype)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
    reason="torch._scaled_mm DeepSeek-style block scaling only supports SM90.",
)
def test_w8a8_block_fp8_torch_scaled_mm_matmul():
    # BlockWiseTorchFp8LinearKernel: 1x128 activation + 128x128 weight
    # block scaling routed through torch._scaled_mm. M=83 is not a multiple of
    # 4 so this also exercises the M-padding path.
    from vllm.model_executor.kernels.linear.fp8.pytorch import (
        BlockWiseTorchFp8LinearKernel,
    )

    M = 83
    N = 576
    K = 7168
    block_size = [128, 128]
    out_dtype = torch.bfloat16
    seed = 0

    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    # Reference uses row-major activation scales.
    A_fp8, As = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=False
    )
    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    # The kernel expects column-major activation scales on CUDA.
    A_fp8_cuda, As_cuda = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True
    )

    stub = BlockWiseTorchFp8LinearKernel.__new__(BlockWiseTorchFp8LinearKernel)
    stub.config = types.SimpleNamespace(out_dtype=out_dtype)
    out = stub.apply_block_scaled_mm(
        A_fp8_cuda.cuda(), B_fp8.cuda(), As_cuda.cuda(), Bs.cuda()
    )

    ref_out = ref_out.cuda()
    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGemm kernels not available.")
@torch.inference_mode()
def test_w8a8_block_fp8_deep_gemm_matmul(M, N, K, block_size, out_dtype, seed):
    torch.manual_seed(seed)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max

    # only aligned sizes are supported by deepgemm
    if not should_use_deepgemm_for_fp8_linear(
        output_dtype=out_dtype, weight_shape=B_fp32.shape, supports_deep_gemm=True
    ):
        pytest.skip(f"Skipping test; invalid size {M}, {N}, {K}")

    A_fp8, As_fp8 = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True, tma_aligned_scales=True
    )
    B_fp8, Bs_fp8 = per_block_cast_to_fp8(
        B_fp32,
        block_size=block_size,
        use_ue8m0=is_deep_gemm_e8m0_used(),
    )

    As = As_fp8.to(torch.float32)
    Bs = Bs_fp8.to(torch.float32)

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    out = torch.zeros((M, N), device="cuda", dtype=out_dtype)

    assert As_fp8.shape == (M, (K + 127) // 128), (
        f"{As_fp8.shape} != {(M, (K + 127) // 128)}"
    )

    fp8_gemm_nt((A_fp8, As_fp8), (B_fp8, Bs_fp8), out)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@torch.inference_mode()
def test_w8a8_block_fp8_flashinfer_matmul(M, N, K, block_size, out_dtype, seed):
    if not has_flashinfer_fp8_blockscale_gemm():
        pytest.skip(
            "FlashInfer block GEMM not available (requires SM90+ and FlashInfer)"
        )
    # only aligned sizes
    if K % 128 != 0 or N % 64 != 0:
        pytest.skip(f"Skipping test; invalid size {M}, {N}, {K}")

    torch.manual_seed(seed)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    A_bf16 = (torch.rand(M, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    B_bf16 = (torch.rand(N, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max

    A_fp8, As_fp8 = per_token_group_quant_fp8(A_bf16, block_size[1], use_ue8m0=False)
    B_fp8, Bs_fp8 = per_block_cast_to_fp8(B_bf16, block_size, use_ue8m0=False)

    As = As_fp8.to(torch.float32)
    Bs = Bs_fp8.to(torch.float32)

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    out = flashinfer_fp8_blockscale_gemm(
        input=A_bf16,
        weight=B_fp8,
        input_scale=None,
        weight_scale=Bs,
        out_dtype=out_dtype,
    )

    rel_diff = torch.mean(
        torch.abs(out.to(torch.bfloat16) - ref_out.to(torch.bfloat16))
    ) / torch.mean(torch.abs(ref_out.to(torch.bfloat16)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    not is_aiter_found_and_supported() or current_platform.is_fp8_fnuz(),
    reason="AITER block-scaled FP8 GEMM requires ROCm with aiter and e4m3fn.",
)
@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(
        M, N, [k for k in K if k % 128 == 0], BLOCK_SIZE, OUT_DTYPES, SEEDS
    ),
)
@pytest.mark.parametrize(
    "gemm,max_rel_diff",
    # CK split-K configs reduce partial sums into the bf16 output with atomics.
    [("ck", 0.005), ("ck_bpreshuffle", 0.005), ("triton", 0.001)],
)
@torch.inference_mode()
def test_w8a8_block_fp8_aiter_matmul(
    M, N, K, block_size, out_dtype, seed, gemm, max_rel_diff
):
    set_random_seed(seed)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max

    A_bf16 = (torch.rand(M, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    B_bf16 = (torch.rand(N, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max

    A_fp8, As = per_token_group_quant_fp8(A_bf16, block_size[1], use_ue8m0=False)
    B_fp8, Bs = per_block_cast_to_fp8(B_bf16, block_size, use_ue8m0=False)

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    if gemm == "ck":
        out = rocm_aiter_ops.gemm_a8w8_blockscale(
            A_fp8, B_fp8, As, Bs, block_size, out_dtype
        )
    elif gemm == "triton":
        out = rocm_aiter_ops.triton_gemm_a8w8_blockscale(
            A_fp8, B_fp8, As, Bs, block_size, out_dtype
        )
    else:
        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            A_fp8,
            rocm_aiter_ops.shuffle_weight(B_fp8, layout=(16, 16)),
            As.t().contiguous().t(),
            Bs,
            out_dtype,
        )

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < max_rel_diff


@pytest.fixture
def aiter_fp8(default_vllm_config, monkeypatch):
    if not current_platform.is_rocm() or not is_aiter_found_and_supported():
        pytest.skip("Requires ROCm with AITER")
    try:
        with monkeypatch.context() as env:
            env.setenv("VLLM_ROCM_USE_AITER", "1")
            env.setenv("VLLM_ROCM_USE_AITER_LINEAR", "1")
            rocm_aiter_ops.refresh_env_variables()
            yield default_vllm_config
    finally:
        rocm_aiter_ops.refresh_env_variables()


@pytest.fixture
def aiter_ck_preshuffle(aiter_fp8):
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 4:
        pytest.skip("CK blockscale preshuffle requires gfx950")
    set_random_seed(0)
    return aiter_fp8


@pytest.mark.parametrize(
    "plain,shuffled,triton,cdna,opted_in,expected",
    [
        (0, 15, False, 4, True, True),
        (6, 15, False, 4, True, True),
        (15, 15, False, 4, True, False),
        (15, 6, False, 4, True, False),
        (15, 0, False, 4, True, False),
        (0, 0, False, 4, True, False),
        (0, 15, True, 4, True, False),
        (0, 15, False, 3, True, False),
        (0, 15, False, 5, True, False),
        (0, 15, False, 4, False, False),
    ],
)
def test_aiter_preshuffle_selection(
    aiter_fp8, monkeypatch, plain, shuffled, triton, cdna, opted_in, expected
):
    monkeypatch.setattr("vllm.platforms.rocm.get_cdna_version", lambda: cdna)
    monkeypatch.setattr(
        rocm_aiter_ops,
        "blockscale_tuned_m_count",
        lambda n, k, preshuffled: shuffled if preshuffled else plain,
    )
    monkeypatch.setattr(
        rocm_aiter_ops, "is_triton_gemm_w8a8_tuned", lambda n, k: triton
    )
    config = Fp8LinearLayerConfig(
        weight_quant_key=kFp8Static128BlockSym,
        activation_quant_key=kFp8Dynamic128Sym,
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
        weight_shape=(2048, 4096),
        allow_weight_preshuffle=opted_in,
    )
    ok, reason = AiterPreshuffledFp8BlockLinearKernel.can_implement(config)
    assert ok is expected, reason


def test_aiter_preshuffle_triton_scale_strides(aiter_ck_preshuffle):
    # The gfx1250 Triton caller indexes the scale by stride, not by raw bytes.
    quant = QuantFP8(
        static=False,
        group_shape=kFp8Dynamic128Sym.scale.group_shape,
        column_major_scales=True,
    )
    x = torch.arange(1, 16, dtype=torch.bfloat16).repeat_interleave(128).view(5, -1)
    _, scales = quant.forward_hip(x)
    _, reference = native_per_token_group_quant_fp8(x, 128)
    torch.testing.assert_close(scales, reference)


def _preshuffle_weights(n, k):
    dtype = current_platform.fp8_dtype()
    w = ((torch.rand(n, k) * 2 - 1) * torch.finfo(dtype).max).to(dtype)
    ws = torch.rand(cdiv(n, 128), cdiv(k, 128)) * 1e-2
    return w, ws


def _check_preshuffle_output(out, ref):
    assert out.shape == ref.shape
    out, ref = out.float(), ref.float()
    # Same split-K rounding bound as the CK cases above.
    assert (out - ref).abs().mean() / ref.abs().mean() < 5e-3


@pytest.mark.parametrize(("n", "k"), [(576, 7168), (16384, 1536)])
@pytest.mark.parametrize("m", [33, 4096])
def test_aiter_preshuffle_gemm_matches_reference(aiter_ck_preshuffle, m, n, k):
    w, ws = _preshuffle_weights(n, k)
    x = torch.randn(m, k, dtype=torch.bfloat16)
    kernel = AiterPreshuffledFp8BlockLinearKernel(
        Fp8LinearLayerConfig(
            weight_quant_key=kFp8Static128BlockSym,
            activation_quant_key=kFp8Dynamic128Sym,
            input_dtype=x.dtype,
            out_dtype=x.dtype,
            weight_shape=(n, k),
            allow_weight_preshuffle=True,
        )
    )
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(ws.clone(), requires_grad=False)
    kernel.process_weights_after_loading(layer)
    assert layer.aiter_bpreshuffled
    assert not torch.equal(layer.weight.view(torch.uint8), w.view(torch.uint8))
    out = kernel.apply_weights(layer, x)
    x_q, x_s = native_per_token_group_quant_fp8(x, 128)
    ref = native_w8a8_block_matmul(x_q, w, x_s, ws, [128, 128], x.dtype)
    _check_preshuffle_output(out, ref)


@torch.inference_mode()
def test_aiter_preshuffle_dequant_and_cache(aiter_ck_preshuffle, monkeypatch, tmp_path):
    from transformers import Qwen3_5Config

    from vllm.models.qwen3_5.amd.model import Qwen3_5Model

    config = aiter_ck_preshuffle
    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=dict(
            num_hidden_layers=1,
            layer_types=["full_attention"],
            hidden_size=4096,
            intermediate_size=512,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=128,
            vocab_size=512,
            max_position_embeddings=512,
        ),
    ).save_pretrained(tmp_path)
    config.model_config = ModelConfig(model=str(tmp_path), dtype="bfloat16")
    config.quant_config = Fp8Config(weight_block_size=[128, 128])
    # Keep the loader test independent of the installed tuning tables.
    monkeypatch.setattr(
        rocm_aiter_ops,
        "blockscale_tuned_m_count",
        lambda n, k, preshuffled: int(preshuffled),
    )
    monkeypatch.setattr(rocm_aiter_ops, "is_triton_gemm_w8a8_tuned", lambda n, k: False)

    def build(prefix):
        with (
            override_parallel_groups(SingleRankGroup()),
            set_default_torch_dtype(torch.bfloat16),
        ):
            model = Qwen3_5Model(vllm_config=config, prefix=prefix)
            return model.layers[0].self_attn.qkv_proj

    plain = build("other")
    assert isinstance(plain.quant_method, Fp8LinearMethod)
    assert type(plain.quant_method.fp8_linear) is AiterFp8BlockLinearKernel
    config.model_config.model = "Qwen/Qwen3.8-27B-FP8"
    layer = build("target")
    assert not config.quant_config.allow_weight_preshuffle
    assert isinstance(layer.quant_method, Fp8LinearMethod)
    assert isinstance(
        layer.quant_method.fp8_linear, AiterPreshuffledFp8BlockLinearKernel
    )
    w, ws = _preshuffle_weights(*layer.weight.shape)
    layer.weight.copy_(w)
    layer.weight_scale_inv.copy_(ws)
    layer.quant_method.process_weights_after_loading(layer)

    cached = build("cached")
    cached.load_state_dict(layer.state_dict())
    with weights_already_processed():
        cached.quant_method.process_weights_after_loading(cached)

    ref = scaled_dequantize(w, ws, group_shape=[128, 128], out_dtype=torch.bfloat16)
    for linear in (layer, cached):
        out = get_and_maybe_dequant_weights(linear, out_dtype=torch.bfloat16)
        _check_preshuffle_output(out, ref)


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize("M", [2, 31])
@torch.inference_mode()
def test_flashinfer_fp8_blockscale_gemm_strided_input(M):
    """A column slice has a row stride larger than K; the sm90 kernel only takes
    a data pointer and used to misread rows 1..M-1."""
    if not has_flashinfer_fp8_blockscale_gemm():
        pytest.skip(
            "FlashInfer block GEMM not available (requires SM90+ and FlashInfer)"
        )
    torch.manual_seed(0)
    K, N = 768, 512
    strided = torch.randn(M, 8 * K, dtype=torch.bfloat16)[:, K : 2 * K]
    assert not strided.is_contiguous()
    weight, weight_scale = per_block_cast_to_fp8(
        torch.randn(N, K, dtype=torch.bfloat16), [128, 128], use_ue8m0=False
    )
    weight_scale = weight_scale.to(torch.float32)

    expected = _flashinfer_fp8_blockscale_gemm_impl(
        strided.contiguous(), weight, weight_scale
    )
    actual = _flashinfer_fp8_blockscale_gemm_impl(strided, weight, weight_scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "M,N,K",
    [(1, 128, 256), (8, 256, 512), (129, 256, 256), (2, 4096, 4096)],
)
@torch.inference_mode()
def test_w8a8_block_fp8_b12x_matmul(M, N, K):
    supported, reason = B12xFp8BlockLinearKernel.is_supported()
    if not supported:
        pytest.skip(reason)

    torch.manual_seed(M)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    A_bf16 = (torch.rand(M, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    B_bf16 = (torch.rand(N, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    A_fp8, As = per_token_group_quant_fp8(A_bf16, 128, use_ue8m0=False)
    B_fp8, Bs = per_block_cast_to_fp8(
        B_bf16,
        block_size=[128, 128],
        use_ue8m0=False,
    )
    As = As.float()
    Bs = Bs.float()

    ref_out = native_w8a8_block_matmul(
        A_fp8,
        B_fp8,
        As,
        Bs,
        [128, 128],
        torch.bfloat16,
    )
    out = _run_b12x_fp8_block_scaled_mm(
        A_fp8,
        B_fp8,
        As,
        Bs,
        torch.bfloat16,
    )

    rel_diff = torch.mean(torch.abs(out.float() - ref_out.float())) / torch.mean(
        torch.abs(ref_out.float())
    )
    cosine = torch.nn.functional.cosine_similarity(
        out.float().flatten(),
        ref_out.float().flatten(),
        dim=0,
    )
    # Four-way split-K uses atomic BF16 reductions, so nondeterministic atomic
    # ordering can flap an output between adjacent BF16 values one ULP apart.
    assert rel_diff < 0.003
    assert cosine >= 0.99999


@pytest.mark.skipif(
    not FlashInferTrtllmFp8BlockLinearKernel.is_supported()[0],
    reason="FlashInfer's TRT-LLM block-FP8 GEMM runs on SM100 and SM103 only.",
)
@pytest.mark.parametrize("M", [1, 7, 32, 33, 64, 512])
@pytest.mark.parametrize(
    "N,K",
    [
        (12288, 2048),
        (2048, 4096),
        (1024, 2048),
        (2048, 512),
        (4096, 256),
        (2048, 384),  # K % 256 != 0: falls back to CUTLASS
        (576, 7168),
        (8192, 7168),
    ],
)
@torch.inference_mode()
def test_w8a8_block_fp8_trtllm_matmul(M, N, K):
    """The op returns what the kernel it selects returns: this device's planned
    skinny GEMM, else `cutlass_scaled_mm`. The skinny GEMM itself is checked in
    test_w8a8_block_fp8_trtllm_skinny_gemm."""
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
        get_skinny_fp8_block_gemm_plan,
        shape_dynamic_skinny_fp8_block_gemm,
    )

    g = torch.Generator(device="cuda").manual_seed(0)
    fp8 = torch.float8_e4m3fn
    A = (torch.randn(M, K, device="cuda", generator=g) / 4).to(fp8)
    B = (torch.randn(N, K, device="cuda", generator=g) / 4).to(fp8)
    As = (torch.rand(K // 128, M, device="cuda", generator=g) + 0.5).t()
    Bs = torch.rand((N + 127) // 128, K // 128, device="cuda", generator=g) + 0.5
    config = (get_skinny_fp8_block_gemm_plan(N, K) or {}).get(M)
    if config:
        ref = shape_dynamic_skinny_fp8_block_gemm(A, As, B, Bs, config)
    else:
        ref = ops.cutlass_scaled_mm(
            A, B.t(), out_dtype=torch.bfloat16, scale_a=As, scale_b=Bs.t()
        )
    out = torch.ops.vllm.trtllm_cutlass_fp8_block_gemm(A, B, As, Bs)
    assert torch.equal(out, ref)


@pytest.mark.skipif(
    not FlashInferTrtllmFp8BlockLinearKernel.is_supported()[0],
    reason="FlashInfer's TRT-LLM block-FP8 GEMM runs on SM100 and SM103 only.",
)
# Every entry of SM103_SKINNY_FP8_BLOCK_GEMM_PLANS; runs on SM100 too.
@pytest.mark.parametrize(
    "N,K,M",
    [
        *[
            (n, k, m)
            for n, k in [(2048, 4096), (1024, 2048), (2048, 512)]
            for m in (1, 2, 4)
        ],
        (6144, 2048, 2),
        (4608, 2048, 2),
        (2048, 2048, 2),
        (2048, 2048, 4),
        (512, 2048, 2),
        (512, 2048, 4),
    ],
)
@torch.inference_mode()
def test_w8a8_block_fp8_trtllm_skinny_gemm(N, K, M):
    """Every planned skinny block-FP8 GEMM config matches `cutlass_scaled_mm`."""
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_block_gemm import (
        SM103_SKINNY_FP8_BLOCK_GEMM_PLANS,
        shape_dynamic_skinny_fp8_block_gemm,
    )

    config = SM103_SKINNY_FP8_BLOCK_GEMM_PLANS[(N, K)][M]
    g = torch.Generator(device="cuda").manual_seed(0)
    fp8 = torch.float8_e4m3fn
    A = (torch.randn(M, K, device="cuda", generator=g) / 4).to(fp8)
    B = (torch.randn(N, K, device="cuda", generator=g) / 4).to(fp8)
    As = (torch.rand(K // 128, M, device="cuda", generator=g) + 0.5).t()
    Bs = torch.rand((N + 127) // 128, K // 128, device="cuda", generator=g) + 0.5
    ref = ops.cutlass_scaled_mm(
        A, B.t(), out_dtype=torch.bfloat16, scale_a=As, scale_b=Bs.t()
    )
    out = shape_dynamic_skinny_fp8_block_gemm(A, As, B, Bs, config)
    # Same operands; only the FP32 summation order differs.
    atol = ref.float().abs().max().item() * 2**-8
    torch.testing.assert_close(out, ref, rtol=2**-7, atol=atol)
