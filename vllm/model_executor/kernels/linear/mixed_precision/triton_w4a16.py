# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton-based W4A16 and W8A16 GEMM kernel for ROCm MI300.

Implements fused int4/int8-weight dequantization + fp16 GEMM in a single kernel,
using GPTQ sequential packing (8 int4 values per int32, shifts [0,4,...,28], or
4 int8 values per int32, shifts [0,8,16,24]).
Plugs into the MPLinearKernel selection system and is preferred over
MarlinLinearKernel/ExllamaLinearKernel on ROCm.

Weight layout expected by this kernel (post-process_weights_after_loading):
  qweight: [K, N//8]  int32  — rows=K (input), cols=N//8 (N is packed)
  scales:  [K//G, N]  fp16/bf16
  qzeros:  [K//G, N//8]  int32  (optional; None for symmetric uint4b8)

Checkpoint layout from compressed_tensors_wNa16 create_weights:
  weight_packed:     [N, K//8]  int32  (output_dim=0, input_dim=1, packed_dim=1)
  weight_scale:      [N, K//G]  fp16   (output_dim=0, input_dim=1)
  weight_zero_point: [N//8, K//G]  int32 (output_dim=0, packed_dim=0)
"""

import torch

from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

TRITON_W4A16_SUPPORTED_GROUP_SIZES = [-1, 16, 32, 64, 128, 256]
TRITON_W4A16_SUPPORTED_QUANT_TYPES = [
    scalar_types.uint4b8,  # symmetric GPTQ (bias=8)
    scalar_types.uint4,  # asymmetric with explicit zeros
    scalar_types.uint8b128,  # symmetric int8 (bias=128)
]


@triton.jit
def triton_w4a16_gemm_kernel(
    # Pointers
    a_ptr,  # [M, K]  fp16/bf16 activations
    b_ptr,  # [K, N//8]  int32 packed 4-bit weights (N is the packed dim)
    scales_ptr,  # [K//G, N]  fp16/bf16 scales
    zeros_ptr,  # [K//G, N//8]  int32 packed zeros (unused when HAS_ZP=False)
    c_ptr,  # [M, N]  fp16/bf16 output
    # Dimensions
    M,
    N,
    K,
    # Strides
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,  # stride in b along the packed N//8 dim
    stride_cm,
    stride_cn,
    # Quantization parameters
    group_size,
    # Whether explicit zero points are provided
    HAS_ZP: tl.constexpr,
    # Zero bias used when HAS_ZP is False (e.g. 8 for uint4b8)
    ZP_BIAS: tl.constexpr,
    # Weight bits: 4 (8 values per int32) or 8 (4 values per int32)
    BITS: tl.constexpr,
    # Block sizes (tuned for MI300 wavefront=64)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Fused W4A16 GEMM: C[M,N] = A[M,K] @ dequant(B)[K,N].

    With SPLIT_K > 1, program_id(2) selects a contiguous range of K tiles and
    c_ptr is an fp32 [SPLIT_K, M, N] partials buffer.

    B is stored as [K, N//8] int32 using GPTQ sequential packing:
      each int32 packs 8 consecutive N-values at bit offsets [0,4,8,12,16,20,24,28].

    Dequant: w_fp = (w_int4 - zero) * scale
      HAS_ZP=True:  zero is loaded from zeros_ptr and unpacked
      HAS_ZP=False: zero = ZP_BIAS constant (e.g. 8 for uint4b8 symmetric)
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    # Row/col offsets for this tile
    # int64 rows: offs_m * stride_am and offs_m * stride_cm pass 2**31 for large M
    offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    PACK: tl.constexpr = 32 // BITS
    MASK: tl.constexpr = (1 << BITS) - 1

    # b/zeros are stored with N packed: N//PACK int32 columns per K row
    offs_bn = pid_n * (BLOCK_N // PACK) + tl.arange(0, BLOCK_N // PACK)

    # GPTQ sequential shifts tiled across BLOCK_N: column j gets
    # shift (j % PACK) * BITS, e.g. [0,4,...,28] repeating for int4.
    shifts_row = tl.arange(0, PACK) * BITS  # [PACK]
    shifts_1d_2d = tl.broadcast_to(shifts_row[None, :], (BLOCK_N // PACK, PACK))
    shifts_1d = tl.reshape(shifts_1d_2d, (BLOCK_N,))  # [BLOCK_N]
    # Broadcast to [BLOCK_K, BLOCK_N] for weight unpacking
    shifts = tl.broadcast_to(shifts_1d[None, :], (BLOCK_K, BLOCK_N))

    # Scales column offsets: full N-width (one scale per output neuron)
    offs_sn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    k_tiles = tl.cdiv(K, BLOCK_K)
    if SPLIT_K == 1:
        k_tile_begin = 0
        k_tile_end = k_tiles
    else:
        tiles_per_split = tl.cdiv(k_tiles, SPLIT_K)
        k_tile_begin = pid_k * tiles_per_split
        k_tile_end = tl.minimum(k_tile_begin + tiles_per_split, k_tiles)

    for k_start in range(k_tile_begin, k_tile_end):
        offs_k = k_start * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K

        # ---- Load activations A: [BLOCK_M, BLOCK_K] ----
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        mask_a = (offs_m[:, None] < M) & mask_k[None, :]
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)

        # ---- Load packed weights B: [BLOCK_K, BLOCK_N//PACK] int32 ----
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        mask_b = mask_k[:, None] & (offs_bn[None, :] < N // PACK)
        b_packed = tl.load(b_ptrs, mask=mask_b, other=0)

        # ---- Unpack weights → [BLOCK_K, BLOCK_N] ----
        # tl.interleave(x, x) doubles the last dim by interleaving.
        # Starting from [BLOCK_K, BLOCK_N//PACK], log2(PACK) interleaves give
        # [BLOCK_K, BLOCK_N], where each int32 is replicated PACK times.
        b = tl.interleave(b_packed, b_packed)
        b = tl.interleave(b, b)
        if BITS == 4:
            b = tl.interleave(b, b)
        # Extract the correct BITS-wide value for each output column
        b = (b >> shifts) & MASK

        # ---- Compute scale/zero group row index ----
        group_idx = (k_start * BLOCK_K) // group_size

        # ---- Load scales: [BLOCK_N] → broadcast to [BLOCK_K, BLOCK_N] ----
        scale_offset = group_idx * N + offs_sn
        scale_mask = offs_sn < N
        scales = tl.load(scales_ptr + scale_offset, mask=scale_mask, other=1.0)
        scales = tl.broadcast_to(scales[None, :], (BLOCK_K, BLOCK_N))

        # ---- Load / compute zeros ----
        if HAS_ZP:
            # Load packed zeros row: [BLOCK_N//PACK] int32
            zero_offset = group_idx * (N // PACK) + offs_bn
            zero_mask = offs_bn < N // PACK
            z_packed = tl.load(zeros_ptr + zero_offset, mask=zero_mask, other=0)
            # Unpack to [BLOCK_N] using same interleave+shift pattern
            z = tl.interleave(z_packed, z_packed)
            z = tl.interleave(z, z)
            if BITS == 4:
                z = tl.interleave(z, z)
            z = (z >> shifts_1d) & MASK
            z = tl.broadcast_to(z[None, :], (BLOCK_K, BLOCK_N))
        else:
            z = tl.full((BLOCK_K, BLOCK_N), ZP_BIAS, dtype=tl.int32)

        # ---- Dequantize: (w - zero) * scale ----
        b_fp = (b - z).to(a.dtype) * scales

        # ---- Accumulate ----
        accumulator += tl.dot(a, b_fp, out_dtype=tl.float32)

    # ---- Store output C: [BLOCK_M, BLOCK_N] ----
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    mask_c = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptrs, accumulator.to(c_ptr.type.element_ty), mask=mask_c)
    else:
        tl.store(c_ptrs + pid_k * M * N, accumulator, mask=mask_c)


@triton.jit
def triton_w4a16_splitk_reduce_kernel(
    partials_ptr,
    c_ptr,
    MN,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum fp32 [SPLIT_K, M*N] partials in fixed order; one cast to c dtype."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.load(partials_ptr + offs, mask=mask, other=0.0)
    for s in tl.static_range(1, SPLIT_K):
        acc += tl.load(partials_ptr + s * MN + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, acc.to(c_ptr.type.element_ty), mask=mask)


def _pow2_split_k(grid_mn: int, K: int, min_k: int, max_split: int, max_wgs: int):
    split_k = 1
    while (
        split_k * 2 <= max_split
        and grid_mn * split_k * 2 <= max_wgs
        and K // (split_k * 2) >= min_k
    ):
        split_k *= 2
    return split_k


def _gfx950_config(M: int, N: int, K: int) -> tuple[int, int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps) for MI355X (gfx950).

    Decode shapes are weight-streaming bound and launch too few workgroups
    with a 2D grid, so K is split until the grid reaches ~8 workgroups per CU.
    Fitted to a sweep over Qwen3.8-27B and Llama-3 projections (TP1/TP8).
    """
    num_cus = num_compute_units()
    if M <= 64:
        block_m = 16 if M <= 16 else 32 if M <= 32 else 64
        if K <= 1024:
            return block_m, 32, 128, 1, 8
        block_n, block_k, num_warps = (128, 64, 8) if M <= 16 else (64, 64, 4)
        grid_mn = triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        split_k = _pow2_split_k(grid_mn, K, 256, 32, 8 * num_cus)
        return block_m, block_n, block_k, split_k, num_warps
    for block_m in (256, 128, 64):
        grid_mn = triton.cdiv(M, block_m) * triton.cdiv(N, 128)
        if block_m <= M and 4 * grid_mn >= num_cus:
            break
    block_k = 64 if block_m == 256 else 128
    split_k = _pow2_split_k(grid_mn, K, 512, 2, 3 * num_cus)
    return block_m, 128, block_k, split_k, 8


def _triton_w4a16_gemm_impl(
    a: torch.Tensor,  # [M, K] fp16/bf16
    b_q: torch.Tensor,  # [K, N//8] int32
    scales: torch.Tensor,  # [K//G, N] fp16/bf16
    qzeros: torch.Tensor | None,  # [K//G, N//8] int32, or None
    group_size: int,
    zp_bias: int = 8,  # bias for uint4b8 when qzeros is None
    bits: int = 4,
) -> torch.Tensor:
    """Fused W4A16/W8A16 GEMM using GPTQ-packed int4 or int8 weights.

    Args:
        a:          Activation matrix [M, K], float16 or bfloat16.
        b_q:        Packed weight matrix [K, N//pack], int32 (GPTQ sequential),
                    where pack = 32 // bits.
        scales:     Per-group scales [K//G, N], same dtype as a.
        qzeros:     Per-group packed zero points [K//G, N//pack] int32, or None
                    for symmetric quantization (uses zp_bias instead).
        group_size: Quantization group size (resolved from -1 to K by caller).
        zp_bias:    Constant zero used when qzeros is None (default 8 for uint4b8).
        bits:       Weight bit width, 4 or 8.

    Returns:
        Output matrix [M, N], same dtype as a.

    """
    assert a.is_contiguous(), "Activation matrix must be contiguous"
    assert b_q.is_contiguous(), "Weight matrix must be contiguous"
    assert scales.is_contiguous(), "Scales must be contiguous"

    assert bits in (4, 8), f"Unsupported weight bits: {bits}"
    pack = 32 // bits
    M, K = a.shape
    N = b_q.shape[1] * pack

    assert b_q.shape == (K, N // pack), (
        f"b_q shape mismatch: {b_q.shape} vs ({K}, {N // pack})"
    )
    assert scales.shape == (K // group_size, N), (
        f"scales shape mismatch: {scales.shape} vs ({K // group_size}, {N})"
    )
    if qzeros is not None:
        assert qzeros.shape == (K // group_size, N // pack), (
            f"qzeros shape mismatch: {qzeros.shape}"
        )

    c = torch.empty((M, N), dtype=a.dtype, device=a.device)

    has_zp = qzeros is not None
    # Provide a dummy pointer when HAS_ZP=False (Triton requires a valid ptr)
    zeros_ptr = qzeros if has_zp else b_q

    SPLIT_K, launch_kwargs = 1, {}
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx1x, on_gfx950

        if on_gfx950():
            BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps = _gfx950_config(M, N, K)
            # Triton's default 32x32 MFMA for BLOCK_M >= 32 is ~20% slower here.
            launch_kwargs = dict(
                num_warps=num_warps, num_stages=2, matrix_instr_nonkdim=16
            )
        elif on_gfx1x():
            # Tuned for RDNA 3.5 (gfx1151, 40 CUs, 32-wide wavefronts).
            if M <= 32:
                BLOCK_M, BLOCK_N, BLOCK_K = 32, 32, 64
            elif M <= 64:
                BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
            else:
                BLOCK_M, BLOCK_N, BLOCK_K = 128, 32, 64
        else:
            # Tuned for MI300 (gfx942, 304 CUs, 64-wide wavefronts).
            if M <= 32:
                BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 32
            elif M <= 64:
                BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
            else:
                BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32
    else:
        if M <= 32:
            BLOCK_M, BLOCK_N, BLOCK_K = 32, 64, 32
        elif M <= 64:
            BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
        else:
            BLOCK_M, BLOCK_N, BLOCK_K = 128, 128, 32

    # The kernel loads scales/zeros for a single group per BLOCK_K tile
    # (one group index per iteration). If BLOCK_K > group_size, rows at the tail
    # of the tile dequantize with the wrong group's scales, silently
    # corrupting the output. Clamp BLOCK_K to group_size to keep one
    # scale group per tile. A single group (channelwise, group_size == K) needs
    # no clamp, and clamping to a non-power-of-two K would not compile.
    if group_size < BLOCK_K and group_size < K:
        BLOCK_K = group_size
    SPLIT_K = min(SPLIT_K, triton.cdiv(K, BLOCK_K))

    out = c
    if SPLIT_K > 1:
        out = torch.empty((SPLIT_K, M, N), dtype=torch.float32, device=a.device)

    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), SPLIT_K)

    triton_w4a16_gemm_kernel[grid](
        a,
        b_q,
        scales,
        zeros_ptr,
        out,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b_q.stride(0),
        b_q.stride(1),
        c.stride(0),
        c.stride(1),
        group_size=group_size,
        HAS_ZP=has_zp,
        ZP_BIAS=zp_bias,
        BITS=bits,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        **launch_kwargs,
    )
    if SPLIT_K > 1:
        reduce_block = 1024
        triton_w4a16_splitk_reduce_kernel[(triton.cdiv(M * N, reduce_block),)](
            out, c, M * N, SPLIT_K=SPLIT_K, BLOCK=reduce_block
        )
    return c


def _triton_w4a16_gemm_fake(
    a: torch.Tensor,
    b_q: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
    bits: int = 4,
) -> torch.Tensor:
    return torch.empty(
        (a.size(0), b_q.size(1) * (32 // bits)), dtype=a.dtype, device=a.device
    )


direct_register_custom_op(
    op_name="triton_w4a16_gemm",
    op_func=_triton_w4a16_gemm_impl,
    mutates_args=[],
    fake_impl=_triton_w4a16_gemm_fake,
)


def triton_w4a16_gemm(
    a: torch.Tensor,
    b_q: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor | None,
    group_size: int,
    zp_bias: int = 8,
    bits: int = 4,
) -> torch.Tensor:
    return torch.ops.vllm.triton_w4a16_gemm(
        a, b_q, scales, qzeros, group_size, zp_bias, bits
    )


class TritonW4A16LinearKernel(MPLinearKernel):
    """Triton-based W4A16 GEMM kernel for ROCm (MI300 and newer) and XPU.

    Supports GPTQ-format int4 weights (uint4b8 symmetric, uint4 asymmetric)
    and, on ROCm and XPU, symmetric int8 weights (uint8b128) with grouped
    quantization.
    Weight tensors are transposed from the compressed-tensors checkpoint layout
    to the kernel's [K, N//pack] layout.
    """

    SUPPORTED_QUANT_TYPES = TRITON_W4A16_SUPPORTED_QUANT_TYPES

    @classmethod
    def get_min_capability(cls) -> int:
        # Triton handles capability checks itself
        return 0

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
            return False, "TritonW4A16LinearKernel requires CUDA, ROCm or XPU"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type {c.weight_type} not supported; "
                    f"supported: {cls.SUPPORTED_QUANT_TYPES}"
                ),
            )

        if current_platform.is_cuda() and (
            c.weight_type.size_bits == 8 or c.group_size == 16
        ):
            return False, "8-bit weights and group size 16 are ROCm/XPU-only"

        if c.act_type not in (torch.float16, torch.bfloat16):
            return False, "Only float16/bfloat16 activations are supported"

        N = c.partition_weight_shape[1]
        pack = 32 // c.weight_type.size_bits
        if N % pack != 0:
            return (
                False,
                (
                    f"Output features ({N}) must be divisible by {pack} "
                    f"({pack} values packed per int32)"
                ),
            )

        gs = c.group_size
        if (
            gs not in TRITON_W4A16_SUPPORTED_GROUP_SIZES
            and gs != c.full_weight_shape[0]
        ):
            return (
                False,
                (
                    f"Group size {gs} not supported; "
                    f"supported: {TRITON_W4A16_SUPPORTED_GROUP_SIZES} "
                    f"or full K ({c.full_weight_shape[0]})"
                ),
            )

        K = c.partition_weight_shape[0]
        eff_gs = gs if gs != -1 else K
        if K % eff_gs != 0:
            return (False, f"Input features {K} not divisible by group size {eff_gs}")

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Convert compressed-tensors checkpoint layout to kernel layout.

        Checkpoint (from compressed_tensors_wNa16.create_weights):
          weight_packed:     [N, K//8]  int32   input_dim=1, output_dim=0, packed_dim=1
          weight_scale:      [N, K//G]  fp16    input_dim=1, output_dim=0
          weight_zero_point: [N//8, K//G] int32  output_dim=0, packed_dim=0

        Kernel needs:
          qweight: [K, N//8]  int32   (transpose weight_packed)
          scales:  [K//G, N]  fp16    (transpose weight_scale)
          qzeros:  [K//G, N//8] int32 (transpose weight_zero_point)
        """

        # ---- Transform qweight: [N, K//8] → [K//8, N] → back to [K, N//8] ----
        # permute_param_layout_(x, input_dim=0, output_dim=1) rearranges so that
        # the input(K) dimension is at physical dim 0 and output(N) at dim 1.
        # Checkpoint has input_dim=1, output_dim=0, packed_dim=1 (K is packed).
        # After permute we get [K//8, N] (K packed at dim 0, N at dim 1).
        # The kernel wants [K, N//8] (K at dim 0, N packed at dim 1), so we
        # then transpose: [K//8, N].T = [N, K//8] — that's not right.
        #
        # Actually we need to change WHAT is packed:
        #   Original packing: K packed into K//8 (8 K-values per int32)
        #   Kernel packing:   N packed into N//8 (8 N-values per int32)
        # These require a full repack, not just a transpose.
        #
        # Simple approach: unpack → transpose the full [N, K] → repack as [K, N//8].
        # This is done CPU-side at load time (one-time cost).
        def repack_w_q(x: BasevLLMParameter) -> BasevLLMParameter:
            bits = self.config.weight_type.size_bits
            pack = 32 // bits
            mask = (1 << bits) - 1
            # x.data is [N, K//pack] int32, K packed (GPTQ checkpoint format)
            # Step 1: bring to [N, K//pack] with output(N) at dim 0
            permute_param_layout_(x, input_dim=1, output_dim=0, packed_dim=1)
            w = x.data  # [N, K//pack] int32

            N_dim, K_packed = w.shape
            K_dim = K_packed * pack
            # Step 2: unpack to [N, K] int32 (vectorized)
            shifts = torch.arange(pack, device=w.device, dtype=torch.int32) * bits
            w_unpacked = ((w.unsqueeze(-1) >> shifts) & mask).reshape(N_dim, K_dim)
            # Step 3: transpose to [K, N] int32
            w_KN = w_unpacked.t().contiguous()
            # Step 4: repack N into N//pack int32 values → [K, N//pack] (vectorized)
            w_repacked = torch.sum(
                (w_KN.view(K_dim, N_dim // pack, pack) & mask) << shifts,
                dim=2,
                dtype=torch.int32,
            )
            x.data = w_repacked.contiguous()
            return x

        def repack_w_s(x: BasevLLMParameter) -> BasevLLMParameter:
            # x.data is [N, K//G] fp16, bring to [K//G, N]
            permute_param_layout_(x, input_dim=1, output_dim=0)
            x.data = x.data.t().contiguous()
            return x

        self._transform_param(layer, self.w_q_name, repack_w_q)
        self._transform_param(layer, self.w_s_name, repack_w_s)

        if self.w_zp_name is not None:
            zp = getattr(layer, self.w_zp_name, None)
            if zp is not None:
                # Kernel needs [K//G, N//8]:
                #        input(K) at dim 0, output(N) packed at dim 1.
                # AutoGPTQ:
                #        output_dim=1 -> already [K//G, N//8], no transpose.
                # compressed-tensors:
                #        output_dim=0 -> [N//8, K//G], needs transpose.
                # None (unknown):
                #        infer from shape; if square (ambiguous), default to transpose.
                zp_output_dim = getattr(zp, "output_dim", None)
                if zp_output_dim is not None:
                    needs_transpose = zp_output_dim != 1
                else:
                    # in case output_dim is None
                    c = self.config
                    K, N = c.partition_weight_shape
                    group_size = c.group_size if c.group_size != -1 else K
                    pack = 32 // c.weight_type.size_bits
                    expected_shape = (K // group_size, N // pack)
                    transposed_shape = (N // pack, K // group_size)
                    if (
                        tuple(zp.data.shape) == expected_shape
                        and expected_shape != transposed_shape
                    ):
                        needs_transpose = False
                    else:
                        needs_transpose = True
                zp_data = (
                    zp.data.t().contiguous()
                    if needs_transpose
                    else zp.data.contiguous()
                )
                replace_parameter(
                    layer,
                    self.w_zp_name,
                    torch.nn.Parameter(zp_data, requires_grad=False),
                )

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        c = self.config
        w_q, w_s, w_zp = self._get_weight_params(layer)

        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        K = c.partition_weight_shape[0]
        group_size = c.group_size if c.group_size != -1 else K

        # For symmetric types (uint4b8), use the scalar bias; no zeros tensor
        if c.weight_type.has_bias():
            zp_bias = c.weight_type.bias
            w_zp = None  # symmetric: ignore qzeros, use scalar bias instead
        else:
            zp_bias = 0

        output = triton_w4a16_gemm(
            a=x_2d,
            b_q=w_q,
            scales=w_s,
            qzeros=w_zp,
            group_size=group_size,
            zp_bias=zp_bias,
            bits=c.weight_type.size_bits,
        )

        if bias is not None:
            output.add_(bias)

        return output.reshape(out_shape)
