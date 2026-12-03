# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GeluAndMul(approximate="tanh") fused with dynamic NVFP4 quantization.

Reads ``[M, 2 * d]`` BF16 gate/up rows once, stacked ``[gate | up]`` or
interleaved in 16-column blocks ``[gate_16, up_16, ...]`` (the output of a
``gate_up_proj`` whose weights went through
``interleave_gate_up_nvfp4_weights``), and writes what the downstream NVFP4
linear consumes: ``[M, d / 2]`` packed E2M1 values (low nibble first)
and E4M3 scales, one per 16 values, in the 128x4 swizzled layout of
``scaled_fp4_quant(..., is_sf_swizzled_layout=True)``. The activation is
rounded to BF16 once, like the unfused activation output, and quantized with
``scaled_fp4_quant``'s arithmetic (``nvfp4_utils.cuh``). Every scale of the
padded ``[round_up(M, 128), round_up(d / 16, 4)]`` tile is written, so the
scale buffer may come from ``torch.empty``.
"""

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

FP8_DTYPE = current_platform.fp8_dtype()

# Scale groups (16 values each) per program: 1024 activation values (Triton fallback).
_GROUPS_PER_PROGRAM = 64
# Versioned C ABI symbol (v2 adds `gate_up_interleaved` before `stream_ptr`).
_CUDA_LAUNCHER_SYMBOL = "launch_gelu_tanh_mul_nvfp4_quant_v2"


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    candidate = Path(cuda_home) / "bin" / "nvcc"
    return str(candidate) if candidate.is_file() else None


def _compile_cuda_so(major: int, minor: int) -> Path | None:
    """Return a cached SM100+ shared library compiled from the `.cu` source."""
    cu_path = Path(__file__).with_name("gelu_tanh_nvfp4_quant.cu")
    if not cu_path.is_file():
        return None

    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    arch = f"sm_{major}{minor}a"
    compute = f"compute_{major}{minor}a"
    cache_dir = Path(envs.VLLM_CACHE_ROOT) / "mallow_kernels"
    cached_so = cache_dir / f"gelu_tanh_nvfp4_{arch}_{digest}.so"
    if cached_so.is_file():
        return cached_so

    nvcc = _find_nvcc()
    if nvcc is None:
        logger.warning(
            "nvcc not found; falling back to Triton for gelu_tanh_and_mul_nvfp4_quant."
        )
        return None

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_so = cache_dir / f".{cached_so.name}.{os.getpid()}.tmp.so"
    cmd = [
        nvcc,
        "-O3",
        "-gencode",
        f"arch={compute},code={arch}",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        str(cu_path),
        "-o",
        str(tmp_so),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp_so, cached_so)
    except (OSError, subprocess.CalledProcessError) as exc:
        tmp_so.unlink(missing_ok=True)
        detail = getattr(exc, "stderr", "") or str(exc)
        logger.warning(
            "Failed to compile %s for %s (%s); falling back to Triton.",
            cu_path.name,
            arch,
            detail.strip(),
        )
        return None
    return cached_so


def _load_symbol(so_path: Path):
    try:
        lib = ctypes.CDLL(str(so_path))
        return getattr(lib, _CUDA_LAUNCHER_SYMBOL)
    except (OSError, AttributeError) as exc:
        logger.warning(
            "Skipping %s without %s (%s).",
            so_path,
            _CUDA_LAUNCHER_SYMBOL,
            exc,
        )
        return None


@functools.lru_cache(maxsize=1)
def _load_cuda_launcher():
    """Load the SM100+ CUDA launcher, compiling and caching it on first use."""
    cap = current_platform.get_device_capability()
    if cap is None or cap.major < 10:
        return None
    prebuilt = Path(__file__).with_name("_gelu_tanh_nvfp4_cuda.so")
    so_path: Path | None = None
    fn = None
    if prebuilt.is_file():
        fn = _load_symbol(prebuilt)
        if fn is not None:
            so_path = prebuilt
    if fn is None:
        so_path = _compile_cuda_so(cap.major, cap.minor)
        if so_path is not None:
            fn = _load_symbol(so_path)
    if fn is None:
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = None
    logger.info(
        "Loaded SM%d%d CUDA GeGLU+NVFP4 kernel from %s",
        cap.major,
        cap.minor,
        so_path,
    )
    return fn


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["num_rows"])
def _gelu_tanh_and_mul_nvfp4_quant_kernel(
    x_ptr,  # [num_rows, 2 * d] bf16
    packed_ptr,  # [num_rows, d // 2] uint8
    sf_ptr,  # [round_up(num_rows, 128) * num_k_tiles * 4] uint8 (E4M3 bytes)
    global_scale_ptr,  # [1] fp32, the consumer's input_global_scale_inv
    num_rows,
    d,
    num_k_tiles,  # round_up(d // 16, 4) // 4
    GROUPS: tl.constexpr,
    INTERLEAVED: tl.constexpr,  # [gate_16, up_16, ...] instead of [gate | up]
):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    # Swizzled layout [m_tiles, k_tiles, 32, 4, 4]: row r, group g at
    # (r // 128, g // 4, r % 32, (r // 32) % 4, g % 4).
    sf_offsets = (
        ((row // 128) * num_k_tiles + groups // 4) * 512
        + (row % 32) * 16
        + ((row // 32) % 4) * 4
        + groups % 4
    )
    # Padding rows only need zeroed scale tiles; skip all activation & quant work.
    if row >= num_rows:
        tl.store(
            sf_ptr + sf_offsets,
            tl.zeros([GROUPS], dtype=tl.uint8),
            mask=groups < num_k_tiles * 4,
        )
        return

    num_groups = d // 16
    valid = groups < num_groups

    if INTERLEAVED:
        gate_cols = groups[:, None] * 32 + tl.arange(0, 16)[None, :]
        up_cols = gate_cols + 16
    else:
        gate_cols = groups[:, None] * 16 + tl.arange(0, 16)[None, :]
        up_cols = gate_cols + d
    row_ptr = x_ptr + row * 2 * d
    gate = tl.load(
        row_ptr + gate_cols,
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    up = tl.load(
        row_ptr + up_cols,
        mask=valid[:, None],
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)

    # GELU tanh approximation in fp32, in PyTorch's and gelu_tanh_and_mul's
    # operation order.
    gate_cube = gate * gate * gate
    inner = 0.7978845608028654 * (gate + 0.044715 * gate_cube)
    act = 0.5 * gate * (1.0 + tldevice.tanh(inner)) * up
    # One BF16 rounding, as the unfused activation output.
    act = act.to(tl.bfloat16).to(tl.float32)

    # scaled_fp4_quant's arithmetic (cvt_warp_fp16_to_fp4).
    global_scale = tl.load(global_scale_ptr)
    amax = tl.max(tl.abs(act), axis=1)
    sf = (global_scale * (amax * _rcp_approx(6.0))).to(tl.float8e4nv)
    sf_f32 = sf.to(tl.float32)
    out_scale = tl.where(
        sf_f32 != 0.0, _rcp_approx(sf_f32 * _rcp_approx(global_scale)), 0.0
    )
    scaled = act * out_scale[:, None]
    even, odd = tl.split(tl.reshape(scaled, [GROUPS, 8, 2]))
    # The CUDA kernel's instruction: byte = {high: odd, low: even}.
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 t; .reg .b32 w;"
        " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
        " mov.b32 w, {t, t, t, t}; and.b32 $0, w, 255; }",
        "=r,f,f",
        [even, odd],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    packed_cols = groups[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(packed_ptr + row * (d // 2) + packed_cols, packed, mask=valid[:, None])

    tl.store(
        sf_ptr + sf_offsets,
        sf.to(tl.uint8, bitcast=True),
        mask=groups < num_k_tiles * 4,
    )


def _gelu_tanh_and_mul_nvfp4_quant(
    result: torch.Tensor,
    result_block_scale: torch.Tensor,
    input: torch.Tensor,
    input_global_scale: torch.Tensor,
    gate_up_interleaved: bool = False,
) -> None:
    num_rows, two_d = input.shape
    d = two_d // 2
    num_k_tiles = round_up(d // 16, 4) // 4
    padded_rows = round_up(num_rows, 128)
    assert input.dtype == torch.bfloat16 and input.is_contiguous()
    assert d % 16 == 0, f"d must be a multiple of 16, got {d}"
    assert result.dtype == torch.uint8 and result.shape == (num_rows, d // 2)
    assert result.is_contiguous() and result_block_scale.is_contiguous()
    assert result_block_scale.numel() * result_block_scale.element_size() == (
        padded_rows * num_k_tiles * 4
    )
    if num_rows == 0:
        return
    if (
        current_platform.has_device_capability(100)
        and (input.data_ptr() & 15) == 0
        and (result.data_ptr() & 7) == 0
        and (result_block_scale.data_ptr() & 15) == 0
    ):
        cuda_fn = _load_cuda_launcher()
        if cuda_fn is not None:
            stream_ptr = torch.cuda.current_stream(input.device).cuda_stream
            cuda_fn(
                input.data_ptr(),
                result.data_ptr(),
                result_block_scale.data_ptr(),
                input_global_scale.data_ptr(),
                num_rows,
                d,
                num_k_tiles,
                1,  # approx_tanh: SM100+ tanh.approx.f32
                int(gate_up_interleaved),
                stream_ptr,
            )
            return
    grid = (padded_rows, triton.cdiv(num_k_tiles * 4, _GROUPS_PER_PROGRAM))
    _gelu_tanh_and_mul_nvfp4_quant_kernel[grid](
        input,
        result,
        result_block_scale.view(torch.uint8),
        input_global_scale,
        num_rows,
        d,
        num_k_tiles,
        GROUPS=_GROUPS_PER_PROGRAM,
        INTERLEAVED=gate_up_interleaved,
        num_warps=4,
    )


def _gelu_tanh_and_mul_nvfp4_quant_fake(
    result: torch.Tensor,
    result_block_scale: torch.Tensor,
    input: torch.Tensor,
    input_global_scale: torch.Tensor,
    gate_up_interleaved: bool = False,
) -> None:
    return None


if current_platform.is_cuda():
    direct_register_custom_op(
        op_name="gelu_tanh_and_mul_nvfp4_quant",
        op_func=_gelu_tanh_and_mul_nvfp4_quant,
        mutates_args=["result", "result_block_scale"],
        fake_impl=_gelu_tanh_and_mul_nvfp4_quant_fake,
    )


def gelu_tanh_and_mul_nvfp4_supported(
    act_fn: torch.nn.Module, x: torch.Tensor, linear: LinearBase
) -> bool:
    """Whether the fused producer can feed `linear` from `x`."""
    scale = getattr(linear, "input_global_scale_inv", None)
    return (
        getattr(act_fn, "approximate", None) == "tanh"
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] % 32 == 0
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.numel() == 1
    )


def gelu_tanh_and_mul_nvfp4_dynamic(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """GeluAndMul(approximate="tanh") + NVFP4 dynamic quantization."""
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    x = x.reshape(-1, x.shape[-1])
    num_tokens = x.shape[0]
    result = torch.empty((num_tokens, d // 2), dtype=torch.uint8, device=x.device)
    # int32-packed like scaled_fp4_quant's allocator (create_fp4_scale_tensor).
    block_scale = torch.empty(
        (round_up(num_tokens, 128), round_up(d // 16, 4) // 4),
        dtype=torch.int32,
        device=x.device,
    ).view(FP8_DTYPE)
    # The reciprocal global scale, as the unfused scaled_fp4_quant path uses.
    torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant(
        result, block_scale, x, linear.input_global_scale_inv
    )
    return QuantizedActivation(
        data=result.view(out_shape[:-1] + (d // 2,)),
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=out_shape,
        quant_key=kNvfp4Dynamic,
    )
