# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused SM100+ CUDA+PDL kernel for Gemma 4's post-attention-to-MLP boundary.

Fuses:
    residual_out = post_attention_layernorm(attn_out) + residual
    mlp_in_nvfp4 = nvfp4_quant(pre_feedforward_layernorm(residual_out))

Eliminates the separate ``scaled_fp4_quant`` launch and the ``[M, H]`` BF16
round-trip before ``gate_up_proj`` while emitting a ``QuantizedActivation``
(``kNvfp4Dynamic``) with 128x4 swizzled block scales and zeroed padding rows.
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
from vllm._custom_ops import scaled_fp4_quant
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

FP8_DTYPE = current_platform.fp8_dtype()
_CUDA_LAUNCHER_SYMBOL = "launch_gemma4_post_attn_pre_ff_nvfp4_v1"
_SUPPORTED_HIDDEN_SIZES = frozenset((1024, 1536, 2560, 2816, 5376))
_IS_SM100_CUDA = current_platform.is_cuda() and current_platform.has_device_capability(
    100
)


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    candidate = Path(cuda_home) / "bin" / "nvcc"
    return str(candidate) if candidate.is_file() else None


def _compile_cuda_so(major: int, minor: int) -> Path | None:
    """Return a cached SM100+ shared library compiled from the `.cu` source."""
    cu_path = Path(__file__).with_name("gemma4_post_attn_nvfp4_fusion.cu")
    if not cu_path.is_file():
        return None

    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    arch = f"sm_{major}{minor}a"
    compute = f"compute_{major}{minor}a"
    cache_dir = Path(envs.VLLM_CACHE_ROOT) / "mallow_kernels"
    cached_so = cache_dir / f"gemma4_post_attn_nvfp4_{arch}_{digest}.so"
    if cached_so.is_file():
        return cached_so

    nvcc = _find_nvcc()
    if nvcc is None:
        logger.warning(
            "nvcc not found; skipping fused Gemma 4 post-attn+pre-ff+NVFP4 kernel."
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
            "Failed to compile %s for %s (%s); using unfused path.",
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
    prebuilt = Path(__file__).with_name("_gemma4_post_attn_nvfp4_fusion.so")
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
        ctypes.c_void_p,  # attn_out_ptr
        ctypes.c_void_p,  # residual_in_ptr
        ctypes.c_void_p,  # post_w_ptr
        ctypes.c_void_p,  # pre_w_ptr
        ctypes.c_void_p,  # global_scale_ptr
        ctypes.c_void_p,  # residual_out_ptr
        ctypes.c_void_p,  # fp4_out_ptr
        ctypes.c_void_p,  # sf_out_ptr
        ctypes.c_int64,  # num_rows
        ctypes.c_int,  # hidden_size
        ctypes.c_float,  # post_eps
        ctypes.c_float,  # pre_eps
        ctypes.c_void_p,  # stream_ptr
    ]
    fn.restype = ctypes.c_int
    logger.info(
        "Loaded SM%d%d CUDA Gemma 4 post-attn+pre-ff+NVFP4 kernel from %s",
        cap.major,
        cap.minor,
        so_path,
    )
    return fn


def _unfused_fallback_into(
    residual_out: torch.Tensor,
    fp4_out: torch.Tensor,
    sf_out: torch.Tensor,
    attn_out: torch.Tensor,
    residual_in: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> None:
    x_f32 = attn_out.float()
    inv_rms1 = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + post_eps)
    post = (x_f32 * inv_rms1 * post_w.float()).to(torch.bfloat16)
    res_new = (post + residual_in).to(torch.bfloat16)
    residual_out.copy_(res_new)

    r_f32 = res_new.float()
    inv_rms2 = torch.rsqrt(r_f32.pow(2).mean(dim=-1, keepdim=True) + pre_eps)
    pre = (r_f32 * inv_rms2 * pre_w.float()).to(torch.bfloat16)
    packed, scale = scaled_fp4_quant(
        pre,
        input_global_scale_inv,
        is_sf_swizzled_layout=True,
        backend="flashinfer-cutedsl",
    )
    fp4_out.copy_(packed)
    sf_out.view(torch.uint8).copy_(scale.view(torch.uint8))


def _gemma4_post_attn_pre_ff_nvfp4_op(
    residual_out: torch.Tensor,
    fp4_out: torch.Tensor,
    sf_out: torch.Tensor,
    attn_out: torch.Tensor,
    residual_in: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> None:
    num_rows, hidden_size = attn_out.shape
    if num_rows == 0:
        return
    if (
        hidden_size in _SUPPORTED_HIDDEN_SIZES
        and current_platform.has_device_capability(100)
        and (attn_out.data_ptr() & 15) == 0
        and (residual_in.data_ptr() & 15) == 0
        and (post_w.data_ptr() & 15) == 0
        and (pre_w.data_ptr() & 15) == 0
        and (residual_out.data_ptr() & 15) == 0
        and (fp4_out.data_ptr() & 7) == 0
        and (sf_out.data_ptr() & 3) == 0
    ):
        cuda_fn = _load_cuda_launcher()
        if cuda_fn is not None:
            stream_ptr = torch.cuda.current_stream(attn_out.device).cuda_stream
            rc = cuda_fn(
                attn_out.data_ptr(),
                residual_in.data_ptr(),
                post_w.data_ptr(),
                pre_w.data_ptr(),
                input_global_scale_inv.data_ptr(),
                residual_out.data_ptr(),
                fp4_out.data_ptr(),
                sf_out.data_ptr(),
                num_rows,
                hidden_size,
                float(post_eps),
                float(pre_eps),
                stream_ptr,
            )
            assert rc == 0, f"gemma4_post_attn_pre_ff_nvfp4 failed with rc={rc}"
            return
    _unfused_fallback_into(
        residual_out,
        fp4_out,
        sf_out,
        attn_out,
        residual_in,
        post_w,
        pre_w,
        input_global_scale_inv,
        post_eps,
        pre_eps,
    )


def _gemma4_post_attn_pre_ff_nvfp4_fake(
    residual_out: torch.Tensor,
    fp4_out: torch.Tensor,
    sf_out: torch.Tensor,
    attn_out: torch.Tensor,
    residual_in: torch.Tensor,
    post_w: torch.Tensor,
    pre_w: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> None:
    return None


if current_platform.is_cuda():
    direct_register_custom_op(
        op_name="gemma4_post_attn_pre_ff_nvfp4",
        op_func=_gemma4_post_attn_pre_ff_nvfp4_op,
        mutates_args=["residual_out", "fp4_out", "sf_out"],
        fake_impl=_gemma4_post_attn_pre_ff_nvfp4_fake,
    )


def is_gemma4_post_attn_pre_ff_nvfp4_available(hidden_size: int) -> bool:
    """Whether the SM100+ CUDA kernel can be loaded for `hidden_size`.

    Call at module __init__ time (outside torch.compile) to avoid tracing
    filesystem/ctypes setup inside Dynamo.
    """
    return (
        envs.VLLM_GEMMA4_FUSE_A8_NVFP4
        and not envs.VLLM_BATCH_INVARIANT
        and hidden_size in _SUPPORTED_HIDDEN_SIZES
        and _IS_SM100_CUDA
        and _load_cuda_launcher() is not None
    )


def gemma4_post_attn_pre_ff_nvfp4_supported(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    gate_up_proj: LinearBase,
) -> bool:
    """Whether the fused post-attn + pre-ff + NVFP4 producer can feed `gate_up_proj`.

    Pure tensor/attribute checks only so torch.compile traces it without
    graph breaks.
    """
    if not envs.VLLM_GEMMA4_FUSE_A8_NVFP4 or envs.VLLM_BATCH_INVARIANT:
        return False
    if not (_IS_SM100_CUDA and get_input_quant_key(gate_up_proj) == kNvfp4Dynamic):
        return False
    scale = getattr(gate_up_proj, "input_global_scale_inv", None)
    return (
        attn_out.is_cuda
        and residual.is_cuda
        and attn_out.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and attn_out.shape == residual.shape
        and attn_out.is_contiguous()
        and residual.is_contiguous()
        and attn_out.shape[-1] in _SUPPORTED_HIDDEN_SIZES
        and post_attention_layernorm.has_weight
        and pre_feedforward_layernorm.has_weight
        and post_attention_layernorm.variance_size_override is None
        and pre_feedforward_layernorm.variance_size_override is None
        and post_attention_layernorm.weight.dtype == torch.bfloat16
        and pre_feedforward_layernorm.weight.dtype == torch.bfloat16
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.numel() == 1
    )


def maybe_gemma4_post_attn_pre_ff_nvfp4(
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    post_attention_layernorm: RMSNorm,
    pre_feedforward_layernorm: RMSNorm,
    gate_up_proj: LinearBase,
) -> tuple[torch.Tensor | QuantizedActivation, torch.Tensor]:
    """Run fused post-attn norm + residual add + pre-ff norm + NVFP4 quant when
    supported, else fall back to the unfused RMSNorm pair."""
    if not gemma4_post_attn_pre_ff_nvfp4_supported(
        attn_out,
        residual,
        post_attention_layernorm,
        pre_feedforward_layernorm,
        gate_up_proj,
    ):
        hidden_states = post_attention_layernorm(attn_out)
        return pre_feedforward_layernorm(hidden_states, residual)

    orig_shape = attn_out.shape
    hidden_size = orig_shape[-1]
    attn_2d = attn_out.reshape(-1, hidden_size)
    res_2d = residual.reshape(-1, hidden_size)
    num_tokens = attn_2d.shape[0]

    residual_out = torch.empty_like(res_2d)
    fp4_out = torch.empty(
        (num_tokens, hidden_size // 2), dtype=torch.uint8, device=attn_out.device
    )
    sf_out = torch.empty(
        (round_up(num_tokens, 128), round_up(hidden_size // 16, 4) // 4),
        dtype=torch.int32,
        device=attn_out.device,
    ).view(FP8_DTYPE)

    torch.ops.vllm.gemma4_post_attn_pre_ff_nvfp4(
        residual_out,
        fp4_out,
        sf_out,
        attn_2d,
        res_2d,
        post_attention_layernorm.weight,
        pre_feedforward_layernorm.weight,
        gate_up_proj.input_global_scale_inv,
        float(post_attention_layernorm.variance_epsilon),
        float(pre_feedforward_layernorm.variance_epsilon),
    )
    qa = QuantizedActivation(
        data=fp4_out.view(*orig_shape[:-1], hidden_size // 2),
        scale=sf_out,
        orig_dtype=attn_out.dtype,
        orig_shape=orig_shape,
        quant_key=kNvfp4Dynamic,
    )
    return qa, residual_out.view(orig_shape)
