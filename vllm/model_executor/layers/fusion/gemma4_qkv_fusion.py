# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused SM100+ CUDA kernel for Gemma 4 QKV-norm + RoPE + FP8-Q + paged KV scatter."""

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
from vllm.model_executor.layers.attention.attention import (
    LayerNameType,
    _resolve_layer_name,
    get_attention_context,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_SINGLE_STORE_SYMBOL = "launch_gemma4_qkv_norm_rope_kv_single_store_v1"
_NVFP4_SYMBOL = "launch_gemma4_qkv_norm_rope_kv_nvfp4_v1"


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        return nvcc
    cuda_home = os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    candidate = Path(cuda_home) / "bin" / "nvcc"
    return str(candidate) if candidate.is_file() else None


def _resolve_qkv_cuda_so(major: int, minor: int) -> Path | None:
    prebuilt = Path(__file__).with_name("_gemma4_qkv_norm_rope_kv_scatter.so")
    if prebuilt.is_file():
        return prebuilt

    cu_path = Path(__file__).with_name("gemma4_qkv_norm_rope_kv_scatter.cu")
    if not cu_path.is_file():
        return None

    digest = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:16]
    arch = f"sm_{major}{minor}a"
    compute = f"compute_{major}{minor}a"
    cache_dir = Path(envs.VLLM_CACHE_ROOT) / "mallow_kernels"
    cached_so = cache_dir / f"gemma4_qkv_norm_rope_kv_scatter_{arch}_{digest}.so"
    if cached_so.is_file():
        return cached_so

    nvcc = _find_nvcc()
    if nvcc is None:
        logger.warning(
            "nvcc not found; skipping fused Gemma 4 QKV-norm+RoPE+KV-scatter kernel."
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
            "Failed to compile %s for %s (%s); falling back to unfused path.",
            cu_path.name,
            arch,
            detail.strip(),
        )
        return None
    return cached_so


@functools.lru_cache(maxsize=1)
def _load_qkv_cuda_launcher():
    cap = current_platform.get_device_capability()
    if cap is None or cap.major < 10:
        return None
    so_path = _resolve_qkv_cuda_so(cap.major, cap.minor)
    if so_path is None:
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.launch_gemma4_qkv_norm_rope_kv_scatter
    except (OSError, AttributeError) as exc:
        logger.warning("Failed to load %s (%s); using unfused path.", so_path, exc)
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    logger.info(
        "Loaded SM%d%d CUDA Gemma 4 QKV-norm+RoPE+KV-scatter kernel from %s",
        cap.major,
        cap.minor,
        so_path,
    )
    return fn


@functools.lru_cache(maxsize=1)
def _load_qkv_single_store_launcher():
    """The k_eq_v single-store entry point (VLLM_GEMMA4_K_EQ_V_SINGLE_STORE),
    from the same library and with the same arguments as the default one."""
    base_fn = _load_qkv_cuda_launcher()
    cap = current_platform.get_device_capability()
    so_path = None if cap is None else _resolve_qkv_cuda_so(cap.major, cap.minor)
    if base_fn is None or so_path is None:
        raise RuntimeError(
            "VLLM_GEMMA4_K_EQ_V_SINGLE_STORE needs the fused Gemma 4 QKV kernel, "
            "which is not available on this device."
        )
    fn = getattr(ctypes.CDLL(str(so_path)), _SINGLE_STORE_SYMBOL, None)
    if fn is None:
        raise RuntimeError(
            f"{so_path} has no {_SINGLE_STORE_SYMBOL}; rebuild it from "
            "gemma4_qkv_norm_rope_kv_scatter.cu."
        )
    fn.argtypes = base_fn.argtypes
    fn.restype = ctypes.c_int
    return fn


@functools.lru_cache(maxsize=1)
def _load_qkv_nvfp4_launcher():
    """The NVFP4 KV-cache entry point (head_dim 256, SM100 trtllm-gen),
    from the same library and with the same arguments as the default one."""
    base_fn = _load_qkv_cuda_launcher()
    cap = current_platform.get_device_capability()
    so_path = None if cap is None else _resolve_qkv_cuda_so(cap.major, cap.minor)
    if base_fn is None or so_path is None:
        return None
    fn = getattr(ctypes.CDLL(str(so_path)), _NVFP4_SYMBOL, None)
    if fn is None:
        logger.warning(
            "%s has no %s; falling back to unfused NVFP4 KV path.",
            so_path,
            _NVFP4_SYMBOL,
        )
        return None
    fn.argtypes = base_fn.argtypes
    fn.restype = ctypes.c_int
    return fn


def is_gemma4_qkv_fusion_supported(
    head_dim: int,
    kv_cache_dtype: str,
    is_neox_style: bool,
    *,
    nvfp4_trtllm: bool = False,
) -> bool:
    if not (
        current_platform.is_cuda()
        and current_platform.has_device_capability(100)
        and is_neox_style
    ):
        return False
    if kv_cache_dtype in ("fp8", "fp8_e4m3"):
        return head_dim in (256, 512) and _load_qkv_cuda_launcher() is not None
    if kv_cache_dtype == "nvfp4" and nvfp4_trtllm:
        return head_dim == 256 and _load_qkv_nvfp4_launcher() is not None
    return False


def _gemma4_qkv_norm_rope_kv_scatter(
    q_out: torch.Tensor,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    layer_name: LayerNameType,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_angles: int,
    k_eq_v: bool,
    q_out_fp8: bool,
    eps: float,
    k_eq_v_single_store: bool = False,
    kv_nvfp4: bool = False,
) -> torch.Tensor:
    if k_eq_v_single_store and kv_nvfp4:
        raise ValueError("k_eq_v_single_store and kv_nvfp4 are mutually exclusive.")
    resolved_name = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(
        resolved_name
    )
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return q_out.new_empty(0)

    if k_eq_v_single_store:
        cuda_fn = _load_qkv_single_store_launcher()
    elif kv_nvfp4:
        cuda_fn = _load_qkv_nvfp4_launcher()
    else:
        cuda_fn = _load_qkv_cuda_launcher()
    assert cuda_fn is not None

    k_scratch_ptr = 0
    v_scratch_ptr = 0
    tree_token_start = 0
    tree_token_end = 0

    slot_ptr = 0
    num_slot_tokens = 0
    kv_ptr = 0
    block_size = 1
    s0 = s1 = s2 = 0
    if (
        layer_slot_mapping is not None
        and kv_cache is not None
        and kv_cache.numel() > 0
        and attn_metadata is not None
    ):
        slot_ptr = layer_slot_mapping.data_ptr()
        num_slot_tokens = int(layer_slot_mapping.shape[0])
        kv_ptr = kv_cache.data_ptr()
        # LBHNC / HND per-layer view:
        # [num_blocks, num_kv_heads, block_size, 2 * head_dim]
        block_size = int(kv_cache.shape[2])
        if k_eq_v_single_store:
            row_bytes = head_dim + 2 * rope_angles
            if kv_cache.shape[1] != num_kv_heads or kv_cache.shape[3] != row_bytes:
                raise ValueError(
                    "K == V single store needs [num_blocks, num_kv_heads, "
                    f"block_size, {row_bytes}] rows, got {tuple(kv_cache.shape)}."
                )
        elif kv_nvfp4:
            full_dim = head_dim // 2 + head_dim // 16
            expected_hnd = (block_size * full_dim, full_dim, 1)
            expected_nhd = (full_dim, 2 * num_kv_heads * full_dim, 1)
            if (
                kv_cache.shape[1] != 2 * num_kv_heads
                or kv_cache.shape[3] != full_dim
                or block_size % 4 != 0
                or kv_cache.stride()[1:] not in (expected_hnd, expected_nhd)
            ):
                raise ValueError(
                    "NVFP4 fused QKV needs dense [num_blocks, 2*num_kv_heads, "
                    f"block_size (multiple of 4), {full_dim}] pages, got shape "
                    f"{tuple(kv_cache.shape)}, stride {kv_cache.stride()}."
                )
        s0, s1, s2 = (
            int(kv_cache.stride(0)),
            int(kv_cache.stride(1)),
            int(kv_cache.stride(2)),
        )

    stream_ptr = torch.cuda.current_stream(qkv.device).cuda_stream
    rc = cuda_fn(
        qkv.data_ptr(),
        positions.data_ptr(),
        cos_sin_cache.data_ptr(),
        1 if cos_sin_cache.dtype == torch.float32 else 0,
        q_norm_w.data_ptr(),
        k_norm_w.data_ptr(),
        slot_ptr,
        attn_layer._q_scale.data_ptr(),
        attn_layer._k_scale.data_ptr(),
        attn_layer._v_scale.data_ptr(),
        q_out.data_ptr(),
        kv_ptr,
        k_scratch_ptr,
        v_scratch_ptr,
        num_tokens,
        num_slot_tokens,
        tree_token_start,
        tree_token_end,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rope_angles,
        1 if k_eq_v else 0,
        1 if q_out_fp8 else 0,
        block_size,
        s0,
        s1,
        s2,
        float(eps),
        stream_ptr,
    )
    assert rc == 0, f"gemma4_qkv_norm_rope_kv_scatter failed with rc={rc}"
    return q_out.new_empty(0)


def _gemma4_qkv_norm_rope_kv_scatter_fake(
    q_out: torch.Tensor,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    layer_name: LayerNameType,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_angles: int,
    k_eq_v: bool,
    q_out_fp8: bool,
    eps: float,
    k_eq_v_single_store: bool = False,
    kv_nvfp4: bool = False,
) -> torch.Tensor:
    return torch.empty(0, device=q_out.device, dtype=q_out.dtype)


if current_platform.is_cuda():
    direct_register_custom_op(
        op_name="gemma4_qkv_norm_rope_kv_scatter",
        op_func=_gemma4_qkv_norm_rope_kv_scatter,
        mutates_args=["q_out"],
        fake_impl=_gemma4_qkv_norm_rope_kv_scatter_fake,
    )
