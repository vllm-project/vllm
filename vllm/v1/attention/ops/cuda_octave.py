# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loader and platform checks for the CUDA Octave KV cache kernels.

The kernels live in the `vllm._octave_C` extension
(`csrc/attention/octave_cuda/`, built by `cmake/octave_cuda.cmake` for
sm_80/86/89/90). The packed format, rotation signs and rotary-dim registry are
shared with the ROCm backend (`rocm_octave.py` is the PyTorch reference).
There is no fallback: a missing extension or an unvalidated GPU raises at
backend construction.
"""

import threading

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Shapes the CUDA kernels are built for (csrc/attention/octave_cuda/*.cu).
KERNEL_HEAD_SIZE = 256
KERNEL_ROPE_DIM = 64
# Device capabilities on which the kernels passed
# tests/kernels/attention/test_cuda_octave.py and an end-to-end run.
SUPPORTED_CAPABILITIES = ((8, 6), (8, 9))
# Query tokens of one request that share a K/V load in the tensor-core
# decode (decode_mma.cu supports 1..8).
QUERY_GROUP = 8

_lock = threading.Lock()
_ops = None
_logged: set[str] = set()


def load_ops():
    """Returns torch.ops._octave_C, importing the extension once."""
    global _ops
    if _ops is not None:
        return _ops
    with _lock:
        if _ops is None:
            try:
                import vllm._octave_C  # noqa: F401
            except ImportError as e:
                raise RuntimeError(
                    "CUDA_OCTAVE needs vllm._octave_C, which is only built for "
                    "sm_80/86/89/90 (TORCH_CUDA_ARCH_LIST)"
                ) from e
            _ops = torch.ops._octave_C
    return _ops


def check_platform(head_size: int, rope_dim: int) -> None:
    """Rejects every combination the kernels are not built/validated for."""
    from vllm.platforms import current_platform

    if not current_platform.is_cuda():
        raise NotImplementedError("CUDA_OCTAVE runs on NVIDIA CUDA only")
    cap = current_platform.get_device_capability()
    if cap is None or (cap.major, cap.minor) not in SUPPORTED_CAPABILITIES:
        validated = ", ".join(f"sm_{a}{b}" for a, b in SUPPORTED_CAPABILITIES)
        raise NotImplementedError(
            f"CUDA_OCTAVE kernels are validated for {validated}; got {cap}"
        )
    if head_size != KERNEL_HEAD_SIZE or rope_dim != KERNEL_ROPE_DIM:
        raise NotImplementedError(
            "CUDA_OCTAVE kernels need head_size=256 and 64 rotary dims; "
            f"got head_size={head_size}, rotary dims={rope_dim}"
        )


def log_once(key: str, msg: str, *args) -> None:
    if key not in _logged:
        _logged.add(key)
        logger.info(msg, *args)


def check_slot_bytes(fmt, kv_cache_dtype: str) -> None:
    """The kernels and the PyTorch reference must agree on the slot size."""
    got = int(load_ops().octave_slot_bytes(fmt.kernel_code))
    if got != fmt.slot_bytes:
        raise RuntimeError(
            f"CUDA_OCTAVE: {kv_cache_dtype} slot is {got} B in the kernels "
            f"but {fmt.slot_bytes} B in the reference"
        )
