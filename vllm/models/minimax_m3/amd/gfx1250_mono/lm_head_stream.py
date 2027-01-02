# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The LM head GEMM at decode rows as one TDM-streamed launch (gfx1250):
`x[M, K] @ w[N, K]^T`, bf16, M <= 8.

Ported from ROCm/ATOM (`atom/model_ops/lm_head_stream.py`, the narrow head of
ROCm/ATOM#3934). The kernel is ATOM's `kernels/dspark_tail_gfx1250.hip`
(`tail_l_launch`), unchanged, built once with hipcc against AITER's opus.hpp.

Every CU streams its run of 16-row groups of w through a non-temporal TDM ring a
wave, x staged once in LDS. Per 16-row group one f32 accumulator chained over K
in 32-wide chunks (`v_wmma_f32_16x16x32_bf16`), no split-K, one RNE cast to
bf16: the same reduction as the stock bf16 GEMM at these rows. Served only for
the measured weight shape, MiniMax-M3.1's TP4 vocabulary shard (50016, 6144).
"""

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)

logger = init_logger(__name__)

_SRC = os.path.join(os.path.dirname(__file__), "kernels", "dspark_tail_gfx1250.hip")
MT = 8
KMAX = 6144
KB = 128
MEASURED_SHAPES = frozenset({(50016, 6144)})
_lib = None
_lib_failed = False
_ncta: dict = {}


def _opus_include() -> str | None:
    """AITER's csrc/include (with opus/opus.hpp), next to the aiter package."""
    import aiter

    root = os.path.dirname(os.path.dirname(os.path.abspath(aiter.__file__)))
    for inc in (
        os.path.join(root, "csrc", "include"),
        os.path.join(root, "aiter_meta", "csrc", "include"),
    ):
        if os.path.isfile(os.path.join(inc, "opus", "opus.hpp")):
            return inc
    return None


def _hipcc() -> str:
    """Hipcc of the ROCm home AITER's JIT uses, else $ROCM_PATH, else PATH."""
    homes = [os.environ.get("ROCM_PATH")]
    try:
        from aiter.jit.utils.cpp_extension import ROCM_HOME

        homes.insert(0, ROCM_HOME)
    except ImportError:
        pass
    for home in (*homes, "/opt/rocm"):
        if home and os.path.isfile(os.path.join(home, "bin", "hipcc")):
            return os.path.join(home, "bin", "hipcc")
    return shutil.which("hipcc") or "/opt/rocm/bin/hipcc"


def _build():
    """Build (once per source + header, under a file lock: every TP rank gets
    here) and load the launcher."""
    inc = _opus_include()
    if inc is None:
        raise RuntimeError("AITER's opus/opus.hpp not found")
    with open(_SRC, "rb") as f:
        src = f.read()
    with open(os.path.join(inc, "opus", "opus.hpp"), "rb") as f:
        key = hashlib.sha1(src + f.read()).hexdigest()[:16]
    cache = os.path.join(envs.VLLM_CACHE_ROOT, "minimax_m3_gfx1250_lm_head")
    os.makedirs(cache, exist_ok=True)
    so = os.path.join(cache, f"tail_{key}.so")
    with open(os.path.join(cache, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(so):
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=cache)
            os.close(fd)
            cmd = [_hipcc(), "-O3", "--offload-arch=gfx1250", "-std=c++17", "-fPIC"]
            cmd += ["-shared", f"-I{inc}", _SRC, "-o", tmp]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode:
                os.unlink(tmp)
                raise RuntimeError(f"hipcc failed: {r.stderr[-2000:]}")
            os.replace(tmp, so)
    lib = ctypes.CDLL(so)
    P, Int, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_long
    lib.tail_l_launch.restype = Int
    lib.tail_l_launch.argtypes = [P, Int, L, P, Int, Int, P, L, Int, P]
    return lib


def _load():
    global _lib, _lib_failed
    if _lib is None and not _lib_failed:
        try:
            _lib = _build()
            logger.info("MiniMax-M3 gfx1250 LM head: TDM-streamed launch at <= 8 rows")
        except Exception as e:  # noqa: BLE001 - no hipcc / header: stock GEMM
            _lib_failed = True
            logger.warning("MiniMax-M3 gfx1250 LM head: stock GEMM (%s)", e)
    return _lib


def usable(x: torch.Tensor, w: torch.Tensor, bias) -> bool:
    return (
        bias is None
        and x.dim() == 2
        and 0 < x.shape[0] <= MT
        and x.dtype == w.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w.dim() == 2
        and w.is_contiguous()
        and w.shape[1] == x.shape[1]
        and x.shape[1] <= KMAX
        and x.shape[1] % KB == 0
        and tuple(w.shape) in MEASURED_SHAPES
        and x.device.type == "cuda"
        and x.device == w.device
    )


def _cus(dev) -> int | None:
    n = _ncta.get(dev.index)
    if n is None:
        p = torch.cuda.get_device_properties(dev)
        n = _ncta[dev.index] = (
            p.multi_processor_count if "gfx1250" in p.gcnArchName else 0
        )
    return n or None


def mm(x: torch.Tensor, w: torch.Tensor, bias=None) -> torch.Tensor | None:
    """`x @ w.T` (bf16 [M, N]) in one streamed launch, or None when not served."""
    if not usable(x, w, bias):
        return None
    ncta = _cus(x.device)
    if ncta is None or _load() is None:
        return None
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty(m, n, dtype=torch.bfloat16, device=x.device)
    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc = _lib.tail_l_launch(
        x.data_ptr(), m, x.stride(0), w.data_ptr(), n, k, out.data_ptr(),
        out.stride(0), ncta, stream,
    )  # fmt: skip
    if rc in (-1, -2):  # refused before any launch (-2: too few CUs)
        return None
    if rc != 0:
        raise RuntimeError(f"LM head stream launch failed ({rc})")
    return out


class StreamedLMHeadMethod(UnquantizedEmbeddingMethod):
    """The unquantized LM head, with the streamed launch where it applies."""

    def apply(self, layer, x, bias=None):
        out = None if envs.VLLM_BATCH_INVARIANT else mm(x, layer.weight, bias)
        return out if out is not None else super().apply(layer, x, bias)


def install(lm_head: torch.nn.Module) -> None:
    """Serve `lm_head` (and any drafter sharing it) through the streamed launch
    when it is an unquantized head."""
    if type(lm_head.quant_method) is UnquantizedEmbeddingMethod:
        lm_head.quant_method = StreamedLMHeadMethod()
