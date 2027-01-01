# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_CTX_PROJ=1``: the DSpark context K/V projection of the C1 side stream (the
GEMM after the context RMSNorm) as a latency-optimised launch (see ctx_proj.hip).

Run this file once before starting the workers to build the gfx950 library.
"""

import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

_SOURCE = Path(__file__).resolve().with_suffix(".hip")
_FLAGS = ("-O3", "-std=c++20", "-fPIC", "--offload-arch=gfx950", "-shared")
K, NOUT, ROWS = 7168, 1280, 8
NTILE = NOUT // 16


def enabled() -> bool:
    return os.getenv("K31_CTX_PROJ", "0") == "1"


def _binary() -> Path:
    digest = hashlib.sha256(_SOURCE.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(" ".join(_FLAGS).encode())
    return _SOURCE.with_name(f"_ctxproj_{digest.hexdigest()[:16]}.so")


def _build() -> None:
    output = _binary()
    with tempfile.TemporaryDirectory(dir=output.parent) as d:
        tmp = Path(d) / output.name
        subprocess.run(["hipcc", *_FLAGS, str(_SOURCE), "-o", str(tmp)], check=True)
        tmp.replace(output)
    print(output)


@functools.cache
def _library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_binary()))
    ptr = ctypes.c_void_p
    lib.k31_ctx_proj_run.argtypes = [ptr] * 4 + [ctypes.c_uint, ctypes.c_int, ptr]
    lib.k31_ctx_proj_run.restype = ctypes.c_int
    return lib


class CtxProj:
    """The K-half partials live in uncached device memory (a cross-workgroup
    hand-off that skips the L2)."""

    # Unused LDS a workgroup keeps it from running next to a target-head CTA.
    LDS_PAD = 98304

    def __init__(self, device: torch.device):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        self.part = ucmem.zeros(NTILE * 128 * 8, device).view(torch.int64)
        self.generation = 0
        _library()

    def next_generation(self) -> int:
        # The zeroed words carry generation 0, which is never used.
        self.generation = self.generation % 0xFFFFFFF0 + 1
        return self.generation

    def project(
        self,
        normed: torch.Tensor,
        weight: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Normed [8, 7168] @ weight [1280, 7168].T -> [8, 1280] (BF16)."""
        if out is None:
            out = torch.empty((ROWS, NOUT), dtype=torch.bfloat16, device=normed.device)
        status = _library().k31_ctx_proj_run(
            normed.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            self.part.data_ptr(),
            self.next_generation(),
            self.LDS_PAD,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"K31_CTX_PROJ launch failed with HIP status {status}")
        return out


def fits(normed, weight, bias, *, cuda=True) -> bool:
    return (
        bias is None
        and (normed.is_cuda or not cuda)
        and normed.dtype == torch.bfloat16
        and normed.shape == (ROWS, K)
        and normed.is_contiguous()
        and normed.data_ptr() % 16 == 0
        and weight.dtype == torch.bfloat16
        and weight.shape == (NOUT, K)
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
    )


_PROJ: dict = {}


def prepare(device: torch.device) -> bool:
    """At startup (never in a captured or timed step): bind the library and
    allocate the hand-off buffers. False when the lever is off or unavailable."""
    if not enabled():
        return False
    if device in _PROJ:
        return True
    try:
        _PROJ[device] = CtxProj(device)
    except Exception as err:  # noqa: BLE001
        from vllm.logger import init_logger

        init_logger(__name__).warning("K31_CTX_PROJ unavailable (%s)", err)
        return False
    return True


def project_kv(model, context_states: torch.Tensor):
    """``DFlashQwen3Model._project_context_kv_token_major`` for the C1 context
    (8 rows, 5 layers x 2 KV heads x head dim 64), or None for the stock path."""
    if not enabled() or torch.cuda.is_current_stream_capturing():
        return None
    proj = _PROJ.get(context_states.device)
    weight = getattr(model, "_fused_kv_weight", None)
    if (
        proj is None
        or weight is None
        or (model._num_attn_layers, model._num_kv_heads, model._head_dim) != (5, 2, 64)
        or context_states.shape != (ROWS, K)
        or not fits(context_states, weight, getattr(model, "_fused_kv_bias", None))
    ):
        return None
    # The stock RMSNorm launch (it overlaps the target head); only the GEMM is ours.
    normed = model._normalize_context_states(context_states)
    return proj.project(normed, weight).view(ROWS, 5, 2, 2, 64)


if __name__ == "__main__":
    _build()
