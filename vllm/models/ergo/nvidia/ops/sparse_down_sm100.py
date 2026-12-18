# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation-sparse routed down projection for Ergo's TRT-LLM decode path on
Blackwell (SM100).

After ReLU², most intermediate channels of a route are zero. FlashInfer's
TRT-LLM runner, patched with `tools/ergo/flashinfer_gemm2_hook.py`, calls a
hook after GEMM1 that replaces TRT-LLM's GEMM2 and finalize: the hook's kernels
read GEMM1's MXFP8 output, keep the nonzero channels of each route, multiply
them with an E4M3 copy of W2 and apply the post-expert norm, route weights and
top-k sum, writing the final routed output.
"""

import contextlib
import functools
import glob
import os
import sys
from collections.abc import Iterator

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_K = 4096  # Ergo's expert intermediate size, which the kernels are built for
_N = 8192  # Ergo's hidden size
# Up to this many tokens one kernel runs GEMM2 and the finalize; above, a
# second kernel finalizes FP32 route rows.
_FUSED_MAX_TOKENS = 1
_HOOK_ENV = "FI_ERGO_GEMM2_HOOK"
_TRTLLM_MODULE = "fused_moe_trtllm_sm100"
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
# Binades between a W2 column's largest MXFP4 group scale and its E4M3 column
# scale. 6 is the most that keeps E2M1's largest value (6) within E4M3 (448).
_COL_SCALE_HEADROOM = 6


def sparse_down_supported() -> bool:
    """SM100 and a FlashInfer whose TRT-LLM MoE runner is built from source
    patched with the GEMM2 hook (an AOT build would ignore it)."""
    if not current_platform.is_device_capability_family(100):
        return False
    import flashinfer
    from flashinfer.jit import env

    runner = os.path.join(
        os.path.dirname(flashinfer.__file__),
        "data/csrc/trtllm_fused_moe_runner.cu",
    )
    with open(runner) as f:
        if _HOOK_ENV not in f.read():
            return False
    return not env.get_aot_artifacts(_TRTLLM_MODULE)


@functools.cache
def _ext():
    from torch.utils.cpp_extension import load

    src = os.path.join(os.path.dirname(__file__), "csrc", "sparse_down_sm100")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}a"
    # Slim CUDA images lack headers torch's CUDAContext.h includes
    # (cusparse.h, ...); the nvidia-* wheels ship them.
    includes = sorted(
        {
            os.path.dirname(h)
            for d in sys.path
            if d and os.path.isdir(d)
            for h in glob.glob(os.path.join(d, "nvidia", "*", "include", "*.h"))
        }
    )
    return load(
        f"ergo_sparse_down_{arch}",
        [
            os.path.join(src, f)
            for f in (
                "binding.cpp",
                "sparse_down_fused.cu",
                "sparse_down_rows.cu",
                "finalize_rows.cu",
            )
        ],
        extra_cuda_cflags=[
            "-O3",
            "--expt-relaxed-constexpr",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        extra_cflags=["-O3"],
        extra_include_paths=includes,
    )


@functools.cache
def _scratch(device: torch.device, rows: int) -> tuple[torch.Tensor, ...]:
    """Scratch shared by every layer: partial sums of squares, the kernels'
    self-resetting counters (zeroed once) and FP32 route rows."""
    return (
        torch.zeros(512 * 8 * (_N // 128), dtype=torch.float32, device=device),
        torch.zeros(8, dtype=torch.int64, device=device),
        torch.zeros(8, dtype=torch.int64, device=device),
        torch.empty(rows, _N, dtype=torch.float32, device=device),
    )


def w2_to_e4m3(
    w2: torch.Tensor, w2_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Checkpoint MXFP4 W2 `[E, N, K / 2]` (low nibble = even k) with E8M0
    scales `[E, N, K / 32]` -> E4M3 `[E, K, N]` with one E8M0 per (expert,
    column), its largest group scale minus `_COL_SCALE_HEADROOM`, in the
    kernels' layout. Values whose group scale sits more than 14 binades below
    the column's largest are rounded; returns how many."""
    num_experts = w2.shape[0]
    table = torch.tensor(_E2M1 + [-v for v in _E2M1], device=w2.device)
    scale = w2_scale.int()
    col_scale = (scale.amax(2) - _COL_SCALE_HEADROOM).clamp_min(0)
    w8 = torch.empty(num_experts, _K, _N, dtype=torch.uint8, device=w2.device)
    inexact = 0
    for e in range(num_experts):
        codes = torch.stack((w2[e] & 15, w2[e] >> 4), -1).flatten(-2).long()
        shift = (scale[e] - col_scale[e][:, None]).float()
        v = table[codes] * torch.exp2(shift).repeat_interleave(32, 1)
        q = v.to(torch.float8_e4m3fn)
        inexact += int((q.float() != v).sum())
        w8[e] = q.view(torch.uint8).t()
    w8_scale = (
        col_scale.to(torch.uint8)
        .reshape(num_experts, _N // 512, 4, 4, 32)
        .permute(0, 1, 4, 3, 2)
        .contiguous()
    )
    return w8, w8_scale, inexact


class ErgoSparseDown:
    """Sparse GEMM2 + finalize for one layer's local experts, for TRT-LLM
    calls of up to `max_tokens` tokens."""

    def __init__(
        self,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        norm_scale: torch.Tensor,
        eps: float,
        expert_map: torch.Tensor,
        max_tokens: int,
        top_k: int,
        prefix: str,
    ) -> None:
        num_experts = w2.shape[0]
        assert w2.shape[1:] == (_N, _K // 2) and top_k <= 8, w2.shape
        self.w8, self.w8_scale, inexact = w2_to_e4m3(w2, w2_scale)
        if inexact:
            logger.info(
                "%s: %d W2 values are not exact in E4M3 and are rounded.",
                prefix,
                inexact,
            )
        self.norm_scale = norm_scale.float().contiguous()
        self.eps = eps
        self.expert_map = expert_map
        self.max_tokens = max_tokens
        # TRT-LLM pads each local expert's routes to its token tile (<= 256).
        rows = max_tokens * top_k + num_experts * 256
        self.scratch = _scratch(w2.device, rows)
        _ext()

    def applies(self, num_tokens: int) -> bool:
        from flashinfer.autotuner import AutoTuner

        # Autotuning profiles TRT-LLM's own GEMM2 tactics.
        return 0 < num_tokens <= self.max_tokens and not AutoTuner.get().is_tuning_mode

    @contextlib.contextmanager
    def armed(self, output: torch.Tensor) -> Iterator[None]:
        """Within this context, FlashInfer's TRT-LLM routed MoE writes this
        layer's finalized routed output to `output` instead of its GEMM2."""
        ext = _ext()
        sqp, counters, row_counters, rows = self.scratch
        hook = ext.register(
            self.w8,
            self.w8_scale,
            self.norm_scale,
            self.eps,
            sqp,
            counters,
            rows,
            row_counters,
            self.expert_map,
            _FUSED_MAX_TOKENS,
        )
        ext.set_out(output)
        os.environ[_HOOK_ENV] = hook
        try:
            yield
        finally:
            del os.environ[_HOOK_ENV]
            ext.set_out(output[:0])
