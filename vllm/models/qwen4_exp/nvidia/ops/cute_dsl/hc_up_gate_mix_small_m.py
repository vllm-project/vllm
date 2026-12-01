# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused small-M HyperConnection up-projection + sigmoid + 4-stream mean in CuTe DSL.

Each CTA covers 16 hidden columns of all 4 streams (one warp per stream) and
`ceil(M / 16)` groups of eight token rows, so M is split over at most two CTAs.
Each warp preloads its weight rows into registers before the PDL wait.

Limits, from #66865's design (only the first and the shape/dtype ones are checked):
- M <= 64 (MAX_ROWS): at most 4 row groups per CTA. Each group adds 8 FP32
  registers per thread and each 16 rows a compiled variant. Dispatch uses M <= 32.
- Registers: the preloaded weights take rank / 4 registers per thread (80 at
  rank 320) of a 128-register budget (4 CTAs per SM), so much larger ranks spill.
- Shared memory: about M * rank bytes per CTA (22 KB at M = 64, rank 320).
- rank % 32 == 0 (32-wide K tiles), hidden % 16 == 0, fp16 or bf16, SM80+ (PDL
  on SM90+).
"""

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.platforms import current_platform

STREAMS = 4
COLUMNS = 16  # hidden columns per CTA (MMA M=16)
THREADS = 32 * STREAMS  # one warp per stream
GROUP_ROWS = 8  # token rows per MMA (MMA N=8)
MAX_ROWS = 64  # 4 row groups per CTA x 2 CTAs; see the module docstring
_DTYPES = (torch.bfloat16, torch.float16)


def hc_up_gate_mix_small_m_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """Warp MMAs over 32-wide K tiles, 16 hidden columns per CTA."""
    width, rank = w_up.shape
    return (
        current_platform.has_device_capability(80)
        and hc_count == STREAMS
        and w_up.dtype in _DTYPES
        and rank % 32 == 0
        and width % (STREAMS * COLUMNS) == 0
    )


# (hidden size, rank, eight-row groups per CTA, dtype, device index)
CompileKey = tuple[int, int, int, torch.dtype, int]


class HcUpGateMixSmallMKernel(VllmCuTeDSLJitKernel[CompileKey]):
    @staticmethod
    def kernel(key: CompileKey) -> Any:
        from ._hc_up_gate_mix_small_m import HcUpGateMixSmallM

        hidden, low_rank, row_groups_per_cta, _, device = key
        capability = current_platform.get_device_capability(device)
        use_pdl = capability is not None and capability.major >= 9
        return HcUpGateMixSmallM(hidden, low_rank, row_groups_per_cta, use_pdl)

    def get_warmup_keys(
        self, hidden: int, rank: int, max_m: int, dtype: torch.dtype, device: int
    ) -> list[CompileKey]:
        return [
            (hidden, rank, row_groups_per_cta, dtype, device)
            for row_groups_per_cta in range(1, (max_m + 15) // 16 + 1)
        ]

    def warmup_inputs(self, key: CompileKey) -> tuple[Any, ...]:
        import cutlass.cute as cute
        from cutlass import BFloat16, Float16
        from cutlass.cute.runtime import make_fake_tensor

        hidden, rank, _, dtype, _ = key
        dtype = BFloat16 if dtype == torch.bfloat16 else Float16
        rows = cute.sym_int()
        width = STREAMS * hidden
        low_stride = (cute.sym_int(divisibility=8), 1)
        return (
            make_fake_tensor(dtype, (rows, rank), low_stride, assumed_align=16),
            make_fake_tensor(dtype, (rows, width), (width, 1), assumed_align=2),
            make_fake_tensor(dtype, (width, rank), (rank, 1), assumed_align=16),
            make_fake_tensor(dtype, (rows, hidden), (hidden, 1), assumed_align=16),
        )

    def compile(self, key: CompileKey) -> None:
        with torch.accelerator.device_index(key[-1]):
            super().compile(key)

    @kernel_launcher
    def __call__(
        self, low: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        """`mean_s(sigmoid(low @ w_up_s.T) * xn_s)` over the four streams.

        low: `[M, rank]`, 16-byte aligned, with unit column stride and a row
        stride that is a multiple of 8 (a column view of the down projection's
        output); xn: contiguous `[M, 4 * hidden]`; w_up: contiguous
        `[4 * hidden, rank]`, a static weight: it is loaded before the PDL wait.
        """
        rows, rank = low.shape
        assert 1 <= rows <= MAX_ROWS
        assert low.stride(1) == 1 and low.stride(0) % 8 == 0
        assert low.data_ptr() % 16 == 0
        assert xn.is_contiguous() and w_up.is_contiguous()
        hidden = xn.shape[1] // STREAMS
        out = xn.new_empty(rows, hidden)
        return (
            (hidden, rank, (rows + 15) // 16, low.dtype, low.get_device()),
            (low, xn, w_up, out),
            out,
        )


hc_up_gate_mix_small_m = HcUpGateMixSmallMKernel()
