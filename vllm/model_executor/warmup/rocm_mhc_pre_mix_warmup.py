# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up the mHC pre-mix Triton kernel that AITER's delayed pre launches.

The owner repeats the launch of `kernels.mhc.triton.mhc_pre_mix_triton`, which
does not go through it; `test_mhc_pre_mix_warmup_covers_runtime` holds the two
together.
"""

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from vllm.model_executor.kernels.mhc.triton import _mhc_pre_mix_kernel
from vllm.model_executor.warmup.jit_warmup import WarmupIntRange, kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import triton


def _aiter_pre_delayed_splitk(
    num_tokens: int, hc_mult: int, hidden_size: int, fuse_post: bool
) -> int:
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.mhc_pre_delayed_config(
        num_tokens, hc_mult, hidden_size, fuse_post
    )[0]


def _aiter_pre_delayed_folds_post(num_tokens: int) -> bool:
    from vllm._aiter_ops import rocm_aiter_ops

    return not rocm_aiter_ops.mhc_fused_post_pre_delayed_prefers_unfused(num_tokens)


class MHCPreMixKernel(VllmTritonJitKernel["MHCPreMixKernel.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        hc_mult: int
        splitk: int
        # One token count per value class that Triton specializes strides on.
        num_tokens: int

    kernel = staticmethod(_mhc_pre_mix_kernel)

    def dispatch(
        self, *, hc_mult: int, hidden_size: int, num_tokens: int, fuse_post: bool
    ) -> CompileKey:
        return self.CompileKey(
            hc_mult=hc_mult,
            splitk=_aiter_pre_delayed_splitk(
                num_tokens, hc_mult, hidden_size, fuse_post
            ),
            num_tokens=triton_scalar_specialization_rep(num_tokens),
        )

    def _is_runtime_seam(self, *, num_tokens: int, fuse_post: bool) -> bool:
        # `MHCPreDelayedOp` folds the post in only where AITER prefers that.
        return not fuse_post or _aiter_pre_delayed_folds_post(num_tokens)

    def get_warmup_keys(
        self, *, hc_mult: int, hidden_size: int, max_num_tokens: int
    ) -> list[CompileKey]:
        """The split-k counts AITER's delayed pre selects up to `max_num_tokens`."""
        return self._trace_dispatch(self.dispatch)(
            hc_mult=hc_mult,
            hidden_size=hidden_size,
            num_tokens=WarmupIntRange(1, max_num_tokens + 1),
            fuse_post=(False, True),
            _when=self._is_runtime_seam,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        hc_mult, splitk = compile_key.hc_mult, compile_key.splitk
        num_tokens = compile_key.num_tokens
        f32 = torch.float32
        return dict(
            # AITER slices the GEMM output from columns padded to 32.
            gemm=TritonWarmupTensor(
                f32,
                shape=(splitk, num_tokens, hc_mult),
                strides=(32 * num_tokens, 32, 1),
            ),
            sqrsum=TritonWarmupTensor(f32, shape=(splitk, num_tokens)),
            hc_scale=TritonWarmupTensor(f32),
            hc_base=TritonWarmupTensor(f32),
            out=TritonWarmupTensor(f32, shape=(num_tokens, hc_mult)),
            hc_mult=hc_mult,
            inv_hc_hidden=1.0,
            rms_eps=1e-6,
            hc_pre_eps=1e-6,
        )

    @kernel_launcher
    def __call__(
        self,
        gemm: Tensor,
        sqrsum: Tensor,
        hc_scale: Tensor,
        hc_base: Tensor,
        out: Tensor,
        hc_mult: int,
        inv_hc_hidden: float,
        rms_eps: float,
        hc_pre_eps: float,
    ) -> LaunchSpec:
        splitk = gemm.shape[0]
        return (out.shape[0],), dict(
            splitk=splitk,
            gemm_stride_k=gemm.stride(0),
            gemm_stride_t=gemm.stride(1),
            gemm_stride_j=gemm.stride(2),
            sqrsum_stride_k=sqrsum.stride(0),
            sqrsum_stride_t=sqrsum.stride(1),
            out_stride_t=out.stride(0),
            out_stride_j=out.stride(1),
            SPLITK_BLOCK=triton.next_power_of_2(splitk),
            HC_BLOCK=triton.next_power_of_2(hc_mult),
            num_warps=1,
            # Match the separate FP32 multiply and add in the Torch reference.
            enable_fp_fusion=False,
        )


MHC_PRE_MIX_KERNEL = MHCPreMixKernel()
