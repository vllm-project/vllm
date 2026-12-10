# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M block-scaled FP8 GEMM (CuTe DSL) at the token counts a plan lists."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    ShapeDynamicSkinnyGemm,
)
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
    compile_cutedsl,
)


@dataclass(frozen=True, slots=True)
class SkinnyFp8BlockGemmConfig:
    num_rows: int
    block_size: int
    outputs_per_block: int
    static_k: int


class ShapeDynamicSkinnyFp8BlockGemm(VllmCuTeDSLJitKernel[SkinnyFp8BlockGemmConfig]):
    @staticmethod
    def kernel(config: SkinnyFp8BlockGemmConfig) -> Any:
        from ._skinny_fp8_block_gemm import CuteSkinnyFp8BlockGemm

        # One GPU architecture per process, so PDL support is not in the key.
        return CuteSkinnyFp8BlockGemm(
            num_rows=config.num_rows,
            block_size=config.block_size,
            outputs_per_block=config.outputs_per_block,
            static_k=config.static_k,
            use_pdl=ShapeDynamicSkinnyGemm._use_pdl(),
        )

    def get_warmup_keys(
        self, configs: Iterable[SkinnyFp8BlockGemmConfig]
    ) -> list[SkinnyFp8BlockGemmConfig]:
        return list(configs)

    def warmup_inputs(self, compile_key: SkinnyFp8BlockGemmConfig) -> tuple[Any, ...]:
        import cutlass
        import cutlass.cute as cute
        from quack.compile_utils import make_fake_tensor

        m, k = compile_key.num_rows, compile_key.static_k
        n = cute.sym_int(divisibility=128)
        return (
            make_fake_tensor(cutlass.Float8E4M3FN, (m, k), divisibility=16),
            # Column-major activation scales, as the CUTLASS kernel takes them.
            make_fake_tensor(cutlass.Float32, (m, k // 128), leading_dim=0),
            make_fake_tensor(cutlass.Float8E4M3FN, (n, k), divisibility=16),
            make_fake_tensor(cutlass.Float32, (cute.sym_int(), k // 128)),
            make_fake_tensor(cutlass.BFloat16, (m, n), divisibility=1),
        )

    def compile(self, compile_key: SkinnyFp8BlockGemmConfig) -> None:
        if compile_key not in self._compiled_cache:
            self._compiled_cache[compile_key] = compile_cutedsl(
                self.kernel(compile_key),
                *self.warmup_inputs(compile_key),
                options="--enable-tvm-ffi --ptxas-options -maxrregcount=128",
            )

    @kernel_launcher
    def __call__(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        config: SkinnyFp8BlockGemmConfig,
    ) -> CuTeDSLLaunchSpec[SkinnyFp8BlockGemmConfig]:
        """BF16 `(a * a_scale) @ (b * b_scale).T` with `cutlass_scaled_mm` layouts."""
        out = torch.empty(
            (a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device
        )
        return config, (a, a_scale, b, b_scale, out), out


shape_dynamic_skinny_fp8_block_gemm = ShapeDynamicSkinnyFp8BlockGemm()
