# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-M block-FP8 UE8M0 GEMM wrappers (CuTe DSL) for DeepGEMM linears.

Drop-in small-M decode dispatch for ``DeepGemmFp8BlockScaledMMKernel`` on
Blackwell (SM100/SM103) at token counts listed in ``skinny_fp8_ue8m0_plans.py``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    ShapeDynamicSkinnyGemm,
)


@dataclass(frozen=True, slots=True)
class SkinnyFp8Ue8m0GemmConfig:
    num_rows: int
    block_size: int
    outputs_per_block: int
    static_k: int


class ShapeDynamicSkinnyFp8Ue8m0Gemm:
    """Small-M W8A8 block-FP8 GEMM reading DeepGEMM packed int32 UE8M0 scales."""

    def __init__(self) -> None:
        self._compiled: dict[tuple[torch.dtype, SkinnyFp8Ue8m0GemmConfig], Any] = {}
        self._warmup_configs: set[tuple[torch.dtype, SkinnyFp8Ue8m0GemmConfig]] = set()
        self._warmup_registered = False

    @staticmethod
    def is_available() -> bool:
        return ShapeDynamicSkinnyGemm.is_available()

    @staticmethod
    def _cutlass_dtype(dtype: torch.dtype):
        from cutlass import BFloat16, Float16

        return BFloat16 if dtype == torch.bfloat16 else Float16

    def _compile(
        self, out_dtype: torch.dtype, config: SkinnyFp8Ue8m0GemmConfig
    ) -> None:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import (
            make_fake_tensor as make_strided_fake_tensor,
        )
        from quack.compile_utils import make_fake_tensor

        from ._skinny_fp8_ue8m0_gemm import CuteSkinnyFp8Ue8m0Gemm

        m, k = config.num_rows, config.static_k
        k_packs = (k // 128 + 3) // 4
        n = cute.sym_int(divisibility=64)
        kernel = CuteSkinnyFp8Ue8m0Gemm(
            out_type=self._cutlass_dtype(out_dtype),
            num_rows=m,
            block_size=config.block_size,
            outputs_per_block=config.outputs_per_block,
            static_k=k,
            use_pdl=ShapeDynamicSkinnyGemm._use_pdl(),
        )
        self._compiled[(out_dtype, config)] = cute.compile(
            kernel,
            make_fake_tensor(cutlass.Float8E4M3FN, (m, k), divisibility=16),
            # MN-major TMA-aligned packed UE8M0 int32 activation scales.
            make_strided_fake_tensor(
                cutlass.Int32,
                (m, k_packs),
                (1, cute.sym_int64()),
                assumed_align=4,
            ),
            make_fake_tensor(cutlass.Float8E4M3FN, (n, k), divisibility=16),
            # MN-major TMA-aligned packed UE8M0 int32 weight scales.
            make_strided_fake_tensor(
                cutlass.Int32,
                (n, k_packs),
                (1, cute.sym_int64()),
                assumed_align=4,
            ),
            make_fake_tensor(self._cutlass_dtype(out_dtype), (m, n), divisibility=1),
            ShapeDynamicSkinnyGemm._stream(),
            options="--enable-tvm-ffi --ptxas-options -maxrregcount=128",
        )

    def request_warmup_configs(
        self, out_dtype: torch.dtype, configs: Iterable[SkinnyFp8Ue8m0GemmConfig]
    ) -> None:
        """Request compilation of planned configs before CUDA graph capture."""
        self._warmup_configs.update((out_dtype, config) for config in configs)
        if self._warmup_registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._warmup_registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="shape-dynamic skinny block-FP8 UE8M0 GEMM",
                key=("shape-dynamic-skinny-fp8-ue8m0-gemm", out_dtype, config),
                compile=partial(self._compile, out_dtype, config),
            )
            for out_dtype, config in sorted(
                self._warmup_configs,
                key=lambda item: (
                    str(item[0]),
                    item[1].static_k,
                    item[1].num_rows,
                    item[1].block_size,
                    item[1].outputs_per_block,
                ),
            )
        )

    def run_into(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        out: torch.Tensor,
        config: SkinnyFp8Ue8m0GemmConfig,
    ) -> torch.Tensor:
        """Write ``(a * a_scale) @ (b * b_scale).T`` into pre-allocated ``out``."""
        m, k = a.shape
        n = b.shape[0]
        assert m == config.num_rows and k == config.static_k
        assert n % 64 == 0 and n % config.outputs_per_block == 0
        assert out.shape == (m, n) and out.is_contiguous()
        out_dtype = out.dtype
        cache_key = (out_dtype, config)
        if cache_key not in self._compiled:
            self._compile(out_dtype, config)
        self._compiled[cache_key](
            a, a_scale, b, b_scale, out, ShapeDynamicSkinnyGemm._stream()
        )
        return out

    def __call__(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        config: SkinnyFp8Ue8m0GemmConfig,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
        return self.run_into(a, a_scale, b, b_scale, out, config)


class ShapeDynamicSkinnyFp8W8A16Ue8m0Gemm:
    """Small-M W8A16 GEMM (BF16/FP16 A, FP8 B, DeepGEMM packed int32 UE8M0 Bs)."""

    def __init__(self) -> None:
        self._compiled: dict[tuple[torch.dtype, SkinnyFp8Ue8m0GemmConfig], Any] = {}
        self._warmup_configs: set[tuple[torch.dtype, SkinnyFp8Ue8m0GemmConfig]] = set()
        self._warmup_registered = False

    @staticmethod
    def is_available() -> bool:
        return ShapeDynamicSkinnyGemm.is_available()

    @staticmethod
    def _cutlass_dtype(dtype: torch.dtype):
        from cutlass import BFloat16, Float16

        return BFloat16 if dtype == torch.bfloat16 else Float16

    def _compile(
        self, out_dtype: torch.dtype, config: SkinnyFp8Ue8m0GemmConfig
    ) -> None:
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import (
            make_fake_tensor as make_strided_fake_tensor,
        )
        from quack.compile_utils import make_fake_tensor

        from ._skinny_fp8_ue8m0_gemm import CuteSkinnyFp8W8A16Ue8m0Gemm

        m, k = config.num_rows, config.static_k
        k_packs = (k // 128 + 3) // 4
        n = cute.sym_int(divisibility=64)
        in_out_type = self._cutlass_dtype(out_dtype)
        kernel = CuteSkinnyFp8W8A16Ue8m0Gemm(
            in_type=in_out_type,
            out_type=in_out_type,
            num_rows=m,
            block_size=config.block_size,
            outputs_per_block=config.outputs_per_block,
            static_k=k,
            use_pdl=ShapeDynamicSkinnyGemm._use_pdl(),
        )
        self._compiled[(out_dtype, config)] = cute.compile(
            kernel,
            make_fake_tensor(in_out_type, (m, k), divisibility=8),
            make_fake_tensor(cutlass.Float8E4M3FN, (n, k), divisibility=16),
            make_strided_fake_tensor(
                cutlass.Int32,
                (n, k_packs),
                (1, cute.sym_int64()),
                assumed_align=4,
            ),
            make_fake_tensor(in_out_type, (m, n), divisibility=1),
            ShapeDynamicSkinnyGemm._stream(),
            options="--enable-tvm-ffi --ptxas-options -maxrregcount=128",
        )

    def request_warmup_configs(
        self, out_dtype: torch.dtype, configs: Iterable[SkinnyFp8Ue8m0GemmConfig]
    ) -> None:
        """Request compilation of planned configs before CUDA graph capture."""
        self._warmup_configs.update((out_dtype, config) for config in configs)
        if self._warmup_registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._warmup_registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="shape-dynamic skinny W8A16 block-FP8 UE8M0 GEMM",
                key=("shape-dynamic-skinny-fp8-w8a16-ue8m0-gemm", out_dtype, config),
                compile=partial(self._compile, out_dtype, config),
            )
            for out_dtype, config in sorted(
                self._warmup_configs,
                key=lambda item: (
                    str(item[0]),
                    item[1].static_k,
                    item[1].num_rows,
                    item[1].block_size,
                    item[1].outputs_per_block,
                ),
            )
        )

    def run_into(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        out: torch.Tensor,
        config: SkinnyFp8Ue8m0GemmConfig,
    ) -> torch.Tensor:
        """Write ``a @ (b * b_scale).T`` into pre-allocated ``out``."""
        m, k = a.shape
        n = b.shape[0]
        assert m == config.num_rows and k == config.static_k
        assert n % 64 == 0 and n % config.outputs_per_block == 0
        assert out.shape == (m, n) and out.is_contiguous()
        assert a.dtype == out.dtype
        out_dtype = out.dtype
        cache_key = (out_dtype, config)
        if cache_key not in self._compiled:
            self._compile(out_dtype, config)
        self._compiled[cache_key](a, b, b_scale, out, ShapeDynamicSkinnyGemm._stream())
        return out

    def __call__(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        config: SkinnyFp8Ue8m0GemmConfig,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype, device=a.device)
        return self.run_into(a, b, b_scale, out, config)


shape_dynamic_skinny_fp8_ue8m0_gemm = ShapeDynamicSkinnyFp8Ue8m0Gemm()
shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm = ShapeDynamicSkinnyFp8W8A16Ue8m0Gemm()
