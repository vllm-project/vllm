# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel, WarmupChoices
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import Fp8LinearKernel, Fp8LinearLayerConfig
from .rdna3.config_selector import PANEL_ROWS, Tile, select_tile

# Bound both BF16 buffers below 2 GiB even for N=65536 or K=32768.
_MAX_ROWS = 8192


class _FlydslGemm(VllmJitKernel["_FlydslGemm.CompileKey"]):
    @dataclass(frozen=True)
    class CompileKey:
        n: int
        k: int
        scale_count: int
        tile: Tile
        device: torch.device

    def dispatch(  # type: ignore[override]
        self, n: int, k: int, scale_count: int, tile: Tile, device: torch.device
    ) -> CompileKey:
        return self.CompileKey(
            n=n, k=k, scale_count=scale_count, tile=tile, device=device
        )

    def get_warmup_keys(
        self, n: int, k: int, scale_count: int, device: torch.device, max_m: int
    ) -> list[CompileKey]:
        tiles = dict.fromkeys(
            select_tile(m, n, k) for m in range(1, min(max_m, _MAX_ROWS) + 1)
        )
        return self._trace_dispatch(self.dispatch)(
            n=n, k=k, scale_count=scale_count, device=device, tile=WarmupChoices(*tiles)
        )

    def compile(self, compile_key: CompileKey) -> None:
        from .rdna3.runtime import compile_tile

        key = compile_key
        self._compiled_cache[key] = compile_tile(
            key.n, key.k, key.scale_count, key.tile
        )


_GEMM = _FlydslGemm()


def _rdna3_fp8_w8a16(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    import flydsl.expr as fx

    m, k = x.shape
    ng, kg, rows, width = packed.shape
    n = ng * rows
    if (
        width != 32
        or k != kg * width
        or PANEL_ROWS.get((n, k)) != rows
        or x.dtype != torch.bfloat16
        or packed.dtype != torch.uint8
        or scales.dtype != torch.float32
        or scales.shape not in ((1,), (n,))
        or packed.device != x.device
        or scales.device != x.device
        or not x.is_contiguous()
        or not packed.is_contiguous()
        or not scales.is_contiguous()
        or packed.data_ptr() % 16
    ):
        raise ValueError("Invalid FP8 W8A16 inputs or packed weight layout")
    if x.data_ptr() % 16:
        x = x.clone()
    out = x.new_empty((m, n))
    with torch.accelerator.device_index(x.device.index):
        stream = fx.Stream(torch.cuda.current_stream(x.device))
        for start in range(0, m, _MAX_ROWS):
            stop = min(start + _MAX_ROWS, m)
            tile = select_tile(stop - start, n, k)
            key = _GEMM.dispatch(n, k, scales.numel(), tile, x.device)
            gemm = _GEMM._get_or_compile(key)
            gemm(x[start:stop], packed, scales, out[start:stop], stream)
    return out


def _rdna3_fp8_w8a16_fake(
    x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((x.shape[0], packed.shape[0] * packed.shape[2]))


direct_register_custom_op(
    "rdna3_fp8_w8a16", _rdna3_fp8_w8a16, fake_impl=_rdna3_fp8_w8a16_fake
)


class Rdna3FlydslW8A16Fp8LinearKernel(Fp8LinearKernel):
    """Keep E4M3FN codes in panels and scale the FP32 accumulator per output."""

    backend = "flydsl"

    @classmethod
    def executed_activation_key(cls, activation_quant_key: QuantKey | None) -> None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm"
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            return False, "requires gfx1151"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "the reduction order depends on the batch size"
        try:
            if Version(version("flydsl")) < Version("0.4.1"):
                return False, "requires FlyDSL 0.4.1 or newer"
        except PackageNotFoundError:
            return False, "FlyDSL is not installed"
        return True, None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.input_dtype != torch.bfloat16 or config.out_dtype != torch.bfloat16:
            return False, "requires BF16 activations and output"
        key = config.weight_quant_key
        if key not in (kFp8StaticChannelSym, kFp8StaticTensorSym) or (
            key.dtype != torch.float8_e4m3fn
        ):
            return False, "requires tensor or channel scaled E4M3FN"
        if tuple(config.weight_shape) not in PANEL_ROWS:
            return False, "no measured gfx1151 schedule for this weight shape"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.config import get_current_vllm_config_or_none

        n, k = self.config.weight_shape
        assert getattr(layer, "processed_weight_dims", None) == (0, 1)
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.shape == (k, n)
        scales = layer.weight_scale.reshape(n).float().contiguous()
        # Fused shards often share a single multiplier. Check once at load time.
        if torch.equal(scales, scales[:1].expand_as(scales)):
            scales = scales[:1].clone()
        p = PANEL_ROWS[n, k]
        codes = layer.weight.t().view(torch.uint8)
        if ((codes & 127) == 127).any().item():
            raise ValueError(
                "The FP8 to BF16 conversion requires finite E4M3FN weights"
            )
        packed = codes.reshape(n // p, p, k // 32, 32).transpose(1, 2).contiguous()
        replace_parameter(layer, "weight", packed)
        replace_parameter(layer, "weight_scale", scales)
        config = get_current_vllm_config_or_none()
        if config is not None:
            _GEMM.register_warmup(
                n,
                k,
                scales.numel(),
                packed.device,
                config.scheduler_config.max_num_batched_tokens,
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = torch.ops.vllm.rdna3_fp8_w8a16(
            x.reshape(-1, x.shape[-1]).contiguous(), layer.weight, layer.weight_scale
        )
        if bias is not None:
            y = y + bias
        return y.reshape(*x.shape[:-1], self.config.weight_shape[0])

    def apply_scaled_mm(self, **kwargs) -> torch.Tensor:
        raise NotImplementedError("W8A16 takes unquantized activations")
