# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm execution of Muse Glimmer fractional_q4 text projections."""

from typing import Any

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4W4A8LinearMethod,
)
from vllm.triton_utils import HAS_TRITON


class RocmFractionalQ4Config(FractionalQ4Config):
    activation_bits: int = 8
    _explicit_activation_bits: bool = False

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RocmFractionalQ4Config":
        result = super().from_config(config)
        assert isinstance(result, cls)
        if result.group_size != 256 or config.get("format", "packed") != "packed":
            raise ValueError(
                "ROCm fractional_q4 requires packed weights, group_size=256"
            )
        bits = config.get("activation_bits")
        if bits is not None:
            if bits not in (8, 16):
                raise ValueError("activation_bits must be 8 or 16")
            result.activation_bits = bits
            result._explicit_activation_bits = True
        return result

    def maybe_update_config(self, model_name, hf_config=None, revision=None):
        # The target quantizes activations, the DFlash assistant keeps BF16.
        if not self._explicit_activation_bits:
            architectures = getattr(hf_config, "architectures", None) or ()
            draft = any(name.startswith("DFlash") for name in architectures)
            self.activation_bits = 16 if draft else 8

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase) and prefix.endswith("_conv.kernel_projection"):
            return UnquantizedLinearMethod()
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, FractionalQ4W4A8LinearMethod):
            return RocmFractionalQ4LinearMethod(self)
        return method


GROUP_SIZE = 256
_ACT_MIN_SCALE = 2.0**-24
# Bounds the reference's scratch memory: elements of one [groups, M, N] tile.
_REF_TILE = 1 << 23
_REF_ROWS = 4096


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """[N, K / 2] bytes -> [N, K] codes. The low nibble is the even column."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def dequantize(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """The BF16 weights the checkpoint was trained with."""
    q = unpack_uint4(packed).unflatten(-1, (scale.shape[-1], -1)).float()
    weight = (q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)
    return weight.flatten(-2).to(torch.bfloat16)


def act_quant(
    x: torch.Tensor, group_size: int = GROUP_SIZE
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per token: x [M, K] -> codes [M, K] int8, scales [M]
    float32 (each an FP16 value), code sums per group [M, K / group] int32."""
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127.0).clamp(min=_ACT_MIN_SCALE)
    scale = scale.to(torch.float16).float()
    codes = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    sums = codes.unflatten(-1, (-1, group_size)).sum(-1, dtype=torch.int32)
    return codes, scale.squeeze(-1), sums


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """The product `xs * sum_g ws * (sum_k qx * qw + off * sx)`, [M, N] in BF16.

    The dot product of a group is an integer below 2**19, so FP32 holds it and
    every partial sum exactly. Only the sum over groups rounds, in FP64.
    """
    m, (n, groups) = qx.shape[0], ws.shape
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    step_m = max(1, _REF_TILE // (groups * min(n, _REF_ROWS)))
    for j in range(0, n, _REF_ROWS):
        rows = slice(j, j + _REF_ROWS)
        # [G, group, N]
        w = unpack_uint4(qw[rows]).unflatten(-1, (groups, -1)).permute(1, 2, 0)
        w = w.float()
        scale = ws[rows].t().double().unsqueeze(1)
        offset = off[rows].t().double().unsqueeze(1)
        for i in range(0, m, step_m):
            toks = slice(i, i + step_m)
            x = qx[toks].unflatten(-1, (groups, -1)).transpose(0, 1).float()
            dot = torch.bmm(x, w).double()
            acc = (dot + offset * sx[toks].t().unsqueeze(-1)) * scale
            y[toks, rows] = (acc.sum(0) * xs[toks].double().unsqueeze(-1)).to(y.dtype)
    return y


def w4a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Multiply x by the dequantized weight: [M, N] in BF16, accumulated in FP32."""
    x = x.float()
    chunks = [
        F.linear(x, dequantize(q, s, o).float()).to(torch.bfloat16)
        for q, s, o in zip(
            qw.split(_REF_ROWS), ws.split(_REF_ROWS), off.split(_REF_ROWS), strict=True
        )
    ]
    return torch.cat(chunks, dim=-1)


def _select_kernels(arch: str, k: int):
    if HAS_TRITON and arch in {"gfx950", "gfx1100", "gfx1151", "gfx1200", "gfx1201"}:
        from . import int4_triton

        if int4_triton.supports(k):
            return int4_triton.act_quant, int4_triton.w4a8
    return act_quant, w4a8


class RocmFractionalQ4LinearMethod(FractionalQ4W4A8LinearMethod):
    """Reuse shared weight registration. Bind the backend once per load."""

    def __init__(self, config: RocmFractionalQ4Config):
        super().__init__(config)
        self.quantize_activations = config.activation_bits == 8

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.linear import RowParallelLinear
        from vllm.platforms.rocm import _GCN_ARCH

        if layer.frac_q4_params_dtype != torch.bfloat16:
            raise ValueError("ROCm fractional_q4 requires BF16 activations")
        if not self.quantize_activations:
            return
        if isinstance(layer, RowParallelLinear) and layer.tp_size > 1:
            raise NotImplementedError("Sharded W4A8 requires a shared activation peak")
        arch = _GCN_ARCH.split(":")[0] if envs.VLLM_ROCM_GLIMMER_INT4_KERNELS else ""
        k = layer.weight_packed.shape[1] * 2
        self.quantize, self.gemm = _select_kernels(arch, k)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = (*x.shape[:-1], layer.frac_q4_out_n)
        if x.numel() == 0:
            return x.new_empty(shape)
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        weights = layer.weight_packed, layer.weight_scale, layer.weight_offset
        if self.quantize_activations:
            out = self.gemm(*self.quantize(flat), *weights)
        else:
            out = w4a16(flat, *weights)
        if bias is not None:
            out = out + bias
        return out.view(shape)
