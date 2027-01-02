# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP6 (OCP MX E2M3 / E3M2) weight linear for AMD CDNA4 (gfx950) and CDNA3
(gfx942).

gfx950 converts one 32-element MXFP6 block (32 packed 6-bit codes in six
dwords) with its E8M0 scale to bf16 in a single instruction
(`v_cvt_scalef32_pk32_bf16_{fp6,bf6}`); gfx942 has no MX conversion and does
it with VALU ops through fp16 (`_cvt_bf16_cdna3` in `rocm_gluon`). Either way
the kernels stream the 6-bit weight and convert in registers.

Storage keeps each block as the checkpoint's 24 bytes (code i at bits
6i..6i+5), i.e. three int64, arranged in tiles of 16 rows x 256 k:
[N/16, K/256, 3 j, 16 row, 8 block] int64 (int64 j of each block in plane j),
so a wavefront's load of one plane of a tile is a contiguous 1 KB. N is
padded to a multiple of 256 (the largest BN, so no CTA reads past the
weight) and K to 256 with zero codes; scales stay raw.

M <= 256 (128 on gfx942) runs an MFMA kernel that converts the weight tile to
bf16 in registers; larger M dequantizes the weight once and calls the platform
GEMM.
Its tile config comes from a tuned JSON in `configs/` for the (N, K, device)
when one exists (written by `benchmarks/kernels/benchmark_rocm_mxfp6_linear.py
--tune --save-configs`), else from the `_default_mfma_cfg` heuristic.
"""

import functools
import json
import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp6E2M3Static,
    kMxfp6E3M2Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import get_device_name_as_file_name
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp6LinearKernel, MxFp6LinearLayerConfig

logger = init_logger(__name__)

_N_ALIGN = 256  # >= every BN, which divides it
_K_ALIGN = 256
_MFMA_MAX_M = 256
# gfx942 (swept on MI300X): M bucket -> config for N <= 4096, <= 12288, larger.
# Larger M is faster through the dequantized weight.
_MFMA_CFG_GFX942 = {
    16: ((16, 16, 8, 1), (16, 64, 2, 2), (16, 32, 2, 2)),
    32: ((32, 16, 4, 1), (32, 64, 1, 4), (32, 128, 1, 8)),
    64: ((32, 32, 4, 2), (64, 64, 2, 4), (64, 128, 1, 8)),
    128: ((32, 64, 2, 4), (64, 64, 1, 2), (64, 256, 1, 8)),
}


_CONFIG_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "configs")


def mfma_config_file_name(N: int, K: int) -> str:
    """Tuned-config file for an (N, K) linear on the current device; K is the
    weight's K padded to 256."""
    device_name = get_device_name_as_file_name()
    return f"N={N},K={K},device_name={device_name},dtype=mxfp6_w6a16.json"


@functools.cache
def _load_mfma_configs(N: int, K: int) -> dict[int, tuple[int, int, int, int]]:
    """{M: (BM, BN, KW, WN)} from the tuned JSON, or {} if there is none."""
    path = os.path.join(_CONFIG_DIR, mfma_config_file_name(N, K))
    if not os.path.exists(path):
        return {}
    logger.info("Using MXFP6 linear tile configs from %s", path)
    with open(path) as f:
        return {
            int(m): (c["BM"], c["BN"], c["KW"], c["WN"])
            for m, c in json.load(f).items()
        }


@functools.cache
def _mfma_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    """(BM, BN, KW, WN) for the MFMA kernel: the tuned config of the nearest M
    if a JSON exists for (N, K), else the default heuristic."""
    configs = _load_mfma_configs(N, K)
    if not configs:
        return _default_mfma_cfg(M, N, K)
    bm, bn, kw, wn = configs[min(configs, key=lambda m: abs(m - M))]
    while (K // 256) % kw:
        kw //= 2
    return bm, bn, kw, wn


def _default_mfma_cfg(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    """(BM, BN, KW, WN): KW x WN warps split K x BN. Swept on MI350X; see
    `_MFMA_CFG_GFX942` for gfx942."""
    if not current_platform.supports_mx():  # gfx942
        bucket = next(m for m in _MFMA_CFG_GFX942 if m >= M)
        cfg = _MFMA_CFG_GFX942[bucket][(N > 4096) + (N > 12288)]
    elif M > 64:
        if N <= 4096:
            cfg = (32, 64, 2, 4) if M <= 128 else (32, 64, 1, 4)
        else:
            cfg = (32, 64, 1, 4) if M <= 128 else (64, 64, 1, 4)
    elif N <= 4096:
        deep = K >= 8192
        if M <= 16:
            cfg = (16, 16, 8 if (8 if deep else 4) >= M else 4, 1)
        elif M <= 32:
            cfg = (16, 32, 4, 1) if deep else (16, 32, 2, 2)
        else:
            cfg = (16, 64, 2, 4)
    elif N >= 16384:
        if M <= 16:
            cfg = (16, 128, 1, 4) if M <= 8 else (16, 32, 1, 2)
        else:
            cfg = (32, 128, 1, 8) if M <= 32 else (32, 128, 1, 2)
    elif M <= 32:
        cfg = (16, 64, 2, 4) if M <= 16 else (32, 64, 2, 4)
    else:
        cfg = (32, 32, 1, 1)
    bm, bn, kw, wn = cfg
    while (K // 256) % kw:
        kw //= 2
    return bm, bn, kw, wn


def _mfma_max_m() -> int:
    """Largest M that runs the MFMA kernel; above it the weight is dequantized
    and the platform GEMM runs."""
    return _MFMA_MAX_M if current_platform.supports_mx() else max(_MFMA_CFG_GFX942)


def _dequant(
    w: torch.Tensor, s: torch.Tensor, n: int, k: int, fmt: str
) -> torch.Tensor:
    """Tiles [..., N', 3K'/32] and scales [..., N', K'/32], with at most one
    leading (expert) dim, to bf16 [..., n, k]."""
    from .rocm_gluon import _mxfp6_dequant_kernel

    w3, s3 = (w, s) if w.dim() == 3 else (w[None], s[None])
    out = torch.empty((w3.shape[0], n, k), dtype=torch.bfloat16, device=w.device)
    grid = (triton.cdiv(n, 16), triton.cdiv(k, 256), w3.shape[0])
    _mxfp6_dequant_kernel[grid](
        w3, s3, out, n, k, *w3.stride()[:2], *s3.stride()[:2], *out.stride()[:2],
        FMT=fmt, num_warps=2,
    )  # fmt: skip
    return out.view(*w.shape[:-2], n, k)


def _rocm_mxfp6_w6a16_linear_impl(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    fmt: str,
) -> torch.Tensor:
    M, K = x.shape
    if _mfma_max_m() < M:
        return torch.nn.functional.linear(x, _dequant(w, w_scale, n, K, fmt))
    k_pad = w.shape[1] * 32 // 3
    x = torch.nn.functional.pad(x, (0, k_pad - K)) if k_pad != K else x.contiguous()
    out = torch.empty((M, n), dtype=torch.bfloat16, device=x.device)
    args = (x, w, w_scale, out, M, n, k_pad, x.stride(0), w.stride(0))
    args += (w_scale.stride(0), out.stride(0))
    from .rocm_gluon import _mxfp6_mfma_kernel

    bm, bn, kw, wn = _mfma_cfg(M, n, k_pad)
    grid = (triton.cdiv(M, bm), triton.cdiv(n, bn))
    _mxfp6_mfma_kernel[grid](
        *args,
        FMT=fmt,
        BM=bm,
        BN=bn,
        KW=kw,
        WN=wn,
        EVEN_M=M % bm == 0,
        num_warps=kw * wn,
    )
    return out


def _rocm_mxfp6_w6a16_linear_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    n: int,
    fmt: str,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], n))


# Opaque: the path and tile choice branch on the token count, which a compiled
# caller must not freeze at its trace-time value.
direct_register_custom_op(
    op_name="rocm_mxfp6_w6a16_linear",
    op_func=_rocm_mxfp6_w6a16_linear_impl,
    fake_impl=_rocm_mxfp6_w6a16_linear_fake,
)


def repack_mxfp6_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed checkpoint FP6 weight -> the kernels' tiles (module docstring).

    Args:
        weight: [..., N, 3K/4] uint8, four FP6 codes per three bytes, code j
            of a group at bits 6j..6j+5 of the little-endian 24-bit word.
        weight_scale: [..., N, K/32] E8M0 (uint8).

    Returns:
        Tiled int64 [..., N', 3K'/32] and scales uint8 [..., N', K'/32]; N'
        and K' are N and K padded to multiples of 256 with zero codes.

    """
    *lead, N, K = weight.shape
    K = K * 4 // 3
    Np, Kp = round_up(N, _N_ALIGN), round_up(K, _K_ALIGN)
    b = weight.view(torch.uint8).reshape(*lead, N, K // 32, 24)
    b = torch.nn.functional.pad(b, (0, 0, 0, Kp // 32 - K // 32, 0, Np - N))
    # [n16, row, step, block, j] -> [n16, step, j, row, block]
    w = b.contiguous().view(torch.int64).view(*lead, Np // 16, 16, Kp // 256, 8, 3)
    d = len(lead)
    w = w.permute(*range(d), d, d + 2, d + 4, d + 1, d + 3).contiguous()
    scale = torch.nn.functional.pad(
        weight_scale.view(torch.uint8), (0, Kp // 32 - K // 32, 0, Np - N)
    )
    return w.view(*lead, Np, Kp * 3 // 32), scale.contiguous()


class RocmMxfp6LinearKernel(MxFp6LinearKernel):
    """MXFP6 weight-only (W6A16) linear for gfx942 and gfx950."""

    def __init__(self, config: MxFp6LinearLayerConfig) -> None:
        super().__init__(config)
        self.fmt = "e2m3" if config.weight_quant_key == kMxfp6E2M3Static else "e3m2"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "not ROCm"
        from vllm.platforms.rocm import on_gfx942, on_gfx950

        if not (on_gfx950() or on_gfx942()):
            return False, "requires gfx942 or gfx950"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp6LinearLayerConfig) -> tuple[bool, str | None]:
        if config.weight_quant_key not in (kMxfp6E2M3Static, kMxfp6E3M2Static):
            return False, "only supports MXFP6 weights"
        if config.activation_quant_key is not None:
            return False, "only supports unquantized (16-bit) activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        N = layer.weight.shape[0]
        K = layer.weight.shape[1] * 4 // 3
        weight_scale = layer.weight_scale.data[:N, : K // OCP_MX_BLOCK_SIZE]
        w, scale = repack_mxfp6_weight(layer.weight.data, weight_scale)
        replace_parameter(layer, "weight", w)
        replace_parameter(layer, "weight_scale", scale)
        layer.mxfp6_out_features = N

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise NotImplementedError(
                f"{type(self).__name__} supports bfloat16 activations only, got "
                f"{x.dtype}. Use --dtype bfloat16, or disable this kernel with "
                f"VLLM_DISABLED_KERNELS={type(self).__name__} for emulation."
            )
        out = torch.ops.vllm.rocm_mxfp6_w6a16_linear(
            x.reshape(-1, x.shape[-1]),
            layer.weight,
            layer.weight_scale,
            layer.mxfp6_out_features,
            self.fmt,
        )
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        if bias is not None:
            out = out + bias
        return out
