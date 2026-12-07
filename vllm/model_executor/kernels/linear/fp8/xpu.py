# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kFp8StaticTokenSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from .base import Fp8LinearKernel, Fp8LinearLayerConfig
from .block_base import Fp8BlockLinearKernel

if TYPE_CHECKING:
    from ..mxfp8.xpu import XPUMxFp8LinearKernel

logger = init_logger(__name__)


def block_fp8_to_mxfp8_(
    weight: torch.Tensor,
    block_scale: torch.Tensor,
    block_size: Sequence[int],
) -> torch.Tensor:
    """Requantize a block-FP8 weight to OCP MXFP8 in place.

    Each 1x32 group along K of the dequantized weight gets the power-of-two
    scale 2^ceil(log2(amax / 448)), so no group clips.

    Args:
        weight: [N, K] float8_e4m3fn weight, overwritten with the MXFP8 values.
        block_scale: [ceil(N / block_n), ceil(K / block_k)] dequantization
            scales (float32 or E8M0).
        block_size: (block_n, block_k) of ``block_scale``.

    Returns:
        E8M0 scales [N, K // 32], the MXFP8 checkpoint layout.

    """
    block_n, block_k = block_size
    n, k = weight.shape
    assert k % 32 == 0, f"MXFP8 needs K ({k}) to be a multiple of 32"
    fp8_max = torch.finfo(weight.dtype).max
    scale = block_scale.float()
    e8m0 = torch.empty((n, k // 32), dtype=torch.uint8, device=weight.device)
    # About 1K rows (whole row blocks) per step bounds the float32 temporaries.
    rows = block_n * max(1, 1024 // block_n)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        s = scale[r0 // block_n : (r1 + block_n - 1) // block_n]
        s = s.repeat_interleave(block_n, dim=0)[: r1 - r0]
        s = s.repeat_interleave(block_k, dim=1)[:, :k]
        w = (weight.data[r0:r1].float() * s).view(r1 - r0, k // 32, 32)
        amax = w.abs().amax(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
        exp = torch.ceil(torch.log2(amax / fp8_max)).clamp(-127, 127)
        q = (w / torch.exp2(exp).unsqueeze(-1)).clamp(-fp8_max, fp8_max)
        weight.data[r0:r1] = q.view(r1 - r0, k).to(weight.dtype)
        e8m0[r0:r1] = (exp + 127).to(torch.uint8)
    return e8m0.view(torch.float8_e8m0fnu)


class XPUW8A8Fp8LinearKernel(Fp8LinearKernel):
    _SUPPORTED_ACT_QUANT_KEYS = {
        kFp8DynamicTensorSym,
        kFp8DynamicTokenSym,
        kFp8StaticTensorSym,
        kFp8StaticTokenSym,
    }
    _SUPPORTED_WEIGHT_QUANT_KEYS = {
        kFp8StaticChannelSym,
        kFp8StaticTensorSym,
    }

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUW8A8Fp8Linear only support on XPU"
        return True, None

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_quant_key not in cls._SUPPORTED_WEIGHT_QUANT_KEYS:
            return (
                False,
                "XPUW8A8Fp8Linear only support per-channel and per-tensor quantization",
            )
        if c.activation_quant_key not in cls._SUPPORTED_ACT_QUANT_KEYS:
            return (
                False,
                (
                    "XPUW8A8Fp8Linear only support per-tensor and per-token activation "
                    "quantization"
                ),
            )
        if c.weight_quant_key.dtype not in {torch.float8_e5m2, torch.float8_e4m3fn}:
            return False, "XPUW8A8Fp8Linear only support FP8 weight dtype"
        if c.activation_quant_key.dtype not in {
            torch.float8_e5m2,
            torch.float8_e4m3fn,
        }:
            return False, "XPUW8A8Fp8Linear only support FP8 activation dtype"
        return True, None

    def __init__(
        self, c: Fp8LinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        super().__init__(c, layer_param_names)

    def input_quant_key(self) -> QuantKey | None:
        # fp8_gemm takes per-token scales [M, 1] as produced, so a dynamic
        # per-token activation can be quantized by a fused upstream kernel.
        if self.config.activation_quant_key == kFp8DynamicTokenSym:
            return kFp8DynamicTokenSym
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Ensure weight is stored as C-contiguous [K, N] (KN layout).

        Checkpoints store weight as [N, K]; fp8_gemm requires [K, N],
        C-contiguous.  Three incoming layouts are possible:
          • [N, K] C-contiguous   ← direct checkpoint   → .t().contiguous()
          • [K, N] Fortran-order  ← fp8.py's weight.t() → .contiguous()
          • [K, N] C-contiguous   ← already correct     → no-op

        For square weights (K == N) the shape is ambiguous; contiguity is used
        as a proxy: C-contiguous ≡ checkpoint [N, K] (needs transpose);
        Fortran-order ≡ fp8.py already transposed (needs only contiguous).
        """
        K = getattr(layer, "input_size_per_partition", self.config.weight_shape[1])
        N = getattr(layer, "output_size_per_partition", self.config.weight_shape[0])
        w = layer.weight

        if w.shape not in {(K, N), (N, K)}:
            raise ValueError(
                f"XPUW8A8Fp8LinearKernel expects weight shape ({K},{N}) or ({N},{K}), "
                f"but got {tuple(w.shape)}"
            )

        needs_transpose = w.shape == (N, K) if K != N else w.is_contiguous()
        layer_weight = w.t() if needs_transpose else w
        replace_parameter(layer, "weight", layer_weight)
        ws = layer.weight_scale
        if ws.numel() == 1:
            replace_parameter(layer, "weight_scale", ws.reshape(1))

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        # B is C-contiguous [K, N] from process_weights_after_loading.
        # fp8_gemm routes on scale dtype (float32) and numel:
        #   As [1]   → per-tensor  (numel==1 branch)
        #   As [M,1] → per-token   (group={1,K} branch, broadcast across K)
        #   Bs [1]   → per-tensor
        #   Bs [N]   → per-channel (mask=bit1 branch)
        # No shape manipulation needed here.
        output = torch.ops._xpu_C.fp8_gemm(A, B, out_dtype, As, Bs, bias)
        return output.view(*output_shape)


def _is_xpu_woq_supported(kernel_name: str) -> tuple[bool, str | None]:
    if not current_platform.is_xpu():
        return False, f"{kernel_name} only support on XPU"
    from vllm._xpu_ops import xpu_ops

    if xpu_ops.supports_fp8_compute():
        return False, f"{kernel_name} is only used on XPUs without native FP8"
    return True, None


class XPUW8A16Fp8LinearKernel(Fp8LinearKernel):
    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return _is_xpu_woq_supported("XPUW8A16Fp8Linear")

    @classmethod
    def can_implement(cls, c: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.weight_quant_key not in {kFp8StaticChannelSym, kFp8StaticTensorSym}:
            return (
                False,
                (
                    "XPUW8A16Fp8Linear only support per-channel and per-tensor "
                    "quantization"
                ),
            )
        if c.weight_quant_key.dtype not in {torch.float8_e5m2, torch.float8_e4m3fn}:
            return False, "XPUW8A16Fp8Linear only support FP8 weight dtype"
        return True, None

    def __init__(
        self, c: Fp8LinearLayerConfig, layer_param_names: Sequence[str]
    ) -> None:
        assert self.can_implement(c)[0]
        assert self.is_supported()[0]
        self.config = c
        self.layer_param_names = layer_param_names

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # fp8_gemm_w8a16 expects weight in [in, out] layout.
        # Transpose if weight is still in [out, in] layout.
        # For square matrices, use contiguity as tie-breaker:
        # checkpoint weights are contiguous, .t() views are not.
        weight = layer.weight
        out_features, in_features = self.config.weight_shape

        if weight.shape == (out_features, in_features) and (
            in_features != out_features or weight.is_contiguous()
        ):
            replace_parameter(layer, "weight", weight.data.t())
        # else: already in [in, out] layout — no-op

        weight_scale = layer.weight_scale.t().contiguous()
        replace_parameter(layer, "weight_scale", weight_scale.data)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = layer.weight
        weight_scale = layer.weight_scale
        orig_shape = x.shape
        x = x.reshape(-1, orig_shape[-1])  # flatten to [tokens, hidden]
        out = torch.ops._xpu_C.fp8_gemm_w8a16(x, weight, weight_scale, bias)
        return out.reshape(*orig_shape[:-1], out.shape[-1])

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        pass


class XPUFp8BlockLinearKernel(Fp8BlockLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUFp8BlockLinearKernel only support on XPU"
        return True, None

    def __init__(self, config: FP8ScaledMMLinearLayerConfig) -> None:
        super().__init__(config)
        # Set at load when VLLM_XPU_BLOCK_FP8_AS_MXFP8 converts the layer.
        self.mxfp8: XPUMxFp8LinearKernel | None = None

    def input_quant_key(self) -> QuantKey | None:
        if self.mxfp8 is not None:
            return self.mxfp8.input_quant_key()
        return super().input_quant_key()

    def _can_convert_to_mxfp8(self, layer: torch.nn.Module) -> bool:
        if (
            not envs.VLLM_XPU_BLOCK_FP8_AS_MXFP8
            or not self.apply_input_quant
            or getattr(layer, "is_bmm", False)
        ):
            return False
        weight = layer.weight
        scale = self._get_layer_params(layer).block_scale
        return (
            weight.dim() == 2
            and weight.dtype == torch.float8_e4m3fn
            and weight.shape[1] % 32 == 0
            and scale.dtype in (torch.float32, torch.float8_e8m0fnu)
        )

    def _convert_to_mxfp8(self, layer: torch.nn.Module) -> None:
        from ..mxfp8.Mxfp8LinearKernel import Mxfp8LinearLayerConfig
        from ..mxfp8.xpu import XPUMxFp8LinearKernel

        params = self._get_layer_params(layer)
        mx_scale = block_fp8_to_mxfp8_(
            layer.weight, params.block_scale, self.weight_group_shape
        )
        # The block scales no longer describe the weight.
        delattr(layer, params.block_scale_attr)
        layer.register_parameter(
            "weight_scale", torch.nn.Parameter(mx_scale, requires_grad=False)
        )
        layer.weight_block_size = [1, 32]
        self.mxfp8 = XPUMxFp8LinearKernel(
            Mxfp8LinearLayerConfig(weight_shape=tuple(layer.weight.shape))
        )
        self.mxfp8.process_weights_after_loading(layer)
        logger.info_once(
            "VLLM_XPU_BLOCK_FP8_AS_MXFP8: block-FP8 linear weights requantized "
            "to MXFP8 (1x32 E8M0 scales)."
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if self.mxfp8 is None:
            return super().apply_weights(layer, x, bias, **kwargs)
        assert isinstance(x, torch.Tensor)
        return self.mxfp8.apply_weights(layer, x, bias)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        if self._can_convert_to_mxfp8(layer):
            self._convert_to_mxfp8(layer)
            return
        super().process_weights_after_loading(layer)
        scale_attr = (
            "weight_scale_inv" if hasattr(layer, "weight_scale_inv") else "weight_scale"
        )
        scale = getattr(layer, scale_attr)

        # Ragged N (N % block_n != 0): oneDNN needs n_blocks to divide N.
        # Weight untouched; only repeat scale rows to a finer N-group gn that
        # divides both N and block_n (gn = gcd(N, block_n)):
        #   scale [ceil(N/block_n), K/block_k] --> [N/gn, K/block_k]
        # oneDNN only accepts gn that is a multiple of 16, and gcd(N, block_n)
        # is a power of two (block_n=128), so gn must be >= 16. No-op when
        # N % block_n == 0.
        block_n, block_k = self.weight_group_shape
        N, K = layer.weight.shape
        if N % block_n != 0:
            gn = math.gcd(N, block_n)
            assert gn % 16 == 0, (
                f"XPU block-scaled FP8: N ({N}) yields group width {gn}, but "
                f"oneDNN only supports multiples of 16; this weight shape is "
                f"unsupported."
            )
            col_start = torch.arange(N // gn, device=scale.device) * gn
            src_idx = torch.div(col_start, block_n, rounding_mode="floor")
            scale = scale.index_select(0, src_idx).contiguous()

        # Ragged K needs the runtime activation scale expanded too, which we
        # don't handle; DeepSeek/GLM keep K block-aligned, so fail loudly.
        assert K % block_k == 0, (
            f"XPU block-scaled FP8 requires K ({K}) to be a multiple of the "
            f"weight block size ({block_k}); ragged-K weights are unsupported."
        )

        # Checkpoint scale is [n_blocks, k_blocks] (one value per block tile).
        # oneDNN fp8_gemm requires contiguous [k_blocks, n_blocks] layout.
        # We store the transposed contiguous buffer as a .t() view so that:
        #   - MLA's scaled_dequantize still sees [n_blocks, k_blocks] shape
        #   - apply_block_scaled_mm recovers the contiguous buffer via .t()
        scale_kn = scale.data.t().contiguous()  # [k_blocks, n_blocks]
        replace_parameter(layer, scale_attr, scale_kn.t())  # view: [n_blocks, k_blocks]

        if getattr(layer, "is_bmm", False):
            self._prepare_bmm_params(layer, scale_kn)

    def _prepare_bmm_params(
        self, layer: torch.nn.Module, scale_kn: torch.Tensor
    ) -> None:
        """Precompute batched weight and scale for grouped fp8_bmm (e.g. wo_a).

        Splits scale [k_blocks, n_blocks] into [G, k_blocks, n_blocks_per_group]
        and weight [N_total, K] into [G, K, N_per_group] for batch GEMM.
        """
        batch = layer.bmm_batch_size
        k_blocks, n_blocks = scale_kn.shape
        layer.bmm_scale = (
            scale_kn.reshape(k_blocks, batch, n_blocks // batch)
            .permute(1, 0, 2)
            .contiguous()
        )
        w = layer.weight
        N_total, K = w.shape
        layer.bmm_weight = w.reshape(batch, N_total // batch, K).permute(
            0, 2, 1
        )  # [G, K, N_per_group]

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # B is [N, K]; .t() gives [K, N] view (no copy).
        # Bs is stored as [n_blocks, k_blocks] view; .t() recovers the
        # contiguous [k_blocks, n_blocks] buffer that oneDNN expects.
        return torch.ops._xpu_C.fp8_gemm(
            A,
            B.t(),
            self.config.out_dtype,
            As,
            Bs.t(),
            torch.Tensor(),
        )


class XPUFp8W8A16BlockLinearKernel(XPUFp8BlockLinearKernel):
    """Weight-only block FP8 for XPUs without native FP8 (e.g. Arc B-series).

    Reuses the weight/scale preparation of XPUFp8BlockLinearKernel but feeds
    the 16-bit activation straight into oneDNN fp8_gemm_w8a16 with the
    checkpoint block scales, skipping the activation quantization.
    """

    apply_input_quant = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        return _is_xpu_woq_supported("XPUFp8W8A16BlockLinear")

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: Fp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.input_dtype not in (torch.float16, torch.bfloat16):
            return False, "XPUFp8W8A16BlockLinear needs fp16/bf16 activations"
        return super().can_implement(config)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        # A is the unquantized 16-bit activation (As is an unused placeholder).
        # B.t() is the [K, N] view and Bs.t() the contiguous [k_blocks,
        # n_blocks] scale, as in the W8A8 kernel.
        return torch.ops._xpu_C.fp8_gemm_w8a16(A, B.t(), Bs.t(), None)
