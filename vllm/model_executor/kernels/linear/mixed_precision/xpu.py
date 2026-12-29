# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

from vllm.logger import init_logger
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

_XPUWNA16_SUPPORTED_QUANT_TYPES = (scalar_types.uint4, scalar_types.uint4b8)

logger = init_logger(__name__)


def prepare_xpu_w4a16_nt_weights(
    layer: torch.nn.Module,
    w_q_name: str,
    w_zp_name: str,
) -> None:
    """Prepare packed GPTQ int4 weights in contiguous "NT" layout for oneDNN.

    Keeps the logical `(K // 8, N)` shape expected by `int4_gemm_w4a16` with
    column-major strides `(1, K // 8)`, and installs the fixed symmetric
    zero-point `8` on the weights' device.
    """
    qweight_data = getattr(layer, w_q_name).data
    qweight_ct = qweight_data.t().contiguous()
    replace_parameter(layer, w_q_name, qweight_ct.t())
    replace_parameter(
        layer,
        w_zp_name,
        torch.tensor([8], dtype=torch.int8, device=qweight_data.device),
    )


def apply_xpu_w4a16_gemm(
    x: torch.Tensor,
    w_q_nt: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    group_size: int,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute oneDNN `int4_gemm_w4a16` and restore leading dimensions."""
    out_shape = x.shape[:-1] + (w_q_nt.shape[1],)
    reshaped_x = x.reshape(-1, x.shape[-1])
    out = torch.ops._xpu_C.int4_gemm_w4a16(
        reshaped_x,
        w_q_nt,
        bias,
        w_s,
        w_zp,
        group_size,
        None,  # Retained by the external XPU op ABI.
    )
    return out.reshape(out_shape)


def apply_xpu_w4a8_gemm(
    x: torch.Tensor,
    w_q_nt: torch.Tensor,
    w_s: torch.Tensor,
    w_zp: torch.Tensor | None,
    group_size: int,
    bias: torch.Tensor | None = None,
    *,
    x_scale_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Execute oneDNN `int4_gemm_w4a8` with dynamic int8 activation quant."""
    out_shape = x.shape[:-1] + (w_q_nt.shape[1],)
    reshaped_x = x.reshape(-1, x.shape[-1])  # [M, K]
    from vllm._xpu_ops import xpu_ops as ops

    quant_x, x_scale, x_zero = ops.dynamic_per_token_int8_quant_ref(reshaped_x, True, 8)
    if x_scale_dtype is not None:
        x_scale = x_scale.to(x_scale_dtype)

    out = torch.ops._xpu_C.int4_gemm_w4a8(
        quant_x,
        x_scale,
        x_zero,
        w_q_nt,
        w_s,
        w_zp,
        group_size,
        None,  # Retained by the external XPU op ABI.
        bias,
    )
    return out.to(x.dtype).reshape(out_shape)


class XPUwNa16LinearKernel(MPLinearKernel):
    backend = "xpu"
    preserve_nt_layout: bool = False

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUwNa16 only supported on XPU"

        if c.act_type != torch.bfloat16 and c.act_type != torch.float16:
            return False, "XPUwNa16 only supports BF16/FP16 activations"

        if c.weight_type not in _XPUWNA16_SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type ({c.weight_type}) not supported by "
                    "XPUwNa16, supported types are: "
                    f"{_XPUWNA16_SUPPORTED_QUANT_TYPES}"
                ),
            )
        if c.group_size != -1 and c.group_size % 32 != 0:
            return (
                False,
                (
                    f"Group size ({c.group_size}) not supported by "
                    "XPUwNa16, supported group sizes are multiples of 32"
                ),
            )

        if c.partition_weight_shape[0] % 32 != 0:
            return (
                False,
                (
                    f"Input size ({c.partition_weight_shape[0]}) not supported by "
                    "XPUwNa16, supported sizes are multiples of 32"
                ),
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module):
        # Default name since marlin requires empty parameter for zp,
        # TODO: remove this requirement from marlin (allow optional tensors)
        if self.w_zp_name is None:
            self.w_zp_name = "w_zp"

        if self.preserve_nt_layout:
            prepare_xpu_w4a16_nt_weights(
                layer,
                w_q_name=self.w_q_name,
                w_zp_name=self.w_zp_name,
            )
            return

        need_transpose = False
        qweight_shape = getattr(layer, self.w_q_name).shape
        scale_shape = getattr(layer, self.w_s_name).shape
        # gptq marlin and compressed tensors wna16 expect different default
        # layouts for weight and scale, so we check the shapes to determine
        # if we need to transpose
        if qweight_shape[0] != scale_shape[0]:
            need_transpose = True

        if need_transpose:
            getattr(layer, self.w_q_name).data = (
                getattr(layer, self.w_q_name).data.t().contiguous()
            )
            getattr(layer, self.w_s_name).data = getattr(layer, self.w_s_name).data
        else:
            getattr(layer, self.w_s_name).data = (
                getattr(layer, self.w_s_name).data.t().contiguous()
            )

        if self.config.zero_points:
            # (FIXME): maybe zero points should also be transposed.
            getattr(layer, self.w_zp_name).data = (
                getattr(layer, self.w_zp_name).data.t().contiguous()
            )
        else:
            device = getattr(layer, self.w_q_name).device
            weight_zero_point = torch.tensor([8], dtype=torch.int8, device=device)
            replace_parameter(layer, self.w_zp_name, weight_zero_point)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, w_zp = self._get_weight_params(layer)
        w_q_nt = w_q if self.preserve_nt_layout else w_q.t()
        return apply_xpu_w4a16_gemm(
            x=x,
            w_q_nt=w_q_nt,
            w_s=w_s,
            w_zp=w_zp,
            group_size=self.config.group_size,
            bias=bias,
        )


class XPUW4A8IntLinearKernel(MPLinearKernel):
    """XPU kernel for W4A8 integer quantization using oneDNN int4_gemm_w4a8.

    Weights are symmetric group-quantized int4 packed as uint4.
    Activations are dynamically quantized per-token to symmetric int8.
    """

    backend = "xpu"
    prepacked_nt_layout: bool = False
    x_scale_dtype: torch.dtype | None = None

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "XPUW4A8Int only supported on XPU"
        if c.act_type not in (torch.bfloat16, torch.float16):
            return False, "XPUW4A8Int requires BF16/FP16 activations"
        if c.weight_type != scalar_types.int4:
            return (
                False,
                f"XPUW4A8Int requires int4 weights, got {c.weight_type}",
            )
        if c.zero_points:
            return False, "XPUW4A8Int only supports symmetric weight quantization"
        if c.group_size != -1 and c.group_size % 32 != 0:
            return (
                False,
                (
                    f"Group size ({c.group_size}) not supported by XPUW4A8Int, "
                    "must be a multiple of 32"
                ),
            )
        in_size, out_size = c.partition_weight_shape
        if in_size % 8 != 0 or out_size % 8 != 0:
            return (
                False,
                f"in/out sizes ({in_size}, {out_size}) must be multiples of 8",
            )

        if c.act_type != torch.float16:
            logger.warning_once(
                "XPUW4A8IntLinearKernel is running with model dtype %s, "
                "but int4_gemm_w4a8 produces float16 output. Recommend "
                "setting --dtype float16 for best performance.",
                c.act_type,
            )

        return True, None

    def _pack_int4_weight(self, w: torch.Tensor) -> torch.Tensor:
        # w is [N, K] int8 with values in [-8, 7]
        w_u4 = w.to(torch.int32) + 8  # shift to [0, 15]
        w_u4 = w_u4.reshape(w.shape[0], w.shape[1] // 8, 8)  # [N, K/8, 8]
        shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=w.device)
        packed = ((w_u4 & 0xF) << shifts[None, None, :]).sum(dim=2).to(torch.int32)
        return packed

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.w_zp_name is None:
            self.w_zp_name = "weight_zero_point"

        if self.prepacked_nt_layout:
            return

        w_s = getattr(layer, self.w_s_name)
        w_s.data = w_s.data.t().contiguous()

        w_q_param = getattr(layer, self.w_q_name)
        device = w_q_param.device
        # TODO: support asymmetric quantization
        weight_zero_point = torch.tensor([8], dtype=torch.int8, device=device)
        replace_parameter(layer, self.w_zp_name, weight_zero_point)

        # weight_packed is [out, in] int8, signed int4 values in [-8, 7]
        w = w_q_param.data  # [out, in]

        # TODO: implement asym case
        packed = self._pack_int4_weight(w)  # [out, in/8] packed uint4

        replace_parameter(
            layer,
            self.w_q_name,
            torch.nn.Parameter(packed, requires_grad=False),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, w_zp = self._get_weight_params(layer)
        w_q_nt = w_q if self.prepacked_nt_layout else w_q.t()
        return apply_xpu_w4a8_gemm(
            x=x,
            w_q_nt=w_q_nt,
            w_s=w_s,
            w_zp=w_zp,
            group_size=self.config.group_size,
            bias=bias,
            x_scale_dtype=self.x_scale_dtype,
        )
