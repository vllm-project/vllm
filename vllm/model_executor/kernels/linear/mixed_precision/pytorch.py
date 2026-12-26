# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

from .MPLinearKernel import MPLinearKernel, MPLinearLayerConfig

_TORCH_INT4_W4A16_SUPPORTED_QUANT_TYPES = (
    scalar_types.uint4,
    scalar_types.uint4b8,
)


def _unpack_u4_int32_to_int8(t_packed: torch.Tensor) -> torch.Tensor:
    """Unpack 8 unsigned 4-bit integers per int32 along the last dimension."""
    num_groups, packed_n = t_packed.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=t_packed.device)
    unpacked = ((t_packed.unsqueeze(-1) >> shifts) & 0xF).to(torch.int8)
    return unpacked.reshape(num_groups, packed_n * 8).contiguous()


class TorchInt4W4A16LinearKernel(MPLinearKernel):
    """INT4 weight-only (W4A16) linear kernel using PyTorch's native
    `torch._weight_int4pack_mm_with_scales_and_zeros` on XPU.
    """

    backend = "torch"

    @classmethod
    def get_min_capability(cls) -> int:
        return -1

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "TorchInt4W4A16LinearKernel is only supported on XPU"
        if not hasattr(torch, "_weight_int4pack_mm_with_scales_and_zeros"):
            return (
                False,
                "PyTorch does not expose _weight_int4pack_mm_with_scales_and_zeros",
            )
        return True, None

    @classmethod
    def can_implement(cls, config: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_xpu():
            return False, "TorchInt4W4A16LinearKernel is only supported on XPU"

        if config.act_type not in (torch.bfloat16, torch.float16):
            return (
                False,
                "TorchInt4W4A16LinearKernel only supports BF16/FP16 activations",
            )

        if config.weight_type not in _TORCH_INT4_W4A16_SUPPORTED_QUANT_TYPES:
            return (
                False,
                (
                    f"Quant type ({config.weight_type}) not supported by "
                    "TorchInt4W4A16LinearKernel, supported types are: "
                    f"{_TORCH_INT4_W4A16_SUPPORTED_QUANT_TYPES}"
                ),
            )

        if config.group_size != -1 and (
            config.group_size <= 0 or config.group_size % 32 != 0
        ):
            return (
                False,
                (
                    f"Group size ({config.group_size}) not supported by "
                    "TorchInt4W4A16LinearKernel, supported group sizes are "
                    "multiples of 32 or -1"
                ),
            )

        if config.partition_weight_shape[0] % 32 != 0:
            return (
                False,
                (
                    f"Input size ({config.partition_weight_shape[0]}) not supported by "
                    "TorchInt4W4A16LinearKernel, supported sizes are multiples of 32"
                ),
            )

        if config.zero_points and config.partition_weight_shape[1] % 8 != 0:
            return (
                False,
                (
                    f"Output size ({config.partition_weight_shape[1]}) must be a "
                    "multiple of 8 for packed zero-points"
                ),
            )

        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.w_zp_name is None:
            self.w_zp_name = "w_zp"

        w_q_param = getattr(layer, self.w_q_name)
        w_s_param = getattr(layer, self.w_s_name)

        # GPTQ/AWQ and compressed-tensors WNA16 use different default layouts:
        # - GPTQ/AWQ: w_q is [K//8, N], w_s is [K//gs, N] -> transpose w_q
        # - compressed-tensors: w_q is [N, K//8], w_s is [N, K//gs] -> transpose w_s
        if w_q_param.shape[0] != w_s_param.shape[0]:
            w_q = w_q_param.data.t().contiguous()
            w_s = w_s_param.data.contiguous()
        else:
            w_q = w_q_param.data.contiguous()
            w_s = w_s_param.data.t().contiguous()

        replace_parameter(
            layer, self.w_q_name, torch.nn.Parameter(w_q, requires_grad=False)
        )
        replace_parameter(
            layer, self.w_s_name, torch.nn.Parameter(w_s, requires_grad=False)
        )

        # torch._weight_int4pack_mm_with_scales_and_zeros expects 2D int8
        # qZeros of shape [K//gs, N].
        if self.config.zero_points:
            zp_param = getattr(layer, self.w_zp_name)
            w_zp = zp_param.data
            zp_output_dim = getattr(zp_param, "output_dim", None)
            needs_transpose = (
                zp_output_dim == 0
                if w_zp.dtype == torch.int32 and zp_output_dim is not None
                else w_zp.shape[0] != w_s.shape[0]
            )
            w_zp = (w_zp.t() if needs_transpose else w_zp).contiguous()
            if w_zp.dtype == torch.int32:
                w_zp = _unpack_u4_int32_to_int8(w_zp)
            else:
                w_zp = w_zp.to(torch.int8).contiguous()
            replace_parameter(
                layer, self.w_zp_name, torch.nn.Parameter(w_zp, requires_grad=False)
            )
        else:
            w_zp = torch.full(
                w_s.shape,
                self.config.weight_type.bias,
                dtype=torch.int8,
                device=w_q.device,
            )
            replace_parameter(
                layer, self.w_zp_name, torch.nn.Parameter(w_zp, requires_grad=False)
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, w_zp = self._get_weight_params(layer)
        assert w_zp is not None
        out_shape = x.shape[:-1] + (w_s.shape[1],)
        reshaped_x = x.reshape(-1, x.shape[-1])
        group_size = (
            reshaped_x.shape[-1]
            if self.config.group_size == -1
            else self.config.group_size
        )
        out = torch._weight_int4pack_mm_with_scales_and_zeros(
            reshaped_x,
            w_q,
            group_size,
            w_s,
            w_zp,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(out_shape)
