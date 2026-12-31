# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm execution of Muse Glimmer fractional_q4 text projections."""

from typing import Any

import torch

from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.fractional_q4 import (
    FractionalQ4Config,
    FractionalQ4W4A8LinearMethod,
)
from vllm.utils.torch_utils import direct_register_custom_op

from .amd import dispatch
from .amd.config import weight_layout
from .amd.types import Layout, Operation
from .base import LinearBinding


class RocmFractionalQ4Config(FractionalQ4Config):
    activation_bits: int = 8
    _explicit_activation_bits: bool = False
    operation = Operation.LINEAR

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
        architectures = getattr(hf_config, "architectures", None) or ()
        draft = any(name.startswith("DFlash") for name in architectures)
        self.operation = Operation.DRAFTER if draft else Operation.LINEAR
        if not self._explicit_activation_bits:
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


class RocmFractionalQ4LinearMethod(FractionalQ4W4A8LinearMethod):
    """Reuse shared weight registration. Bind the backend once per load."""

    def __init__(self, config: RocmFractionalQ4Config):
        super().__init__(config)
        self.bits = config.activation_bits
        self.operation = config.operation

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.linear import RowParallelLinear

        if layer.frac_q4_params_dtype != torch.bfloat16:
            raise ValueError("ROCm fractional_q4 requires BF16 activations")
        self.shared_peak = (
            self.bits == 8
            and isinstance(layer, RowParallelLinear)
            and layer.tp_size > 1
        )
        weights = layer.weight_packed, layer.weight_scale, layer.weight_offset
        n, half_k = weights[0].shape
        arch = ""
        num_cu = 0
        if weights[0].is_cuda:
            props = torch.cuda.get_device_properties(weights[0].device)
            arch = dispatch.resolve_arch(props.gcnArchName)
            num_cu = props.multi_processor_count
        layout = weight_layout(arch, n, 2 * half_k, self.bits)
        self.binding = LinearBinding(
            arch=arch,
            num_cu=num_cu,
            tp_size=getattr(layer, "tp_size", 1),
            operation=self.operation,
            bits=self.bits,
            layout=layout,
        )
        if layout is Layout.CHECKPOINT:
            return
        packed = dispatch.prepare(layout, *weights)
        for param, tensor in zip(weights, packed, strict=True):
            param.data = tensor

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
        peak = None
        if self.shared_peak:
            from vllm.distributed import tensor_model_parallel_all_gather

            local = flat.abs().amax(dim=-1, keepdim=True)
            peak = (
                tensor_model_parallel_all_gather(local, dim=-1)
                .float()
                .amax(-1, keepdim=True)
            )
        op = torch.ops.vllm.fractional_q4_linear if flat.is_cuda else dispatch.linear
        out = op(
            flat,
            layer.weight_packed,
            layer.weight_scale,
            layer.weight_offset,
            self.binding.arch,
            self.binding.bits,
            peak,
            self.binding.num_cu,
            self.binding.tp_size,
            self.binding.operation.value,
            self.binding.layout.value,
        )
        if bias is not None:
            out = out + bias
        return out.view(shape)


def _fake_linear(
    x, qw, ws, off, arch, bits, peak, num_cu, tp_size, operation, layout_name
):
    return x.new_empty((x.shape[0], qw.shape[0]))


direct_register_custom_op(
    op_name="fractional_q4_linear",
    op_func=dispatch.linear,
    fake_impl=_fake_linear,
)
