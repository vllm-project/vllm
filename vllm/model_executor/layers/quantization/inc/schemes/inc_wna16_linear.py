# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.kernels.linear import (
    MPLinearKernel,
    MPLinearLayerConfig,
    XPUwNa16LinearKernel,
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.xpu import (
    apply_xpu_w4a16_gemm,
    prepare_xpu_w4a16_nt_weights,
)
from vllm.model_executor.layers.quantization.auto_awq import AutoAWQConfig
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQConfig
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    check_marlin_supported,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.model_executor.utils import replace_parameter, retire_parameter
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types

from .inc_scheme import INCLinearScheme

if TYPE_CHECKING:
    from ..config_parser import INCLayerConfig


class INCWNA16LinearScheme(INCLinearScheme):
    def __init__(self, layer_config: "INCLayerConfig") -> None:
        self.layer_config = layer_config
        self.linear_method = self._build_inner_method()

    @classmethod
    def get_min_capability(cls) -> int:
        return 60

    def _build_inner_method(self):
        if self.layer_config.is_gptq:
            return self._build_gptq_method()
        if self.layer_config.is_awq:
            return self._build_awq_method()
        raise NotImplementedError(
            f"WNA16 linear scheme does not support {self.layer_config}"
        )

    def _build_gptq_method(self):
        assert isinstance(self.layer_config.group_size, int), (
            "WNA16 only supports integer group_size."
        )

        gptq_type_map = {
            (4, True): scalar_types.uint4b8,
            (8, True): scalar_types.uint8b128,
        }
        use_marlin = (
            self.layer_config.backend == "auto" or "marlin" in self.layer_config.backend
        ) and (self.layer_config.bits, self.layer_config.sym) in gptq_type_map
        if use_marlin:
            use_marlin = check_marlin_supported(
                gptq_type_map[(self.layer_config.bits, self.layer_config.sym)],
                self.layer_config.group_size,
                has_zp=not self.layer_config.sym,
            )

        if use_marlin:
            from vllm.model_executor.layers.quantization.auto_gptq import (
                AutoGPTQLinearMethod,
            )

            return AutoGPTQLinearMethod(
                AutoGPTQConfig(
                    weight_bits=self.layer_config.bits,
                    group_size=self.layer_config.group_size,
                    desc_act=False,
                    is_sym=self.layer_config.sym,
                    lm_head_quantized=False,
                    dynamic={},
                    full_config={},
                )
            )

        raise NotImplementedError(
            f"INC quantization with bits={self.layer_config.bits}, "
            f"sym={self.layer_config.sym} is not supported. "
            "Only 4-bit and 8-bit symmetric quantization is supported "
            "with Marlin kernels."
        )

    def _build_awq_method(self):
        assert isinstance(self.layer_config.group_size, int), (
            "WNA16 only supports integer group_size."
        )

        awq_type_map = {
            4: scalar_types.uint4,
            8: scalar_types.uint8,
        }
        use_marlin = (
            self.layer_config.backend == "auto" or "marlin" in self.layer_config.backend
        ) and self.layer_config.bits in awq_type_map
        if use_marlin:
            use_marlin = check_marlin_supported(
                awq_type_map[self.layer_config.bits],
                self.layer_config.group_size,
                not self.layer_config.sym,
            )

        if use_marlin:
            from vllm.model_executor.layers.quantization.auto_awq import (
                AutoAWQMarlinLinearMethod,
            )

            return AutoAWQMarlinLinearMethod(
                AutoAWQConfig(
                    weight_bits=self.layer_config.bits,
                    group_size=self.layer_config.group_size,
                    zero_point=not self.layer_config.sym,
                    lm_head_quantized=False,
                    modules_to_not_convert=[],
                    full_config={},
                )
            )

        from vllm.model_executor.layers.quantization.auto_awq import (
            AutoAWQLinearMethod,
        )

        return AutoAWQLinearMethod(
            AutoAWQConfig(
                weight_bits=self.layer_config.bits,
                group_size=self.layer_config.group_size,
                zero_point=not self.layer_config.sym,
                lm_head_quantized=False,
            )
        )

    def create_weights(
        self,
        layer: "torch.nn.Module",
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: "torch.dtype",
        **extra_weight_attrs,
    ) -> None:
        return self.linear_method.create_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: "torch.nn.Module") -> None:
        return self.linear_method.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: "torch.nn.Module",
        x: "torch.Tensor",
        bias: "torch.Tensor | None" = None,
    ) -> "torch.Tensor":
        return self.linear_method.apply(layer, x, bias)


class INCXPULinearBase(INCLinearScheme):
    # AWQ packs nibbles within each int32 in the order [0, 2, 4, 6, 1, 3, 5, 7];
    # this permutation undoes that ordering so values can be repacked in
    # standard sequential (GPTQ) order.
    _REVERSE_AWQ_PACK_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]

    def __init__(self, layer_config: "INCLayerConfig") -> None:
        self.weight_bits = layer_config.bits
        assert isinstance(layer_config.group_size, int), (
            "INCXPULinearBase requires integer group_size."
        )
        self.group_size = layer_config.group_size

        self.sym = layer_config.sym
        self.pack_factor = 32 // self.weight_bits
        self.is_awq_packed = layer_config.is_awq

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    def _create_inc_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        params_dtype: torch.dtype,
        weight_loader: Any,
    ) -> None:
        output_size_per_partition = sum(output_partition_sizes)
        scales_and_zp_size = input_size_per_partition // self.group_size

        if self.is_awq_packed:
            # AWQ: qweight [in, out // pack_factor] packed along output dim
            qweight = PackedvLLMParameter(
                data=self._alloc_qweight_data(
                    (
                        input_size_per_partition,
                        output_size_per_partition // self.pack_factor,
                    ),
                    torch.int32,
                    input_size_per_partition,
                    output_size_per_partition,
                ),
                input_dim=0,
                output_dim=1,
                packed_dim=1,
                packed_factor=self.pack_factor,
                weight_loader=weight_loader,
            )
        else:
            # GPTQ: qweight [in // pack_factor, out] packed along input dim
            qweight = PackedvLLMParameter(
                data=self._alloc_qweight_data(
                    (
                        input_size_per_partition // self.pack_factor,
                        output_size_per_partition,
                    ),
                    torch.int32,
                    input_size_per_partition,
                    output_size_per_partition,
                ),
                input_dim=0,
                output_dim=1,
                packed_dim=0,
                packed_factor=self.pack_factor,
                weight_loader=weight_loader,
            )
        scales = GroupQuantScaleParameter(
            data=torch.empty(
                scales_and_zp_size,
                output_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=0,
            output_dim=1,
            weight_loader=weight_loader,
        )
        # Both AWQ and GPTQ checkpoints store qzeros with this shape; for
        # symmetric quantization the values are ignored downstream.
        qzeros = PackedvLLMParameter(
            data=torch.empty(
                scales_and_zp_size,
                output_size_per_partition // self.pack_factor,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=self.pack_factor,
            weight_loader=weight_loader,
        )

        layer.register_parameter("qweight", qweight)
        layer.register_parameter("scales", scales)
        layer.register_parameter("qzeros", qzeros)

    def _alloc_qweight_data(
        self,
        shape: tuple[int, int],
        dtype: torch.dtype,
        in_features: int,
        out_features: int,
    ) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype)

    def _convert_awq_qweight_to_gptq(self, qw: torch.Tensor) -> torch.Tensor:
        """Convert AWQ qweight [K, N // pf] to GPTQ qweight [K // pf, N].

        AWQ packs along the output dim with a non-standard nibble order; GPTQ
        packs along the input dim with sequential nibble order. The conversion
        is lossless — it only reshuffles bits.
        """
        size_bits = self.weight_bits
        pack_factor = self.pack_factor
        mask = (1 << size_bits) - 1
        device = qw.device
        reverse_order = torch.tensor(
            self._REVERSE_AWQ_PACK_ORDER, dtype=torch.long, device=device
        )
        shifts = torch.arange(0, 32, size_bits, dtype=torch.int32, device=device)

        K, N_packed = qw.shape
        N = N_packed * pack_factor

        # Unpack int32 → individual values, fix AWQ nibble ordering
        unpacked = (qw.unsqueeze(-1) >> shifts) & mask  # (K, N_packed, pf)
        unpacked = unpacked[:, :, reverse_order]
        unpacked = unpacked.reshape(K, N)  # (K, N)

        # Repack along input dim (dim 0) in sequential nibble order
        unpacked = unpacked.reshape(K // pack_factor, pack_factor, N)
        new_qw = (unpacked.to(torch.int32) << shifts[None, :, None]).sum(
            dim=1, dtype=torch.int32
        )
        return new_qw.contiguous()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        self._create_inc_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            params_dtype=params_dtype,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )


class INCXPULinearMethod(INCXPULinearBase):
    """XPU linear method for INC w4a16 quantization (symmetric only).

    Supports both GPTQ-packed (`auto_round:auto_gptq`) and AWQ-packed
    (`auto_round:auto_awq`) AutoRound checkpoints. AWQ-packed qweights are
    losslessly repacked into the GPTQ-style nibble layout during
    `process_weights_after_loading`, before delegating to the shared
    `XPUwNa16LinearKernel` (or `prepare_xpu_w4a16_nt_weights` fallback when
    off-XPU or unaligned) for the oneDNN "NT" transpose that
    `torch.ops._xpu_C.int4_gemm_w4a16` expects.
    """

    def __init__(self, layer_config: "INCLayerConfig") -> None:
        super().__init__(layer_config)
        self.kernel: MPLinearKernel | None = None

    def _select_xpu_mp_kernel(
        self,
        *,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        weight_type: ScalarType,
        w_s_param_name: str,
    ) -> MPLinearKernel | None:
        if not (current_platform.is_xpu() and self.weight_bits == 4 and self.sym):
            return None
        mp_config = MPLinearLayerConfig(
            full_weight_shape=(input_size, output_size),
            partition_weight_shape=(
                input_size_per_partition,
                sum(output_partition_sizes),
            ),
            weight_type=weight_type,
            act_type=params_dtype,
            group_size=self.group_size,
            zero_points=False,
            has_g_idx=False,
        )
        try:
            kernel_cls = choose_mp_linear_kernel(mp_config)
            return kernel_cls(
                mp_config,
                w_q_param_name="qweight",
                w_s_param_name=w_s_param_name,
                w_zp_param_name="qzeros",
            )
        except ValueError:
            return None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        super().create_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        weight_type = (
            scalar_types.uint4 if self.is_awq_packed else scalar_types.uint4b8
        )
        kernel = self._select_xpu_mp_kernel(
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            weight_type=weight_type,
            w_s_param_name="scales",
        )
        if isinstance(kernel, XPUwNa16LinearKernel):
            kernel.preserve_nt_layout = True
            self.kernel = kernel
        else:
            self.kernel = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.is_awq_packed:
            # Lossless repack: AWQ [K, N // pf] -> GPTQ [K // pf, N]
            replace_parameter(
                layer,
                "qweight",
                self._convert_awq_qweight_to_gptq(layer.qweight.data),
            )

        if self.kernel is not None:
            self.kernel.process_weights_after_loading(layer)
        else:
            prepare_xpu_w4a16_nt_weights(
                layer, w_q_name="qweight", w_zp_name="qzeros"
            )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.kernel is not None:
            return self.kernel.apply_weights(layer, x, bias)
        return apply_xpu_w4a16_gemm(
            x=x,
            w_q_nt=layer.qweight,
            w_s=layer.scales,
            w_zp=layer.qzeros,
            group_size=self.group_size,
            bias=bias,
        )


class INCARKLinearMethod(INCXPULinearBase):
    def __init__(self, layer_config: "INCLayerConfig") -> None:
        super().__init__(layer_config)

        from .inc_ark_ops import get_ark_state

        is_available, error_str, ark, quant_linear_cls = get_ark_state()
        if not is_available or ark is None or quant_linear_cls is None:
            reason = error_str or "unknown error"
            raise ImportError(f"Failed to import auto_round_kernel. {reason}")

        self.ark = ark
        self.quant_linear_cls = quant_linear_cls

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        super().create_weights(
            layer=layer,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            input_size=input_size,
            output_size=output_size,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )
        layer.in_features = input_size_per_partition
        layer.out_features = sum(output_partition_sizes)
        layer.params_dtype = params_dtype
        layer.ark_reserved_nbytes = layer.qweight.untyped_storage().nbytes()

    def _alloc_qweight_data(
        self,
        shape: tuple[int, int],
        dtype: torch.dtype,
        in_features: int,
        out_features: int,
    ) -> torch.Tensor:
        probe = torch.empty(0, dtype=dtype)
        if probe.device.type != "xpu":
            return torch.empty(shape, dtype=dtype)
        from auto_round_kernel.qlinear import BITS_DTYPE_MAPPING

        packed_nbytes = self.ark.packed_weight_size(
            probe,
            out_features,
            in_features,
            self.group_size,
            "int8",
            BITS_DTYPE_MAPPING[self.weight_bits],
            "fp16",
            not self.sym,
        )
        qweight_nbytes = shape[0] * shape[1] * dtype.itemsize
        if packed_nbytes <= qweight_nbytes:
            return torch.empty(shape, dtype=dtype)
        buffer = torch.empty(packed_nbytes, dtype=torch.int8)
        return buffer[:qweight_nbytes].view(dtype).view(shape)

    def _into_qweight_storage(
        self, layer: torch.nn.Module, packed: torch.Tensor
    ) -> torch.Tensor:
        qweight = layer.qweight
        storage = qweight.untyped_storage()
        owned_nbytes = max(
            qweight.numel() * qweight.element_size(),
            getattr(layer, "ark_reserved_nbytes", 0),
        )
        if (
            not packed.is_contiguous()
            or not qweight.is_contiguous()
            or packed.device != qweight.device
            or qweight.storage_offset() != 0
            or packed.nbytes > min(owned_nbytes, storage.nbytes())
        ):
            return packed
        flat = torch.empty(0, dtype=torch.int8, device=qweight.device).set_(storage)
        dst = flat[: packed.nbytes].view(packed.dtype).view(packed.shape)
        return dst.copy_(packed)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if hasattr(layer, "input_size_per_partition"):
            in_features = layer.input_size_per_partition
        elif hasattr(layer, "input_size"):
            in_features = layer.input_size
        else:
            raise AttributeError("Cannot determine in_features for layer.")

        if hasattr(layer, "output_partition_sizes"):
            out_features = sum(layer.output_partition_sizes)
        elif hasattr(layer, "output_size_per_partition"):
            out_features = layer.output_size_per_partition
        elif hasattr(layer, "output_size"):
            out_features = layer.output_size
        else:
            out_features = layer.scales.shape[-1]

        ark_linear = self.quant_linear_cls(
            bits=self.weight_bits,
            group_size=self.group_size,
            sym=self.sym,
            in_features=in_features,
            out_features=out_features,
            bias=layer.bias is not None,
            weight_dtype=layer.params_dtype,
        )
        ark_linear.to(layer.qweight.device)

        with torch.no_grad():
            qweight_src = layer.qweight.detach()
            if self.is_awq_packed:
                # ARK consumes GPTQ-style packed nibbles; convert AWQ losslessly.
                qweight_src = self._convert_awq_qweight_to_gptq(qweight_src)
            ark_linear.qweight = qweight_src.contiguous()
            if hasattr(layer, "qzeros") and layer.qzeros is not None:
                ark_linear.qzeros = layer.qzeros.detach()
            else:
                ark_linear.qzeros = None
            ark_linear.scales = layer.scales.detach().to(layer.params_dtype)
            if hasattr(layer, "bias") and layer.bias is not None:
                ark_linear.bias.copy_(layer.bias.detach())

        ark_linear.post_init()

        packed = self._into_qweight_storage(layer, ark_linear.qweight.detach())
        replace_parameter(layer, "qweight", packed)
        layer.ark_bias = ark_linear.bias
        layer.ark_compute_type = ark_linear.cdt
        layer.ark_weight_type = ark_linear.wdt
        layer.ark_scale_type = ark_linear.sdt

        # ARK holds its own qzeros/scales; the loaded params keep their data.
        if getattr(layer, "qzeros", None) is not None:
            retire_parameter(layer, "qzeros")
        retire_parameter(layer, "scales")

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.ops.vllm.inc_ark_woq_linear.default(
            x,
            layer.qweight,
            layer.ark_bias,
            layer.out_features,
            layer.in_features,
            self.group_size,
            layer.ark_compute_type,
            layer.ark_weight_type,
            layer.ark_scale_type,
            not self.sym,
        )
