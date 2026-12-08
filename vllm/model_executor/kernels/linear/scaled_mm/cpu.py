# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

from vllm import _cpu_ops as ops
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _upcast_e8m0_to_fp32,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    convert_to_channelwise,
)
from vllm.model_executor.layers.utils import check_cpu_sgl_kernel
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum

from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)
from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)

# BLOCK_K in csrc/cpu/sgl-kernels/gemm.h — the AMX kernel's fixed K-block size.
_BLOCK_SIZE_K = 128


def _convert_bias_to_fp32(layer: torch.nn.Module) -> None:
    """fp8_scaled_mm_cpu reads the bias as fp32. Layers with `skip_bias_add`
    return the bias to the model instead, so keep their dtype."""
    if getattr(layer, "bias", None) is not None and not getattr(
        layer, "skip_bias_add", False
    ):
        replace_parameter(layer, "bias", layer.bias.data.float())


class CPUInt8ScaledMMLinearKernel(Int8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU."
        return True, None

    @classmethod
    def can_implement(cls, c: Int8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, _, _, _, _ = self.layer_param_names
        weight = getattr(layer, w_q_name)
        dtype = weight.dtype
        N, K = weight.size()
        if (
            current_platform.get_cpu_architecture() == CpuArchEnum.X86
            and self.config.input_symmetric
            and check_cpu_sgl_kernel(N, K, dtype)
        ):
            self.linear_method = self._apply_weights_sgl
            self.process_weights_for_sgl(layer)
        else:
            self.linear_method = self._apply_weights_onednn
            self.process_weights_for_onednn(layer)

    def process_weights_for_onednn(self, layer: torch.nn.Module) -> None:
        # WEIGHT
        # Transpose to [K, N] for convenience
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        weight = getattr(layer, w_q_name)
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(weight.t().data, requires_grad=False),
        )

        # WEIGHT SCALE
        # oneDNN kernels support only per-tensor and per-channel.
        # If we have a fused module (QKV, MLP) with per tensor scales (thus N
        # scales being passed to the kernel), convert to the per-channel case.
        is_fused_module = len(layer.logical_widths) > 1
        weight_scale = getattr(layer, w_s_name)
        if is_fused_module and not self.config.is_channelwise:
            weight_scale = convert_to_channelwise(weight_scale, layer.logical_widths)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )

        # INPUT SCALE
        if self.config.is_static_input_scheme:
            input_scale = getattr(layer, i_s_name)

            if self.config.input_symmetric:
                replace_parameter(
                    layer,
                    i_s_name,
                    torch.nn.Parameter(input_scale.max(), requires_grad=False),
                )
            else:
                input_zero_point = getattr(layer, i_zp_name)

                # reconstruct the ranges
                int8_traits = torch.iinfo(torch.int8)
                azps = input_zero_point.to(dtype=torch.int32)
                range_max = (input_scale * (int8_traits.max - azps)).max()
                range_min = (input_scale * (int8_traits.min - azps)).min()

                scale = (range_max - range_min) / (int8_traits.max - int8_traits.min)
                replace_parameter(
                    layer, i_s_name, torch.nn.Parameter(scale, requires_grad=False)
                )

                azp = (
                    (int8_traits.min - range_min / scale).round().to(dtype=torch.int32)
                )
                replace_parameter(
                    layer, i_zp_name, torch.nn.Parameter(azp, requires_grad=False)
                )

        # Different from cutlass, oneDNN kernels only need the AZP adjustment
        # term for dynamic quantization. And s_b should be folded into the
        # term. Such as:
        # s_a * s_b * [(A - zp_a)B] + bias =
        # s_a * (s_b * AB) - s_a * s_b * zp_a * B + bias =
        # s_a * GEMM_output - s_a * zp_a * adj + bias
        if not (self.config.input_symmetric and self.config.is_static_input_scheme):
            weight = getattr(layer, w_q_name)
            weight_scale = getattr(layer, w_s_name)
            azp_adj = weight.sum(dim=0, keepdim=True, dtype=torch.float32)
            azp_adj = azp_adj * weight_scale.squeeze()
            setattr(
                layer,
                azp_adj_name,
                torch.nn.Parameter(azp_adj, requires_grad=False),
            )

        weight = getattr(layer, w_q_name)
        self.dnnl_handler = ops.create_onednn_scaled_mm(
            weight,
            getattr(layer, w_s_name),
            torch.get_default_dtype(),
            getattr(layer, i_s_name) is None,
            not self.config.input_symmetric,
            32,
        )
        # weight is prepacked and maintained by the dnnl_handler,
        # release the original weight storage
        replace_parameter(layer, w_q_name, weight.new_empty(0))
        del weight

    def process_weights_for_sgl(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, _, _, _ = self.layer_param_names
        # WEIGHT
        weight = getattr(layer, w_q_name)
        packed_weight = torch.ops._C.convert_weight_packed(weight)
        replace_parameter(
            layer, w_q_name, torch.nn.Parameter(packed_weight, requires_grad=False)
        )

        if layer.bias is not None:
            bias = layer.bias
            layer.register_parameter(
                "bias_fp32", torch.nn.Parameter(bias.float().data, requires_grad=False)
            )

        # WEIGHT SCALE
        # CPU SGL kernels only support per-channel.
        # For per-tensor quant, convert to the per-channel case.
        weight_scale = getattr(layer, w_s_name)
        if not self.config.is_channelwise:
            weight_scale = convert_to_channelwise(weight_scale, layer.logical_widths)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(weight_scale.data, requires_grad=False),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.linear_method(
            layer,
            x,
            bias,
        )

    def _apply_weights_onednn(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_shape = x.shape
        x = x.reshape(-1, x_shape[-1]) if len(x_shape) > 2 else x
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        # ops.scaled_int8_quant supports both dynamic and static quant:
        # * dynamic, i_s is None and x_s computed from x.
        # * static, i_s is scalar and x_s is i_s.
        x_q, x_s, x_zp = ops.onednn_scaled_int8_quant(
            x, i_s, i_zp, self.config.input_symmetric
        )

        m = x.size(0)
        n = self.dnnl_handler.n
        out = torch.empty((m, n), dtype=x.dtype)
        ops.onednn_scaled_mm(self.dnnl_handler, x_q, out, x_s, x_zp, azp_adj, bias)
        out = out.reshape(x_shape[:-1] + (n,)) if len(x_shape) > 2 else out
        return out

    def _apply_weights_sgl(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_shape = x.shape
        x = x.reshape(-1, x_shape[-1]) if len(x_shape) > 2 else x
        w_q, w_s, _, _, _ = self._get_layer_params(layer)
        out = torch.ops._C.int8_scaled_mm_with_quant(
            x,
            w_q,
            w_s,
            layer.bias_fp32 if bias is not None else None,
            x.dtype,
            True,
        )
        out = out.reshape(x_shape[:-1] + (out.size(-1),)) if len(x_shape) > 2 else out
        return out


class CPUFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """FP8 W8A16 block-quantized GEMM via AMX BRGEMM on CPU."""

    # Input stays BF16 — no FP8 activation quantization.
    apply_input_quant = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if not torch.cpu._is_amx_tile_supported():
            return False, "requires AMX tile support (Sapphire Rapids or newer)."
        if not ops._supports_cpu_fp8_w8a16:
            return False, "fp8_scaled_mm_cpu op not available."
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        # Validate weight block shape
        weight_gs = config.weight_quant_key.scale.group_shape
        if weight_gs.col <= 0 or weight_gs.col != 128:
            return False, (
                "CPU FP8 kernel requires K-dimension block size of 128, "
                f"got {weight_gs.col}."
            )
        if weight_gs.row <= 0 or weight_gs.row % 32 != 0:
            return False, (
                "CPU FP8 kernel requires N-dimension block size to be "
                f"a positive multiple of 32, got {weight_gs.row}."
            )
        if config.out_dtype not in (torch.bfloat16, torch.float32):
            return False, "Only bfloat16/float32 output dtype supported."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _convert_bias_to_fp32(layer)
        if getattr(layer, "_cpu_skip_gemm_dispatch", False):
            return
        # Skip the base class process (FP8 padding / fnuz normalization)
        # which is GPU-oriented.  Instead, VNNI-prepack weights for AMX.
        params = self._get_layer_params(layer)

        # MLA's kv_b_proj (see `_cpu_skip_gemm_dispatch`): MLA reads this
        # weight to derive W_UK/W_UV, so keep the checkpoint [N, K] layout and
        # let the kernel pack on the fly instead.
        if not getattr(layer, "_cpu_skip_gemm_dispatch", False):
            packed_weight = torch.ops._C.convert_weight_packed(params.weight)
            replace_parameter(
                layer,
                params.WEIGHT,
                torch.nn.Parameter(packed_weight, requires_grad=False),
            )

        # Re-wrap scale as a plain Parameter so the kernel can read it
        # without weight-loader metadata interfering.
        scale_attr = (
            params.WEIGHT_SCALE_INV
            if params.weight_scale_inv is not None
            else params.WEIGHT_SCALE
        )
        weight_scale = (
            params.weight_scale_inv
            if params.weight_scale_inv is not None
            else params.weight_scale
        )
        assert weight_scale is not None
        if weight_scale.dtype in (torch.float8_e8m0fnu, torch.uint8):
            weight_scale = _upcast_e8m0_to_fp32(weight_scale.data)
        replace_parameter(
            layer,
            scale_attr,
            torch.nn.Parameter(weight_scale.data.contiguous(), requires_grad=False),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        params = self._get_layer_params(layer)
        weight_scale = (
            params.weight_scale_inv
            if params.weight_scale_inv is not None
            else params.weight_scale
        )

        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        out = torch.ops._C.fp8_scaled_mm_cpu(
            x_2d,
            params.weight,
            weight_scale,
            list(self.weight_group_shape),
            bias,
            x.dtype,
            not getattr(layer, "_cpu_skip_gemm_dispatch", False),  # is_vnni
        )
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "CPUFp8BlockScaledMMKernel overrides apply_weights directly."
        )


class CPUFp8PerTensorScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    """FP8 W8A16 per-tensor-scaled GEMM via AMX BRGEMM on CPU.

    Reuses the block-scaled AMX kernel (fp8_scaled_mm_cpu) with a single
    synthetic block spanning the whole weight, so activations stay BF16/FP32
    — no FP8 activation quantization, unlike PerTensorTorchFP8ScaledMMLinearKernel.
    """

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if not torch.cpu._is_amx_tile_supported():
            return False, "requires AMX tile support (Sapphire Rapids or newer)."
        if not ops._supports_cpu_fp8_w8a16:
            return False, "fp8_scaled_mm_cpu op not available."
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        if not c.weight_quant_key.scale.group_shape.is_per_tensor():
            return False, "requires a per-tensor weight scale."
        if not c.activation_quant_key.scale.group_shape.is_per_tensor():
            return False, "requires a per-tensor activation scale."
        if c.out_dtype not in (torch.bfloat16, torch.float32):
            return False, "Only bfloat16/float32 output dtype supported."
        n = c.weight_shape[0]
        if n % 32 != 0:
            # The AMX tinygemm kernel tiles N in chunks of 32 and cannot
            # handle a remainder tile smaller than that.
            return False, f"requires weight output dim (N={n}) to be a multiple of 32."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, _, _ = self.layer_param_names
        # Fp8LinearMethod transposes weight to (K, N) for torch._scaled_mm-style
        # kernels; convert_weight_packed/fp8_scaled_mm_cpu expect (N, K), as
        # produced by CUDA nn.Linear-style checkpoints.
        weight = getattr(layer, w_name).t().contiguous()
        n, k = weight.shape

        packed_weight = torch.ops._C.convert_weight_packed(weight)
        replace_parameter(
            layer, w_name, torch.nn.Parameter(packed_weight, requires_grad=False)
        )

        # Synthesize a single-block "block scale" tensor from the scalar
        # per-tensor weight scale so fp8_scaled_mm_cpu can be reused as-is.
        weight_scale = getattr(layer, w_s_name)
        self._block_size_n = -(-n // 32) * 32  # round up to a multiple of 32
        num_k_blocks = -(-k // _BLOCK_SIZE_K)
        block_scale = weight_scale.reshape(()).expand(1, num_k_blocks).contiguous()
        replace_parameter(
            layer, w_s_name, torch.nn.Parameter(block_scale, requires_grad=False)
        )
        _convert_bias_to_fp32(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_name, w_s_name, _, _ = self.layer_param_names
        weight = getattr(layer, w_name)
        weight_scale = getattr(layer, w_s_name)

        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        out = torch.ops._C.fp8_scaled_mm_cpu(
            x_2d,
            weight,
            weight_scale,
            [self._block_size_n, _BLOCK_SIZE_K],
            bias,
            x.dtype,
            True,  # is_vnni (weight already prepacked)
        )
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out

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
        raise NotImplementedError(
            "CPUFp8PerTensorScaledMMLinearKernel overrides apply_weights directly."
        )


class CPUFp8ChannelWiseScaledMMLinearKernel(CPUFp8PerTensorScaledMMLinearKernel):
    """FP8 W8A16 per-channel-scaled GEMM via AMX BRGEMM on CPU.

    fp8_scaled_mm_cpu only supports block scales whose N extent is a multiple
    of 32, so the GEMM runs with unit block scales and the per-output-channel
    weight scale is applied to the output afterwards. Activations stay
    BF16, regardless of the checkpoint's activation scheme.
    """

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        # A per-tensor key is accepted too: the kernel takes a scalar or a
        # per-channel scale (W8A16 schemes expand per-tensor scales).
        weight_gs = c.weight_quant_key.scale.group_shape
        if not (weight_gs.is_per_channel() or weight_gs.is_per_tensor()):
            return False, "requires a per-channel or per-tensor weight scale."
        if c.out_dtype != torch.bfloat16:
            return False, "Only bfloat16 output dtype supported."
        n = c.weight_shape[0]
        if n % 32 != 0:
            return False, f"requires weight output dim (N={n}) to be a multiple of 32."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, _, _ = self.layer_param_names
        weight = getattr(layer, w_name).t().contiguous()
        n, k = weight.shape

        packed_weight = torch.ops._C.convert_weight_packed(weight)
        replace_parameter(
            layer, w_name, torch.nn.Parameter(packed_weight, requires_grad=False)
        )

        self._block_size_n = n
        num_k_blocks = -(-k // _BLOCK_SIZE_K)
        self._unit_block_scale = torch.ones(1, num_k_blocks, dtype=torch.float32)
        channel_scale = getattr(layer, w_s_name).reshape(-1).to(torch.float32)
        replace_parameter(
            layer, w_s_name, torch.nn.Parameter(channel_scale, requires_grad=False)
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_name, w_s_name, _, _ = self.layer_param_names
        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        out = torch.ops._C.fp8_scaled_mm_cpu(
            x_2d,
            getattr(layer, w_name),
            self._unit_block_scale,
            [self._block_size_n, _BLOCK_SIZE_K],
            None,
            x.dtype,
            True,  # is_vnni (weight already prepacked)
        )
        out = (out.float() * getattr(layer, w_s_name)).to(x.dtype)
        if bias is not None:
            out += bias
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out


class CPUFp8BlockScaledMMLinearKernel(CPUFp8PerTensorScaledMMLinearKernel):
    """FP8 W8A16 block-quantized GEMM via AMX BRGEMM on CPU.

    Mirrors CPUFp8BlockScaledMMKernel as a FP8ScaledMMLinearKernel, for W8A16
    schemes that keep the checkpoint [N, K] weight and block scale.
    """

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        weight_gs = c.weight_quant_key.scale.group_shape
        if weight_gs.col != _BLOCK_SIZE_K:
            return False, (
                f"requires K-dimension block size of {_BLOCK_SIZE_K}, "
                f"got {weight_gs.col}."
            )
        if weight_gs.row <= 0 or weight_gs.row % 32 != 0:
            return False, (
                "requires N-dimension block size to be a positive multiple "
                f"of 32, got {weight_gs.row}."
            )
        # fp8_scaled_mm_cpu takes bf16/fp16 input and outputs the input dtype.
        if c.out_dtype not in (torch.bfloat16, torch.float16):
            return False, "Only bfloat16/float16 output dtype supported."
        if c.input_dtype != c.out_dtype:
            return False, "requires the same input and output dtype."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_name, w_s_name, _, _ = self.layer_param_names
        packed_weight = torch.ops._C.convert_weight_packed(getattr(layer, w_name))
        replace_parameter(
            layer, w_name, torch.nn.Parameter(packed_weight, requires_grad=False)
        )

        weight_scale = getattr(layer, w_s_name).data
        if weight_scale.dtype in (torch.float8_e8m0fnu, torch.uint8):
            weight_scale = _upcast_e8m0_to_fp32(weight_scale)
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(weight_scale.contiguous(), requires_grad=False),
        )
        _convert_bias_to_fp32(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_name, w_s_name, _, _ = self.layer_param_names
        weight_gs = self.config.weight_quant_key.scale.group_shape
        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        out = torch.ops._C.fp8_scaled_mm_cpu(
            x_2d,
            getattr(layer, w_name),
            getattr(layer, w_s_name),
            [weight_gs.row, weight_gs.col],
            bias,
            x.dtype,
            True,  # is_vnni (weight already prepacked)
        )
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out


class CPUFp8W8A8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    """FP8 W8A8 block-quantized GEMM with dynamic per-token activation quant on CPU."""

    # Activation quant is done inside fp8_scaled_mm_with_quant;
    # the base class must not apply a second quant step.
    apply_input_quant = False

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if not torch.cpu._is_amx_tile_supported():
            return False, "requires AMX tile support (Sapphire Rapids or newer)."
        if not ops.cpu_has_amx_fp8():
            return False, (
                "requires native AMX-FP8 hardware; falls back "
                "to CPUFp8BlockScaledMMKernel (W8A16) otherwise."
            )
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        # Same block-shape requirements as the W8A16 sibling kernel.
        weight_gs = config.weight_quant_key.scale.group_shape
        if weight_gs.col <= 0 or weight_gs.col != 128:
            return False, (
                "CPU FP8 W8A8 block kernel requires K-dimension block size of 128, "
                f"got {weight_gs.col}."
            )
        if weight_gs.row <= 0 or weight_gs.row % 32 != 0:
            return False, (
                "CPU FP8 W8A8 block kernel requires N-dimension block size to be "
                f"a positive multiple of 32, got {weight_gs.row}."
            )
        if config.out_dtype not in (torch.bfloat16, torch.float32):
            return False, "Only bfloat16/float32 output dtype supported."
        n = config.weight_shape[0]
        if n % 32 != 0:
            # float8_linear_prepack_cpu tiles N in chunks of 32 and cannot
            # handle a remainder tile smaller than that.
            return False, f"requires weight output dim (N={n}) to be a multiple of 32."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepack block-quantized FP8 weight for W8A8 AMX BRGEMM.

        For block-quant FP8 models weight is stored as [N, K] (NOT transposed,
        unlike non-block FP8 where vLLM stores [K, N]).

        float8_linear_prepack_cpu expects:
          weight:  [N, K]
          scales:  [N, G]  where G = K / block_k

        weight_scale_inv from the checkpoint has shape [ceil(N/block_n), G],
        so we expand rows from ceil(N/block_n) to N via repeat_interleave.
        """
        params = self._get_layer_params(layer)
        weight = params.weight  # [N, K]

        # MLA's kv_b_proj (see `_cpu_skip_gemm_dispatch`): MLA reads this
        # weight to derive W_UK/W_UV, so keep the checkpoint [N, K] layout and
        # its block scales; apply_weights falls back to the W8A16 op.
        if getattr(layer, "_cpu_skip_gemm_dispatch", False):
            return

        weight_scale = (
            params.weight_scale_inv
            if params.weight_scale_inv is not None
            else params.weight_scale
        )  # [ceil(N/block_n), ceil(K/block_k)]
        assert weight_scale is not None, "FP8 W8A8 block kernel requires weight scale."

        N = weight.shape[0]
        block_n = self.weight_group_shape.row  # e.g. 128

        # Expand scale rows: [ceil(N/block_n), G] → [N, G]
        if weight_scale.size(0) != N:
            weight_scale_expanded = weight_scale.repeat_interleave(block_n, dim=0)[
                :N, :
            ].contiguous()
        else:
            weight_scale_expanded = weight_scale.contiguous()

        packed_weight, packed_scales = torch.ops._C.float8_linear_prepack_cpu(
            weight, weight_scale_expanded.to(torch.float32)
        )

        scale_attr = (
            params.WEIGHT_SCALE_INV
            if params.weight_scale_inv is not None
            else params.WEIGHT_SCALE
        )
        replace_parameter(
            layer,
            params.WEIGHT,
            torch.nn.Parameter(packed_weight, requires_grad=False),
        )
        replace_parameter(
            layer,
            scale_attr,
            torch.nn.Parameter(packed_scales, requires_grad=False),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        params = self._get_layer_params(layer)
        weight_scale = (
            params.weight_scale_inv
            if params.weight_scale_inv is not None
            else params.weight_scale
        )

        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        if getattr(layer, "_cpu_skip_gemm_dispatch", False):
            # Unpacked weight: fp8_scaled_mm_with_quant has no is_vnni option,
            # so fall back to the W8A16 op (BF16 activation, block-scaled FP8
            # weight) for this layer.
            out = torch.ops._C.fp8_scaled_mm_cpu(
                x_2d,
                params.weight,
                weight_scale,
                list(self.weight_group_shape),
                bias,
                x.dtype,
                False,  # is_vnni
            )
            return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out

        # act_scales=None + channelwise=True → dynamic per-token activation quant
        out = ops.fp8_scaled_mm_with_quant(
            x_2d,
            None,
            True,
            params.weight,
            weight_scale,
            bias,
            x.dtype,
        )
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "CPUFp8W8A8BlockScaledMMKernel overrides apply_weights directly."
        )


class CPUFP8W8A8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    """FP8 W8A8 GEMM with dynamic per-token activation quantization on CPU."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if not torch.cpu._is_amx_tile_supported():
            return False, "requires AMX tile support (Sapphire Rapids or newer)."
        if not ops.cpu_has_amx_fp8():
            return False, (
                "requires native AMX-FP8 hardware (Diamond Rapids); falls back "
                "to the Torch FP8 kernels otherwise."
            )
        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        if config.out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            return False, "Only bfloat16/float16/float32 output dtype supported."
        # Reject block-quantized weights — those go to CPUFp8BlockScaledMMKernel
        weight_gs = config.weight_quant_key.scale.group_shape
        if weight_gs.col > 0 and weight_gs.row > 0:
            return False, "Block-quantized weights not handled by FP8 W8A8 kernel."
        n = config.weight_shape[0]
        if n % 32 != 0:
            # float8_linear_prepack_cpu tiles N in chunks of 32 and cannot
            # handle a remainder tile smaller than that.
            return False, f"requires weight output dim (N={n}) to be a multiple of 32."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepack weights with float8_linear_prepack_cpu (VNNI + block layout)."""
        w_name, ws_name, xs_name, _ = self.layer_param_names
        weight = getattr(layer, w_name)
        weight_scale = getattr(layer, ws_name)

        # vLLM stores linear weight as [K, N], while the CPU prepack op expects [N, K].
        N = weight.shape[-1]

        # Ensure scale is 2D [N, G]
        ws = weight_scale
        if ws is None:
            raise RuntimeError("FP8 W8A8 kernel requires weight scale.")
        ws = ws.to(torch.float32)

        # Fused modules may carry per-shard scales (e.g. QKV/MLP shards).
        # Expand those to per-output-channel scales before prepack.
        if (
            len(getattr(layer, "logical_widths", [])) > 1
            and ws.dim() <= 1
            and ws.numel() == len(layer.logical_widths)
        ):
            ws = convert_to_channelwise(ws.reshape(-1), layer.logical_widths)

        if ws.dim() == 0:
            ws = ws.view(1, 1).expand(N, 1)
        elif ws.dim() == 1:
            if ws.numel() == 1:
                ws = ws.view(1, 1).expand(N, 1)
            elif ws.numel() == N:
                ws = ws.unsqueeze(1)  # [N] -> [N, 1]
            else:
                raise RuntimeError(
                    "FP8 W8A8 kernel got unsupported 1D weight scale shape: "
                    f"{tuple(ws.shape)} for N={N}."
                )

        # Align scale rows to output channels N.
        if ws.size(0) != N:
            if ws.size(0) == 1:
                ws = ws.expand(N, ws.size(1)).contiguous()
            else:
                raise RuntimeError(
                    "FP8 W8A8 kernel got mismatched weight scale rows: "
                    f"ws_rows={ws.size(0)}, expected N={N}."
                )

        w_2d = weight.t().contiguous()  # [N, K]
        packed_weight, packed_scales = torch.ops._C.float8_linear_prepack_cpu(w_2d, ws)

        replace_parameter(
            layer,
            w_name,
            torch.nn.Parameter(packed_weight, requires_grad=False),
        )
        replace_parameter(
            layer,
            ws_name,
            torch.nn.Parameter(packed_scales, requires_grad=False),
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        w_name, ws_name, xs_name, _ = self.layer_param_names
        weight = getattr(layer, w_name)
        weight_scale = getattr(layer, ws_name)
        # For static quantization, use pre-computed activation scale
        act_scales = getattr(layer, xs_name, None) if xs_name else None

        x_2d = x.reshape(-1, x.shape[-1]) if x.dim() > 2 else x
        # channelwise=True: per-token (per-row) quantization when act_scales is None
        # channelwise=False: per-tensor quantization when act_scales is provided
        channelwise = act_scales is None
        out = ops.fp8_scaled_mm_with_quant(
            x_2d,
            act_scales,
            channelwise,
            weight,
            weight_scale,
            bias,
            x.dtype,
        )
        return out.reshape(x.shape[:-1] + (out.size(-1),)) if x.dim() > 2 else out

    def apply_scaled_mm(self, A, B, out_dtype, As, Bs, bias=None, **kwargs):
        raise NotImplementedError(
            "CPUFP8W8A8ScaledMMLinearKernel uses apply_weights directly."
        )
