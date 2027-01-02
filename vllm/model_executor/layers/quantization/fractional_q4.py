# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA support for fractional uint4 (fractional_q4) checkpoints via Humming.

Checkpoints such as Meta's Muse-Glimmer-1.5-30B-INT4 store language-model
weights as little-endian packed uint4 codes (`weight_packed: uint8 [N, K/2]`)
together with FP16 per-group scales (`weight_scale: fp16 [N, K/G]`) and
additive FP16 fractional zero points (`weight_offset: fp16 [N, K/G]`):

    w = (q + weight_offset) * weight_scale,    q in {0, ..., 15}

Humming's W4A16 int4 kernels use the same little-endian nibble packing and
subtractive floating-point zero points (`(q - zero_point) * scale`), so
`zero_point = -weight_offset` maps the checkpoint layout directly onto Humming
without re-packing nibbles.
"""

from typing import Any

import torch

from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    prepare_humming_linear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.platforms import current_platform


def dequantize_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantization matching the fractional_q4 checkpoint spec."""
    q = (
        torch.stack((weight_packed & 0x0F, weight_packed >> 4), dim=-1)
        .unflatten(-2, (-1, group_size // 2))
        .flatten(-2)
    )
    out = (q.float() + weight_offset.float().unsqueeze(-1)) * (
        weight_scale.float().unsqueeze(-1)
    )
    return out.flatten(-2).to(dtype)


class FractionalQ4Config(QuantizationConfig):
    """Quantization config for fractional uint4 (W4A16) checkpoints on CUDA."""

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 256,
        weight_format: str = "packed",
        vision_encoder: str | None = None,
    ) -> None:
        super().__init__()
        if bits != 4:
            raise ValueError(
                f"fractional_q4 only supports 4-bit weights, got bits={bits}."
            )
        if group_size <= 0 or group_size % 8 != 0:
            raise ValueError(
                f"fractional_q4 requires a positive group_size divisible by 8, "
                f"got group_size={group_size}."
            )
        if weight_format != "packed":
            raise ValueError(
                f"fractional_q4 only supports format='packed', got {weight_format!r}."
            )
        self.bits = bits
        self.group_size = group_size
        self.weight_format = weight_format
        self.vision_encoder = vision_encoder

    def __repr__(self) -> str:
        return (
            f"FractionalQ4Config(bits={self.bits}, group_size={self.group_size}, "
            f"weight_format={self.weight_format!r})"
        )

    @classmethod
    def get_name(cls) -> str:
        return "fractional_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FractionalQ4Config":
        bits = cls.get_from_keys_or(config, ["bits"], default=4)
        group_size = cls.get_from_keys_or(config, ["group_size"], default=256)
        weight_format = cls.get_from_keys_or(config, ["format"], default="packed")
        vision_encoder = cls.get_from_keys_or(config, ["vision_encoder"], default=None)
        return cls(
            bits=bits,
            group_size=group_size,
            weight_format=weight_format,
            vision_encoder=vision_encoder,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if prefix.startswith("vision_encoder") or ".vision_tower." in prefix:
            # Under --language-model-only, _mark_tower_model builds the tower
            # inside no_init_weights() and discards it on exit.
            vllm_config = get_current_vllm_config_or_none()
            mm_disabled = False
            if vllm_config is not None and vllm_config.model_config is not None:
                mm_cfg = vllm_config.model_config.multimodal_config
                if mm_cfg is not None:
                    mm_disabled = all(
                        mm_cfg.get_limit_per_prompt(m) == 0
                        for m in ("image", "video")
                    )
            if not mm_disabled and self.vision_encoder is not None:
                raise NotImplementedError(
                    f"CUDA fractional_q4 does not yet support quantized vision "
                    f"encoder layer {prefix!r} ({self.vision_encoder}); pass "
                    "--language-model-only for text inference."
                )
            return UnquantizedLinearMethod() if isinstance(layer, LinearBase) else None
        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            if not current_platform.is_cuda():
                raise NotImplementedError(
                    "fractional_q4 is currently implemented for CUDA platforms only."
                )
            return FractionalQ4LinearMethod(self)
        return None


class FractionalQ4LinearMethod(LinearMethodBase):
    """Linear and embedding execution method for fractional_q4 weights."""

    def __init__(self, quant_config: FractionalQ4Config) -> None:
        self.quant_config = quant_config
        self.group_size = quant_config.group_size
        self.params_dtype: torch.dtype = torch.bfloat16
        self.humming_dtype: torch.dtype | None = None
        self.humming_forward: Any = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        del input_size, output_size
        if input_size_per_partition % self.group_size != 0:
            raise ValueError(
                f"input_size_per_partition ({input_size_per_partition}) must be "
                f"divisible by group_size ({self.group_size})."
            )
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")

        weight_packed = PackedvLLMParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // 2,
                dtype=torch.uint8,
            ),
            input_dim=1,
            output_dim=0,
            packed_dim=1,
            packed_factor=2,
            weight_loader=weight_loader,
        )
        weight_scale = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.group_size,
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        weight_offset = GroupQuantScaleParameter(
            data=torch.empty(
                output_size_per_partition,
                input_size_per_partition // self.group_size,
                dtype=torch.float16,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )
        layer.register_parameter("weight_packed", weight_packed)
        layer.register_parameter("weight_scale", weight_scale)
        layer.register_parameter("weight_offset", weight_offset)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Pure token embeddings are indexed directly in embedding() without GEMM.
        if isinstance(layer, VocabParallelEmbedding) and not isinstance(
            layer, ParallelLMHead
        ):
            return

        weight_packed = layer.weight_packed.data.contiguous()
        weight_scale = layer.weight_scale.data.contiguous()
        weight_offset = layer.weight_offset.data.contiguous()

        n, packed_k = weight_packed.shape
        k = packed_k * 2
        if packed_k % 4 != 0:
            raise ValueError(
                f"Packed K dimension ({packed_k}) must be a multiple of 4 bytes "
                f"for Humming int32 view."
            )

        # Humming's VLLM_HUMMING_USE_F16_ACCUM activates FP16 MMA accumulation
        # (2x throughput on Ada / SM89) when operands are float16.
        humming_dtype = (
            torch.float16
            if envs.VLLM_HUMMING_USE_F16_ACCUM
            else self.params_dtype
        )
        self.humming_dtype = humming_dtype

        holder = torch.nn.Module()
        holder.input_size_per_partition = k
        holder.output_partition_sizes = [n]
        holder.output_size_per_partition = n
        holder.params_dtype = humming_dtype
        holder.bias = None
        holder.has_bias = False

        # Humming subtracts the floating zero point, whereas fractional_q4 adds
        # weight_offset. Negating weight_offset makes the two formulas identical.
        holder.register_parameter(
            "weight",
            torch.nn.Parameter(weight_packed.view(torch.int32), requires_grad=False),
        )
        holder.register_parameter(
            "weight_scale",
            torch.nn.Parameter(weight_scale.to(humming_dtype), requires_grad=False),
        )
        holder.register_parameter(
            "zero_point",
            torch.nn.Parameter((-weight_offset).to(humming_dtype), requires_grad=False),
        )

        humming_config = {
            "quant_method": "humming",
            "dtype": "int4",
            "group_size": self.group_size,
            "has_zero_point": True,
            "is_fp_zero_point": True,
        }
        self.humming_forward = prepare_humming_linear(holder, humming_config)
        layer.humming_weights = holder

        # Release raw checkpoint buffers now that Humming owns transformed weights.
        del layer.weight_packed
        del layer.weight_scale
        del layer.weight_offset

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return dequantize_fractional_q4(
            layer.weight_packed[input_],
            layer.weight_scale[input_],
            layer.weight_offset[input_],
            group_size=self.group_size,
            dtype=self.params_dtype,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer
        assert self.humming_forward is not None and self.humming_dtype is not None
        x_in = x.contiguous()
        if x_in.dtype != self.humming_dtype:
            x_in = x_in.to(self.humming_dtype)
        y = self.humming_forward(x_in, skip_bias_add=True)
        if y.dtype != x.dtype:
            y = y.to(x.dtype)
        return y if bias is None else y + bias
