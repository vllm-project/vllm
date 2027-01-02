# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare and execute Humming linear layers."""

import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

import vllm.utils.humming as _hm
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
    expose_input_quant_key,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.humming.schema import (
    check_and_fallback_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    ScaleLayout,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kMxfp8Dynamic,
    kNvfp4Dynamic,
)
from vllm.model_executor.utils import (
    get_live_param,
    kernel_parameters,
    move_parameter,
    replace_parameter,
    retire_parameter,
    set_kernel_parameter,
)

if TYPE_CHECKING:
    from vllm.utils.humming import BaseInputSchema, BaseWeightSchema, LayerConfig

logger = init_logger(__name__)

# A param the conversion leaves unused keeps its loaded data, retired, when it is
# at most this fraction of the largest converted tensor (scalars, per-tensor and
# per-channel scales); a larger one backs a new tensor (its data is in them).
_KEEP_UNUSED_FRACTION = 1 / 256


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def replace_layer_parameters(
    layer: torch.nn.Module, tensors: dict[str, torch.Tensor], names: list[str]
) -> None:
    """Write `tensors` into `layer`, keeping existing parameter objects.

    A param in `names` that gets no new tensor stays registered: an alias of a
    replaced param follows it; one whose storage a new tensor is in, or a large
    one, is also registered under a new name (see `move_parameter`); any other
    keeps its data, retired."""
    params = layer._parameters
    replaced = {id(p) for name in tensors if (p := params.get(name)) is not None}
    leftovers = {
        name: p
        for name in names
        if name not in tensors
        and (p := params.get(name)) is not None
        and id(p) not in replaced
    }

    def adopt(src: str, dst: str) -> None:
        move_parameter(layer, src, dst)
        for name in [n for n, p in leftovers.items() if p is params[src]]:
            del leftovers[name]

    new = [name for name in tensors if name not in params]
    for name in new:
        ptr = tensors[name].untyped_storage().data_ptr()
        src = next(
            (n for n, p in leftovers.items() if p.untyped_storage().data_ptr() == ptr),
            None,
        )
        if ptr and src is not None:
            adopt(src, name)
    limit = _KEEP_UNUSED_FRACTION * max(map(_nbytes, tensors.values()), default=0)
    large = sorted(
        (n for n, p in leftovers.items() if _nbytes(p) > limit),
        key=lambda n: _nbytes(leftovers[n]),
        reverse=True,
    )
    free = sorted(
        (n for n in new if n not in params),
        key=lambda n: _nbytes(tensors[n]),
        reverse=True,
    )
    for src, dst in zip(large, free):
        if src in leftovers:
            adopt(src, dst)
    for name in leftovers:
        retire_parameter(layer, name)
    for name, tensor in tensors.items():
        set_kernel_parameter(layer, name, tensor)


def convert_linear_layer_to_humming_standard(
    layer: LinearBase, name_map: dict[str, str]
):
    """Rename/reshape a linear layer's quantized params (the canonical MPLinear
    layout: `weight_packed` int32 + `weight_scale`) into the parameter names
    and layout humming's weight schema expects (`weight` / `weight_scale`)."""
    for name, checkpoint_name in name_map.items():
        param = getattr(layer, checkpoint_name)
        tensor = param.data

        if name == "weight":
            # (input_dim, output_dim) after PWAL, if it transposed the weight.
            input_dim, output_dim = getattr(
                layer,
                "processed_weight_dims",
                (getattr(param, "input_dim", 1), getattr(param, "output_dim", 0)),
            )

            if input_dim == 0 and output_dim == 1:
                tensor = tensor.transpose(1, 0).contiguous()
            else:
                assert output_dim == 0 and input_dim == 1

            tensor = tensor.view(tensor.size(0), -1).view(torch.int32)
        elif name in ["weight_scale", "zero_point"]:
            if getattr(param, "output_dim", 0) == 1:
                tensor = tensor.transpose(0, 1).contiguous()
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(1)

            tensor = tensor.view(torch.int32) if name == "zero_point" else tensor

        if name != checkpoint_name:
            # One param under both names: the loader keeps its name.
            move_parameter(layer, checkpoint_name, name)
        replace_parameter(layer, name, tensor)


def _fused_e8m0_lossy_blocks(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    max_range: int,
    per_row: bool = False,
) -> int:
    """Count the blocks with a nonzero E2M1 value whose E8M0 code is more than
    `max_range` below the largest code of the tensor (of their row if
    `per_row`). `weight` packs two E2M1 values per byte along K."""
    codes = weight_scale.view(torch.uint8).to(torch.int16)
    top = codes.amax(dim=-1, keepdim=True) if per_row else codes.amax()
    outside = codes < top - max_range
    blocks = weight.view(torch.uint8).reshape(*codes.shape, -1)[outside]
    # Mask the sign bits: +0 and -0 decode exactly at any scale.
    return int(blocks.bitwise_and(0x77).any(dim=-1).sum())


def _avoid_lossy_fused_e8m0_scale(
    layer: LinearBase,
    tensors: dict[str, torch.Tensor],
    weight_schema: "BaseWeightSchema",
    input_schema: "BaseInputSchema",
    layout: dict[str, Any],
) -> "BaseInputSchema":
    """Use 16-bit activations if Humming's fused-E8M0 path would round or zero
    weights: it keeps only 11 (FP8) or 3 (INT8) binades of E8M0 scales below
    the largest one (`process_fused_e8m0_scale` in humming/transform.py).
    Passing `tensors` lets Humming promote to per-row ranges first when that
    suffices, so only layers with out-of-range blocks within a row fall back."""
    from vllm.utils.humming import (
        HummingInputSchema,
        WeightScale2Type,
        dtypes,
        prepare_layer_config,
    )

    if weight_schema.b_dtype != dtypes.float4e2m1:
        return input_schema
    config = prepare_layer_config(
        weight_schema=weight_schema,
        input_schema=input_schema,
        tensors=tensors.copy(),
        **layout,
    )
    max_range = {dtypes.float8e4m3: 11, dtypes.int8: 3}.get(config.a_dtype)
    if not config.use_fused_e8m0_scale or max_range is None:
        return input_schema
    per_row = config.weight_scale_2_type == WeightScale2Type.CHANNEL
    num_blocks = _fused_e8m0_lossy_blocks(
        tensors["weight"],
        tensors["weight_scale"],
        max_range,
        per_row=per_row,
    )
    if num_blocks == 0:
        return input_schema
    scope = "row" if per_row else "weight tensor"
    codes = tensors["weight_scale"].view(torch.uint8)
    logger.warning(
        "%s: %d MXFP4 weight blocks have an E8M0 scale more than %d binades "
        "below the largest scale of their %s (scales range from 2^%d to 2^%d), "
        "which Humming rounds or zeroes with %s activations. Using 16-bit "
        "activations for this layer.",
        getattr(layer, "prefix", "") or type(layer).__name__,
        num_blocks,
        max_range,
        scope,
        int(codes.min()) - 127,
        int(codes.max()) - 127,
        config.a_dtype,
    )
    return HummingInputSchema()


def prepare_humming_linear(
    layer: LinearBase,
    quant_config: dict,
    input_quant_config: dict | None = None,
    *,
    input_schema: "BaseInputSchema | None" = None,
    allow_input_schema_fallback: bool = True,
    hadamard_block_size: int | None = None,
) -> "HummingLinearForward":
    from vllm.utils.humming import (
        BaseInputSchema,
        BaseWeightSchema,
        HummingInputSchema,
        prepare_and_transform_humming_tensors,
    )

    weight_schema = BaseWeightSchema.from_config(quant_config)
    if input_schema is None:
        if input_quant_config is not None:
            input_schema = BaseInputSchema.from_config(input_quant_config)
        else:
            input_schema = HummingInputSchema()

    # ReplicatedLinear has no TP partitioning and so does not set
    # input_size_per_partition; for it that is just input_size. Use hasattr
    # rather than getattr's default arg, which is evaluated eagerly and would
    # raise on layers lacking input_size (e.g. ParallelLMHead).
    if hasattr(layer, "input_size_per_partition"):
        input_size_per_partition = layer.input_size_per_partition
    else:
        input_size_per_partition = layer.input_size
    shape_k_stacks = [input_size_per_partition]
    shape_n_stacks = layer.output_partition_sizes

    # Step 1: convert weight and input schemas to humming standard format
    source_tensors = kernel_parameters(layer)
    weight_schema, tensors = weight_schema.convert_humming(
        tensors=source_tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=layer.params_dtype,
    )
    input_schema, input_tensors = input_schema.convert_humming(
        tensors=source_tensors,
        shape_n_stacks=shape_n_stacks,
        shape_k_stacks=shape_k_stacks,
        param_dtype=layer.params_dtype,
    )

    if (
        weight_schema.has_zero_point
        and input_schema.a_dtype is not None
        and weight_schema.b_dtype.num_bits == input_schema.a_dtype.num_bits
    ):
        raise ValueError(
            "Humming does not support asymmetric (zero_point) weights "
            "when weight and activation bit widths are equal "
            f"(W{weight_schema.b_dtype.num_bits}"
            f"A{input_schema.a_dtype.num_bits}). "
            "Use symmetric weights or a different activation bit width."
        )

    if hadamard_block_size is not None:
        weight_schema = replace(weight_schema, hadamard_block_size=hadamard_block_size)
    tensors.update(input_tensors)
    layer.weight_schema = weight_schema
    input_schema = check_and_fallback_input_schema(
        weight_schema=weight_schema,
        input_schema=input_schema,
        param_dtype=layer.params_dtype,
        allow_fallback=allow_input_schema_fallback,
    )
    layout = {
        "shape_n": sum(layer.output_partition_sizes),
        "shape_k": input_size_per_partition,
        "pad_n_to_multiple": 256,
        "pad_k_to_multiple": 128,
        "has_bias": layer.has_bias,
        "torch_dtype": layer.params_dtype,
        "device": tensors["weight"].device,
    }
    input_schema = _avoid_lossy_fused_e8m0_scale(
        layer, tensors, weight_schema, input_schema, layout
    )
    for name in ("input_scale", "input_scale_2"):
        if name != input_schema.static_tensor_scale_name:
            tensors.pop(name, None)
            input_tensors.pop(name, None)

    # Step 2: transform weight (humming standard format) for forwarding.
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors,
        weight_schema=weight_schema,
        input_schema=input_schema,
        **layout,
    )
    tensors.update(input_tensors)
    if "bias" in tensors:
        zero_bias = torch.zeros_like(tensors["bias"])
        layer.register_buffer("zero_bias", zero_bias)
    replace_layer_parameters(layer, tensors, list(layer._parameters))

    return HummingLinearForward.from_layer(
        layer, config, weight_schema.hadamard_block_size
    )


@dataclass(frozen=True)
class HummingLinearForward:
    """The forward of one Humming linear layer, with its arguments resolved and
    its pre-quantized input contract published once `process_weights_after_loading`
    has settled the layer's parameters."""

    layer_config: "LayerConfig"
    compute_config: str
    locks: torch.Tensor
    tensors: dict[str, torch.Tensor | None]
    input_scale: torch.Tensor | None
    bias: torch.Tensor | None
    zero_bias: torch.Tensor | None
    hadamard_block_size: int
    quant_key: QuantKey | None
    scale_layout: ScaleLayout | None

    def input_quant_key(self) -> QuantKey | None:
        return self.quant_key

    def input_scale_layout(self) -> ScaleLayout | None:
        return self.scale_layout

    @classmethod
    def from_layer(
        cls,
        layer: torch.nn.Module,
        layer_config: "LayerConfig",
        hadamard_block_size: int,
    ) -> "HummingLinearForward":
        from vllm.utils.humming import InputQuantizationMode as Mode
        from vllm.utils.humming import dtypes as hd

        mode = layer_config.input_quant_mode
        tensors = {
            name: get_live_param(layer, name)
            for name in ("weight", "weight_scale", "zero_point", "weight_scale_2")
        }
        input_scale = (
            get_live_param(layer, "input_scale") if mode.should_quantize else None
        )
        tensors["input_scale_2"] = (
            get_live_param(layer, "input_scale_2") if mode.has_secondary_scale else None
        )
        # Pre-quantized inputs bypass Hadamard rotation.
        quant_key = scale_layout = None
        if hadamard_block_size <= 1:
            match (
                mode,
                layer_config.a_dtype,
                layer_config.input_scale_group_size,
                layer_config.as_dtype,
            ):
                case (Mode.StaticTensor, hd.float8e4m3, 0, hd.float32):
                    quant_key = kFp8StaticTensorSym
                case (Mode.DynamicToken, hd.float8e4m3, 0, hd.float32):
                    quant_key = kFp8DynamicTokenSym
                case (Mode.DynamicToken, hd.int8, 0, hd.float32):
                    quant_key = kInt8DynamicTokenSym
                case (
                    Mode.StaticTensorDynamicGroup,
                    hd.float4e2m1,
                    16,
                    hd.float8e4m3,
                ) if layer_config.use_block_scaled_mma:
                    quant_key, scale_layout = kNvfp4Dynamic, ScaleLayout.ROW_MAJOR
                case (
                    Mode.DynamicGroup,
                    hd.float8e4m3,
                    32,
                    hd.float8e8m0,
                ) if layer_config.use_block_scaled_mma:
                    quant_key, scale_layout = kMxfp8Dynamic, ScaleLayout.ROW_MAJOR
        if quant_key == kNvfp4Dynamic:
            scale2 = tensors["input_scale_2"]
            assert scale2 is not None
            set_kernel_parameter(
                layer, "input_global_scale_inv", scale2.reshape(()).reciprocal()
            )
        fwd = cls(
            layer_config=layer_config,
            compute_config=json.dumps(
                {
                    "use_batch_invariant": envs.VLLM_BATCH_INVARIANT,
                    "use_f16_accum": envs.VLLM_HUMMING_USE_F16_ACCUM,
                    "gemm_type": "dense",
                }
            ),
            locks=_hm.create_humming_locks(layer.weight.device),
            tensors=tensors,
            input_scale=input_scale,
            bias=get_live_param(layer, "bias"),
            zero_bias=get_live_param(layer, "zero_bias"),
            hadamard_block_size=hadamard_block_size,
            quant_key=quant_key,
            scale_layout=scale_layout,
        )
        expose_input_quant_key(layer, fwd)
        # Read by maybe_humming_act_quant to quantize this layer's input early.
        layer.humming_forward = fwd
        return fwd

    def __call__(
        self, x: torch.Tensor | QuantizedActivation, skip_bias_add: bool
    ) -> torch.Tensor:
        qa = as_quantized_activation(x, self.quant_key, self.scale_layout)
        if qa is None:
            assert isinstance(x, torch.Tensor)
            orig_shape = x.shape
            inputs = x.reshape(-1, x.size(-1))
            input_scale = self.input_scale
        else:
            orig_shape = qa.orig_shape
            qa = qa.flatten()
            inputs, input_scale = qa.data, qa.scale
            if qa.quant_key == kFp8StaticTensorSym:
                input_scale = input_scale.reshape(1)
            elif qa.quant_key in (kFp8DynamicTokenSym, kInt8DynamicTokenSym):
                input_scale = input_scale.reshape(inputs.size(0), 1)
            else:
                # Humming reads 1-byte group scales packed into int32 words.
                scale_bytes = input_scale.view(torch.uint8)
                if scale_bytes.size(1) % 4:
                    scale_bytes = torch.nn.functional.pad(
                        scale_bytes, (0, -scale_bytes.size(1) % 4)
                    )
                input_scale = scale_bytes.contiguous().view(torch.int32)
        output = _hm.humming_forward(
            self.layer_config,
            inputs=inputs,
            input_scale=input_scale,
            bias=self.zero_bias if skip_bias_add else self.bias,
            hadamard_block_size=self.hadamard_block_size,
            locks=self.locks,
            compute_config=self.compute_config,
            **self.tensors,
        )
        return output.view(*orig_shape[:-1], output.size(-1))
