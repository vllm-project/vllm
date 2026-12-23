# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse an activation module into the input quantization of a Humming linear."""

from typing import Any

import torch

import vllm.utils.humming as _hm
from vllm.model_executor.layers.activation import (
    GELU,
    GeluAndMul,
    GELUTanh,
    ReLUSquaredActivation,
    SiluAndMul,
    SiluAndMulWithClamp,
    SituAndMul,
    SwigluStepAndMul,
)
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
    get_input_scale_layout,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.humming.activation import (
    get_humming_activation,
)

_ACTIVATIONS: dict[type, MoEActivation] = {
    SiluAndMul: MoEActivation.SILU,
    SwigluStepAndMul: MoEActivation.SWIGLUSTEP,
    torch.nn.SiLU: MoEActivation.SILU_NO_MUL,
    GELU: MoEActivation.GELU_NO_MUL,
    GELUTanh: MoEActivation.GELU_TANH_NO_MUL,
    ReLUSquaredActivation: MoEActivation.RELU2_NO_MUL,
}


def _resolve_activation(
    act_fn: torch.nn.Module,
) -> tuple[MoEActivation, ApplyMoEActivationConfig] | None:
    """The entry for `act_fn` in the expression table shared with Humming MoE.

    Matches exact types, since a subclass may override the math.
    """
    act_type: Any = type(act_fn)
    act: Any = act_fn
    if act_type is SiluAndMulWithClamp:
        return MoEActivation.SWIGLUOAI_UNINTERLEAVE, ApplyMoEActivationConfig(
            clamp_limit=act.swiglu_limit, alpha=act.alpha, beta=act.beta
        )
    if act_type is SituAndMul:
        return MoEActivation.SITU, ApplyMoEActivationConfig(
            activation_situ_beta=act.beta, activation_situ_linear_beta=act.linear_beta
        )
    if act_type is SwigluStepAndMul and act.limit != 7.0:
        return None  # The shared expression has the limit built in.
    if act_type in (GeluAndMul, torch.nn.GELU):
        tanh = act.approximate == "tanh"
        activation = MoEActivation.GELU_TANH if tanh else MoEActivation.GELU
        if act_type is torch.nn.GELU:
            activation = activation.without_mul()
        return activation, ApplyMoEActivationConfig()
    if act_type not in _ACTIVATIONS:
        return None
    return _ACTIVATIONS[act_type], ApplyMoEActivationConfig()


def maybe_humming_act_quant(
    act_fn: torch.nn.Module, x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation | None:
    """Run `act_fn` and the input quantization of a Humming `linear` as one kernel.

    Covers every quantization the linear accepts pre-quantized. Returns None if
    `linear` does not take such an input from Humming, or Humming has no
    expression for `act_fn`.
    """
    layout = get_input_scale_layout(linear)
    key = get_input_quant_key(linear, layout)
    humming = getattr(linear, "humming_forward", None)
    if key is None or humming is None:
        return None
    resolved = _resolve_activation(act_fn)
    if resolved is None:
        return None

    activation, activation_config = resolved
    lead, width = x.shape[:-1], x.shape[-1]
    has_scale2 = humming.layer_config.input_quant_mode.has_secondary_scale
    data, group_scale, token_scale = _hm.may_process_input(
        humming.layer_config,
        inputs=x.reshape(-1, width),
        token_scales=(
            humming.tensors["input_scale_2"] if has_scale2 else humming.input_scale
        ),
        **get_humming_activation(activation, activation_config),
    )
    # 1-byte group scales come packed four to an int32 word, as the linear reads
    # them; a partial last word is zero-padded.
    scale = token_scale if group_scale is None else group_scale.view(torch.uint8)
    if not key.scale.static:
        scale = scale.view(*lead, scale.shape[-1])
    return QuantizedActivation(
        data=data.view(*lead, data.shape[-1]),
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=torch.Size((*lead, width // 2 if activation.is_gated else width)),
        quant_key=key,
        scale_layout=layout,
    )
