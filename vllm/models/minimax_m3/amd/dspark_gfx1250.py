# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250: the MiniMax-M3.1 DSpark draft layers on the target's fused paths.

Decided when the layers are built, from the platform and the linears' kernels;
elsewhere the stock DFlash layer runs.

- MLP: the target's fp32 SwiGLU-OAI, with down_proj's MXFP8 input quant as
  its epilogue where down_proj reads MXFP8 (one launch), instead of the seven
  bf16 launches `SiluAndMulWithClamp` takes on ROCm for alpha != 1. fp32
  intermediates, so closer to fp32 than the stock bf16 chain, not identical.
- Residual boundaries: o_proj and down_proj stay TP-partial and the next Gemma
  norm all-reduces them, writing the next linear's MXFP8 input (the target's
  dense-layer order). Same all-reduce, norm and quant as the stock order.
"""

import torch
from torch import nn

from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    allreduce_gemma_rms_norm_mxfp8,
    fused_allreduce_gemma_rms_norm,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.minimax_m3.amd.model import (
    _SWIGLU_QUANT_BLOCK_M,
    _can_fuse_input_norm_mxfp8,
    _linear_quantizes_in_gemm,
)
from vllm.models.minimax_m3.amd.ops.swiglu_oai import (
    swiglu_oai_quantize_mxfp8,
    swiglu_oai_split,
)
from vllm.platforms import current_platform


def supported() -> bool:
    """Whether the draft layers take the fused paths on this platform."""
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    return on_gfx1250()


def setup_mlp(mlp: nn.Module) -> None:
    """Set the draft MLP's activation route (`mlp_forward`)."""
    mlp.fused_swiglu = supported()
    mlp.fuse_act_quant_mxfp8 = mlp.fused_swiglu and _can_fuse_input_norm_mxfp8(
        mlp.down_proj
    )


def mlp_forward(mlp: nn.Module, x: torch.Tensor | QuantizedActivation) -> torch.Tensor:
    """gate_up -> fp32 SwiGLU-OAI (+ MXFP8 quant, one launch) -> down_proj."""
    act = mlp.act_fn
    gate_up, _ = mlp.gate_up_proj(x)
    num_tokens = gate_up.shape[0]
    h: torch.Tensor | QuantizedActivation
    if mlp.fuse_act_quant_mxfp8 and not _linear_quantizes_in_gemm(
        mlp.down_proj, num_tokens
    ):
        act_q, act_scale = swiglu_oai_quantize_mxfp8(
            gate_up,
            alpha=act.alpha,
            beta=act.beta,
            limit=act.swiglu_limit,
            block_m=_SWIGLU_QUANT_BLOCK_M,
        )
        h = QuantizedActivation(
            act_q,
            act_scale,
            gate_up.dtype,
            torch.Size((num_tokens, act_q.shape[1])),
            kMxfp8Dynamic,
        )
    else:
        h = swiglu_oai_split(
            gate_up, alpha=act.alpha, beta=act.beta, limit=act.swiglu_limit
        )
    out, _ = mlp.down_proj(h)
    return out


def setup_layer(layer: nn.Module) -> None:
    """Leave o_proj / down_proj TP-partial and decide which boundaries hand the
    next linear an MXFP8 activation (`layer_forward`)."""
    layer.fused_norm = supported()
    if not layer.fused_norm:
        return
    layer.self_attn.o_proj.reduce_results = False
    layer.mlp.down_proj.reduce_results = False
    layer.input_norm_mxfp8 = _can_fuse_input_norm_mxfp8(layer.self_attn.qkv_proj)
    layer.post_norm_mxfp8 = _can_fuse_input_norm_mxfp8(layer.mlp.gate_up_proj)


def boundary(
    partial: torch.Tensor, residual: torch.Tensor, norm: nn.Module, mxfp8: bool
) -> tuple[torch.Tensor | QuantizedActivation, torch.Tensor]:
    """all-reduce(`partial`) + `residual` -> Gemma `norm`. Returns the normed
    rows (a `QuantizedActivation` when `mxfp8` and a quantizing route takes the
    call) and the new residual."""
    if mxfp8:
        fused = allreduce_gemma_rms_norm_mxfp8(partial, residual, norm)
        if fused is not None:
            x_q, x_scale, _, residual = fused
            qa = QuantizedActivation(
                x_q, x_scale, partial.dtype, x_q.shape, kMxfp8Dynamic
            )
            return qa, residual
    return fused_allreduce_gemma_rms_norm(partial, residual, norm)


def layer_forward(
    layer: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The draft decoder layer with TP-partial o_proj / down_proj outputs.

    `hidden_states` is the embedding rows (layer 0, `residual` None) or the
    previous layer's partial down_proj output. Returns this layer's partial
    down_proj output and the residual stream.
    """
    if residual is None:
        residual = hidden_states
        attn_in = layer.input_layernorm(hidden_states)
    else:
        attn_in, residual = boundary(
            hidden_states, residual, layer.input_layernorm, layer.input_norm_mxfp8
        )
    attn_out = layer.self_attn(positions=positions, hidden_states=attn_in)
    mlp_in, residual = boundary(
        attn_out, residual, layer.post_attention_layernorm, layer.post_norm_mxfp8
    )
    return layer.mlp(mlp_in), residual


def final_norm(
    norm: nn.Module, partial: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """The draft's final norm on the last layer's partial down_proj output."""
    x, _ = boundary(partial, residual, norm, mxfp8=False)
    assert isinstance(x, torch.Tensor)
    return x
