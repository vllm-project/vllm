# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Router fold: the router's down_proj folded into the attention GEMMs."""

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.utils import (
    _FLASHINFER_BF16_BACKENDS,
    cuda_flashinfer_bf16_gemm_impl,
    rocm_unquantized_gemm_impl,
)
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .common import _PDL
from .megamoe import _megamoe_staged_inputs
from .norm import (
    ZayaResidualScaling,
    _fp8_outputs,
    _fp8_rows_fit,
    _scaled_residual_rms_norm,
)

if TYPE_CHECKING:
    from .model import ZayaDecoderLayer

# With the router fold (`ZayaRouterFold`), batches of up to this many rows take
# the router's down_proj from the folded GEMM columns; larger ones compute only
# the GEMMs' own columns and run down_proj as before, where its wider GEMMs
# cost more than the deleted one saves.
_ROUTER_FOLD_MAX_ROWS = 3072


def _zaya_router_fold_input_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`zaya_scaled_residual_rms_norm` that also returns each row's fp32
    `rsqrt(mean(x^2) + eps)`, which the folded QKV columns are divided by."""
    inv = residual.new_empty(residual.shape[0], dtype=torch.float32)
    out, residual_out = _scaled_residual_rms_norm(
        hidden_states, residual, params, eps, inv_out_ptr=inv, STORE_INV=True
    )
    return out, residual_out, inv


def _zaya_router_fold_input_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inv = residual.new_empty(residual.shape[0], dtype=torch.float32)
    return torch.empty_like(hidden_states), torch.empty_like(residual), inv


direct_register_custom_op(
    op_name="zaya_router_fold_input_norm",
    op_func=_zaya_router_fold_input_norm,
    fake_impl=_zaya_router_fold_input_norm_fake,
)


def _zaya_router_fold_post_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
    fold_cols: torch.Tensor,
    fold_inv: torch.Tensor,
    fold_bias: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor,
    fp8_rows: int = 0,
    megamoe_layer: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`zaya_scaled_residual_rms_norm` of the folded o_proj's output and the
    router's down_proj of the normed rows, from the folded columns (see
    `ZayaRouterFold`) or, above `_ROUTER_FOLD_MAX_ROWS` rows, by down_proj;
    with `fp8_rows`, the normed rows in FP8 as `zaya_scaled_residual_rms_norm_fp8`
    (else two empty tensors). With `megamoe_layer`, also stages its launch's
    MXFP8 input when it takes one; the normed rows are then only returned
    when down_proj reads them (MegaMoE does not)."""
    quant = _fold_fp8_outputs(residual, fp8_rows)
    kernel_quant = quant if fp8_rows and _fp8_rows_fit(residual, fp8_rows) else None
    staged = _megamoe_staged_inputs(megamoe_layer, residual.shape[0])
    if residual.shape[0] > _ROUTER_FOLD_MAX_ROWS:
        out, residual_out = _scaled_residual_rms_norm(
            hidden_states, residual, params, eps, kernel_quant, staged
        )
        return out, residual_out, F.linear(out, down_weight, down_bias), *quant
    router_hidden = hidden_states.new_empty(residual.shape[0], fold_bias.shape[0])
    out, residual_out = _scaled_residual_rms_norm(
        hidden_states,
        residual,
        params,
        eps,
        kernel_quant,
        staged,
        store_out=staged is None,
        fold_cols_ptr=fold_cols,
        fold_inv_ptr=fold_inv,
        fold_bias_ptr=fold_bias,
        down_bias_ptr=down_bias,
        router_ptr=router_hidden,
        R=fold_bias.shape[0],
        STRIDE_COLS=fold_cols.stride(0),
    )
    return out, residual_out, router_hidden, *quant


def _fold_fp8_outputs(
    residual: torch.Tensor, fp8_rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if fp8_rows:
        return _fp8_outputs(residual)
    return _fp8_outputs(residual[:0])


def _zaya_router_fold_post_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
    fold_cols: torch.Tensor,
    fold_inv: torch.Tensor,
    fold_bias: torch.Tensor,
    down_weight: torch.Tensor,
    down_bias: torch.Tensor,
    fp8_rows: int = 0,
    megamoe_layer: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out = residual.new_empty(residual.shape, dtype=hidden_states.dtype)
    router_hidden = out.new_empty(residual.shape[0], fold_bias.shape[0])
    quant = _fold_fp8_outputs(residual, fp8_rows)
    return out, torch.empty_like(residual), router_hidden, *quant


direct_register_custom_op(
    op_name="zaya_router_fold_post_norm",
    op_func=_zaya_router_fold_post_norm,
    fake_impl=_zaya_router_fold_post_norm_fake,
)


def _zaya_router_fold_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    linear_backend: str = "auto",
) -> torch.Tensor:
    """`F.linear(x, weight, bias)` for a weight with folded router rows after
    its first `rows` (`ZayaRouterFold`). Above `_ROUTER_FOLD_MAX_ROWS` rows of
    `x` only the first `rows` output columns are computed (the post-norm then
    runs down_proj and reads none of the others)."""
    if x.shape[0] <= _ROUTER_FOLD_MAX_ROWS:
        if linear_backend in _FLASHINFER_BF16_BACKENDS:
            return cuda_flashinfer_bf16_gemm_impl(x, weight, bias, _PDL, linear_backend)
        if current_platform.is_rocm():
            return rocm_unquantized_gemm_impl(x, weight, bias)
        return F.linear(x, weight, bias)
    out = x.new_empty(x.shape[0], weight.shape[0])
    if bias is None:
        torch.mm(x, weight[:rows].t(), out=out[:, :rows])
    else:
        torch.addmm(bias[:rows], x, weight[:rows].t(), out=out[:, :rows])
    return out


def _zaya_router_fold_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    rows: int,
    linear_backend: str = "auto",
) -> torch.Tensor:
    return x.new_empty(x.shape[0], weight.shape[0])


direct_register_custom_op(
    op_name="zaya_router_fold_linear",
    op_func=_zaya_router_fold_linear,
    fake_impl=_zaya_router_fold_linear_fake,
)


class ZayaRouterFold(nn.Module):
    """The router's down_proj (hidden -> R) computed by extra output columns of
    the layer's QKV and o_proj GEMMs and finished in the post-attention norm,
    which deletes the down_proj GEMM and its split-K reduction.

    With `s_x, b_x, s_r, b_r` the post-attention scaling, `w` its norm weight,
    `inv` that norm's per-row `rsqrt(mean(r^2) + eps)` and `D = down.weight`:
    `down(norm(r)) = inv * D diag(w) r + down.bias` for the new residual
    `r = (o_proj(a) + b_x) * s_x + (res + b_r) * s_r`. The QKV input is the
    input norm of `res` (weight `w'`, per-row `inv'`), so
    `res = qkv_input / (inv' * w')`, and with `D' = D diag(w)`:
    `down(norm(r)) = inv * (D1 a + D2 qkv_input / inv' + c) + down.bias`,
    `D1 = D' diag(s_x) o_proj.weight`, `D2 = D' diag(s_r / w')`,
    `c = D' (b_x * s_x + b_r * s_r + s_x * o_proj.bias)`.

    D1 and D2 are formed in FP64 and each is stored as two BF16 rows (hi and
    the residual lo), so the folded weights add no rounding of their own; `c`
    is formed in fp32 as the norm kernel forms the residual. The weights are
    derived buffers (not in the state dict): the loaded parameters stay as
    they are and `refresh()` recomputes the buffers in place after every load,
    so captured graphs keep valid addresses. Rounding differs from down_proj on
    the normed rows (no BF16 rounding of the normed row, two GEMM outputs);
    against an FP64 router both flip about as many routes (22-23 per 10^4).
    """

    def __init__(self, layer: "ZayaDecoderLayer"):
        super().__init__()
        attn, down = layer.self_attn, layer.mlp.gate.down_proj
        rows = 2 * down.weight.shape[0]
        # Held outside the module tree: they belong to the decoder layer
        self._layer = (layer,)

        def wide(linear: nn.Module) -> tuple[torch.Tensor, torch.Tensor | None]:
            n, k = linear.weight.shape
            weight = linear.weight.new_empty(n + rows, k)
            if linear.bias is None:
                return weight, None
            return weight, linear.bias.new_zeros(n + rows)

        for name, linear in (("qkv", attn.qkv_proj.proj), ("o", attn.o_proj)):
            weight, bias = wide(linear)
            self.register_buffer(f"{name}_weight", weight, persistent=False)
            self.register_buffer(f"{name}_bias", bias, persistent=False)
        self.register_buffer(
            "bias",
            down.weight.new_empty(rows // 2, dtype=torch.float32),
            persistent=False,
        )
        self.qkv_rows = attn.qkv_proj.proj.weight.shape[0]
        self.o_rows = attn.o_proj.weight.shape[0]
        config = get_current_vllm_config_or_none()
        # A `linear_backend_targets` pattern on the folded projections wins.
        backend = getattr(attn.qkv_proj.proj, "linear_backend_override", None) or (
            config.kernel_config.linear_backend if config is not None else "auto"
        )
        spec = _FLASHINFER_BF16_BACKENDS.get(backend)
        self.linear_backend = (
            backend if spec is not None and spec.is_supported() else "auto"
        )

    @staticmethod
    def supported(layer: "ZayaDecoderLayer", layer_idx: int) -> bool:
        """Unquantized QKV, o_proj and down_proj GEMMs (down_proj with its
        bias), the scaled input norm (not in the first layer) and no
        sequence-parallel MoE."""
        attn = layer.self_attn
        linears = (attn.qkv_proj.proj, attn.o_proj, layer.mlp.gate.down_proj)
        return (
            layer_idx > 0
            and not layer.mlp.is_sequence_parallel
            and layer.mlp.gate.down_proj.bias is not None
            and all(
                isinstance(m.quant_method, UnquantizedLinearMethod) for m in linears
            )
            # One GEMM runs both: their `linear_backend_targets` must agree.
            and getattr(attn.qkv_proj.proj, "linear_backend_override", None)
            == getattr(attn.o_proj, "linear_backend_override", None)
        )

    @torch.no_grad()
    def refresh(self) -> None:
        """(Re)derive the folded weights from the layer's current parameters."""
        layer = self._layer[0]
        attn, down = layer.self_attn, layer.mlp.gate.down_proj
        post = layer.post_attention_residual_scale
        w_in = layer.input_layernorm.weight
        if not bool((w_in != 0).all()):
            raise ValueError("the router fold needs an input norm weight without zeros")
        f64, f32 = torch.float64, torch.float32
        d = down.weight.to(f64) * layer.post_attention_layernorm.weight.to(f64)
        s_x, s_r = post.hidden_states_scale, post.residual_scale
        bias = post.hidden_states_bias.to(f32) * s_x.to(f32)
        bias += post.residual_bias.to(f32) * s_r.to(f32)
        if attn.o_proj.bias is not None:
            bias += attn.o_proj.bias.to(f32) * s_x.to(f32)
        self.bias.copy_(d @ bias.to(f64))
        d1 = (d * s_x.to(f64)) @ attn.o_proj.weight.to(f64)
        d2 = d * (s_r.to(f64) / w_in.to(f64))
        folds = (("o", attn.o_proj, d1), ("qkv", attn.qkv_proj.proj, d2))
        for name, linear, fold in folds:
            weight = getattr(self, f"{name}_weight")
            n, r = linear.weight.shape[0], fold.shape[0]
            weight[:n].copy_(linear.weight)
            weight[n : n + r].copy_(fold)
            weight[n + r :].copy_(fold - weight[n : n + r].to(f64))
            if linear.bias is not None:
                getattr(self, f"{name}_bias")[:n].copy_(linear.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: ZayaResidualScaling,
        positions: torch.Tensor,
        router_states: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`ZayaDecoderLayer.forward` with the folded router."""
        layer = self._layer[0]
        attn, gate = layer.self_attn, layer.mlp.gate
        norm = layer.input_layernorm
        normed, residual, inv = torch.ops.vllm.zaya_router_fold_input_norm(
            hidden_states,
            residual,
            residual_scale.params(norm),
            norm.variance_epsilon,
        )
        proj = torch.ops.vllm.zaya_router_fold_linear(
            normed,
            self.qkv_weight,
            self.qkv_bias,
            self.qkv_rows,
            self.linear_backend,
        )
        proj, fold_cols = proj.split(
            [self.qkv_rows, proj.shape[1] - self.qkv_rows], dim=-1
        )
        hidden_states = torch.ops.vllm.zaya_router_fold_linear(
            attn.attend(proj, positions),
            self.o_weight,
            self.o_bias,
            self.o_rows,
            self.linear_backend,
        )
        norm = layer.post_attention_layernorm
        fp8_rows = layer.mlp.quantized_input_rows
        normed, residual, router_hidden, *quantized = (
            torch.ops.vllm.zaya_router_fold_post_norm(
                hidden_states,
                residual,
                layer.post_attention_residual_scale.params(norm),
                norm.variance_epsilon,
                fold_cols,
                inv,
                self.bias,
                gate.down_proj.weight,
                gate.down_proj.bias,
                fp8_rows,
                layer.mlp.megamoe_layer,
            )
        )
        hidden_states, router_states = layer.mlp(
            normed, router_states, router_hidden, quantized if fp8_rows else None
        )
        return hidden_states, residual, router_states
