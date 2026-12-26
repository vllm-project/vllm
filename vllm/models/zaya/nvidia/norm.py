# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused scaled-residual RMS norms (optionally quantizing the expert input)
and residual scaling."""

import importlib.util

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    _pack_bytes,
    _quantize_fp8_groups,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.utils.torch_utils import direct_register_custom_op

from .common import _LAUNCH_PDL, _PDL
from .megamoe import _megamoe_staged_inputs
from .trtllm_moe import pop_pending_moe_finalize

_HAS_CUTEDSL_NORM = (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and importlib.util.find_spec("cutlass") is not None
    and importlib.util.find_spec("cutlass.cute") is not None
)
_CUTEDSL_NORM_FUNCS = None


def _get_cutedsl_norm():
    global _CUTEDSL_NORM_FUNCS
    if _CUTEDSL_NORM_FUNCS is None:
        from .cutedsl_norm import (
            cutedsl_scaled_residual_rms_norm,
            supports_cutedsl_norm,
        )

        _CUTEDSL_NORM_FUNCS = (
            supports_cutedsl_norm,
            cutedsl_scaled_residual_rms_norm,
        )
    return _CUTEDSL_NORM_FUNCS


@triton.jit
def _scaled_residual_rms_norm_kernel(
    x_ptr,
    residual_ptr,
    x_bias_ptr,
    x_scale_ptr,
    residual_bias_ptr,
    residual_scale_ptr,
    weight_ptr,
    out_ptr,
    residual_out_ptr,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_PDL: tl.constexpr,
    STRIDE_X: tl.constexpr,
    inv_out_ptr=None,
    fold_cols_ptr=None,
    fold_inv_ptr=None,
    fold_bias_ptr=None,
    down_bias_ptr=None,
    router_ptr=None,
    STORE_INV: tl.constexpr = False,
    R: tl.constexpr = 0,
    STRIDE_COLS: tl.constexpr = 0,
    out_q_ptr=None,
    out_scale_ptr=None,
    GROUP: tl.constexpr = 0,
    UE8M0: tl.constexpr = False,
    FP8_MAX: tl.constexpr = 448.0,
    mx_ptr=None,
    mx_scale_ptr=None,
    MX_STRIDE: tl.constexpr = 0,
    MX_SCALE_STRIDE: tl.constexpr = 0,
    MX_SCALE_STRIDE_K: tl.constexpr = 0,
    STORE_OUT: tl.constexpr = True,
    perm_idx_ptr=None,
    moe_weight_ptr=None,
    FUSED_FINALIZE: tl.constexpr = False,
):
    """If GROUP, also quantizes `out` to FP8 per GROUP columns (N = BLOCK_N)
    exactly as `per_token_group_quant_fp8(out, GROUP)`. With `mx_ptr`, also
    writes `out` as MegaMoE's MXFP8 input (FP8 values, UE8M0 scales per 32
    columns packed four per int32 per 128 columns), exactly as
    `prepare_megamoe_inputs` stages it. Without `STORE_OUT`, `out` itself is
    not written."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x_bias = tl.load(x_bias_ptr + cols, mask=mask)
    x_scale = tl.load(x_scale_ptr + cols, mask=mask)
    residual_bias = tl.load(residual_bias_ptr + cols, mask=mask)
    residual_scale = tl.load(residual_scale_ptr + cols, mask=mask)
    weight = tl.load(weight_ptr + cols, mask=mask)
    if USE_PDL:
        # Let the next kernel launch now: it loads its static weights, then
        # waits (gdc_wait) for this whole grid before reading our outputs
        tl.extra.cuda.gdc_launch_dependents()
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    if FUSED_FINALIZE:
        perm_row = tl.load(perm_idx_ptr + row).to(tl.int64)
        valid_perm = perm_row >= 0
        moe_w = tl.load(moe_weight_ptr + row).to(tl.float32)
        src_row = tl.where(valid_perm, perm_row, 0)
        x = (
            tl.load(
                x_ptr + src_row * STRIDE_X + cols,
                mask=mask & valid_perm,
                other=0.0,
            ).to(tl.float32)
            * moe_w
        )
        x = x.to(out_ptr.dtype.element_ty).to(tl.float32)
    else:
        x = tl.load(x_ptr + row * STRIDE_X + cols, mask=mask, other=0.0).to(tl.float32)
    residual = tl.load(residual_ptr + row * N + cols, mask=mask, other=0.0)
    residual = (x + x_bias) * x_scale + (residual + residual_bias) * residual_scale
    tl.store(residual_out_ptr + row * N + cols, residual, mask=mask)
    # RMSNorm of the residual in the model dtype, like RMSNorm on its cast
    x = residual.to(weight.dtype).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + eps)
    out = (x * inv).to(weight.dtype).to(tl.float32) * weight.to(tl.float32)
    out = out.to(out_ptr.dtype.element_ty)
    if STORE_OUT:
        tl.store(out_ptr + row * N + cols, out, mask=mask)
    if STORE_INV:
        tl.store(inv_out_ptr + row, inv)
    if R > 0:
        # down_proj(out) from the folded GEMM columns (ZayaRouterFold): o_proj's
        # after its N columns of x, the QKV GEMM's in fold_cols, each a BF16
        # hi/lo pair of rows summed here in fp32
        r = tl.arange(0, R)
        o_cols = x_ptr + row * STRIDE_X + N + r
        t1 = tl.load(o_cols).to(tl.float32) + tl.load(o_cols + R).to(tl.float32)
        q_cols = fold_cols_ptr + row * STRIDE_COLS + r
        t2 = tl.load(q_cols).to(tl.float32) + tl.load(q_cols + R).to(tl.float32)
        hidden = t1 + t2 / tl.load(fold_inv_ptr + row) + tl.load(fold_bias_ptr + r)
        hidden = inv * hidden + tl.load(down_bias_ptr + r).to(tl.float32)
        tl.store(router_ptr + row * R + r, hidden.to(router_ptr.dtype.element_ty))  # ty: ignore[missing-union-attribute]
    if GROUP > 0:
        x = tl.reshape(out.to(tl.float32), [N // GROUP, GROUP])
        scale = tl.math.div_rn(tl.maximum(tl.max(tl.abs(x), 1), 1e-10), FP8_MAX)
        if UE8M0:  # 2 ** ceil(log2(scale))
            bits = tl.maximum(scale, 1e-10).to(tl.int32, bitcast=True)
            bits = ((bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)) << 23
            scale = bits.to(tl.float32, bitcast=True)
        x = x * tl.math.div_rn(1.0, scale)[:, None]
        x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        tl.store(
            out_q_ptr + row * N + tl.reshape(cols, [N // GROUP, GROUP]),
            x.to(out_q_ptr.dtype.element_ty),  # ty: ignore[missing-union-attribute]
        )
        groups = tl.arange(0, N // GROUP)
        tl.store(out_scale_ptr + row * (N // GROUP) + groups, scale)
    if mx_ptr is not None:
        # prepare_megamoe_inputs' own quantization, on [N / 128, 128] blocks
        # of the row as it reads them back from `out`
        values, _, exponents = _quantize_fp8_groups(
            tl.reshape(out.to(tl.float32), [N // 128, 128]), N // 128, 128, 32, True
        )
        tl.store(mx_ptr + row * MX_STRIDE + tl.reshape(cols, [N // 128, 128]), values)
        blocks = tl.arange(0, N // 128)
        tl.store(
            mx_scale_ptr + row * MX_SCALE_STRIDE + blocks * MX_SCALE_STRIDE_K,
            _pack_bytes(exponents, 4),
        )


def _scaled_residual_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    params: list[torch.Tensor],
    eps: float,
    quant: tuple[torch.Tensor, torch.Tensor] | None = None,
    staged=None,
    store_out: bool = True,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`params`: the scaling's biases and scales and the norm weight, in the
    kernel's order. `hidden_states` may have more columns than the residual
    (the folded o_proj's). `quant`: FP8 row and per-128-column scales that
    the kernel also writes (see `_fp8_outputs`). `staged`: the MegaMoE launch's
    `MegaMoEStagedInputs`, whose MXFP8 rows the kernel also writes. Without
    `store_out` the returned normed rows are left unset."""
    num_tokens, hidden_size = residual.shape
    out = residual.new_empty(num_tokens, hidden_size, dtype=hidden_states.dtype)
    residual_out = torch.empty_like(residual)
    group = 0 if quant is None else hidden_size // quant[1].shape[1]
    x_src = hidden_states
    if quant is None and staged is None and not kwargs.get("R", 0):
        pending = pop_pending_moe_finalize(hidden_states)
        if pending is not None:
            x_src, perm_idx, moe_w = pending
            kwargs.update(
                perm_idx_ptr=perm_idx,
                moe_weight_ptr=moe_w,
                FUSED_FINALIZE=True,
            )
    if staged is not None:
        x, x_sf = staged.x, staged.x_sf
        assert x.shape == residual.shape and x.stride(1) == 1
        assert x_sf.shape == (num_tokens, hidden_size // 128)
        kwargs.update(
            mx_ptr=x,
            mx_scale_ptr=x_sf,
            MX_STRIDE=x.stride(0),
            MX_SCALE_STRIDE=x_sf.stride(0),
            MX_SCALE_STRIDE_K=x_sf.stride(1),
        )
    if num_tokens:
        if _HAS_CUTEDSL_NORM:
            supports_cutedsl_norm, cutedsl_scaled_residual_rms_norm = (
                _get_cutedsl_norm()
            )
            inv_out = kwargs.get("inv_out_ptr") if kwargs.get("STORE_INV") else None
            router_dim = kwargs.get("R", 0)
            fold_cols = kwargs.get("fold_cols_ptr")
            fold_inv = kwargs.get("fold_inv_ptr")
            fold_bias = kwargs.get("fold_bias_ptr")
            down_bias = kwargs.get("down_bias_ptr")
            router_out = kwargs.get("router_ptr")
            fused_finalize = bool(kwargs.get("FUSED_FINALIZE"))
            perm_idx = kwargs.get("perm_idx_ptr") if fused_finalize else None
            moe_w = kwargs.get("moe_weight_ptr") if fused_finalize else None
            if supports_cutedsl_norm(
                x_src,
                residual,
                params,
                out,
                residual_out,
                quant=quant,
                staged=staged,
                router_dim=router_dim,
                fold_cols=fold_cols,
                fold_inv=fold_inv,
                fold_bias=fold_bias,
                down_bias=down_bias,
                router_out=router_out,
                perm_idx=perm_idx,
                moe_w=moe_w,
                inv_out=inv_out,
            ) and cutedsl_scaled_residual_rms_norm(
                x_src,
                residual,
                params,
                out,
                residual_out,
                eps,
                store_out=store_out,
                inv_out=inv_out,
                router_dim=router_dim,
                fold_cols=fold_cols,
                fold_inv=fold_inv,
                fold_bias=fold_bias,
                down_bias=down_bias,
                router_out=router_out,
                staged=staged,
                quant=quant,
                group_ue8m0=group > 0 and is_deep_gemm_e8m0_used(),
                fp8_max=get_fp8_min_max()[1] if group > 0 else 448.0,
                perm_idx=perm_idx,
                moe_w=moe_w,
            ):
                return out, residual_out
        _scaled_residual_rms_norm_kernel[(num_tokens,)](
            x_src,
            residual,
            *params,
            out,
            residual_out,
            eps,
            N=hidden_size,
            BLOCK_N=triton.next_power_of_2(hidden_size),
            USE_PDL=_PDL,
            STRIDE_X=x_src.stride(0),
            **kwargs,
            out_q_ptr=None if quant is None else quant[0],
            out_scale_ptr=None if quant is None else quant[1],
            GROUP=group,
            UE8M0=group > 0 and is_deep_gemm_e8m0_used(),
            FP8_MAX=get_fp8_min_max()[1],
            STORE_OUT=store_out,
            num_warps=16,
            **_LAUNCH_PDL,
        )
    return out, residual_out


def _zaya_scaled_residual_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    hidden_states_bias: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    residual_bias: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    params = [hidden_states_bias, hidden_states_scale, residual_bias, residual_scale]
    return _scaled_residual_rms_norm(hidden_states, residual, [*params, weight], eps)


def _zaya_scaled_residual_rms_norm_fp8(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    hidden_states_bias: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    residual_bias: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    max_rows: int = 0,
    megamoe_layer: str = "",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Also `out` quantized as `per_token_group_quant_fp8(out, 128)` does, if
    there are at most `max_rows` rows; else left unset. With
    `megamoe_layer`, also stages its launch's MXFP8 input when it takes one
    (`ZayaMegaMoE.staged_inputs`)."""
    params = [hidden_states_bias, hidden_states_scale, residual_bias, residual_scale]
    quant = _fp8_outputs(residual)
    out, residual_out = _scaled_residual_rms_norm(
        hidden_states,
        residual,
        [*params, weight],
        eps,
        quant if max_rows and _fp8_rows_fit(residual, max_rows) else None,
        _megamoe_staged_inputs(megamoe_layer, residual.shape[0]),
    )
    return out, residual_out, *quant


def _fp8_rows_fit(x: torch.Tensor, max_rows: int) -> bool:
    return x.shape[0] <= max_rows


def _fp8_outputs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows and fp32 scales per 128 columns, shaped like `x`."""
    num_tokens, hidden_size = x.shape
    return (
        x.new_empty(num_tokens, hidden_size, dtype=current_platform.fp8_dtype()),
        x.new_empty(num_tokens, hidden_size // 128, dtype=torch.float32),
    )


def _zaya_scaled_residual_rms_norm_fp8_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    *args,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    out, residual_out = torch.empty_like(hidden_states), torch.empty_like(residual)
    return out, residual_out, *_fp8_outputs(residual)


def _zaya_scaled_residual_rms_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    *args,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(residual)


direct_register_custom_op(
    op_name="zaya_scaled_residual_rms_norm",
    op_func=_zaya_scaled_residual_rms_norm,
    fake_impl=_zaya_scaled_residual_rms_norm_fake,
)
direct_register_custom_op(
    op_name="zaya_scaled_residual_rms_norm_fp8",
    op_func=_zaya_scaled_residual_rms_norm_fp8,
    fake_impl=_zaya_scaled_residual_rms_norm_fp8_fake,
)


class ZayaResidualScaling(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_states_scale = nn.Parameter(torch.ones(hidden_size))
        self.hidden_states_bias = nn.Parameter(torch.zeros(hidden_size))
        self.residual_scale = nn.Parameter(torch.ones(hidden_size))
        self.residual_bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm: RMSNorm,
        fp8_rows: int = 0,
        megamoe_layer: str = "",
    ) -> tuple[torch.Tensor, ...]:
        """The new fp32 residual `(hidden_states + b) * s + (residual + b') * s'`
        and its RMS norm in the model dtype, in one kernel; if `fp8_rows`, also
        the norm quantized to FP8 and its scales per 128 columns (for batches
        of at most `fp8_rows` rows). `megamoe_layer`: see
        `zaya_scaled_residual_rms_norm_fp8`."""
        args = (
            hidden_states,
            residual,
            self.hidden_states_bias,
            self.hidden_states_scale,
            self.residual_bias,
            self.residual_scale,
            norm.weight,
            norm.variance_epsilon,
        )
        if fp8_rows or megamoe_layer:
            return torch.ops.vllm.zaya_scaled_residual_rms_norm_fp8(
                *args, fp8_rows, megamoe_layer
            )
        return torch.ops.vllm.zaya_scaled_residual_rms_norm(*args)

    def params(self, norm: RMSNorm) -> list[torch.Tensor]:
        """The residual-norm kernel's parameters, with `norm`'s weight."""
        scales = [self.hidden_states_bias, self.hidden_states_scale]
        return [*scales, self.residual_bias, self.residual_scale, norm.weight]


def gfx950_decode_fusions(quant_config) -> bool:
    """Whether the gfx950 (MI350X / MI355X) decode fusions apply: the router
    fold (`ZayaRouterFold`) or, in layers without it, the input norm folded
    into the CCA projection (`ZayaNormProj`), and AR keys and values stored by
    the CCA kernel (`ZayaAttention`). Unquantized layers;
    `additional_config={"zaya_gfx950_fusions": False}` turns them off."""
    if not current_platform.is_rocm():
        return False
    from vllm.config import get_current_vllm_config
    from vllm.platforms.rocm import on_gfx950

    extra = get_current_vllm_config().additional_config
    return (
        on_gfx950()
        and quant_config is None
        and not (isinstance(extra, dict) and extra.get("zaya_gfx950_fusions") is False)
    )


class ZayaNormProj(nn.Module):
    """On gfx950 (MI350X / MI355X): a residual scaling + RMSNorm and the linear
    layer that consumes the normed rows, as one op: the input norm with the
    CCA input projection, or the post-attention norm with the router's
    down_proj (`store_normed`: the normed rows also go on, to the experts).
    Steps of up to `amd/norm_gemv.MAX_ROWS` rows run as one HIP launch
    (`amd/norm_gemv.py`); larger ones run the norm kernel and the layer.
    Built where `gfx950_decode_fusions` holds."""

    def __init__(
        self,
        norm: RMSNorm,
        linear: nn.Module,
        prefix: str,
        store_normed: bool = False,
    ):
        super().__init__()
        from vllm.config import get_current_vllm_config
        from vllm.models.zaya.amd import norm_gemv

        # Build the HIP library now: its first step may be inside CUDA graph
        # capture (the piecewise graphs of 1 to 4 tokens)
        norm_gemv._library()
        # A tuple keeps the layers out of this module's children
        self._layers = (norm, linear)
        self.store_normed = store_normed
        self.layer_name = prefix
        static = get_current_vllm_config().compilation_config.static_forward_context
        if self.layer_name in static:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static[self.layer_name] = self

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: "ZayaResidualScaling",
    ) -> tuple[torch.Tensor, ...]:
        """The linear layer's output on the normed new residual and the new
        fp32 residual; with `store_normed`, then the normed rows."""
        norm, linear = self._layers
        out, residual, normed = torch.ops.vllm.zaya_norm_proj(
            hidden_states,
            residual,
            *residual_scale.params(norm),
            norm.variance_epsilon,
            linear.weight.shape[0],
            self.store_normed,
            self.layer_name,
        )
        return (out, residual, normed) if self.store_normed else (out, residual)

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        params: list[torch.Tensor],
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.models.zaya.amd import norm_gemv

        linear = self._layers[1]
        if 0 < hidden_states.shape[0] <= norm_gemv.MAX_ROWS and norm_gemv.supports(
            params, linear.weight
        ):
            out, residual, *normed = norm_gemv.norm_gemv(
                hidden_states,
                residual,
                params,
                eps,
                linear.weight,
                getattr(linear, "bias", None),
                self.store_normed,
            )
        else:
            normed = [None]
            normed[0], residual = _scaled_residual_rms_norm(
                hidden_states, residual, params, eps
            )
            out = linear(normed[0])
        if not self.store_normed:
            return out, residual, hidden_states.new_empty(0)
        return out, residual, normed[0]


def _zaya_norm_proj(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    hidden_states_bias: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    residual_bias: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_size: int,
    store_normed: bool,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    params = [hidden_states_bias, hidden_states_scale, residual_bias, residual_scale]
    return layer.dispatch(hidden_states, residual, [*params, weight], eps)


def _zaya_norm_proj_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    hidden_states_bias: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    residual_bias: torch.Tensor,
    residual_scale: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_size: int,
    store_normed: bool,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        hidden_states.new_empty(hidden_states.shape[0], out_size),
        torch.empty_like(residual),
        torch.empty_like(hidden_states) if store_normed else hidden_states.new_empty(0),
    )


direct_register_custom_op(
    op_name="zaya_norm_proj",
    op_func=_zaya_norm_proj,
    fake_impl=_zaya_norm_proj_fake,
)
