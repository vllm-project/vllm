# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer batch-invariant MoE experts on Blackwell / Rubin (SM100/103/107).

Drives FlashInfer's unified `MoELayer` batch-invariant backends (`BF16`,
`FP8PerTensor`, `DeepSeekFp8`, `MXFP8`, `NVFP4`, and `MXFP4` W4A4 / W4A8;
FlashInfer `>= 0.7.8`) on vLLM's top-k ids and weights with fixed slot-order
fp32 reduction. Opt-in via `--moe-backend flashinfer_batch_invariant` under
`VLLM_BATCH_INVARIANT=1`.
"""

import weakref
from typing import TYPE_CHECKING, Any

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import fi_moe_largest_bucket
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    swap_w13_to_w31,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    amax_for_moe_activation_quant,
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Dynamic,
    kNvfp4DynamicToken,
    kNvfp4Static,
)
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    refill_derived,
    replace_parameter,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import (
    has_flashinfer_batch_invariant_moe,
    has_flashinfer_batch_invariant_moe_bf16,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe import RoutedExperts

_SUPPORTED_ACTIVATIONS = (
    MoEActivation.SILU,
    MoEActivation.SITU,
    MoEActivation.SWIGLUOAI,
    MoEActivation.SWIGLUOAI_UNINTERLEAVE,
    MoEActivation.SWIGLUSTEP,
    MoEActivation.GELU,
    MoEActivation.GELU_TANH,
    MoEActivation.RELU2_NO_MUL,
    MoEActivation.SILU_NO_MUL,
    MoEActivation.GELU_NO_MUL,
)

_SUPPORTED_QUANT_SCHEMES: tuple[tuple[QuantKey | None, QuantKey | None], ...] = (
    (None, None),
    (kFp8StaticTensorSym, kFp8StaticTensorSym),
    (kFp8Static128BlockSym, kFp8Dynamic128Sym),
    (kMxfp8Static, kMxfp8Dynamic),
    (kNvfp4Static, kNvfp4Dynamic),
    (kNvfp4Static, kNvfp4DynamicToken),
    (kMxfp4Static, kMxfp8Dynamic),
    (kMxfp4Static, kMxfp4Dynamic),
)


def flashinfer_bi_activation(
    activation: MoEActivation, activation_config: ApplyMoEActivationConfig
) -> Any:
    """Map vLLM's `MoEActivation` + config to FlashInfer's typed `ActivationConfig`."""
    from flashinfer.fused_moe import (
        GELU,
        GeGLU,
        GeGLUTanh,
        ReLU2,
        SiLU,
        SwiGLU,
        SwiGLUStep,
    )

    limit = activation_config.clamp_limit
    if activation == MoEActivation.SILU:
        return SwiGLU() if limit is None else SwiGLU(limit=float(limit))
    if activation == MoEActivation.SITU:
        from flashinfer.fused_moe import SiTU

        if activation_config.activation_situ_beta is None:
            raise ValueError("SITU requires moe_config.activation_situ_beta")
        lin_beta = activation_config.activation_situ_linear_beta
        linear_scale = None if lin_beta is None or lin_beta <= 0 else float(lin_beta)
        return SiTU(
            gate_scale=float(activation_config.activation_situ_beta),
            linear_scale=linear_scale,
            clamp_limit=None if limit is None else float(limit),
        )
    if activation == MoEActivation.SWIGLUOAI:
        return SwiGLU(alpha=1.702, beta=1.0, limit=7.0)
    if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
        if limit is None:
            raise ValueError("SWIGLUOAI_UNINTERLEAVE requires gemm1_clamp_limit")
        return SwiGLU(
            alpha=float(activation_config.alpha),
            beta=float(activation_config.beta),
            limit=float(limit),
        )
    if activation == MoEActivation.SWIGLUSTEP:
        return SwiGLUStep(limit=7.0 if limit is None else float(limit))
    if activation == MoEActivation.GELU:
        return GeGLU()
    if activation == MoEActivation.GELU_TANH:
        return GeGLUTanh()
    if activation == MoEActivation.RELU2_NO_MUL:
        return ReLU2()
    if activation == MoEActivation.SILU_NO_MUL:
        return SiLU()
    if activation == MoEActivation.GELU_NO_MUL:
        return GELU()
    raise ValueError(f"Unsupported activation {activation} for FlashInfer BI MoE")


def _fi_quant_and_backend(
    weight_key: QuantKey | None,
    activation_key: QuantKey | None,
    *,
    per_token_nvfp4: bool = False,
) -> tuple[Any, Any, str]:
    from flashinfer.fused_moe import (
        BatchInvariantBf16Config,
        QuantConfig,
        QuantFormat,
    )

    pair = (weight_key, activation_key)
    if pair == (None, None):
        return (
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            BatchInvariantBf16Config(),
            "bf16",
        )
    from flashinfer.fused_moe import (
        BatchInvariantFp4Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
    )

    if pair == (kFp8StaticTensorSym, kFp8StaticTensorSym):
        return (
            QuantConfig(
                weight=QuantFormat.FP8PerTensor,
                activation=QuantFormat.FP8PerTensor,
            ),
            BatchInvariantFp8PerTensorConfig(),
            "fp8_per_tensor",
        )
    if pair == (kFp8Static128BlockSym, kFp8Dynamic128Sym):
        return (
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8,
                activation=QuantFormat.DeepSeekFp8,
            ),
            BatchInvariantFp8BlockConfig(),
            "deepseek_fp8",
        )
    if pair == (kMxfp8Static, kMxfp8Dynamic):
        return (
            QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            BatchInvariantFp8BlockConfig(),
            "mxfp8",
        )
    if pair in ((kNvfp4Static, kNvfp4Dynamic), (kNvfp4Static, kNvfp4DynamicToken)):
        inter = (
            "per_token"
            if (per_token_nvfp4 or activation_key == kNvfp4DynamicToken)
            else "static"
        )
        return (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            BatchInvariantFp4Config(intermediate=inter),
            f"nvfp4_{inter}",
        )
    if pair == (kMxfp4Static, kMxfp8Dynamic):
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            BatchInvariantFp4Config(),
            "mxfp4_mxfp8",
        )
    if pair == (kMxfp4Static, kMxfp4Dynamic):
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
            BatchInvariantFp4Config(),
            "mxfp4",
        )
    raise ValueError(f"Unsupported quant scheme {pair} for FlashInfer BI MoE")


def _scheme_from_quant_config(
    quant_config: FusedMoEQuantConfig, per_token_activation: bool
) -> tuple[QuantKey | None, QuantKey | None]:
    qd = quant_config.quant_dtype
    wd = quant_config.weight_quant_dtype
    if qd is None and wd is None:
        return None, None
    if wd == "mxfp4":
        if qd in ("mxfp8", "fp8"):
            return kMxfp4Static, kMxfp8Dynamic
        if qd == "mxfp4":
            return kMxfp4Static, kMxfp4Dynamic
    if qd == "nvfp4":
        return kNvfp4Static, (
            kNvfp4DynamicToken if per_token_activation else kNvfp4Dynamic
        )
    if qd == "mxfp8":
        return kMxfp8Static, kMxfp8Dynamic
    if qd == torch.float8_e4m3fn:
        if quant_config.block_shape is None:
            return kFp8StaticTensorSym, kFp8StaticTensorSym
        if quant_config.block_shape == [128, 128]:
            return kFp8Static128BlockSym, kFp8Dynamic128Sym
    raise ValueError(
        f"Unsupported FusedMoEQuantConfig (quant_dtype={qd!r}, "
        f"weight_quant_dtype={wd!r}, block_shape={quant_config.block_shape!r})"
    )


# Static shape check until FlashInfer >= 0.7.9 adds ExpertConfig.hidden_size.
def _check_static_shape(
    mode: str,
    arch: int,
    moe_config: FusedMoEConfig,
    gated: bool,
) -> None:
    from flashinfer.fused_moe.batch_invariant.api import MAX_E
    from flashinfer.fused_moe.batch_invariant.spec import MAX_TOP_K

    h = moe_config.hidden_dim
    inter = moe_config.intermediate_size_per_partition
    e = moe_config.num_experts
    k = moe_config.experts_per_token
    if not 1 <= e <= MAX_E:
        raise ValueError(f"kernel supports at most {MAX_E} experts, got {e}")
    if not 1 <= k <= min(e, MAX_TOP_K):
        raise ValueError(f"kernel supports top-k of at most {MAX_TOP_K}, got {k}")
    if mode == "bf16":
        if h % 8 or inter % 8:
            raise ValueError(
                "kernel requires hidden_dim and per-partition intermediate_size "
                f"to be multiples of 8, got ({h}, {inter})"
            )
        return
    if mode == "fp8_per_tensor":
        from flashinfer.fused_moe.batch_invariant.api_fp8 import check_shape_e4m3

        check_shape_e4m3(h, inter, e)
        return
    if mode == "deepseek_fp8":
        from flashinfer.fused_moe.batch_invariant.api_fp8bs import check_shape_fp8bs

        check_shape_fp8bs(h, inter, e, k, block=128)
        return
    if mode == "mxfp8":
        from flashinfer.fused_moe.batch_invariant.api_mxfp8 import check_shape_mxfp8

        check_shape_mxfp8(h, inter, e, k, gated=gated)
        return
    from flashinfer.fused_moe.batch_invariant.api_fp4 import (
        MXFP4,
        MXFP4W8A,
        NVFP4,
        check_shape_fp4,
    )

    if mode in ("nvfp4_static", "nvfp4_per_token"):
        check_shape_fp4(NVFP4, h, inter, e, k, gated=gated)
    elif mode == "mxfp4":
        check_shape_fp4(MXFP4, h, inter, e, k, gated=gated)
    else:
        assert mode == "mxfp4_mxfp8", mode
        in_fmt = "mxfp4w8a_k64" if arch == 107 else "mxfp4w8a"
        check_shape_fp4(MXFP4W8A, h, inter, e, k, gated=gated, in_fmt=in_fmt)


def _zero_gated_padding(
    moe_config: FusedMoEConfig, w13: torch.Tensor, w2: torch.Tensor
) -> None:
    valid = moe_config.intermediate_size_per_partition_unpadded
    if valid is None:
        return
    padded = moe_config.intermediate_size_per_partition
    if valid >= padded:
        return
    w13_d = w13.data
    w2_d = w2.data
    if moe_config.is_act_and_mul:
        w13_d[:, valid:padded].zero_()
        w13_d[:, padded + valid :].zero_()
    else:
        w13_d[:, valid:padded].zero_()
    if (
        not w2_d.is_floating_point()
        and w2_d.element_size() == 1
        and w2_d.shape[2] * 2 == padded
    ):
        if valid % 2 == 1:
            w2_d.view(torch.uint8)[:, :, valid // 2] &= 0x0F
        w2_d[:, :, (valid + 1) // 2 :].zero_()
    else:
        w2_d[:, :, valid:].zero_()


def _interleave_w13_up_gate_inplace(w13: torch.Tensor) -> torch.Tensor:
    """In-place `[gate; up] -> 8-row [up_0..7, gate_0..7, ...]` permutation."""
    from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

    swapped = swap_w13_to_w31(w13.view(torch.uint8))
    interleaved = interleave_fc1(swapped)
    w13.view(torch.uint8).copy_(interleaved)
    return w13


def prepare_nvfp4_moe_layer_for_flashinfer_bi(
    layer: "RoutedExperts",
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    a13_scale: torch.Tensor | None,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
    a2_scale: torch.Tensor | None,
    is_act_and_mul: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Convert loaded NVFP4 MoE weights and scales into FlashInfer BI layout."""
    from flashinfer.fused_moe import (
        BatchInvariantFp4Config,
        QuantConfig,
        QuantFormat,
        ReLU2,
        SwiGLU,
    )

    num_experts = w13.shape[0]
    enable_eplb = layer.moe_config.moe_parallel_config.enable_eplb
    if layer.activation == MoEActivation.SWIGLUOAI:
        w13 = torch.cat([w13[:, 0::2], w13[:, 1::2]], dim=1)
        w13_scale = torch.cat([w13_scale[:, 0::2], w13_scale[:, 1::2]], dim=1)
    _zero_gated_padding(layer.moe_config, w13, w2)
    w13_u8 = w13.data.view(torch.uint8)
    w13_s = w13_scale.data
    g1_raw = w13_scale_2.to(dtype=torch.float32, device=w13.device)
    if is_act_and_mul and g1_raw.ndim == 2 and g1_raw.shape[1] == 2:
        shared = g1_raw.max(dim=1).values
        if not torch.equal(g1_raw[:, 0], g1_raw[:, 1]):
            inter = w13_s.shape[1] // 2
            ratios = (g1_raw / shared.clamp_min(1e-30).unsqueeze(1)).repeat_interleave(
                inter, dim=1
            )
            w13_s = (
                (w13_s.view(torch.float8_e4m3fn).float() * ratios.unsqueeze(-1))
                .to(torch.float8_e4m3fn)
                .view(w13_s.dtype)
            )
        g1 = shared.contiguous()
    else:
        g1 = g1_raw.reshape(-1)
        if g1.numel() == 1:
            g1 = g1.expand(num_experts)
        g1 = g1.contiguous()
    if is_act_and_mul:
        w13_u8.copy_(swap_w13_to_w31(w13_u8))
        w13_s = swap_w13_to_w31(w13_s).contiguous()
    else:
        w13_u8 = w13_u8.contiguous()
        w13_s = w13_s.contiguous()
    w2_u8 = w2.data.view(torch.uint8).contiguous()
    w2_s = w2_scale.data.contiguous()

    g2 = w2_scale_2.to(dtype=torch.float32, device=w13.device).reshape(-1)
    if g2.numel() == 1:
        g2 = g2.expand(num_experts)
    g2 = g2.contiguous()

    if a13_scale is None:
        a13_out = torch.ones(num_experts, dtype=torch.float32, device=w13.device)
    else:
        a13_out = (
            amax_for_moe_activation_quant(a13_scale, enable_eplb)
            .to(dtype=torch.float32, device=w13.device)
            .repeat(num_experts)
            .contiguous()
        )
    if a2_scale is None:
        a2_out = torch.ones(num_experts, dtype=torch.float32, device=w13.device)
    else:
        a2_out = (
            amax_for_moe_activation_quant(a2_scale, enable_eplb)
            .to(dtype=torch.float32, device=w13.device)
            .repeat(num_experts)
            .contiguous()
        )

    view = BatchInvariantFp4Config.prepare_quantized_weights(
        w13_u8,
        w13_s,
        w2_u8,
        w2_s,
        quant=QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
        w1_global_scale=g1,
        w2_global_scale=g2,
        activation=SwiGLU() if is_act_and_mul else ReLU2(),
        inplace=True,
    )
    return (
        view["gemm1_weights"],
        view["gemm1_weights_scale"].view(torch.float8_e4m3fn),
        g1,
        a13_out,
        view["gemm2_weights"],
        view["gemm2_weights_scale"].view(torch.float8_e4m3fn),
        g2,
        a2_out,
    )


class FlashInferBatchInvariantExperts(mk.FusedMoEExpertsModular):
    """Modular MoE experts backed by FlashInfer's batch-invariant `MoELayer`."""

    _SUPPORTED_SCHEMES = _SUPPORTED_QUANT_SCHEMES
    kept_constants: tuple[str, ...] = (
        "_fi_bi_s_x",
        "_fi_bi_s_inter",
        "_fi_bi_m_x",
        "_fi_bi_m_inter",
        "_fi_bi_a2_scale",
        "_fi_bi_a2_gscale",
    )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        per_token_activation: bool = False,
    ):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        from flashinfer.fused_moe import (
            BackendOptions,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            MoEFinalizeConfig,
            MoELayer,
            RoutingConfig,
        )

        w_key, a_key = _scheme_from_quant_config(quant_config, per_token_activation)
        self._fi_quant, self._fi_backend_cfg, self._mode = _fi_quant_and_backend(
            w_key, a_key, per_token_nvfp4=per_token_activation
        )
        self._fi_activation = flashinfer_bi_activation(
            moe_config.activation, self.activation_config
        )
        self._layer = MoELayer(
            MoEConfig(
                routing=RoutingConfig(
                    num_experts=moe_config.num_experts,
                    top_k=moe_config.experts_per_token,
                ),
                quant=self._fi_quant,
                experts=ExpertConfig(
                    intermediate_size=moe_config.intermediate_size_per_partition
                ),
                activation=self._fi_activation,
                backend=BackendOptions((self._fi_backend_cfg,)),
                execution=ExecutionConfig(
                    tune_max_num_tokens=fi_moe_largest_bucket(moe_config)
                ),
                finalize=MoEFinalizeConfig(do_finalize=True),
            ),
            device=torch.device(moe_config.device),
        )
        self._layer_ref: weakref.ReferenceType[torch.nn.Module] | None = None
        self._fi_bi_s_x: torch.Tensor | None = None
        self._fi_bi_s_inter: torch.Tensor | None = None
        self._fi_bi_m_x: torch.Tensor | None = None
        self._fi_bi_m_inter: torch.Tensor | None = None
        self._fi_bi_a2_scale: torch.Tensor | None = None
        self._fi_bi_a2_gscale: torch.Tensor | None = None
        self._refresh_derived_from_quant_config()
        self._weights_key: tuple[int, ...] | None = None
        self._weights: Any = None

    def _refresh_derived_from_quant_config(
        self, layer: torch.nn.Module | None = None
    ) -> None:
        num_experts = self.moe_config.num_local_experts
        if self._mode == "fp8_per_tensor":
            a1 = getattr(layer, "w13_input_scale", None) if layer is not None else None
            if a1 is None:
                a1 = self.quant_config.a1_scale
            a2 = getattr(layer, "w2_input_scale", None) if layer is not None else None
            if a2 is None:
                a2 = self.quant_config.a2_scale
            assert a1 is not None and a2 is not None
            s_x = a1.max().to(torch.float32).reshape(1).contiguous()
            s_inter = a2.max().to(torch.float32).reshape(1).contiguous()
            m_x = torch.reciprocal(s_x).contiguous()
            m_inter = torch.reciprocal(s_inter).contiguous()
            target = layer if layer is not None else self
            self._fi_bi_s_x = refill_derived(target, "_fi_bi_s_x", s_x)
            self._fi_bi_s_inter = refill_derived(target, "_fi_bi_s_inter", s_inter)
            self._fi_bi_m_x = refill_derived(target, "_fi_bi_m_x", m_x)
            self._fi_bi_m_inter = refill_derived(target, "_fi_bi_m_inter", m_inter)
        elif self._mode == "nvfp4_static":
            a2 = getattr(layer, "w2_input_scale", None) if layer is not None else None
            if a2 is not None:
                a2_vec = a2.to(torch.float32).reshape(-1)
                if a2_vec.numel() == 1:
                    a2_vec = a2_vec.expand(num_experts)
                a2_vec = a2_vec.clone(memory_format=torch.contiguous_format)
                a2_gscale = torch.reciprocal(a2_vec).contiguous()
            else:
                gscale_src = self.quant_config.a2_gscale
                assert gscale_src is not None
                a2_gscale = gscale_src.to(torch.float32).reshape(-1)
                if a2_gscale.numel() == 1:
                    a2_gscale = a2_gscale.expand(num_experts)
                a2_gscale = a2_gscale.clone(memory_format=torch.contiguous_format)
                a2_vec = torch.reciprocal(a2_gscale).contiguous()
            target = layer if layer is not None else self
            self._fi_bi_a2_scale = refill_derived(target, "_fi_bi_a2_scale", a2_vec)
            self._fi_bi_a2_gscale = refill_derived(
                target, "_fi_bi_a2_gscale", a2_gscale
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._layer_ref = weakref.ref(layer)
        if self._mode == "fp8_per_tensor":
            for attr in ("w13_weight_scale", "w2_weight_scale"):
                s = getattr(layer, attr)
                if s.ndim != 1 or s.numel() != self.moe_config.num_local_experts:
                    s_vec = (
                        s.to(torch.float32)
                        .reshape(-1)
                        .expand(self.moe_config.num_local_experts)
                        .contiguous()
                    )
                    replace_parameter(layer, attr, s_vec)
                elif s.dtype != torch.float32 or not s.is_contiguous():
                    replace_parameter(layer, attr, s.to(torch.float32).contiguous())
        self._refresh_derived_from_quant_config(layer)
        self.keep_constants(layer)
        if is_weights_pre_processed():
            for name in ("w13_weight", "w2_weight"):
                p = getattr(layer, name, None)
                if p is not None and p.data_ptr() % 16 != 0:
                    raise ValueError(f"{name} must be 16-byte aligned")

    @staticmethod
    def prepare_fp8_weights(
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from flashinfer.batch_invariant.quantization.layout import swizzle_sf
        from flashinfer.fused_moe import (
            BatchInvariantFp8PerTensorConfig,
            ReLU2,
            SwiGLU,
        )
        from flashinfer.fused_moe.batch_invariant.api import interleave_fc1

        moe_cfg = layer.moe_config
        gated = moe_cfg.is_act_and_mul
        if moe_cfg.activation == MoEActivation.SWIGLUOAI:
            w13 = torch.cat([w13[:, 0::2], w13[:, 1::2]], dim=1)
            if w13_scale.ndim == 3:
                if w13_scale.shape[1] != w13.shape[1]:
                    raise ValueError(
                        "SWIGLUOAI requires per-row FP8 scales along N "
                        f"(got scale shape {tuple(w13_scale.shape)} for w13 "
                        f"shape {tuple(w13.shape)})"
                    )
                w13_scale = torch.cat([w13_scale[:, 0::2], w13_scale[:, 1::2]], dim=1)
        _zero_gated_padding(moe_cfg, w13, w2)
        w13 = w13.data.contiguous()
        w2 = w2.data.contiguous()
        block_size = getattr(layer, "weight_block_size", None)

        if block_size == [1, 32] or (
            w13_scale.ndim == 3 and w13_scale.dtype == torch.uint8
        ):
            num_experts, n1, h = w13.shape
            inter = w2.shape[2]
            if gated:
                _interleave_w13_up_gate_inplace(w13)
                s1_src = interleave_fc1(
                    swap_w13_to_w31(w13_scale.data.view(torch.uint8))
                )
            else:
                s1_src = w13_scale.data.view(torch.uint8).contiguous()
            s2_src = w2_scale.data.view(torch.uint8).contiguous()
            w1_sf = torch.stack(
                [swizzle_sf(s1_src[e], n1, h, 32, "128x4") for e in range(num_experts)]
            ).contiguous()
            w2_sf = torch.stack(
                [
                    swizzle_sf(s2_src[e], h, inter, 32, "128x4")
                    for e in range(num_experts)
                ]
            ).contiguous()
            return w13, w2, w1_sf, w2_sf

        if block_size is not None or w13_scale.ndim == 3:
            s1 = w13_scale.data.to(torch.float32)
            if gated:
                _interleave_w13_up_gate_inplace(w13)
                s1 = swap_w13_to_w31(s1)
            return (
                w13,
                w2,
                s1.contiguous(),
                w2_scale.data.to(torch.float32).contiguous(),
            )

        num_experts = w13.shape[0]
        if gated:
            w13.view(torch.uint8).copy_(swap_w13_to_w31(w13.view(torch.uint8)))
        s1 = w13_scale.to(dtype=torch.float32, device=w13.device)
        if s1.ndim == 2 and s1.shape[1] == 2:
            s1 = s1.max(dim=1).values
        s1 = s1.reshape(-1)
        if s1.numel() == 1:
            s1 = s1.expand(num_experts)
        s1 = s1.contiguous()

        s2 = w2_scale.to(dtype=torch.float32, device=w13.device).reshape(-1)
        if s2.numel() == 1:
            s2 = s2.expand(num_experts)
        s2 = s2.contiguous()

        sx = (
            torch.ones(1, dtype=torch.float32, device=w13.device)
            if w13_input_scale is None
            else w13_input_scale.max().to(torch.float32).reshape(1).contiguous()
        )
        si = (
            torch.ones(1, dtype=torch.float32, device=w13.device)
            if w2_input_scale is None
            else w2_input_scale.max().to(torch.float32).reshape(1).contiguous()
        )
        view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
            w13,
            s1,
            w2,
            s2,
            w1_input_scale=sx,
            w2_input_scale=si,
            activation=SwiGLU() if gated else ReLU2(),
            inplace=True,
        )
        return view["w1q"], view["w2q"], s1, s2

    @classmethod
    def prepare_mxfp4_weights(
        cls,
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from flashinfer.fused_moe import (
            BatchInvariantFp4Config,
            QuantConfig,
            QuantFormat,
            ReLU2,
            SwiGLU,
        )

        moe_cfg: FusedMoEConfig | None = getattr(layer, "moe_config", None)
        activation = (
            moe_cfg.activation
            if moe_cfg is not None
            else getattr(layer, "activation", MoEActivation.SILU)
        )
        gated = activation.is_gated
        if activation == MoEActivation.SWIGLUOAI:
            w13_weight = torch.cat([w13_weight[:, 0::2], w13_weight[:, 1::2]], dim=1)
            w13_weight_scale = torch.cat(
                [w13_weight_scale[:, 0::2], w13_weight_scale[:, 1::2]], dim=1
            )
        if moe_cfg is not None:
            _zero_gated_padding(moe_cfg, w13_weight, w2_weight)
        w13_u8 = w13_weight.data.view(torch.uint8)
        s1_u8 = w13_weight_scale.data.view(torch.uint8)
        if gated:
            w13_u8.copy_(swap_w13_to_w31(w13_u8))
            s1_u8 = swap_w13_to_w31(s1_u8).contiguous()
        else:
            w13_u8 = w13_u8.contiguous()
            s1_u8 = s1_u8.contiguous()
        w2_u8 = w2_weight.data.view(torch.uint8).contiguous()
        s2_u8 = w2_weight_scale.data.view(torch.uint8).contiguous()

        act_fmt = (
            QuantFormat.MXFP8 if activation_key == kMxfp8Dynamic else QuantFormat.MXFP4
        )
        view = BatchInvariantFp4Config.prepare_quantized_weights(
            w13_u8,
            s1_u8,
            w2_u8,
            s2_u8,
            quant=QuantConfig(weight=QuantFormat.MXFP4, activation=act_fmt),
            activation=SwiGLU() if gated else ReLU2(),
            inplace=True,
        )
        return (
            view["gemm1_weights"],
            view["gemm2_weights"],
            view["gemm1_weights_scale"],
            view["gemm2_weights_scale"],
            w13_bias,
            w2_bias,
        )

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return False, reason
        if not envs.VLLM_BATCH_INVARIANT:
            return False, "kernel requires VLLM_BATCH_INVARIANT=1"
        if moe_config.in_dtype != torch.bfloat16:
            return False, f"kernel does not support {moe_config.in_dtype} activations"
        if (
            moe_config.activation == MoEActivation.SWIGLUOAI
            and weight_key == kFp8Static128BlockSym
        ):
            return (
                False,
                "SWIGLUOAI interleaved rows cannot share 128x128 block-FP8 scales",
            )
        if (weight_key, activation_key) != (
            None,
            None,
        ) and not has_flashinfer_batch_invariant_moe():
            return False, "quantized FlashInfer BI MoE requires flashinfer >= 0.7.8"

        act_cfg = ApplyMoEActivationConfig.from_configs(
            moe_config, FusedMoEQuantConfig.make()
        )
        cap = current_platform.get_device_capability()
        arch = cap.to_int() if cap is not None else 100
        try:
            _, _, mode = _fi_quant_and_backend(weight_key, activation_key)
            _ = flashinfer_bi_activation(moe_config.activation, act_cfg)
            _check_static_shape(mode, arch, moe_config, moe_config.activation.is_gated)
        except Exception as exc:
            return False, str(exc)
        return True, None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        if not (
            current_platform.is_cuda() and has_flashinfer_batch_invariant_moe_bf16()
        ):
            return False
        if torch.version.cuda is None:
            return False
        cuda_major, cuda_minor = (int(x) for x in torch.version.cuda.split(".")[:2])
        if (cuda_major, cuda_minor) < (12, 8):
            return False
        from flashinfer.cute_dsl.availability import (
            is_cute_dsl_arch_supported,
            is_cute_dsl_available,
        )
        from flashinfer.fused_moe import BatchInvariantBf16Config

        capability = current_platform.get_device_capability()
        return (
            capability is not None
            and BatchInvariantBf16Config.supported(capability.to_int())
            and is_cute_dsl_available()
            and is_cute_dsl_arch_supported(capability.major, capability.minor)
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @classmethod
    def _supports_quant_scheme(
        cls,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) in cls._SUPPORTED_SCHEMES

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in _SUPPORTED_ACTIVATIONS

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return not (
            moe_parallel_config.use_ep
            or moe_parallel_config.use_all2all_kernels
            or moe_parallel_config.enable_eplb
        )

    @staticmethod
    def _supports_shape(hidden_dim: int) -> bool:
        return hidden_dim % 8 == 0

    @staticmethod
    def _supports_batch_invariance() -> bool:
        return True

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, self.moe_config.hidden_dim)

    def _current_scales(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        layer = self._layer_ref() if self._layer_ref is not None else None
        if layer is not None:
            s1 = getattr(layer, "w13_weight_scale", None)
            if s1 is None:
                s1 = getattr(layer, "w13_weight_scale_inv", None)
            s2 = getattr(layer, "w2_weight_scale", None)
            if s2 is None:
                s2 = getattr(layer, "w2_weight_scale_inv", None)
            if s1 is not None and s2 is not None:
                return s1, s2
        assert isinstance(self.w1_scale, torch.Tensor) or self.w1_scale is None
        assert isinstance(self.w2_scale, torch.Tensor) or self.w2_scale is None
        return self.w1_scale, self.w2_scale

    def _current_nvfp4_alphas(self) -> tuple[torch.Tensor, torch.Tensor]:
        layer = self._layer_ref() if self._layer_ref is not None else None
        if layer is not None:
            g1 = getattr(layer, "w13_weight_scale_2", None)
            g2 = getattr(layer, "w2_weight_scale_2", None)
            if g1 is not None and g2 is not None:
                return g1, g2
        assert self.g1_alphas is not None and self.g2_alphas is not None
        return self.g1_alphas, self.g2_alphas

    def _build_or_cache_pack(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        key: tuple[int, ...],
        backend_key: str,
        build_view: Any,
    ) -> Any:
        # Skip caching transient `functional_call` tensors (e.g. non-UVA CPU offload)
        # so per-layer GPU copies are freed immediately after forward returns.
        cacheable = isinstance(w1, torch.nn.Parameter) and isinstance(
            w2, torch.nn.Parameter
        )
        if cacheable and key == self._weights_key:
            return self._weights
        from flashinfer.fused_moe import MoEWeightPack

        pack = MoEWeightPack({})
        pack.prepare_for(backend_key, build_view())
        if cacheable:
            self._weights_key, self._weights = key, pack
        return pack

    def _weight_pack(self, w1: torch.Tensor, w2: torch.Tensor) -> Any:
        from flashinfer.fused_moe.batch_invariant.spec import activation_of

        mode = self._mode
        chain = activation_of(self._fi_activation)
        if mode == "bf16":
            from flashinfer.fused_moe.batch_invariant.api import MoEWeights

            return self._build_or_cache_pack(
                w1,
                w2,
                (w1.data_ptr(), w2.data_ptr()),
                "batch_invariant_bf16",
                lambda: MoEWeights(
                    w1i=w1,
                    w2=w2,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )

        s1, s2 = self._current_scales()
        assert s1 is not None and s2 is not None

        if mode == "fp8_per_tensor":
            from flashinfer.fused_moe.batch_invariant.api_fp8 import MoEWeightsE4M3

            assert (
                self._fi_bi_s_x is not None
                and self._fi_bi_s_inter is not None
                and self._fi_bi_m_x is not None
                and self._fi_bi_m_inter is not None
            )
            sx, si = self._fi_bi_s_x, self._fi_bi_s_inter
            mx, mi = self._fi_bi_m_x, self._fi_bi_m_inter
            return self._build_or_cache_pack(
                w1,
                w2,
                (
                    w1.data_ptr(),
                    w2.data_ptr(),
                    s1.data_ptr(),
                    s2.data_ptr(),
                    sx.data_ptr(),
                    si.data_ptr(),
                    mx.data_ptr(),
                    mi.data_ptr(),
                ),
                "batch_invariant_fp8_per_tensor",
                lambda: MoEWeightsE4M3(
                    w1q=w1,
                    w2q=w2,
                    s_w1=s1,
                    s_w2=s2,
                    s_x=sx,
                    s_inter=si,
                    m_inter=mi,
                    m_x=mx,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )

        if mode == "deepseek_fp8":
            from flashinfer.fused_moe.batch_invariant.api_fp8bs import MoEWeightsE4M3BS

            return self._build_or_cache_pack(
                w1,
                w2,
                (w1.data_ptr(), w2.data_ptr(), s1.data_ptr(), s2.data_ptr()),
                "batch_invariant_fp8_block",
                lambda: MoEWeightsE4M3BS(
                    w1=w1,
                    w1_sf=s1,
                    w2=w2,
                    w2_sf=s2,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                    block=128,
                ).view(),
            )

        if mode == "mxfp8":
            from flashinfer.fused_moe.batch_invariant.api_mxfp8 import MoEWeightsMXFP8

            return self._build_or_cache_pack(
                w1,
                w2,
                (w1.data_ptr(), w2.data_ptr(), s1.data_ptr(), s2.data_ptr()),
                "batch_invariant_fp8_block",
                lambda: MoEWeightsMXFP8(
                    w1=w1,
                    w1_sf=s1,
                    w2=w2,
                    w2_sf=s2,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )

        from flashinfer.fused_moe.batch_invariant.api_fp4 import (
            MXFP4,
            MXFP4W8A,
            NVFP4,
            MoEWeightsFp4,
        )

        h = self.moe_config.hidden_dim
        inter_size = self.moe_config.intermediate_size_per_partition
        if mode in ("mxfp4", "mxfp4_mxfp8"):
            pair = MXFP4W8A if mode == "mxfp4_mxfp8" else MXFP4
            return self._build_or_cache_pack(
                w1,
                w2,
                (w1.data_ptr(), w2.data_ptr(), s1.data_ptr(), s2.data_ptr()),
                "batch_invariant_fp4",
                lambda: MoEWeightsFp4(
                    pair=pair,
                    w1=w1.view(torch.uint8),
                    w1_sf=s1.view(torch.uint8),
                    w2=w2.view(torch.uint8),
                    w2_sf=s2.view(torch.uint8),
                    hidden_size=h,
                    intermediate_size=inter_size,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )

        assert mode in ("nvfp4_static", "nvfp4_per_token"), mode
        g1, g2 = self._current_nvfp4_alphas()
        if mode == "nvfp4_static":
            assert (
                self._fi_bi_a2_gscale is not None and self._fi_bi_a2_scale is not None
            )
            a2_gs, a2_inv = self._fi_bi_a2_gscale, self._fi_bi_a2_scale
            return self._build_or_cache_pack(
                w1,
                w2,
                (
                    w1.data_ptr(),
                    w2.data_ptr(),
                    s1.data_ptr(),
                    s2.data_ptr(),
                    g1.data_ptr(),
                    g2.data_ptr(),
                    a2_gs.data_ptr(),
                    a2_inv.data_ptr(),
                ),
                "batch_invariant_fp4",
                lambda: MoEWeightsFp4(
                    pair=NVFP4,
                    w1=w1.view(torch.uint8),
                    w1_sf=s1.view(torch.uint8),
                    w2=w2.view(torch.uint8),
                    w2_sf=s2.view(torch.uint8),
                    hidden_size=h,
                    intermediate_size=inter_size,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                    w1_alpha=g1,
                    w2_alpha=g2,
                    intermediate="static",
                    gs2=a2_gs,
                    inv2=a2_inv,
                ).view(),
            )

        return self._build_or_cache_pack(
            w1,
            w2,
            (
                w1.data_ptr(),
                w2.data_ptr(),
                s1.data_ptr(),
                s2.data_ptr(),
                g1.data_ptr(),
                g2.data_ptr(),
            ),
            "batch_invariant_fp4",
            lambda: MoEWeightsFp4(
                pair=NVFP4,
                w1=w1.view(torch.uint8),
                w1_sf=s1.view(torch.uint8),
                w2=w2.view(torch.uint8),
                w2_sf=s2.view(torch.uint8),
                hidden_size=h,
                intermediate_size=inter_size,
                gated=chain.gated,
                act=chain.act,
                params=chain.params,
                w1_alpha=g1,
                w2_alpha=g2,
                intermediate="per_token",
            ).view(),
        )

    def _pack_activations(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, Any]:
        mode = self._mode
        if mode == "fp8_per_tensor":
            from flashinfer.fused_moe import BatchInvariantFp8PerTensorConfig

            assert self._fi_bi_m_x is not None
            return BatchInvariantFp8PerTensorConfig.prepare_activations(
                hidden_states, hidden_states_scale_global=self._fi_bi_m_x
            )
        if mode == "mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp8BlockConfig

            return BatchInvariantFp8BlockConfig.prepare_activations(
                hidden_states, quant=self._fi_quant
            )
        if mode == "mxfp4_mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp4Config

            return BatchInvariantFp4Config.prepare_activations(
                hidden_states, quant=self._fi_quant
            )
        return hidden_states, None

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ):
        from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode

        if hidden_states.shape[0] == 0:
            return
        if apply_router_weight_on_input:
            token_final_scales = torch.ones_like(topk_weights, dtype=torch.float32)
        else:
            token_final_scales = topk_weights.to(torch.float32)
        weight_pack = self._weight_pack(w1, w2)
        act_q, act_scale = self._pack_activations(hidden_states)
        result = self._layer(
            MoEActivationPack(
                act_q,
                act_scale,
                topk_ids=topk_ids.to(torch.int32),
                topk_weights=token_final_scales,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            ),
            weight_pack,
        )
        output.copy_(result)


class FlashInferBatchInvariantMxfp4Mxfp8Experts(FlashInferBatchInvariantExperts):
    _SUPPORTED_SCHEMES = ((kMxfp4Static, kMxfp8Dynamic),)


class FlashInferBatchInvariantMxfp4Mxfp4Experts(FlashInferBatchInvariantExperts):
    _SUPPORTED_SCHEMES = ((kMxfp4Static, kMxfp4Dynamic),)
