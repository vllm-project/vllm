# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 W4A8 expert GEMMs using gfx950's native microscaling MFMA."""

from typing import Any, cast
from weakref import WeakMethod

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    mxfp4_mxfp8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.online.moe_base import OnlineMoEMethodBase
from vllm.model_executor.layers.quantization.online.mxfp4 import (
    _quantize_mxfp4_moe_weight,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_online_processing,
)
from vllm.model_executor.utils import replace_parameter, set_weight_attrs
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts"
)
ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION = (
    "mistral_bf16_mxfp4_mxfp8_routed_experts"
)
PACKED_MXFP4_ROUTED_EXPERTS = "packed_mxfp4_routed_experts"
MX_BLOCK = 32


@triton.jit
def _expert_gemm(
    A,
    A_SCALE,
    W,
    W_SCALE,
    OUT,
    SORTED_IDS,
    EXPERT_IDS,
    NUM_PADDED,
    ROUTE_IDS,
    ROUTE_WEIGHTS,
    NUM_ROUTES,
    STRIDE_ASM,
    STRIDE_ASK,
    N: tl.constexpr,
    K: tl.constexpr,
    A_DIV: tl.constexpr,
    APPLY_WEIGHTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm, pn = tl.program_id(0), tl.program_id(1)
    if pm * BM >= tl.load(NUM_PADDED):
        return
    r = tl.load(SORTED_IDS + pm * BM + tl.arange(0, BM)).to(tl.int64)
    live = r < NUM_ROUTES
    e = tl.load(EXPERT_IDS + pm).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    ak = tl.arange(0, BK)
    wk = tl.arange(0, BK // 2)
    sk = tl.arange(0, BK // 32)
    ar = r // A_DIV
    wr = e * N + n
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        ka = k * BK + ak
        kw = k * (BK // 2) + wk
        ks = k * (BK // 32) + sk
        a = tl.load(
            A + ar[:, None] * K + ka[None, :],
            live[:, None] & (ka[None, :] < K),
            other=0,
        )
        a_s = tl.load(
            A_SCALE + ar[:, None] * STRIDE_ASM + ks[None, :] * STRIDE_ASK,
            live[:, None] & (ks[None, :] < K // 32),
            other=127,
        )
        w = tl.load(
            W + wr[:, None] * (K // 2) + kw[None, :],
            (n[:, None] < N) & (kw[None, :] < K // 2),
            other=0,
        )
        w_s = tl.load(
            W_SCALE + wr[:, None] * (K // 32) + ks[None, :],
            (n[:, None] < N) & (ks[None, :] < K // 32),
            other=127,
        )
        acc = tl.dot_scaled(a, a_s, "e4m3", w.T, w_s, "e2m1", acc=acc)

    if APPLY_WEIGHTS:
        p = tl.load(ROUTE_WEIGHTS + r, live, other=0.0)
        route = tl.load(ROUTE_IDS + r, live, other=-1)
        acc = tl.where(route[:, None] >= 0, acc * p[:, None], 0.0)
    tl.store(OUT + r[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


def _validate_pair(
    weight: torch.Tensor, scale: torch.Tensor, experts: int, n: int, k: int
) -> None:
    if (
        k % MX_BLOCK
        or weight.shape != (experts, n, k // 2)
        or scale.shape != (experts, n, k // MX_BLOCK)
        or weight.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or weight.device != scale.device
        or weight.is_meta
        or not weight.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "Expected paired contiguous MXFP4 bytes (E, N, K/2) and "
            "E8M0 scale bytes (E, N, K/32)"
        )


def _checked_weight_loader(weight_loader, tp_size: int, packed: bool):
    resolve_loader = WeakMethod(weight_loader)

    def checked_loader(
        param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
    ):
        is_scale = "weight_scale" in weight_name
        if packed and is_scale and loaded_weight.dtype == torch.float8_e8m0fnu:
            loaded_weight = loaded_weight.view(torch.uint8)
        expected_dtype = torch.uint8 if packed else torch.bfloat16
        if loaded_weight.dtype != expected_dtype:
            raise ValueError(
                f"{weight_name} must be {expected_dtype} in the checkpoint"
            )
        # The checkpoint's expert matrices are unsharded. w1 shards its output
        # axis; w2 shards its input axis in units of bytes or E8M0 blocks.
        n, k = param.shape[-2:]
        expected = (n * tp_size, k) if shard_id == "w1" else (n, k * tp_size)
        if loaded_weight.ndim == 3:
            expected = (param.shape[0], *expected)
        if loaded_weight.shape != expected:
            raise ValueError(
                f"{weight_name} has shape {tuple(loaded_weight.shape)}, "
                f"expected {expected}"
            )
        loader = resolve_loader()
        assert loader is not None
        return loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=return_success,
        )

    return checked_loader


def fused_mxfp4_experts(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    clamp_scale: float,
) -> torch.Tensor:
    """Run one TP shard. Only the caller reduces across TP ranks."""
    tokens, hidden = x.shape
    num_experts, intermediate, _ = w1.shape
    if not tokens:
        return torch.empty_like(x)
    topk = topk_ids.shape[1]
    routes = tokens * topk
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.contiguous()
    block_m = 16 if tokens <= 64 else 32
    # The aligner expects valid expert IDs. Send masked routes to expert zero,
    # but emit an explicit zero for them in GEMM2, even if its accumulator is NaN.
    sorted_ids, expert_ids, num_padded = moe_align_block_size(
        topk_ids.clamp_min(0), block_m, num_experts, pad_sorted_ids=True
    )

    def gemm(a, w, scale, n, k, a_div, apply_weights, out_dtype):
        q, a_scale = mxfp8_e4m3_quantize(a.contiguous())
        out = torch.empty((routes, n), dtype=out_dtype, device=a.device)
        block_n, block_k = 64, 128
        _expert_gemm[(expert_ids.numel(), triton.cdiv(n, block_n))](
            q.view(torch.uint8),
            a_scale.view(torch.uint8),
            w,
            scale,
            out,
            sorted_ids,
            expert_ids,
            num_padded,
            topk_ids,
            topk_weights,
            routes,
            *a_scale.stride(),
            n,
            k,
            a_div,
            apply_weights,
            block_m,
            block_n,
            block_k,
            num_warps=4,
        )
        return out

    gate = gemm(x, w1, s1, intermediate, hidden, topk, False, x.dtype)
    act = clamped_relu2(gate, clamp_scale, round_clamp=True)
    down = gemm(act, w2, s2, hidden, intermediate, 1, True, torch.float32)
    return down.view(tokens, topk, hidden).sum(dim=1).to(x.dtype)


class MistralMxfp4TritonExperts(TritonExperts):
    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return (weight_key, activation_key) == (kMxfp4Static, kMxfp8Dynamic)

    @staticmethod
    def _supports_current_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950()

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(config: FusedMoEParallelConfig) -> bool:
        return (
            config.dp_size == config.pcp_size == 1
            and not config.is_sequence_parallel
            and not config.use_ep
            and not config.enable_eplb
        )

    @staticmethod
    def supports_lora() -> bool:
        return False

    @staticmethod
    def _supports_expert_bias() -> bool:
        return False

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def workspace_shapes(
        self,
        M,
        N,
        K,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        return (0,), (0,), (M, K)

    def finalize_weight_and_reduce_impl(self) -> TopKWeightAndReduceNoOP:
        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        assert expert_map is None and not apply_router_weight_on_input
        clamp = self.moe_config.activation_clamped_relu2_limit
        assert clamp is not None
        s1, s2 = self.w1_scale, self.w2_scale
        assert s1 is not None and s2 is not None
        output.copy_(
            fused_mxfp4_experts(
                hidden_states,
                w1,
                s1,
                w2,
                s2,
                topk_ids,
                topk_weights,
                clamp,
            )
        )


class MistralMxfp4Mxfp8BF16MoEMethod(OnlineMoEMethodBase):
    """Packed uint8 transport, or online BF16 -> MXFP4 with CPU staging."""

    activation_quant_key = kMxfp8Dynamic

    def __init__(self, *, moe: FusedMoEConfig, packed: bool = False) -> None:
        super().__init__(moe)
        self.packed = packed
        self.experts_cls = MistralMxfp4TritonExperts
        if moe.moe_backend not in ("auto", "triton"):
            raise ValueError(
                "ROCm ML5 MXFP4 experts require moe_backend=auto or triton"
            )
        if moe.has_bias or moe.in_dtype != torch.bfloat16 or moe.w13_num_shards != 1:
            raise ValueError("ROCm ML5 MXFP4 requires bias-free non-gated BF16 experts")
        cls = self.experts_cls
        supported, reason = cls.is_supported_config(
            cls, moe, kMxfp4Static, kMxfp8Dynamic, moe.activation_format
        )
        if not supported:
            raise NotImplementedError(f"ROCm ML5 MXFP4 experts: {reason}")

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        hidden, intermediate = hidden_size, intermediate_size_per_partition
        if hidden % MX_BLOCK or intermediate % MX_BLOCK:
            raise ValueError(
                "ML5 MXFP4 latent and TP-local intermediate dimensions must "
                "be divisible by 32"
            )
        if self.requantization_source is None:
            extra_weight_attrs["weight_loader"] = _checked_weight_loader(
                extra_weight_attrs["weight_loader"],
                self.moe.moe_parallel_config.tp_size,
                self.packed,
            )
        if not self.packed:
            super().create_weights(
                layer,
                num_experts,
                hidden,
                intermediate,
                params_dtype,
                **extra_weight_attrs,
            )
            get_layerwise_info(layer).stage_on_cpu = self.requantization_source is None
        else:
            layer.num_experts = num_experts
            layer.orig_dtype = params_dtype
            layer.w13_input_scale = layer.w2_input_scale = None
            for name, n, k in (
                ("w13", intermediate, hidden),
                ("w2", hidden, intermediate),
            ):
                for suffix, width in (
                    ("weight", k // 2),
                    ("weight_scale", k // MX_BLOCK),
                ):
                    p = torch.nn.Parameter(
                        torch.empty(
                            num_experts, n, width, device="meta", dtype=torch.uint8
                        ),
                        requires_grad=False,
                    )
                    layer.register_parameter(f"{name}_{suffix}", p)
                    set_weight_attrs(p, extra_weight_attrs)
                    if suffix == "weight_scale":
                        cast("Any", p).quant_method = "block"
            initialize_online_processing(layer)
        layer.weight_block_size = [1, MX_BLOCK]

    def get_fused_moe_quant_config(self, layer: RoutedExperts) -> FusedMoEQuantConfig:
        return mxfp4_mxfp8_moe_quant_config(
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            is_scale_swizzled=False,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        info = get_layerwise_info(layer)
        if (
            info.loaded_weights
            and info.load_numel_total is not None
            and info.load_numel < info.load_numel_total
        ):
            raise ValueError(
                f"Incomplete ML5 experts: loaded {info.load_numel} of "
                f"{info.load_numel_total} checkpoint elements"
            )
        if not self.packed:
            w1, w2 = self.get_weights_for_quantization(layer)
            if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16 or w1.is_meta:
                raise ValueError("Online ML5 MXFP4 requires materialized BF16 experts")
            for name, weight in (("w13", w1), ("w2", w2)):
                packed, scale = _quantize_mxfp4_moe_weight(weight)
                replace_parameter(layer, f"{name}_weight", packed.view(torch.uint8))
                replace_parameter(
                    layer, f"{name}_weight_scale", scale.view(torch.uint8)
                )
            self.release_requantization_source_weights(layer)

        e, h, i = (
            layer.num_experts,
            self.moe.hidden_dim,
            self.moe.intermediate_size_per_partition,
        )
        _validate_pair(layer.w13_weight, layer.w13_weight_scale, e, i, h)
        _validate_pair(layer.w2_weight, layer.w2_weight_scale, e, h, i)
        # On reload, layerwise processing copies into the original kernel tensors.
        # Keep the existing kernel's scale pointers bound to that storage.
        if self.moe_kernel is None:
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            self.moe_kernel = mk.FusedMoEKernel(
                MoEPrepareAndFinalizeNoDPEPModular(),
                self.experts_cls(self.moe, self.moe_quant_config),
            )
        layer._already_called_process_weights_after_loading = True


ML5_MXFP4_MOE_METHODS = (MistralMxfp4Mxfp8BF16MoEMethod,)


class MistralModelOptMxfp4Mxfp8RoutedExpertsConfig(ModelOptMxFp8Config):
    """Use MXFP4 for routed experts; other quantized linears stay MXFP8."""

    packed_routed_experts = False

    @classmethod
    def get_name(cls) -> str:  # ty: ignore[incompatible-method-override]
        return ML5_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @classmethod
    def from_config(
        cls, config: dict[str, Any]
    ) -> "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig":  # type: ignore[override]
        cfg = cast(
            "MistralModelOptMxfp4Mxfp8RoutedExpertsConfig", super().from_config(config)
        )
        cfg.packed_routed_experts = bool(
            (config.get("quantization") or {}).get(PACKED_MXFP4_ROUTED_EXPERTS, False)
        )
        return cfg

    @classmethod
    def override_quantization_method(  # ty: ignore[incompatible-method-override]
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config: Any = None
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if (
            hf_quant_cfg.get("quant_method")
            == ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION
        ):
            return None
        if user_quant == cls.get_name() or (
            user_quant is None
            and (hf_quant_cfg.get("quantization") or {}).get(
                PACKED_MXFP4_ROUTED_EXPERTS, False
            )
        ):
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):
            return MistralMxfp4Mxfp8BF16MoEMethod(
                moe=layer.moe_config, packed=self.packed_routed_experts
            )
        return super().get_quant_method(layer, prefix)


class MistralBf16Mxfp4Mxfp8RoutedExpertsConfig(
    MistralModelOptMxfp4Mxfp8RoutedExpertsConfig
):
    """Use MXFP4 for routed experts and BF16 for the rest of the model."""

    def __init__(
        self,
        is_checkpoint_mxfp8_serialized: bool = True,
        kv_cache_quant_algo: str | None = None,
        exclude_modules: list[str] | None = None,
        moe_quant_algo: str | None = None,
    ) -> None:
        super().__init__(
            is_checkpoint_mxfp8_serialized,
            kv_cache_quant_algo,
            exclude_modules or [],
            moe_quant_algo,
        )

    @classmethod
    def get_name(cls) -> str:
        return ML5_BF16_MXFP4_MXFP8_ROUTED_EXPERTS_QUANTIZATION

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def override_quantization_method(
        cls, hf_quant_cfg: dict[str, Any], user_quant: str | None, hf_config: Any = None
    ) -> str | None:
        if cls._extract_modelopt_quant_algo(hf_quant_cfg) != "MXFP8":
            return None
        if user_quant == cls.get_name() or (
            user_quant is None and hf_quant_cfg.get("quant_method") == cls.get_name()
        ):
            return cls.get_name()
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, LinearBase | ParallelLMHead):
            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)
