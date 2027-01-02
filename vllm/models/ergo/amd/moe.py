# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo feed-forward layers: the dense ReLU² MLP and the MoE with a per-expert
output RMSNorm before the top-k sum, plus a shared expert."""

from collections.abc import Iterable
from dataclasses import replace

import torch
from torch import nn

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import VllmConfig
from vllm.config.quantization import user_activation_override
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import ReLUSquaredActivation
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    MoERunner,
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a8_moe import (
    AiterTritonMxfp4Mxfp8Experts,
)
from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a16_moe import (
    AiterW4A16Experts,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    resolve_default_moe_activation_key,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
)
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import sequence_parallel_chunk
from vllm.model_executor.utils import refill_derived, set_weight_attrs
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.utils.torch_utils import aux_stream

from ..configs import ErgoConfig
from .norm import ErgoNormScale
from .ops.column_sharded import (
    ErgoColumnShardedDownWeights,
    finalize_colshard_routes,
    rocm_aiter_relu2_mxfp4_routes_colshard,
)
from .ops.moe import (
    ROUTES,
    AkrExperts,
    AkrFusedEp,
    AkrRelu2Mlp,
    ReplicatedSharedExpert,
    ffn_packed_weights,
    pack_routes,
    rocm_aiter_relu2_mxfp4_routes,
)
from .ops.sequence_parallel import sp_reduce_scatter_fp32

logger = init_logger(__name__)


def fused_ep_prefill_enabled(vllm_config: VllmConfig) -> bool:
    """Whether sequence-parallel MoE steps use `amd_kernels` fused EP."""
    akr = vllm_config.kernel_config.amd_kernels
    if not (akr.enabled and akr.ergo_fused_ep_prefill):
        return False
    from .model import sequence_parallel_supported

    if not sequence_parallel_supported(vllm_config):
        logger.warning(
            "Ergo ergo_fused_ep_prefill is ignored: it needs the token-sharded "
            "stream (TP > 1 with expert parallelism, VLLM_RESIDUAL_SP_MIN_TOKENS "
            "> 0, no QuickReduce quantization, DP / PP / context parallel 1)."
        )
        return False
    if vllm_config.parallel_config.enable_eplb:
        logger.warning("Ergo ergo_fused_ep_prefill is ignored: unsupported with EPLB.")
        return False
    return True


def fused_ep_shared_mxfp8_enabled(vllm_config: VllmConfig) -> bool:
    """Whether replicated prefill shared-expert weights prefer MXFP8."""
    return vllm_config.kernel_config.amd_kernels.ergo_fused_ep_shared_mxfp8


def non_expert_linear_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Pre-quantized Ergo MXFP8 checkpoints only quantize routed experts;
    attention, dense FFN and shared-expert linears stay BF16 even though
    `config.json` omits `ignored_layers`."""
    if isinstance(quant_config, ModelOptMxFp8Config):
        return None
    return quant_config


class ErgoMLP(nn.Module):
    """Dense ReLU² FFN of the leading layers of MoE models."""

    def __init__(
        self,
        config: ErgoConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.first_dense_intermediate_size is not None
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down",
        )
        self.act_fn = ReLUSquaredActivation()
        # amd_kernels route `dense_ffn`, set at load
        self.akr: AkrRelu2Mlp | None = None
        self.akr_weights = ffn_packed_weights() and ROUTES.on("dense_ffn")

    def process_weights_after_loading(self) -> None:
        if self.akr_weights:
            refill_derived(
                self,
                "akr",
                AkrRelu2Mlp.prepare("dense_ffn", self.up, self.down),
            )

    def forward(self, x: torch.Tensor, sequence_parallel: bool = False) -> torch.Tensor:
        """With `sequence_parallel`, `x` and the output hold the current rank's
        `sp_shard` rows."""
        if sequence_parallel:
            return sp_reduce_scatter_fp32(self.forward(sp_all_gather(x)))
        if self.akr is not None and self.akr.serves(x):
            # amd_kernels route `dense_ffn` (decoder relu2_mlp). The partial is
            # left unreduced when the `ergo_boundary_ffn` route reduces it.
            out = self.akr(x)
            if self.down.reduce_results:
                out = tensor_model_parallel_all_reduce(out)
            return out
        up, _ = self.up(x)
        output, _ = self.down(self.act_fn(up))
        return output


def _is_colshard_layer(moe_config) -> bool:
    p = moe_config.moe_parallel_config
    return p.tp_size > 1 and not p.use_ep


class ErgoAiterMxfp4Experts(AiterMxfp4Experts):
    """AITER MXFP4 experts handing one unweighted GEMM2 row per route to the
    post-GEMM2 hook. For TP-only (non-EP) serving, re-shards W2 column-wise."""

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        if layer.moe_config.activation == MoEActivation.RELU2_NO_MUL and (
            _is_colshard_layer(layer.moe_config)
        ):
            from vllm._aiter_ops import rocm_aiter_ops

            tp_size = layer.moe_config.moe_parallel_config.tp_size
            logger.info_once(
                "Re-sharding Ergo W2 column-wise across TP=%d (non-EP).",
                tp_size,
            )
            num_experts = w13_weight.shape[0]
            if w13_bias is not None:
                w13_bias = w13_bias.data.to(torch.float32)
            if w2_bias is not None:
                w2_bias = w2_bias.data.to(torch.float32)

            fp4_dtype = torch.float4_e2m1fn_x2
            e8m0_dtype = torch.float8_e8m0fnu
            w13 = rocm_aiter_ops.shuffle_weight_a16w4(
                w13_weight.data.view(fp4_dtype), 16, False
            )
            w13_scale_raw = w13_weight_scale.data.view(e8m0_dtype)
            w13_scale = rocm_aiter_ops.shuffle_scale_a16w4(
                w13_scale_raw.reshape(-1, w13_scale_raw.shape[-1]),
                num_experts,
                False,
            )
            w13.is_shuffled = True

            col_w2 = ErgoColumnShardedDownWeights.from_raw_ksharded(
                w2_weight.data, w2_weight_scale.data
            )
            return (w13, col_w2.w2, w13_scale, col_w2.w2_scale, w13_bias, w2_bias)

        return AiterMxfp4Experts.prepare_mxfp4_weights(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
            activation_key,
        )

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
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        num_tokens, top_k = topk_ids.shape
        is_colshard = _is_colshard_layer(self.moe_config)
        if is_colshard and num_tokens == 0:
            return
        if not self._uses_post_gemm2_hook(num_tokens):
            return super().apply(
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
            )
        assert not apply_router_weight_on_input
        if is_colshard:
            assert self._splits_routes(hidden_states, a1q_scale, expert_tokens_meta), (
                "Ergo column-sharded W2 requires split AITER stages (BF16, unpadded)."
            )
            logger.info_once(
                "Running ReLU² MXFP4 routes as column-sharded AITER stages (non-EP)."
            )
            assert self.quant_config.w1_scale is not None
            assert self.quant_config.w2_scale is not None
            col_w2 = ErgoColumnShardedDownWeights(
                w2=w2,
                w2_scale=self.quant_config.w2_scale,
                hidden_size_full=output.shape[-1],
                inter_dim_full=w2.shape[-1] * 2,
            )
            routes = rocm_aiter_relu2_mxfp4_routes_colshard(
                hidden_states,
                w1,
                self.quant_config.w1_scale,
                col_w2,
                topk_ids,
            )
        elif self._splits_routes(hidden_states, a1q_scale, expert_tokens_meta):
            logger.info_once("Running ReLU² MXFP4 routes as split AITER stages.")
            assert self.quant_config.w1_scale is not None
            assert self.quant_config.w2_scale is not None
            routes = rocm_aiter_relu2_mxfp4_routes(
                hidden_states,
                w1,
                w2,
                self.quant_config.w1_scale,
                self.quant_config.w2_scale,
                topk_ids,
                expert_map,
            )
        else:
            # AITER's stage 2 sums the top-k routes, so run every route as its
            # own top-1 row with weight 1.
            if (
                expert_tokens_meta is not None
                and expert_tokens_meta.expert_num_tokens is not None
            ):
                expert_tokens_meta = replace(
                    expert_tokens_meta,
                    expert_num_tokens=expert_tokens_meta.expert_num_tokens * top_k,
                )
            routes = output.new_empty(num_tokens * top_k, output.shape[-1])
            super().apply(
                routes,
                hidden_states.repeat_interleave(top_k, dim=0),
                w1,
                w2,
                torch.ones_like(topk_weights, dtype=torch.float32).view(-1, 1),
                topk_ids.reshape(-1, 1),
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                False,
            )
        unfinalized = route_major_moe_output(
            routes.view(num_tokens, top_k, -1), topk_weights, topk_ids, None
        )
        if expert_map is not None:
            # AITER takes the 0/1 expert mask, not the -1/local-slot map, so
            # mark the routes to other ranks here. AITER leaves their rows zero.
            remote = expert_map[topk_ids.clamp(min=0)] == 0
            unfinalized.expanded_idx_to_permuted_idx.masked_fill_(remote, -1)
        self._run_post_gemm2_hook(unfinalized, output)

    def _splits_routes(
        self,
        hidden_states: torch.Tensor,
        a1q_scale: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
    ) -> bool:
        """Whether `rocm_aiter_relu2_mxfp4_routes` can produce the per-route
        rows without expanding the input."""
        moe = self.moe_config
        quant_config = self.quant_config
        intermediate_is_unpadded = (
            moe.intermediate_size_per_partition
            == moe.intermediate_size_per_partition_unpadded
            if moe.intermediate_pad is None
            else moe.intermediate_pad == 0
        )
        return (
            quant_config.w1_bias is None
            and quant_config.w2_bias is None
            and a1q_scale is None
            and expert_tokens_meta is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[1] == moe.hidden_dim_unpadded
            and intermediate_is_unpadded
        )


class ErgoMoE(nn.Module, WeightReloadValidator):
    """Sigmoid-routed ReLU² experts plus a tensor-parallel shared expert.
    Each expert's output is RMS-normalized with its own scale before the
    weighted sum."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        config: ErgoConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        num_experts = config.num_experts
        assert config.moe_intermediate_size is not None
        assert config.shared_intermediate_size is not None
        if not config.moe_expert_output_rms_norm:
            raise ValueError("Ergo requires moe_expert_output_rms_norm=true")
        self.hidden_size = hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.eps = config.rms_norm_eps
        parallel_config = vllm_config.parallel_config
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        enable_eplb = self.enable_eplb = parallel_config.enable_eplb
        if parallel_config.enable_elastic_ep:
            # A reconfigured experts kernel would drop the per-expert norm hook.
            raise NotImplementedError("Ergo does not support elastic EP yet.")
        self.n_logical_experts = num_experts
        self.n_redundant_experts = (
            parallel_config.eplb_config.num_redundant_experts if enable_eplb else 0
        )
        self.n_physical_experts = num_experts + self.n_redundant_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor or 1.0
        # The stock gfx9 experts run BF16 activations, the higher-precision
        # fallback of MXFP8 (`oracle.mxfp4`); the gfx1250 experts, the amd_kernels
        # routes and the monokernel run MXFP8.
        if user_activation_override("moe", vllm_config)[0] not in (
            None,
            kMxfp8Dynamic,
        ):
            raise NotImplementedError(
                "Ergo's ROCm experts run on BF16 or MXFP8 activations; "
                "quantization_config.moe.activation must be null or mxfp8."
            )
        is_prequant_experts = isinstance(
            vllm_config.quant_config, (Mxfp4Config, ModelOptMxFp8Config)
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            params_dtype=torch.bfloat16,
            prefix=f"{prefix}.gate",
        )
        self.router_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32), requires_grad=False
        )
        self.experts: MoERunner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=self.top_k,
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=True,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.experts",
            scoring_func="sigmoid",
            e_score_correction_bias=self.router_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_scale_mode=RoutedScaleMode.ROUTER,
            activation="relu2_no_mul",
            is_sequence_parallel=self.is_sequence_parallel,
            ckpt_names=("up_proj", "down_proj", None),
            router_logits_dtype=torch.float32,
            enable_eplb=enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            # The reference runs its MXFP8 and MXFP4 experts on MXFP8
            # activations.
            qat_activation_key=kMxfp8Dynamic if is_prequant_experts else None,
            # Pre-quantized experts are stored `[E, out, in]`, others `[E, in, out]`.
            is_fused_checkpoint_transposed=not is_prequant_experts,
        )
        routed_experts = self.experts.routed_experts
        # The amd_kernels MoE routes run MXFP8 activations.
        self.mxfp8_activations = (
            resolve_default_moe_activation_key(
                routed_experts.moe_config.qat_activation_key
            )
            == kMxfp8Dynamic
        )
        quant_method = routed_experts.quant_method
        if getattr(quant_method, "experts_cls", None) is AiterMxfp4Experts:
            quant_method.experts_cls = ErgoAiterMxfp4Experts
        moe_parallel = routed_experts.moe_config.moe_parallel_config
        # Without EP the experts are TP-sharded: AITER MXFP4 re-shards W2
        # column-wise (zero extra VRAM), while other backends pack partial
        # routes with the shared expert's row for a single all-reduce.
        self.tp_experts = moe_parallel.tp_size > 1
        self.use_colshard = (
            self.tp_experts
            and getattr(quant_method, "experts_cls", None) is ErgoAiterMxfp4Experts
        )
        if self.tp_experts:
            if moe_parallel.dp_size > 1 or self.is_sequence_parallel:
                raise NotImplementedError(
                    "Ergo's TP-sharded experts need DP=1 without sequence "
                    "parallelism; enable expert parallelism instead."
                )
            routed_experts.moe_config.skip_final_all_reduce = True
        self._tp_shared: torch.Tensor | None = None
        self._norm_scale_col: torch.Tensor | None = None
        self.n_local_physical_experts = routed_experts.local_num_experts
        # Logical expert of each local slot in the initial EPLB arrangement.
        physical_to_logical = EplbState.build_initial_global_physical_to_logical_map(
            num_experts, self.n_redundant_experts
        )
        expert_map = self._expert_slot_map
        local_physical = (
            range(self.n_physical_experts)
            if expert_map is None
            # Remote experts (-1) sort first, then local slots in order.
            else expert_map.argsort()[-self.n_local_physical_experts :].tolist()
        )
        local_logical = [physical_to_logical[p] for p in local_physical]
        # One row per local expert slot, on the routed experts so that EPLB
        # moves it with the expert weights.
        expert_output_norm_scale = nn.Parameter(
            torch.empty(
                self.n_local_physical_experts, hidden_size, dtype=torch.float32
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            expert_output_norm_scale,
            {
                "weight_loader": lambda param, weight: default_weight_loader(
                    param, weight[local_logical]
                )
            },
        )
        routed_experts.register_parameter(
            "expert_output_norm_scale", expert_output_norm_scale
        )
        # TP-sharded: its output is reduced before the norm, which needs
        # whole rows, together with the routes' when the experts are too.
        linear_quant_config = non_expert_linear_quant_config(vllm_config.quant_config)
        self.shared_up_proj = ColumnParallelLinear(
            hidden_size,
            config.shared_intermediate_size,
            bias=False,
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_up_proj",
        )
        self.shared_down_proj = RowParallelLinear(
            config.shared_intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=not (self.tp_experts and not self.use_colshard),
            quant_config=linear_quant_config,
            prefix=f"{prefix}.shared_down_proj",
        )
        self.shared_act_fn = ReLUSquaredActivation()
        self.shared_expert_output_norm = ErgoNormScale(hidden_size)
        # amd_kernels routes `moe_experts` / `moe_router` and `shared_ffn`,
        # set at load
        self.akr_experts: AkrExperts | None = None
        self.akr_shared: AkrRelu2Mlp | None = None
        self.akr_fused_ep: AkrFusedEp | None = None
        self.replicated_shared: ReplicatedSharedExpert | None = None
        self.akr_shared_weights = ffn_packed_weights() and ROUTES.on("shared_ffn")
        self.use_fused_ep_prefill = fused_ep_prefill_enabled(vllm_config) and ROUTES.on(
            "moe_fused_ep"
        )
        self.use_fused_ep_shared_mxfp8 = fused_ep_shared_mxfp8_enabled(vllm_config)
        self.overlap_shared = False

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, weight in weights:
            if name.startswith(("up_proj", "down_proj")):
                # Stacked `[E, ...]` routed experts and their scales.
                experts_loaded = self.experts.load_weights([(name, weight)])
                loaded.update(f"experts.{n}" for n in experts_loaded)
                continue
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)
        return loaded

    def validate_weight_reload(self) -> None:
        # The routes' weight copies are made once, and captured graphs hold them.
        if (
            self.akr_experts is not None
            or self.akr_shared is not None
            or self.akr_fused_ep is not None
        ):
            raise RuntimeError(
                "Weight reload is unsupported with the Ergo amd_kernels MoE routes; "
                'disable them with {"amd_kernels": {"enabled": false}}'
            )

    def process_weights_after_loading(self) -> None:
        quant_method = self.experts.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        hookable = (
            ErgoAiterMxfp4Experts,
            AiterTritonMxfp4Mxfp8Experts,
            AiterW4A16Experts,
            TritonExperts,
        )
        if not isinstance(experts, hookable):
            raise NotImplementedError(
                "Ergo needs an expert backend with unweighted GEMM2 rows; got "
                f"{type(experts).__name__} from {type(quant_method).__name__}."
            )
        if isinstance(experts, ErgoAiterMxfp4Experts):
            if not experts.quant_config.use_mxfp4_w4a16:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts only run on BF16 activations."
                )
            if self.use_colshard:
                tp_size = (
                    self.experts.routed_experts.moe_config.moe_parallel_config.tp_size
                )
                if self.hidden_size % tp_size != 0:
                    raise NotImplementedError(
                        f"Ergo column-sharded W2 requires hidden_size "
                        f"({self.hidden_size}) divisible by tp_size ({tp_size})."
                    )
                tp_rank = get_tensor_model_parallel_rank()
                h_local = self.hidden_size // tp_size
                scale = self.experts.routed_experts.expert_output_norm_scale
                self._norm_scale_col = scale[
                    :, tp_rank * h_local : (tp_rank + 1) * h_local
                ].contiguous()
        experts.post_gemm2_hook = self._finalize_routes
        self._prepare_amd_kernels(experts)

    def _prepare_amd_kernels(self, experts) -> None:
        if self.is_sequence_parallel:
            return
        if self.tp_experts:
            if self.use_colshard:
                if self.akr_shared_weights:
                    self.akr_shared = AkrRelu2Mlp.prepare(
                        "shared_ffn", self.shared_up_proj, self.shared_down_proj
                    )
                self.overlap_shared = ROUTES.on("shared_overlap")
            return
        if self.akr_shared_weights:
            self.akr_shared = AkrRelu2Mlp.prepare(
                "shared_ffn", self.shared_up_proj, self.shared_down_proj
            )
        run_experts = ROUTES.on("moe_experts")
        run_fused_ep = self.use_fused_ep_prefill and ROUTES.on("moe_fused_ep")
        if not (run_experts or run_fused_ep):
            return
        moe_parallel = self.experts.routed_experts.moe_config.moe_parallel_config
        if not isinstance(experts, ErgoAiterMxfp4Experts):
            reason = f"{type(experts).__name__} experts, not AITER MXFP4"
        elif not self.mxfp8_activations:
            reason = "the routed activations resolve to BF16, not MXFP8"
        elif moe_parallel.use_all2all_kernels:
            # the route takes the rank's own tokens only: no dispatch / combine
            reason = "data or context parallel experts (all-to-all dispatch)"
        elif self.enable_eplb:
            # EPLB can run without redundant experts (expert count divisible by
            # EP); the route's fixed slot map would miss its rebalancing either way.
            reason = "EPLB"
        else:
            reason = None
        if run_experts:
            self.akr_experts = AkrExperts.prepare(self, experts, reason)
            self.overlap_shared = self.akr_experts is not None and ROUTES.on(
                "shared_overlap"
            )
        if (
            run_fused_ep
            and reason is None
            and isinstance(experts, ErgoAiterMxfp4Experts)
        ):
            self.akr_fused_ep = AkrFusedEp.prepare(self, experts)
            if self.akr_fused_ep is not None:
                self.replicated_shared = ReplicatedSharedExpert.prepare(
                    self.shared_up_proj,
                    self.shared_down_proj,
                    self.shared_act_fn,
                    prefer_mxfp8=self.use_fused_ep_shared_mxfp8,
                )

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER consumes a mask, but expert RMSNorm needs the local slot IDs.
        return self.experts.routed_experts._expert_map

    def _finalize_routes(
        self, unfinalized: UnfinalizedMoEOutput, output: torch.Tensor
    ) -> None:
        routed_experts = self.experts.routed_experts
        routed = unfinalized.gemm2_permuted
        if self.use_colshard:
            finalize_colshard_routes(
                routed.view(unfinalized.topk_ids.shape[0], -1, routed.shape[-1]),
                routed_experts.expert_output_norm_scale,
                unfinalized.expert_weights,
                unfinalized.topk_ids,
                self.eps,
                output,
                norm_scale_col=self._norm_scale_col,
            )
            return
        permuted_idx: torch.Tensor | None = unfinalized.expanded_idx_to_permuted_idx
        if self.tp_experts:
            assert self._tp_shared is not None
            rows = tensor_model_parallel_all_reduce(
                pack_routes(routed, permuted_idx, self._tp_shared)
            )
            self._tp_shared = rows[-1]
            routed, permuted_idx = rows[:-1].transpose(0, 1), None
        fused_post_expert_finalize(
            routed,
            routed_experts.expert_output_norm_scale,
            unfinalized.expert_weights,
            self.eps,
            0.0,
            False,
            output,
            topk_ids=unfinalized.topk_ids,
            expert_map=self._expert_slot_map,
            permuted_idx=permuted_idx,
            round_routes=True,
        )

    def _shared_expert(self, x: torch.Tensor) -> torch.Tensor:
        """The TP-sharded shared expert before its norm, on the rows of `x`."""
        if self.akr_shared is not None and self.akr_shared.serves(x):
            shared = self._shared_partial(x)
            if self.shared_down_proj.reduce_results:
                shared = tensor_model_parallel_all_reduce(shared)
            return shared
        up, _ = self.shared_up_proj(x)
        shared, _ = self.shared_down_proj(self.shared_act_fn(up))
        return shared

    def _shared_partial(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's partial of the shared expert (before the all-reduce)."""
        mlp = self.akr_shared
        if mlp is not None and mlp.serves(x):
            # amd_kernels route `shared_ffn` (decoder relu2_mlp)
            return mlp(x)
        up, _ = self.shared_up_proj(x)
        down = self.shared_down_proj
        return down.quant_method.apply(down, self.shared_act_fn(up))

    def _routing(
        self, x: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """(rows, MXFP8 scales or None for bf16 rows, top-k weights, top-k
        global expert ids) for the `moe_experts` route."""
        akr = self.akr_experts
        assert akr is not None
        if router_logits is None:
            r = akr.route(x)
            if r is not None:
                # amd_kernels route `moe_router` (moe.expert_routing)
                return r.codes, r.scales, r.topk_weights, r.topk_ids
            router_logits, _ = self.gate(x)
        router = self.experts.router
        topk_weights, topk_ids = router.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        is_padding = get_moe_padding_mask(x.shape[0])
        if is_padding is not None and not router.masks_padding:
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        return x, None, topk_weights, topk_ids

    def _forward_amd_kernels(
        self, x: torch.Tensor, router_logits: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`forward` with the routed experts on amd_kernels (MXFP8 rows, each
        expert's output norm and the weighted top-k sum in the kernel)."""
        akr = self.akr_experts
        assert akr is not None
        stream = None
        if self.overlap_shared:
            # amd_kernels route `shared_overlap`: the shared expert's GEMMs on
            # the aux stream beside the routing and the experts; both
            # all-reduces stay on the main stream. The routed chain, the
            # critical path, is issued first: a HIP graph launch runs a fork's
            # first captured branch on the launch stream's queue.
            stream = aux_stream()
            assert stream is not None
            stream.wait_stream(torch.cuda.current_stream())
        else:
            shared = self._shared_partial(x)
        rows, scales, topk_weights, topk_ids = self._routing(x, router_logits)
        routed = akr(rows, scales, topk_weights, topk_ids, self.eps)
        if stream is not None:
            with torch.cuda.stream(stream):
                shared = self._shared_partial(x)
            torch.cuda.current_stream().wait_stream(stream)
        # The `ergo_boundary_ffn` route (model.py `defer_reductions`) reduces
        # both partials itself in its fused boundary.
        if not self.experts.routed_experts.moe_config.skip_final_all_reduce:
            routed = tensor_model_parallel_all_reduce(routed)
        if self.shared_down_proj.reduce_results:
            shared = tensor_model_parallel_all_reduce(shared)
        return routed, shared

    def _forward_fused_ep(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused-EP MoE on this rank's `sp_shard` rows: no TP collective for
        the routed experts, and none for the shared expert when it is
        replicated. Padding rows are routed like any row; their outputs are
        dropped with the stream's padding."""
        assert self.akr_fused_ep is not None
        x = x.contiguous()
        router_logits, _ = self.gate(x)
        topk_weights, topk_ids = self.experts.router.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            topk_indices_dtype=torch.int32,
        )
        routed = self.akr_fused_ep(x, topk_weights, topk_ids, self.eps)
        if self.replicated_shared is not None:
            shared = self.replicated_shared(x, self.shared_act_fn)
        else:
            shared = sp_reduce_scatter_fp32(self._shared_partial(sp_all_gather(x)))
        return routed, shared

    def forward(
        self, x: torch.Tensor, sequence_parallel: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed output and the shared expert's output before its norm,
        which the block boundary applies. With `sequence_parallel`, `x` and both
        outputs hold the current rank's `sp_shard` rows."""
        if sequence_parallel:
            if self.akr_fused_ep is not None and self.akr_fused_ep.serves(x.shape[0]):
                return self._forward_fused_ep(x)
            router_logits, _ = self.gate(x)
            router_logits = sp_all_gather(router_logits)
            x_full = sp_all_gather(x)
            if self.replicated_shared is not None:
                # every rank holds the whole shared expert: no shared collective
                shared = self.replicated_shared(x, self.shared_act_fn)
                if self.akr_experts is not None and self.akr_experts.serves(x_full):
                    rows, scales, topk_weights, topk_ids = self._routing(
                        x_full, router_logits
                    )
                    routed = self.akr_experts(
                        rows, scales, topk_weights, topk_ids, self.eps
                    )
                else:
                    routed = self.experts(
                        hidden_states=x_full, router_logits=router_logits
                    )
                return sp_reduce_scatter_fp32(routed), shared
            if self.akr_experts is not None and self.akr_experts.serves(x_full):
                routed, shared = self._forward_amd_kernels(x_full, router_logits)
            else:
                shared = self._shared_expert(x_full)
                routed = self.experts(hidden_states=x_full, router_logits=router_logits)
            return sp_reduce_scatter_fp32(routed), sp_reduce_scatter_fp32(shared)
        if self.akr_experts is not None and self.akr_experts.serves(x):
            return self._forward_amd_kernels(x)
        if self.use_colshard and self.overlap_shared and not self.is_sequence_parallel:
            stream = aux_stream()
            assert stream is not None
            stream.wait_stream(torch.cuda.current_stream())
            router_logits, _ = self.gate(x)
            routed = self.experts(hidden_states=x, router_logits=router_logits)
            with torch.cuda.stream(stream):
                shared = self._shared_partial(x)
            torch.cuda.current_stream().wait_stream(stream)
            if self.shared_down_proj.reduce_results:
                shared = tensor_model_parallel_all_reduce(shared)
            return routed, shared
        shared = self._shared_expert(x)
        # In K-sharded TP mode the hook swaps the partial shared row for the
        # reduced one; in column-sharded mode shared_down_proj reduces itself.
        pack_shared = self.tp_experts and not self.use_colshard
        self._tp_shared = shared if pack_shared else None
        num_tokens = x.shape[0]
        routed_input = sequence_parallel_chunk(x) if self.is_sequence_parallel else x
        router_logits, _ = self.gate(routed_input)
        routed = self.experts(hidden_states=routed_input, router_logits=router_logits)
        if self.is_sequence_parallel:
            routed = tensor_model_parallel_all_gather(routed, 0)[:num_tokens]
        if pack_shared:
            shared, self._tp_shared = self._tp_shared, None
        return routed, shared
