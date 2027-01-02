# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark text model for AMD ROCm GPUs."""

import functools
import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.compilation.decorators import ignore_torch_compile
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.distributed.pp_transport.copy_engine import CopyEngineUnavailable
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.linear import (
    LinearBase,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.quark.quark import QuarkConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.model_loader.reload.types import WeightReloadValidator
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    SupportsExpertReplicas,
    SupportsLoRA,
)
from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaMLP, LlamaModel
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    sequence_parallel_chunk,
)
from vllm.models.muse_spark.common.layers import (
    MulTanhSoftCap,
    MuseSparkNormPreservingResidualConnection,
    MuseSparkQKVOGateParallelLinear,
    MuseSparkResidualConnection,
    MuseSparkResidualStream,
    MuseSparkRMSNorm,
    MuseSparkRMSNormWithInputScale,
    materialize_residual_path_constants,
    norm_then_gated_residual,
)
from vllm.models.muse_spark.common.moe import MuseSparkMoEConfig, MuseSparkRouter
from vllm.models.muse_spark.common.ops.fused_qk_norm_rope_kv import (
    supports_fused_kv_insert,
)
from vllm.models.muse_spark.common.ops.fused_rmsnorm import (
    fused_norm_residual_norm_fwd,
    fused_norm_residual_norm_quant_fwd,
    fused_rmsnorm_fwd,
    supports_norm_residual_norm,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.third_party.flash_linear_attention.ops.kda import (
    rms_norm_gated,
)
from vllm.transformers_utils.configs.muse_spark import (
    MuseSparkDSparkConfig,
    MuseSparkTextConfig,
)

from . import fp8_dense
from . import ulysses_ce as uce
from . import ulysses_sp as usp
from .decode_moe import MuseSparkDecodeMoE, prequant_split_replicas
from .expert_replicas import (
    PREFILL_SPLIT_MIN_TOKENS,
    ExpertReplicaPlan,
    LayerExpertReplicas,
    attach_expert_replicas,
)
from .int8_reduce import int8_reduce_enabled
from .mono import MuseSparkMono, maybe_attach_mono
from .muse_moe_runner import (
    MuseMoERunner,
    MuseSparkAiterMxfp4Experts,
    MuseSparkAiterRouteExperts,
    MuseSparkRoutedExperts,
    packed_moe_output,
    token_sharded_moe_output,
)
from .ops import fp8_a2a
from .ops.fused_norm_expand import fused_rmsnorm_expand
from .ops.fused_qk_norm_rope_kv import rocm_fused_qk_norm_rope_kv_insert
from .ops.prefill_replicas import split_routes
from .ops.router_bf16x3 import (
    router_bf16x3_gemm,
    split_fp32_to_bf16x3,
    supports_router_bf16x3,
)

logger = init_logger(__name__)

# Below this the fp32 Triton router GEMM is at least as fast in serving.
_ROUTER_BF16X3_MIN_TOKENS = 16


def _supports_router_bf16x3_device() -> bool:
    if not current_platform.is_rocm():
        return False

    # Importing a foreign platform can reload torch extension libraries.
    from vllm.platforms.rocm import get_cdna_version

    # Tile tables exist for CDNA3 (gfx942) and CDNA4 (gfx950).
    return get_cdna_version() in (3, 4)


def _pooling_uses_default_gemm() -> bool:
    # Importing a foreign platform can reload torch extension libraries.
    from vllm.platforms.rocm import get_cdna_version

    # FYI: AITER's gfx950 split-K rows are less exact than F.linear, within tolerance.
    return get_cdna_version() in (3, 4)


def _pooling_projection(
    input_size: int,
    output_size: int,
    prefix: str,
    quant_config: QuantizationConfig | None = None,
) -> ReplicatedLinear:
    layer = ReplicatedLinear(
        input_size, output_size, bias=False, quant_config=quant_config, prefix=prefix
    )
    if not fp8_dense.use_online_fp8(layer, quant_config) and (
        not _pooling_uses_default_gemm()
    ):
        layer.quant_method = MuseSparkTorchLinearMethod()
    return layer


def token_sharded_stream_supported(vllm_config: VllmConfig) -> bool:
    """Whether the residual stream may be sharded by token across the TP ranks."""
    pc = vllm_config.parallel_config
    config = vllm_config.model_config.hf_text_config
    return (
        envs.VLLM_ROCM_MUSE_SP_MIN_TOKENS > 0
        and not isinstance(config, MuseSparkDSparkConfig)
        and (
            pc.enable_expert_parallel or envs.VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE == "bf16"
        )
        and pc.tensor_parallel_size > 1
        and pc.data_parallel_size == 1
        and pc.pipeline_parallel_size == 1
        and pc.prefill_context_parallel_size == 1
        and pc.decode_context_parallel_size == 1
        and not pc.use_sequence_parallel_moe
        and all(t == "sparse" for t in config.mlp_layer_types)
    )


class TokenShard:
    """Current TP rank's rows of a token-sharded residual stream."""

    __slots__ = ("num_tokens", "rows", "start", "world")

    def __init__(self, num_tokens: int) -> None:
        self.world = get_tensor_model_parallel_world_size()
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // self.world)
        self.start = get_tensor_model_parallel_rank() * self.rows

    def local(self, x: torch.Tensor) -> torch.Tensor:
        part = x[self.start : self.start + self.rows]
        if part.shape[0] < self.rows:
            part = torch.cat(
                [part, part.new_zeros((self.rows - part.shape[0], *part.shape[1:]))]
            )
        return part

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        return tensor_model_parallel_all_gather(x.contiguous(), 0)[: self.num_tokens]

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        pad = self.rows * self.world - x.shape[0]
        if pad:
            x = torch.cat([x, x.new_zeros((pad, *x.shape[1:]))])
        return tensor_model_parallel_reduce_scatter(x.contiguous(), 0)


class UlyssesShard(TokenShard):
    """A token-sharded step that runs Ulysses attention and gathers the MoE input as
    MXFP4 (`ulysses_sp`). `copy_engine`: the exchanges of a step that moves its
    payloads on the copy engines (`ulysses_ce`); `chain_next`: set by the model
    while the next layer can take this layer's MoE reduce-scatter in flight."""

    __slots__ = ("copy_engine", "chain_next")

    def __init__(
        self, num_tokens: int, copy_engine: "uce.CopyEngine | None" = None
    ) -> None:
        super().__init__(num_tokens)
        covered = copy_engine is not None and copy_engine.covers(num_tokens)
        self.copy_engine = copy_engine if covered else None
        self.chain_next = False


def norm_residual_then_norm(
    x: MuseSparkResidualStream,
    pre_norm: MuseSparkRMSNorm,
    *,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-norm, blend and pre-norm in one kernel; returns `(out, new_stream)`."""
    post_norm, connection = x.post_norm, x.connection
    branch, stream = x.branch, x.stream
    if (
        isinstance(connection, MuseSparkNormPreservingResidualConnection)
        and getattr(connection, "_coefficients_ready", False)
        and post_norm.supports_fused_kernel(branch)
        and pre_norm.supports_fused_kernel(stream)
        and supports_norm_residual_norm(branch, stream)
    ):
        return fused_norm_residual_norm_fwd(
            branch,
            stream,
            post_norm.weight if post_norm.has_weight else None,
            pre_norm.weight,
            post_norm.variance_epsilon,
            pre_norm.variance_epsilon,
            alpha=connection.alpha,
            beta=connection.beta,
            post_gain_center=post_norm.fused_gain_center,
            pre_gain_center=pre_norm.fused_gain_center,
            post_input_scale=(
                post_norm.applies_weight_before_norm and post_norm.has_weight
            ),
            pre_input_scale=(
                pre_norm.applies_weight_before_norm and pre_norm.has_weight
            ),
            out_dtype=out_dtype,
        )
    new_stream = norm_then_gated_residual(x)
    return pre_norm(new_stream, out_dtype=out_dtype), new_stream


def _norm_residual_norm_fp8(
    x: MuseSparkResidualStream,
    pre_norm: MuseSparkRMSNorm,
    *,
    out_dtype: torch.dtype | None,
):
    """`norm_residual_then_norm`'s fused kernel with a per-token FP8 output (and the
    `out_dtype` one if given): `(out | None, new_stream, xq, xs)`, or None where it
    does not apply.
    """
    post_norm, connection = x.post_norm, x.connection
    branch, stream = x.branch, x.stream
    if not (
        isinstance(connection, MuseSparkNormPreservingResidualConnection)
        and getattr(connection, "_coefficients_ready", False)
        and post_norm.supports_fused_kernel(branch)
        and pre_norm.supports_fused_kernel(stream)
        and supports_norm_residual_norm(branch, stream)
        and branch.dim() == 2
    ):
        return None
    return fused_norm_residual_norm_quant_fwd(
        branch,
        stream,
        post_norm.weight if post_norm.has_weight else None,
        pre_norm.weight,
        post_norm.variance_epsilon,
        pre_norm.variance_epsilon,
        alpha=connection.alpha,
        beta=connection.beta,
        post_gain_center=post_norm.fused_gain_center,
        pre_gain_center=pre_norm.fused_gain_center,
        post_input_scale=post_norm.applies_weight_before_norm and post_norm.has_weight,
        pre_input_scale=pre_norm.applies_weight_before_norm and pre_norm.has_weight,
        out_dtype=out_dtype,
    )


class MuseSparkTorchLinearMethod(UnquantizedLinearMethod):
    """Run Muse Spark's compression projections through PyTorch linear."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)


class MuseSparkMoE(nn.Module, WeightReloadValidator):
    post_norm_routed_experts_cls = MuseSparkRoutedExperts
    post_norm_runner_cls = MuseMoERunner

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_idx: int,
        prefix: str = "",
    ):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config

        self.tp_size = get_tensor_model_parallel_world_size()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_local_experts
        self.is_sequence_parallel = (
            vllm_config.parallel_config.use_sequence_parallel_moe
        )
        self.defer_reduce = (
            token_sharded_stream_supported(vllm_config)
            and vllm_config.parallel_config.enable_expert_parallel
        )

        self.ep_size = get_ep_group().device_group.size()
        self.n_routed_experts = config.num_local_experts
        self.n_logical_experts = config.num_local_experts
        parallel_config = vllm_config.parallel_config
        eplb_config = parallel_config.eplb_config
        self.enable_eplb = parallel_config.enable_eplb
        if self.enable_eplb and (
            eplb_config.use_async or eplb_config.communicator == "nixl"
        ):
            logger.warning_once(
                "Async EPLB or the NIXL communicator leaves Muse Spark rearrangements "
                "overlapping on MI300X, and serving is much slower than with EPLB "
                "off. On ROCm set --eplb-config to "
                '{"communicator":"pynccl","use_async":false}.'
            )
        self.n_redundant_experts = eplb_config.num_redundant_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.n_shared_experts = config.num_shared_experts

        self.router_dtype = torch.float32
        self.router = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            out_dtype=self.router_dtype,
            params_dtype=self.router_dtype,
            prefix=f"{prefix}.router",
        )
        self.register_buffer(
            "expert_bias",
            torch.zeros(config.num_local_experts, dtype=torch.float32),
        )
        self.layer_idx = layer_idx

        self.route_scale = config.routed_scaling_factor

        self.router_output_multiplier = config.output_multiplier
        self._router_multiplier_folded = False
        self.router.weight.weight_loader = self._load_router_weight

        self.moe_router = MuseSparkRouter(
            top_k=config.num_experts_per_tok,
            num_experts=config.num_local_experts,
            expert_bias=self.expert_bias,
            route_scale=self.route_scale,
            router_output_multiplier=self.router_output_multiplier,
            router_score_normalization="sigmoid",
            router_score_division_eps=1e-15,
        )

        hidden_size = config.moe_hidden_size
        # The checkpoint keeps these BF16, so only online quantization applies.
        online_config = fp8_dense.online_quant_config(quant_config)
        self.pooler: ReplicatedLinear | None = _pooling_projection(
            config.hidden_size, hidden_size, f"{prefix}.pooler", online_config
        )
        self.unpooler: ReplicatedLinear | None = _pooling_projection(
            hidden_size, config.hidden_size, f"{prefix}.unpooler", online_config
        )

        if self.pooler is not None:
            self.pre_expert_norm: MuseSparkRMSNorm | None = MuseSparkRMSNorm(
                hidden_size=hidden_size,
                eps=config.rms_norm_eps,
                has_weight=True,
                is_post_norm=False,
                zero_centered_gamma=True,
                post_norm_gain_center_type="one",
                residual_id=2 * layer_idx + 2,
                output_norm_gain_center_type="zero",
            )
        else:
            self.pre_expert_norm = None

        self.intermediate_size = config.moe_intermediate_size

        self.post_expert_norm: MuseSparkRMSNorm | None = MuseSparkRMSNormWithInputScale(
            hidden_size=hidden_size,
            eps=config.post_norm_eps,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
            residual_id=None,
            output_norm_gain_center_type="zero",
        )
        self.experts: nn.Module = FusedMoEFactory(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=hidden_size,
            intermediate_size=self.intermediate_size,
            renormalize=True,
            router=self.moe_router,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            is_sequence_parallel=self.is_sequence_parallel,
            enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts,
            router_logits_dtype=self.router_dtype,
            scoring_func="sigmoid",
            e_score_correction_bias=self.expert_bias,
            routed_scaling_factor=self.route_scale,
            routed_experts_cls=self.post_norm_routed_experts_cls,
            runner_cls=self.post_norm_runner_cls,
            runner_args={"post_expert_norm": self.post_expert_norm},
            moe_config_cls=MuseSparkMoEConfig,
            reduce_results=not self.defer_reduce,
        )
        self.decode_moe = MuseSparkDecodeMoE.create(self)
        # Set after weight loading when expert replicas are configured.
        self.expert_replicas: LayerExpertReplicas | None = None

    def validate_weight_reload(self) -> None:
        if self.expert_replicas is not None:
            raise RuntimeError(
                "Muse Spark expert replicas are copied once at load and cannot "
                "follow a weight reload; restart without expert_replica_config."
            )

    def _load_router_weight(
        self, param: nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        self.router.weight_loader(param, loaded_weight)
        self._router_multiplier_folded = False

    def fold_router_output_multiplier(self) -> None:
        """Fold the router output multiplier and split the bf16x3 planes."""
        if (
            not self._router_multiplier_folded
            and self.router_output_multiplier is not None
        ):
            with torch.no_grad():
                self.router.weight.mul_(self.router_output_multiplier)
            self._router_multiplier_folded = True
            self.moe_router.router_output_multiplier = None
        weight = self.router.weight.data
        if (
            _supports_router_bf16x3_device()
            and weight.dtype == torch.float32
            and supports_router_bf16x3(*weight.shape)
        ):
            planes = split_fp32_to_bf16x3(weight)
            if getattr(self, "_router_planes", None) is None:
                self._router_planes = planes
            else:
                self._router_planes.copy_(planes)

    def _router_logits(
        self, hidden_states: torch.Tensor, reduce_splits: bool = True
    ) -> torch.Tensor:
        planes = getattr(self, "_router_planes", None)
        if (
            planes is not None
            and hidden_states.shape[0] >= _ROUTER_BF16X3_MIN_TOKENS
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
        ):
            return router_bf16x3_gemm(hidden_states, planes, reduce_splits)
        router_logits, _ = self.router(hidden_states)
        return router_logits

    @functools.cached_property
    def _experts_take_expanded_input(self) -> bool:
        """Whether the experts consume one input row per route (AITER)."""
        norm = self.pre_expert_norm
        experts_cls = getattr(
            self.experts.routed_experts.quant_method, "experts_cls", None
        )
        return (
            norm is not None
            and norm.variance_size_override is None
            and isinstance(experts_cls, type)
            and issubclass(experts_cls, MuseSparkAiterRouteExperts)
        )

    def pool_projection(
        self,
        hidden_states: torch.Tensor,
        fp8_act: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """The pooler's output; an FP8 pooler takes the pre-FFN norm's per-token FP8
        rows and scales `fp8_act` when given."""
        assert self.pooler is not None
        if fp8_act is not None:
            return self.pooler(fp8_dense.fp8_input(*fp8_act, hidden_states.dtype))[0]
        return self.pooler(hidden_states)[0]

    def _pool(
        self,
        hidden_states: torch.Tensor,
        shard: TokenShard | None = None,
        fp8_act: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if self.pooler is not None:
            hidden_states = self.pool_projection(hidden_states, fp8_act)
        if self._gathers_mxfp4(shard):
            assert isinstance(shard, UlyssesShard)
            return self._gather_mxfp4(hidden_states, shard)
        if shard is not None:
            hidden_states = shard.gather(hidden_states)
        norm = self.pre_expert_norm
        if norm is None:
            return hidden_states
        if self._experts_take_expanded_input and hidden_states.is_contiguous():
            return fused_rmsnorm_expand(
                hidden_states,
                norm.weight if norm.has_weight else None,
                norm.variance_epsilon,
                norm.fused_gain_center,
                norm.applies_weight_before_norm and norm.has_weight,
                self.top_k,
            )
        return norm(hidden_states)

    def _gather_routes(
        self, hidden_states: torch.Tensor, shard: TokenShard
    ) -> torch.Tensor:
        """Route the shard's own rows and gather their top-k weights and ids (2 x
        top_k words per token) instead of the router logits (one FP32 per expert).
        The router returns the gathered routes on its next call; returns the
        stand-in router logits to pass it."""
        logits = self._router_logits(hidden_states)
        weights, ids = self.moe_router._compute_routing(
            hidden_states, logits, torch.int32
        )
        k = weights.shape[1]
        packed = usp.gather_bytes(torch.cat([weights.view(torch.int32), ids], 1), shard)
        ids = packed[:, k:].contiguous()
        replicas = self._split_replicas(shard)
        if replicas is not None:
            logger.info_once("Muse Spark MoE: prefill routes split over replicas.")
            assert replicas.split is not None
            ids = split_routes(replicas.split, ids)
        self.moe_router.set_precomputed_routes(
            packed[:, :k].contiguous().view(torch.float32), ids
        )
        return logits.new_empty(()).expand(shard.num_tokens, logits.shape[1])

    def _gathers_mxfp4(self, shard: TokenShard | None) -> bool:
        """Whether the step gathers pre-quantized MXFP4 expert inputs."""
        return (
            isinstance(shard, UlyssesShard)
            and self._experts_take_expanded_input
            and issubclass(
                self.experts.routed_experts.quant_method.experts_cls,
                MuseSparkAiterMxfp4Experts,
            )
        )

    def _split_replicas(self, shard: TokenShard) -> LayerExpertReplicas | None:
        """The expert replicas the step's routes are split over, if any (the
        same on every rank): only on steps whose pre-quantized rows take the
        native-routes experts, which run the copies. Captured routes keep their
        logical ids."""
        if (
            self.expert_replicas is None
            or self.expert_replicas.ring1
            or shard.num_tokens < PREFILL_SPLIT_MIN_TOKENS
            or self.moe_router.capture_fn is not None
            or not self._gathers_mxfp4(shard)
        ):
            return None
        routed = self.experts.routed_experts
        return prequant_split_replicas(
            self.expert_replicas,
            shard.num_tokens,
            self.top_k,
            routed.w13_weight,
            routed.moe_config.hidden_dim,
            routed.expert_map,
        )

    def _gather_mxfp4(self, pooled: torch.Tensor, shard: UlyssesShard) -> torch.Tensor:
        """Pre-expert norm and MXFP4 quantization on the token shard, then gather the
        FP4 rows and E8M0 scales. Returns a placeholder `[T, hidden]` input that
        carries them, one row per token, and the layer's expert map to the experts.
        """
        from aiter.ops.quant import per_1x32_f4_quant_hip

        assert self.pre_expert_norm is not None
        normed = self.pre_expert_norm(pooled, out_dtype=pooled.dtype).contiguous()
        a1, a1_scale = per_1x32_f4_quant_hip(normed, shuffle=False)
        placeholder = pooled.new_empty((shard.num_tokens, pooled.shape[1]))
        usp.attach_prequant(
            placeholder,
            usp.gather_bytes(a1, shard).view(torch.float4_e2m1fn_x2),
            usp.gather_bytes(a1_scale, shard).view(torch.float8_e8m0fnu),
            local_index=self.experts.routed_experts._expert_map,
            replicas=self._split_replicas(shard),
        )
        return placeholder

    def forward(
        self,
        hidden_states: torch.Tensor,
        shard: TokenShard | None = None,
        fp8_act: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]
        if self.decode_moe is not None:
            kernels = self.decode_moe.kernels(
                self, num_tokens if shard is None else shard.num_tokens
            )
            if kernels is not None:
                return self.decode_moe(self, hidden_states, kernels, shard, fp8_act)
        if self.is_sequence_parallel:
            hidden_states = sequence_parallel_chunk(hidden_states)
            fp8_act = None  # the rows were re-chunked; the pooler quantizes its own

        if shard is not None:
            router_logits = self._gather_routes(hidden_states, shard)
        else:
            router_logits = self._router_logits(hidden_states)
        hidden_states = self._pool(hidden_states, shard, fp8_act)

        if shard is not None and not self.defer_reduce:
            with token_sharded_moe_output():
                experts_out = self.experts(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                )
            experts_out = shard.local(experts_out)
        else:
            if (
                isinstance(shard, UlyssesShard)
                and shard.copy_engine is not None
                and shard.copy_engine.reduces
                and self._experts_take_expanded_input
                and not self.is_sequence_parallel
            ):
                return self._reduce_scatter_ce(hidden_states, router_logits, shard)
            experts_out = self.experts(
                hidden_states=hidden_states,
                router_logits=router_logits,
            )
            if shard is not None:
                experts_out = shard.reduce_scatter(experts_out)
            elif self.defer_reduce:
                experts_out = tensor_model_parallel_all_reduce(experts_out)
        if isinstance(shard, UlyssesShard) and usp.take_prequant(hidden_states):
            raise RuntimeError("The MoE experts did not take the MXFP4 input.")
        if self.moe_router.take_precomputed_routes() is not None:
            raise RuntimeError("The MoE router did not take the gathered routes.")

        if self.unpooler is not None:
            experts_out, _ = self.unpooler(experts_out)

        if self.is_sequence_parallel:
            experts_out = tensor_model_parallel_all_gather(experts_out, 0)
            experts_out = experts_out[:num_tokens]

        return experts_out

    def _reduce_scatter_ce(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        shard: UlyssesShard,
    ) -> "torch.Tensor | uce.PendingReduce":
        """The experts, whose finalize packs INT8 rows for the copy-engine token
        reduce-scatter (`ulysses_ce`), then the unpooler on the shard's rows; a
        `PendingReduce` for the next layer when the step chains them."""
        hidden = hidden_states.shape[1]
        send = uce.rs_send_buffer(shard, hidden)
        with packed_moe_output(send, uce.RS_GROUP):
            self.experts(hidden_states=hidden_states, router_logits=router_logits)
        if usp.take_prequant(hidden_states) is not None:
            raise RuntimeError("The MoE experts did not take the MXFP4 input.")
        if self.moe_router.take_precomputed_routes() is not None:
            raise RuntimeError("The MoE router did not take the gathered routes.")
        unpooler, dtype = self.unpooler, hidden_states.dtype
        quant = unpooler is not None and fp8_dense.is_fp8(unpooler)
        if quant and uce.chains(shard):
            assert unpooler is not None
            return uce.start_chunked_reduce(send, shard, hidden, unpooler, dtype)
        reduced = uce.reduce_scatter(send, shard, hidden, dtype, quant)
        if quant:
            assert isinstance(reduced, tuple) and unpooler is not None
            return uce.unpool_fp8(unpooler, *reduced, dtype)
        assert isinstance(reduced, torch.Tensor)
        return reduced if unpooler is None else unpooler(reduced)[0]


class MuseSparkAttention(nn.Module):
    def __init__(
        self,
        config: MuseSparkTextConfig | MuseSparkDSparkConfig,
        max_position_embeddings: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        defer_reduce: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size
        is_draft = isinstance(config, MuseSparkDSparkConfig)
        if is_draft:
            self.use_rope = config.use_rope
            self.count_backward_layer_id = self.layer_idx
            if config.every_n_layers_nope is not None:
                self.count_backward_layer_id += (
                    config.every_n_layers_nope
                    - config.num_hidden_layers % config.every_n_layers_nope
                )
                self.use_rope = self.use_rope and (
                    (config.num_hidden_layers - self.layer_idx - 1)
                    % config.every_n_layers_nope
                    != 0
                )
            rope_theta = config.rope_theta
        else:
            rope_theta = config.layer_rope_theta[self.layer_idx]
            self.use_rope = rope_theta > 0
        self.use_qk_norm = config.use_qk_norm if is_draft else True
        self.use_o_norm = config.use_attn_o_norm if is_draft else True
        self.use_o_gate = config.use_attn_o_gate if is_draft else True
        norm_affine = config.norm_affine if is_draft else True
        zero_centered_gamma = config.norm_zero_centered_gamma if is_draft else True
        gain_center_type = config.post_norm_gain_center_type if is_draft else "one"

        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qk_norm = (
            MuseSparkRMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,  # matches the training side
                is_post_norm=False,
                zero_centered_gamma=False,  # matches the training side
                post_norm_gain_center_type=gain_center_type,
            )
            if self.use_qk_norm
            else None
        )
        self.default_dtype = torch.get_default_dtype()
        self.o_norm = (
            MuseSparkRMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
                is_post_norm=False,
                zero_centered_gamma=False,
                post_norm_gain_center_type=gain_center_type,
            )
            if self.use_o_norm
            else None
        )
        self.fuse_o_norm_gate = self.use_o_norm and self.use_o_gate
        self.rms_norm_eps = config.rms_norm_eps

        self.scale_query_by = (
            (
                3.87
                if config.use_sqrt_attn_scaling
                else 43.7840518911 / math.sqrt(self.head_dim)
            )
            if is_draft
            else config.qk_scale_factor
        )
        if self.use_qk_norm:
            # Exact since RoPE is a rotation; keeps the QK-norm weightless.
            self.scaling *= self.scale_query_by

        self.pre_qkv_proj_norm = MuseSparkRMSNorm(
            hidden_size=self.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=norm_affine,
            is_post_norm=False,
            zero_centered_gamma=zero_centered_gamma,
            post_norm_gain_center_type=gain_center_type,
            residual_id=2 * self.layer_idx + 1,  # matches the reference indexing
        )

        if not self.use_o_gate:
            self.qkv_proj = QKVParallelLinear(
                hidden_size=self.hidden_size,
                head_size=self.head_dim,
                total_num_heads=self.total_num_heads,
                total_num_kv_heads=self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        else:
            self.qkv_proj = MuseSparkQKVOGateParallelLinear(
                hidden_size=self.hidden_size,
                head_size=self.head_dim,
                total_num_heads=self.total_num_heads,
                total_num_kv_heads=self.total_num_kv_heads,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
        self.defer_reduce = defer_reduce
        # Set after weight loading when Ulysses prefill is on.
        self.ulysses_weights: usp.UlyssesWeights | None = None
        self.ulysses_copy_engine = False
        self.o_proj = RowParallelLinear(
            input_size=self.total_num_heads * self.head_dim,
            output_size=self.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=not defer_reduce,
            prefix=f"{prefix}.o_proj",
        )
        if not is_draft:
            fp8_dense.use_online_fp8(self.qkv_proj, quant_config)

        # GPT-J style: rotates interleaved adjacent channel pairs.
        self.rotary_emb: RotaryEmbedding | None = None
        self.shares_rotary_emb = self.use_rope and not is_draft
        if self.shares_rotary_emb:
            self.rotary_emb = get_rope(
                head_size=self.head_dim,
                max_position=max_position_embeddings,
                is_neox_style=False,
                rope_parameters={"rope_theta": rope_theta, "rope_type": "default"},
                dtype=torch.float,
            )
        elif self.use_rope:
            self.rotary_emb = RotaryEmbedding(
                head_size=self.head_dim,
                rotary_dim=self.head_dim,
                max_position_embeddings=max_position_embeddings,
                base=rope_theta,
                is_neox_style=False,
                dtype=(
                    torch.float
                    if config.rope_use_fp32_in_outer_product
                    else self.default_dtype
                ),
            )

        sliding_window = None
        if is_draft:
            if global_attn_cfg := config.global_attn_cfg:
                sw_entry = global_attn_cfg[
                    self.count_backward_layer_id % len(global_attn_cfg)
                ]
                if isinstance(sw_entry, int) and sw_entry > 0:
                    sliding_window = sw_entry
        elif config.layer_types[self.layer_idx] == "sliding_attention":
            sliding_window = config.sliding_window

        self.use_attn_temperature_tuning = (
            is_draft
            and config.attn_temperature_tuning_floor_scale is not None
            and config.attn_temperature_tuning_q_scale_constant is not None
            and config.attn_temperature_tuning_layers == "global"
            and sliding_window is None
        )
        if self.use_attn_temperature_tuning:
            self.attn_temperature_tuning_floor_scale = (
                config.attn_temperature_tuning_floor_scale
            )
            self.attn_temperature_tuning_q_scale = (
                config.attn_temperature_tuning_q_scale_constant
            )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )

        # Needs a model-written KV cache (ROCM_AITER_FA without shuffle layout).
        self.fused_qk_norm_rope_kv_insert = (
            self.use_qk_norm
            and self.qk_norm is not None
            and not self.qk_norm.has_weight
            and not self.use_attn_temperature_tuning
            and self.head_dim in (64, 128, 256)
            and self.default_dtype in (torch.bfloat16, torch.float16)
            and supports_fused_kv_insert(self.attn)
        )
        self.attn.kv_cache_update_bypass = self.fused_qk_norm_rope_kv_insert

    @staticmethod
    def compute_attn_temperature_scale(
        positions: torch.Tensor,
        floor_scale: float,
        q_scale: float,
    ) -> torch.Tensor:
        """Query scale: 1.0 up to `floor_scale`, logarithmic above it."""
        scaling = torch.log((positions.float() + 1.0) / floor_scale) * q_scale + 1.0
        return scaling.clamp_min(1.0).unsqueeze(-1)

    def _get_attn_temperature_scale(self, positions: torch.Tensor) -> torch.Tensor:
        assert self.attn_temperature_tuning_floor_scale is not None
        assert self.attn_temperature_tuning_q_scale is not None
        return self.compute_attn_temperature_scale(
            positions,
            self.attn_temperature_tuning_floor_scale,
            self.attn_temperature_tuning_q_scale,
        )

    def _qk_norm_rope_kv_insert(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """QK-norm, temperature scale and RoPE; returns `(q, k, v, o_gate)`."""
        cos_sin_cache = None
        rotary_dim = 0
        if self.use_rope:
            assert self.rotary_emb is not None
            cos_sin_cache = self.rotary_emb.cos_sin_cache
            rotary_dim = self.rotary_emb.rotary_dim

        if self.fused_qk_norm_rope_kv_insert:
            assert not self.shares_rotary_emb or (
                cos_sin_cache is not None and cos_sin_cache.dtype == torch.float32
            ), "the shared target RoPE cache must stay fp32"
            rocm_fused_qk_norm_rope_kv_insert(
                qkv,
                positions,
                cos_sin_cache,
                self.attn.layer_name,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                rotary_dim,
                self.rms_norm_eps,
            )

        # Ulysses steps pass [q|k|v] rows without the o-gate.
        qkv_size = self.q_size + 2 * self.kv_size
        q, k, v = qkv[:, :qkv_size].split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1
        )
        og = qkv[:, qkv_size:] if self.use_o_gate and qkv.shape[1] > qkv_size else None
        if self.fused_qk_norm_rope_kv_insert:
            return q, k, v, og

        if self.qk_norm is not None:
            q = self.qk_norm(
                q.reshape(-1, self.head_dim), out_dtype=torch.float32
            ).reshape(-1, self.q_size)
            k = self.qk_norm(
                k.reshape(-1, self.head_dim), out_dtype=torch.float32
            ).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        if self.use_attn_temperature_tuning:
            q = (q * self._get_attn_temperature_scale(positions)).to(q.dtype)

        if self.rotary_emb is not None:
            # forward_cuda takes the flat layout and rotates in place.
            q, k = self.rotary_emb.forward_cuda(positions, q, k)
        return q, k, v, og

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        shard: TokenShard | None = None,
    ) -> torch.Tensor:
        """Attention over an input the caller has already normalized."""
        if isinstance(shard, UlyssesShard):
            return self.forward_ulysses(positions, hidden_states, shard)
        if shard is not None:
            hidden_states = shard.gather(hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)

        q, k, v, og = self._qk_norm_rope_kv_insert(qkv, positions)

        # Withhold k/v so the attention layer does not rewrite the KV cache.
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        return self.back(attn_output, og, shard)

    def forward_fp8(
        self,
        positions: torch.Tensor,
        xq: torch.Tensor,
        xs: torch.Tensor,
        shard: TokenShard | None = None,
    ) -> torch.Tensor:
        """`forward` on the pre-qkv norm's per-token FP8 output `xq` / `xs`, for a
        `qkv_proj` that takes FP8 input. `o_proj` stays BF16.
        """
        if isinstance(shard, UlyssesShard):
            return self.forward_ulysses(positions, (xq, xs), shard)
        if shard is not None:
            xq = usp.gather_bytes(xq, shard)
            xs = shard.gather(xs)
        qkv, _ = self.qkv_proj(fp8_dense.fp8_input(xq, xs, self.o_proj.weight.dtype))
        q, k, v, og = self._qk_norm_rope_kv_insert(qkv, positions)
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        return self.back(attn_output, og, shard)

    def build_ulysses_weights(
        self, output_only: bool = False, copy_engine: bool = False
    ) -> int:
        """Build the full FP8 weights `forward_ulysses` uses (in the `ulysses_ce`
        layout with `copy_engine`); returns the bytes they add (the aliased
        `qkv_proj` rows excluded). A weight reload refills the held copies in
        place."""
        assert self.fuse_o_norm_gate, "Ulysses attention needs the fused O-norm gate"
        held = self.ulysses_weights
        first = held is None
        if held is not None:
            output_only = held.output_only
            copy_engine = self.ulysses_copy_engine
        self.ulysses_copy_engine = copy_engine
        # A reload refills the held copy, which the aliased weight already views.
        built = usp.build_weights(
            self.qkv_proj,
            self.o_proj,
            self.q_size,
            self.kv_size,
            output_only,
            alias=first,
            ring_order=copy_engine,
        )
        if self.ulysses_weights is None:
            self.ulysses_weights = built
        else:
            self.ulysses_weights.refill(built)
        if built.qkv_gate is not None:
            return built.nbytes - self.qkv_proj.weight.nbytes
        return built.nbytes

    def forward_ulysses(
        self,
        positions: torch.Tensor,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        shard: UlyssesShard,
        qkv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Ulysses attention (see `ulysses_sp`): token-sharded input and output. `x`:
        the normed rows, or their per-token FP8 rows and scales (FP8 `qkv_proj`).
        `qkv`: the QKV exchange's result, already received (`ulysses_ce`)."""
        w = self.ulysses_weights
        assert w is not None
        logger.info_once(
            "Muse Spark Ulysses prefill active (TP world size %d, FP8 %s weights, "
            "FP8 all-to-all payloads).",
            shard.world,
            "O" if w.output_only else "QKV/O",
            scope="process",
        )
        dtype = self.o_proj.weight.dtype
        if w.output_only:
            return self.forward_ulysses_output(positions, x, shard)
        if self.ulysses_copy_engine:
            return self._forward_ulysses_ce(positions, x, shard, qkv)
        xq = x if isinstance(x, tuple) else usp.quant_rows(x)
        n = self.q_size + 2 * self.kv_size
        og = None
        if w.qkv_gate is not None:
            # One GEMM over the fused rank-major copy: per rank `[q|k|v]`, then
            # the O-gate columns.
            y = usp.gemm(xq, w.qkv_gate, dtype)
            y = y.view(y.shape[0], shard.world, n + self.q_size)
            ys = y[:, :, :n].reshape(y.shape[0], -1)
            og = y[:, :, n:].reshape(y.shape[0], -1)
            del y
        else:
            assert w.qkv is not None
            ys = usp.gemm(xq, w.qkv, dtype)
        qkv = usp.a2a_tokens_to_heads(ys, n, shard, self.head_dim)
        q, k, v, _ = self._qk_norm_rope_kv_insert(qkv, positions)
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        # Fused: the received FP8 payload goes straight to the O-norm/gate/quant.
        fused = fp8_a2a.supports_dequant_norm_gate_quant(
            self.total_num_heads, self.head_dim
        )
        exchange = usp.a2a_heads_to_tokens_packed if fused else usp.a2a_heads_to_tokens
        heads = exchange(attn_output.reshape(-1, self.q_size), shard, self.head_dim)
        if og is None:
            assert w.gate is not None
            og = usp.gemm(xq, w.gate, dtype)
        if fused:
            oq = fp8_a2a.dequant_norm_gate_quant(
                heads, shard.rows, self.q_size, self.head_dim, og, self.rms_norm_eps
            )
            return usp.gemm(oq, w.o, dtype)
        num_heads = heads.shape[1] // self.head_dim
        gated = rms_norm_gated(
            heads.view(-1, num_heads, self.head_dim),
            og.view(-1, num_heads, self.head_dim),
            None,
            None,
            "sigmoid",
            eps=self.rms_norm_eps,
        )
        return usp.gemm(usp.quant_rows(gated.reshape(heads.shape)), w.o, dtype)

    def _forward_ulysses_ce(
        self,
        positions: torch.Tensor,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        shard: UlyssesShard,
        qkv: torch.Tensor | None,
    ) -> torch.Tensor:
        """`forward_ulysses` on the copy-engine layout (`ulysses_ce`): the O-gate
        GEMM runs while the QKV or the O exchange is in flight."""
        w = self.ulysses_weights
        assert w is not None and w.qkv is not None and w.gate is not None
        dtype = self.o_proj.weight.dtype
        xq = x if isinstance(x, tuple) else usp.quant_rows(x)
        n = self.q_size + 2 * self.kv_size
        gate_w = w.gate
        og: list[torch.Tensor] = []
        if qkv is None and uce.pipelined(shard):
            qkv = uce.qkv_pipelined(xq, w.qkv, dtype, n, shard, self.head_dim)
        elif qkv is None:
            qkv = uce.tokens_to_heads(
                usp.gemm(xq, w.qkv, dtype),
                n,
                shard,
                self.head_dim,
                beside=lambda: og.append(usp.gemm(xq, gate_w, dtype)),
            )
        q, k, v, _ = self._qk_norm_rope_kv_insert(qkv, positions)
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        packed, wait = uce.heads_to_tokens_packed(
            attn_output.reshape(-1, self.q_size), shard, self.head_dim
        )
        gate = og[0] if og else usp.gemm(xq, gate_w, dtype)
        if fp8_a2a.supports_dequant_norm_gate_quant(
            self.total_num_heads, self.head_dim
        ):
            oq = fp8_a2a.dequant_norm_gate_quant(
                packed,
                shard.rows,
                self.q_size,
                self.head_dim,
                gate,
                self.rms_norm_eps,
                wait,
            )
            return usp.gemm(oq, w.o, dtype)
        heads = fp8_a2a.dequant_unpack(
            packed, shard.rows, self.q_size, self.head_dim, dtype, wait
        )
        num_heads = heads.shape[1] // self.head_dim
        gated = rms_norm_gated(
            heads.view(-1, num_heads, self.head_dim),
            gate.view(-1, num_heads, self.head_dim),
            None,
            None,
            "sigmoid",
            eps=self.rms_norm_eps,
        )
        return usp.gemm(usp.quant_rows(gated.reshape(heads.shape)), w.o, dtype)

    def forward_ulysses_output(
        self,
        positions: torch.Tensor,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        shard: UlyssesShard,
    ) -> torch.Tensor:
        """Ulysses on the output side only: the normed rows are all-gathered as FP8
        rows and projected by this rank's QKV-gate shard, the O-gate is applied to
        this rank's heads, and one all-to-all hands them to the full O copy on the
        token shard. `x`: the normed rows, or their per-token FP8 rows and scales
        (FP8 `qkv_proj`)."""
        w = self.ulysses_weights
        assert w is not None
        dtype = self.o_proj.weight.dtype
        if isinstance(x, tuple):
            xq, xs = usp.gather_bytes(x[0], shard), shard.gather(x[1])
            qkv, _ = self.qkv_proj(fp8_dense.fp8_input(xq, xs, dtype))
        else:
            xq, xs = usp.gather_rows_fp8(x, shard)
            qkv, _ = self.qkv_proj((xq.float() * xs.view(-1, 1)).to(dtype))
        q, k, v, og = self._qk_norm_rope_kv_insert(qkv, positions)
        assert og is not None
        if self.fused_qk_norm_rope_kv_insert:
            attn_output = self.attn(q, None, None)
        else:
            attn_output = self.attn(q, k, v)
        gated = rms_norm_gated(
            attn_output.reshape(-1, self.num_heads, self.head_dim),
            og.reshape(-1, self.num_heads, self.head_dim),
            None,
            None,
            "sigmoid",
            eps=self.rms_norm_eps,
        )
        heads = usp.a2a_heads_to_tokens(
            gated.reshape(-1, self.q_size), shard, self.head_dim
        )
        return usp.gemm(usp.quant_rows(heads), w.o, dtype)

    def back(
        self,
        attn_output: torch.Tensor,
        og: torch.Tensor | None,
        shard: TokenShard | None = None,
    ) -> torch.Tensor:
        """O-norm, O-gate and the output projection."""
        if self.fuse_o_norm_gate:
            assert og is not None
            attn_output = attn_output.reshape(-1, self.num_heads, self.head_dim)
            og = og.reshape(-1, self.num_heads, self.head_dim)
            attn_output = rms_norm_gated(
                attn_output,
                og,
                None,
                None,
                "sigmoid",
                eps=self.rms_norm_eps,
            )
        else:
            if self.use_o_norm:
                assert self.o_norm is not None
                attn_output = self.o_norm(attn_output.reshape(-1, self.head_dim))
                attn_output = attn_output.reshape(-1, self.num_heads, self.head_dim)
            if self.use_o_gate:
                assert og is not None
                og = og.view(-1, self.num_heads, self.head_dim)
                if attn_output.dim() == 2:
                    attn_output = attn_output.view(-1, self.num_heads, self.head_dim)
                attn_output = og.sigmoid() * attn_output

        attn_output = attn_output.view(-1, self.num_heads * self.head_dim)
        output, _ = self.o_proj(attn_output)
        if shard is not None:
            return shard.reduce_scatter(output)
        if self.defer_reduce:
            output = tensor_model_parallel_all_reduce(output)
        return output


class MuseSparkDecoderLayer(nn.Module):
    moe_cls = MuseSparkMoE

    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        is_draft = isinstance(config, MuseSparkDSparkConfig)
        norm_affine = config.norm_affine if is_draft else True
        post_norm_affine = config.post_norm_affine if is_draft else False
        zero_centered_gamma = config.norm_zero_centered_gamma if is_draft else True
        gain_center_type = config.post_norm_gain_center_type if is_draft else "one"
        output_gain_center_type = (
            config.output_norm_gain_center_type if is_draft else "zero"
        )
        learnable_scales = config.use_ffn_learnable_scales if is_draft else True
        post_norm_eps = (
            (config.rms_post_norm_eps or config.rms_norm_eps)
            if is_draft
            else config.post_norm_eps
        )

        self.layer_idx = extract_layer_index(prefix)
        self.hidden_size = config.hidden_size

        self.self_attn = MuseSparkAttention(
            config=config,
            max_position_embeddings=(
                max(
                    config.max_position_embeddings,
                    vllm_config.model_config.max_model_len,
                )
                if is_draft
                else vllm_config.model_config.max_model_len
            ),
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
            defer_reduce=token_sharded_stream_supported(vllm_config),
        )
        self.is_moe_layer = (
            (
                config.moe.is_enabled
                and config.moe.interleave_moe_layer_step > 0
                and (self.layer_idx + 1) % config.moe.interleave_moe_layer_step == 0
                and self.layer_idx >= config.moe.n_dense_layers_before_moe
            )
            if is_draft
            else config.mlp_layer_types[self.layer_idx] == "sparse"
        )
        self.pre_ffn_norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            has_weight=norm_affine,
            is_post_norm=False,
            zero_centered_gamma=zero_centered_gamma,
            post_norm_gain_center_type=gain_center_type,
            residual_id=2 * self.layer_idx + 2,
            output_norm_gain_center_type=output_gain_center_type,
        )

        if self.is_moe_layer:
            self.feed_forward = self.moe_cls(
                vllm_config=vllm_config,
                layer_idx=self.layer_idx,
                prefix=f"{prefix}.feed_forward",
            )
        else:
            self.feed_forward = LlamaMLP(
                hidden_size=self.hidden_size,
                intermediate_size=(
                    config.intermediate_size_mlp
                    if is_draft
                    else config.intermediate_size
                ),
                hidden_act="silu",
                quant_config=quant_config,
                bias=False,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_attn_norm = MuseSparkRMSNorm(
            config.hidden_size,
            eps=post_norm_eps,
            has_weight=post_norm_affine,
            is_post_norm=True,
            zero_centered_gamma=zero_centered_gamma,
            post_norm_gain_center_type=gain_center_type,
            residual_id=2 * self.layer_idx + 1,
            output_norm_gain_center_type=output_gain_center_type,
        )
        post_ffn_cls = (
            MuseSparkRMSNormWithInputScale if learnable_scales else MuseSparkRMSNorm
        )
        self.post_ffn_norm = post_ffn_cls(
            config.hidden_size,
            eps=post_norm_eps,
            has_weight=(learnable_scales if learnable_scales else post_norm_affine),
            is_post_norm=True,
            zero_centered_gamma=zero_centered_gamma,
            post_norm_gain_center_type=gain_center_type,
            residual_id=2 * self.layer_idx + 2,
            output_norm_gain_center_type=output_gain_center_type,
        )
        self.residual_dtype = config.residual_dtype if is_draft else torch.float32
        self.default_dtype = torch.get_default_dtype()

        if not is_draft or config.use_residual_gate:
            self.add_attn = MuseSparkNormPreservingResidualConnection(
                dim=config.hidden_size,
                activation="sigmoid",
                temperature=0.3 if is_draft else config.residual_gate_temperature,
                use_stream_gate=True,
                channel_wise=True,
            )
            self.add_ffn = MuseSparkNormPreservingResidualConnection(
                dim=config.hidden_size,
                activation="sigmoid",
                temperature=0.3 if is_draft else config.residual_gate_temperature,
                use_stream_gate=True,
                channel_wise=True,
            )
        else:
            self.add_attn = MuseSparkResidualConnection()
            self.add_ffn = MuseSparkResidualConnection()

    def forward(
        self,
        positions: torch.Tensor,
        x: MuseSparkResidualStream | torch.Tensor,
        shard: TokenShard | None = None,
    ) -> MuseSparkResidualStream:
        """Run attention and FFN; the FFN boundary is returned unblended.

        With `shard`, the stream holds the current rank's tokens only.
        """
        if isinstance(x, MuseSparkResidualStream) and isinstance(
            x.branch, uce.PendingReduce
        ):
            out = self._chained_boundary(positions, x, shard)
            if out is not None:
                return out
        # The preceding norms quantize the inputs of an FP8 qkv_proj and pooler
        # whose kernels take per-token FP8 rows.
        if fp8_dense.takes_fp8_input(self.self_attn.qkv_proj):
            xq, xs, stream = self._pre_attention_fp8(x)
            attn_out = self.self_attn.forward_fp8(positions, xq, xs, shard)
            return self.after_attention(stream, attn_out, shard)
        if isinstance(x, torch.Tensor):
            stream = x
            attn_input = self.self_attn.pre_qkv_proj_norm(
                stream, out_dtype=self.default_dtype
            )
        else:
            attn_input, stream = norm_residual_then_norm(
                x, self.self_attn.pre_qkv_proj_norm, out_dtype=self.default_dtype
            )
        assert stream.dtype == self.residual_dtype

        attn_out = self.self_attn(
            positions=positions, hidden_states=attn_input, shard=shard
        )
        return self.after_attention(stream, attn_out, shard)

    def _chained_boundary(
        self,
        positions: torch.Tensor,
        x: MuseSparkResidualStream,
        shard: TokenShard | None,
    ) -> MuseSparkResidualStream | None:
        """The previous layer's MoE output is a `PendingReduce`: per row half, sum
        and unpool its rows, run this layer's boundary norm with FP8 output and the
        QKV projection, and push that half's QKV rows; then attention as usual.
        Returns None, with the branch summed in place, where the fused boundary
        does not apply."""
        pending = x.branch
        assert isinstance(pending, uce.PendingReduce)
        attn = self.self_attn
        post_norm, connection, stream = x.post_norm, x.connection, x.stream
        norm = attn.pre_qkv_proj_norm
        h = pending.half
        b0 = pending.reduce(0)
        if not (
            fp8_dense.takes_fp8_input(attn.qkv_proj)
            and isinstance(shard, UlyssesShard)
            and attn.ulysses_copy_engine
            and isinstance(connection, MuseSparkNormPreservingResidualConnection)
            and getattr(connection, "_coefficients_ready", False)
            and post_norm.supports_fused_kernel(b0)
            and norm.supports_fused_kernel(stream)
            and supports_norm_residual_norm(b0, stream[:h])
            and stream.shape[0] == pending.rows
        ):
            x.branch = torch.cat([b0, pending.reduce(1)])
            return None
        logger.info_once(
            "Muse Spark Ulysses MoE reduce-scatter chained into the next layer: "
            "boundary norm and QKV projection per row half.",
            scope="process",
        )
        w = attn.ulysses_weights
        assert w is not None and w.qkv is not None
        new_stream = torch.empty_like(stream)
        xq = torch.empty(
            stream.shape, dtype=current_platform.fp8_dtype(), device=stream.device
        )
        xs = torch.empty((stream.shape[0],), dtype=torch.float32, device=stream.device)
        dtype = attn.o_proj.weight.dtype
        chunked = uce.ChunkedQKV(shard, attn.q_size + 2 * attn.kv_size, attn.head_dim)
        for c in range(2):
            rows = slice(c * h, (c + 1) * h)
            fused_norm_residual_norm_quant_fwd(
                b0 if c == 0 else pending.reduce(1),
                stream[rows],
                post_norm.weight if post_norm.has_weight else None,
                norm.weight,
                post_norm.variance_epsilon,
                norm.variance_epsilon,
                alpha=connection.alpha,
                beta=connection.beta,
                post_gain_center=post_norm.fused_gain_center,
                pre_gain_center=norm.fused_gain_center,
                post_input_scale=post_norm.applies_weight_before_norm
                and post_norm.has_weight,
                pre_input_scale=norm.applies_weight_before_norm and norm.has_weight,
                into=(new_stream[rows], xq[rows], xs[rows]),
            )
            chunked.add(c, h, usp.gemm((xq[rows], xs[rows]), w.qkv, dtype))
        qkv = chunked.finish(h, dtype)
        attn_out = attn.forward_ulysses(positions, (xq, xs), shard, qkv)
        return self.after_attention(new_stream, attn_out, shard)

    def _pre_attention_fp8(
        self, x: MuseSparkResidualStream | torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pre-qkv norm straight to per-token FP8: `(xq, xs, stream)`."""
        norm = self.self_attn.pre_qkv_proj_norm
        if isinstance(x, torch.Tensor):
            # The quantizing norm keeps a whole row in one tile.
            if (
                norm.supports_fused_kernel(x)
                and x.is_cuda
                and x.dim() == 2
                and x.shape[-1] <= 8192
            ):
                xq = torch.empty_like(x, dtype=current_platform.fp8_dtype())
                xs = x.new_empty(x.shape[0], dtype=torch.float32)
                fused_rmsnorm_fwd(
                    x,
                    norm.weight if norm.has_weight else None,
                    norm.variance_epsilon,
                    gain_center=norm.fused_gain_center,
                    input_scale=norm.applies_weight_before_norm and norm.has_weight,
                    out=xq,
                    out_scale=xs,
                )
                return xq, xs, x
            xq, xs = usp.quant_rows(norm(x, out_dtype=self.default_dtype))
            return xq, xs, x
        out = _norm_residual_norm_fp8(x, norm, out_dtype=None)
        if out is not None:
            _, stream, xq, xs = out
            return xq, xs, stream
        attn_input, stream = norm_residual_then_norm(
            x, norm, out_dtype=self.default_dtype
        )
        xq, xs = usp.quant_rows(attn_input)
        return xq, xs, stream

    def after_attention(
        self,
        stream: torch.Tensor,
        attn_out: torch.Tensor,
        shard: TokenShard | None = None,
    ) -> MuseSparkResidualStream:
        """Attention boundary and FFN; the FFN boundary is returned unblended."""
        if fp8_dense.takes_fp8_input(getattr(self.feed_forward, "pooler", None)):
            boundary = MuseSparkResidualStream(
                stream=stream,
                branch=attn_out,
                post_norm=self.post_attn_norm,
                connection=self.add_attn,
            )
            out = _norm_residual_norm_fp8(
                boundary, self.pre_ffn_norm, out_dtype=self.default_dtype
            )
            if out is not None:
                ffn_in, stream, fq, fs = out
                branch = self.feed_forward(ffn_in, shard, fp8_act=(fq, fs))
            else:
                ffn_in, stream = norm_residual_then_norm(
                    boundary, self.pre_ffn_norm, out_dtype=self.default_dtype
                )
                branch = self.feed_forward(ffn_in, shard)
            return MuseSparkResidualStream(
                stream=stream,
                branch=branch,
                post_norm=self.post_ffn_norm,
                connection=self.add_ffn,
            )
        ffn_in, stream = norm_residual_then_norm(
            MuseSparkResidualStream(
                stream=stream,
                branch=attn_out,
                post_norm=self.post_attn_norm,
                connection=self.add_attn,
            ),
            self.pre_ffn_norm,
            out_dtype=self.default_dtype,
        )
        if shard is None:
            branch = self.feed_forward(ffn_in)
        else:
            branch = self.feed_forward(ffn_in, shard)
        return MuseSparkResidualStream(
            stream=stream,
            branch=branch,
            post_norm=self.post_ffn_norm,
            connection=self.add_ffn,
        )


def _reject_online_quantized_linears(model: nn.Module) -> None:
    """Online quantization of a BF16 checkpoint may only target the routed
    experts."""
    linears = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LinearBase)
        and not isinstance(module.quant_method, UnquantizedLinearMethod)
    ]
    if linears:
        raise NotImplementedError(
            "Muse Spark on ROCm supports online quantization of BF16 "
            "checkpoints only on the routed experts; it also matched "
            f"{len(linears)} linear layers, e.g. {linears[0]}."
        )


def _drop_gate_up_stacking(base: WeightsMapper) -> WeightsMapper:
    """Keep Quark's per-expert gate/up names unstacked for `RoutedExperts`."""
    return WeightsMapper(
        orig_to_new_renaming=base.orig_to_new_renaming,
        orig_to_new_regex=base.orig_to_new_regex,
        orig_to_new_substr=base.orig_to_new_substr,
        orig_to_new_stacked={
            source: target
            for source, target in base.orig_to_new_stacked.items()
            if source not in (".gate_proj", ".up_proj")
        },
        orig_to_new_prefix=base.orig_to_new_prefix,
        orig_to_new_suffix=base.orig_to_new_suffix,
    )


# Runs uncompiled under breakable cudagraphs; drop LlamaModel's torch.compile.
@ignore_torch_compile
class MuseSparkModel(LlamaModel):
    # The aux hidden states are taken from the fp32 residual stream.
    aux_hidden_state_dtype = torch.float32
    hf_to_vllm_mapper = _drop_gate_up_stacking(LlamaModel.hf_to_vllm_mapper)

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[MuseSparkDecoderLayer] = MuseSparkDecoderLayer,
    ):
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)

        config = self.config
        if get_pp_group().is_last_rank:
            self.norm = MuseSparkRMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
                is_post_norm=False,
                has_weight=True,
                zero_centered_gamma=True,
                post_norm_gain_center_type="one",
                residual_id=-1,
            )
        else:
            self.norm = PPMissingLayer()

        self.tok_embeddings_norm = MuseSparkRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

        self.default_dtype = torch.get_default_dtype()
        self.residual_dtype = torch.float32
        self.token_shard_min_tokens = (
            envs.VLLM_ROCM_MUSE_SP_MIN_TOKENS
            if token_sharded_stream_supported(vllm_config)
            else 0
        )
        # TP-sharded experts reduce-scatter the [T, top_k, H]. Padding to a
        # multiple of TP would require copying, so shard only when they split
        # evenly.
        self.token_shard_divisor = (
            1
            if vllm_config.parallel_config.enable_expert_parallel
            else get_tensor_model_parallel_world_size()
        )

        self.fuse_across_layers = get_pp_group().world_size == 1
        self.make_empty_intermediate_tensors = self._make_empty_intermediate_tensors
        # Set after weight loading under --monokernel.
        self.mono: MuseSparkMono | None = None
        self.ulysses_prefill = usp.ulysses_prefill_enabled(
            vllm_config, self.token_shard_min_tokens
        )
        self.ulysses_output_only = self.ulysses_prefill and usp.output_only(vllm_config)
        self.ulysses_copy_engine = self.ulysses_prefill and usp.copy_engine_enabled(
            vllm_config, self.token_shard_min_tokens
        )
        # Built after weight loading (`ulysses_ce`).
        self.copy_engine: uce.CopyEngine | None = None
        if self.ulysses_prefill:
            for layer in self.layers[self.start_layer : self.end_layer]:
                usp.require_bf16_o_proj(
                    layer.self_attn.o_proj, vllm_config.quant_config
                )
                if fp8_dense.is_fp8(layer.self_attn.qkv_proj):
                    fp8_dense.require_plain_layout(layer.self_attn.qkv_proj)

    def _make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size),
                    dtype=self.residual_dtype,
                    device=device,
                ),
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        return self.tok_embeddings_norm(hidden_states, out_dtype=self.residual_dtype)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]

        num_tokens = hidden_states.shape[0]
        x: MuseSparkResidualStream | torch.Tensor = hidden_states.to(
            self.residual_dtype
        )
        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank:
            self._maybe_add_hidden_state(aux_hidden_states, self.start_layer, x, None)
        mono_out = None
        if self.mono is not None:
            mono_out = self.mono.try_forward(self, positions, x, aux_hidden_states)
        shard = None
        if (
            mono_out is None
            and self.token_shard_min_tokens
            and num_tokens >= self.token_shard_min_tokens
            and num_tokens % self.token_shard_divisor == 0
            and not torch.cuda.is_current_stream_capturing()
        ):
            shard = (
                UlyssesShard(num_tokens, self.copy_engine)
                if self.ulysses_prefill
                else TokenShard(num_tokens)
            )
            x = shard.local(x)
        for idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer] if mono_out is None else [],
            start=self.start_layer,
        ):
            if isinstance(shard, UlyssesShard):
                shard.chain_next = (
                    self.fuse_across_layers
                    and idx + 1 < self.end_layer
                    and idx + 1 not in self.aux_hidden_state_layers
                )
            x = layer(positions, x, shard)
            if not self.fuse_across_layers and isinstance(x, MuseSparkResidualStream):
                x = norm_then_gated_residual(x)
            if idx + 1 in self.aux_hidden_state_layers:
                state = (
                    norm_then_gated_residual(x)
                    if isinstance(x, MuseSparkResidualStream)
                    else x
                )
                if shard is not None:
                    state = shard.gather(state)
                aux_hidden_states.append(state)
        if mono_out is not None:
            x = mono_out

        if not get_pp_group().is_last_rank:
            assert isinstance(x, torch.Tensor)  # fuse_across_layers is off here
            return IntermediateTensors(
                {
                    "hidden_states": x,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        if isinstance(x, torch.Tensor):
            output = self.norm(x, out_dtype=self.default_dtype)
        else:
            output, _ = norm_residual_then_norm(
                x, self.norm, out_dtype=self.default_dtype
            )
        if shard is not None:
            output = shard.gather(output)
        if aux_hidden_states:
            return output, aux_hidden_states
        return output


class MuseSparkForCausalLM(
    LlamaForCausalLM, SupportsLoRA, MixtureOfExperts, SupportsExpertReplicas
):
    model_cls = MuseSparkModel
    decoder_layer_cls = MuseSparkDecoderLayer
    supported_quantization_configs: tuple[type[QuantizationConfig], ...] = (
        QuarkConfig,
        OnlineQuantizationConfig,
    )
    supported_quantization_description = (
        "Quark W8A8 FP8 or OCP-MXFP4 W4A4, or online quantization (routed "
        "experts: W4A4 'mxfp4')"
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper()

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[MuseSparkDecoderLayer] | None = None,
    ):
        config = vllm_config.model_config.hf_text_config
        gated_delta_net = getattr(config, "gated_delta_net", None)
        if gated_delta_net is not None and getattr(gated_delta_net, "enable", False):
            raise NotImplementedError(
                "Muse Spark gated_delta_net layers are not supported by the "
                "native vLLM text stack."
            )
        if vllm_config.quant_config is not None and not isinstance(
            vllm_config.quant_config, self.supported_quantization_configs
        ):
            raise NotImplementedError(
                "Muse Spark on ROCm only supports "
                f"{self.supported_quantization_description} quantized checkpoints; "
                "got quantization "
                f"{vllm_config.quant_config.get_name()!r}."
            )
        if layer_type is None:
            layer_type = self.decoder_layer_cls
        # Validated before the layers allocate anything.
        expert_replica_plan = ExpertReplicaPlan.from_vllm_config(vllm_config)

        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=layer_type)
        self.expert_replica_plan = expert_replica_plan
        if isinstance(vllm_config.quant_config, OnlineQuantizationConfig):
            _reject_online_quantized_linears(self)
        self.vllm_config = vllm_config

        # qkv_proj fuses Q+K+V+OG, so LoRA must treat it as one module.
        self.packed_modules_mapping = {  # type: ignore[misc]
            k: v for k, v in self.packed_modules_mapping.items() if k != "qkv_proj"
        }

        self.metap_output_multiplier = config.output_multiplier
        self.output_soft_cap_temp = config.final_logit_softcapping

        self.mul_tanh_soft_cap = (
            MulTanhSoftCap(
                multiplier=self.metap_output_multiplier,
                soft_cap_temp=self.output_soft_cap_temp,
            )
            if (
                self.metap_output_multiplier != 1.0
                and self.output_soft_cap_temp is not None
            )
            else None
        )

        if get_pp_group().is_last_rank:
            self.logits_processor.scale = 1.0

        self.set_moe_parameters()

    def _init_model(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
        layer_type: type[MuseSparkDecoderLayer] = MuseSparkDecoderLayer,
    ):
        return self.model_cls(
            vllm_config=vllm_config, prefix=prefix, layer_type=layer_type
        )

    def set_moe_parameters(self):
        self.moe_layers: list[nn.Module] = []
        example_moe = None
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue

            assert isinstance(layer, MuseSparkDecoderLayer)
            if isinstance(layer.feed_forward, MuseSparkMoE):
                example_moe = layer.feed_forward
                self.moe_layers.append(layer.feed_forward.experts)

        if example_moe is None:
            self.num_moe_layers = 0
            self.num_expert_groups = 0
            self.num_logical_experts = 0
            self.num_physical_experts = 0
            self.num_local_physical_experts = 0
            self.num_routed_experts = 0
            self.num_shared_experts = 0
            self.num_redundant_experts = 0
            logger.warning("No MuseSparkMoE layer found in model.layers.")
        else:
            self.num_moe_layers = len(self.moe_layers)
            self.num_expert_groups = 1
            self.num_logical_experts = example_moe.n_logical_experts
            self.num_physical_experts = example_moe.n_physical_experts
            self.num_local_physical_experts = example_moe.n_local_physical_experts
            self.num_routed_experts = example_moe.n_routed_experts
            self.num_shared_experts = example_moe.n_shared_experts
            self.num_redundant_experts = example_moe.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        assert self.num_local_physical_experts == num_local_physical_experts
        self.num_physical_experts = num_physical_experts
        self.num_local_physical_experts = num_local_physical_experts
        self.num_redundant_experts = num_physical_experts - self.num_logical_experts
        for layer in self.model.layers:
            if isinstance(layer, PPMissingLayer):
                continue

            if isinstance(layer.feed_forward, MuseSparkMoE):
                moe = layer.feed_forward
                moe.n_local_physical_experts = num_local_physical_experts
                moe.n_physical_experts = num_physical_experts
                moe.n_redundant_experts = self.num_redundant_experts
                moe.experts.update_expert_map()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.model.mono is not None:
            self.model.mono.poll_health()
        hidden_states = hidden_states.to(self.lm_head.weight.dtype)
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return self._apply_output_transform(logits)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.model.mono is not None:
            self.model.mono.poll_health()
        hidden_states = hidden_states.to(self.lm_head.weight.dtype)
        logits = self.logits_processor(self.lm_head, hidden_states, skip_gather=True)
        return self._apply_output_transform(logits)

    def _apply_output_transform(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.dtype != torch.float32:
            logits = logits.to(torch.float32)
        if self.mul_tanh_soft_cap is not None:
            return self.mul_tanh_soft_cap(logits)
        if self.metap_output_multiplier != 1.0:
            logits = logits * self.metap_output_multiplier
        if self.output_soft_cap_temp is not None:
            logits = self.output_soft_cap_temp * torch.tanh(
                logits / self.output_soft_cap_temp
            )
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def interleaved_weights() -> Iterable[tuple[str, torch.Tensor]]:
            config = self.model.config
            qk_rows = (
                config.num_attention_heads * config.head_dim,
                config.num_key_value_heads * config.head_dim,
            )
            for name, weight in weights:
                if (
                    name.startswith(
                        ("model.language_model.layers.", "model.layers.", "layers.")
                    )
                    and (".self_attn.q_proj." in name or ".self_attn.k_proj." in name)
                    and name.rsplit(".", 1)[-1].startswith("weight")
                    and weight.dim() >= 1
                    and weight.shape[0] in qk_rows
                ):
                    # HF stores Q/K rows as [even | odd] per head (NoPE too);
                    # restore interleaved pairs before TP slicing. Per-row
                    # scales move with their rows; 0-d scales stay.
                    shape = weight.shape
                    weight = (
                        weight.reshape(-1, 2, config.head_dim // 2, *shape[1:])
                        .transpose(1, 2)
                        .reshape(shape)
                    )
                yield name, weight

        loader = AutoWeightsLoader(self)
        return loader.load_weights(interleaved_weights(), mapper=self.hf_to_vllm_mapper)

    def process_weights_after_loading(self) -> None:
        n_gates = materialize_residual_path_constants(self)
        logger.info(
            "Materialized residual-path constants for %d gated residual connections",
            n_gates,
        )
        # The experts are in their kernel layout only after the per-layer
        # quant finalize, which runs between load_weights and this hook. The
        # monokernel also needs the cached coefficients and the folded router
        # weights from above.
        attach_expert_replicas(self)
        maybe_attach_mono(self)
        if self.model.ulysses_prefill:
            # Built here rather than on the first Ulysses step, so that the KV
            # cache sizing accounts for them whatever shape the profile run has.
            layers = self.model.layers[self.model.start_layer : self.model.end_layer]
            output_only = self.model.ulysses_output_only
            if self.model.ulysses_copy_engine and self.model.copy_engine is None:
                # Before the weights: they take the copy-engine layout only if the
                # engines are usable.
                attns = [layer.self_attn for layer in layers]
                try:
                    self.model.copy_engine = uce.CopyEngine(
                        self.vllm_config.scheduler_config.max_num_batched_tokens,
                        max(a.q_size + 2 * a.kv_size for a in attns),
                        max(a.q_size for a in attns),
                        attns[0].head_dim,
                        self.model.config.moe_hidden_size,
                        int8_reduce_enabled(self.vllm_config),
                    )
                except CopyEngineUnavailable as e:
                    logger.warning("Muse Spark Ulysses exchanges stay on RCCL: %s", e)
                    self.model.ulysses_copy_engine = False
            copy_engine = self.model.ulysses_copy_engine
            nbytes = sum(
                layer.self_attn.build_ulysses_weights(output_only, copy_engine)
                for layer in layers
            )
            logger.info(
                "Muse Spark Ulysses prefill: FP8 %s weights of %d layers built "
                "(%.2f GiB).",
                "O" if output_only else "QKV/O",
                len(layers),
                nbytes / 2**30,
            )


__all__ = [
    "MuseSparkAttention",
    "MuseSparkDecoderLayer",
    "MuseSparkForCausalLM",
    "MuseSparkMoE",
    "MuseSparkModel",
    "MuseSparkTorchLinearMethod",
    "norm_residual_then_norm",
]
