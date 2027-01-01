# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_dcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul, SituAndMul
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    KimiK3MergedQKVGateLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import (
    KimiGatedDeltaNetAttention as KimiLinearGatedDeltaNetAttention,
)
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    HasInnerState,
    IsHybrid,
    MixtureOfExperts,
    SupportsPP,
    SupportsReplaySSM,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.models.kimi_k3.amd import (
    akr_attnres,
    akr_final,
    akr_kda,
    akr_moe,
    akr_runtime,
    akr_switch,
    akr_target,
    sequence_parallel,
)
from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
from vllm.models.kimi_k3.amd.mega_moe import (
    K3MegaMoERoutedExperts,
    use_k3_mega_moe,
    validate_k3_mega_moe,
)
from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    specialized_decode_config,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)


# DSA indexer weight rename mapping. Specific rules must come before the
# generic ".self_attn.indexer." rule: the loop breaks on the first match.
_DSA_RENAME_PARAMS_MAPPING = [
    (".self_attn.dsa_indexer.wq_index.", ".self_attn.indexer.wq_b."),
    (".self_attn.dsa_indexer.wk_index.", ".self_attn.indexer.wk."),
    (".self_attn.dsa_indexer.wv_index.", ".self_attn.indexer.weights_proj."),
    (".self_attn.dsa_indexer.k_index_norm.", ".self_attn.indexer.k_norm."),
    # Generic fallback for already-nested indexer names
    (".self_attn.dsa_indexer.", ".self_attn.indexer."),
]


class KimiMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
        activation_situ_beta: float | None = None,
        activation_situ_linear_beta: float | None = None,
    ) -> None:
        super().__init__()

        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act == "silu":
            self.act_fn = SiluAndMul()
        elif hidden_act == "situ":
            self.act_fn = SituAndMul(
                beta=activation_situ_beta or 1.0,
                linear_beta=activation_situ_linear_beta,
            )
        else:
            raise ValueError(
                f"Unsupported activation: {hidden_act}. "
                "Only silu and situ are supported."
            )

    def get_input_quant_key(self) -> QuantKey | None:
        return get_input_quant_key(self.gate_up_proj)

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class KimiRoutedInputLinear(ReplicatedLinear):
    """Distribute large prefill projections over identical TP/DCP groups."""

    # Measured crossover on MI355X: smaller batches lose to gather overhead.
    min_sharded_tokens = 8192
    _token_group = None

    def enable_token_sharding(self) -> None:
        from vllm.platforms.rocm import on_gfx950

        config = get_current_vllm_config()
        parallel = config.parallel_config
        if (
            not on_gfx950()
            or config.lora_config is not None
            or parallel.use_ubatching
            or parallel.tensor_parallel_size != 8
            or parallel.decode_context_parallel_size not in (1, 8)
            or self.input_size != 7168
            or self.output_size != 3584
        ):
            return
        tp, dcp = get_tp_group(), get_dcp_group()
        if parallel.decode_context_parallel_size == 1:
            self._token_group = tp  # DCP1: the TP group is the same 8 ranks
        elif tp.ranks == dcp.ranks and tp.rank_in_group == dcp.rank_in_group:
            self._token_group = dcp

    def forward(self, x: torch.Tensor):
        group = self._token_group
        # Small batches keep replicated GEMM: gathering costs more than it saves.
        if (
            group is None
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[0] < self.min_sharded_tokens
        ):
            return super().forward(x)

        projected, bias = self._project_local(x)
        return group.all_gather(projected, dim=0)[: x.shape[0]], bias

    def _project_local(self, x: torch.Tensor):
        group = self._token_group
        assert group is not None
        tokens = x.shape[0]
        chunk = (tokens + group.world_size - 1) // group.world_size
        start = group.rank_in_group * chunk
        local = x[start : min(start + chunk, tokens)]
        if local.shape[0] != chunk:
            local = F.pad(local, (0, 0, 0, chunk - local.shape[0]))
        return super().forward(local)

    def forward_quantized(self, x: torch.Tensor):
        """Exchange the same MXFP4 activations consumed by the routed experts."""
        from aiter import dtypes
        from aiter.ops.quant import per_1x32_mx_quant_hip

        group = self._token_group
        assert group is not None
        projected, bias = self._project_local(x)
        assert bias is None
        values, scales = per_1x32_mx_quant_hip(
            projected, quant_dtype=dtypes.fp4x2, shuffle=False
        )
        packed = torch.cat((values.view(torch.uint8), scales.view(torch.uint8)), dim=1)
        gathered = group.all_gather(packed.view(torch.int32), dim=0)
        gathered = gathered.view(torch.uint8)[: x.shape[0]]
        split = self.output_size // 2
        values = gathered[:, :split].contiguous().view(dtypes.fp4x2)
        scales = gathered[:, split:].contiguous().view(dtypes.fp8_e8m0)
        return values, scales


class KimiRoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear | ColumnParallelLinear,
        row_sharded: bool = False,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        self.row_sharded = row_sharded

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        hidden_states, _ = self.up_proj(hidden_states)
        return hidden_states


def _apply_attn_res(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: ReplicatedLinear,
    norm: RMSNorm,
    num_valid_blocks: int,
    *,
    delta: torch.Tensor | None = None,
    output_norm: RMSNorm | None = None,
    block_write_idx: int = -1,
    quant_key: QuantKey | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | QuantizedActivation:
    fuse_quant = quant_key == kFp8DynamicTokenSym and not envs.VLLM_BATCH_INVARIANT
    result = attn_res(
        prefix_sum,
        delta,
        block_residual,
        norm.weight,
        proj.weight.squeeze(0),
        None if output_norm is None else output_norm.weight,
        num_valid_blocks,
        block_write_idx,
        norm.variance_epsilon,
        0.0 if output_norm is None else output_norm.variance_epsilon,
        quant_dtype=cast(torch.dtype, kFp8DynamicTokenSym.dtype)
        if fuse_quant
        else None,
        out=out,
    )
    if fuse_quant:
        assert isinstance(result, tuple)
        data, scale = result
        return QuantizedActivation(
            data, scale, prefix_sum.dtype, prefix_sum.shape, kFp8DynamicTokenSym
        )
    assert isinstance(result, torch.Tensor)
    return result


def _apply_attn_res_partial(
    prefix_sum: torch.Tensor | None,
    block_residual: torch.Tensor,
    proj: ReplicatedLinear,
    norm: RMSNorm,
    num_valid_blocks: int,
    *,
    partial: torch.Tensor,
    output_norm: RMSNorm | None = None,
    block_write_idx: int = -1,
    quant_key: QuantKey | None = None,
    return_prefix: bool = False,
):
    """`_apply_attn_res` with `delta` = all-reduce(`partial`) (a TP partial that was
    left un-reduced, amd_kernels norm route): one fused launch when the kernel takes the
    call, else the TP all-reduce and the stock AttnRes. `prefix_sum` None (block-write
    layer after attention): the all-reduced partial becomes the prefix. With
    `return_prefix` the result is (hidden, prefix_sum)."""
    if quant_key is None and akr_attnres.fits(
        partial,
        prefix_sum,
        block_residual,
        proj,
        norm,
        num_valid_blocks,
        output_norm=output_norm,
        block_write_idx=block_write_idx,
    ):
        hidden, prefix_out = akr_attnres.fused(
            partial,
            prefix_sum,
            block_residual,
            proj,
            norm,
            num_valid_blocks,
            output_norm=output_norm,
            block_write_idx=block_write_idx,
        )
        return (hidden, prefix_out) if return_prefix else hidden
    delta = akr_attnres.reduce(partial)
    if prefix_sum is None:
        prefix_sum, delta = delta, None
    hidden = _apply_attn_res(
        prefix_sum,
        block_residual,
        proj,
        norm,
        num_valid_blocks,
        delta=delta,
        output_norm=output_norm,
        block_write_idx=block_write_idx,
        quant_key=quant_key,
    )
    return (hidden, prefix_sum) if return_prefix else hidden


class KimiMoE(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
    ):
        super().__init__()
        hidden_size = config.hidden_size
        moe_intermediate_size = config.moe_intermediate_size
        num_experts = config.num_experts
        num_experts_per_token = config.num_experts_per_token
        assert moe_intermediate_size is not None
        assert num_experts is not None
        assert num_experts_per_token is not None
        moe_renormalize = config.moe_renormalize
        routed_expert_hidden_size = config.routed_expert_hidden_size
        self.use_latent_moe = routed_expert_hidden_size is not None
        self.moe_hidden_size = (
            routed_expert_hidden_size
            if routed_expert_hidden_size is not None
            else hidden_size
        )
        self.latent_moe_use_norm = config.latent_moe_use_norm
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_shared_experts = config.num_shared_experts
        self.layer_idx = layer_idx
        additional = get_current_vllm_config().additional_config
        requested = (
            additional.get("k31_moe_front_pair", False)
            if isinstance(additional, dict)
            else False
        )
        if type(requested) is not bool:
            raise ValueError("k31_moe_front_pair must be a boolean")
        self._front_pair_requested = requested
        self._front_pair_enabled = False
        self.register_buffer("_front_pair_weight", None, persistent=False)
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(
            config, "min_moe_intermediate_per_partition", 256
        )
        if self.tp_size > 1:
            moe_intermediate_per_partition = moe_intermediate_size // self.tp_size
            if moe_intermediate_per_partition < min_moe_intermediate_per_partition:
                self.padded_moe_intermediate_size = (
                    min_moe_intermediate_per_partition * self.tp_size
                )
        activation_situ_beta = (
            config.activation_situ_beta if config.hidden_act == "situ" else None
        )
        activation_situ_linear_beta = (
            config.activation_situ_linear_beta if config.hidden_act == "situ" else None
        )

        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        # Preserve FP32 checkpoint values and match FP32 router logits.
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32)
        )

        if self.num_shared_experts is not None:
            shared_intermediate_size = moe_intermediate_size * self.num_shared_experts
            self.shared_experts: KimiMLP | None = KimiMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
                activation_situ_beta=activation_situ_beta,
                activation_situ_linear_beta=activation_situ_linear_beta,
            )
        else:
            self.shared_experts = None

        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | ColumnParallelLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            # The checkpoint stores this projection in BF16; only an explicit
            # online quantization config may change its weight precision.
            down_quant_config = quant_config
            if quant_config is not None and quant_config.get_name() != "online":
                down_quant_config = quant_config.online_quantization_config
            input_linear = (
                KimiRoutedInputLinear
                if getattr(config, "dsa_config", None) is not None
                else ReplicatedLinear
            )
            self.routed_expert_down_proj = input_linear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=down_quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            shard_up_proj = (
                self.tp_size > 1
                and hidden_size % self.tp_size == 0
                and self.num_shared_experts is not None
                and self.routed_scaling_factor == 1.0
            )
            if shard_up_proj:
                # gather_output is a fallback restoring the full hidden dim for
                # the unfused tail. The fused tail reads from .weight directly
                # so it is not triggered
                self.routed_expert_up_proj = ColumnParallelLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    gather_output=True,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            else:
                self.routed_expert_up_proj = ReplicatedLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.routed_expert_up_proj",
                )
            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm,
                self.routed_expert_up_proj,
                row_sharded=shard_up_proj,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None
        if self.use_latent_moe and self.shared_experts is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.runtime.wide import (
                lay_out_front,
            )

            # the specialized decode's wide launch reads the router, latent down
            # and shared gate_up weights as one tensor
            lay_out_front(get_current_vllm_config(), self)

        # --moe-backend aiter_mega_moe (P/D prefill node): EP over the TP
        # group through AITER MegaMoEV2 for the routed experts only.
        routed_experts_cls = None
        if self.use_latent_moe and use_k3_mega_moe():
            validate_k3_mega_moe(get_current_vllm_config())
            routed_experts_cls = K3MegaMoERoutedExperts
        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self.padded_moe_intermediate_size,
            activation=config.hidden_act,
            activation_situ_beta=activation_situ_beta,
            activation_situ_linear_beta=activation_situ_linear_beta,
            renormalize=moe_renormalize,
            quant_config=quant_config,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.moe_router_activation_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            routed_input_transform=self.routed_expert_down_proj,
            routed_output_transform=self.routed_output_transform,
            runner_cls=ROCmLatentMoERunner if self.use_latent_moe else None,
            routed_experts_cls=routed_experts_cls,
        )
        # amd_kernels moe/gemm routes (akr_moe): the decode chain of this layer
        self._akr_moe = self.use_latent_moe and akr_moe.setup(self, config)
        self._akr_state = None
        moe_parallel = self.experts.moe_config.moe_parallel_config
        if (
            isinstance(self.routed_expert_down_proj, KimiRoutedInputLinear)
            and not moe_parallel.is_sequence_parallel
            and moe_parallel.dp_size
            == moe_parallel.pcp_size
            == moe_parallel.ep_size
            == 1
        ):
            # The sharded path adds an all_gather, so all ranks must take it or none.
            self.routed_expert_down_proj.enable_token_sharding()
        if self.padded_moe_intermediate_size != moe_intermediate_size:
            w13_weight = getattr(self.experts, "w13_weight", None)
            if w13_weight is None:
                w13_weight = self.experts.w13_weight_packed
            w2_weight = getattr(self.experts, "w2_weight", None)
            if w2_weight is None:
                w2_weight = self.experts.w2_weight_packed
            w13_weight.data.zero_()
            w2_weight.data.zero_()
            self.experts.moe_config.intermediate_size_per_partition_unpadded = (
                moe_intermediate_size // self.tp_size
            )

    def prepare_front_pair(self) -> None:
        self._front_pair_enabled = False
        if not self._front_pair_requested:
            return
        from vllm.models.kimi_k3.amd.ops.moe_front import prepare_front_pair

        self._front_pair_enabled = prepare_front_pair(self)
        logger.info_once("K3 MoE front pair enabled=%s", self._front_pair_enabled)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        if (
            not self._front_pair_enabled
            and self._akr_state is not None
            and akr_moe.eligible(self, hidden_states)
        ):
            return akr_moe.forward(self, hidden_states).view(num_tokens, hidden_size)
        if self._front_pair_enabled:
            router_logits, routed_input = torch.ops.vllm.k3_moe_front_pair(
                hidden_states, self._front_pair_weight, self.gate.output_size
            )
            final_hidden_states = self.experts(
                hidden_states=routed_input,
                router_logits=router_logits,
                shared_experts_input=hidden_states,
            )
        else:
            router_logits, _ = self.gate(hidden_states)
            final_hidden_states = self.experts(
                hidden_states=hidden_states, router_logits=router_logits
            )
        return final_hidden_states.view(num_tokens, hidden_size)


class KimiMLAAttention(nn.Module):
    """Main reference: DeepseekV2 vllm Implementation."""

    def __init__(
        self,
        config: KimiLinearConfig,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        use_nope: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        **kwargs,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = num_heads // tp_size
        self.scaling = self.qk_head_dim**-0.5
        self.use_nope = use_nope
        assert self.use_nope is True
        assert num_heads % tp_size == 0
        self.use_output_gate = config.mla_use_output_gate
        if self.q_lora_rank is not None and self.use_output_gate:
            self.fused_qkv_a_proj = KimiK3MergedQKVGateLinear(
                hidden_size=self.hidden_size,
                q_lora_rank=self.q_lora_rank,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                total_num_heads=num_heads,
                v_head_dim=self.v_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
            )
        elif self.q_lora_rank is not None:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.fused_qkv_a_proj",
                disable_tp=True,
            )
        else:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa",
            )
        if self.q_lora_rank is not None:
            self.q_a_layernorm = RMSNorm(
                self.q_lora_rank,
                eps=config.rms_norm_eps,
            )
            self.q_b_proj = ColumnParallelLinear(
                self.q_lora_rank,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_b_proj",
            )
        else:
            self.q_proj = ColumnParallelLinear(
                self.hidden_size,
                self.num_heads * self.qk_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        self.kv_a_layernorm = RMSNorm(
            self.kv_lora_rank,
            eps=config.rms_norm_eps,
        )
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        if self.use_output_gate and self.q_lora_rank is None:
            projection_size = self.num_heads * self.v_head_dim
            self.g_proj = ColumnParallelLinear(
                self.hidden_size,
                projection_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.g_proj",
            )

        # TODO: Remove this mypy workaround once the K3 PR is fully merged.
        mla_modules = MLAModules(  # type: ignore[call-arg]
            kv_a_layernorm=self.kv_a_layernorm,
            kv_b_proj=self.kv_b_proj,
            rotary_emb=None,
            o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj
            if self.q_lora_rank is not None
            else None,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa
            if self.q_lora_rank is None
            else None,
            q_a_layernorm=self.q_a_layernorm if self.q_lora_rank is not None else None,
            q_b_proj=self.q_b_proj if self.q_lora_rank is not None else None,
            q_proj=self.q_proj if self.q_lora_rank is None else None,
            indexer=None,
            is_sparse=False,
            topk_indices_buffer=None,
            g_proj=getattr(self, "g_proj", None),
        )
        self.mla_attn = KimiK3MultiHeadLatentAttentionWrapper(
            self.hidden_size,
            self.num_local_heads,
            self.scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            mla_modules,
            cache_config,
            quant_config,
            prefix,
        )

    def get_input_quant_key(self) -> QuantKey | None:
        return self.mla_attn.get_input_quant_key()

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        return self.mla_attn(positions, hidden_states)


class KimiDecoderLayer(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])

        self.is_moe = config.is_moe
        layer_idx = self.layer_idx
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        if config.is_kda_layer(layer_idx):
            # Kimi-K3 sets use_full_rank_gate and uses the ROCm-specific K3 KDA
            # layer; Kimi-Linear keeps the shared low-rank-gate implementation.
            kda_config = config.linear_attn_config
            assert kda_config is not None
            if kda_config.get("use_full_rank_gate", False):
                self.self_attn = KimiK3DeltaAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
            else:
                self.self_attn = KimiLinearGatedDeltaNetAttention(
                    config,
                    vllm_config,
                    prefix=f"{prefix}.self_attn",
                )
        else:
            qk_nope_head_dim = config.qk_nope_head_dim
            qk_rope_head_dim = config.qk_rope_head_dim
            v_head_dim = config.v_head_dim
            kv_lora_rank = config.kv_lora_rank
            mla_use_nope = config.mla_use_nope
            assert qk_nope_head_dim is not None
            assert qk_rope_head_dim is not None
            assert v_head_dim is not None
            assert kv_lora_rank is not None
            assert mla_use_nope, "Kimi-K3 MLA (MultiHeadLatentAttention) is NoPE-only"
            if config.is_dsa_layer(layer_idx):
                self.self_attn = KimiK3DSAAttention(
                    config=config,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    cache_config=cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.self_attn",
                    topk_indices_buffer=topk_indices_buffer,
                )
            else:
                self.self_attn = KimiMLAAttention(
                    layer_idx=layer_idx,
                    hidden_size=self.hidden_size,
                    num_heads=config.num_attention_heads,
                    quant_config=quant_config,
                    cache_config=cache_config,
                    model_config=model_config,
                    prefix=f"{prefix}.self_attn",
                    config=config,
                    qk_nope_head_dim=qk_nope_head_dim,
                    qk_rope_head_dim=qk_rope_head_dim,
                    v_head_dim=v_head_dim,
                    q_lora_rank=config.q_lora_rank,
                    kv_lora_rank=kv_lora_rank,
                    use_nope=mla_use_nope,
                )

        if (
            self.is_moe
            and config.num_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        ):
            self.block_sparse_moe = KimiMoE(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
                layer_idx=layer_idx,
            )
            self.mlp = self.block_sparse_moe
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # amd_kernels norm route (akr_attnres): the attention o_proj output / the MoE
        # output stay TP partials and the next fused all-reduce + AttnRes sums them. Set
        # by KimiLinearForCausalLM.process_weights_after_loading (_akr_setup_deferral).
        self._akr_attn_deferred = False  # self_attn.o_proj returns a TP partial
        self._akr_mlp_deferred = False  # self.mlp returns a TP partial
        # the incoming prefix_delta is a TP partial (the load-time chain; the model
        # loop passes it per step as `prev_partial`, kernels in between)
        self._akr_prev_deferred = False
        attn_res_block_size = config.attn_res_block_size
        self.use_attn_residuals = attn_res_block_size is not None
        if attn_res_block_size is not None:
            self.attn_res_block_size = attn_res_block_size
            self.is_block_write_layer = layer_idx % self.attn_res_block_size == 0
            self.block_write_idx = layer_idx // self.attn_res_block_size
            self.prev_valid_blocks = cdiv(layer_idx, self.attn_res_block_size)
            self.self_attention_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.self_attention_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.self_attention_res_proj",
            )
            self.mlp_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=None,
                prefix=f"{prefix}.mlp_res_proj",
            )

    def _run_self_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | QuantizedActivation,
    ) -> torch.Tensor:
        return self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        prefix_delta: torch.Tensor | None = None,
        *,
        prev_partial: bool = False,
        defer_out: bool = False,
        **kwargs,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """`prev_partial`: `prefix_delta` is a TP partial (akr_attnres). `defer_out`:
        the returned delta may be a TP partial (when `_akr_mlp_deferred`). The
        defaults take and return the reduced delta: the model loop passes both."""
        if self.use_attn_residuals:
            assert residual is not None
            return self.forward_attn_residual(
                positions,
                hidden_states,
                residual,
                prefix_delta,
                prev_partial=prev_partial,
                defer_out=defer_out,
            )

        assert prefix_delta is None
        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self._run_self_attn(positions, hidden_states)

        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

    def forward_attn_residual(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        prefix_delta: torch.Tensor | None,
        prev_partial: bool | None = None,
        defer_out: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """See `forward`. None: the layer's load-time flags (`_akr_prev_deferred`,
        and the MoE partial returned when `_akr_mlp_deferred`)."""
        if prev_partial is None:
            prev_partial = self._akr_prev_deferred
        prefix_sum = hidden_states
        attention_quant_key = (
            self.self_attn.get_input_quant_key()
            if isinstance(self.self_attn, (KimiK3DeltaAttention, KimiMLAAttention))
            else None
        )
        pre_attn_args = (
            prefix_sum,
            block_residual,
            self.self_attention_res_proj,
            self.self_attention_res_norm,
            self.prev_valid_blocks,
        )
        pre_attn_kwargs: dict[str, Any] = dict(
            output_norm=self.input_layernorm,
            block_write_idx=(self.block_write_idx if self.is_block_write_layer else -1),
            quant_key=attention_quant_key,
        )
        if prev_partial and prefix_delta is not None:
            # prefix_delta is the previous layer's TP partial
            hidden_states = _apply_attn_res_partial(
                *pre_attn_args, partial=prefix_delta, **pre_attn_kwargs
            )
        else:
            hidden_states = _apply_attn_res(
                *pre_attn_args, delta=prefix_delta, **pre_attn_kwargs
            )

        if self.is_block_write_layer:
            prefix_sum = None

        hidden_states = self._run_self_attn(positions, hidden_states)

        mlp_valid_blocks = self.prev_valid_blocks + (
            1 if self.is_block_write_layer else 0
        )
        mlp_quant_key = (
            self.mlp.get_input_quant_key() if isinstance(self.mlp, KimiMLP) else None
        )
        if self._akr_attn_deferred:
            # hidden_states is the o_proj TP partial
            hidden_states, prefix_sum = _apply_attn_res_partial(
                prefix_sum,
                block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                mlp_valid_blocks,
                partial=hidden_states,
                output_norm=self.post_attention_layernorm,
                quant_key=mlp_quant_key,
                return_prefix=True,
            )
        else:
            if prefix_sum is None:
                prefix_sum = hidden_states
                prefix_delta = None
            else:
                prefix_delta = hidden_states
            hidden_states = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                mlp_valid_blocks,
                delta=prefix_delta,
                output_norm=self.post_attention_layernorm,
                quant_key=mlp_quant_key,
            )

        hidden_states = self.mlp(hidden_states)
        if self._akr_mlp_deferred and defer_out is False:
            # the caller takes the reduced sum: the all-reduce the MoE skipped
            hidden_states = akr_attnres.reduce(hidden_states)
        return prefix_sum, block_residual, hidden_states


class KimiLinearModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_text_config
        self.config = config

        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Single model-level top-k buffer shared by all DSA layers; required
        # by KimiK3DSAAttention.
        self.topk_indices_buffer: torch.Tensor | None = None
        if config.dsa_config is not None and any(
            config.is_dsa_layer(layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ):
            topk_buffer_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.topk_indices_buffer = torch.empty(
                (
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.dsa_config.index_topk,
                ),
                dtype=torch.int32,
                device=topk_buffer_device,
            )

        def get_layer(prefix: str):
            return KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                topk_indices_buffer=self.topk_indices_buffer,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=f"{prefix}.layers",
        )

        if config.dsa_config is not None:
            # A DSA layer silently built as dense MLA would be invisible in
            # outputs; check the wiring matches dsa_config.
            n_dsa_built = sum(
                isinstance(layer.self_attn, KimiK3DSAAttention)
                for layer in self.layers[self.start_layer : self.end_layer]
            )
            n_dsa_expected = sum(
                config.is_dsa_layer(layer_idx)
                for layer_idx in range(self.start_layer, self.end_layer)
            )
            assert n_dsa_built == n_dsa_expected, (
                f"DSA wiring broken: built {n_dsa_built} DSA attention layers "
                f"but dsa_config expects {n_dsa_expected}."
            )

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = RMSNorm(
                    config.hidden_size, eps=config.rms_norm_eps
                )
                self.output_attn_res_proj = ReplicatedLinear(
                    config.hidden_size,
                    1,
                    bias=False,
                    quant_config=None,
                    prefix=f"{prefix}.output_attn_res_proj",
                )
        else:
            self.norm = PPMissingLayer()
            if config.attn_res_block_size is not None:
                self.output_attn_res_norm = PPMissingLayer()
                self.output_attn_res_proj = PPMissingLayer()

        world_size = get_tensor_model_parallel_world_size()
        assert config.num_attention_heads % world_size == 0, (
            "num_attention_heads must be divisible by world_size"
        )

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        residual_shape: tuple[int, ...] = (batch_size, self.config.hidden_size)
        if self.config.attn_res_block_size is not None:
            residual_shape = (
                batch_size,
                cdiv(self.start_layer, self.config.attn_res_block_size),
                self.config.hidden_size,
            )
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, self.config.hidden_size), dtype=dtype, device=device
                ),
                "residual": torch.zeros(residual_shape, dtype=dtype, device=device),
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _maybe_add_hidden_state(
        self,
        aux_hidden_states: list[torch.Tensor],
        layer_idx: int,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        if self.config.attn_res_block_size is not None:
            # attn-res `residual` is a block-state bank, not an additive
            # residual; None makes the mixin capture the prefix sum directly.
            residual = None
        return super()._maybe_add_hidden_state(
            aux_hidden_states, layer_idx, hidden_states, residual
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        step=None,  # specialized_decode's plan
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        num_tokens = (
            inputs_embeds.shape[0]
            if inputs_embeds is not None
            else (input_ids.shape[0] if input_ids is not None else 0)
        )
        if sequence_parallel.eligible(self, num_tokens, intermediate_tensors, step):
            return sequence_parallel.forward(self, input_ids, positions, inputs_embeds)

        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            elif step is not None and input_ids is not None:
                hidden_states, step = step.embed(self, input_ids)
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states = self._maybe_add_hidden_state(
            [], self.start_layer, hidden_states, residual
        )

        if self.config.attn_res_block_size is None:
            for layer_idx, layer in enumerate(
                self.layers[self.start_layer : self.end_layer],
                start=self.start_layer,
            ):
                hidden_states, residual = layer(
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                )
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, hidden_states, residual
                )

            if not get_pp_group().is_last_rank:
                return IntermediateTensors(
                    {"hidden_states": hidden_states, "residual": residual}
                )

            # NOTE: the final norm is applied in compute_logits instead of here.
            if residual is not None:
                hidden_states = hidden_states + residual
            if aux_hidden_states:
                return hidden_states, aux_hidden_states
            return hidden_states

        outputs = None
        if step is not None:
            from vllm.models.kimi_k3.amd.specialized_decode.levers.runner import (
                target_output_buffers,
            )

            outputs = target_output_buffers(
                hidden_states, len(self.aux_hidden_state_layers)
            )

        attn_res_block_num = cdiv(self.end_layer, self.config.attn_res_block_size)
        block_residual = hidden_states.new_empty(
            hidden_states.size(0), attn_res_block_num, hidden_states.size(1)
        )
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual
        prefix_delta = None
        # prefix_delta is a TP partial: the vLLM layer before left its MoE all-reduce
        # to the next fused all-reduce + AttnRes (akr_attnres). Decided per step: a
        # specialized decode kernel (`step.layer`) takes and returns the reduced delta.
        partial = False

        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            kernel = step.layer(layer_idx) if step is not None else None
            if kernel is not None:
                if partial:
                    prefix_delta = akr_attnres.reduce(prefix_delta)
                    partial = False
                hidden_states, residual, prefix_delta = kernel(
                    positions, hidden_states, residual, prefix_delta
                )
            else:
                hidden_states, residual, prefix_delta = layer(
                    positions,
                    hidden_states,
                    residual,
                    prefix_delta,
                    prev_partial=partial,
                    defer_out=True,
                )
                partial = layer._akr_mlp_deferred
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                delta = akr_attnres.reduce(prefix_delta) if partial else prefix_delta
                if kernel is not None and not isinstance(delta, torch.Tensor):
                    # Reserve this snapshot now. The adjacent KDA run writes
                    # the rounded prefix as it consumes the pending FINAL.
                    aux = (
                        torch.empty_like(hidden_states)
                        if outputs is None
                        else outputs[1][len(aux_hidden_states)]
                    )
                    if layer_idx == 91 and hasattr(delta, "with_context"):
                        prefix_delta = delta.with_context(
                            self, step, outputs, hidden_states, aux, aux_hidden_states
                        )
                    else:
                        prefix_delta = delta.with_snapshot(hidden_states, aux)
                elif outputs is None:
                    aux = hidden_states + delta
                else:
                    # This prefix is a snapshot, never a residual input.
                    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                        context_cat,
                    )

                    aux = outputs[1][len(aux_hidden_states)]
                    if (
                        layer_idx != 91
                        or kernel is None
                        or not context_cat.pack_snapshot(
                            self,
                            step,
                            outputs,
                            hidden_states,
                            delta,
                            residual,
                            aux_hidden_states,
                        )
                    ):
                        torch.add(hidden_states, delta, out=aux)
                self._maybe_add_hidden_state(
                    aux_hidden_states, layer_idx + 1, aux, residual
                )

        last_deferred = partial
        if not get_pp_group().is_last_rank:
            hidden_states = hidden_states + (
                akr_attnres.reduce(prefix_delta) if last_deferred else prefix_delta
            )
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        final_args = (
            hidden_states,
            residual,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            attn_res_block_num,
        )
        if last_deferred:
            # amd_kernels ATTNRES_AR (kdamoe): the last layer's TP partial is reduced
            # by the fused all-reduce + AttnRes kernel (it owns the last-layer path)
            # (FINALNORM also on: the same kernel applies the final norm, keeping
            # FINALNORM's "forward returns normed hidden states" contract)
            hidden_states = _apply_attn_res_partial(
                *final_args,
                partial=prefix_delta,
                output_norm=self.norm if akr_final.applied(self) else None,
            )
        elif akr_final.applied(self):
            # amd_kernels FINALNORM: attn_res + the final norm in one launch
            hidden_states = akr_final.final_hidden(
                self,
                lambda: _apply_attn_res(*final_args, delta=prefix_delta),
                hidden_states,
                residual,
                prefix_delta,
                attn_res_block_num,
            )
        else:
            out = outputs[0] if outputs is not None else None
            fused = None
            if step is not None:
                from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                    context_cat,
                )

                fused = context_cat.finish(
                    hidden_states,
                    prefix_delta,
                    residual,
                    self.output_attn_res_norm.weight,
                    self.output_attn_res_proj.weight.squeeze(0),
                    out,
                    aux_hidden_states,
                    attn_res_block_num,
                    self.output_attn_res_norm.variance_epsilon,
                )
            if fused is None:
                fused = _apply_attn_res(*final_args, delta=prefix_delta, out=out)
            hidden_states = fused
        # NOTE: the final norm is applied in compute_logits instead of here
        # (unless akr_final.applied).
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(
        self,
        weights: Iterable[
            tuple[str, torch.Tensor] | tuple[str, torch.Tensor, dict[str, Any]]
        ],
    ) -> set[str]:
        kda_config = self.config.linear_attn_config
        use_full_rank_gate = bool(
            kda_config and kda_config.get("use_full_rank_gate", False)
        )
        beta_shard_id = 5 if use_full_rank_gate else 3
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".in_proj_qkvgfab", ".q_proj", 0),
            (".in_proj_qkvgfab", ".k_proj", 1),
            (".in_proj_qkvgfab", ".v_proj", 2),
            (".in_proj_qkvgfab", ".b_proj", beta_shard_id),
            (".in_proj_qkvgfab", ".f_a_proj", 4),
            (".conv1d", ".q_conv1d", 0),
            (".conv1d", ".k_conv1d", 1),
            (".conv1d", ".v_conv1d", 2),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        if use_full_rank_gate:
            stacked_params_mapping.append((".in_proj_qkvgfab", ".g_proj", 3))
        if getattr(self.config, "q_lora_rank", None) is not None:
            stacked_params_mapping += [
                (".fused_qkv_a_proj", ".q_a_proj", 0),
                (".fused_qkv_a_proj", ".kv_a_proj_with_mqa", 1),
            ]
            if self.config.mla_use_output_gate:
                stacked_params_mapping.append((".fused_qkv_a_proj", ".g_proj", 2))
        if self.config.is_moe:
            # Params for weights, fp8 weight scales, fp8 activation scales
            # (param_name, weight_name, expert_id, shard_id)
            expert_params_mapping = fused_moe_make_expert_params_mapping(
                self,
                ckpt_gate_proj_name="w1",
                ckpt_down_proj_name="w2",
                ckpt_up_proj_name="w3",
                num_experts=self.config.num_experts,
            )
        else:
            expert_params_mapping = []
        params_dict = dict(self.named_parameters())
        # Under the MXFP4 quant interface the routed experts register unpacked
        # params (``w13_weight``), while the compressed-tensors checkpoint names
        # them ``.weight_packed``. Rebind so the expert mapping resolves; scales
        # already share the ``.weight_scale`` suffix.
        experts_unpacked = not any(n.endswith("w13_weight_packed") for n in params_dict)
        loaded_params: set[str] = set()
        for args in weights:
            name, loaded_weight = args[0], args[1]
            kwargs: dict[str, Any] = args[2] if len(args) > 2 else {}
            if "rotary_emb.inv_freq" in name:
                continue
            if experts_unpacked and name.endswith(".weight_packed"):
                name = name.replace(".weight_packed", ".weight")

            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                # DSA keeps its output gate separate from the fused Q/KV.
                if weight_name == ".g_proj" and name in params_dict:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name_mapped = name.replace(weight_name, param_name)
                # Packed projections are only present on compatible layers.
                if name_mapped not in params_dict:
                    continue
                name = name_mapped
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for (
                    expert_param_name,
                    expert_weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if expert_weight_name not in name:
                        continue
                    name = name.replace(expert_weight_name, expert_param_name)
                    if is_pp_missing_parameter(name, self):
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        expert_id=expert_id,
                        shard_id=expert_shard_id,
                    )
                    break
                else:
                    if self.config.dsa_config is not None:
                        for param_name, weight_name in _DSA_RENAME_PARAMS_MAPPING:
                            if weight_name in name:
                                name = name.replace(weight_name, param_name)
                                break
                    # The bf16 indexer projections (wk/wv) cannot take an fp8
                    # checkpoint weight: default_weight_loader would cast it
                    # and silently drop the companion weight_scale_inv. (Only
                    # wq_index is fp8-capable, via quant_config.)
                    if name.endswith(
                        (".dsa_indexer.wk_index.weight", ".dsa_indexer.wv_index.weight")
                    ) and loaded_weight.dtype in (
                        torch.float8_e4m3fn,
                        torch.float8_e4m3fnuz,
                        torch.float8_e5m2,
                        torch.float8_e5m2fnuz,
                    ):
                        raise ValueError(
                            f"{name}: fp8 indexer wk/wv checkpoint weights are "
                            "not supported (bf16 projections; the scale would "
                            "be dropped). Convert the checkpoint to bf16."
                        )
                    # Skip loading extra bias for GPTQ models.
                    if (
                        name.endswith(".bias")
                        and name not in params_dict
                        and not self.config.is_linear_attn
                    ):  # noqa: E501
                        continue
                    # Remapping the name of FP8 kv-scale.
                    remapped_name = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped_name is None:
                        continue
                    name = remapped_name
                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight, **kwargs)
            loaded_params.add(name)
        return loaded_params


class KimiLinearForCausalLM(
    nn.Module,
    HasInnerState,
    SupportsPP,
    MixtureOfExperts,
    IsHybrid,
    SpecializedDecodeMixin,
    SupportsReplaySSM,
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        # raises for an unsupported deployment before any weight is allocated
        decode_config = specialized_decode_config(vllm_config)
        super().__init__()
        self.init_specialized_decode(decode_config)
        self.model_config = vllm_config.model_config
        self.vllm_config = vllm_config
        self.config = self.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.quant_config = quant_config
        self.model = KimiLinearModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(
            self.config.vocab_size, scale=logit_scale
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def make_empty_intermediate_tensors(
        self,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> IntermediateTensors:
        return self.model.make_empty_intermediate_tensors(batch_size, dtype, device)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        step = self.plan_specialized_decode(positions, intermediate_tensors)
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, step, **kwargs
        )
        return hidden_states

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls,
        vllm_config: "VllmConfig",
    ) -> tuple[torch.dtype, torch.dtype]:
        return MambaStateDtypeCalculator.kda_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: "VllmConfig"
    ) -> tuple[tuple[int, int], tuple[int, int, int]]:
        parallel_config = vllm_config.parallel_config
        hf_config = vllm_config.model_config.hf_config
        tp_size = parallel_config.tensor_parallel_size
        num_spec = (
            vllm_config.speculative_config.num_speculative_tokens
            if vllm_config.speculative_config
            else 0
        )
        return MambaStateShapeCalculator.kda_state_shape(
            tp_size,
            hf_config.linear_attn_config["num_heads"],
            hf_config.linear_attn_config["head_dim"],
            conv_kernel_size=hf_config.linear_attn_config["short_conv_kernel_size"],
            num_spec=num_spec,
        )

    @classmethod
    def get_mamba_state_copy_func(
        cls,
    ) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.kda_state_copy_func()

    def process_weights_after_loading(self) -> None:
        for module in self.modules():
            if isinstance(module, KimiK3MultiHeadLatentAttentionWrapper):
                module.process_weights_after_loading()
            elif isinstance(module, KimiMoE):
                module.prepare_front_pair()
                # No-op unless VLLM_ROCM_K31_LATENT_UP_PROJ_DP or
                # VLLM_ROCM_K31_SHARED_EXPERT_DP is set on a MegaMoE prefill
                # node. Collective: every rank runs the modules in the same
                # order.
                sequence_parallel.prepare_mega_local(module)
        # amd_kernels: kdamoe layer routes, then the non-layer routes (both are TP
        # collectives: same order on every rank)
        self._akr_setup()
        akr_target.setup(self)

    def _akr_setup(self) -> None:
        """amd_kernels kdamoe routes that need the loaded weights: layer states of the
        MoE chain, the 8-rank communicators (a TP collective: every rank takes the same
        branches, they depend only on config and env), the deferred all-reduces and the
        capture-stream pre-warm."""
        model = self.model
        layers = model.layers[model.start_layer : model.end_layer]
        moes = [
            layer.mlp
            for layer in layers
            if isinstance(layer.mlp, KimiMoE) and layer.mlp._akr_moe
        ]
        # specialized decode: on for the layers vLLM runs (VLLM_KIMI_SD_ATTNRES_AR);
        # the forward decides the deferral per step around its kernels
        sd = self.specialized_decode_config is not None
        attnres = (
            (not sd or akr_attnres.sd_allowed())
            and model.config.attn_res_block_size is not None
            and akr_attnres.enabled(self.vllm_config)
        )
        latent = bool(moes) and akr_switch.on("LATENT_AR")
        if attnres or latent:
            hidden = model.config.hidden_size
            akr_runtime.init_comms(
                attnres=attnres,
                latent=latent,
                hidden=hidden,
                up_rows=hidden // get_tensor_model_parallel_world_size(),
                latent_dim=moes[0].moe_hidden_size if moes else 0,
            )
        ok_moe = [m for m in moes if akr_moe.prepare(m)]
        n_tail = sum(m.experts._akr_tail is not None for m in moes)
        fused_ar = attnres and akr_runtime.attnres_comm is not None
        if fused_ar:
            prev = False
            for layer in layers:
                layer._akr_prev_deferred = prev
                if layer.use_attn_residuals:
                    layer.self_attn.o_proj.reduce_results = False
                    layer._akr_attn_deferred = True
                mlp = layer.mlp
                if (
                    layer.use_attn_residuals
                    and isinstance(mlp, KimiMoE)
                    and mlp.use_latent_moe
                    and mlp.experts._tail_shardable
                    and not mlp.experts._fused_output_is_reduced
                    and not mlp.experts.moe_config.is_sequence_parallel
                ):
                    mlp.experts._akr_defer_final = True
                    layer._akr_mlp_deferred = True
                prev = layer._akr_mlp_deferred
        if fused_ar:
            akr_attnres.warm_up(layers[0])
        kda_layer = next(
            (
                layer.self_attn
                for layer in layers
                if isinstance(layer.self_attn, KimiK3DeltaAttention)
                and layer.self_attn._akr_decode
            ),
            None,
        )
        if kda_layer is not None:
            spec = self.vllm_config.speculative_config
            akr_kda.warm_up(
                kda_layer, 1 + (spec.num_speculative_tokens if spec is not None else 0)
            )
        if ok_moe:
            # one layer's weights are enough to allocate the shared stream workspaces
            akr_moe.prewarm_capture_stream(ok_moe[0])
            # the capture streams borrow this stream's set: no set per stream
            akr_runtime.register_stream_workspaces(akr_moe.swap_stream_workspaces)
            akr_runtime.register_prewarm(
                lambda m=ok_moe[0]: akr_moe.prewarm_capture_stream(m)
            )
        tail_moe = next((m for m in moes if m.experts._akr_tail is not None), None)
        if tail_moe is not None:
            akr_moe.warm_tail(tail_moe)
        if fused_ar or ok_moe:
            akr_runtime.install_capture_hook()
        logger.info(
            "amd_kernels kdamoe: moe chain on %d/%d MoE layers, latent tail kernel on "
            "%d layers, fused all-reduce + AttnRes %s",
            len(ok_moe),
            len(moes),
            n_tail,
            "on" if fused_ar else "off",
        )
        if sd:
            logger.info(
                "Kimi-K3 specialized decode: fused all-reduce + AttnRes %s "
                "(VLLM_KIMI_SD_ATTNRES_AR=%s)",
                "on the layers vLLM runs; the kernels take the reduced delta"
                if fused_ar
                else "off",
                "1" if akr_attnres.sd_allowed() else "0",
            )

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here, not at the end of forward.
        self.after_specialized_decode_step()
        return self._project_target_logits(hidden_states)

    def _project_target_logits(self, hidden_states: torch.Tensor):
        """The GPU work of compute_logits, without the per-step host hook."""
        if not akr_final.applied(self.model):
            hidden_states = self.model.norm(hidden_states, None)
        logits = akr_target.compute_logits(self, hidden_states)
        if logits is not None:
            return logits
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This rank's vocabulary shard of the logits (batch-sharded sampling)."""
        self.after_specialized_decode_step()
        if not akr_final.applied(self.model):
            hidden_states = self.model.norm(hidden_states, None)
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    def compute_logits_owned(self, hidden_states, sorted_logits_indices, metadata):
        """Model-runner hook: the sampled rows' full logits from the amd_kernels
        owner exchange, or None for the stock gather + all-to-all."""
        logits = akr_target.compute_logits_owned(
            self, hidden_states, sorted_logits_indices, metadata
        )
        if logits is not None:
            self.after_specialized_decode_step()
        return logits

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
