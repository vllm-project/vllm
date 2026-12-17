# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_dcp_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.device_communicators.hip_custom_communicator import (
    HipCustomCommunicator,
    get_hip_custom_communicator,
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
    UnquantizedLinearMethod,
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
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    get_spec_layer_idx_from_weight_name,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.utils import refill_derived
from vllm.models.kimi_k3.amd.dsa import KimiK3DSAAttention
from vllm.models.kimi_k3.amd.kda import KimiK3DeltaAttention
from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
from vllm.models.kimi_k3.amd.mla import KimiK3MultiHeadLatentAttentionWrapper
from vllm.models.kimi_k3.amd.ops.attn_res import attn_res
from vllm.models.kimi_k3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
    specialized_decode_config,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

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
        if (
            not isinstance(x, torch.Tensor)
            or x.shape[-1] == self.gate_up_proj.input_size
        ):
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
            or parallel.decode_context_parallel_size != 8
            or self.input_size != 7168
            or self.output_size != 3584
        ):
            return
        tp, dcp = get_tp_group(), get_dcp_group()
        if tp.ranks == dcp.ranks and tp.rank_in_group == dcp.rank_in_group:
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
        fused_communicator: HipCustomCommunicator | None = None,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        self.row_sharded = row_sharded
        self.fused_communicator = fused_communicator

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
    )
    if fuse_quant:
        assert isinstance(result, tuple)
        data, scale = result
        return QuantizedActivation(
            data, scale, prefix_sum.dtype, prefix_sum.shape, kFp8DynamicTokenSym
        )
    assert isinstance(result, torch.Tensor)
    return result


def _apply_attn_res_fused(
    fused_communicator: HipCustomCommunicator,
    prefix_sum: torch.Tensor | None,
    delta: torch.Tensor,
    block_residual: torch.Tensor,
    proj: ReplicatedLinear,
    norm: RMSNorm,
    output_norm: RMSNorm,
    num_valid_blocks: int,
    block_write_idx: int = -1,
    quant_key: QuantKey | None = None,
) -> tuple[torch.Tensor, torch.Tensor | QuantizedActivation]:
    args = (
        delta,
        prefix_sum,
        block_residual,
        norm.weight,
        proj.weight.squeeze(0),
        output_norm.weight,
        num_valid_blocks,
        block_write_idx,
        norm.variance_epsilon,
        output_norm.variance_epsilon,
    )
    # As _apply_attn_res does, the kernel writes the FP8 input its consumer reads.
    if quant_key == kFp8DynamicTokenSym and not envs.VLLM_BATCH_INVARIANT:
        fused = fused_communicator.all_reduce_add_attn_res_rms_norm_fp8(
            *args, write_output=False
        )
        if fused is not None:
            prefix_output, _, (data, scale) = fused
            return prefix_output, QuantizedActivation(
                data, scale, delta.dtype, delta.shape, kFp8DynamicTokenSym
            )
    return fused_communicator.all_reduce_add_attn_res_rms_norm(*args)


class KimiMoE(nn.Module):
    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        layer_idx: int = 0,
        reduce_results: bool = True,
        fused_communicator: HipCustomCommunicator | None = None,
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
        self.padded_moe_intermediate_size = moe_intermediate_size
        min_moe_intermediate_per_partition = getattr(
            config, "min_moe_intermediate_per_partition", 256
        )
        enable_ep = get_current_vllm_config().parallel_config.enable_expert_parallel
        if self.tp_size > 1 and not enable_ep:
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
            self.shared_experts = KimiMLP(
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
                fused_communicator=fused_communicator,
            )
        else:
            self.routed_expert_down_proj = None
            self.routed_expert_norm = None
            self.routed_expert_up_proj = None
            self.routed_output_transform = None

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=num_experts,
            top_k=num_experts_per_token,
            hidden_size=self.moe_hidden_size,
            intermediate_size=self.padded_moe_intermediate_size,
            intermediate_size_unpadded=moe_intermediate_size,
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
            reduce_results=reduce_results,
        )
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
            # Zero what a direct reload zero-fills at begin (weights and scales,
            # whatever their names), so a cold start matches a reload.
            for param in self.experts.routed_experts.parameters(recurse=False):
                if getattr(param, "fill_on_reload", False):
                    param.data.zero_()
        self.merged_front_weight: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        from vllm.platforms.rocm import on_gfx950

        runner, shared = self.experts, self.shared_experts
        if (
            not on_gfx950()
            or not rocm_aiter_ops.is_enabled()
            or envs.VLLM_BATCH_INVARIANT
            or not isinstance(runner, ROCmLatentMoERunner)
            or shared is None
            or not isinstance(shared.act_fn, SituAndMul)
            or shared.act_fn.linear_beta is None
            or runner.moe_config.is_lora_enabled
            or runner.moe_config.is_sequence_parallel
            or runner.moe_config.dp_size > 1
            or runner.moe_config.pcp_size > 1
            or runner.moe_config.ep_size > 1
            or not runner._tail_shardable
            or runner._fused_output_is_reduced
            or runner._quant_method.has_unpadded_output
        ):
            return
        assert self.routed_expert_down_proj is not None
        layers = (shared.gate_up_proj, self.gate, self.routed_expert_down_proj)
        if [tuple(layer.weight.shape) for layer in layers] != [
            (1536, 7168),
            (896, 7168),
            (3584, 7168),
        ] or not all(
            isinstance(layer.quant_method, UnquantizedLinearMethod)
            and layer.weight.dtype == torch.bfloat16
            for layer in layers
        ):
            return
        merged = refill_derived(
            self, "merged_front_weight", torch.cat([layer.weight for layer in layers])
        )
        start = 0
        for layer in layers:
            end = start + layer.weight.shape[0]
            layer.weight.data = merged[start:end]
            start = end
        runner.merged_front_core = self._merged_front_core

    def _merged_front_core(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runner = cast(ROCmLatentMoERunner, self.experts)
        num_tokens = hidden_states.shape[0]
        # Above 4096 tokens the GEMMs are compute-bound and the merged GEMM's fp32
        # output round trip makes it slower. When shared experts run on the aux
        # stream, their gate_up already overlaps the router and latent GEMMs.
        if num_tokens > 4096 or (
            not envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
            and num_tokens <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        ):
            router_logits, _ = self.gate(hidden_states)
            routed_input, shared_input = runner.apply_routed_input_transform(
                hidden_states
            )
        else:
            from aiter.ops.triton.moe.moe_situ_epilogue import moe_situ_epilogue

            shared = self.shared_experts
            assert shared is not None and self.merged_front_weight is not None
            act = cast(SituAndMul, shared.act_fn)
            shared_input, router_logits, routed_input = moe_situ_epilogue(
                torch.mm(
                    hidden_states, self.merged_front_weight.t(), out_dtype=torch.float32
                ),
                shared_intermediate_size=shared.gate_up_proj.weight.shape[0] // 2,
                num_experts=self.gate.weight.shape[0],
                routed_latent_size=self.moe_hidden_size,
                situ_beta=act.beta,
                situ_linear_beta=act.linear_beta,
            )
        return cast(
            tuple[torch.Tensor, torch.Tensor],
            runner._forward_impl(routed_input, router_logits, shared_input),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        if self.merged_front_weight is not None:
            runner = cast(ROCmLatentMoERunner, self.experts)
            final_hidden_states = runner.forward_merged_front(hidden_states)
            return final_hidden_states.view(num_tokens, hidden_size)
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
        reduce_results: bool = True,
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
            reduce_results=reduce_results,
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
        fused_communicator: HipCustomCommunicator | None = None,
    ) -> None:
        super().__init__()
        self.fused_communicator = fused_communicator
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
                    reduce_results=fused_communicator is None,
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
                    reduce_results=fused_communicator is None,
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
                    reduce_results=fused_communicator is None,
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
                reduce_results=fused_communicator is None,
                fused_communicator=fused_communicator,
            )
            self.mlp = self.block_sparse_moe
            assert fused_communicator is None or (
                self.mlp.experts.moe_config.skip_final_all_reduce
            ), "the MoE ignored reduce_results=False; it would reduce twice"
        else:
            self.mlp = KimiMLP(
                hidden_size=self.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
                activation_situ_beta=config.activation_situ_beta,
                activation_situ_linear_beta=config.activation_situ_linear_beta,
                reduce_results=fused_communicator is None,
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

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
        self.is_last_layer = layer_idx == config.num_hidden_layers - 1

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
        **kwargs,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        if self.use_attn_residuals:
            assert residual is not None
            return self.forward_attn_residual(
                positions, hidden_states, residual, prefix_delta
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        prefix_sum = hidden_states
        attention_quant_key = (
            self.self_attn.get_input_quant_key()
            if isinstance(self.self_attn, (KimiK3DeltaAttention, KimiMLAAttention))
            else None
        )
        # Fused: the previous MLP output arrives unreduced. The AttnRes reduces it.
        if self.fused_communicator is not None and prefix_delta is not None:
            prefix_sum, hidden_states = _apply_attn_res_fused(
                self.fused_communicator,
                prefix_sum,
                prefix_delta,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.input_layernorm,
                self.prev_valid_blocks,
                self.block_write_idx if self.is_block_write_layer else -1,
                quant_key=attention_quant_key,
            )
        else:
            hidden_states = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                delta=prefix_delta,
                output_norm=self.input_layernorm,
                block_write_idx=(
                    self.block_write_idx if self.is_block_write_layer else -1
                ),
                quant_key=attention_quant_key,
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
        # Fused: the attention output arrives unreduced. The AttnRes reduces it.
        if self.fused_communicator is not None:
            prefix_sum, hidden_states = _apply_attn_res_fused(
                self.fused_communicator,
                prefix_sum,
                hidden_states,
                block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                self.post_attention_layernorm,
                mlp_valid_blocks,
                quant_key=mlp_quant_key,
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
        # The model's final AttnRes is unfused, so reduce the last output here.
        if self.fused_communicator is not None and self.is_last_layer:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return prefix_sum, block_residual, hidden_states


_AUX_HIDDEN_STATE_METHODS = ("eagle3", "extract_hidden_states", "dflash", "dspark")


def _fused_communicator(
    config: KimiLinearConfig, vllm_config: VllmConfig
) -> HipCustomCommunicator | None:
    """Decide once whether the layers fuse their all-reduces, and log why not."""
    communicator = get_hip_custom_communicator()
    if communicator is None:
        return None
    from vllm.models.kimi_k3.amd.specialized_decode.runtime import (
        SPECIALIZED,
        decode_backend,
    )

    kda_config = config.linear_attn_config
    parallel = vllm_config.parallel_config
    speculative = vllm_config.speculative_config
    tp_size = get_tensor_model_parallel_world_size()
    latent_width = getattr(config, "routed_expert_hidden_size", None)
    latent = latent_width is not None
    dtype = vllm_config.model_config.dtype

    def meta(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device="meta")

    hidden = config.hidden_size
    blocks = cdiv(config.num_hidden_layers, config.attn_res_block_size or 1)
    admitted = config.attn_res_block_size is not None and all(
        communicator.should_allreduce_add_attn_res_rms_norm(
            meta(rows, hidden),
            meta(rows, hidden),
            meta(rows, blocks, hidden),
            meta(hidden),
            meta(hidden),
            meta(hidden),
            blocks - 1,
            blocks - 1,
        )
        and (
            latent_width is None
            or not config.latent_moe_use_norm
            or communicator.should_allreduce_add_rms_norm(
                meta(rows, latent_width), meta(latent_width)
            )
        )
        for rows in (1, communicator.arguments.max_rows)
    )
    why = (
        "the model has no AttnRes"
        if config.attn_res_block_size is None
        else "Kimi-Linear's delta attention reduces its own output"
        if kda_config is not None and not kda_config.get("use_full_rank_gate", False)
        else "a pipeline split passes the reduced sum"
        if get_pp_group().world_size != 1
        else "the speculative method captures hidden states, which must be whole"
        if speculative is not None and speculative.method in _AUX_HIDDEN_STATE_METHODS
        else "the specialized decode's layers take and return a reduced delta"
        if decode_backend(vllm_config) == SPECIALIZED
        else "expert parallelism reduces the MoE's output itself"
        if parallel.enable_expert_parallel or parallel.use_sequence_parallel_moe
        else "the latent MoE reduces its output early (its up-projection unsharded)"
        if latent
        and (
            config.num_shared_experts is None
            or config.routed_scaling_factor != 1.0
            or config.hidden_size % tp_size != 0
        )
        else f"the communicator does not run every fused call at {dtype}"
        if not admitted
        else None
    )
    if why is not None:
        logger.info("Kimi-K3 keeps its all-reduces unfused: %s", why)
        return None
    return communicator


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

        fused_communicator = _fused_communicator(config, vllm_config)

        def get_layer(prefix: str):
            return KimiDecoderLayer(
                config,
                vllm_config,
                prefix,
                topk_indices_buffer=self.topk_indices_buffer,
                fused_communicator=fused_communicator,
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
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )

    def _new_block_residual(
        self, hidden_states: torch.Tensor, num_blocks: int
    ) -> torch.Tensor:
        num_tokens, hidden_size = hidden_states.shape
        if not is_workspace_manager_initialized():
            return hidden_states.new_empty(num_tokens, num_blocks, hidden_size)
        bank = current_workspace_manager().get_persistent(
            "kimi_k3_attn_res_block_residual",
            (self.max_num_batched_tokens, num_blocks, hidden_size),
            hidden_states.dtype,
        )
        assert num_tokens <= bank.shape[0]
        return bank[:num_tokens]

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
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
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

        attn_res_block_num = cdiv(self.end_layer, self.config.attn_res_block_size)
        block_residual = self._new_block_residual(hidden_states, attn_res_block_num)
        if residual is not None:
            block_residual[:, : residual.size(1), :].copy_(residual)
        residual = block_residual
        prefix_delta = None

        for layer_idx, layer in enumerate(
            self.layers[self.start_layer : self.end_layer],
            start=self.start_layer,
        ):
            kernel = step.layer(layer_idx) if step is not None else None
            hidden_states, residual, prefix_delta = (kernel or layer)(
                positions, hidden_states, residual, prefix_delta
            )
            if (layer_idx + 1) in self.aux_hidden_state_layers:
                self._maybe_add_hidden_state(
                    aux_hidden_states,
                    layer_idx + 1,
                    hidden_states + prefix_delta,
                    residual,
                )

        if not get_pp_group().is_last_rank:
            hidden_states = hidden_states + prefix_delta
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        hidden_states = _apply_attn_res(
            hidden_states,
            residual,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            attn_res_block_num,
            delta=prefix_delta,
        )
        # NOTE: the final norm is applied in compute_logits instead of here.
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

            spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            if spec_layer is not None:
                continue  # skip spec decode layers for main model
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

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        # The model's final norm is applied here, not at the end of forward.
        self.after_specialized_decode_step()
        hidden_states = self.model.norm(hidden_states, None)
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)
