# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent shortcut MoE with clamped squared-ReLU activation for Mistral 5."""

from collections.abc import Callable
from functools import partial
from typing import Literal, assert_never
from weakref import WeakSet

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm import envs, ir
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group, get_tp_group
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    _AR_RESIDUAL_RMS_NORM,
    _can_use_flashinfer,
    flashinfer_trtllm_fused_allreduce_norm,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    RoutedScaleMode,
)
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    DeepGemmMegaMoEExperts,
    MegaMoEActivation,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.common.ops.sequence_parallel import (
    sp_all_gather,
    sp_padding_mask,
    sp_shard,
)
from vllm.models.mistral.mistral5.nvidia.mlp import ClampedReLU2FeedForward
from vllm.models.mistral.mistral5.nvidia.sp_residual import local_router_logits
from vllm.models.mistral.mistral5.nvidia.wide_residual import WideResidualReadout
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    aux_stream,
    direct_register_custom_op,
)

RouterBiasSpace = Literal["logit", "score"]

_INT64_MIN = tl.constexpr(-(2**63))


@triton.jit(do_not_specialize=["logits_stride", "routed_scale"])
def _sigmoid_bias_topk_kernel(
    logits_ptr: tl.tensor,
    bias_ptr: tl.tensor,
    topk_weights_ptr: tl.tensor,
    topk_ids_ptr: tl.tensor,
    is_padding_ptr: tl.tensor,
    logits_stride: tl.tensor,
    routed_scale: tl.tensor,
    NUM_EXPERTS: tl.constexpr,
    TOPK: tl.constexpr,
    BIAS_ON_LOGITS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BITONIC: tl.constexpr,
    HAS_PADDING: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * logits_stride
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < NUM_EXPERTS
    logits = tl.load(row_ptr + cols, mask=col_mask, other=0.0)
    bias = tl.load(bias_ptr + cols, mask=col_mask, other=0.0)
    keys = logits + bias if BIAS_ON_LOGITS else tl.sigmoid(logits) + bias
    keys = tl.where(keys != keys, float("inf"), keys)
    bits = keys.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(tl.int64) << 32) | (BLOCK_E - 1 - cols).to(tl.int64)
    packed = tl.where(col_mask, packed, _INT64_MIN)

    k_cols = tl.arange(0, BLOCK_K)
    k_mask = k_cols < TOPK
    if BITONIC:
        top = tl.topk(packed, BLOCK_K)
        topk_ids = (BLOCK_E - 1 - (top & 0x7FFFFFFF)).to(tl.int32)
    else:
        topk_ids = tl.zeros((BLOCK_K,), dtype=tl.int32)
        for k in tl.static_range(TOPK):
            best = tl.max(packed, axis=0)
            packed = tl.where(packed == best, _INT64_MIN, packed)
            best_id = (BLOCK_E - 1 - (best & 0x7FFFFFFF)).to(tl.int32)
            topk_ids = tl.where(k_cols == k, best_id, topk_ids)

    weights = tl.load(row_ptr + topk_ids, mask=k_mask, other=0.0)
    weights = tl.where(k_mask, tl.sigmoid(weights), 0.0)
    weights = weights / tl.sum(weights, axis=0) * routed_scale
    if HAS_PADDING:
        is_padding = tl.load(is_padding_ptr + row)
        topk_ids = tl.where(is_padding, -1, topk_ids)
        weights = tl.where(is_padding, 0.0, weights)
    tl.store(topk_ids_ptr + row * TOPK + k_cols, topk_ids, mask=k_mask)
    tl.store(topk_weights_ptr + row * TOPK + k_cols, weights, mask=k_mask)


def sigmoid_bias_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sigmoid routing with load-balancing bias (logit or score space)."""
    num_tokens, num_experts = logits.shape
    assert bias.shape == (num_experts,), f"{bias.shape=} for {num_experts=}"
    assert logits.dtype == bias.dtype == torch.float32, (
        f"Expected float32 router logits and bias, got {logits.dtype=}, {bias.dtype=}"
    )
    assert 0 < topk <= num_experts, f"{topk=} for {num_experts=}"
    assert logits.stride(1) == 1 and bias.is_contiguous()
    topk_weights = torch.empty(
        num_tokens, topk, dtype=torch.float32, device=logits.device
    )
    topk_ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    match bias_space:
        case "logit":
            bias_on_logits = True
        case "score":
            bias_on_logits = False
        case _:
            assert_never(bias_space)
    if num_tokens > 0:
        bitonic, num_warps = (True, 4) if num_tokens <= 256 else (False, 1)
        _sigmoid_bias_topk_kernel[(num_tokens,)](
            logits,
            bias,
            topk_weights,
            topk_ids,
            is_padding,
            logits.stride(0),
            routed_scale,
            NUM_EXPERTS=num_experts,
            TOPK=topk,
            BIAS_ON_LOGITS=bias_on_logits,
            BLOCK_E=triton.next_power_of_2(num_experts),
            BLOCK_K=max(triton.next_power_of_2(topk), 2),
            BITONIC=bitonic,
            HAS_PADDING=is_padding is not None,
            num_warps=num_warps,
        )
    return topk_weights, topk_ids


def sigmoid_bias_routing(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    router_biases: torch.Tensor | None,
    routed_scale: float,
    bias_space: RouterBiasSpace,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Custom routing function for `FusedMoEFactory` matching Mistral 5 training."""
    del hidden_states
    assert renormalize, "Mistral 5 sigmoid routing always renormalizes top-k weights"
    if is_padding is None:
        is_padding = get_moe_padding_mask(gating_output.shape[0])
    if router_biases is not None and gating_output.is_cuda:
        return sigmoid_bias_topk(
            gating_output,
            router_biases,
            topk,
            routed_scale,
            bias_space,
            is_padding=is_padding,
        )
    logits = gating_output.float()
    scores = torch.sigmoid(logits)
    if router_biases is not None:
        bias = router_biases.float()
        keys = logits + bias if bias_space == "logit" else scores + bias
    else:
        keys = scores
    topk_ids = torch.topk(keys, k=topk, dim=-1).indices.to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True) * routed_scale
    if is_padding is not None:
        topk_ids = topk_ids.masked_fill(is_padding[:, None], -1)
        topk_weights = topk_weights.masked_fill(is_padding[:, None], 0.0)
    return topk_weights, topk_ids


def _routed_allreduce_rms_norm(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Compute `rms_norm(tp_all_reduce(hidden_states))`, fused with FlashInfer
    when supported and falling back to plain all_reduce + rms_norm otherwise."""
    group = get_tp_group()
    ok, max_token_num = _can_use_flashinfer(hidden_states, group.world_size)
    if not ok:
        return ir.ops.rms_norm(group.all_reduce(hidden_states), weight, epsilon)
    assert flashinfer_trtllm_fused_allreduce_norm is not None, (
        "_can_use_flashinfer returned ok but flashinfer fused "
        "allreduce-rmsnorm is missing"
    )
    norm_out = torch.empty_like(hidden_states)
    flashinfer_trtllm_fused_allreduce_norm(
        allreduce_in=hidden_states,
        residual=residual,
        rms_gamma=weight,
        rms_eps=epsilon,
        world_size=group.world_size,
        launch_with_pdl=True,
        fp32_acc=True,
        max_token_num=max_token_num,
        pattern_code=_AR_RESIDUAL_RMS_NORM,
        norm_out=norm_out,
    )
    return norm_out


def _routed_allreduce_rms_norm_fake(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="mistral5_allreduce_rms_norm",
    op_func=_routed_allreduce_rms_norm,
    mutates_args=["hidden_states", "residual"],
    fake_impl=_routed_allreduce_rms_norm_fake,
)


class Mistral5MegaMoEExperts(DeepGemmMegaMoEExperts):
    _warmed_buffers: WeakSet[object] = WeakSet()

    def _padding_mask(self, num_tokens: int) -> None:
        # The router already masked TP-local ids. The forward context is global.
        return None


def _mistral5_mega_moe(
    x: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    layer_name: LayerNameType,
    local_input: bool,
    overlap: bool,
) -> torch.Tensor:
    ctx = get_forward_context()
    experts = ctx.no_compile_layers[_resolve_layer_name(layer_name)]
    tp_size = get_tp_group().world_size
    num_tokens = x.shape[0]
    tiny = num_tokens < tp_size and num_tokens <= experts.max_num_tokens
    # With fewer tokens than ranks, replicate the rows to skip the all-gather.
    shard = tp_size > 1 and not local_input and not tiny
    if shard:
        if pad := -num_tokens % tp_size:
            ids = torch.nn.functional.pad(ids, (0, 0, 0, pad), value=-1)
        x, weights, ids = sp_shard(x), sp_shard(weights), sp_shard(ids)
    out = experts(x, weights, ids, overlap=overlap)
    if (
        tp_size > 1
        and ctx.attn_metadata is None
        and envs.VLLM_DEEP_GEMM_WARMUP != "skip"
        and experts.capture_fn is None
    ):
        # Profile the smaller tiles once per symmetric buffer, shared across layers.
        buffer = experts.get_symm_buffer()
        if buffer not in experts._warmed_buffers:
            # Keep the smallest example of each tile, including a single row.
            sizes = {experts.get_block_m(m): m for m in range(x.shape[0], 0, -1)}
            for m in sizes.values():
                if m < x.shape[0]:
                    experts(x[:m], weights[:m], ids[:m])
            experts._warmed_buffers.add(buffer)
    return sp_all_gather(out)[:num_tokens] if shard else out


direct_register_custom_op(
    op_name="mistral5_mega_moe",
    op_func=_mistral5_mega_moe,
    fake_impl=lambda x, weights, ids, layer_name, local_input, overlap: (
        torch.empty_like(x)
    ),
)


class MistralLatentMoE(nn.Module):
    """Shortcut latent MoE with clamped squared-ReLU routed & shared experts."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: PreTrainedConfig,
        prefix: str,
        reduce_results: bool = True,
        has_shortcut: bool = True,
        uses_wide_residual: bool = True,
        can_overlap_mixer: bool = False,
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        hidden_size = config.hidden_size
        latent_size = config.moe_latent_size
        num_experts = config.n_routed_experts
        num_shared = config.n_shared_experts
        clamp_scale = config.activation_tanh_clamp_scale

        self.shortcut_wide_residual = (
            WideResidualReadout(config.num_residual_streams)
            if uses_wide_residual
            else None
        )
        self.shortcut_norm = (
            RMSNorm(hidden_size, eps=config.rms_norm_eps) if has_shortcut else None
        )

        self.gate = GateLinear(
            hidden_size,
            num_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.empty(num_experts, dtype=torch.float32))
            if getattr(config, "use_load_balancing_bias", True)
            else None
        )
        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_down_proj",
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=config.rms_norm_eps)
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.routed_expert_up_proj",
        )

        scoring_func = getattr(config, "scoring_func", "sigmoid")
        routed_scale = getattr(config, "routed_scaling_factor", 1.0)
        bias_space: RouterBiasSpace = getattr(config, "router_bias_space", "logit")
        score_bias: torch.Tensor | None
        routing_function: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None
        if scoring_func == "sigmoid":
            score_bias = None
            routing_function = partial(
                sigmoid_bias_routing,
                router_biases=self.router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )
        else:
            assert bias_space == "score", f"{bias_space=} needs sigmoid scores"
            score_bias, routing_function = self.router_biases, None

        self.shared_experts = ClampedReLU2FeedForward(
            hidden_size=hidden_size,
            intermediate_size=config.moe_intermediate_size * num_shared,
            clamp_scale=clamp_scale,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
            reduce_results=reduce_results,
        )

        self.mega_moe_routing = None
        if vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe":
            ep = get_ep_group()
            parallel = vllm_config.parallel_config
            tp_size = parallel.tensor_parallel_size
            if (
                ep.world_size not in (tp_size, parallel.data_parallel_size)
                or (ep.world_size > 1 and not parallel.enable_expert_parallel)
                or parallel.enable_eplb
                or parallel.expert_placement_strategy != "linear"
                or num_experts % ep.world_size
                or (
                    ep.world_size > 1
                    and get_symmetric_memory_topology(ep.cpu_group)
                    is SymmetricMemoryTopology.UNSUPPORTED
                )
            ):
                raise NotImplementedError(
                    "Mistral 5 MegaMoE requires EP equal to TP or DP, one NVLink "
                    "domain, evenly partitioned contiguous experts and no EPLB."
                )
            local_experts = num_experts // ep.world_size
            if not isinstance(quant_config, Mistral5QuantConfig):
                raise NotImplementedError("Mistral 5 MegaMoE requires MXFP4 experts.")
            if routing_function is None or not getattr(config, "norm_topk_prob", True):
                raise NotImplementedError(
                    "Mistral 5 MegaMoE requires normalized sigmoid routing."
                )
            self.mega_moe_routing = routing_function
            # The shortcut shards tokens across TP ranks before MegaMoE.
            self._overlap_tp_size = tp_size if can_overlap_mixer else 1
            self._shared_stream = (
                None
                if envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM
                # cudaMallocAsync can free the output before the main stream reads it.
                or torch.cuda.memory.get_allocator_backend() != "native"
                or parallel.decode_context_parallel_size != 1
                or (tp_size > 1 and reduce_results)
                else aux_stream()
            )
            self._shared_events = torch.cuda.Event(), torch.cuda.Event()
            self.experts = Mistral5MegaMoEExperts(
                vllm_config,
                num_experts=num_experts,
                num_local_experts=local_experts,
                experts_start_idx=ep.rank_in_group * local_experts,
                max_num_tokens=cdiv(
                    vllm_config.scheduler_config.max_num_batched_tokens, tp_size
                ),
                top_k=config.num_experts_per_tok,
                hidden_size=latent_size,
                intermediate_size=config.moe_intermediate_size,
                activation=MegaMoEActivation("relu2", clamp=clamp_scale),
                weight_format=MEGA_MOE_MXFP4,
                prefix=f"{prefix}.experts",
            )
            return

        parallel_config = vllm_config.parallel_config
        self.fuse_routed_ar_norm = (
            parallel_config.tensor_parallel_size > 1
            and not parallel_config.enable_expert_parallel
            and not parallel_config.use_sequence_parallel_moe
            and bool(vllm_config.compilation_config.pass_config.fuse_allreduce_rms)
        )
        self.experts = FusedMoEFactory(
            num_experts=num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            e_score_correction_bias=score_bias,
            custom_routing_function=routing_function,
            activation=MoEActivation.CLAMPED_RELU2_NO_MUL.value,
            activation_clamped_relu2_limit=clamp_scale,
            ckpt_names=("w1", "w2", None),
            routed_scale_mode=RoutedScaleMode.ROUTER,
            router_logits_dtype=torch.float32,
            reduce_results=not self.fuse_routed_ar_norm,
        )

    def route_shortcut(
        self,
        x: torch.Tensor,
        down_input: torch.Tensor | QuantizedActivation,
        full_input: torch.Tensor | QuantizedActivation | None = None,
        *,
        overlap: bool = False,
    ) -> torch.Tensor:
        assert self.mega_moe_routing is not None
        if full_input is None:
            logits, _ = self.gate(x)
            padding = None
        else:
            logits = local_router_logits(self.gate, x)
            full = (
                full_input.data
                if isinstance(full_input, QuantizedActivation)
                else full_input
            )
            padding = sp_padding_mask(get_moe_padding_mask(full.shape[0]), full)
        routed, _ = self.routed_expert_down_proj(down_input)
        weights, ids = self.mega_moe_routing(
            routed, logits, self.experts.top_k, True, is_padding=padding
        )
        return torch.ops.vllm.mistral5_mega_moe(
            routed,
            weights,
            ids,
            _encode_layer_name(self.experts.prefix),
            full_input is not None,
            overlap,
        )

    def overlap_stream(self, num_tokens: int) -> torch.cuda.Stream | None:
        if torch.compiler.is_compiling() or in_piecewise_cudagraph():
            return None
        if num_tokens >= self._overlap_tp_size:
            num_tokens = cdiv(num_tokens, self._overlap_tp_size)
        if num_tokens > envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD:
            return None
        return self._shared_stream

    def forward(
        self,
        ffn_input: torch.Tensor | QuantizedActivation,
        router_input: torch.Tensor,
        down_proj_input: torch.Tensor | QuantizedActivation,
        *,
        scatter: Callable[[torch.Tensor], torch.Tensor] | None = None,
        gather_routed: Callable[[torch.Tensor], torch.Tensor] | None = None,
        routed_latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mega_moe_routing is not None:

            def routed() -> torch.Tensor:
                latent = routed_latent
                if latent is None:
                    latent = self.route_shortcut(
                        router_input,
                        down_proj_input,
                        ffn_input if scatter is not None else None,
                    )
                latent = self.routed_expert_norm(latent)
                return self.routed_expert_up_proj(latent)[0]

            return maybe_execute_in_parallel(
                routed,
                lambda: self.shared_experts(ffn_input),
                *self._shared_events,
                self.overlap_stream(router_input.shape[0]) if scatter is None else None,
            )
        if gather_routed is not None:
            router_logits = local_router_logits(self.gate, router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
            routed_input = gather_routed(routed_input)
        else:
            router_logits, _ = self.gate(router_input)
            routed_input, _ = self.routed_expert_down_proj(down_proj_input)
        routed_output = self.experts(routed_input, router_logits)
        if scatter is not None:
            routed_output = self.routed_expert_norm(scatter(routed_output))
        elif self.fuse_routed_ar_norm:
            routed_output = torch.ops.vllm.mistral5_allreduce_rms_norm(
                routed_output,
                torch.zeros_like(routed_output),
                self.routed_expert_norm.weight,
                self.routed_expert_norm.variance_epsilon,
            )
        else:
            routed_output = self.routed_expert_norm(routed_output)
        routed_output, _ = self.routed_expert_up_proj(routed_output)
        shared_output = self.shared_experts(ffn_input)
        return routed_output, shared_output
