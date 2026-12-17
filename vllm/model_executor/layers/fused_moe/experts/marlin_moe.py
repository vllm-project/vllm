# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MoE utilities for GPTQ."""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

import vllm._custom_ops as ops
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
    apply_moe_activation_masked_supported,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    batched_moe_align_block_size,
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_output import route_major_moe_output
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
    marlin_moe_intermediate_size,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
    kInt8Static,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
    kNvfp4Static,
)
from vllm.platforms import current_platform
from vllm.scalar_type import ScalarType, scalar_types

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def _fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    num_topk: int,
    quant_type: ScalarType,
    apply_router_weight_on_input: bool,
    expert_map: torch.Tensor | None,
    block_size_m: int,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] | None = None,
    topk_ids: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    assert hidden_states.ndim == 2
    M, K = hidden_states.size()
    N = marlin_moe_intermediate_size(w1, w2)
    w13_num_shards = 2 if activation.is_gated else 1
    if workspace is None:
        workspace = get_marlin_workspace(hidden_states.device)

    if intermediate_cache13 is None:
        intermediate_cache13 = torch.empty(
            (M * num_topk * max(w13_num_shards * N, K),),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    if intermediate_cache2 is None:
        intermediate_cache2 = torch.empty(
            (M * num_topk, N),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )

    intermediate_cache1 = _resize_cache(
        intermediate_cache13, (M * num_topk, w13_num_shards * N)
    )

    intermediate_cache3 = _resize_cache(intermediate_cache13, (M * num_topk, K))

    intermediate_cache2 = _resize_cache(intermediate_cache2, (M * num_topk, N))

    intermediate_cache1 = ops.moe_wna16_marlin_gemm(
        hidden_states,
        intermediate_cache1,
        w1,
        bias1,
        w1_scale,
        global_scale1,
        w1_zeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=num_topk,
        mul_topk_weights=apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M,
        size_n=w13_num_shards * N,
        size_k=K,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    activation_input = intermediate_cache1.view(-1, w13_num_shards * N)
    if activation_func is None:
        config = (
            ApplyMoEActivationConfig()
            if activation_config is None
            else activation_config
        )
        apply_moe_activation(
            activation,
            intermediate_cache2,
            activation_input,
            activation_config=config,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
    else:
        activation_func(
            activation,
            intermediate_cache2,
            activation_input,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )

    if output is None:
        output = intermediate_cache3

    output = ops.moe_wna16_marlin_gemm(
        intermediate_cache2,
        output,
        w2,
        bias2,
        w2_scale,
        global_scale2,
        w2_zeros,
        workspace,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        moe_block_size=block_size_m,
        top_k=1,
        mul_topk_weights=mul_topk_weights_in_gemm2 and not apply_router_weight_on_input,
        b_q_type=quant_type,
        size_m=M * num_topk,
        size_n=K,
        size_k=N,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )

    return output


def fused_marlin_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    activation_func: Callable[..., None] | None = None,
    moe_sum: Callable[..., torch.Tensor | None] | None = None,
    expert_map: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    """This function computes a Mixture of Experts (MoE) layer using two sets of
    weights, w1 and w2, and top-k gating mechanism.

    Args:
        hidden_states (torch.Tensor): The input tensor to the MoE layer.
        w1 (torch.Tensor): The first set of expert weights.
        w2 (torch.Tensor): The second set of expert weights.
        bias1 (torch.Tensor|None): Optional bias for the first GEMM.
        bias2 (torch.Tensor|None): Optional bias for the second GEMM.
        w1_scale (torch.Tensor): Scale to be used for w1.
        w2_scale (torch.Tensor): Scale to be used for w2.
        topk_weights (torch.Tensor): Top-k weights.
        topk_ids (torch.Tensor): Indices of topk-k elements.
        quant_type_id (int): Id of the `ScalarType` the expert weights are
            quantized to. Determines the 4- or 8-bit Marlin kernel path.
        apply_router_weight_on_input (bool): Apply the topk weights to the
            input rather than the output. Only valid when topk is 1.
        global_num_experts (int): Total number of experts across all expert
            parallel shards. -1 means the local expert count.
        activation (MoEActivation): Activation applied between the two GEMMs.
        activation_func (Callable|None): Override for the activation
            implementation.
        moe_sum (Callable|None): Override for the final reduction over the
            topk dimension. Defaults to `ops.moe_sum` / `torch.sum`.
        expert_map (torch.Tensor|None): Maps global expert indices to the
            local expert space of this expert parallel shard.
        global_scale1 (torch.Tensor|None): NVFP4 global weight scale for w1.
        global_scale2 (torch.Tensor|None): NVFP4 global weight scale for w2.
        w1_zeros (torch.Tensor|None): Optional zero points to be used for w1.
        w2_zeros (torch.Tensor|None): Optional zero points to be used for w2.
        workspace (torch.Tensor|None): Scratch buffer for the Marlin kernels.
        intermediate_cache13 (torch.Tensor|None): Scratch buffer for the
            first and third intermediate activations.
        intermediate_cache2 (torch.Tensor|None): Scratch buffer for the
            second intermediate activation.
        output (torch.Tensor|None): Tensor to write the result into. A new
            tensor is allocated when omitted.
        activation_config (ApplyMoEActivationConfig|None): Extra
            configuration forwarded to the activation.
        mul_topk_weights_in_gemm2 (bool): Apply top-k weights in GEMM2.

    Returns:
        torch.Tensor: The output tensor after applying the MoE layer.

    """
    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    M, K = hidden_states.size()
    E = w1.size(0)
    topk = topk_ids.size(1)

    # Check constraints.
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert num_bits in [4, 8]
    assert topk_weights.dtype == torch.float32

    if global_num_experts == -1:
        global_num_experts = E
    else:
        # Set M to estimated valid tokens per rank
        M = math.ceil(M * E / global_num_experts)

    # M block size selection logic
    # TODO: tune this further for specific models
    for block_size_m in [8, 16, 32, 48, 64]:
        if M * topk / E / block_size_m < 0.9:
            break

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        block_size_m,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )

    assert activation is not None
    moe_output = _fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        activation=activation,
        activation_func=activation_func,
        activation_config=activation_config,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=None,
        mul_topk_weights_in_gemm2=mul_topk_weights_in_gemm2,
    ).view(-1, topk, K)

    if output is None:
        output = torch.empty_like(hidden_states)

    if moe_sum is None:
        if expert_map is not None:
            ops.moe_sum(moe_output, output, topk_ids, expert_map)
            return output
        return torch.sum(moe_output.view(-1, topk, K), dim=1, out=output)
    else:
        return moe_sum(moe_output, output, topk_ids, expert_map)


def batched_fused_marlin_moe(
    hidden_states: torch.Tensor,
    expert_num_tokens: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    quant_type_id: int,
    apply_router_weight_on_input: bool = False,
    global_num_experts: int = -1,
    activation: MoEActivation = MoEActivation.SILU,
    expert_map: torch.Tensor | None = None,
    global_scale1: torch.Tensor | None = None,
    global_scale2: torch.Tensor | None = None,
    w1_zeros: torch.Tensor | None = None,
    w2_zeros: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    intermediate_cache13: torch.Tensor | None = None,
    intermediate_cache2: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    activation_func: Callable[..., None] | None = None,
    activation_config: ApplyMoEActivationConfig | None = None,
) -> torch.Tensor:
    """This function massages the inputs so the batched hidden_states can be
    presented as a 2D contiguous tensor that could be used with
    _fused_marlin_moe.

    Note that both batched_fused_marlin_moe and fused_marlin_moe ultimately
    use `ops.moe_wna16_marlin_gemm` for the gemm operation and
    `ops.moe_mna16_marlin_gemm` supports only 2D contiguous hidden_states.
    Note that the moe_align_block_size function indicates,
        - What rows of the A matrix (hidden_states) to access during the
        matmul, via sorted_ids output.
        - What expert_id to use for each block matmul, via expert_ids output.

    In the batched version, the tokens are already grouped/batched by experts
    they subscribe to. Due to this, we can represent the batched hidden_states
    tensor of shape [B, MAX_TOKENS_PER_BATCH, K] as a 2D tensor of shape,
    [B * MAX_TOKENS_PER_BATCH, K]. We may treat this a 2D contiguous tensor
    with topk=1 as each token (row in the tensor) subscribes to exactly one
    expert_id (which is the batch_id). With the expert_num_tokens tensor, that
    indicates how many tokens are actually valid in each batch, the
    batched_moe_align_block_size function constructs the sorted_ids and
    expert_ids tensors, so only relevant/valid rows of A (hidden_states)
    are accessed and are processed with the correct expert_ids.
    """
    assert hidden_states.ndim == 3, (
        f"hidden states must be batched. e.g. [B, MAX_TOKENS, K]."
        f"But got {hidden_states.size()}"
    )

    quant_type = ScalarType.from_id(quant_type_id)
    assert quant_type in [
        scalar_types.uint4,
        scalar_types.uint8b128,
        scalar_types.uint4b8,
        scalar_types.float8_e4m3fn,
        scalar_types.float4_e2m1f,
    ]

    bit4_scalar_types = [
        scalar_types.uint4,
        scalar_types.uint4b8,
        scalar_types.float4_e2m1f,
    ]
    num_bits = 4 if quant_type in bit4_scalar_types else 8

    B, BATCH_TOKENS_MAX, K = hidden_states.size()
    M = hidden_states.view(-1, K).size(0)
    E = w1.size(0)

    # Check constraints.
    assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
    assert hidden_states.dtype in [torch.float16, torch.bfloat16]
    assert expert_num_tokens.size(0) == E
    assert B == E, (
        "Batch must be as big as number of experts as the tokens"
        "are sorted into the batch/expert they belong to"
    )
    assert w1.size(1) * 16 == K, "Hidden size mismatch w1"
    assert w2.size(2) // (num_bits // 2) == K, "Hidden size mismatch w2"
    assert w1.is_contiguous(), "Expert weights1 must be contiguous"
    assert w2.is_contiguous(), "Expert weights2 must be contiguous"
    assert num_bits in [4, 8]

    # Technically, the tokens are already separated by their expert ids.
    # Hidden-States can just be squeezed to have just 2 dimensions,
    # [B * MAX_TOKENS, K] and top_k can be interpreted as just 1.
    topk = 1

    # TODO(varun) : Choose a decent block size like in fused_marlin_moe
    # Tune block_size_m based on expert capacity to reduce padding overhead.
    block_size_m = 64
    for b_m in [8, 16, 32, 48, 64]:
        if BATCH_TOKENS_MAX / b_m < 0.9:
            block_size_m = b_m
            break

    sorted_token_ids, expert_ids, num_tokens_post_padded = batched_moe_align_block_size(
        max_tokens_per_batch=BATCH_TOKENS_MAX,
        block_size=block_size_m,
        expert_num_tokens=expert_num_tokens,
    )

    # TODO (varun): This can be avoided by plumbing the marlin kernel to
    # ignore topk_weights when topk_weights_ptr is a nullptr.
    topk_weights = torch.ones(
        (M, topk), device=hidden_states.device, dtype=torch.float32
    )

    assert activation is not None
    output = _fused_marlin_moe(
        hidden_states=hidden_states.view(-1, K),
        w1=w1,
        w2=w2,
        bias1=bias1,
        bias2=bias2,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        topk_weights=topk_weights,
        num_topk=topk,
        quant_type=quant_type,
        apply_router_weight_on_input=apply_router_weight_on_input,
        activation=activation,
        activation_func=activation_func,
        activation_config=activation_config,
        expert_map=expert_map,
        block_size_m=block_size_m,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
        global_scale1=global_scale1,
        global_scale2=global_scale2,
        w1_zeros=w1_zeros,
        w2_zeros=w2_zeros,
        workspace=workspace,
        intermediate_cache13=intermediate_cache13,
        intermediate_cache2=intermediate_cache2,
        output=output.view(-1, K) if output is not None else output,
    )

    output = output.view(B, BATCH_TOKENS_MAX, K)

    return output


class MarlinExpertsBase(mk.FusedMoEExpertsModular):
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
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        return prepare_moe_mxfp4_layer_for_marlin(
            layer,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        # TODO (varun) : Enable activation quantization
        assert (
            quant_config.use_mxfp4_w4a16
            or quant_config.use_nvfp4_w4a16
            or quant_config.use_int4_w4a16
            or quant_config.use_int8_w8a16
            or quant_config.use_fp8_w8a16
        ), "Supports only {mxfp,nvfp,int}4_w4a16, int8_w8a16 or fp8_w8a16"

        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )
        # Round the inputs of both GEMMs to MXFP8 values when the experts were
        # trained against MXFP8 activations.
        self.emulate_mxfp8_activations = moe_config.qat_activation_key == kMxfp8Dynamic

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        p = current_platform
        return p.is_cuda() and p.has_device_capability((7, 5))

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def executed_activation_key(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> QuantKey | None:
        return None

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # TODO(rob): add int4, int8 as integrations
        # are migrated to use the oracle one-by-one.
        SUPPORTED_W = [
            kFp8Static128BlockSym,
            kFp8StaticChannelSym,
            kFp8StaticTensorSym,
            kMxfp4Static,
            kMxfp8Static,
            kNvfp4Static,
            kInt4Static,
            kInt8Static,
            kInt4Static32,
            kInt4StaticAsym,
            kInt4Static32Asym,
        ]
        return weight_key in SUPPORTED_W and activation_key is None

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        # Marlin uses apply_moe_activation() callback for activation,
        # so any activation supported there can be used here.
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        # One-sided FI-NVL all2all pairs with MarlinExperts fine (the
        # compressed-tensors MXFP4 path runs this exact combo); only the
        # two-sided kernels are unsupported here.
        return not moe_parallel_config.use_fi_nvl_two_sided_kernels

    @property
    def quant_type_id(self) -> int:
        if self.quant_config.use_int4_w4a16:
            if self.w1_zp is not None or self.w2_zp is not None:
                return scalar_types.uint4.id
            return scalar_types.uint4b8.id
        elif self.quant_config.use_int8_w8a16:
            return scalar_types.uint8b128.id
        elif self.quant_config.use_mxfp4_w4a16 or self.quant_config.use_nvfp4_w4a16:
            return scalar_types.float4_e2m1f.id
        elif (
            self.quant_config.use_fp8_w8a16
            and current_platform.fp8_dtype() == torch.float8_e4m3fn
        ):
            return scalar_types.float8_e4m3fn.id
        else:
            raise NotImplementedError("Unsupported quantization type.")

    def _maybe_emulate_act_quant(self, x: torch.Tensor) -> torch.Tensor:
        if not self.emulate_mxfp8_activations:
            return x
        return mxfp8_e4m3_quant_dequant(x)

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs,
    ) -> None:
        super().activation(activation, output, input, **kwargs)
        if self.emulate_mxfp8_activations:
            mxfp8_e4m3_quant_dequant(output, out=output)

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        assert w1.dim() == 3 and w2.dim() == 3

        E = w1.size(0)
        K = a1.size(-1)
        N = marlin_moe_intermediate_size(w1, w2)

        if a1.dim() == 2:
            # Make sure we are using the correct a1 (pre-permute).
            assert topk_ids.size(0) == a1.size(0), f"{topk_ids.size(0)} != {a1.size(0)}"
            M = a1.size(0)
        else:
            assert a1.dim() == 3
            assert a1.size(0) == E, f"{a1.size(0)} == {E}"
            M = a1.size(1)  # This is max_num_tokens

        assert topk_ids.dim() == 2
        topk = topk_ids.size(1)

        return E, M, N, K, topk


class MarlinExperts(LoRAExpertsMixin, MarlinExpertsBase):
    """Marlin-based fused MoE expert implementation."""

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
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
            prepare_fp8_moe_layer_for_marlin,
            prepare_mxfp8_moe_layer_for_marlin,
        )

        if getattr(layer, "weight_block_size", None) == [1, 32]:
            return prepare_mxfp8_moe_layer_for_marlin(
                layer, w13, w2, w13_scale, w2_scale
            )
        return prepare_fp8_moe_layer_for_marlin(layer, w13, w2, w13_scale, w2_scale)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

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
        # Modular Kernel provisions output buffer from workspace1. However in
        # the fused_marlin_moe() function, the final torch.sum(), is defined
        # essentially as,
        # `torch.sum(workspace1, dim=1, out=output)`
        # Having overlapping input and output tensors for torch.sum seems
        # error prone and depends on how the torch.sum is implemented.
        # For this reason we swap let the output buffer provision from
        # workspace2.

        # Workspace/IntermediateCache allocation matching fused_marlin_moe()
        # workspace1 = (M * topk * max(2 * N, K),)
        # workspace2 = (M * topk, N)

        # Workspace/IntermediateCache allocation accounting for output buffer
        # provisioning
        workspace1 = (M * topk, max(N, K))
        workspace2 = (M * topk * max(2 * N, K),)
        output = (M, K)

        return (workspace1, workspace2, output)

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
        assert self.w1_scale is not None
        assert self.w2_scale is not None

        hidden_states = self._maybe_emulate_act_quant(hidden_states)
        hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])
        ctx = self._lora_context
        if hooked and (apply_router_weight_on_input or ctx is not None):
            raise NotImplementedError(
                "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
                "router weights on the input nor LoRA."
            )
        if ctx is None:
            # The fused NVFP4 path lets GEMM2 apply global_scale2 in FP32
            # before casting, then weights and reduces the unweighted rows in
            # FP32, matching eager weighting of unweighted rows followed by
            # ops.moe_sum. The goal is this FP32 rounding contract, not lower
            # memory traffic versus kernel-side weighting. It intentionally
            # differs from legacy kernel-side weighting, which combines
            # topk_weights and global_scale2 in the output dtype. The remaining
            # fallback paths keep their existing contracts: expert_map, bias,
            # custom reductions, and builds without the op retain legacy GEMM2
            # kernel-side weighting; hooks retain unweighted GEMM2 rows for the
            # post-GEMM2 hook; input-side router weights are applied in GEMM1
            # with GEMM2 weighting disabled.
            use_fused_topk_sum = (
                not hooked
                and not apply_router_weight_on_input
                and self.w2_bias is None
                and self.quant_type_id == scalar_types.float4_e2m1f.id
                and self.g2_alphas is not None
                and expert_map is None
                and hidden_states.dtype in (torch.float16, torch.bfloat16)
                and topk_weights.dtype == torch.float32
                and output.dtype == hidden_states.dtype
                and hidden_states.is_contiguous()
                and topk_weights.is_contiguous()
                and topk_ids.is_contiguous()
                and output.is_contiguous()
                and workspace2.is_contiguous()
                and hidden_states.dim() == 2
                and topk_weights.dim() == 2
                and output.dim() == 2
                and topk_ids.dim() == 2
                and hidden_states.shape[0] > 0
                and hidden_states.shape[1] > 0
                and hidden_states.shape[1] % 8 == 0
                and topk_ids.shape[1] > 0
                and output.shape == hidden_states.shape
                and topk_weights.shape[0] == hidden_states.shape[0]
                and topk_weights.shape[1] == topk_ids.shape[1]
                and topk_ids.shape[0] == hidden_states.shape[0]
                and output.data_ptr() % 16 == 0
                and workspace2.data_ptr() % 16 == 0
                and getattr(self.moe_sum, "__func__", None) is MarlinExperts.moe_sum
                and ops.moe_topk_weighted_sum_supported(hidden_states.get_device())
            )

            def finalize_expert_output(input, output, topk_ids, expert_map):
                if use_fused_topk_sum:
                    ops.moe_topk_weighted_sum(input, topk_weights, output)
                    return
                if hooked:
                    self._run_post_gemm2_hook(
                        route_major_moe_output(
                            input, topk_weights, topk_ids, expert_map
                        ),
                        output,
                    )
                    return
                self.moe_sum(input, output, topk_ids, expert_map)

            fused_marlin_moe(
                hidden_states=hidden_states,
                w1=w1,
                w2=w2,
                bias1=self.w1_bias,
                bias2=self.w2_bias,
                w1_scale=self.w1_scale,
                w2_scale=self.w2_scale,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_scale1=self.g1_alphas,
                global_scale2=self.g2_alphas,
                w1_zeros=self.w1_zp,
                w2_zeros=self.w2_zp,
                quant_type_id=self.quant_type_id,
                apply_router_weight_on_input=apply_router_weight_on_input,
                global_num_experts=global_num_experts,
                activation=activation,
                activation_func=self.activation,
                activation_config=self.activation_config,
                moe_sum=finalize_expert_output,
                expert_map=expert_map,
                output=output,
                # Workspaces are swapped in workspace_shapes() to account for proper
                # output buffer allocation. Please refer to workspace_shapes().
                intermediate_cache13=workspace2,
                intermediate_cache2=workspace13,
                mul_topk_weights_in_gemm2=not hooked and not use_fused_topk_sum,
            )
            return

        # LoRA path: wrap activation_func and moe_sum to inject LoRA at the
        # two natural injection points.
        #
        # Marlin uses moe_align_block_size (same as TritonExperts) so
        # intermediate_cache1 is indexed by flat (token, expert) pair index,
        # which is compatible with add_lora_fused_moe's scatter mechanism.

        M = hidden_states.size(0)
        top_k_num = topk_ids.size(1)
        lora_state: dict = {}

        def activation_with_lora(
            act_enum: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            topk_ids: torch.Tensor | None = None,
            expert_map: torch.Tensor | None = None,
        ) -> None:
            # act_input  = intermediate_cache1 (M*topk, 2N for gated)
            # act_output = intermediate_cache2 (M*topk, N)

            (
                sorted_token_ids_lora,
                expert_ids_lora,
                num_tokens_post_padded_lora,
                token_lora_mapping,
            ) = self.apply_w13_lora(
                ctx,
                y=act_input,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                expert_map=expert_map,
                w1=w1,
                w2=w2,
                num_tokens=M,
                top_k_num=top_k_num,
            )
            lora_state.update(
                {
                    "sorted": sorted_token_ids_lora,
                    "eids": expert_ids_lora,
                    "npad": num_tokens_post_padded_lora,
                    "tlm": token_lora_mapping,
                }
            )
            self.activation(
                act_enum,
                act_output,
                act_input,
                topk_ids=topk_ids,
                expert_map=expert_map,
            )
            lora_state["cache2"] = act_output

        def moe_sum_with_lora(
            moe_out: torch.Tensor,
            out: torch.Tensor,
            topk_ids: torch.Tensor,
            expert_map: torch.Tensor | None,
        ) -> None:
            # moe_out shape: (M, topk, K)
            self.apply_w2_lora(
                ctx,
                y=moe_out,
                x=lora_state["cache2"],
                topk_weights=topk_weights,
                sorted_token_ids_lora=lora_state["sorted"],
                expert_ids_lora=lora_state["eids"],
                num_tokens_post_padded_lora=lora_state["npad"],
                token_lora_mapping=lora_state["tlm"],
                num_tokens=M,
                w1=w1,
                w2=w2,
                top_k_num=top_k_num,
            )
            self.moe_sum(moe_out, out, topk_ids, expert_map)

        return fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=activation_with_lora,
            activation_config=self.activation_config,
            moe_sum=moe_sum_with_lora,
            expert_map=expert_map,
            output=output,
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
        )

    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        if expert_map is not None:
            ops.moe_sum(input, output, topk_ids, expert_map)
        else:
            ops.moe_sum(input, output)


class BatchedMarlinExperts(MarlinExpertsBase):
    """Batched Marlin-based fused MoE expert implementation."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int,
        num_dispatchers: int,
    ):
        super().__init__(
            moe_config=moe_config,
            quant_config=quant_config,
            max_num_tokens=max_num_tokens,
            num_dispatchers=num_dispatchers,
        )

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceDelegate()

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_masked_supported(activation)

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
        assert self.num_dispatchers is not None
        assert self.max_num_tokens is not None
        num_dispatchers = self.num_dispatchers
        num_experts = local_num_experts
        max_num_tokens = self.max_num_tokens
        workspace13 = (num_experts * max_num_tokens * num_dispatchers, max(K, N * 2))
        workspace2 = (num_experts * max_num_tokens * num_dispatchers, N)
        output = (num_experts, max_num_tokens * num_dispatchers, K)
        return (workspace13, workspace2, output)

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
        assert expert_tokens_meta is not None, "Num valid tokens per batch is required"
        hidden_states = self._maybe_emulate_act_quant(hidden_states)

        def activation_func(
            act: MoEActivation,
            act_output: torch.Tensor,
            act_input: torch.Tensor,
            *,
            topk_ids: torch.Tensor | None = None,
            expert_map: torch.Tensor | None = None,
        ) -> None:
            num_experts, max_num_tokens = hidden_states.shape[:2]
            self.activation(
                act,
                act_output.view(num_experts, max_num_tokens, -1),
                act_input.view(num_experts, max_num_tokens, -1),
                topk_ids=topk_ids,
                expert_map=expert_map,
                valid_token_counts=expert_tokens_meta.expert_num_tokens,
            )

        return batched_fused_marlin_moe(
            hidden_states=hidden_states,
            expert_num_tokens=expert_tokens_meta.expert_num_tokens,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            expert_map=expert_map,
            output=output,
            intermediate_cache13=workspace13,
            intermediate_cache2=workspace2,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            activation_func=activation_func,
            activation_config=self.activation_config,
        )
