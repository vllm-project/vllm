# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.batched_xpu_utils import (
    batched_xpu_combine,
    batched_xpu_pack,
)
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
    TopKWeightAndReduceNaiveBatched,
)
from vllm.model_executor.layers.fused_moe.utils import (
    moe_kernel_quantize_input,
    normalize_scales_shape,
)


class BatchedPrepareAndFinalize(mk.FusedMoEPrepareAndFinalizeModular):
    """A reference prepare/finalize class that reorganizes the tokens into
    expert batched format, i.e. E x max_num_tokens x K.  This is the format
    that the batched dispatch/combine kernels use.
    """

    def __init__(
        self,
        max_num_tokens: int,
        num_local_experts: int,
        num_dispatchers: int,
        rank: int,
    ):
        super().__init__()
        self.max_num_tokens = max_num_tokens
        self.num_local_experts = num_local_experts
        self.rank = rank
        self.num_dispatchers_ = num_dispatchers

    @property
    def activation_format(self) -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.BatchedExperts

    def max_num_tokens_per_rank(self) -> int | None:
        return self.max_num_tokens

    def topk_indices_dtype(self) -> torch.dtype | None:
        return None

    def num_dispatchers(self) -> int:
        return self.num_dispatchers_

    def output_is_reduced(self) -> bool:
        return False

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if defer_input_quant:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support defer_input_quant=True. "
                "Please select an MoE kernel that accepts quantized inputs."
            )
        assert a1.dim() == 2
        assert topk_ids.dim() == 2
        assert topk_ids.size(0) == a1.size(0)

        if apply_router_weight_on_input:
            topk = topk_ids.size(1)
            # TODO: this only works for topK=1, will need to update for topK>1
            assert topk == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1.mul_(topk_weights.to(a1.dtype))

        num_tokens, hidden_dim = a1.size()
        topk = topk_ids.size(1)

        tokens_per_expert = torch.zeros(num_experts, dtype=torch.int, device=a1.device)

        num_local_experts = self.num_local_experts

        if quant_config.quant_dtype is None:
            b_type = a1.dtype
        else:
            b_type = quant_config.quant_dtype

        # One expert receives at most num_tokens rows, so max_num_tokens
        # (scheduler-wide) over-allocates by orders of magnitude at decode.
        capacity = min(self.max_num_tokens, num_tokens)

        b_a1 = torch.zeros(
            (num_local_experts, capacity, hidden_dim),
            dtype=b_type,
            device=a1.device,
        )

        if quant_config.is_quantized:
            scale_shape = quant_config.batched_scale_shape(
                num_local_experts, capacity, hidden_dim
            )

            b_a1_scale = torch.zeros(scale_shape, dtype=torch.float32, device=a1.device)
        else:
            assert quant_config.a1_scale is None
            b_a1_scale = None

        first_expert = num_local_experts * self.rank
        last_expert = first_expert + num_local_experts

        a1_scale = normalize_scales_shape(quant_config.a1_scale)

        if quant_config.quant_dtype is None:
            # Vectorized dispatch: compute the [E_local, T] hit mask and
            # per-expert slot offsets in one shot (single nonzero sync instead
            # of a launch-bound per-expert Python loop).
            local_ids = torch.arange(first_expert, last_expert, device=a1.device).view(
                -1, 1, 1
            )
            hits = (topk_ids.unsqueeze(0) == local_ids).any(dim=2)  # [E_local, T]
            tokens_per_expert[:num_local_experts] = hits.sum(dim=1).to(torch.int32)
            # slot of each token within its expert batch, preserving token order
            slots = hits.to(torch.int32).cumsum(dim=1) - 1  # [E_local, T]
            e_idx, t_idx = hits.nonzero(as_tuple=True)
            b_a1[e_idx, slots[e_idx, t_idx]] = a1[t_idx].to(b_type)
        else:
            for expert_id in range(first_expert, last_expert):
                topks = torch.any(topk_ids == expert_id, dim=1).flatten()
                rows = torch.count_nonzero(topks.flatten())
                if rows == 0:
                    continue
                idx = expert_id - first_expert
                tokens_per_expert[idx] = rows
                rhs = a1[: topks.numel()][topks]
                if a1_scale is not None:
                    if quant_config.is_per_act_token:
                        rhs_a1_scale = a1_scale[: topks.numel()][topks]
                    else:
                        rhs_a1_scale = a1_scale
                else:
                    rhs_a1_scale = None
                b_a1[idx, :rows, :], b_s = moe_kernel_quantize_input(
                    rhs,
                    rhs_a1_scale,
                    quant_config.quant_dtype,
                    quant_config.per_act_token_quant,
                    quant_config.block_shape,
                )
                assert b_s is not None
                if quant_config.is_per_act_token:
                    b_a1_scale[idx, :rows] = b_s[:rows]
                else:
                    b_a1_scale[idx, : b_s.shape[0]] = b_s

        assert b_a1_scale is None or b_a1_scale.ndim == 3

        expert_tokens_meta = mk.ExpertTokensMetadata(
            expert_num_tokens=tokens_per_expert, expert_num_tokens_cpu=None
        )

        return b_a1, b_a1_scale, expert_tokens_meta, None, None

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        if isinstance(weight_and_reduce_impl, TopKWeightAndReduceDelegate):
            weight_and_reduce_impl = TopKWeightAndReduceNaiveBatched(self.rank)
        weight_and_reduce_impl.apply(
            output=output,
            fused_expert_output=fused_expert_output,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )


class BatchedPrepareAndFinalizeDPEP(BatchedPrepareAndFinalize):
    """Gather DP tokens, batch local experts, then combine rank-local results."""

    def __init__(
        self, max_num_tokens: int, num_local_experts: int, dp_size: int
    ) -> None:
        super().__init__(
            max_num_tokens=max_num_tokens * dp_size,
            num_local_experts=num_local_experts,
            num_dispatchers=dp_size,
            rank=0,
        )
        self.max_tokens_per_rank = max_num_tokens
        self.dp_size = dp_size

    def max_num_tokens_per_rank(self) -> int:
        return self.max_tokens_per_rank

    def prepare(
        self,
        a1: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_experts: int,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
        quant_config: FusedMoEQuantConfig,
        defer_input_quant: bool = False,
    ) -> mk.PrepareResultType:
        if quant_config.is_quantized or defer_input_quant:
            raise NotImplementedError("Batched DP/EP requires unquantized inputs")
        if self.dp_size > 1:
            dispatched = get_ep_group().dispatch(a1, topk_weights, topk_ids)
            assert len(dispatched) == 3
            a1, topk_weights, topk_ids = dispatched
        if expert_map is not None:
            # Nonlocal experts map to -1 and do not contribute on this rank.
            topk_ids = expert_map[topk_ids.long()]
        if a1.size(0) > self.max_num_tokens:
            raise ValueError("Gathered tokens exceed batched DP/EP capacity")
        if apply_router_weight_on_input:
            assert topk_ids.size(1) == 1, (
                "apply_router_weight_on_input is only implemented for topk=1"
            )
            a1.mul_(topk_weights.to(a1.dtype))
        batched, counts = batched_xpu_pack(a1, topk_ids, self.num_local_experts)
        metadata = mk.ExpertTokensMetadata(
            expert_num_tokens=counts, expert_num_tokens_cpu=None
        )
        return batched, None, metadata, topk_ids, topk_weights

    def finalize(
        self,
        output: torch.Tensor,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
        weight_and_reduce_impl: mk.TopKWeightAndReduce,
    ) -> None:
        combined = (
            torch.empty(
                (topk_ids.size(0), output.size(-1)),
                dtype=output.dtype,
                device=output.device,
            )
            if self.dp_size > 1
            else output
        )
        batched_xpu_combine(
            combined,
            fused_expert_output,
            topk_ids,
            topk_weights,
            apply_router_weight_on_input,
        )
        if self.dp_size > 1:
            get_ep_group().combine_into_output(combined, output)
