import torch

from vllm.model_executor.layers.fused_moe import modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceDelegate,
)
from vllm.platforms import current_platform


class CRIBatchedXPUExperts(mk.FusedMoEExpertsModular):
    """Fixed-capacity experts using Xe3 grouped GEMMs for unquantized MoE."""

    @staticmethod
    def activation_format():
        return mk.FusedMoEActivationFormat.BatchedExperts

    @staticmethod
    def _supports_current_device():
        if not current_platform.is_xpu():
            return False
        return int(str(torch.xpu.get_device_properties().device_id), 0) == 0x674C

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        return weight_key is None and activation_key is None

    @staticmethod
    def _supports_activation(activation):
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_no_act_and_mul():
        return False

    @staticmethod
    def _supports_parallel_config(moe_parallel_config):
        return True

    def finalize_weight_and_reduce_impl(self):
        return TopKWeightAndReduceDelegate()

    def workspace_shapes(
        self, M, N, K, topk, global_num_experts, local_num_experts,
        expert_tokens_meta, activation,
    ):
        capacity = self.max_num_tokens * self.num_dispatchers
        return (0,), (0,), (local_num_experts, capacity, K)

    def apply(
        self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
        global_num_experts, expert_map, a1q_scale, a2_scale, workspace13,
        workspace2, expert_tokens_meta, apply_router_weight_on_input,
    ):
        from vllm_xpu_kernels.batched_moe import batched_moe

        assert expert_tokens_meta is not None and activation == MoEActivation.SILU
        batched_moe(
            output,
            hidden_states,
            w1.transpose(1, 2),
            w2.transpose(1, 2),
            expert_tokens_meta.expert_num_tokens,
            self.quant_config.w1_bias,
            self.quant_config.w2_bias,
        )