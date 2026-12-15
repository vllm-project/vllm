# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer batch-invariant bf16 MoE experts on Blackwell (SM10x).

Runs FlashInfer's `BatchInvariantBf16Config` backend through its unified
`MoELayer` on vLLM's top-k ids and weights. Every output row depends only on
the token's own hidden state, its top-k routes and the expert weights, and the
top-k combine is a fixed slot-order fp32 fold. Opt-in with
`--moe-backend flashinfer_batch_invariant` under `VLLM_BATCH_INVARIANT=1`.
The gate/up rows are interleaved once at load time (the
`FLASHINFER_BATCH_INVARIANT` branch of `convert_to_unquantized_kernel_format`).
"""

from typing import Any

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
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_batch_invariant_moe_bf16

_SUPPORTED_ACTIVATIONS = (MoEActivation.SILU, MoEActivation.RELU2_NO_MUL)


def flashinfer_bi_activation(
    activation: MoEActivation, activation_config: ApplyMoEActivationConfig
) -> Any:
    """The FlashInfer typed activation that computes vLLM's `activation`.

    - SILU: `SwiGLU`, with vLLM's gate/up clamp when `clamp_limit` is set
      (vLLM's SILU ignores alpha/beta).
    - RELU2_NO_MUL: `ReLU2`.
    """
    from flashinfer.fused_moe import ReLU2, SwiGLU

    if activation == MoEActivation.SILU:
        limit = activation_config.clamp_limit
        return SwiGLU() if limit is None else SwiGLU(limit=float(limit))
    assert activation == MoEActivation.RELU2_NO_MUL, activation
    return ReLU2()


class FlashInferBatchInvariantExperts(mk.FusedMoEExpertsModular):
    """bf16 MoE experts on FlashInfer's batch-invariant MoE classes.

    The kernel applies the top-k weights and reduces internally. Expert
    parallelism and expert biases are not supported.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        assert quant_config.quant_dtype is None, (
            "FlashInferBatchInvariantExperts supports unquantized MoE only"
        )
        assert quant_config.weight_quant_dtype is None, (
            "FlashInferBatchInvariantExperts supports unquantized MoE only"
        )
        from flashinfer.fused_moe import (
            BackendOptions,
            BatchInvariantBf16Config,
            ExecutionConfig,
            ExpertConfig,
            MoEConfig,
            MoEFinalizeConfig,
            MoELayer,
            QuantConfig,
            RoutingConfig,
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
                quant=QuantConfig(),
                experts=ExpertConfig(
                    intermediate_size=moe_config.intermediate_size_per_partition
                ),
                activation=self._fi_activation,
                backend=BackendOptions((BatchInvariantBf16Config(),)),
                execution=ExecutionConfig(
                    tune_max_num_tokens=fi_moe_largest_bucket(moe_config)
                ),
                finalize=MoEFinalizeConfig(do_finalize=True),
            ),
            device=torch.device(moe_config.device),
        )
        # The weight pack of the last (w1, w2) storage seen by `apply`.
        self._weights_key: tuple[int, int] | None = None
        self._weights: Any = None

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
        from flashinfer.fused_moe.batch_invariant.api import MAX_E
        from flashinfer.fused_moe.batch_invariant.spec import MAX_TOP_K

        if moe_config.num_experts > MAX_E:
            return False, f"kernel supports at most {MAX_E} experts"
        if moe_config.experts_per_token > MAX_TOP_K:
            return False, f"kernel supports top-k of at most {MAX_TOP_K}"
        if moe_config.intermediate_size_per_partition % 8:
            return False, (
                "kernel requires the per-partition intermediate size to be a "
                "multiple of 8"
            )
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

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) == (None, None)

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
        # 16-byte bf16 token rows.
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
        # FlashInfer allocates the intermediate buffers.
        return (0,), (0,), (M, K)

    def _weight_pack(self, w1: torch.Tensor, w2: torch.Tensor) -> Any:
        """The FlashInfer weight pack over the layer's current parameters.

        `w1` already holds FlashInfer's interleaved gate/up rows. Built from
        the tensors `apply` receives, so a weight update that copies into the
        parameters' storage is read by the next call without a rebuild.
        """
        key = (w1.data_ptr(), w2.data_ptr())
        if key != self._weights_key:
            from flashinfer.fused_moe import MoEWeightPack
            from flashinfer.fused_moe.batch_invariant.api import MoEWeights
            from flashinfer.fused_moe.batch_invariant.runner import (
                BatchInvariantMoeRunner,
            )
            from flashinfer.fused_moe.batch_invariant.spec import activation_of

            chain = activation_of(self._fi_activation)
            pack = MoEWeightPack({})
            pack.prepare_for(
                BatchInvariantMoeRunner.backend_key,
                MoEWeights.prepare(
                    w1,
                    w2,
                    interleaved=True,
                    gated=chain.gated,
                    act=chain.act,
                    params=chain.params,
                ).view(),
            )
            self._weights_key, self._weights = key, pack
        return self._weights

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

        assert a1q_scale is None and a2_scale is None
        if hidden_states.shape[0] == 0:
            return
        if apply_router_weight_on_input:
            # The weights are already applied to the input.
            token_final_scales = torch.ones_like(topk_weights, dtype=torch.float32)
        else:
            token_final_scales = topk_weights.to(torch.float32)
        result = self._layer(
            MoEActivationPack(
                hidden_states,
                None,
                topk_ids=topk_ids.to(torch.int32),
                topk_weights=token_final_scales,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            ),
            self._weight_pack(w1, w2),
        )
        # FlashInfer's batch-invariant runners allocate their own output.
        output.copy_(result)
