# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.distributed.utils import verify_group_size_divides_partition
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    _user_moe_activation_override_is_set,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.mxfp4 import PackedMxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_BLOCK_SIZE,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kMxfp4Dynamic,
)


class CompressedTensorsW4A4Mxfp4MoEMethod(PackedMxfp4MoEMethod):
    """Packed MXFP4 checkpoints with optional MXFP4 activations."""

    def _select_backend(
        self,
    ) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts] | None]:
        if (
            self.moe.moe_backend == "deep_gemm"
            and self.activation_key == kMxfp4Dynamic
            and not envs.VLLM_STRICT_QUANT_SCHEME
            and not _user_moe_activation_override_is_set()
        ):
            # An explicit DeepGEMM choice used its native block FP8 on main.
            return select_mxfp4_moe_backend(self.moe, activation_key=kFp8Dynamic128Sym)
        return super()._select_backend()

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if self.moe.tp_size > 1 and not self.moe.tp_shard_with_padding:
            # The checkpoint's TP offsets use the unpadded width.
            shard_size = self.moe.intermediate_size_per_partition_unpadded
            assert shard_size is not None
            verify_group_size_divides_partition(
                shard_size,
                OCP_MX_BLOCK_SIZE,
                getattr(layer, "layer_name", None),
                " or enabling expert parallelism",
            )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
