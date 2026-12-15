# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark MoE on XPU: the platform's MoE methods plus the post-expert norm.

The post-expert norm runs before the top-k reduction, so ``XPUExperts`` stops
after GEMM2 and hands the reduction to it through its ``post_gemm2_hook``.
"""

from collections.abc import Iterable

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.models.muse_spark.nvidia.muse_moe_runner import (
    MuseMoERunner as MuseMoERunnerBase,
)
from vllm.models.muse_spark.nvidia.muse_moe_runner import (
    MuseSparkRoutedExperts as NvidiaMuseSparkRoutedExperts,
)
from vllm.models.muse_spark.nvidia.muse_moe_runner import validate_deployment

logger = init_logger(__name__)


class MuseSparkRoutedExperts(NvidiaMuseSparkRoutedExperts):
    """Muse Spark experts on the XPU MoE methods.

    Besides the consolidated tensors, loads the per-expert
    ``<e>.{gate,up,down}_proj.*`` tensors of llm_compressor exports, such as the
    auto-round MXFP4 checkpoint, through the generic expert mapping.
    """

    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        validate_deployment(moe_config, kernel_routes=False)
        return RoutedExperts._get_quant_method(self, prefix, quant_config, moe_config)

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        consolidated: list[tuple[str, torch.Tensor]] = []

        def per_expert() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                if name.partition(".")[0].isdigit():
                    yield name, tensor
                else:
                    consolidated.append((name, tensor))

        yield from RoutedExperts.load_weights(self, per_expert())
        if consolidated:
            yield from super().load_weights(consolidated)


class MuseMoERunner(MuseMoERunnerBase):
    """Hands the post-expert norm to ``XPUExperts`` once its kernel is built."""

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        quant_method = self.routed_experts.quant_method
        moe_kernel = getattr(quant_method, "moe_kernel", None)
        experts = None if moe_kernel is None else moe_kernel.fused_experts
        if not isinstance(experts, XPUExperts):
            raise NotImplementedError(
                f"{self.routed_experts.layer_name}: the Muse Spark post-expert "
                f"norm needs XPUExperts, got {type(experts).__name__} from "
                f"{type(quant_method).__name__}."
            )
        if not experts.supports_post_gemm2_hook:
            raise NotImplementedError(
                f"{self.routed_experts.layer_name}: the Muse Spark post-expert "
                "norm needs XpuFusedMoe.apply(finalize=False), which "
                f"{type(experts).__name__} does not provide; use the default XPU "
                "MoE backend with a vllm-xpu-kernels build that supports it."
            )
        experts.post_gemm2_hook = self.post_expert_finalize
        logger.info_once(
            "Muse Spark post-expert norm attached to %s.", type(experts).__name__
        )


__all__ = ["MuseMoERunner", "MuseSparkRoutedExperts"]
