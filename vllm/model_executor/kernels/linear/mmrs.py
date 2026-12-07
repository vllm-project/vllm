# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused GEMM + reduce-scatter (MMRS) kernels for RowParallelLinear.

At a sequence-parallel boundary a row-parallel projection with
`reduce_results=False` reduce-scatters its partial outputs along the token
dimension. An MMRS kernel fuses the GEMM and the reduce-scatter; the layer
falls back to the QuantMethod GEMM followed by a plain reduce-scatter
whenever no kernel is selected or `should_run` declines a particular forward.
"""

from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.model_executor.kernels.linear.collective import (
    CollectiveLinearFactory,
    CollectiveLinearKernel,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.model_executor.layers.linear import RowParallelLinear


class MMRSKernel(CollectiveLinearKernel):
    """Fused GEMM + reduce-scatter for a sequence-parallel RowParallelLinear.

    `__call__` receives the full-width input `[num_tokens,
    input_size_per_partition]` and returns this rank's reduced shard
    `[num_tokens / tp_size, output_size]` without bias. Row-parallel layers
    with `reduce_results=False` never fuse a bias into the GEMM, so no bias
    handling is needed here.
    """


class GemmRsArMMRSKernel(MMRSKernel):
    """SM100 NVIDIA backend adapting the process-wide cute-dsl `GemmRsAr`.

    Reuses the `GemmRsAr` symmetric workspace, rendezvous and warmup in its
    reduce-scatter mode instead of adding a second torch symmetric-memory
    GEMM-RS implementation.
    """

    def __init__(
        self,
        min_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Optional token window on top of the backend's own threshold.

        Models that measured a break-even point above the backend default
        register a subclass with the window baked in (see the model's
        `MMRSFactory` registration) instead of accepting every forward the
        backend would fuse.
        """
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens

    @classmethod
    def can_implement(
        cls, layer: "RowParallelLinear", vllm_config: "VllmConfig"
    ) -> bool:
        # Config-level gates only, mirroring maybe_init_gemm_rs_ar;
        # weight-level checks run in initialize through GemmRsAr.can_run once
        # the workspace exists. The kernel reads the base weight and has no
        # LoRA epilogue, so it is unavailable when LoRA is enabled.
        parallel_config = vllm_config.parallel_config
        tp_size = parallel_config.tensor_parallel_size
        return (
            envs.VLLM_ENABLE_GEMM_RS
            and vllm_config.lora_config is None
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(100)
            and not parallel_config.use_ubatching
            and vllm_config.model_config.dtype == torch.bfloat16
            and 1 < tp_size <= 16
            and 128 % tp_size == 0
            and layer.output_size % 128 == 0
        )

    def initialize(self, layer: "RowParallelLinear", vllm_config: "VllmConfig") -> bool:
        from vllm.model_executor.kernels.linear.cute_dsl import gemm_rs_ar

        # The process-wide singleton is bound to one mode and output width.
        existing = gemm_rs_ar.current_gemm_rs_ar()
        if existing is not None and (
            existing.all_reduce or layer.output_size != existing.N
        ):
            return False
        if not gemm_rs_ar.maybe_init_gemm_rs_ar(
            vllm_config, N=layer.output_size, all_reduce=False
        ):
            return False
        self._gemm_rs_ar = gemm_rs_ar.get_gemm_rs_ar()
        if not self._gemm_rs_ar.can_run(layer):
            self._gemm_rs_ar.warn_incompatible_projection()
            return False
        return True

    def should_run(
        self, x: torch.Tensor, forward_context: "ForwardContext | None"
    ) -> bool:
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation,
        )

        data = x.data if isinstance(x, QuantizedActivation) else x
        if not isinstance(data, torch.Tensor) or data.ndim != 2:
            return False
        num_tokens = data.shape[0]
        if self.min_tokens is not None and num_tokens < self.min_tokens:
            return False
        if self.max_tokens is not None and num_tokens > self.max_tokens:
            return False
        return self._gemm_rs_ar.should_run(data)

    def __call__(self, x: torch.Tensor, layer: "RowParallelLinear") -> torch.Tensor:
        return self._gemm_rs_ar.apply(x, layer)

    def warmup(self) -> None:
        from vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar import (
            warmup_gemm_rs_ar,
        )

        warmup_gemm_rs_ar()


class MMRSFactory(CollectiveLinearFactory):
    """The factory selecting an MMRS kernel for one RowParallelLinear.

    Models opt a layer into fused GEMM + reduce-scatter by passing
    `fused_gemm_comms=True` to the layer; the layer binds the kernel this
    factory selects: built-in backends are registered as generic, and a
    model needing its own kernel registers it here for its model type.
    """

    @classmethod
    def create(
        cls, layer: "RowParallelLinear", vllm_config: "VllmConfig"
    ) -> "MMRSKernel | None":
        """Create the kernel for `layer`, or None to keep the unfused path."""
        kernel = super().create(layer, vllm_config)
        assert kernel is None or isinstance(kernel, MMRSKernel)
        return kernel

    @classmethod
    def _register_defaults(cls) -> None:
        cls.register(GemmRsArMMRSKernel)
