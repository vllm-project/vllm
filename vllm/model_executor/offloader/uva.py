# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UVA-based CPU offloading using Unified Virtual Addressing."""

from collections.abc import Generator
from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.func import functional_call

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import BaseOffloader, should_pin_memory
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.mem_utils import format_gib
from vllm.utils.platform_utils import is_uva_available

logger = init_logger(__name__)


class UVAOffloader(BaseOffloader):
    """Offloader using Unified Virtual Addressing (UVA) for zero-copy access.

    This offloader moves parameters to pinned CPU memory and creates CUDA views
    using UVA. The GPU can then directly access the CPU memory without explicit
    transfers, at the cost of PCIe bandwidth (slower than GPU memory).

    When UVA is disabled via env var, falls back to a functional_call-based
    approach that moves parameters on-demand.

    Args:
        cpu_offload_max_bytes: Maximum bytes to offload to CPU.
        cpu_offload_params: Set of parameter name segments to selectively
            offload. If empty, all parameters are eligible up to the byte limit.

    """

    supports_tower_offload = True

    def __init__(
        self,
        cpu_offload_max_bytes: int,
        cpu_offload_params: set[str] | None = None,
    ):
        self.cpu_offload_max_bytes = cpu_offload_max_bytes
        self.cpu_offload_bytes = 0
        self.cpu_offload_params = cpu_offload_params or set()

        self.pin_memory = should_pin_memory()
        self.uva_offloading = (
            is_uva_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        )

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
        prefix: str = "",
    ) -> list[nn.Module]:
        """Wrap modules with UVA offloading."""
        if prefix:
            prefix = f"{prefix}."
        modules = [
            self._maybe_offload_to_cpu(module, prefix) for module in modules_generator
        ]
        if self.cpu_offload_bytes > 0:
            self._log_offloaded_bytes()
        return modules

    def _log_offloaded_bytes(self) -> None:
        logger.info(
            "Total CPU offloaded parameters: %s",
            format_gib(self.cpu_offload_bytes),
        )

    def targets(self, param_name: str) -> bool:
        """Whether `cpu_offload_params` selects the parameter `param_name`."""
        # Dots match full segments only: "experts.w2_weight" matches
        # "mlp.experts.w2_weight" but not "mlp.experts.w2_weight_scale".
        return not self.cpu_offload_params or any(
            f".{param}." in f".{param_name}." for param in self.cpu_offload_params
        )

    def targets_head(self, param_name: str) -> bool:
        """Require an explicit lm_head selector matching this specific parameter."""
        return any(
            "lm_head" in selector.split(".") and f".{selector}." in f".{param_name}."
            for selector in self.cpu_offload_params
        )

    def offload_embedding(
        self, module: nn.Module, name: str, *, is_head: bool = False
    ) -> None:
        """Select directly constructed embeddings only for explicit UVA filters."""
        if not self.uva_offloading or not self.cpu_offload_params:
            return
        before = self.cpu_offload_bytes
        self._maybe_offload_to_cpu(
            module, f"{name}." if name else "", is_head=is_head, strict_budget=True
        )
        if self.cpu_offload_bytes > before:
            self._log_offloaded_bytes()

    def _maybe_offload_to_cpu(
        self,
        module: nn.Module,
        prefix: str = "",
        *,
        is_head: bool = False,
        strict_budget: bool = False,
    ) -> nn.Module:
        """Offload module parameters to CPU using UVA if budget allows."""
        if (params := next(module.parameters(), None)) is None:
            return module

        device = params.device

        if device == torch.device("cpu"):
            return module

        if not strict_budget and self.cpu_offload_bytes >= self.cpu_offload_max_bytes:
            return module

        # offload parameters to CPU
        # use pin_memory if possible, which helps cudagraph capture speed
        offloaded_parameters = False
        for name, p in module.named_parameters():
            if (
                not strict_budget
                and self.cpu_offload_bytes >= self.cpu_offload_max_bytes
            ):
                # we use per-parameter offloading
                # one module might have some parameters offloaded and some not
                break

            # Skip parameters an earlier wrap_modules call already offloaded.
            # The UVA path leaves p.device as the accelerator (a view of CPU
            # memory), so the marker is the only way to recognize those.
            if p.device.type == "cpu" or getattr(p, "_vllm_is_uva_offloaded", False):
                continue
            targets = self.targets_head if is_head else self.targets
            if not targets(f"{prefix}{name}"):
                continue
            # Online quantization creates meta weights and replaces them after
            # loading; they have no data to offload.
            # TODO: offload the quantized weights once they exist.
            if p.is_meta:
                logger.warning_once(
                    "CPU offloading skips weights that online quantization "
                    "creates at load time: they stay in GPU memory."
                )
                continue

            if strict_budget:
                remaining = max(0, self.cpu_offload_max_bytes - self.cpu_offload_bytes)
                if p.nbytes > remaining:
                    logger.warning_once(
                        "Skipping CPU offload of %s: requires %d bytes, "
                        "but only %d bytes remain in the CPU offload budget.",
                        f"{prefix}{name}",
                        p.nbytes,
                        remaining,
                    )
                    continue

            cpu_data = p.data.to(device="cpu")
            if self.pin_memory:
                cpu_data = cpu_data.pin_memory()

            if not self.uva_offloading:
                p.data = cpu_data
            else:
                p.data = current_platform.get_accelerator_view_from_cpu_tensor(cpu_data)
                p._vllm_is_uva_offloaded = True

            self.cpu_offload_bytes += p.data.numel() * p.data.element_size()
            offloaded_parameters = True

        if offloaded_parameters and not self.uva_offloading:
            original_forward = module.forward

            def forward(*args, **kwargs):
                module.forward = original_forward
                with nullcontext() if self.pin_memory else gpu_sync_allowed():
                    device_state = {
                        # here we blindly call `to(device)`
                        # if the parameter is already on the device,
                        # it will be a no-op
                        k: v.to(device, non_blocking=True)
                        for k, v in module.state_dict().items()
                    }

                # set `tie_weights=False` as tied weights in original model
                # become untied when calling .to(device) individually
                output = functional_call(
                    module,
                    device_state,
                    args=args,
                    kwargs=kwargs,
                    tie_weights=False,
                )
                module.forward = forward
                return output

            module.forward = forward

        return module
