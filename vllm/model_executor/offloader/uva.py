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
from vllm.utils.pinned_memory import empty_pinned_like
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
        modules = []
        fallback_devices: dict[nn.Parameter, torch.device] = {}
        for module in modules_generator:
            modules.append(module)
            self._maybe_offload_to_cpu(module, prefix, fallback_devices)

        # A parameter selected in one layer may also be used by another.
        if fallback_devices:
            for module in modules:
                self._wrap_fallback(module, fallback_devices)
        if self.cpu_offload_bytes > 0:
            logger.info(
                "Total CPU offloaded parameters: %s",
                format_gib(self.cpu_offload_bytes),
            )
        return modules

    def targets(self, param_name: str) -> bool:
        """Whether `cpu_offload_params` selects the parameter `param_name`."""
        # Dots match full segments only: "experts.w2_weight" matches
        # "mlp.experts.w2_weight" but not "mlp.experts.w2_weight_scale".
        return not self.cpu_offload_params or any(
            f".{param}." in f".{param_name}." for param in self.cpu_offload_params
        )

    def _maybe_offload_to_cpu(
        self,
        module: nn.Module,
        prefix: str,
        fallback_devices: dict[nn.Parameter, torch.device],
    ) -> None:
        """Offload module parameters to CPU using UVA if budget allows."""
        for name, p in module.named_parameters():
            if self.cpu_offload_bytes >= self.cpu_offload_max_bytes:
                break

            # Skip parameters an earlier wrap_modules call already offloaded.
            # The UVA path leaves p.device as the accelerator (a view of CPU
            # memory), so the marker is the only way to recognize those.
            if p.device.type == "cpu" or getattr(p, "_vllm_is_uva_offloaded", False):
                continue
            if not self.targets(f"{prefix}{name}"):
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

            if self.pin_memory:
                cpu_data = empty_pinned_like(p.data).copy_(p.data)
            else:
                cpu_data = p.data.to(device="cpu")

            if not self.uva_offloading:
                fallback_devices[p] = p.device
                p.data = cpu_data
            else:
                p.data = current_platform.get_accelerator_view_from_cpu_tensor(cpu_data)
                p._vllm_is_uva_offloaded = True

            self.cpu_offload_bytes += p.data.numel() * p.data.element_size()

    def _wrap_fallback(
        self, module: nn.Module, fallback_devices: dict[nn.Parameter, torch.device]
    ) -> None:
        offloaded = {
            name: fallback_devices[p]
            for name, p in module.named_parameters(remove_duplicate=False)
            if p in fallback_devices
        }
        if not offloaded:
            return
        buffer_device = next(iter(offloaded.values()))
        original_forward = module.forward

        def forward(*args, **kwargs):
            with nullcontext() if self.pin_memory else gpu_sync_allowed():
                # Weight processing can replace parameters. Resolve current
                # objects by name, preserving aliases and persistent buffers.
                state = module.state_dict(keep_vars=True)
                staged = {}
                for name, value in state.items():
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.device.type != "cpu"
                    ):
                        continue
                    if isinstance(value, nn.Parameter) and name not in offloaded:
                        continue
                    if id(value) not in staged:
                        device = offloaded.get(name, buffer_device)
                        staged[id(value)] = value.to(device, non_blocking=True)
                device_state = {
                    name: staged[id(value)]
                    for name, value in state.items()
                    if id(value) in staged
                }

            module.forward = original_forward
            try:
                return functional_call(
                    module, device_state, args=args, kwargs=kwargs, tie_weights=False
                )
            finally:
                module.forward = forward

        module.forward = forward
