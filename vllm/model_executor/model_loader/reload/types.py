# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from inspect import BoundArguments

import torch

__all__ = [
    "LayerTensors",
    "LayerReloadingInfo",
    "WeightReloadValidator",
    "validate_weight_reload",
]

# encodes both parameters and buffers separately
LayerTensors = tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]


class WeightReloadValidator(ABC):
    """Opt-in validation for modules with weight reload restrictions."""

    @abstractmethod
    def validate_weight_reload(self) -> None:
        """Raise if reloading is unsupported, before any weights are written."""


def validate_weight_reload(model: torch.nn.Module) -> None:
    """Run every module's reload validation, before any weights are written."""
    for module in model.modules():
        if isinstance(module, WeightReloadValidator):
            module.validate_weight_reload()


@dataclass(slots=True)
class LayerReloadingInfo:
    # model format metadata, recorded by `record_metadata_for_reloading`
    restore_metadata: LayerTensors

    # device to materialize layers with, recorded by `record_metadata_for_reloading`
    restore_device: torch.device

    # materialize on the CPU instead: online quantization of a layer that the
    # UVA offloader targets stages its full-precision weights there
    stage_on_cpu: bool = False

    # track how many elements are ready for loading, used by `online_process_loader`
    load_numel: int = 0
    load_numel_total: int | None = None
    defer_processing: bool = False

    # used by `online_process_loader` to buffer args and tensors until ready to load
    loaded_weights: list[tuple[str, BoundArguments]] = field(default_factory=list)

    # kernel formatted tensors, copied into by `_layerwise_process` when reloading
    kernel_tensors: LayerTensors | None = None

    # non-persistent buffer names captured with `kernel_tensors`, so buffer
    # persistence survives `_non_persistent_buffers_set` being mutated during reload
    kernel_non_persistent_buffers: set[str] = field(default_factory=set)

    def reset(self):
        self.__init__(  # type: ignore[misc]
            restore_metadata=self.restore_metadata,
            restore_device=self.restore_device,
            stage_on_cpu=self.stage_on_cpu,
        )

    def can_load(self) -> bool:
        return self.load_numel_total is not None
