# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.reload.layerwise import (
    _get_original_loader,
    get_layerwise_info,
)
from vllm.model_executor.model_loader.reload.meta import materialize_layer
from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo
from vllm.model_executor.model_loader.reload.utils import get_layer_tensors
from vllm.model_executor.model_loader.weight_utils import (
    initialize_single_dummy_weight,
)


def _local_to_global_expert_ids(layer: nn.Module) -> list[int] | None:
    manager = getattr(layer, "expert_map_manager", None)
    if manager is None or getattr(layer, "local_num_experts", None) is None:
        return None
    local_to_global = getattr(manager, "local_to_global_expert_ids", None)
    if local_to_global is None:
        return None
    return local_to_global()


class DummyModelLoader(BaseModelLoader):
    """Model loader that will set model weights to random values."""

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def download_model(self, model_config: ModelConfig) -> None:
        pass  # Nothing to download

    def _dummy_weight_kwargs(self, tensor: torch.Tensor) -> dict[str, float]:
        return {}

    def _initialize_layer_dummy_weights(
        self,
        layer: nn.Module,
        module_name: str,
        *,
        skip_non_persistent: bool,
    ) -> None:
        expert_ids = _local_to_global_expert_ids(layer)
        for name, tensor in get_layer_tensors(layer).items():
            if skip_non_persistent and name in layer._non_persistent_buffers_set:
                continue
            qualified_name = f"{module_name}.{name}" if module_name else name
            kwargs = self._dummy_weight_kwargs(tensor)
            if (
                expert_ids is not None
                and getattr(tensor, "dummy_weight_value", None) is None
                and tensor.ndim > 0
                and tensor.shape[0] == len(expert_ids)
            ):
                for local_id, global_id in enumerate(expert_ids):
                    initialize_single_dummy_weight(
                        tensor[local_id : local_id + 1],
                        name=f"{qualified_name}[expert {global_id}]",
                        **kwargs,
                    )
            else:
                initialize_single_dummy_weight(tensor, name=qualified_name, **kwargs)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        for module_name, layer in model.named_modules():
            info = get_layerwise_info(layer)
            if info.can_load():
                self._process_online_quant_layer(layer, info, module_name)
            else:
                # NOTE(woosuk): For accurate performance evaluation, we assign
                # random values to the weights.
                # Initialize only local tensors: state_dict() would recursively
                # initialize descendants that model.modules() also visits.
                # Exclude nonpersistent buffers, matching state_dict().
                self._initialize_layer_dummy_weights(
                    layer, module_name, skip_non_persistent=True
                )

    def _process_online_quant_layer(
        self,
        layer: nn.Module,
        info: LayerReloadingInfo,
        module_name: str = "",
    ) -> None:
        """Materialize, apply dummy weights, and run quantization processing."""
        materialize_layer(layer, info)

        self._initialize_layer_dummy_weights(
            layer, module_name, skip_non_persistent=False
        )

        for param in get_layer_tensors(layer).values():
            param.weight_loader = _get_original_loader(param)

        quant_method = getattr(layer, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(layer)

        info.reset()
