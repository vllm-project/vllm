# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-tensor precision metadata of Inkling2 checkpoints (hf_quant_config.json).

Only the routed experts are quantized (NVFP4 or MXFP8); they are handled by
`Inkling2MoE`. Every other layer runs unquantized.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.transformers_utils.repo_utils import (
    file_or_path_exists,
    get_hf_file_to_dict,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig

_COMPUTE_DTYPES = ("float32", "bfloat16", "mxfp8", "nvfp4")


def load_inkling2_quant_config(model_config: ModelConfig) -> None:
    if model_config.model_arch_config.quantization_config is None:
        return

    model = model_config.model
    revision = model_config.revision
    if not file_or_path_exists(model, "hf_quant_config.json", revision):
        return
    companion = get_hf_file_to_dict("hf_quant_config.json", model, revision)
    if companion is None:
        raise ValueError(f"Failed to read hf_quant_config.json for {model}")
    if isinstance(companion, dict) and companion.get("quant_method") == "inkling2":
        model_config.hf_config.quantization_config = companion
        model_config.model_arch_config.quantization_config = companion


class Inkling2QuantConfig(QuantizationConfig):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.mxfp8_weights: set[str] = set()
        for group in config["model"]["parameter_groups"]:
            compute = group["compute_dtype"]
            if compute not in _COMPUTE_DTYPES:
                raise ValueError(f"Unsupported Inkling2 compute dtype: {compute}")
            if compute == "mxfp8":
                self.mxfp8_weights.update(group["tensors"])

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "inkling2"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Inkling2QuantConfig:
        return cls(config)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return None

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"
        return name in self.mxfp8_weights
