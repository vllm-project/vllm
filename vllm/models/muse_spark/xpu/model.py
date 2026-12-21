# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark text decoder on XPU: the NVIDIA stack with the XPU MoE experts."""

from collections.abc import Iterable

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.inc import INCConfig
from vllm.model_executor.models.llama import LlamaModel
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.muse_spark.nvidia.model import (
    MuseSparkDecoderLayer as NvidiaMuseSparkDecoderLayer,
)
from vllm.models.muse_spark.nvidia.model import (
    MuseSparkForCausalLM as NvidiaMuseSparkForCausalLM,
)
from vllm.models.muse_spark.nvidia.model import MuseSparkModel as NvidiaMuseSparkModel
from vllm.models.muse_spark.nvidia.model import MuseSparkMoE as NvidiaMuseSparkMoE

from .muse_moe_runner import MuseMoERunner, MuseSparkRoutedExperts


class MuseSparkMoE(NvidiaMuseSparkMoE):
    post_norm_routed_experts_cls = MuseSparkRoutedExperts
    post_norm_runner_cls = MuseMoERunner

    def __init__(self, vllm_config: VllmConfig, layer_idx: int, prefix: str = ""):
        if vllm_config.kernel_config.moe_backend == "deep_gemm_mega_moe":
            raise NotImplementedError("Muse Spark MegaMoE is not supported on XPU.")
        super().__init__(vllm_config, layer_idx, prefix)
        # Run the router and the pooler on the main stream.
        self._router_aux_stream = None


class MuseSparkDecoderLayer(NvidiaMuseSparkDecoderLayer):
    moe_cls = MuseSparkMoE

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config, prefix)
        attn = self.self_attn
        # The fused QK-norm/RoPE/KV-cache insert is a CUDA kernel.
        attn.fused_qk_norm_rope_kv_insert = False
        # rms_norm_gated needs Triton block pointers, which XPU Triton lacks;
        # the CuTe DSL o-norm gate is CUDA only.
        attn.fuse_o_norm_gate = False
        attn.cute_o_norm_gate = False


def _drop_gate_up_stacking(base: WeightsMapper) -> WeightsMapper:
    """Keep per-expert gate/up names unstacked for `RoutedExperts`."""
    return WeightsMapper(
        orig_to_new_renaming=base.orig_to_new_renaming,
        orig_to_new_regex=base.orig_to_new_regex,
        orig_to_new_substr=base.orig_to_new_substr,
        orig_to_new_stacked={
            source: target
            for source, target in base.orig_to_new_stacked.items()
            if source not in (".gate_proj", ".up_proj")
        },
        orig_to_new_prefix=base.orig_to_new_prefix,
        orig_to_new_suffix=base.orig_to_new_suffix,
    )


class MuseSparkModel(NvidiaMuseSparkModel):
    # llm_compressor exports store experts.<e>.{gate,up,down}_proj; every Muse
    # Spark text layer is an MoE layer, so nothing else needs the stacking.
    hf_to_vllm_mapper = _drop_gate_up_stacking(LlamaModel.hf_to_vllm_mapper)


class MuseSparkForCausalLM(NvidiaMuseSparkForCausalLM):
    model_cls = MuseSparkModel
    decoder_layer_cls = MuseSparkDecoderLayer
    supported_quantization_configs: tuple[type[QuantizationConfig], ...] = (
        INCConfig,
        CompressedTensorsConfig,
    )
    supported_quantization_description = "auto-round (inc) or compressed-tensors"

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def pinned() -> Iterable[tuple[str, torch.Tensor]]:
            # The XPU driver binds every pageable source buffer of a
            # host-to-device copy; staging through the caching host
            # allocator's pinned blocks loads the checkpoint far faster.
            for name, weight in weights:
                if weight.device.type == "cpu":
                    weight = weight.pin_memory()
                yield name, weight

        return super().load_weights(pinned())


__all__ = ["MuseSparkForCausalLM"]
