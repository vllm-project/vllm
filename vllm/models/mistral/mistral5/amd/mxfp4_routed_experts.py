# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layerwise loading of Mistral 5's packed MXFP4 expert checkpoints."""

from typing import Any, cast
from weakref import WeakMethod

import torch

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_weight_to_mxfp4_moe_kernel_format,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_BLOCK_SIZE
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.reload.layerwise import (
    get_layerwise_info,
    initialize_online_processing,
)
from vllm.model_executor.utils import set_weight_attrs


def _checked_weight_loader(weight_loader, tp_size: int):
    resolve_loader = WeakMethod(weight_loader)

    def checked_loader(
        param, loaded_weight, weight_name, shard_id, expert_id, return_success=False
    ):
        is_scale = "weight_scale" in weight_name
        if is_scale and loaded_weight.dtype == torch.float8_e8m0fnu:
            loaded_weight = loaded_weight.view(torch.uint8)
        if loaded_weight.dtype != torch.uint8:
            raise ValueError(f"{weight_name} must be torch.uint8 in the checkpoint")
        # Checkpoint matrices are unsharded. w1 shards its output axis; w2
        # shards its input axis in units of bytes or E8M0 blocks.
        n, k = param.shape[-2:]
        expected = (n * tp_size, k) if shard_id == "w1" else (n, k * tp_size)
        if loaded_weight.ndim == 3:
            expected = (param.shape[0], *expected)
        if loaded_weight.shape != expected:
            raise ValueError(
                f"{weight_name} has shape {tuple(loaded_weight.shape)}, "
                f"expected {expected}"
            )
        loader = resolve_loader()
        assert loader is not None
        return loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=return_success,
        )

    return checked_loader


class MistralMxfp4Mxfp8MoEMethod(Mxfp4MoEMethod):
    """Keep checkpoint weights packed while they are staged layer by layer."""

    uses_meta_device = True
    supports_pre_processed_weights = False

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe, activation_key=kMxfp8Dynamic)

    def _select_backend(self):
        return select_mxfp4_moe_backend(
            self.moe, activation_key=kMxfp8Dynamic, require_native_activation=True
        )

    @property
    def supports_eplb(self) -> bool:
        return False

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        hidden, intermediate = hidden_size, intermediate_size_per_partition
        if hidden % OCP_MX_BLOCK_SIZE or intermediate % OCP_MX_BLOCK_SIZE:
            raise ValueError(
                "ML5 MXFP4 latent and TP-local intermediate dimensions must "
                f"be divisible by {OCP_MX_BLOCK_SIZE}"
            )
        extra_weight_attrs["weight_loader"] = _checked_weight_loader(
            extra_weight_attrs["weight_loader"], self.moe.moe_parallel_config.tp_size
        )
        layer.num_experts = num_experts
        layer.orig_dtype = params_dtype
        layer.w13_input_scale = layer.w2_input_scale = None
        for name, n, k in (("w13", intermediate, hidden), ("w2", hidden, intermediate)):
            for suffix, width in (
                ("weight", k // 2),
                ("weight_scale", k // OCP_MX_BLOCK_SIZE),
            ):
                p = torch.nn.Parameter(
                    torch.empty(
                        num_experts, n, width, device="meta", dtype=torch.uint8
                    ),
                    requires_grad=False,
                )
                layer.register_parameter(f"{name}_{suffix}", p)
                set_weight_attrs(p, extra_weight_attrs)
                if suffix == "weight_scale":
                    cast("Any", p).quant_method = "block"
        layer.weight_block_size = [1, OCP_MX_BLOCK_SIZE]
        initialize_online_processing(layer)

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        info = get_layerwise_info(layer)
        if (
            info.loaded_weights
            and info.load_numel_total is not None
            and info.load_numel < info.load_numel_total
        ):
            raise ValueError(
                f"Incomplete ML5 experts: loaded {info.load_numel} of "
                f"{info.load_numel_total} checkpoint elements"
            )
        if self.mxfp4_backend != Mxfp4MoeBackend.NONE:
            # This backend validates the layout without changing the tensors.
            convert_weight_to_mxfp4_moe_kernel_format(
                self.mxfp4_backend,
                self.experts_cls,
                layer,
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale,
                layer.w2_weight_scale,
                activation_quant_key=self.activation_key,
            )
            # Layerwise reload copies into the original kernel tensors.
            if self.moe_kernel is None:
                self._build_moe_kernel(layer)
        layer._already_called_process_weights_after_loading = True
