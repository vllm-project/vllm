# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Load Mistral 5's packed experts through the shared MXFP4 lifecycle."""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from weakref import WeakMethod

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import select_mxfp4_moe_backend
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import OCP_MX_BLOCK_SIZE
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic

logger = init_logger(__name__)

_PACKED_PARAMS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


@contextmanager
def check_packed_expert_load(model: torch.nn.Module) -> Generator[None]:
    """Reject missing expert slices before zero-filled weights reach the kernel."""
    tracked = []
    try:
        for name, module in model.named_modules():
            if not isinstance(
                getattr(module, "quant_method", None), MistralMxfp4Mxfp8MoEMethod
            ):
                continue
            for param_name in _PACKED_PARAMS:
                param = getattr(module, param_name)
                seen: set[int] = set()
                param._mistral_loaded_experts = seen
                tracked.append((f"{name}.{param_name}", param, seen))
        yield
        for name, param, seen in tracked:
            missing = set(range(param.shape[0])) - seen
            if missing:
                raise ValueError(
                    f"Incomplete Mistral 5 experts: {name} is missing "
                    f"{len(missing)} expert slices (first missing: {min(missing)})"
                )
    finally:
        for _, param, _ in tracked:
            del param._mistral_loaded_experts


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
        seen = getattr(param, "_mistral_loaded_experts", None)
        success = loader(
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=return_success or seen is not None,
        )
        if seen is not None and success:
            if loaded_weight.ndim == 3:
                seen.update(range(loaded_weight.shape[0]))
            else:
                seen.add(expert_id)
        return success if return_success else None

    return checked_loader


class MistralMxfp4Mxfp8MoEMethod(Mxfp4MoEMethod):
    """Keep ROCm backend selection and validate raw checkpoint tensors."""

    supports_pre_processed_weights = False

    def __init__(self, moe: FusedMoEConfig) -> None:
        super().__init__(moe, activation_key=kMxfp8Dynamic)

    def _select_backend(self):
        backend, experts = select_mxfp4_moe_backend(
            self.moe, activation_key=kMxfp8Dynamic, require_native_activation=True
        )
        moe = self.moe
        # Flash latent MoE on TP4. Nano has 768 latent channels and 4096
        # intermediate channels despite having the same expert count and top-k.
        if (
            moe.moe_parallel_config.tp_size == 4
            and moe.hidden_dim == 1536
            and moe.intermediate_size_per_partition == 1792
            and moe.num_experts == 512
            and moe.experts_per_token == 10
        ):
            from vllm.models.mistral.mistral5.amd.fused_experts import (
                MistralFlashFusedExperts,
                RocmTritonMxfp4Mxfp8Experts,
            )

            if experts is RocmTritonMxfp4Mxfp8Experts:
                logger.info_once("Using Mistral Flash fused ROCm experts")
                experts = MistralFlashFusedExperts
        return backend, experts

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
        checked_loader = _checked_weight_loader(
            extra_weight_attrs["weight_loader"], self.moe.moe_parallel_config.tp_size
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )
        layer.orig_dtype = params_dtype
        layer.w13_input_scale = layer.w2_input_scale = None
        layer.weight_block_size = [1, OCP_MX_BLOCK_SIZE]
        # Check the on-disk scale dtype before the shared scale loader could
        # normalize it. The checker already preserves the original E8M0 bytes.
        for name in _PACKED_PARAMS:
            getattr(layer, name).weight_loader = checked_loader
