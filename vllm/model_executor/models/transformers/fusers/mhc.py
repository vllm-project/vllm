# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""mHC fuser: Transformers hyper-connections on vLLM's mHC ops."""

import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import fx, nn

from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.mhc import HCHeadOp, MHCPreOp
from vllm.model_executor.models.transformers.fusers.base import BaseFuser
from vllm.model_executor.models.transformers.utils import Style

if TYPE_CHECKING:
    from vllm.config import VllmConfig

VLLM_MHC_OP_ATTR = "mhc_op"
"""Attribute in which to store the vLLM op that serves a Transformers layer."""


def hyper_connection_forward(
    self: nn.Module, hidden_streams: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward of Transformers' `ManifoldHyperConnection` layers."""
    post, comb, collapsed = getattr(self, VLLM_MHC_OP_ATTR)(
        hidden_streams,
        self.fn.float(),
        self.scale.float(),
        self.base.float(),
        rms_eps=self.rms_norm_eps,
        hc_pre_eps=self.hc_eps,
        hc_sinkhorn_eps=self.hc_eps,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=self.hc_sinkhorn_iters,
    )
    return post.squeeze(-1), comb, collapsed


def hyper_head_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Forward of Transformers' `ManifoldHyperHead` layers."""
    return getattr(self, VLLM_MHC_OP_ATTR)(
        x,
        self.hc_fn.float(),
        self.hc_scale.float(),
        self.hc_base.float(),
        rms_norm_eps=self.rms_norm_eps,
        hc_eps=self.eps,
    )


LAYERS: dict[str, tuple[type[CustomOp], Callable]] = {
    "ManifoldHyperConnection": (MHCPreOp, hyper_connection_forward),
    "ManifoldHyperHead": (HCHeadOp, hyper_head_forward),
}
"""Transformers kernel layer name -> the vLLM op and the forward that calls it."""


@dataclass
class MHCFuser(BaseFuser):
    """A Transformers hyper-connection layer whose forward is replaced with one
    that calls vLLM's mHC op."""

    redefines_forward: ClassVar[bool] = False

    source_cls: str
    """Class of the HF layer (for logging)."""

    layer_name: str
    """Its Transformers kernel layer name, a key of `LAYERS`."""

    def info(self, name: str) -> str:
        op_cls = LAYERS[self.layer_name][0]
        return f"Fused: {name} ({self.source_cls}) -> {op_cls.__name__}"

    @classmethod
    def match(cls, graph: fx.Graph | None, module: nn.Module) -> "MHCFuser | None":
        layer_name = getattr(type(module), "kernel_layer_name", None)
        if layer_name not in LAYERS:
            return None
        return cls(source_cls=type(module).__name__, layer_name=layer_name)

    def validate(self, module: nn.Module, vllm_config: "VllmConfig") -> bool:
        # The mHC kernels take BF16 hidden streams
        return vllm_config.model_config.dtype == torch.bfloat16

    def fuse(
        self,
        module: nn.Module,
        prefix: str,
        vllm_config: "VllmConfig",
        *,
        tp_plan: dict[str, Style] | None = None,
    ) -> nn.Module:
        op_cls, forward = LAYERS[self.layer_name]
        setattr(module, VLLM_MHC_OP_ATTR, op_cls())
        # The op applies the norm itself, so `input_norm` would never run
        module.rms_norm_eps = module.input_norm.variance_epsilon
        del module.input_norm
        module.forward = types.MethodType(forward, module)
        return module
