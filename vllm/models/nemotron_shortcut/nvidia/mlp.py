# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nemotron Shortcut dense MLP with the soft-clamped squared-ReLU activation.

Shared by the dense MLP blocks and by the MoE's shared experts, so it lives
apart from both the model and the MoE package.
"""

import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig

from . import fc1_relu2q as _c1
from . import resid_quant as _rq


def soft_clamp(x: torch.Tensor, clamp: float | None) -> torch.Tensor:
    """`clamp * tanh(x / clamp)` in FP32, rounded to `x`'s dtype."""
    if clamp is None:
        return x
    return (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)


class NemotronShortcutClampedActivation(nn.Module):
    """Soft-clamps the pre-activation to `activation_clamp_value` before relu2."""

    def __init__(self, config: PreTrainedConfig) -> None:
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.act_fn = get_act_fn(config.mlp_hidden_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act_fn(soft_clamp(x, self.clamp_value))


class NemotronShortcutMLP(nn.Module):
    def __init__(
        self,
        config: PreTrainedConfig,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=intermediate_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = NemotronShortcutClampedActivation(config)
        # Where down_proj takes a pre-quantized NVFP4 input, the activation and
        # its quant run as one kernel (bit-identical; resid_quant.py), and where
        # FlashInfer's CuTe-DSL NVFP4 GEMM runs up_proj, that GEMM's epilogue
        # computes them (bit-identical; fc1_relu2q.py).
        self._rq_relu2 = _rq.relu2_quant_ok(self.act_fn, self.down_proj)
        self._c1 = self._rq_relu2 and _c1.usable(self.up_proj, self.down_proj)
        if self._c1:
            _c1.register_op()
            _c1.note_config()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up = self.up_proj
        if self._c1 and up.weight.shape[0] == up.output_size_per_partition:
            qa = up.quant_method.kernel.prepare_input(up, x)  # type: ignore[attr-defined]
            q, sf = torch.ops.vllm.nemotron_shortcut_c1_fc1_relu2q(
                qa.data,
                up.weight,
                qa.scale,
                up.weight_scale,
                up.alpha,
                self.down_proj.input_global_scale_inv,
            )
            x, _ = self.down_proj(_rq.quantized(q, sf))
            return x
        x, _ = up(x)
        if self._rq_relu2:
            q, sf = torch.ops.vllm.nemotron_shortcut_rq_relu2_quant(
                x, self.down_proj.input_global_scale_inv
            )
            x = _rq.quantized(q, sf)
        else:
            x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x
