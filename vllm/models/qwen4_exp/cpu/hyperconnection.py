# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the CPU model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This CPU variant
delays each HC combine to the following HC mix boundary. On AVX-512 BF16
builds the whole combine + mix runs as one C++ op
(`hc_gated_residual_mix_cpu`) over projection weights packed once after
loading; otherwise the glue stays plain PyTorch around the vLLM Linear
projections so CPU torch.compile (Inductor) fuses it.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer:

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

from vllm import _cpu_ops as ops
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output, it fuses its
    residual combine with the RMSNorm. A missing injection selects unit-weight
    combine. Final mixers use `use_combine=False` and do not produce a new
    injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    standard quant_method dispatch applies.
    """

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        if hasattr(torch.ops._C, "hc_gated_residual_mix_cpu"):
            # The fused CPU kernel packs the projection weights itself after
            # loading, so skip the generic CPU GEMM packing.
            self._down_proj._cpu_skip_gemm_dispatch = True
            self.input_mix_weight_up._cpu_skip_gemm_dispatch = True
        self._packed_down_weight: torch.Tensor | None = None
        self._packed_up_weight: torch.Tensor | None = None

    @property
    def _down_proj(self) -> nn.Module:
        if self.use_combine:
            return self.input_mix_weight_down_block_inject
        return self.input_mix_weight_down

    def process_weights_after_loading(self) -> None:
        down_weight = self._down_proj.weight
        up_weight = self.input_mix_weight_up.weight
        # convert_weight_packed needs 16-row and 32-column multiples; a
        # weight that is no longer 2D was already packed and freed.
        if (
            not hasattr(torch.ops._C, "hc_gated_residual_mix_cpu")
            or down_weight.dtype != torch.bfloat16
            or down_weight.is_meta
            or down_weight.dim() != 2
            or down_weight.shape[0] % 16
            or up_weight.shape[0] % 16
            or self.hyper_hidden_size % 32
            or self.hc_lowrank % 32
            or self.hidden_size % 16
        ):
            return
        self._packed_down_weight = torch.ops._C.convert_weight_packed(down_weight)
        self._packed_up_weight = torch.ops._C.convert_weight_packed(up_weight)
        # The fused op reads only the packed copies.
        for proj in (self._down_proj, self.input_mix_weight_up):
            proj.weight = nn.Parameter(
                torch.empty(0, dtype=down_weight.dtype), requires_grad=False
            )

    def _fused_mix(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor | None,
        injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self._packed_down_weight is not None
        assert self._packed_up_weight is not None
        combined, block_input, new_injection = ops.hc_gated_residual_mix_cpu(
            hidden_states,
            block_output,
            injection,
            self.hc_norm.weight,
            self._packed_down_weight,
            self._packed_up_weight,
            self.hc_count,
            self.hc_lowrank,
            self.config.rms_norm_eps,
            self.hc_count if self.use_combine else 0,
        )
        if block_output is None:
            combined = hidden_states
        return combined, block_input, new_injection if self.use_combine else None

    def _grouped_norm(self, x: torch.Tensor) -> torch.Tensor:
        grouped = x.unflatten(-1, (self.hc_count, self.hidden_size)).to(torch.float32)
        rrms = torch.rsqrt(
            (grouped * grouped).mean(dim=-1, keepdim=True) + self.config.rms_norm_eps
        )
        y = grouped * rrms
        w = self.hc_norm.weight.to(torch.float32)
        if w.numel() != self.hidden_size:
            w = w.view(self.hc_count, self.hidden_size)
        return (y + y * w).flatten(-2).to(x.dtype)

    def _mix_from_norm(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.use_combine:
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        scaled = lowrank.to(torch.float32) * (1.0 / self.hc_count)
        lowrank = (scaled * torch.sigmoid(scaled)).to(lowrank.dtype)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        xf = xn.unflatten(-1, (self.hc_count, self.hidden_size)).to(torch.float32)
        gf = torch.sigmoid(
            gate.unflatten(-1, (self.hc_count, self.hidden_size)).to(torch.float32)
        )
        block_input = ((xf * gf).sum(dim=-2) * (1.0 / self.hc_count)).to(xn.dtype)
        return block_input, injection

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._packed_down_weight is not None:
            return self._fused_mix(hidden_states, None, None)
        xn = self._grouped_norm(hidden_states)
        block_input, injection = self._mix_from_norm(xn)
        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm (by the C++ op, or by Inductor on the PyTorch
        path). A missing injection applies the block output to every stream
        with unit weight.
        """
        if self._packed_down_weight is not None:
            return self._fused_mix(hidden_states, prev_block_output, prev_injection)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        xn = self._grouped_norm(hidden_states)
        block_input, injection = self._mix_from_norm(xn)
        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        r = hidden_states.unflatten(-1, (self.hc_count, self.hidden_size)).to(
            torch.float32
        )
        b = block_output.unsqueeze(-2).to(torch.float32)
        if injection is None:
            out = r + b
        else:
            w = 2.0 * torch.sigmoid(injection.to(torch.float32) * (1.0 / self.hc_count))
            out = r + b * w.unsqueeze(-1)
        return out.flatten(-2).to(hidden_states.dtype)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
