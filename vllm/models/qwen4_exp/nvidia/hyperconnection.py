# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities — NVIDIA model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This NVIDIA variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

from collections.abc import Callable

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.platforms import current_platform

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.cute_dsl import hc_up_gate_mix as cutedsl_up
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM90_CUTEDSL_UP_MAX_M,
    SM90_MIN_FUSED_UP_M,
    SM100_CUTEDSL_UP_MAX_M,
    SM100_DOWN_MIN_M,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix,
    hc_up_gate_mix_supported,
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
    are vLLM Linear modules (merged replicated linear for down+inject).
    Eligible down+inject projections use the fused SiLU GEMM; other projections
    use their Linear module's GEMM dispatch.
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
        # The merged skinny-GEMM shape is physically padded to 16 rows to ensure
        # good alignment and performant implementation chosen by CuBLAS heuristics.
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
            weight = self.input_mix_weight_down_block_inject.weight
            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_hc_down_silu_sm100 = (
                not envs.VLLM_BATCH_INVARIANT
                and hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)
            )
        else:
            self._use_hc_down_silu_sm100 = False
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
        # Per-arch fused up/gate-mix dispatch, or None for the unfused path.
        w_up = self.input_mix_weight_up.weight
        self._fused_up_gate_mix: (
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None
        if not envs.VLLM_BATCH_INVARIANT and cutedsl_up.hc_up_gate_mix_supported(
            w_up, self.hc_count
        ):
            cutedsl_max_m = SM90_CUTEDSL_UP_MAX_M
            self._fused_up_gate_mix = self._up_gate_mix_cutedsl
            if hc_up_gate_mix_supported(w_up, self.hc_count):
                if current_platform.is_device_capability_family(100):
                    cutedsl_max_m = SM100_CUTEDSL_UP_MAX_M
                    self._fused_up_gate_mix = self._up_gate_mix_sm100
                else:
                    self._fused_up_gate_mix = self._up_gate_mix_sm90
            cutedsl_up.hc_up_gate_mix.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                cutedsl_max_m,
                w_up.dtype,
                # Not w_up's device: processed-weight loading builds on meta.
                torch.accelerator.current_device_index(),
            )

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        num_tokens = xn.shape[0]
        use_sm100 = self._use_hc_down_silu_sm100 and isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        if use_sm100 and num_tokens >= SM100_DOWN_MIN_M:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        cutedsl_max_m = SM100_DOWN_MIN_M - 1 if use_sm100 else MAX_FUSED_M
        if (
            self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and 1 <= num_tokens <= cutedsl_max_m
        ):
            return hc_down_silu(
                xn,
                self.input_mix_weight_down_block_inject.weight,
                self.hc_lowrank,
                self.hc_count,
            )
        down_and_injection = self.input_mix_weight_down_block_inject(xn)
        split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
        lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        return hc_silu(lowrank, self.hc_count), injection

    def _up_gate_mix(self, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
        """Up projection, sigmoid gate and gated mean over the HC streams."""
        # LoRA wraps the module after __init__, so this can't be folded into
        # the init-time choice; the wrapper's delta must not be skipped.
        if (
            self._fused_up_gate_mix is None
            or not isinstance(self.input_mix_weight_up, ReplicatedLinear)
            or xn.shape[0] == 0
        ):
            return self._up_gate_mix_unfused(lowrank, xn)
        return self._fused_up_gate_mix(lowrank, xn, self.input_mix_weight_up.weight)

    def _up_gate_mix_unfused(
        self, lowrank: torch.Tensor, xn: torch.Tensor
    ) -> torch.Tensor:
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

    # Thresholds and their measurements are in ops/hc.py.
    def _up_gate_mix_sm100(
        self, lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
    ) -> torch.Tensor:
        if xn.shape[0] <= SM100_CUTEDSL_UP_MAX_M:
            return cutedsl_up.hc_up_gate_mix(lowrank, xn, w_up)
        return hc_up_gate_mix(lowrank, xn, w_up)

    def _up_gate_mix_sm90(
        self, lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
    ) -> torch.Tensor:
        if xn.shape[0] >= SM90_MIN_FUSED_UP_M:
            return hc_up_gate_mix(lowrank, xn, w_up)
        return self._up_gate_mix_cutedsl(lowrank, xn, w_up)

    def _up_gate_mix_cutedsl(
        self, lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
    ) -> torch.Tensor:
        if xn.shape[0] <= SM90_CUTEDSL_UP_MAX_M:
            return cutedsl_up.hc_up_gate_mix(lowrank, xn, w_up)
        return self._up_gate_mix_unfused(lowrank, xn)

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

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
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
