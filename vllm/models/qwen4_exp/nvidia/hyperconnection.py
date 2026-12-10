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

import os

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
from .ops.cute_dsl.hc_down_silu import MAX_FUSED_M, hc_down_silu
from .ops.hc import (
    SM100_DOWN_MIN_M,
    BlockOutput,
    GatedSharedMoEOutput,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_down_silu_triton,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)

_Q38_RESHC = os.environ.get("Q38_RESHC") == "1"
_Q38_D64_HC = os.environ.get("Q38_D64_HC") == "1"
_Q38_UPMIX = os.environ.get("Q38_HC_UPMIX", "0") == "1"
_Q38_UPMIX_MAXM = min(64, int(os.environ.get("Q38_HC_UPMIX_MAXM", "16")))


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
            self._use_hc_down_silu_triton = (
                not envs.VLLM_BATCH_INVARIANT
                and current_platform.is_device_capability_family(80)
                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8
            )
            # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is
            # never slower than Linear + hc_silu up to these M, and cuBLAS wins
            # at most M above them on the datacenter GPUs.
            self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64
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
        w_up = self.input_mix_weight_up.weight
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        self._use_hc_up_gate_mix_small_m = not batch_invariant and (
            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (
            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = not batch_invariant and (
            hc_up_gate_mix_triton_supported(w_up, self.hc_count)
        )
        self._sm100_down_min_m = SM100_DOWN_MIN_M.get(
            (self.hidden_size, self.hc_lowrank), 9
        )
        if self._use_hc_up_gate_mix_small_m and (
            current_platform.is_device_capability_family(100)
            or current_platform.is_device_capability(90)
            or current_platform.is_device_capability_family(120)
            or current_platform.is_device_capability_family(80)
        ):
            # CuTe DSL is imported only where the kernel can run.
            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

            # Covers M <= 32, the largest threshold in _up_gate_mix.
            hc_up_gate_mix_small_m.register_warmup(
                self.hidden_size,
                self.hc_lowrank,
                32,
                w_up.dtype,
                # Processed-weight loading builds the model on meta.
                torch.accelerator.current_device_index(),
            )

    def _down_and_inject(
        self, xn: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Down projection + SiLU; also returns injection logits if combined."""
        if not self.use_combine:
            return hc_silu(self.input_mix_weight_down(xn), self.hc_count), None

        if (
            (_Q38_RESHC or _Q38_D64_HC)
            and self._use_hc_down_silu
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
            and current_platform.get_device_capability() == (12, 0)
        ):
            from vllm import q38_dense64, q38_reshc

            w_down = self.input_mix_weight_down_block_inject.weight
            lo = q38_reshc.MAX_M if q38_reshc.ENABLED else 0
            if q38_dense64.hc_down_ok(xn, w_down, lo):
                return q38_dense64.hc_down(xn, w_down, self.hc_lowrank, self.hc_count)
            if q38_reshc.ENABLED and q38_reshc.down_eligible(
                xn, w_down, self.hc_lowrank, self.hc_count
            ):
                q38_reshc.preload()
                return q38_reshc.hc_down(xn, w_down, self.hc_lowrank, self.hc_count)
        num_tokens = xn.shape[0]
        use_sm100 = self._use_hc_down_silu_sm100 and isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        if use_sm100 and num_tokens >= self._sm100_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        cutedsl_max_m = self._sm100_down_min_m - 1 if use_sm100 else MAX_FUSED_M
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
        if (
            self._use_hc_down_silu_triton
            and 1 <= num_tokens <= self._hc_down_triton_max_m
        ):
            return hc_down_silu_triton(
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
        num_tokens = xn.shape[0]
        w_up = self.input_mix_weight_up.weight
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm90 = current_platform.is_device_capability(90)
        sm120 = current_platform.is_device_capability_family(120)
        sm80 = current_platform.is_device_capability_family(80)

        if (
            (_Q38_RESHC or _Q38_UPMIX)
            and not lora
            and sm120
            and not envs.VLLM_BATCH_INVARIANT
            and (self.hc_count, self.hidden_size) == (4, 2560)
        ):
            result = self._q38_up_mix(lowrank, xn)
            if result is not None:
                return result

        if not lora and sm100 and self._use_hc_up_gate_mix_tcgen05:
            if num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)

        if not lora and sm120:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens > 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm90:
            if self._use_hc_up_gate_mix_small_m and num_tokens <= 16:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            # #66791 built the Triton kernel for long prefill.
            if self._use_hc_up_gate_mix_triton and num_tokens >= 512:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        if not lora and sm80:
            if self._use_hc_up_gate_mix_small_m and num_tokens < 32:
                from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

                return hc_up_gate_mix_small_m(lowrank, xn, w_up)
            if self._use_hc_up_gate_mix_triton and num_tokens >= 32:
                return hc_up_gate_mix_triton(lowrank, xn, w_up)

        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        return hc_gate_mix(xn, gate, self.hc_count)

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
        prev_block_output: BlockOutput,
        prev_injection: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm. A missing injection applies the block output
        to every stream with unit weight.
        """
        q38_early = False
        if _Q38_RESHC and current_platform.get_device_capability() == (12, 0):
            from vllm import q38_reshc

            q38_early = q38_reshc.early_ok(self, hidden_states.shape[0])
        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
            q38_early=q38_early,
        )

        lowrank, injection = self._down_and_inject(xn)
        block_input = self._up_gate_mix(lowrank, xn)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    def _q38_up_mix(
        self, lowrank: torch.Tensor, xn: torch.Tensor
    ) -> torch.Tensor | None:
        w = self.input_mix_weight_up.weight
        from vllm import q38_reshc

        if q38_reshc.ENABLED and q38_reshc.up_eligible(lowrank, w, xn, self.hc_count):
            return q38_reshc.hc_up_mix(
                lowrank,
                w,
                xn,
                self.hc_count,
                early=q38_reshc.router_ok(
                    lowrank.shape[0], getattr(self, "_q38_router_w", None)
                ),
            )
        if (
            _Q38_UPMIX
            and lowrank.shape[0] <= _Q38_UPMIX_MAXM
            and w.dtype == torch.bfloat16 == xn.dtype == lowrank.dtype
            and self.hc_count == 4
        ):
            from vllm.q38_hc_up_mix import hc_up_mix, plan_for

            return hc_up_mix(
                lowrank, w, xn, self.hc_count, **plan_for(lowrank.shape[0])
            )
        return None

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
