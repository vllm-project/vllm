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

import torch
from torch import nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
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
    hc_down_silu_fp8,
    hc_down_silu_sm100,
    hc_down_silu_sm100_supported,
    hc_down_silu_triton,
    hc_fp8_warmup_token_counts,
    hc_fp8_weights_supported,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_fp8,
    hc_up_gate_mix_small_m_supported,
    hc_up_gate_mix_tcgen05,
    hc_up_gate_mix_tcgen05_supported,
    hc_up_gate_mix_triton,
    hc_up_gate_mix_triton_supported,
)

logger = init_logger(__name__)


def _channel_fp8_weight(layer: nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`(weight [N, K], per-row FP32 scale [N])` if the quant method left `layer`
    with a channel-wise FP8 weight, stored as [N, K] or as a [K, N] view."""
    weight = getattr(layer, "weight", None)
    scale = getattr(layer, "weight_scale", None)
    rows = sum(getattr(layer, "output_partition_sizes", ()))
    if (
        not isinstance(weight, torch.Tensor)
        or not isinstance(scale, torch.Tensor)
        or weight.dtype != torch.float8_e4m3fn
        or scale.dtype != torch.float32
        or weight.dim() != 2
        or scale.numel() != rows
    ):
        return None
    if weight.shape[0] != rows:
        weight = weight.t()
    if weight.shape[0] != rows:
        return None
    return weight, scale.reshape(rows)


def _unquantized_weight(layer: nn.Module, dtype: torch.dtype) -> torch.Tensor | None:
    """`layer.weight` if it holds unquantized `dtype` values, else None."""
    weight = getattr(layer, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.dtype == dtype:
        return weight
    return None


def _replace_with_unquantized(
    layer: nn.Module, weight: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype
) -> None:
    """Swap `layer`'s FP8 weight for its dequantized `dtype` copy."""
    dequantized = (weight.float() * scale[:, None]).to(dtype).contiguous()
    padding = getattr(layer, "padding_size", 0)
    if padding:
        # Padding rows have no checkpoint scale; keep them zero as at load.
        dequantized[-padding:].zero_()
    for name in ("weight_scale", "input_scale", "input_scale_ub"):
        if hasattr(layer, name):
            delattr(layer, name)
    layer.weight = nn.Parameter(dequantized, requires_grad=False)
    layer.quant_method = UnquantizedLinearMethod()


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
        quant_config: QuantizationConfig | None = None,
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
                quant_config=quant_config,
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
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )
        self._sm100_down_min_m = SM100_DOWN_MIN_M.get(
            (self.hidden_size, self.hc_lowrank), 9
        )
        # Set after loading when both projections hold channel-wise FP8
        # weights the FP8 HC kernels support (see `process_weights_after_loading`).
        self._use_hc_fp8 = False
        self._select_bf16_kernels()

    def _select_bf16_kernels(self) -> None:
        """Enable the fused HC kernels that support the current weights. They
        read each projection's unquantized `weight`; projections whose quant
        method stores other parameters (e.g. WNA16 `weight_packed`) keep them
        off."""
        batch_invariant = envs.VLLM_BATCH_INVARIANT
        dtype = self.config.params_dtype
        self._use_hc_down_silu = False
        self._use_hc_down_silu_sm100 = False
        self._use_hc_down_silu_triton = False
        self._use_hc_up_gate_mix_small_m = False
        self._use_hc_up_gate_mix_tcgen05 = False
        self._use_hc_up_gate_mix_triton = False
        weight = (
            _unquantized_weight(self.input_mix_weight_down_block_inject, dtype)
            if self.use_combine
            else None
        )
        if weight is not None:
            self._use_hc_down_silu = (
                weight.shape[1] % 8 == 0
                and weight.dtype == torch.bfloat16
                and current_platform.has_device_capability(90)
            )
            self._use_hc_down_silu_sm100 = not batch_invariant and (
                hc_down_silu_sm100_supported(weight, self.hc_lowrank, self.hc_count)
            )
            self._use_hc_down_silu_triton = (
                not batch_invariant
                and current_platform.is_device_capability_family(80)
                and weight.shape[1] % 1024 == 0  # BLOCK_K 128 x split-K 8
            )
            # Measured on A100, A10, L40S, L4 and RTX 3080: the Triton path is
            # never slower than Linear + hc_silu up to these M, and cuBLAS wins
            # at most M above them on the datacenter GPUs.
            self._hc_down_triton_max_m = 32 if weight.shape[1] > 8192 else 64
        w_up = _unquantized_weight(self.input_mix_weight_up, dtype)
        if w_up is None:
            return
        self._use_hc_up_gate_mix_small_m = not batch_invariant and (
            hc_up_gate_mix_small_m_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_tcgen05 = not batch_invariant and (
            hc_up_gate_mix_tcgen05_supported(w_up, self.hc_count)
        )
        self._use_hc_up_gate_mix_triton = not batch_invariant and (
            hc_up_gate_mix_triton_supported(w_up, self.hc_count)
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
            self._use_hc_fp8
            and not envs.VLLM_BATCH_INVARIANT
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return hc_down_silu_fp8(
                xn,
                self._fp8_down_weight,
                self._fp8_down_scale,
                self.hc_lowrank,
                self.hc_count,
            )

        num_tokens = xn.shape[0]
        # LoRA wraps the module after __init__; its delta must not be skipped.
        is_plain_linear = isinstance(
            self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        )
        use_sm100 = self._use_hc_down_silu_sm100 and is_plain_linear
        if use_sm100 and num_tokens >= self._sm100_down_min_m:
            return hc_down_silu_sm100(
                xn, self.input_mix_weight_down_block_inject.weight
            )
        cutedsl_max_m = self._sm100_down_min_m - 1 if use_sm100 else MAX_FUSED_M
        if (
            is_plain_linear
            and self._use_hc_down_silu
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
        # Only read by the fused kernels, which require an unquantized weight.
        w_up = getattr(self.input_mix_weight_up, "weight", None)
        # LoRA wraps the module after __init__; its delta must not be skipped.
        lora = not isinstance(self.input_mix_weight_up, ReplicatedLinear)
        sm100 = current_platform.is_device_capability_family(100)
        sm90 = current_platform.is_device_capability(90)
        sm120 = current_platform.is_device_capability_family(120)
        sm80 = current_platform.is_device_capability_family(80)

        if self._use_hc_fp8 and not lora and not envs.VLLM_BATCH_INVARIANT:
            return hc_up_gate_mix_fp8(
                lowrank, xn, self._fp8_up_weight, self._fp8_up_scale
            )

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

    def process_weights_after_loading(self) -> None:
        """Runs after the projections' own quant methods. The fused HC kernels
        read BF16 weights. Channel-wise FP8 projections use the FP8 HC kernels
        where supported (SM121), and elsewhere are dequantized back to BF16 to
        keep the fused kernels: at these sizes they are faster than the FP8
        linear kernels. Other quantized projections use their Linear modules'
        quant methods."""
        self._use_hc_fp8 = False
        up = self.input_mix_weight_up
        down = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        dtype = self.config.params_dtype
        if all(
            getattr(proj, "weight", None) is not None and proj.weight.dtype == dtype
            for proj in (up, down)
        ):
            return
        linears = (MergedColumnParallelLinear, ReplicatedLinear)
        up_fp8 = _channel_fp8_weight(up) if isinstance(up, linears) else None
        down_fp8 = _channel_fp8_weight(down) if isinstance(down, linears) else None
        if up_fp8 is not None and down_fp8 is not None:
            if self._select_fp8_kernels(down, up_fp8, down_fp8):
                return
            _replace_with_unquantized(up, *up_fp8, dtype)
            _replace_with_unquantized(down, *down_fp8, dtype)
            logger.info_once("Dequantized FP8 HyperConnection weights to %s.", dtype)
            self._select_bf16_kernels()
            return
        self._use_hc_down_silu = False
        self._use_hc_down_silu_sm100 = False
        self._use_hc_down_silu_triton = False
        self._use_hc_up_gate_mix_small_m = False
        self._use_hc_up_gate_mix_tcgen05 = False
        self._use_hc_up_gate_mix_triton = False

    def _select_fp8_kernels(
        self,
        down: nn.Module,
        up_fp8: tuple[torch.Tensor, torch.Tensor],
        down_fp8: tuple[torch.Tensor, torch.Tensor],
    ) -> bool:
        """Use the FP8 weight-only HC kernels if they support these weights."""
        if (
            not self.use_combine
            or not isinstance(down, MergedColumnParallelLinear)
            or not hc_fp8_weights_supported(
                up_fp8[0], down_fp8[0], self.hc_lowrank, self.hc_count
            )
        ):
            return False
        self._fp8_up_weight, self._fp8_up_scale = up_fp8
        self._fp8_down_weight, self._fp8_down_scale = down_fp8
        self._use_hc_fp8 = True
        self._use_hc_down_silu = False
        self._use_hc_down_silu_sm100 = False
        self._use_hc_up_gate_mix_small_m = False
        self._use_hc_up_gate_mix_tcgen05 = False
        self._use_hc_up_gate_mix_triton = False
        logger.info_once("Using FP8 weight-only HyperConnection kernels.")
        if up_fp8[0].is_cuda:
            # Compile every launch config now (Triton caches them process-wide),
            # so the first request of each token-count bucket does not JIT.
            width = self.hyper_hidden_size
            for m in hc_fp8_warmup_token_counts():
                xn = up_fp8[0].new_zeros(m, width, dtype=torch.bfloat16)
                lowrank, _ = hc_down_silu_fp8(
                    xn, *down_fp8, self.hc_lowrank, self.hc_count
                )
                hc_up_gate_mix_fp8(lowrank, xn, *up_fp8)
        return True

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
        block_output: BlockOutput,
        injection: torch.Tensor | None,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GatedSharedMoEOutput",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
