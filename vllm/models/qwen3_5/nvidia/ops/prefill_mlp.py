# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional W8A8 prefill for a dense BF16 SwiGLU MLP on Hopper."""

import torch

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.qwen3_moe import Qwen3MoeMLP
from vllm.model_executor.utils import refill_derived
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

_MIN_TOKENS = 1024


@triton.jit
def _swiglu(x, col, D: tl.constexpr):
    gate = tl.load(x + col, col < D, 0.0).to(tl.float32)
    up = tl.load(x + D + col, col < D, 0.0).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _swiglu_quant(
    x, out, scales, stride, D: tl.constexpr, B: tl.constexpr, TAIL: tl.constexpr
):
    # Split 8704 into 8192 + 512 instead of reducing 16384 elements.
    row = tl.program_id(0).to(tl.int64)
    x += row * stride
    out += row * D
    cols = tl.arange(0, B)
    y = _swiglu(x, cols, D)
    peak = tl.max(tl.abs(y), 0)
    if TAIL:
        tail = B + tl.arange(0, TAIL)
        z = _swiglu(x, tail, D)
        peak = tl.maximum(peak, tl.max(tl.abs(z), 0))
    # Match dynamic_per_token_scaled_fp8_quant, including zero rows.
    scale = tl.maximum(peak, 1.0 / 512.0) / 448.0
    tl.store(scales + row, scale)
    inv = 1.0 / scale
    tl.store(out + cols, tl.clamp(y * inv, -448.0, 448.0))
    if TAIL:
        tl.store(out + tail, tl.clamp(z * inv, -448.0, 448.0), tail < D)


def silu_mul_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map BF16 [gate, up] rows to E4M3 SwiGLU outputs and FP32 row scales."""
    rows, width = x.shape
    assert x.stride(1) == 1 and width > 0 and width % 2 == 0
    d = width // 2
    out = x.new_empty((rows, d), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((rows, 1), dtype=torch.float32)
    if rows:
        block = 1 << (d.bit_length() - 1)
        tail = triton.next_power_of_2(d - block) if d > block else 0
        _swiglu_quant[(rows,)](x, out, scales, x.stride(0), d, block, tail, num_warps=8)
    return out, scales


def use_fp8_prefill(rows: int) -> bool:
    if rows < _MIN_TOKENS or not is_forward_context_available():
        return False
    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, dict):
        for m in metadata.values():
            if isinstance(m, GDNAttentionMetadata):
                return (
                    m.num_prefills == 1
                    and m.num_decodes == m.num_spec_decodes == 0
                    and m.num_prefill_tokens >= _MIN_TOKENS
                )
    return False


class PrefillMLP(Qwen3MoeMLP):
    """Keep the original projections for decode and all mixed batches."""

    def __init__(self, config: VllmConfig, **kwargs):
        super().__init__(**kwargs)
        offload = config.offload_config
        if not (
            current_platform.is_cuda()
            and current_platform.is_device_capability(90)
            and ops.cutlass_scaled_mm_supports_fp8(90)
            and config.model_config.dtype == torch.bfloat16
            and config.parallel_config.tensor_parallel_size == 2
            and config.parallel_config.pipeline_parallel_size == 1
            and config.quant_config is None
            and config.lora_config is None
            and not offload.uva.cpu_offload_gb
            and not offload.prefetch.offload_group_size
            and not envs.VLLM_BATCH_INVARIANT
            and (config.compilation_config.max_cudagraph_capture_size or 0)
            < _MIN_TOKENS
        ):
            raise ValueError(
                "FP8 prefill requires dense BF16 on SM90 TP2, no LoRA, offload "
                "or batch invariance, and graph captures below 1024 tokens."
            )

    def process_weights_after_loading(self) -> None:
        for proj in (self.gate_up_proj, self.down_proj):
            weight, scales = ops.scaled_fp8_quant(
                proj.weight.contiguous(), use_per_token_if_dynamic=True
            )
            refill_derived(proj, "prefill_weight", weight)
            refill_derived(proj, "prefill_scale", scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not use_fp8_prefill(x.shape[0]):
            return super().forward(x)

        gate, down = self.gate_up_proj, self.down_proj
        xq, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        gu = ops.cutlass_scaled_mm(
            xq, gate.prefill_weight.t(), xs, gate.prefill_scale.t(), x.dtype
        )
        yq, ys = silu_mul_fp8(gu)
        out = ops.cutlass_scaled_mm(
            yq, down.prefill_weight.t(), ys, down.prefill_scale.t(), x.dtype
        )
        if down.reduce_results:
            out = tensor_model_parallel_all_reduce(out)
        return out
