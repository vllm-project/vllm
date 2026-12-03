# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Experimental SM120 fused gate/up projection and tanh-GeGLU for Gemma4."""

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op
from triton.language.extra import libdevice as tld
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _gelu_tanh(x):
    return 0.5 * x * (1.0 + tld.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@triton.jit
def _gated_mlp_tma_paired_kernel(
    X_DESC,
    W_DESC,
    OUT,
    M,
    K,
    N2,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N2, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    # Columns are [gate_0, up_0, gate_1, up_1, ...], keeping each gate/up
    # pair in one accumulator and doubling the N width of the tensor-core op.
    acc = tl.zeros((BLOCK_M, 2 * BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        x = X_DESC.load([pid_m * BLOCK_M, k0])
        w = W_DESC.load([k0, 2 * pid_n * BLOCK_N])
        acc = tl.dot(x, w, acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (BLOCK_M, BLOCK_N, 2)))
    # Match the existing gate_up GEMM's BF16 output contract before the
    # fused activation; activating unrounded FP32 accumulators changes the
    # 48-layer model's decisions too much.
    acc_g = acc_g.to(tl.bfloat16).to(tl.float32)
    acc_u = acc_u.to(tl.bfloat16).to(tl.float32)
    h = (_gelu_tanh(acc_g) * acc_u).to(tl.bfloat16)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N2)
    tl.store(OUT + offs_m[:, None] * N2 + offs_n[None, :], h, mask=mask)


def pack_paired_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack gate-first [2*N2,K] weights as contiguous [K,2*N2] pairs."""
    if weight.ndim != 2 or weight.shape[0] != 30720 or weight.shape[1] != 3840:
        raise ValueError(f"Unexpected Gemma4 gate/up shape: {tuple(weight.shape)}")
    if weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError("Fused Gemma4 gate/up requires a CUDA BF16 weight")
    n2 = weight.shape[0] // 2
    k = weight.shape[1]
    packed = torch.empty(k, n2, 2, dtype=weight.dtype, device=weight.device)
    packed[:, :, 0].copy_(weight[:n2].T)
    packed[:, :, 1].copy_(weight[n2:].T)
    return packed.view(k, 2 * n2)


class Gemma4FusedGateUpLinearMethod(UnquantizedLinearMethod):
    """Post-load packing hook; the normal linear apply contract is unused."""

    supports_pre_processed_weights = False

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if layer.weight is None:
            raise RuntimeError("Gemma4 fused gate/up weights were already processed")
        packed = pack_paired_weight(layer.weight)
        layer.register_buffer("fused_gate_up_weight", packed, persistent=False)
        # Do not retain the 225 MiB checkpoint-layout tensor in every layer.
        # The registered buffer deliberately excludes reload/state-dict support.
        layer.register_parameter("weight", None)


def enable_fused_gate_up(
    hidden_size: int,
    intermediate_size: int,
    hidden_activation: str,
    quant_config: QuantizationConfig | None,
    weight_dtype: torch.dtype,
) -> bool:
    """Validate the narrow experimental configuration before discarding weights."""
    if not envs.VLLM_GEMMA4_FUSED_GATE_UP:
        return False

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(f"VLLM_GEMMA4_FUSED_GATE_UP: {message}")

    require(quant_config is None, "quantized layers are unsupported")
    require(hidden_activation == "gelu_pytorch_tanh", "activation must be gelu_pytorch_tanh")
    require(weight_dtype == torch.bfloat16, "weights must be BF16")
    require(hidden_size == 3840 and intermediate_size == 15360,
            "only K=3840 and N2=15360 were validated")
    require(current_platform.is_cuda(), "only CUDA is supported")
    require(torch.cuda.get_device_capability() == (12, 0), "only SM120 is supported")
    require(get_tensor_model_parallel_world_size() == 1, "only TP=1 is supported")
    require(not envs.VLLM_BATCH_INVARIANT, "batch-invariant mode is unsupported")
    require(envs.VLLM_RELOAD_MODE != "direct", "direct weight reload is unsupported")

    config = get_current_vllm_config_or_none()
    if config is not None:
        require(config.lora_config is None, "LoRA is unsupported")
        require(config.weight_transfer_config is None, "weight transfer/refit is unsupported")
        require(config.kernel_config.linear_backend == "auto",
                "only the default linear backend is supported")
        require(config.offload_config.offload_backend == "auto"
                and config.offload_config.uva.cpu_offload_gb == 0
                and config.offload_config.prefetch.offload_group_size == 0,
                "weight offload is unsupported")
        if config.model_config is not None:
            require(not config.model_config.enable_sleep_mode, "sleep mode is unsupported")
    return True


def gemma4_fused_gate_up_op(x: torch.Tensor, packed_weight: torch.Tensor) -> torch.Tensor:
    k = packed_weight.shape[0]
    n2 = packed_weight.shape[1] // 2
    if x.shape[-1] != k or x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError("Fused Gemma4 gate/up expects CUDA BF16 input with K=3840")
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]
    out = torch.empty(m, n2, dtype=torch.bfloat16, device=x.device)
    dx = TensorDescriptor.from_tensor(x_2d, [128, 32])
    dw = TensorDescriptor.from_tensor(packed_weight, [32, 128])
    grid = (triton.cdiv(m, 128) * triton.cdiv(n2, 64),)
    _gated_mlp_tma_paired_kernel[grid](
        dx,
        dw,
        out,
        m,
        k,
        n2,
        BLOCK_M=128,
        BLOCK_N=64,
        BLOCK_K=32,
        GROUP_M=64,
        num_warps=4,
        num_stages=3,
    )
    return out.view(*x.shape[:-1], n2)


def gemma4_fused_gate_up_fake(x: torch.Tensor, packed_weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], packed_weight.shape[1] // 2))


direct_register_custom_op(
    op_name="gemma4_fused_gate_up",
    op_func=gemma4_fused_gate_up_op,
    fake_impl=gemma4_fused_gate_up_fake,
)
gemma4_fused_gate_up = eager_bypass_custom_op(
    "gemma4_fused_gate_up", gemma4_fused_gate_up_op
)
