# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm import envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.utils.torch_utils import direct_register_custom_op

# Keep the fused GEMM within the measured gfx950 decode token range.
_MIN_FUSED_TOKENS = 288
_MAX_FUSED_TOKENS = 576


def _front_impl(
    hidden: torch.Tensor, weight: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # Runtime dispatch must not freeze the batch gate during symbolic tracing.
    if _MIN_FUSED_TOKENS <= hidden.shape[0] <= _MAX_FUSED_TOKENS:
        projected = torch.mm(hidden, weight.t(), out_dtype=torch.float32)
        router, latent = projected.split(
            (num_experts, weight.shape[0] - num_experts), dim=-1
        )
        return router.contiguous(), latent.to(hidden.dtype)
    gate_weight = weight[:num_experts]
    latent_weight = weight[num_experts:]
    router = torch.ops.vllm.fp32_router_gemm_dispatch(hidden, gate_weight, False)
    latent = torch.ops.vllm.rocm_unquantized_gemm(hidden, latent_weight, None)
    return router, latent


def _front_fake(
    hidden: torch.Tensor, weight: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        hidden.new_empty((hidden.shape[0], num_experts), dtype=torch.float32),
        hidden.new_empty((hidden.shape[0], weight.shape[0] - num_experts)),
    )


direct_register_custom_op(
    op_name="k3_moe_front_pair",
    op_func=_front_impl,
    fake_impl=_front_fake,
)


def prepare_front_pair(layer: torch.nn.Module) -> bool:
    config = get_current_vllm_config()
    parallel = config.parallel_config
    transfer = config.kv_transfer_config
    if (
        envs.VLLM_BATCH_INVARIANT
        or config.lora_config is not None
        or parallel.use_ubatching
        or parallel.tensor_parallel_size != 8
        or parallel.decode_context_parallel_size != 8
        or transfer is None
        or transfer.kv_role != "kv_consumer"
        or config.scheduler_config.max_num_batched_tokens > _MAX_FUSED_TOKENS
    ):
        return False
    from vllm.models.kimi_k3.amd.latent_moe_runner import ROCmLatentMoERunner
    from vllm.platforms.rocm import on_gfx950

    runner = layer.experts
    gate = layer.gate
    down = layer.routed_expert_down_proj
    if (
        not on_gfx950()
        or type(runner) is not ROCmLatentMoERunner
        or not runner._tail_shardable
        or runner._fused_output_is_reduced
        or down is None
        or layer.shared_experts is None
        or gate.out_dtype != torch.float32
        or not gate.allow_cublas_router_gemm
        or not isinstance(gate.quant_method, UnquantizedLinearMethod)
        or type(down.quant_method) is not UnquantizedLinearMethod
        or gate.bias is not None
        or down.bias is not None
    ):
        return False
    moe_parallel = runner.moe_config.moe_parallel_config
    if (
        moe_parallel.is_sequence_parallel
        or moe_parallel.dp_size != 1
        or moe_parallel.pcp_size != 1
        or moe_parallel.ep_size != 1
    ):
        return False
    gw, dw = gate.weight, down.weight
    if (
        gw.dtype != torch.bfloat16
        or dw.dtype != torch.bfloat16
        or gw.shape != (896, 7168)
        or dw.shape != (3584, 7168)
        or not gw.is_cuda
        or gw.device != dw.device
        or not gw.is_contiguous()
        or not dw.is_contiguous()
    ):
        return False
    # Preserve Parameter objects/loaders and reuse one storage, not a second
    # model-sized weight copy. The model hook rebuilds it after weight reload.
    with torch.no_grad():
        merged = layer._front_pair_weight
        if (
            merged is None
            or merged.shape != (gw.shape[0] + dw.shape[0], gw.shape[1])
            or merged.dtype != gw.dtype
            or merged.device != gw.device
        ):
            merged = torch.cat((gw, dw), dim=0)
        else:
            # Keep graph-visible storage stable on repeated post-load hooks.
            merged[: gw.shape[0]].copy_(gw)
            merged[gw.shape[0] :].copy_(dw)
        gate.weight.data = merged[: gw.shape[0]]
        down.weight.data = merged[gw.shape[0] :]
        layer._front_pair_weight = merged
    return True
