# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for XPU DeepSymm sequence-parallel MoE fused kernels and module."""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from tests.utils import init_test_distributed_environment, multi_gpu_test
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_symm_moe_tp
from vllm.utils.network_utils import get_open_port

_SKIP_NO_XPU_DEEPSYMM = pytest.mark.skipif(
    not (current_platform.is_xpu() and has_deep_symm_moe_tp()),
    reason="Requires XPU and deep_symm.moe_tp.",
)

NUM_EXPERTS = 8
TOP_K = 2
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 512
TOKENS_PER_RANK = 32
FP8_BLOCK_SIZE = 128


def _make_seeded_tensor(
    shape: tuple[int, ...],
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    scale: float = 0.05,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
        device=device, dtype=dtype
    )


def _load_bf16_moe_weights(
    experts: nn.Module,
    w13: torch.Tensor,
    w2: torch.Tensor,
) -> None:
    for e in range(w13.shape[0]):
        gate, up = w13[e].chunk(2, dim=0)
        for param, weight, name, shard_id in (
            (experts.w13_weight, gate, "w13_weight", "w1"),
            (experts.w13_weight, up, "w13_weight", "w3"),
            (experts.w2_weight, w2[e], "w2_weight", "w2"),
        ):
            assert experts.weight_loader(
                param, weight, name, shard_id, e, return_success=True
            )


def _load_block_fp8_moe_weights(
    experts: nn.Module,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> None:
    for e in range(w13.shape[0]):
        gate, up = w13[e].chunk(2, dim=0)
        gate_scale, up_scale = w13_scale[e].chunk(2, dim=0)
        for param, weight, name, shard_id in (
            (experts.w13_weight, gate, "w13_weight", "w1"),
            (experts.w13_weight, up, "w13_weight", "w3"),
            (experts.w2_weight, w2[e], "w2_weight", "w2"),
            (experts.w13_weight_scale_inv, gate_scale, "w13_weight_scale_inv", "w1"),
            (experts.w13_weight_scale_inv, up_scale, "w13_weight_scale_inv", "w3"),
            (experts.w2_weight_scale_inv, w2_scale[e], "w2_weight_scale_inv", "w2"),
        ):
            assert experts.weight_loader(
                param, weight, name, shard_id, e, return_success=True
            )


class _ReplicatedSharedMLP(nn.Module):
    """Simple replicated shared expert MLP for overlap testing."""

    def __init__(self, hidden_size: int, device: torch.device) -> None:
        super().__init__()
        self.w1 = nn.Parameter(
            _make_seeded_tensor((hidden_size, hidden_size), 101, device, torch.bfloat16)
        )
        self.w2 = nn.Parameter(
            _make_seeded_tensor((hidden_size, hidden_size), 102, device, torch.bfloat16)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.silu(F.linear(x, self.w1)), self.w2)


# --------------------------------------------------------------------------- #
# 1. Fused kernel tests (SymmBuffer ag_permute / unpermute_rs & apply_experts)
# --------------------------------------------------------------------------- #


def _fused_ag_permute_unpermute_rs_worker(
    rank: int,
    tp_size: int,
    distributed_init_port: str,
    with_scale: bool,
    use_recv_hook: bool,
) -> None:
    from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
    from vllm.models.common.xpu.sp_moe import DeepSymmSPMoEManager

    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)

    try:
        tp_group = get_tp_group().device_group
        total_tokens = TOKENS_PER_RANK * tp_size
        manager = DeepSymmSPMoEManager(
            tp_group=tp_group, max_tokens_per_rank=TOKENS_PER_RANK
        )

        dispatch_group_size = HIDDEN_SIZE if with_scale else None
        sbuf = manager.get_sbuf(
            hidden_size=HIDDEN_SIZE,
            num_topk=TOP_K,
            combine_reduce_type=torch.bfloat16,
            dispatch_scale_dtype=torch.float32,
            dispatch_group_size=dispatch_group_size,
        )
        # Same config key must reuse the exact same SymmBuffer instance.
        assert (
            manager.get_sbuf(
                hidden_size=HIDDEN_SIZE,
                num_topk=TOP_K,
                combine_reduce_type=torch.bfloat16,
                dispatch_scale_dtype=torch.float32,
                dispatch_group_size=dispatch_group_size,
            )
            is sbuf
        )

        # Deterministic global tensors sliced per rank so every rank can
        # verify the gathered/reduced output against the exact reference.
        global_hidden_bf16 = _make_seeded_tensor(
            (total_tokens, HIDDEN_SIZE), 7, device, torch.bfloat16, scale=0.5
        )
        global_logits = _make_seeded_tensor(
            (total_tokens, NUM_EXPERTS), 11, device, torch.float32, scale=1.0
        )
        global_weights, global_topk_ids = torch.topk(
            F.softmax(global_logits, dim=-1), k=TOP_K, dim=-1
        )
        global_topk_ids = global_topk_ids.to(torch.int32)
        global_weights = global_weights.to(torch.float32)

        start = rank * TOKENS_PER_RANK
        end = start + TOKENS_PER_RANK
        topk_ids = global_topk_ids[start:end].contiguous()
        topk_weights = global_weights[start:end].contiguous()

        if with_scale:
            global_hidden = global_hidden_bf16.to(torch.float8_e4m3fn)
            global_scale = (
                _make_seeded_tensor(
                    (total_tokens, 1), 13, device, torch.float32, scale=0.1
                ).abs()
                + 0.05
            )
            hidden_shard = global_hidden[start:end].contiguous()
            scale_shard = global_scale[start:end].contiguous()
            remapped = torch.empty(
                (total_tokens * TOP_K, HIDDEN_SIZE),
                dtype=hidden_shard.dtype,
                device=device,
            )
            _, permuted_scale, handle = sbuf.allgather_local_permute_fusion_with_scale(
                hidden_shard=hidden_shard,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                num_experts=NUM_EXPERTS,
                remap_hidden_states=remapped,
                scale=scale_shard,
            )
            assert permuted_scale is not None
        else:
            global_hidden = global_hidden_bf16
            global_scale = None
            hidden_shard = global_hidden[start:end].contiguous()
            remapped = torch.empty(
                (total_tokens * TOP_K, HIDDEN_SIZE),
                dtype=hidden_shard.dtype,
                device=device,
            )
            _, handle = sbuf.allgather_local_permute_fusion(
                hidden_shard=hidden_shard,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                num_experts=NUM_EXPERTS,
                remap_hidden_states=remapped,
            )
            permuted_scale = None

        assert int(handle.rows_per_expert.sum().item()) == total_tokens * TOP_K
        scatter = handle.abs_scatter_idx.to(torch.long)

        # Verify dispatch permutation: each (token, k) lands at scatter[t, k].
        expected_remapped = global_hidden.unsqueeze(1).expand(-1, TOP_K, -1)
        actual_remapped = remapped[scatter]
        torch.testing.assert_close(
            actual_remapped.to(torch.float32),
            expected_remapped.to(torch.float32),
            rtol=0,
            atol=0,
        )
        if with_scale:
            assert global_scale is not None and permuted_scale is not None
            expected_scales = global_scale.unsqueeze(1).expand(-1, TOP_K, -1)
            torch.testing.assert_close(
                permuted_scale[scatter], expected_scales, rtol=0, atol=0
            )

        # Produce a rank-dependent expert output in BF16 and verify combine.
        rank_factor = float(rank + 1) * 0.25
        if with_scale:
            assert permuted_scale is not None
            expert_output = (
                remapped.to(torch.float32) * permuted_scale * rank_factor
            ).to(torch.bfloat16)
        else:
            expert_output = (remapped.to(torch.float32) * rank_factor).to(
                torch.bfloat16
            )

        output = torch.empty(
            (TOKENS_PER_RANK, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
        if use_recv_hook:
            _, recv_hook = sbuf.unpermute_reducescatter_fusion(
                expert_output=expert_output,
                handle=handle,
                output=output,
                return_recv_hook=True,
            )
            # Simulate overlapped compute on the current stream before finish.
            _ = torch.matmul(
                global_hidden_bf16[:TOKENS_PER_RANK],
                global_hidden_bf16[:TOKENS_PER_RANK].t(),
            )
            recv_hook()
        else:
            sbuf.unpermute_reducescatter_fusion(
                expert_output=expert_output,
                handle=handle,
                output=output,
            )

        # Reference: sum over TP ranks of weighted expert outputs for this shard.
        total_rank_factor = sum(float(r + 1) * 0.25 for r in range(tp_size))
        if with_scale:
            assert global_scale is not None
            token_vals = (
                global_hidden[start:end].to(torch.float32) * global_scale[start:end]
            )
        else:
            token_vals = global_hidden[start:end].to(torch.float32)
        expected_out = (
            token_vals * topk_weights.sum(dim=-1, keepdim=True) * total_rank_factor
        ).to(torch.bfloat16)

        torch.testing.assert_close(output, expected_out, rtol=2e-2, atol=2e-2)

        manager.destroy()
        assert not manager._sbufs
        dist.barrier(tp_group)
    finally:
        cleanup_dist_env_and_memory()


@_SKIP_NO_XPU_DEEPSYMM
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("with_scale", [False, True], ids=["bf16", "fp8_scaled"])
@pytest.mark.parametrize("use_recv_hook", [False, True], ids=["sync", "recv_hook"])
def test_deepsymm_fused_ag_permute_unpermute_rs(
    with_scale: bool, use_recv_hook: bool
) -> None:
    """DeepSymm SymmBuffer fused allgather+permute and unpermute+reduce-scatter
    match exact gathered permutation and weighted reduce-scatter references."""
    mp.spawn(
        _fused_ag_permute_unpermute_rs_worker,
        args=(2, str(get_open_port()), with_scale, use_recv_hook),
        nprocs=2,
    )


def _xpu_experts_apply_experts_worker(
    rank: int,
    tp_size: int,
    distributed_init_port: str,
) -> None:
    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.fused_moe.experts.xpu_moe import XPUExperts
    from vllm.models.common.xpu.sp_moe import DeepSymmSPMoEManager

    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)

    try:
        total_tokens = TOKENS_PER_RANK * tp_size
        vllm_config = VllmConfig(
            model_config=ModelConfig(dtype="bfloat16"),
            parallel_config=ParallelConfig(tensor_parallel_size=tp_size),
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=total_tokens,
                max_model_len=total_tokens,
                is_encoder_decoder=False,
            ),
        )
        with set_current_vllm_config(vllm_config), device:
            layer = FusedMoEFactory(
                num_experts=NUM_EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN_SIZE,
                intermediate_size=INTERMEDIATE_SIZE,
                params_dtype=torch.bfloat16,
                renormalize=True,
                prefix="model.layers.0.mlp.experts",
            )

        w13 = _make_seeded_tensor(
            (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
            21,
            device,
            torch.bfloat16,
        )
        w2 = _make_seeded_tensor(
            (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE),
            22,
            device,
            torch.bfloat16,
        )
        routed = layer.routed_experts
        _load_bf16_moe_weights(routed, w13, w2)
        layer._quant_method.process_weights_after_loading(routed)

        moe_kernel = routed.quant_method.moe_kernel
        fused_experts = moe_kernel.fused_experts if moe_kernel is not None else None
        assert isinstance(fused_experts, XPUExperts)

        global_hidden = _make_seeded_tensor(
            (total_tokens, HIDDEN_SIZE), 23, device, torch.bfloat16, scale=0.5
        )
        global_logits = _make_seeded_tensor(
            (total_tokens, NUM_EXPERTS), 24, device, torch.bfloat16, scale=1.0
        )

        with set_forward_context(None, vllm_config, num_tokens=total_tokens):
            ref_full = layer(global_hidden, global_logits)

        start = rank * TOKENS_PER_RANK
        end = start + TOKENS_PER_RANK
        hidden_shard = global_hidden[start:end].contiguous()
        logits_shard = global_logits[start:end].contiguous()
        topk_weights, topk_ids = layer.router.select_experts(
            hidden_states=hidden_shard,
            router_logits=logits_shard,
            topk_indices_dtype=routed.quant_method.topk_indices_dtype,
        )

        tp_group = get_tp_group().device_group
        manager = DeepSymmSPMoEManager(
            tp_group=tp_group, max_tokens_per_rank=TOKENS_PER_RANK
        )
        sbuf = manager.get_sbuf(
            hidden_size=HIDDEN_SIZE,
            num_topk=TOP_K,
            combine_reduce_type=torch.bfloat16,
        )
        remapped = torch.empty(
            (total_tokens * TOP_K, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
        _, handle = sbuf.allgather_local_permute_fusion(
            hidden_shard=hidden_shard,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_experts=NUM_EXPERTS,
            remap_hidden_states=remapped,
            expert_map=routed.expert_map,
        )
        expert_output = torch.empty_like(remapped)
        fused_experts.apply_experts(
            output=expert_output,
            hidden_states=remapped,
            w1=routed.w13_weight,
            w2=routed.w2_weight,
            rows_per_expert=handle.rows_per_expert,
            num_tokens=total_tokens,
            topk=TOP_K,
            activation=routed.activation,
            expert_map=routed.expert_map,
            a1q_scale=None,
            a2_scale=fused_experts.a2_scale,
        )
        output = torch.empty_like(hidden_shard)
        sbuf.unpermute_reducescatter_fusion(
            expert_output=expert_output,
            handle=handle,
            output=output,
        )

        torch.testing.assert_close(output, ref_full[start:end], rtol=2e-2, atol=2e-2)
        manager.destroy()
        dist.barrier(tp_group)
    finally:
        cleanup_dist_env_and_memory()


@_SKIP_NO_XPU_DEEPSYMM
@multi_gpu_test(num_gpus=2)
def test_xpu_experts_apply_experts_matches_standard_moe() -> None:
    """XPUExperts.apply_experts() on DeepSymm pre-permuted inputs matches
    standard FusedMoE execution under TP=2."""
    mp.spawn(
        _xpu_experts_apply_experts_worker,
        args=(2, str(get_open_port())),
        nprocs=2,
    )


# --------------------------------------------------------------------------- #
# 2. DeepSymmSPMoE module tests (end-to-end custom op, shared experts, FP8,
#    manager lifecycle, and fail-fast checks)
# --------------------------------------------------------------------------- #


def _sp_moe_module_worker(
    rank: int,
    tp_size: int,
    distributed_init_port: str,
    with_shared_experts: bool,
    routed_scaling_factor: float,
    use_block_fp8: bool,
) -> None:
    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
    from vllm.distributed.device_communicators.xpu_communicator import XpuCommunicator
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.models.common.xpu.sp_moe import DeepSymmSPMoE, init_sp_moes

    device = torch.device(current_platform.device_type, rank)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(tp_size, 1, rank, distributed_init_port)

    tp_comm = get_tp_group().device_communicator
    assert isinstance(tp_comm, XpuCommunicator)

    try:
        total_tokens = TOKENS_PER_RANK * tp_size
        quant_config = (
            Fp8Config(weight_block_size=[FP8_BLOCK_SIZE, FP8_BLOCK_SIZE])
            if use_block_fp8
            else None
        )
        vllm_config = VllmConfig(
            model_config=ModelConfig(dtype="bfloat16"),
            parallel_config=ParallelConfig(tensor_parallel_size=tp_size),
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=total_tokens,
                max_model_len=total_tokens,
                is_encoder_decoder=False,
            ),
        )
        with set_current_vllm_config(vllm_config), device:
            gate = ReplicatedLinear(
                HIDDEN_SIZE,
                NUM_EXPERTS,
                bias=False,
                params_dtype=torch.bfloat16,
            )
            layer = FusedMoEFactory(
                num_experts=NUM_EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN_SIZE,
                intermediate_size=INTERMEDIATE_SIZE,
                params_dtype=torch.bfloat16,
                renormalize=True,
                quant_config=quant_config,
                routed_scaling_factor=routed_scaling_factor,
                gate=gate,
                prefix="model.layers.0.mlp.experts",
            )
            shared_experts = (
                _ReplicatedSharedMLP(HIDDEN_SIZE, device)
                if with_shared_experts
                else None
            )
            sp_moe = DeepSymmSPMoE(
                experts=layer,
                shared_experts=shared_experts,
                prefix="model.layers.0.mlp",
            )

        gate.weight.data.copy_(
            _make_seeded_tensor(
                tuple(gate.weight.shape), 31, device, torch.bfloat16, scale=0.2
            )
        )
        routed = layer.routed_experts
        if use_block_fp8:
            w13 = _make_seeded_tensor(
                (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
                32,
                device,
                torch.float8_e4m3fn,
                scale=1.0,
            )
            w2 = _make_seeded_tensor(
                (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE),
                33,
                device,
                torch.float8_e4m3fn,
                scale=1.0,
            )
            w13_scale = (
                _make_seeded_tensor(
                    (
                        NUM_EXPERTS,
                        (2 * INTERMEDIATE_SIZE) // FP8_BLOCK_SIZE,
                        HIDDEN_SIZE // FP8_BLOCK_SIZE,
                    ),
                    34,
                    device,
                    torch.float32,
                    scale=0.05,
                ).abs()
                + 0.01
            )
            w2_scale = (
                _make_seeded_tensor(
                    (
                        NUM_EXPERTS,
                        HIDDEN_SIZE // FP8_BLOCK_SIZE,
                        INTERMEDIATE_SIZE // FP8_BLOCK_SIZE,
                    ),
                    35,
                    device,
                    torch.float32,
                    scale=0.05,
                ).abs()
                + 0.01
            )
            _load_block_fp8_moe_weights(routed, w13, w13_scale, w2, w2_scale)
        else:
            w13 = _make_seeded_tensor(
                (NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE),
                32,
                device,
                torch.bfloat16,
            )
            w2 = _make_seeded_tensor(
                (NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE),
                33,
                device,
                torch.bfloat16,
            )
            _load_bf16_moe_weights(routed, w13, w2)
        layer._quant_method.process_weights_after_loading(routed)

        # Initialize via init_sp_moes helper (mirrors model post-load hook).
        container = nn.Module()
        container.sp_moe = sp_moe  # type: ignore[assignment]
        init_sp_moes(container)
        assert tp_comm.sp_moe_manager is not None
        assert sp_moe._manager is tp_comm.sp_moe_manager

        global_hidden = _make_seeded_tensor(
            (total_tokens, HIDDEN_SIZE), 36, device, torch.bfloat16, scale=0.5
        )
        start = rank * TOKENS_PER_RANK
        end = start + TOKENS_PER_RANK
        hidden_shard = global_hidden[start:end].contiguous()

        with set_forward_context(None, vllm_config, num_tokens=TOKENS_PER_RANK):
            actual = sp_moe(hidden_shard)

        with set_forward_context(None, vllm_config, num_tokens=total_tokens):
            global_logits, _ = gate(global_hidden)
            ref_routed = layer(global_hidden, global_logits)[start:end]
        expected = (
            ref_routed + shared_experts(hidden_shard)
            if shared_experts is not None
            else ref_routed
        )

        tol = 5e-2 if use_block_fp8 else 2e-2
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
        dist.barrier(get_tp_group().device_group)
    finally:
        cleanup_dist_env_and_memory()

    # XpuCommunicator.destroy() must deterministically clear sp_moe_manager.
    assert tp_comm.sp_moe_manager is None


@_SKIP_NO_XPU_DEEPSYMM
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "with_shared_experts, routed_scaling_factor, use_block_fp8",
    [
        (False, 1.0, False),
        (True, 2.0, False),
        (True, 1.0, True),
    ],
    ids=["bf16_routed_only", "bf16_shared_scaled", "block_fp8_shared"],
)
def test_deepsymm_sp_moe_matches_moe_runner(
    with_shared_experts: bool,
    routed_scaling_factor: float,
    use_block_fp8: bool,
) -> None:
    """DeepSymmSPMoE custom op matches standard MoERunner + shared experts
    across BF16 and Block-FP8 configs and cleans up sp_moe_manager on exit."""
    mp.spawn(
        _sp_moe_module_worker,
        args=(
            2,
            str(get_open_port()),
            with_shared_experts,
            routed_scaling_factor,
            use_block_fp8,
        ),
        nprocs=2,
    )


@_SKIP_NO_XPU_DEEPSYMM
def test_deepsymm_sp_moe_rejects_unsupported_config() -> None:
    """DeepSymmSPMoE fails fast on TP=1 or missing router gate instead of
    silently falling back to an unfused path."""
    from vllm.config import (
        ModelConfig,
        ParallelConfig,
        SchedulerConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory
    from vllm.models.common.xpu.sp_moe import DeepSymmSPMoE

    device = torch.device(current_platform.device_type, 0)
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(1, 1, 0, str(get_open_port()))

    try:
        vllm_config = VllmConfig(
            model_config=ModelConfig(dtype="bfloat16"),
            parallel_config=ParallelConfig(tensor_parallel_size=1),
            scheduler_config=SchedulerConfig(
                max_num_batched_tokens=64,
                max_model_len=64,
                is_encoder_decoder=False,
            ),
        )
        with set_current_vllm_config(vllm_config), device:
            layer = FusedMoEFactory(
                num_experts=NUM_EXPERTS,
                top_k=TOP_K,
                hidden_size=HIDDEN_SIZE,
                intermediate_size=INTERMEDIATE_SIZE,
                params_dtype=torch.bfloat16,
                prefix="model.layers.0.mlp.experts",
            )
            sp_moe = DeepSymmSPMoE(experts=layer, prefix="model.layers.0.mlp")

        with pytest.raises(NotImplementedError, match="tp_size <= 1"):
            sp_moe.process_weights_after_loading()
    finally:
        cleanup_dist_env_and_memory()
