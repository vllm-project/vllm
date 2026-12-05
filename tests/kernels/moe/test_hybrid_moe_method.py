# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import CompilationConfig, CompilationMode, OffloadConfig
from vllm.config.offload import HybridMoEOffloadConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.cpu_moe_worker import (
    ensure_cpu_moe_loaded,
)
from vllm.model_executor.layers.fused_moe.hybrid_moe import (
    HybridMoEMethod,
    HybridMoEPlanner,
)
from vllm.model_executor.offloader.base import NoopOffloader, create_offloader

if not ensure_cpu_moe_loaded():
    pytest.skip("_C_cpu_moe library not built", allow_module_level=True)


def test_offload_config_and_splitting_ops():
    cfg = OffloadConfig(
        offload_backend="hybrid_moe",
        hybrid_moe=HybridMoEOffloadConfig(cpu_moe_gpu_experts=16),
    )
    assert isinstance(create_offloader(cfg), NoopOffloader)

    comp = CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    comp.set_splitting_ops_for_v1(
        all2all_backend="allgather_reducescatter",
        offload_backend=cfg.offload_backend,
    )
    assert comp.splitting_ops is not None
    assert "_C_cpu_moe::submit" in comp.splitting_ops
    assert "_C_cpu_moe::sync_add" in comp.splitting_ops


def test_lfm25_24b_a2b_hybrid_moe_split(tmp_path):
    """Validate HybridMoEPlanner + HybridMoEMethod with LFM2.5-24B-A2B dims
    (E=64, top_k=4, H=2048, N=1536, bfloat16) and M > MAX_HYBRID_TOKENS."""
    HybridMoEPlanner.reset()
    torch.ops._C_cpu_moe.reset_layers()
    torch.manual_seed(0)

    E, H, N, topk = 64, 2048, 1536, 4
    E_gpu = 8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _MockGpuMethod:
        def __init__(self, moe_cfg: FusedMoEConfig):
            self.moe = moe_cfg
            self.moe_quant_config = None

        def get_fused_moe_quant_config(self, layer):
            return None

        def maybe_roundup_sizes(self, h, n, dt, pc):
            return h, n

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **kwargs,
        ):
            dev = torch.empty(0).device
            layer.w13_weight = torch.nn.Parameter(
                torch.empty(
                    (num_experts, 2 * intermediate_size_per_partition, hidden_size),
                    dtype=params_dtype,
                    device=dev,
                ),
                requires_grad=False,
            )
            layer.w2_weight = torch.nn.Parameter(
                torch.empty(
                    (num_experts, hidden_size, intermediate_size_per_partition),
                    dtype=params_dtype,
                    device=dev,
                ),
                requires_grad=False,
            )

        def process_weights_after_loading(self, layer):
            pass

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            out = torch.zeros_like(x, dtype=torch.float32)
            assert layer._expert_map is not None
            for e in range(E_gpu):
                # Map global expert e
                mask = topk_ids == e
                if mask.any():
                    gu = torch.nn.functional.linear(
                        x.float(), layer.w13_weight[e].float()
                    )
                    act = torch.nn.functional.silu(gu[:, :N]) * gu[:, N:]
                    eo = torch.nn.functional.linear(act, layer.w2_weight[e].float())
                    w_e = (topk_weights * mask.float()).sum(dim=-1, keepdim=True)
                    out = out + eo * w_e
            return out.to(x.dtype)

    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=topk,
        hidden_dim=H,
        intermediate_size_per_partition=N,
        num_local_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.Default,
    )

    class _MockLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.activation = MoEActivation.SILU
            self.apply_router_weight_on_input = False
            self.local_num_experts = E
            self._expert_map = None

        def weight_loader(
            self,
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success=False,
        ):
            if shard_id == "w1":
                param.data[expert_id, :N, :].copy_(loaded_weight)
            elif shard_id == "w3":
                param.data[expert_id, N:, :].copy_(loaded_weight)
            elif shard_id == "w2":
                param.data[expert_id].copy_(loaded_weight)
            return True if return_success else None

    layer = _MockLayer()
    gpu_method = _MockGpuMethod(moe_cfg)
    hybrid = HybridMoEMethod(
        gpu_method,  # type: ignore[arg-type]
        HybridMoEOffloadConfig(cpu_moe_gpu_experts=E_gpu),
        "model.layers.2.mlp.experts",
    )

    # 1. Meta allocation during init uses 0 B
    hybrid.create_weights(
        layer, E, H, N, torch.bfloat16, weight_loader=layer.weight_loader
    )
    assert layer.w13_weight.device.type == "meta"
    assert layer.w2_weight.device.type == "meta"

    # 2. Stream per-expert shards (safetensors-style)
    w1_all = torch.randn((E, N, H), dtype=torch.bfloat16) * 0.02
    w3_all = torch.randn((E, N, H), dtype=torch.bfloat16) * 0.02
    w2_all = torch.randn((E, H, N), dtype=torch.bfloat16) * 0.02
    for e in range(E):
        hybrid.load_expert_weight(
            layer, layer.w13_weight, w1_all[e], "w1", "w1", e, layer.weight_loader
        )
        hybrid.load_expert_weight(
            layer, layer.w13_weight, w3_all[e], "w3", "w3", e, layer.weight_loader
        )
        hybrid.load_expert_weight(
            layer, layer.w2_weight, w2_all[e], "w2", "w2", e, layer.weight_loader
        )

    hybrid.process_weights_after_loading(layer)
    assert layer.local_num_experts == E_gpu
    assert layer.w13_weight.device.type == device.type
    assert layer.w13_weight.shape == (E_gpu, 2 * N, H)

    # 3. Verify decode (M=6) and micro-batched prefill (M=520 > MAX_HYBRID_TOKENS=512)
    for M in (6, 520):
        x = torch.randn((M, H), device=device, dtype=torch.bfloat16)
        logits = torch.randn((M, E), device=device, dtype=torch.float32)
        topk_w, topk_ids = torch.topk(logits.softmax(dim=-1), topk, dim=-1)
        topk_ids = topk_ids.to(torch.int32)

        out = hybrid.apply(layer, x, topk_w, topk_ids, None, None)
        assert isinstance(out, torch.Tensor) and out.shape == (M, H)

        # Reference on CPU
        ref = torch.zeros((M, H), dtype=torch.float32)
        x_cpu, tw_cpu, ti_cpu = x.cpu().float(), topk_w.cpu(), topk_ids.cpu()
        for t in range(M):
            for k in range(topk):
                eid = int(ti_cpu[t, k])
                g = torch.nn.functional.linear(x_cpu[t : t + 1], w1_all[eid].float())
                u = torch.nn.functional.linear(x_cpu[t : t + 1], w3_all[eid].float())
                eout = torch.nn.functional.linear(
                    torch.nn.functional.silu(g) * u, w2_all[eid].float()
                )
                ref[t : t + 1] += float(tw_cpu[t, k]) * eout
        torch.testing.assert_close(out.cpu().float(), ref, atol=5e-2, rtol=5e-2)

    torch.ops._C_cpu_moe.reset_layers()
    HybridMoEPlanner.reset()
