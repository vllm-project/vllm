# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    determine_expert_map,
)
from vllm.model_executor.layers.fused_moe.experts.hpc_w4a8_moe import (
    HPCW4A8Experts,
    prepare_hpc_w4a8_weights,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform


@pytest.fixture
def vllm_config():
    with set_current_vllm_config(VllmConfig()):
        yield


@pytest.fixture
def hpc_w4a8_ops():
    if not current_platform.is_cuda() or not current_platform.is_device_capability(90):
        pytest.skip("HPC-Ops W4A8 MoE requires SM90")
    packing = pytest.importorskip("hpc.w4a8")
    moe = pytest.importorskip("hpc.fuse_moe")
    if not hasattr(moe, "fuse_moe_w4a8"):
        pytest.skip("Installed HPC-Ops lacks the W4A8 MoE API")
    return packing.prepare_w4a8_weights, moe.fuse_moe_w4a8


def _hpc_config(**overrides):
    config = make_dummy_moe_config(
        num_experts=2, experts_per_token=2, hidden_dim=256, intermediate_size=512
    )
    return replace(config, moe_backend="hpc", **overrides)


def test_hpc_mxfp4_requires_online_quantization(vllm_config):
    with pytest.raises(ValueError, match="not supported for MXFP4 MoE"):
        select_mxfp4_moe_backend(_hpc_config(), kFp8Dynamic128Sym)


def test_hpc_mxfp4_requires_dynamic_fp8_activations(vllm_config):
    with pytest.raises(ValueError, match="fp8_per_block_dynamic"):
        select_mxfp4_moe_backend(_hpc_config(), online_quantization=True)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        pytest.param(
            {"intermediate_size": 384},
            "divisible by 256",
            id="unaligned-intermediate-size",
        ),
        pytest.param({"in_dtype": torch.float16}, "requires BF16", id="non-bf16"),
        pytest.param(
            {"experts_per_token": 3},
            "top-k up to 16",
            id="topk-exceeds-local-experts",
        ),
    ],
)
def test_hpc_mxfp4_rejects_incompatible_configs(vllm_config, overrides, reason):
    with pytest.raises(ValueError, match=reason):
        select_mxfp4_moe_backend(
            _hpc_config(**overrides), kFp8Dynamic128Sym, online_quantization=True
        )


def test_hpc_mxfp4_ep_graph_matches_local_routes(
    vllm_config, workspace_init, hpc_w4a8_ops
):
    """Check the oracle, weight packing, FP8 deferral, and local expert masking."""
    prepare_native_weights, native_moe = hpc_w4a8_ops
    config = _hpc_config()
    config = replace(
        config,
        num_experts=4,
        num_logical_experts=4,
        swiglu_limit=0.1,
        moe_parallel_config=replace(
            config.moe_parallel_config, use_ep=True, ep_size=2, ep_rank=1
        ),
    )
    backend, experts_cls = select_mxfp4_moe_backend(
        config, kFp8Dynamic128Sym, online_quantization=True
    )
    assert (backend, experts_cls) == (Mxfp4MoeBackend.HPC_SM90, HPCW4A8Experts)

    auto_config = replace(config, moe_backend="auto", swiglu_limit=None)
    auto_backend, _ = select_mxfp4_moe_backend(auto_config, online_quantization=True)
    assert auto_backend is not backend

    local_experts, expert_map, _ = determine_expert_map(
        ep_size=2, ep_rank=1, global_num_experts=4
    )
    assert expert_map is not None
    expert_map = expert_map.cuda()
    h, i = config.hidden_dim, config.intermediate_size_per_partition
    generator = torch.Generator(device="cuda").manual_seed(0)
    raw_w13 = torch.randint(
        0,
        256,
        (local_experts, 2 * i, h // 2),
        generator=generator,
        device="cuda",
        dtype=torch.uint8,
    )
    raw_w2 = torch.randint(
        0,
        256,
        (local_experts, h, i // 2),
        generator=generator,
        device="cuda",
        dtype=torch.uint8,
    )
    raw_s13 = torch.full(
        (local_experts, 2 * i, h // 32), 123, device="cuda", dtype=torch.uint8
    )
    raw_s2 = torch.full(
        (local_experts, h, i // 32), 124, device="cuda", dtype=torch.uint8
    )
    layer = torch.nn.Module()
    w13, w2, s13, s2 = prepare_hpc_w4a8_weights(layer, raw_w13, raw_w2, raw_s13, raw_s2)
    quant_config = make_mxfp4_moe_quant_config(
        backend, s13, s2, layer=layer, swiglu_limit=config.swiglu_limit
    )
    assert quant_config is not None
    kernel = make_mxfp4_moe_kernel(quant_config, config, experts_cls, backend)
    assert not kernel.output_is_reduced()

    x = torch.randn((3, h), generator=generator, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.tensor([[2, 3], [0, 1], [3, -1]], device="cuda", dtype=torch.int64)
    local_ids = torch.tensor(
        [[0, 1], [-1, -1], [1, -1]], device="cuda", dtype=torch.int32
    )
    topk_weights = torch.tensor(
        [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]], device="cuda", dtype=torch.float32
    )
    expected = native_moe(
        x,
        *prepare_native_weights(raw_w13, raw_s13),
        *prepare_native_weights(raw_w2, raw_s2),
        local_ids,
        topk_weights,
        swiglu_limit=config.swiglu_limit,
    )
    assert torch.count_nonzero(expected[0]) > 0
    assert torch.count_nonzero(expected[1]) == 0

    def run():
        return kernel.apply(
            hidden_states=x,
            w1=w13,
            w2=w2,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            activation=config.activation,
            expert_map=expert_map,
            global_num_experts=config.num_experts,
            apply_router_weight_on_input=False,
        )

    torch.testing.assert_close(run(), expected, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    torch.testing.assert_close(captured, expected, atol=0, rtol=0)

    topk_ids.fill_(0)
    graph.replay()
    torch.testing.assert_close(captured, torch.zeros_like(captured), atol=0, rtol=0)
