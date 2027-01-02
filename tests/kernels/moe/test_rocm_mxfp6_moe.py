# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native MXFP6 W6A16 MoE experts (`RocmMxfp6Experts`) against the
bf16 MoE of the dequantized (`dequant_mxfp6`) weights the emulation runs."""

import pytest
import torch

from tests.kernels.utils import torch_experts
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx942

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm()
    or not (current_platform.supports_mx() or on_gfx942()),
    reason="native MXFP6 MoE requires gfx942 or gfx95x",
)

import vllm.model_executor.layers.fused_moe.modular_kernel as mk  # noqa: E402
from tests.kernels.moe.utils import make_dummy_moe_config  # noqa: E402
from tests.kernels.quantization.test_rocm_mxfp6_linear import (  # noqa: E402
    _pack,
    _random_mxfp6,
)
from vllm.model_executor.kernels.linear.mxfp6.rocm import (  # noqa: E402
    _dequant,
    repack_mxfp6_weight,
)
from vllm.model_executor.layers.fused_moe.config import (  # noqa: E402
    ocp_mx_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_mxfp6_moe import (  # noqa: E402
    _DOT_BLOCK_M,
    RocmMxfp6Experts,
    _mxfp6_moe_gemm,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep import (  # noqa: E402
    MoEPrepareAndFinalizeNoDPEPModular,
)
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import (  # noqa: E402
    dequant_mxfp6,
)


def _experts(e: int, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every FP6 code, with scales that keep the weights below 0.5 so the two
    chained GEMMs stay in a realistic range."""
    w = torch.stack([_random_mxfp6(n, k, "e2m3")[0] for _ in range(e)])
    s = torch.randint(119, 124, (e, n, k // 32), dtype=torch.uint8, device="cuda")
    return w, s


@pytest.mark.parametrize("weight_dtype", ["mxfp6_e2m3", "mxfp6_e3m2"])
# 1 token skips the alignment (without EP), 64 tokens use 32-row blocks and 300 the
# tl.dot kernel; fp16 activations take the dequantized path.
@pytest.mark.parametrize(
    "m,dtype",
    [
        (1, torch.bfloat16),
        (64, torch.bfloat16),
        (300, torch.bfloat16),
        (64, torch.float16),
    ],
)
# Hidden 512 and an intermediate of 352, whose K pads to the 512 tile.
@pytest.mark.parametrize("hidden,inter", [(512, 352), (1024, 768)])
@pytest.mark.parametrize("ep", [False, True])
def test_moe_matches_dequantized(
    weight_dtype, m, dtype, hidden, inter, ep, workspace_init, default_vllm_config
):
    torch.manual_seed(0)
    e, topk = 16, 4
    # Under EP this rank holds the odd experts, as local experts 0..e/2 - 1.
    n_local = e // 2 if ep else e
    w13, s13 = _experts(n_local, 2 * inter, hidden)
    w2, s2 = _experts(n_local, hidden, inter)
    quant_dtype = "fp6_" + weight_dtype.removeprefix("mxfp6_")
    w13_ref = dequant_mxfp6(w13, s13, dtype, quant_dtype)
    w2_ref = dequant_mxfp6(w2, s2, dtype, quant_dtype)
    expert_map = None
    if ep:
        expert_map = torch.full((e,), -1, dtype=torch.int32, device="cuda")
        expert_map[1::2] = torch.arange(n_local, dtype=torch.int32, device="cuda")

    layer = torch.nn.Module()
    params = {"w13_weight": w13, "w2_weight": w2}
    params |= {"w13_weight_scale": s13, "w2_weight_scale": s2}
    for name, t in params.items():
        layer.register_parameter(name, torch.nn.Parameter(t, requires_grad=False))
    quant_config = ocp_mx_moe_quant_config(None, s13, s2, weight_dtype=weight_dtype)
    moe_config = make_dummy_moe_config(
        num_experts=e, num_local_experts=n_local, experts_per_token=topk,
        hidden_dim=hidden, intermediate_size=inter, max_num_tokens=m,
    )  # fmt: skip
    experts = RocmMxfp6Experts(moe_config, quant_config)
    experts.process_weights_after_loading(layer)
    kernel = mk.FusedMoEKernel(MoEPrepareAndFinalizeNoDPEPModular(), experts)

    x = torch.randn(m, hidden, dtype=dtype, device="cuda")
    score = torch.softmax(torch.randn(m, e, device="cuda"), dim=-1)
    topk_weights, topk_ids = torch.topk(score, topk)
    topk_ids = topk_ids.to(torch.int32)
    out = kernel.apply(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        activation=moe_config.activation,
        global_num_experts=e,
        expert_map=expert_map,
        apply_router_weight_on_input=False,
    )
    ref = torch_experts(
        x, w13_ref, w2_ref, topk_weights, topk_ids, e if ep else -1,
        expert_map=expert_map,
    )  # fmt: skip
    # Both round the intermediate activations to bf16, in different places:
    # allow two bf16 epsilons of the output's scale.
    torch.testing.assert_close(out, ref, atol=ref.abs().max().item() / 64, rtol=0)


@pytest.mark.parametrize("fmt", ["e2m3", "e3m2"])
def test_dot_kernel_converts_every_code_exactly(fmt):
    """One-hot activations through the tl.dot kernel read the weight back:
    every code under every E8M0 scale whose values stay finite (0 to 250)."""
    codes = torch.arange(64, dtype=torch.int32, device="cuda").repeat(251, 4)
    scale = torch.arange(251, device="cuda").to(torch.uint8)[:, None].repeat(1, 8)
    w, s = repack_mxfp6_weight(_pack(codes), scale)
    x = torch.eye(256, dtype=torch.bfloat16, device="cuda")
    ids = torch.zeros(256, 1, dtype=torch.int32, device="cuda")
    route = moe_align_block_size(ids, _DOT_BLOCK_M, 1, None)
    out = torch.empty(256, 251, dtype=torch.bfloat16, device="cuda")
    _mxfp6_moe_gemm(x, w[None], s[None], out, None, *route, 256, 1, _DOT_BLOCK_M, fmt)
    torch.testing.assert_close(out.T, _dequant(w, s, 251, 256, fmt), atol=0, rtol=0)
