# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression test for https://github.com/vllm-project/vllm/issues/48895.

On the NVFP4 path, moe_wna16_marlin_gemm's mul_topk_weights=True epilogue
folds global_scale into the topk-weight multiply and adds the per-expert
bias to the *unscaled* accumulator, so the bias ends up scaled by an extra,
spurious global_scale factor. _fused_marlin_moe's GEMM2 call must always use
mul_topk_weights=False and apply the topk-weight multiply externally;
otherwise a nonzero bias corrupts the output by orders of magnitude.
"""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_permute_bias,
    marlin_permute_scales,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _nvfp4_compute_scale_factor,
    is_fp4_marlin_supported,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

if not (current_platform.is_cuda() and is_fp4_marlin_supported()):
    pytest.skip("Requires an SM90+ GPU with Marlin", allow_module_level=True)

E, N_OUT, K_RAW, K_PAD = 8, 256, 256, 256
M, TOPK, BLOCK_M, GROUP = 8, 2, 16, 16

_E2M1_LUT = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def _build_nvfp4_moe_w2(dev, dt):
    codes = torch.randint(0, 256, (E, N_OUT, K_PAD // 2), dtype=torch.uint8, device=dev)
    scale_f = torch.rand(E, N_OUT, K_PAD // GROUP, device=dev) * 3 + 0.5
    scales_fp8 = scale_f.to(torch.float8_e4m3fn)
    gscale = torch.rand(E, device=dev) * 0.002 + 1e-4

    lo = _E2M1_LUT.to(dev)[(codes & 0xF).long()]
    hi = _E2M1_LUT.to(dev)[(codes >> 4).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(E, N_OUT, K_PAD)
    w = w * scales_fp8.float().repeat_interleave(GROUP, dim=2) * gscale.view(E, 1, 1)

    csf = _nvfp4_compute_scale_factor(scales_fp8.to(dt), dt)
    qw, ms = [], []
    for e in range(E):
        q = codes[e].view(torch.int32).T.contiguous()
        qw.append(
            ops.gptq_marlin_repack(b_q_weight=q, size_k=K_PAD, size_n=N_OUT, num_bits=4)
        )
        s = marlin_permute_scales(
            s=scales_fp8[e].to(dt).T, size_k=K_PAD, size_n=N_OUT, group_size=GROUP
        )
        s, _ = nvfp4_marlin_process_scales(s, scale_factor=csf, a_dtype=dt)
        ms.append(s)
    w_marlin, s_marlin = torch.stack(qw), torch.stack(ms)
    g_marlin = nvfp4_marlin_process_global_scale(gscale.float(), dt) / csf
    return w, w_marlin, s_marlin, g_marlin


@torch.no_grad()
def test_marlin_moe_gemm2_nvfp4_with_bias_matches_reference():
    torch.manual_seed(0)
    dev, dt = "cuda", torch.bfloat16
    w, w_marlin, s_marlin, g_marlin = _build_nvfp4_moe_w2(dev, dt)

    bias = (torch.rand(E, N_OUT, device=dev, dtype=dt) - 0.5) * 2.0
    bias_marlin = torch.stack([marlin_permute_bias(bias[e]) for e in range(E)])

    router = torch.randn(M, E, device=dev)
    topk_w, topk_ids = torch.topk(torch.softmax(router, -1), TOPK, dim=-1)
    sorted_ids, expert_ids, num_post_pad = moe_align_block_size(
        topk_ids.to(torch.int32), BLOCK_M, E
    )
    act = torch.randn(M * TOPK, K_PAD, device=dev, dtype=dt) * 0.5
    topk_weights = topk_w.reshape(-1).float()  # _fused_marlin_moe always passes fp32

    row_expert = torch.full((M * TOPK,), -1, dtype=torch.long, device=dev)
    for b in range(len(expert_ids)):
        if expert_ids[b] < 0:
            continue
        for sid in sorted_ids[b * BLOCK_M : (b + 1) * BLOCK_M]:
            if sid < M * TOPK:
                row_expert[sid] = expert_ids[b]

    ref = torch.zeros(M * TOPK, N_OUT, device=dev)
    for r in range(M * TOPK):
        e = row_expert[r].item()
        if e >= 0:
            ref[r] = (act[r].float() @ w[e].T + bias[e].float()) * topk_weights[r]

    c = torch.zeros(M * TOPK, N_OUT, device=dev, dtype=dt)
    out = ops.moe_wna16_marlin_gemm(
        input=act,
        output=c,
        b_qweight=w_marlin,
        b_bias=bias_marlin,
        b_scales=s_marlin,
        global_scale=g_marlin,
        b_qzeros=None,
        workspace=torch.zeros(1024, dtype=torch.int, device=dev),
        sorted_token_ids=sorted_ids,
        expert_ids=expert_ids,
        num_tokens_past_padded=num_post_pad,
        topk_weights=topk_weights,
        moe_block_size=BLOCK_M,
        top_k=1,
        mul_topk_weights=False,  # what _fused_marlin_moe's GEMM2 call always uses
        b_q_type=scalar_types.float4_e2m1f,
        size_m=M * TOPK,
        size_n=N_OUT,
        size_k=K_PAD,
        use_atomic_add=False,
        use_fp32_reduce=True,
        is_zp_float=False,
    )
    out = (out * topk_weights.view(-1, 1).to(out.dtype)).float()

    valid = row_expert >= 0
    rel_err = (out[valid] - ref[valid]).norm(dim=-1) / (ref[valid].norm(dim=-1) + 1e-9)
    assert rel_err.max() < 0.05, f"max relative error {rel_err.max().item():.3e}"
