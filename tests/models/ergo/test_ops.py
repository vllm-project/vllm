# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's Triton ops against torch references of the same math."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_output import (
    UnfinalizedMoEOutput,
    route_major_moe_output,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
from vllm.models.ergo.nvidia.ops.norm import residual_norm
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Triton kernel needs a GPU"
)


def expert_rmsnorm_weighted_sum(
    unfinalized: UnfinalizedMoEOutput,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> None:
    """Ergo's finalize: per-expert norm scales, routes rounded to bf16."""
    fused_post_expert_finalize(
        unfinalized.gemm2_permuted,
        scales,
        unfinalized.expert_weights,
        eps,
        0.0,
        False,
        output,
        topk_ids=unfinalized.topk_ids,
        expert_map=expert_map,
        permuted_idx=unfinalized.expanded_idx_to_permuted_idx,
        round_routes=True,
    )


def expert_rmsnorm_weighted_sum_reference(
    unfinalized: UnfinalizedMoEOutput,
    scales: torch.Tensor,
    expert_map: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> None:
    """Torch reference of `expert_rmsnorm_weighted_sum`."""
    rows = unfinalized.gemm2_permuted
    permuted_idx = unfinalized.expanded_idx_to_permuted_idx.long()
    topk_ids = unfinalized.topk_ids
    assert topk_ids is not None
    is_local = permuted_idx >= 0
    slots = topk_ids.long().clamp(min=0)
    if expert_map is not None:
        slots = expert_map.long()[slots].clamp(min=0)
    routes = rows[permuted_idx.clamp(min=0)].float()
    rstd = torch.rsqrt(routes.square().mean(-1, keepdim=True) + eps)
    normed = (routes * rstd * scales[slots]).to(torch.bfloat16)
    weights = unfinalized.expert_weights.float().masked_fill(~is_local, 0.0)
    normed = normed.float().masked_fill(~is_local[..., None], 0.0)
    output.copy_((normed * weights[..., None]).sum(1))


def residual_norm_reference(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of `residual_norm`."""
    branch = branch.float()
    if shared is not None:
        assert shared_scale is not None
        s = shared.float()
        s = s / torch.sqrt(s.square().mean(-1, keepdim=True) + eps) * shared_scale
        branch = (branch + s.to(torch.bfloat16).float()).to(torch.bfloat16).float()
    branch = torch.nn.functional.rms_norm(branch, post_weight.shape, post_weight, eps)
    residual = branch_coef * branch + residual_coef * residual
    next_input = torch.nn.functional.rms_norm(
        residual, next_weight.shape, next_weight, eps
    )
    return residual, next_input.to(torch.bfloat16)


@pytest.mark.parametrize("num_tokens", [1, 7, 64])
@pytest.mark.parametrize("hidden_size", [256, 8192])
@pytest.mark.parametrize("with_expert_map", [False, True])
def test_expert_rmsnorm_weighted_sum_matches_reference_with_remote_routes(
    num_tokens: int, hidden_size: int, with_expert_map: bool
):
    """Remote routes add nothing; local ones use their local slot's scale."""
    torch.manual_seed(0)
    num_local, top_k, num_rows = 16, 8, num_tokens * 8 + 5
    rows = torch.randn(num_rows, hidden_size, device="cuda", dtype=torch.bfloat16)
    # Rows past the routed ones hold garbage the finalize must never read.
    rows[-5:] = float("nan")
    permuted_idx = torch.randperm(num_rows - 5, device="cuda", dtype=torch.int32)
    permuted_idx = permuted_idx[: num_tokens * top_k].view(num_tokens, top_k)
    permuted_idx[torch.rand(num_tokens, top_k, device="cuda") < 0.4] = -1
    expert_map = None
    num_global = num_local
    if with_expert_map:
        # Half of 32 global experts are local, in a shuffled slot order.
        num_global = 2 * num_local
        expert_map = torch.full((num_global,), -1, device="cuda", dtype=torch.int32)
        local_ids = torch.randperm(num_global, device="cuda")[:num_local]
        expert_map[local_ids] = torch.randperm(
            num_local, device="cuda", dtype=torch.int32
        )
    topk_ids = torch.randint(
        num_global, (num_tokens, top_k), device="cuda", dtype=torch.int32
    )
    if expert_map is not None:
        permuted_idx[expert_map[topk_ids] < 0] = -1
    unfinalized = UnfinalizedMoEOutput(
        gemm2_permuted=rows,
        expert_weights=torch.rand(num_tokens, top_k, device="cuda"),
        expanded_idx_to_permuted_idx=permuted_idx,
        topk_ids=topk_ids,
    )
    scales = torch.rand(num_local, hidden_size, device="cuda") + 0.5
    out = torch.empty(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    ref = torch.empty_like(out)

    expert_rmsnorm_weighted_sum(unfinalized, scales, expert_map, 1e-12, out)
    expert_rmsnorm_weighted_sum_reference(unfinalized, scales, expert_map, 1e-12, ref)

    torch.testing.assert_close(out, ref)


def test_route_major_skips_padding_routes():
    """`topk_ids == -1` adds nothing, even when `expert_map[-1]` is local."""
    torch.manual_seed(0)
    num_tokens, top_k, hidden_size, num_local = 4, 8, 256, 4
    expert_map = torch.full((8,), -1, device="cuda", dtype=torch.int32)
    expert_map[4:] = torch.arange(num_local, device="cuda", dtype=torch.int32)
    topk_ids = torch.randint(8, (num_tokens, top_k), device="cuda", dtype=torch.int32)
    topk_ids[:, -2:] = -1
    routes = torch.randn(
        num_tokens, top_k, hidden_size, device="cuda", dtype=torch.bfloat16
    )
    weights = torch.rand(num_tokens, top_k, device="cuda")
    scales = torch.rand(num_local, hidden_size, device="cuda") + 0.5
    unfinalized = route_major_moe_output(routes, weights, topk_ids, expert_map)
    out = torch.empty(num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16)
    expert_rmsnorm_weighted_sum(unfinalized, scales, expert_map, 1e-12, out)

    kept = UnfinalizedMoEOutput(
        gemm2_permuted=unfinalized.gemm2_permuted,
        expert_weights=weights[:, :-2],
        expanded_idx_to_permuted_idx=unfinalized.expanded_idx_to_permuted_idx[:, :-2],
        topk_ids=topk_ids[:, :-2],
    )
    ref = torch.empty_like(out)
    expert_rmsnorm_weighted_sum_reference(kept, scales, expert_map, 1e-12, ref)

    assert (unfinalized.expanded_idx_to_permuted_idx[:, -2:] == -1).all()
    torch.testing.assert_close(out, ref)


@pytest.mark.parametrize("num_tokens", [1, 8, 300])
@pytest.mark.parametrize("with_shared", [False, True])
def test_residual_norm_matches_reference(num_tokens: int, with_shared: bool):
    torch.manual_seed(0)
    hidden_size = 8192
    f32 = dict(device="cuda", dtype=torch.float32)
    args = dict(
        branch=torch.randn(
            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
        ),
        residual=torch.randn(num_tokens, hidden_size, **f32) * 4,
        post_weight=torch.rand(hidden_size, **f32) + 0.5,
        branch_coef=torch.rand(hidden_size, **f32),
        residual_coef=torch.rand(hidden_size, **f32),
        next_weight=torch.rand(hidden_size, **f32) + 0.5,
        eps=1e-12,
    )
    if with_shared:
        args["shared"] = torch.randn_like(args["branch"]) * 3
        args["shared_scale"] = torch.rand(hidden_size, **f32) + 0.5

    residual, next_input = residual_norm(**args)
    ref_residual, ref_next_input = residual_norm_reference(**args)

    _assert_close_up_to_bf16_flips(residual, ref_residual, rtol=1e-4)
    _assert_close_up_to_bf16_flips(next_input.float(), ref_next_input.float(), 2**-7)


def _assert_close_up_to_bf16_flips(actual, expected, rtol):
    """Reduction order may move a few elements by one bf16 step."""
    diff = (actual - expected).abs()
    loose = diff > rtol * expected.abs() + 1e-5
    assert loose.float().mean() < 1e-4
    assert (diff[loose] <= 2**-6 * expected.abs().max()).all()


EPS = 1e-6
MAX_POSITION = 4096


def _inputs(num_tokens, head_dim, num_q_heads, num_kv_heads):
    torch.manual_seed(0)
    width = (num_q_heads + 2 * num_kv_heads) * head_dim
    # A padded row stride, as from a sliced projection output.
    qkv = torch.randn(num_tokens, width + 64, device="cuda", dtype=torch.bfloat16)
    qkv = qkv[:, :width] * 3
    # Longer than the batch, as with padded positions.
    positions = torch.randint(MAX_POSITION, (num_tokens + 5,), device="cuda")
    q_weight = torch.rand(head_dim, device="cuda") + 0.5
    k_weight = torch.rand(head_dim, device="cuda") + 0.5
    # Ergo's `RotaryEmbedding` cache at theta 1e6, kept in fp32.
    exponent = torch.arange(0, head_dim, 2).float() / head_dim
    freqs = torch.outer(torch.arange(MAX_POSITION).float(), 1.0 / 1e6**exponent)
    cos_sin_cache = torch.cat((freqs.cos(), freqs.sin()), -1).to("cuda")
    return (
        qkv,
        positions,
        q_weight,
        k_weight,
        EPS,
        cos_sin_cache,
        num_q_heads,
        num_kv_heads,
    )


def qk_norm_rope(qkv, positions, q_weight, k_weight, eps, cos_sin_cache, hq, hkv):
    """Ergo's sliding-window call of `fused_qk_norm_rope`, on a copy of `qkv`."""
    head_dim = q_weight.shape[0]
    qkv = qkv.clone(memory_format=torch.contiguous_format)
    ops.fused_qk_norm_rope(
        qkv,
        hq,
        hkv,
        hkv,
        head_dim,
        eps,
        q_weight,
        k_weight,
        cos_sin_cache,
        False,
        positions[: qkv.shape[0]],
    )
    q, k, _ = qkv.split([hq * head_dim, hkv * head_dim, hkv * head_dim], dim=-1)
    return q, k


def _unfused(qkv, positions, q_weight, k_weight, eps, cos_sin_cache, hq, hkv):
    """Per-head q/k RMSNorm then interleaved RoPE in fp32, rounded once."""
    head_dim = q_weight.shape[0]
    q_size, kv_size = hq * head_dim, hkv * head_dim
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)

    def norm_heads(heads, weight):
        a = heads.reshape(-1, head_dim).float()
        a = a / torch.sqrt(a.square().mean(-1, keepdim=True) + eps) * weight
        return a.view(heads.shape)

    q, k = norm_heads(q, q_weight), norm_heads(k, k_weight)
    q, k = RotaryEmbedding.forward_static(
        positions[: qkv.shape[0]],
        q,
        k,
        head_dim,
        head_dim,
        cos_sin_cache,
        is_neox_style=False,
    )
    assert k is not None
    return q.to(qkv.dtype), k.to(qkv.dtype)


def _assert_matches_unfused(outs, args):
    """A few elements may move by one bf16 step."""
    for out, ref in zip(outs, _unfused(*args)):
        assert out.shape == ref.shape
        out, ref = out.float(), ref.float()
        diff = (out - ref).abs()
        flipped = diff > 0
        assert flipped.float().mean() < 1e-3
        assert (diff[flipped] <= 2**-6 * ref.abs().max()).all()


@pytest.mark.parametrize("num_tokens", [1, 17, 300])
@pytest.mark.parametrize("head_dim", [64, 128])
# TP4 of the release (16 q / 2 kv heads) and TP8 (one kv head per rank).
@pytest.mark.parametrize("num_heads", [(16, 2), (8, 1)])
def test_qk_norm_rope_matches_unfused_path(
    num_tokens: int, head_dim: int, num_heads: tuple[int, int]
):
    args = _inputs(num_tokens, head_dim, *num_heads)
    _assert_matches_unfused(qk_norm_rope(*args), args)


def test_qk_norm_rope_compiled_matches_unfused_path():
    """The in-place op traces under torch.compile."""
    args = _inputs(17, 128, 16, 2)
    compiled = torch.compile(qk_norm_rope, fullgraph=True, dynamic=True)
    _assert_matches_unfused(compiled(*args), args)
