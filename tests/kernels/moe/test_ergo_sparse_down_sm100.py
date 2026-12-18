# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's sparse GEMM2 in FlashInfer's TRT-LLM runner (SM100) against TRT-LLM's
GEMM2 and vLLM's post-expert finalize, eager and in a CUDA graph. Needs
FlashInfer patched with tools/ergo/flashinfer_gemm2_hook.py."""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.moe_output import (
    convert_flashinfer_moe_output,
)
from vllm.model_executor.layers.fused_moe.post_expert_norm import (
    fused_post_expert_finalize,
)
from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
    activation_to_flashinfer_int,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.models.ergo.nvidia.ops.sparse_down_sm100 import (
    ErgoSparseDown,
    sparse_down_supported,
    w2_to_e4m3,
)

pytestmark = pytest.mark.skipif(
    not sparse_down_supported(),
    reason="needs SM100 and FlashInfer patched with the Ergo GEMM2 hook",
)

H, K, NUM_EXPERTS, LOCAL_EXPERTS, TOP_K, EPS = 8192, 4096, 16, 8, 8, 1e-5


def mxfp4(experts: int, n: int, k: int, gen: torch.Generator):
    """Random MXFP4 `[E, N, K / 2]` with E8M0 scales `[E, N, K / 32]`."""
    kw = dict(dtype=torch.uint8, device="cuda", generator=gen)
    w = torch.randint(0, 256, (experts, n, k // 2), **kw)
    s = torch.randint(118, 124, (experts, n, k // 32), **kw)
    return w, s


def trtllm_layout(w: torch.Tensor, s: torch.Tensor, cache: dict):
    """TRT-LLM's shuffled MXFP4 weight and interleaved scales."""
    from flashinfer.fp4_quantization import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    perm = get_w2_permute_indices_with_cache(cache, w[0], 128).to(w.device)
    perm_s = get_w2_permute_indices_with_cache(cache, s[0], 128, num_elts_per_sf=16).to(
        s.device
    )
    s = s[:, perm_s].contiguous()
    e, n, k = s.shape
    s = nvfp4_block_scale_interleave(s.reshape(e * n, k)).reshape(e, n, k)
    return w[:, perm].contiguous(), s.view(torch.uint8)


class Layer:
    """One rank's experts of an Ergo layer, run as `ErgoHybridMoEExperts` runs
    them: TRT-LLM's routed MoE without finalize, then vLLM's finalize."""

    def __init__(self, gen: torch.Generator) -> None:
        w13, w13_scale = mxfp4(LOCAL_EXPERTS, K, H, gen)
        w2, w2_scale = mxfp4(LOCAL_EXPERTS, H, K, gen)
        self.norm_scale = 1 + 0.1 * torch.randn(
            LOCAL_EXPERTS, H, device="cuda", generator=gen
        )
        self.expert_map = torch.full(
            (NUM_EXPERTS,), -1, dtype=torch.int32, device="cuda"
        )
        self.expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, device="cuda")
        self.sparse_down = ErgoSparseDown(
            w2,
            w2_scale,
            self.norm_scale,
            EPS,
            self.expert_map,
            max_tokens=64,
            top_k=TOP_K,
            prefix="test",
        )
        cache: dict = {}
        self.w13, self.w13_scale = trtllm_layout(w13, w13_scale, cache)
        self.w2, self.w2_scale = trtllm_layout(w2, w2_scale, cache)

    def trtllm(self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor):
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        xq, x_scale = mxfp8_e4m3_quantize(x, False, 256)
        return trtllm_fp4_block_scale_routed_moe(
            topk_ids=(ids, weights),
            routing_bias=None,
            hidden_states=xq,
            hidden_states_scale=x_scale.view(torch.float8_e4m3fn),
            gemm1_weights=self.w13,
            gemm1_weights_scale=self.w13_scale.view(torch.float8_e4m3fn),
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=self.w2,
            gemm2_weights_scale=self.w2_scale.view(torch.float8_e4m3fn),
            gemm2_bias=None,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            n_group=None,
            topk_group=None,
            intermediate_size=K,
            local_expert_offset=0,
            local_num_experts=LOCAL_EXPERTS,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize,
            do_finalize=False,
            enable_pdl=True,
            activation_type=activation_to_flashinfer_int(MoEActivation.RELU2_NO_MUL),
            tune_max_num_tokens=288,
        )

    def reference(self, x, weights, ids) -> torch.Tensor:
        routed = convert_flashinfer_moe_output(
            self.trtllm(x, weights, ids),
            do_finalize=False,
            num_tokens=x.shape[0],
            top_k=TOP_K,
        )
        out = torch.empty_like(x)
        fused_post_expert_finalize(
            routed.gemm2_permuted,
            self.norm_scale,
            routed.expert_weights,
            EPS,
            0.0,
            False,
            out,
            topk_ids=ids,
            expert_map=self.expert_map,
            permuted_idx=routed.expanded_idx_to_permuted_idx,
            round_routes=True,
        )
        return out

    def sparse(self, x, weights, ids) -> torch.Tensor:
        out = torch.empty_like(x)
        with self.sparse_down.armed(out):
            self.trtllm(x, weights, ids)
        return out


def inputs(num_tokens: int, gen: torch.Generator):
    x = torch.randn(num_tokens, H, device="cuda", generator=gen).bfloat16()
    scores = torch.rand(num_tokens, NUM_EXPERTS, device="cuda", generator=gen)
    weights, ids = scores.topk(TOP_K, -1)
    # The last token has no local route: its output row must be zero.
    if num_tokens > 1:
        ids[-1] = torch.arange(LOCAL_EXPERTS, NUM_EXPERTS, device="cuda")
    weights = weights / weights.sum(-1, keepdim=True)
    return x, weights.float().contiguous(), ids.int().contiguous()


def rel(x: torch.Tensor, y: torch.Tensor) -> float:
    return ((x.float() - y.float()).norm() / y.float().norm()).item()


@pytest.mark.parametrize("num_tokens", [1, 4, 32, 64])
@torch.inference_mode()
def test_sparse_down_matches_trtllm(num_tokens: int):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens)
    layer = Layer(gen)
    x, w, ids = inputs(num_tokens, gen)
    out = layer.sparse(x, w, ids)
    # TRT-LLM rounds each route's GEMM2 row to BF16 before the finalize.
    assert rel(out, layer.reference(x, w, ids)) <= 5e-3
    if num_tokens > 1:
        assert out[-1].abs().max().item() == 0

    xs, ws, ids_s = x.clone(), w.clone(), ids.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = layer.sparse(xs, ws, ids_s)
    x2, w2, ids2 = inputs(num_tokens, gen)
    xs.copy_(x2), ws.copy_(w2), ids_s.copy_(ids2)
    graph.replay()
    # Above one token, split K ranges add FP32 partials atomically, so runs can
    # differ by one BF16 rounding.
    assert rel(out_graph, layer.sparse(x2, w2, ids2)) <= 1e-3


@pytest.mark.parametrize("spread, exact", [(14, True), (15, False)])
@torch.inference_mode()
def test_w2_to_e4m3_exact_within_14_binades(spread: int, exact: bool):
    gen = torch.Generator(device="cuda").manual_seed(spread)
    w, s = mxfp4(1, H, K, gen)
    s.fill_(120)
    s[..., 0] += spread
    w8, _, inexact = w2_to_e4m3(w, s)
    assert (inexact == 0) == exact
    if exact:
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        table = torch.cat((table, -table))
        codes = torch.stack((w[0] & 15, w[0] >> 4), -1).flatten(-2).long()
        ref = table[codes] * torch.exp2(s[0].float() - 127).repeat_interleave(32, 1)
        col = s[0].float().amax(1, keepdim=True) - 6
        got = w8[0].view(torch.float8_e4m3fn).float().t() * torch.exp2(col - 127)
        assert torch.equal(got, ref)
