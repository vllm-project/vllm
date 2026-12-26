# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's top-1 router tail is batch-invariant: a token's routing and
router_hidden do not depend on how many rows are launched with it.

- Triton tail: its row-count launch shape (two tiles per program,
  L2-prefetch programs for the router's and MegaMoE's weights) against one
  16-row tile per program, bit-identical.
- CuTeDSL tail (SM100): any row slice of a batch, at each of its tile
  sizes (`block_m` 8 / 16 / 32) and tile alignments, bit-identical to the
  same rows inside a larger launch. It rounds differently from the Triton
  tail, so against it only the experts and router_hidden match exactly
  and the weights to ~0.1%; `_zaya_router_top1` therefore never mixes the
  two in one layer."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")

R, CLASSES = 256, 17


def _one_tile_per_program(args, num_tokens, use_eda):
    import triton

    from vllm.models.zaya.nvidia.common import _LAUNCH_PDL, _PDL
    from vllm.models.zaya.nvidia.router import _router_tail_kernel
    from vllm.models.zaya.nvidia.routing import _new_routing

    hidden, states, scale, norm, fc1_w, fc1_b, fc2_w, fc2_b, out_w, bias, eps = args
    routing = _new_routing(hidden, 1)
    router_hidden = torch.empty_like(hidden)
    tiles = triton.cdiv(num_tokens, 16)
    _router_tail_kernel[(tiles,)](
        hidden,
        states if use_eda else hidden,
        scale if use_eda else hidden,
        norm,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        out_w,
        bias,
        routing,
        router_hidden,
        num_tokens,
        eps,
        tiles,
        R=R,
        CLASSES=CLASSES,
        CLASSES_PAD=32,
        USE_EDA=use_eda,
        BLOCK_M=16,
        USE_PDL=_PDL,
        num_warps=16,
        **_LAUNCH_PDL,
    )
    return routing, router_hidden


# 24-1536: prefetch programs; 2400 and 3072: two tiles per program on a
# 148-SM card; 5000: more than two waves, one tile per program
def _router_args(num_tokens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape, std=1.0, dtype=torch.bfloat16):
        x = torch.randn(shape, generator=g, device="cuda") * std
        return x.to(dtype)

    return (
        rand(num_tokens, R),
        rand(num_tokens, R),
        rand(R),
        1.0 + rand(R, std=0.1),
        rand(R, R, std=R**-0.5),
        rand(R, std=0.1),
        rand(R, R, std=R**-0.5),
        rand(R, std=0.1),
        rand(CLASSES, R, std=R**-0.5),
        rand(CLASSES, std=0.01, dtype=torch.float32),
        1e-5,
    )


@pytest.mark.parametrize("num_tokens", [24, 384, 1536, 2400, 3072, 5000])
@pytest.mark.parametrize("use_eda", [False, True])
@pytest.mark.parametrize("megamoe_prefetch", [False, True])
@torch.inference_mode()
def test_router_tail_launch_shape_bitwise(num_tokens, use_eda, megamoe_prefetch):
    from vllm.models.zaya.nvidia.router import _router_top1

    args = _router_args(num_tokens, num_tokens)
    hidden, states, scale, norm, fc1_w, fc1_b, fc2_w, fc2_b, out_w, bias, eps = args
    # ZAYA1-8B's MegaMoE L1 weights of five experts: MXFP8 [4096, 2048] and
    # one UE8M0 scale byte per 32 weights
    prefetch = (
        torch.empty(5, 4096, 2048, dtype=torch.uint8, device="cuda"),
        torch.empty(5, 4096, 64, dtype=torch.uint8, device="cuda"),
    )
    # The Triton tail (the CuTeDSL tail is tested below)
    routing, router_hidden = _router_top1(
        hidden,
        states if use_eda else None,
        scale if use_eda else None,
        norm,
        fc1_w,
        fc1_b,
        fc2_w,
        fc2_b,
        out_w,
        bias,
        eps,
        prefetch=prefetch if megamoe_prefetch else None,
        cutedsl=False,
    )
    ref_routing, ref_hidden = _one_tile_per_program(args, num_tokens, use_eda)
    torch.accelerator.synchronize()
    assert torch.equal(routing.view(torch.int32), ref_routing.view(torch.int32))
    assert torch.equal(router_hidden, ref_hidden)


def _cutedsl_or_skip():
    from vllm.models.zaya.nvidia import router

    if not router._HAS_CUTEDSL_ROUTER:
        pytest.skip("CuTeDSL router tail is SM100 only")
    from vllm.models.zaya.nvidia.cutedsl_router import cutedsl_router_top1

    return cutedsl_router_top1


def _cutedsl(fn, args, use_eda, rows=slice(None)):
    hidden, states, scale, *rest = args
    return fn(
        hidden[rows].contiguous(),
        states[rows].contiguous() if use_eda else None,
        scale if use_eda else None,
        *rest,
    )


# Slices of a 5000-row launch (block_m 32): every tile size (8 up to 1024
# rows, 16 up to 2048, 32 above), tile-aligned or not, down to one row
@pytest.mark.parametrize(
    "start, rows",
    [
        (0, 1),
        (13, 1),
        (0, 8),
        (5, 9),
        (0, 24),
        (21, 384),
        (0, 1024),
        (3, 1025),
        (0, 2048),
        (7, 2049),
        (0, 3072),
        (1, 4999),
    ],
)
@pytest.mark.parametrize("use_eda", [False, True])
@torch.inference_mode()
def test_cutedsl_router_tail_batch_invariant(start, rows, use_eda):
    fn = _cutedsl_or_skip()
    args = _router_args(5000, 5000)
    full_routing, full_hidden = _cutedsl(fn, args, use_eda)
    routing, router_hidden = _cutedsl(fn, args, use_eda, slice(start, start + rows))
    torch.accelerator.synchronize()
    want = full_routing[start : start + rows]
    assert torch.equal(routing.view(torch.int32), want.view(torch.int32))
    assert torch.equal(router_hidden, full_hidden[start : start + rows])


@pytest.mark.parametrize("num_tokens", [1, 24, 1536, 5000])
@pytest.mark.parametrize("use_eda", [False, True])
@torch.inference_mode()
def test_cutedsl_router_tail_matches_triton(monkeypatch, num_tokens, use_eda):
    from vllm.models.zaya.nvidia.router import _zaya_router_top1

    fn = _cutedsl_or_skip()
    args = _router_args(num_tokens, num_tokens)
    routing, router_hidden = _cutedsl(fn, args, use_eda)
    monkeypatch.setenv("ZAYA_CUTEDSL_ROUTER", "0")
    hidden, states, scale, *rest = args
    ref_routing, ref_hidden = _zaya_router_top1(
        hidden, states if use_eda else None, scale if use_eda else None, *rest
    )
    torch.accelerator.synchronize()
    assert torch.equal(router_hidden, ref_hidden)
    # routing [T, 2] = (weight, expert)
    ids, ref_ids = routing[:, 1].view(torch.int32), ref_routing[:, 1].view(torch.int32)
    assert torch.equal(ids, ref_ids)
    # The CuTeDSL GELU (Abramowitz-Stegun erf) and approximate exp / rsqrt
    # move some activations across a BF16 rounding boundary between router
    # layers: on B200 about 2% of the weights differ, by up to ~0.12%.
    torch.testing.assert_close(routing[:, 0], ref_routing[:, 0], rtol=5e-3, atol=0)
