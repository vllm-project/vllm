# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark ROCm decode MoE kernels."""

from types import SimpleNamespace
from typing import TypeVar

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    determine_expert_map,
)
from vllm.models.muse_spark.amd import ulysses_sp as usp
from vllm.models.muse_spark.amd.expert_replicas import (
    ExpertTensors,
    LayerExpertReplicas,
    layer_replicas,
)
from vllm.models.muse_spark.amd.muse_moe_runner import (
    MuseSparkAiterFp8Experts,
    MuseSparkAiterMxfp4Experts,
    MuseSparkQuarkFp8MoEQuantConfig,
    MuseSparkQuarkOCPMXMoEQuantConfig,
)
from vllm.models.muse_spark.amd.ops import decode_moe as dmoe
from vllm.models.muse_spark.amd.ops.compact_moe import MAX_TOKENS as COMPACT_MAX_TOKENS
from vllm.platforms import current_platform

from .moe.test_muse_spark_rocm_bf16_moe import (
    _moe_config,
    _mxfp4_weights,
    _parallel_config,
    _quant_config,
    _rms_norm,
    _route_launcher,
)

T = TypeVar("T")

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 4096
ROUTE_SCALE = 2.5
DIVISION_EPS = 1e-15
NORM_EPS = 1e-5


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires a ROCm GPU")
@pytest.mark.parametrize("num_tokens", [1, 7, 16, 48, 128, 513, 2047])
@pytest.mark.parametrize("routing", ["random", "ties"])
@pytest.mark.parametrize("split_k_partials", [True, False])
@torch.inference_mode()
def test_decode_moe_prep_matches_the_unfused_kernels(
    num_tokens: int, routing: str, split_k_partials: bool
) -> None:
    """One prep launch, from the router's split-K partials or its logits, picks
    the experts of the router split reduce + routing kernel of the per-route
    path, with its weights, and the rows of its pre-expert norm kernel."""
    from vllm.models.muse_spark.amd.ops.fused_norm_expand import fused_rmsnorm_expand
    from vllm.models.muse_spark.amd.ops.router_bf16x3 import (
        router_bf16x3_gemm,
        split_fp32_to_bf16x3,
    )
    from vllm.models.muse_spark.common.ops.fused_routing import (
        fused_muse_spark_routing,
    )

    torch.manual_seed(num_tokens)
    device = torch.device("cuda")
    router_weight = torch.randn(NUM_EXPERTS, 8192, device=device) * 0.02
    planes = split_fp32_to_bf16x3(router_weight)
    x = torch.randn(num_tokens, 8192, device=device, dtype=torch.bfloat16)
    pooled = torch.randn(num_tokens, HIDDEN, device=device, dtype=torch.bfloat16)
    norm_weight = torch.randn(HIDDEN, device=device, dtype=torch.bfloat16) * 0.1
    bias = torch.randn(NUM_EXPERTS, device=device) * 0.01
    if routing == "ties":
        x.zero_()
        bias = torch.randint(0, 4, (NUM_EXPERTS,), device=device).float() * 0.01

    weights, ids, normed = dmoe.decode_moe_prep(
        router_bf16x3_gemm(x, planes, reduce_splits=not split_k_partials),
        bias,
        TOP_K,
        ROUTE_SCALE,
        None,
        DIVISION_EPS,
        pooled,
        norm_weight,
        NORM_EPS,
        1.0,
        False,
    )
    ref_weights, ref_ids = fused_muse_spark_routing(
        router_bf16x3_gemm(x, planes),
        bias,
        TOP_K,
        ROUTE_SCALE,
        router_output_multiplier=None,
        router_score_normalization="sigmoid",
        router_score_division_eps=DIVISION_EPS,
    )
    ref_normed = fused_rmsnorm_expand(pooled, norm_weight, NORM_EPS, 1.0, False, TOP_K)
    assert torch.equal(ids, ref_ids)
    torch.testing.assert_close(weights, ref_weights)
    torch.testing.assert_close(normed, ref_normed)


ROCM_GFX950_AITER = False
if current_platform.is_rocm():
    from vllm._aiter_ops import is_aiter_found_and_supported
    from vllm.platforms.rocm import on_gfx950

    ROCM_GFX950_AITER = on_gfx950() and is_aiter_found_and_supported()


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("local_experts", [32, 64])
@pytest.mark.parametrize("first, last", [(129, 8192), (1024, 16384), (5000, 12000)])
def test_stage_kernel_token_counts_cover_every_call_size(
    local_experts: int, first: int, last: int
) -> None:
    """Every call of `first..last` tokens launches the expert stages of one of the
    warmup token counts, and each count launches a different set."""
    from vllm.models.muse_spark.amd import decode_moe

    def stages(num_tokens: int) -> str | None:
        kernels = decode_moe._stage_kernels(
            num_tokens, TOP_K, local_experts, HIDDEN, HIDDEN
        )
        return None if kernels is None else repr(kernels)

    counts = decode_moe.stage_kernel_token_counts(
        first, last, TOP_K, local_experts, HIDDEN, HIDDEN
    )
    assert counts and all(first <= n <= last for n in counts)
    warmed = [stages(n) for n in counts]
    assert None not in warmed and len(set(warmed)) == len(counts)
    for num_tokens in range(first, last + 1):
        assert stages(num_tokens) in (None, *warmed), num_tokens


def _assert_close_to_per_route(actual: torch.Tensor, per_route: torch.Tensor) -> None:
    """Allow for rounding discrepancies"""
    error = (actual.float() - per_route.float()).norm()
    assert error <= 5e-2 * per_route.float().norm()


def _per_route_and_native(
    pooled: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_experts: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """EP rank 1 with `local_experts` local experts at Muse Spark shapes: the
    per-route AITER experts on the repeated pre-expert-normed rows with the
    per-route finalize, and the decode MoE's experts on the T normed rows with its
    finalize. Returns `(per_route, native)` `[T, H]` outputs."""
    from vllm.models.muse_spark.amd import decode_moe
    from vllm.models.muse_spark.amd.ops.fused_norm_expand import fused_rmsnorm_expand
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

    num_tokens, hidden_size = pooled.shape
    top_k = topk_ids.shape[1]
    device, dtype = pooled.device, pooled.dtype
    ep_size = NUM_EXPERTS // local_experts
    kernels = decode_moe._stage_kernels(
        num_tokens, top_k, local_experts, hidden_size, hidden_size
    )
    if kernels is None:
        pytest.skip("the installed AITER has no FlyDSL stages for this shape")
    local, expert_map, expert_mask = determine_expert_map(
        ep_size=ep_size,
        ep_rank=1,
        global_num_experts=NUM_EXPERTS,
        return_expert_mask=True,
    )
    assert expert_map is not None and expert_mask is not None
    expert_map, expert_mask = expert_map.to(device), expert_mask.to(device)
    w13, w2, quant_config = _mxfp4_weights(
        torch.randn(local, 2 * hidden_size, hidden_size, dtype=dtype, device=device)
        / hidden_size**0.5,
        torch.randn(local, hidden_size, hidden_size, dtype=dtype, device=device)
        / hidden_size**0.5,
    )
    post_norm = MuseSparkRMSNormWithInputScale(
        hidden_size=hidden_size,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
        residual_id=None,
        output_norm_gain_center_type="zero",
    ).to(device)
    post_norm.weight.copy_(torch.randn(hidden_size, device=device) * 0.1)
    quant_config.post_expert_norm_fn = post_norm.forward
    config = _moe_config(
        parallel_config=_parallel_config(ep_size=ep_size),
        num_experts=NUM_EXPERTS,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=hidden_size,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )
    experts = MuseSparkAiterMxfp4Experts(config, quant_config)
    norm_weight = torch.randn(hidden_size, dtype=dtype, device=device) * 0.1

    route_buffer, launch = _route_launcher(
        experts,
        fused_rmsnorm_expand(pooled, norm_weight, NORM_EPS, 1.0, False, top_k),
        w13,
        w2,
        topk_weights,
        topk_ids,
        intermediate_size=hidden_size,
        num_experts=NUM_EXPERTS,
        num_local_experts=local,
        expert_map=expert_mask,
    )
    launch()
    per_route = experts.finalize_weight_and_reduce_impl().apply(
        torch.empty_like(pooled), route_buffer, topk_weights, topk_ids, False
    )

    native = decode_moe.native_routes_moe(
        fused_rmsnorm_expand(pooled, norm_weight, NORM_EPS, 1.0, False, 1),
        topk_weights,
        topk_ids,
        w13,
        w2,
        quant_config,
        expert_mask,
        expert_map,
        kernels,
        post_norm,
    )
    return per_route, native


@pytest.mark.parametrize("quant", ["mxfp4", "fp8"])
def test_decode_moe_takes_only_the_mxfp4_experts(
    monkeypatch: pytest.MonkeyPatch, quant: str
) -> None:
    """The decode MoE runs the MXFP4 experts on native routes; the FP8 experts,
    whose stages it has no kernels for, keep the per-route path."""
    from vllm.models.muse_spark.amd import decode_moe

    stages = object()
    monkeypatch.setattr(decode_moe, "_stage_kernels", lambda *args: stages)
    config = _moe_config(
        parallel_config=_parallel_config(ep_size=4),
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN,
    )
    if quant == "mxfp4":
        experts = MuseSparkAiterMxfp4Experts(
            config, _quant_config(_rms_norm, MuseSparkQuarkOCPMXMoEQuantConfig)
        )
    else:
        experts = MuseSparkAiterFp8Experts(
            config, _quant_config(_rms_norm, MuseSparkQuarkFp8MoEQuantConfig)
        )
    routed = SimpleNamespace(
        quant_method=SimpleNamespace(moe_kernel=SimpleNamespace(fused_experts=experts)),
        w13_weight=torch.empty(NUM_EXPERTS // 4, 2 * HIDDEN, 0),
        moe_config=config,
    )
    moe = SimpleNamespace(experts=SimpleNamespace(routed_experts=routed), top_k=TOP_K)
    kernels = decode_moe.MuseSparkDecodeMoE().kernels(moe, 8)  # type: ignore[arg-type]
    assert kernels is (stages if quant == "mxfp4" else None)


@pytest.fixture
def rocm_aiter_moe(monkeypatch: pytest.MonkeyPatch):
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    rocm_aiter_ops.refresh_env_variables()
    yield
    monkeypatch.undo()
    rocm_aiter_ops.refresh_env_variables()


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("local_experts", [32, 64])
@pytest.mark.parametrize(
    "num_tokens", [1, 8, 48, 64, 128, 256, 512, 513, 1024, 2047, 2048]
)
@torch.inference_mode()
def test_native_routes_match_the_per_route_path(
    rocm_aiter_moe, local_experts: int, num_tokens: int
) -> None:
    """The decode MoE's experts and finalize give the per-route path's output at
    the EP4 and EP8 shapes, for every call size the decode MoE takes."""
    torch.manual_seed(num_tokens)
    device = torch.device("cuda")
    pooled = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    topk_ids = torch.topk(
        torch.randn(num_tokens, NUM_EXPERTS, device=device), TOP_K, dim=-1
    ).indices.to(torch.int32)
    topk_weights = torch.softmax(torch.randn(num_tokens, TOP_K, device=device), -1)
    per_route, native = _per_route_and_native(
        pooled, topk_ids, topk_weights, local_experts
    )
    assert torch.isfinite(native).all()
    _assert_close_to_per_route(native, per_route)


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("num_tokens", [2, 37, 64, 256, 512])
@torch.inference_mode()
def test_native_routes_with_repeated_experts_and_nan_rows(
    rocm_aiter_moe, num_tokens: int
) -> None:
    """Tokens selecting one expert in several slots and a NaN row, as CUDA-graph
    padding rows with non-finite router logits produce: every other token's
    output is the per-route path's."""
    torch.manual_seed(num_tokens)
    device = torch.device("cuda")
    pooled = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    pooled[-1] = float("nan")
    topk_ids = torch.topk(
        torch.randn(num_tokens, NUM_EXPERTS, device=device), TOP_K, dim=-1
    ).indices.to(torch.int32)
    topk_ids[0] = torch.arange(64, 64 + TOP_K)
    topk_ids[3::3] = topk_ids[3::3, :1]
    topk_ids[1::3, 5] = topk_ids[1::3, 2]
    topk_weights = torch.softmax(torch.randn(num_tokens, TOP_K, device=device), -1)
    per_route, native = _per_route_and_native(pooled, topk_ids, topk_weights)
    slots = torch.arange(TOP_K, device=device)
    repeats = (
        (topk_ids[:, None, :] == topk_ids[:, :, None])
        & (slots[None, :] != slots[:, None])
    ).any(dim=(1, 2))
    compared = ~repeats & pooled.isfinite().all(dim=1)
    assert compared[0]
    _assert_close_to_per_route(native[compared], per_route[compared])


# The compact experts and the FlyDSL stages share the quant rules and the output
# rounding; only fp32 accumulation order and SiLU ulps may differ, and a single
# requantized block that flips stays well below this.
COMPACT_REL_L2 = 1e-3


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("local_experts", [32, 64, 128])
@pytest.mark.parametrize("num_tokens", [1, 8, 24, 64, 65, 192, COMPACT_MAX_TOKENS])
@torch.inference_mode()
def test_compact_experts_match_the_flydsl_stages(
    rocm_aiter_moe, monkeypatch: pytest.MonkeyPatch, local_experts: int, num_tokens: int
) -> None:
    """The compact experts give the FlyDSL stages' per-slot outputs on every
    local route."""
    from vllm.models.muse_spark.amd import decode_moe
    from vllm.models.muse_spark.amd.ops.compact_moe import supports_compact_moe

    torch.manual_seed(num_tokens)
    device = torch.device("cuda")
    local, expert_map, expert_mask = determine_expert_map(
        ep_size=NUM_EXPERTS // local_experts,
        ep_rank=1,
        global_num_experts=NUM_EXPERTS,
        return_expert_mask=True,
    )
    assert expert_map is not None and expert_mask is not None
    expert_map, expert_mask = expert_map.to(device), expert_mask.to(device)
    w13, w2, quant_config = _mxfp4_weights(
        torch.randn(local, 2 * HIDDEN, HIDDEN, dtype=torch.bfloat16, device=device)
        / HIDDEN**0.5,
        torch.randn(local, HIDDEN, HIDDEN, dtype=torch.bfloat16, device=device)
        / HIDDEN**0.5,
    )
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    topk_ids = torch.topk(
        torch.randn(num_tokens, NUM_EXPERTS, device=device), TOP_K, dim=-1
    ).indices.to(torch.int32)
    w1_scale, w2_scale = quant_config.w1_scale, quant_config.w2_scale
    assert supports_compact_moe(x, topk_ids, w13, w2, w1_scale, w2_scale)
    kernels = decode_moe._stage_kernels(num_tokens, TOP_K, local, HIDDEN, HIDDEN)
    assert kernels is not None

    def experts() -> torch.Tensor:
        return decode_moe._native_routes_experts(
            x,
            topk_ids,
            w13,
            w2,
            w1_scale,
            w2_scale,
            expert_mask,
            expert_map,
            kernels,
        )

    routes = expert_map[topk_ids.long()] >= 0

    def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
        a, b = a[routes].float(), b[routes].float()
        assert torch.isfinite(a).all()
        return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()

    compact = experts()
    monkeypatch.setattr(decode_moe, "supports_compact_moe", lambda *args: False)
    flydsl = experts()
    assert rel_l2(compact, flydsl) < COMPACT_REL_L2


# Expert-parallel layouts of the expert replicas: (ranks, copies per rank).
REPLICA_LAYOUTS = [(4, 4), (4, 8), (8, 8)]
# Decode also takes the "ring1" placement (every rank copies the next rank's
# experts).
DECODE_REPLICA_LAYOUTS = REPLICA_LAYOUTS + [(2, "ring1"), (4, "ring1"), (8, "ring1")]


def _expert_load(ranks: int) -> np.ndarray:
    return np.random.default_rng(ranks).pareto(1.0, NUM_EXPERTS) + 0.01


def _skewed_routes(
    num_tokens: int, load: np.ndarray, skewed: bool, device, strength: float = 3.0
) -> torch.Tensor:
    logits = torch.randn(num_tokens, NUM_EXPERTS, device=device)
    if skewed:
        logits += strength * torch.from_numpy(np.log(load)).float().to(device)
    return torch.topk(logits, TOP_K, dim=-1).indices.to(torch.int32)


def _random_mxfp4_experts(device: torch.device) -> tuple[torch.Tensor, ...]:
    """Shuffled-layout MXFP4 weights and E8M0 scales of every expert at Muse
    Spark's expert shapes (random codes, scales 2^-6..2^-3 so that outputs stay
    well inside bf16), as bytes."""
    gen = torch.Generator(device=device).manual_seed(0)

    def rand(shape, lo=0, hi=256):
        return torch.randint(
            lo, hi, shape, dtype=torch.uint8, device=device, generator=gen
        )

    inter = HIDDEN
    return (
        rand((NUM_EXPERTS, 2 * inter, HIDDEN // 2)),
        rand((NUM_EXPERTS, HIDDEN, inter // 2)),
        rand((NUM_EXPERTS, 2 * inter, HIDDEN // 32), 121, 125),
        rand((NUM_EXPERTS, HIDDEN, inter // 32), 121, 125),
    )


_EXPERT_DTYPES = (
    torch.float4_e2m1fn_x2,
    torch.float4_e2m1fn_x2,
    torch.float8_e8m0fnu,
    torch.float8_e8m0fnu,
)


# The "ring1" search only takes a busiest-rank cost within `RING1_CANDIDATES`
# cost units of the mean, so its moves show on mildly skewed routing; heavily
# skewed steps stay on the owners.
RING1_SKEW = 0.5


def _ring1_routes(num_tokens: int, ranks: int, device) -> torch.Tensor:
    """Routes on distinct experts where rank 1 selects one expert more than an
    even share and rank 0 one fewer, so that handing one expert down the ring
    balances the step (needs `num_tokens * TOP_K + ranks <= NUM_EXPERTS`)."""
    n = num_tokens * TOP_K
    local = NUM_EXPERTS // ranks
    counts = [n // ranks] * ranks
    counts[0] -= 1
    counts[1] += 1
    ids = torch.cat([r * local + torch.arange(c) for r, c in enumerate(counts)])
    g = torch.Generator().manual_seed(num_tokens + ranks)
    ids = ids[torch.randperm(n, generator=g)]
    return ids.view(num_tokens, TOP_K).to(torch.int32).to(device)


def _plan(load: np.ndarray, ranks: int, replicas: int | str):
    """`(plan, copies per rank, ring1)` of a layout."""
    from vllm.models.muse_spark.amd import expert_replicas as er

    if replicas == "ring1":
        return er.plan_ring1(NUM_EXPERTS, ranks), NUM_EXPERTS // ranks, True
    assert isinstance(replicas, int)
    return er.plan_layer(load, ranks, replicas), replicas, False


def _rank_replicas(
    experts, plan, rank: int, ranks: int, replicas: int, ring1: bool = False
) -> tuple[LayerExpertReplicas, ExpertTensors]:
    """One rank's `[local + R]` storages (own experts, then its copies in slot
    order; unused slots hold expert 0), its replica state and its own experts'
    views, as attached at load time."""
    local = NUM_EXPERTS // ranks
    copies = [e for _, e in sorted((s, e) for e, c, s in plan if c == rank)]
    rows = list(range(rank * local, (rank + 1) * local))
    rows += copies + [0] * (replicas - len(copies))
    idx = torch.tensor(rows, device=experts[0].device)
    w13, w2, s13, s2 = (
        t[idx].contiguous().view(dtype) for t, dtype in zip(experts, _EXPERT_DTYPES)
    )
    storages = (w13, w2, s13, s2)
    own = (w13[:local], w2[:local], s13[:local], s2[:local])
    for t in (w13, w2, *own[:2]):
        t.is_shuffled = True
    layer = layer_replicas(plan, rank, ranks, NUM_EXPERTS, replicas, storages, ring1)
    return layer, own


def _owner_index(rank: int, ranks: int, device) -> torch.Tensor:
    local = NUM_EXPERTS // ranks
    index = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=device)
    index[rank * local : (rank + 1) * local] = torch.arange(local, device=device)
    return index


def _holders(step_indices: list[np.ndarray], plan, local: int) -> np.ndarray:
    """The rank computing each expert's routes in one step, from the ranks'
    `[E]` step indices after the call. Asserts that each expert is computed by
    exactly one rank: its owner in its own slot, or a planned copy rank in the
    planned replica slot."""
    copies = {(e, c): local + s for e, c, s in plan}
    held = np.stack(step_indices) >= 0
    assert (held.sum(0) == 1).all(), "an expert has no holder or several"
    holders = held.argmax(0)
    for e, r in enumerate(holders):
        idx = step_indices[r][e]
        if r == e // local:
            assert idx == e - r * local, (e, r, idx)
        else:
            assert copies.get((e, int(r))) == idx, (e, r, idx)
    return holders


def _busiest_rank_cost(counts, holders, ranks: int, block_m: int) -> int:
    """The largest per-rank cost of a step, counted as expert weight reads by
    blocks of routes."""
    from vllm.models.muse_spark.amd.ops import compact_moe as cm

    blocks = (counts + block_m - 1) // block_m
    cost = np.where(
        counts > 0,
        cm.REPLICA_COST_UNIT + cm.REPLICA_COST_EXTRA_BLOCK * (blocks - 1),
        0,
    )
    return int(np.bincount(holders, weights=cost, minlength=ranks).max())


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("ranks,replicas", DECODE_REPLICA_LAYOUTS)
@pytest.mark.parametrize("num_tokens", [8, 64, COMPACT_MAX_TOKENS])
@pytest.mark.parametrize("routing", ["random", "skewed"])
@torch.inference_mode()
def test_compact_experts_with_replicas_compute_every_route_once(
    ranks: int, replicas: int | str, num_tokens: int, routing: str
) -> None:
    """Over two steps on the same step indices: every expert's routes are
    computed by exactly one rank (its owner, or a planned copy in the planned
    slot) with the owner's output rows, the busiest rank's cost is no higher
    than with owners only, and skewed routing moves some experts to copies."""
    from vllm.models.muse_spark.amd.ops import compact_moe as cm

    torch.manual_seed(num_tokens + ranks)
    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    experts = _random_mxfp4_experts(device)
    load = _expert_load(ranks)
    plan, replicas, ring1 = _plan(load, ranks, replicas)
    owner = np.arange(NUM_EXPERTS) // local
    rank_state = [
        _rank_replicas(experts, plan, r, ranks, replicas, ring1) for r in range(ranks)
    ]
    for step in range(2):
        topk_ids = _skewed_routes(
            num_tokens,
            load,
            routing == "skewed" and step == 0,
            device,
            RING1_SKEW if ring1 else 3.0,
        )
        x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
        counts = np.bincount(topk_ids.cpu().numpy().ravel(), minlength=NUM_EXPERTS)
        owners_out = [
            cm.compact_moe_experts(x, topk_ids, _owner_index(r, ranks, device), *own)
            for r, (_, own) in enumerate(rank_state)
        ]
        computed = torch.zeros(num_tokens, TOP_K, dtype=torch.int32, device=device)
        for layer, _ in rank_state:
            out = cm.compact_moe_experts(
                x, topk_ids, layer.step_index, *layer.storages, replicas=layer.table
            )
            mine = layer.step_index[topk_ids.long()] >= 0
            computed += mine.int()
            for o in range(ranks):
                sel = mine & (topk_ids // local == o)
                if sel.any():
                    torch.testing.assert_close(out[sel], owners_out[o][sel])
        assert bool((computed == 1).all())
        holders = _holders(
            [layer.step_index.cpu().numpy() for layer, _ in rank_state], plan, local
        )
        block_m = cm.tile_config(num_tokens).block_m
        assert _busiest_rank_cost(counts, holders, ranks, block_m) <= (
            _busiest_rank_cost(counts, owner, ranks, block_m)
        )
        if routing == "skewed" and step == 0 and num_tokens >= 64:
            assert (holders != owner)[counts > 0].any(), "no expert moved"


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("ranks,replicas", DECODE_REPLICA_LAYOUTS)
@pytest.mark.parametrize(
    "num_tokens,num_padding", [(8, 3), (64, 17), (192, 64), (24, 24)]
)
@torch.inference_mode()
def test_compact_experts_with_replicas_ignore_padding_rows(
    ranks: int, replicas: int | str, num_tokens: int, num_padding: int
) -> None:
    """Padding rows with arbitrary routes leave the replica assignment (every
    rank's step index) and the real rows' outputs unchanged, and are still
    computed: every route once, with its owner's output."""
    from vllm.models.muse_spark.amd.ops import compact_moe as cm

    torch.manual_seed(num_tokens + ranks)
    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    experts = _random_mxfp4_experts(device)
    load = _expert_load(ranks)
    plan, replicas, ring1 = _plan(load, ranks, replicas)
    real = num_tokens - num_padding
    topk_ids = _skewed_routes(
        num_tokens, load, True, device, RING1_SKEW if ring1 else 3.0
    )
    padding = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    padding[real:] = True
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    # Garbage routes: every padding row on rank 0's experts, then on the
    # hottest replicated experts.
    hot = torch.tensor([e for e, _, _ in plan[:TOP_K]], device=device)
    slots = torch.arange(TOP_K, device=device)
    garbage = [slots, hot[slots % len(hot)]]
    owners = [
        _rank_replicas(experts, plan, r, ranks, replicas, ring1) for r in range(ranks)
    ]
    results, indices = [], []
    for g in garbage:
        ids = topk_ids.clone()
        ids[real:] = g.to(torch.int32).expand(num_padding, TOP_K)
        owners_out = [
            cm.compact_moe_experts(x, ids, _owner_index(o, ranks, device), *own)
            for o, (_, own) in enumerate(owners)
        ]
        per_rank, step_indices = [], []
        computed = torch.zeros(num_tokens, TOP_K, dtype=torch.int32, device=device)
        for r in range(ranks):
            layer, _ = _rank_replicas(experts, plan, r, ranks, replicas, ring1)
            out = cm.compact_moe_experts(
                x,
                ids,
                layer.step_index,
                *layer.storages,
                replicas=layer.table,
                padding=padding,
            )
            step_indices.append(layer.step_index.cpu().numpy())
            mine = layer.step_index[ids.long()] >= 0
            computed += mine.int()
            for o in range(ranks):
                sel = mine & (ids // local == o)
                if sel.any():
                    torch.testing.assert_close(out[sel], owners_out[o][sel])
            per_rank.append(torch.where(mine[:real, ..., None], out[:real], 0).float())
        assert bool((computed == 1).all())
        _holders(step_indices, plan, local)
        results.append(torch.stack(per_rank))
        indices.append(np.stack(step_indices))
    np.testing.assert_array_equal(indices[0], indices[1])
    torch.testing.assert_close(results[0], results[1])


def test_ring1_lds_check_refuses_mixed_barrier_intervals() -> None:
    """The once-per-kernel ring1 LDS check accepts raw and Triton LDS accesses
    in separate barrier intervals and refuses them in one, or a shared size
    below the assignment's words."""
    from vllm.models.muse_spark.amd.ops import compact_moe as cm

    raw = "store i32 %v, ptr addrspace(3) inttoptr (i64 4 to ptr addrspace(3))\n"
    tri = (
        "%p = getelementptr i8, ptr addrspace(3) @global_smem, i32 8\n"
        "store i32 %w, ptr addrspace(3) %p\n"
    )
    barrier = "call void @llvm.amdgcn.s.barrier()\n"

    def kernel(body: str, shared: int = 4096) -> SimpleNamespace:
        return SimpleNamespace(
            metadata=SimpleNamespace(shared=shared),
            asm={"llir": "define void @k() {\n" + body + "}\n"},
        )

    assert cm.lds_window_kinds(kernel(tri + barrier + raw).asm["llir"]) == [
        {"triton"},
        {"raw"},
    ]
    cm._check_ring1_lds(kernel(tri + barrier + raw), 16)
    with pytest.raises(RuntimeError, match="mixes"):
        cm._check_ring1_lds(kernel(tri + raw), 16)
    with pytest.raises(RuntimeError, match="shared size"):
        cm._check_ring1_lds(kernel(raw, shared=32), 16)


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("ranks", [2, 4, 8])
# One call size per power-of-two route bucket of the routing kernel.
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 5, 9, 17, 33, 65, 129, 257])
@pytest.mark.parametrize("padded", [False, True])
@torch.inference_mode()
def test_ring1_assignment_lds_stays_apart_from_tritons(
    monkeypatch: pytest.MonkeyPatch, ranks: int, num_tokens: int, padded: bool
) -> None:
    """The "ring1" assignment keeps its rows in LDS words outside Triton's
    allocator: in the compiled routing kernel no barrier interval mixes them
    with Triton's own LDS accesses, and the kernel's shared size covers them."""
    from vllm.models.muse_spark.amd.ops import compact_moe as cm

    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    experts = _random_mxfp4_experts(device)
    plan, replicas, ring1 = _plan(_expert_load(ranks), ranks, "ring1")
    layer, _ = _rank_replicas(experts, plan, 0, ranks, replicas, ring1)
    compiled = []
    launcher = cm._route_quant_replica_kernel

    class _Compiled:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                compiled.append(launcher[grid](*args, **kwargs))

            return launch

    monkeypatch.setattr(cm, "_route_quant_replica_kernel", _Compiled())
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    topk_ids = _skewed_routes(num_tokens, _expert_load(ranks), True, device)
    padding = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    padding[num_tokens // 2 :] = True
    cm.compact_moe_experts(
        x,
        topk_ids,
        layer.step_index,
        *layer.storages,
        replicas=layer.table,
        padding=padding if padded else None,
    )
    (kernel,) = compiled
    words = NUM_EXPERTS + 2 * ranks + local + 5
    assert kernel.metadata.shared >= 4 * words
    kinds = cm.lds_window_kinds(kernel.asm["llir"])
    assert any("raw" in k for k in kinds)
    assert all(k == {"raw"} for k in kinds if "raw" in k), kinds


def _post_norm(device: torch.device):
    from vllm.models.muse_spark.common.layers import MuseSparkRMSNormWithInputScale

    norm = MuseSparkRMSNormWithInputScale(
        hidden_size=HIDDEN,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
        residual_id=None,
        output_norm_gain_center_type="zero",
    ).to(device)
    norm.weight.copy_(torch.randn(HIDDEN, device=device) * 0.1)
    return norm


# Replicas change which rank's partial sum carries a route, and each partial is
# rounded to bf16; one missing or repeated route is far above this.
REPLICA_SUM_REL_L2 = 1e-2


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("ranks,replicas", DECODE_REPLICA_LAYOUTS)
@pytest.mark.parametrize("num_tokens", [8, 64, COMPACT_MAX_TOKENS])
@torch.inference_mode()
def test_decode_moe_with_replicas_matches_the_owners(
    ranks: int, replicas: int | str, num_tokens: int
) -> None:
    """The ranks' finalized decode MoE outputs with replicas sum to the
    owners-only sum."""
    from vllm.models.muse_spark.amd import decode_moe

    torch.manual_seed(num_tokens)
    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    experts = _random_mxfp4_experts(device)
    load = _expert_load(ranks)
    plan, replicas, ring1 = _plan(load, ranks, replicas)
    post_norm = _post_norm(device)
    # The compact experts take every call here; the stage kernels are unused.
    kernels = decode_moe.StageKernels("", {}, 32)
    x = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    if ring1 and num_tokens * TOP_K + ranks <= NUM_EXPERTS:
        topk_ids = _ring1_routes(num_tokens, ranks, device)
    else:
        topk_ids = _skewed_routes(
            num_tokens, load, True, device, RING1_SKEW if ring1 else 3.0
        )
    topk_weights = torch.softmax(torch.randn(num_tokens, TOP_K, device=device), -1)
    owners = torch.zeros(num_tokens, HIDDEN, dtype=torch.float32, device=device)
    with_replicas = torch.zeros_like(owners)
    moved = 0
    for r in range(ranks):
        layer, (w13, w2, s13, s2) = _rank_replicas(
            experts, plan, r, ranks, replicas, ring1
        )
        quant_config = SimpleNamespace(w1_scale=s13, w2_scale=s2)
        mask = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32, device=device)
        mask[r * local : (r + 1) * local] = 1
        args = (x, topk_weights, topk_ids, w13, w2, quant_config, mask)
        index = _owner_index(r, ranks, device)
        # With replicas first: rows a rank leaves unwritten must not alias the
        # owners' output of the same call.
        with_replicas += decode_moe.native_routes_moe(
            *args, index, kernels, post_norm, layer
        )
        owners += decode_moe.native_routes_moe(*args, index, kernels, post_norm)
        # Not vacuous: the routing is skewed toward the replicated experts.
        moved += int((layer.step_index[topk_ids.long()] >= local).sum())
    assert moved > 0, "no route was computed on a copy"
    assert torch.isfinite(with_replicas).all()
    rel = (with_replicas - owners).norm() / owners.norm().clamp_min(1e-30)
    assert rel < REPLICA_SUM_REL_L2, f"relative L2 {rel:.2e}"


def _hot(x: T | None) -> T:
    """A prefill-split field, which only the hot placement builds."""
    assert x is not None
    return x


def _prefill_split_tokens() -> list[int]:
    from vllm.models.muse_spark.amd.expert_replicas import PREFILL_SPLIT_MIN_TOKENS

    return [PREFILL_SPLIT_MIN_TOKENS, 2 * PREFILL_SPLIT_MIN_TOKENS]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires a ROCm GPU")
@pytest.mark.parametrize("ranks,replicas", REPLICA_LAYOUTS)
@pytest.mark.parametrize("num_tokens", _prefill_split_tokens())
@pytest.mark.parametrize("routing", ["random", "skewed"])
@torch.inference_mode()
def test_prefill_replica_split_computes_every_route_once(
    ranks: int, replicas: int, num_tokens: int, routing: str
) -> None:
    """Every rank renumbers the step's routes identically; each route is held
    by exactly one rank (its owner, or a planned copy of its expert in the
    planned slot); the busiest rank's route count is no higher than with owners
    only; and skewed routing moves routes to copies and lowers it."""
    from vllm.models.muse_spark.amd import expert_replicas as er
    from vllm.models.muse_spark.amd.ops.prefill_replicas import split_routes

    torch.manual_seed(num_tokens + ranks)
    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    load = _expert_load(ranks)
    plan = er.plan_layer(load, ranks, replicas)
    storage = torch.empty((local + replicas, 1), dtype=torch.uint8, device=device)
    layers = [
        er.layer_replicas(plan, r, ranks, NUM_EXPERTS, replicas, (storage,) * 4)
        for r in range(ranks)
    ]
    topk_ids = _skewed_routes(num_tokens, load, routing == "skewed", device)
    split = [split_routes(_hot(layer.split), topk_ids) for layer in layers]
    for other in split[1:]:
        assert torch.equal(other, split[0])
    phys = split[0].long()
    held = torch.stack([_hot(layer.mask)[phys] for layer in layers])
    assert bool((held.sum(0) == 1).all()), "a route has no holder or several"
    # The logical expert of every physical id (-1: unused slot).
    logical = torch.full(
        (NUM_EXPERTS + ranks * replicas,), -1, dtype=torch.long, device=device
    )
    logical[:NUM_EXPERTS] = torch.arange(NUM_EXPERTS, device=device)
    for e, c, s in plan:
        logical[NUM_EXPERTS + c * replicas + s] = e
    assert torch.equal(logical[phys], topk_ids.long())
    holder = held.int().argmax(0).cpu().numpy().ravel()
    before = np.bincount(topk_ids.cpu().numpy().ravel() // local, minlength=ranks)
    after = np.bincount(holder, minlength=ranks)
    assert after.max() <= before.max()
    if routing == "skewed":
        assert bool((phys >= NUM_EXPERTS).any()), "no route went to a copy"
        assert after.max() < before.max()


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize("ranks,replicas", REPLICA_LAYOUTS)
@pytest.mark.parametrize("stages", ["native", "declined"])
@torch.inference_mode()
def test_prefill_replica_split_matches_the_owners(
    rocm_aiter_moe, monkeypatch, ranks: int, replicas: int, stages: str
) -> None:
    """Pre-quantized prefill rows through the experts and their finalize: the
    ranks' outputs with the routes split as the layer decides
    (`prequant_split_replicas`) sum to the owners-only sum, also when the
    native-routes stages decline the call and the experts fall back to the
    owners."""
    from aiter.ops.quant import per_1x32_f4_quant_hip

    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
        Mxfp4MoeBackend,
        make_mxfp4_moe_quant_config,
    )
    from vllm.models.muse_spark.amd import decode_moe
    from vllm.models.muse_spark.amd import expert_replicas as er
    from vllm.models.muse_spark.amd.ops.prefill_replicas import split_routes

    num_tokens = _prefill_split_tokens()[0]
    torch.manual_seed(num_tokens + ranks)
    device = torch.device("cuda")
    local = NUM_EXPERTS // ranks
    if decode_moe._stage_kernels(num_tokens, TOP_K, local, HIDDEN, HIDDEN) is None:
        pytest.skip("AITER lacks the native-routes stages for this shape")
    if stages == "declined":
        monkeypatch.setattr(decode_moe, "_stage_kernels", lambda *args: None)
    experts = _random_mxfp4_experts(device)
    load = _expert_load(ranks)
    plan = er.plan_layer(load, ranks, replicas)
    topk_ids = _skewed_routes(num_tokens, load, True, device)
    topk_weights = torch.softmax(torch.randn(num_tokens, TOP_K, device=device), -1)
    rows = torch.randn(num_tokens, HIDDEN, dtype=torch.bfloat16, device=device)
    a1, a1_scale = per_1x32_f4_quant_hip(rows, shuffle=False)
    config = _moe_config(
        parallel_config=_parallel_config(ep_size=ranks),
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        hidden_size=HIDDEN,
        intermediate_size=HIDDEN,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )

    def rank_output(own, mask, index, ids, layer) -> torch.Tensor:
        w13, w2, s13, s2 = own
        base_config = make_mxfp4_moe_quant_config(
            mxfp4_backend=Mxfp4MoeBackend.AITER_MXFP4_MXFP4, w1_scale=s13, w2_scale=s2
        )
        assert base_config is not None
        quant_config = MuseSparkQuarkOCPMXMoEQuantConfig(
            **vars(base_config), post_expert_norm_fn=_rms_norm
        )
        moe_experts = MuseSparkAiterMxfp4Experts(config, quant_config)
        route_buffer, launch = _route_launcher(
            moe_experts,
            rows,
            w13,
            w2,
            topk_weights,
            ids,
            intermediate_size=HIDDEN,
            num_experts=NUM_EXPERTS,
            num_local_experts=local,
            expert_map=mask,
        )
        usp.attach_prequant(rows, a1, a1_scale, local_index=index, replicas=layer)
        launch()
        assert usp.take_prequant(rows) is None, "the experts did not take the rows"
        out = torch.empty_like(rows)
        return (
            moe_experts.finalize_weight_and_reduce_impl()
            .apply(out, route_buffer, topk_weights, ids, False)
            .float()
        )

    owners = torch.zeros(num_tokens, HIDDEN, dtype=torch.float32, device=device)
    with_split = torch.zeros_like(owners)
    moved = 0
    for r in range(ranks):
        layer, own = _rank_replicas(experts, plan, r, ranks, replicas)
        mask = torch.zeros(NUM_EXPERTS + 1, dtype=torch.int32, device=device)
        mask[r * local : (r + 1) * local] = 1
        index = _owner_index(r, ranks, device)
        owners += rank_output(own, mask, index, topk_ids, None)
        split = decode_moe.prequant_split_replicas(
            layer, num_tokens, TOP_K, own[0], HIDDEN, mask
        )
        ids = topk_ids if split is None else split_routes(_hot(split.split), topk_ids)
        with_split += rank_output(own, mask, index, ids, split)
        if split is not None:
            moved += int((_hot(split.local_index)[ids.long()] >= local).sum())
    # Not vacuous: the routing is skewed toward the replicated experts.
    assert (moved > 0) == (stages == "native")
    assert torch.isfinite(with_split).all()
    rel = (with_split - owners).norm() / owners.norm().clamp_min(1e-30)
    assert rel < REPLICA_SUM_REL_L2, f"relative L2 {rel:.2e}"


def _replica_vllm_config(num_replicas: int, profile: str | None, **overrides):
    from vllm.config import ExpertReplicaConfig

    parallel = {
        "tensor_parallel_size": 4,
        "data_parallel_size": 1,
        "use_ubatching": False,
        **overrides,
    }
    monokernel = parallel.pop("monokernel", False)
    parallel["expert_replica_config"] = ExpertReplicaConfig(
        num_replicas=num_replicas, load_profile=profile
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(**parallel),
        kernel_config=SimpleNamespace(monokernel=monokernel),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=6, num_local_experts=32)
        ),
    )


def _write_routed_experts_responses(path, routed: list[np.ndarray]) -> None:
    import io
    import json

    import pybase64 as base64

    with open(path, "w") as f:
        for ids in routed:
            buf = io.BytesIO()
            np.save(buf, ids)
            encoded = base64.b64encode(buf.getvalue()).decode()
            f.write(json.dumps({"choices": [{"routed_experts": encoded}]}) + "\n")


def test_expert_replicas_from_a_routed_experts_profile(tmp_path) -> None:
    """A profile summed from returned routed experts loads through the config
    and plans copies of the hottest experts only, each on a non-owner rank, at
    most `num_replicas` per rank."""
    from tools.expert_load_profile import expert_load_profile, routed_experts_of
    from vllm.models.muse_spark.amd import expert_replicas as er

    rng = np.random.default_rng(0)
    hot = rng.pareto(1.0, 32) + 0.01
    routed = [
        np.stack(
            [
                np.stack([rng.choice(32, 4, replace=False, p=hot / hot.sum())])
                for _ in range(6)
            ],
            axis=1,
        ).repeat(n, axis=0)
        for n in (3, 5)
    ]
    responses = tmp_path / "responses.jsonl"
    _write_routed_experts_responses(responses, [r.astype(np.uint8) for r in routed])
    profile = expert_load_profile(routed_experts_of([str(responses)]), 32)
    want = np.zeros((6, 32))
    for ids in routed:
        for layer in range(6):
            np.add.at(want[layer], ids[:, layer].ravel(), 1)
    np.testing.assert_array_equal(profile, want)
    path = tmp_path / "profile.npy"
    np.save(path, profile)

    plan = er.ExpertReplicaPlan.from_vllm_config(_replica_vllm_config(2, str(path)))
    assert plan is not None and plan.replicas == 2
    assert plan.profile is not None
    np.testing.assert_array_equal(plan.profile, profile)
    for load in plan.profile:
        placed = er.plan_layer(load, 4, 2)
        assert placed
        assert all(load[e] > 0 for e, _, _ in placed)
        assert all(e // 8 != c for e, c, _ in placed)
        assert max(np.bincount([c for _, c, _ in placed])) <= 2
    assert er.ExpertReplicaPlan.from_vllm_config(_replica_vllm_config(0, None)) is None


@pytest.mark.parametrize("monokernel", [False, True])
def test_expert_replica_plan_ring1(monokernel: bool) -> None:
    """The "ring1" placement copies every expert of the next rank, needs no
    profile and is allowed beside the monokernel; its plan's entries are in
    expert order, each on its owner's lower ring neighbour at its own slot."""
    from vllm.config import ExpertReplicaConfig
    from vllm.models.muse_spark.amd import expert_replicas as er

    config = _replica_vllm_config(0, None, monokernel=monokernel)
    config.parallel_config.expert_replica_config = ExpertReplicaConfig(
        placement="ring1"
    )
    plan = er.ExpertReplicaPlan.from_vllm_config(config)
    assert plan is not None and plan.ring1 and plan.profile is None
    assert plan.replicas == 8
    # 4 experts a rank: fewer than one warp of ring1 candidates.
    config.parallel_config.tensor_parallel_size = 8
    config.model_config.hf_text_config.num_local_experts = 32
    with pytest.raises(ValueError, match="power-of-two count"):
        er.ExpertReplicaPlan.from_vllm_config(config)
    entries = er.plan_ring1(32, 4)
    assert [e for e, _, _ in entries] == list(range(32))
    for e, c, s in entries:
        assert c == (e // 8 - 1) % 4 and s == e % 8


@pytest.mark.parametrize(
    "num_replicas,profile,overrides,match",
    [
        (9, (6, 32), {}, "exceeds the 8 experts"),
        (2, (6, 32), {"tensor_parallel_size": 16}, "2 to 8"),
        (2, (6, 32), {"monokernel": True}, "monokernel"),
        (2, (6, 32), {"use_ubatching": True}, "micro-batching"),
        (2, (6, 32), {"data_parallel_size": 2}, "data_parallel_size 1"),
        (2, (5, 32), {}, "has shape"),
        (2, -1, {}, "non-negative"),
        (2, 0, {}, "selects no expert"),
        (2, "missing", {}, "cannot read"),
    ],
)
def test_expert_replica_plan_rejects(
    tmp_path, num_replicas: int, profile, overrides: dict, match: str
) -> None:
    from vllm.models.muse_spark.amd import expert_replicas as er

    path = tmp_path / "profile.npy"
    if profile != "missing":
        shape = profile if isinstance(profile, tuple) else (6, 32)
        np.save(path, np.full(shape, 1.0 if isinstance(profile, tuple) else profile))
    with pytest.raises(ValueError, match=match):
        er.ExpertReplicaPlan.from_vllm_config(
            _replica_vllm_config(num_replicas, str(path), **overrides)
        )


@pytest.mark.parametrize(
    "replica_config,parallel,match",
    [
        ({"num_replicas": 2}, {}, "needs a load_profile"),
        ({"load_profile": "p.npy"}, {}, "num_replicas is 0"),
        ({"placement": "ring1", "num_replicas": 2}, {}, "must be unset"),
        ({"placement": "ring1", "load_profile": "p.npy"}, {}, "must be unset"),
        (
            {"placement": "ring1"},
            {"enable_expert_parallel": False},
            "needs enable_expert_parallel",
        ),
        (
            {"num_replicas": 2, "load_profile": "p.npy"},
            {"enable_expert_parallel": False},
            "needs enable_expert_parallel",
        ),
        (
            {"placement": "ring1"},
            {"expert_placement_strategy": "round_robin"},
            "linear expert placement",
        ),
        (
            {"num_replicas": 2, "load_profile": "p.npy"},
            {"enable_eplb": True, "data_parallel_size": 2},
            "cannot be combined with EPLB",
        ),
    ],
)
def test_expert_replica_config_rejects(
    replica_config: dict, parallel: dict, match: str
) -> None:
    from vllm.config import ExpertReplicaConfig, ParallelConfig

    if parallel.get("enable_eplb") and not current_platform.supports_eplb():
        pytest.skip("EPLB is not supported on this platform")
    # Keep the world size small: a larger one would trip the available-GPU
    # check first on small runners.
    parallel = {"enable_expert_parallel": True, **parallel}
    with pytest.raises(ValueError, match=match):
        ParallelConfig(
            expert_replica_config=ExpertReplicaConfig(**replica_config), **parallel
        )


LOCAL_EXPERTS = 64
SORT_BLOCK_M = 32
SORT_QUANT_TOKENS = [1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 257, 511, 512]
# AITER's HIP quant floors a 32-value block's amax at 1e-10 (scale 2^-35),
# `sort_quant` (AITER's Triton quant) at the smallest normal scale, so blocks
# below 1e-10 get other scales; both dequantize within 6 * 2^-35 of each other.
SCALE_FLOOR = 1e-10
SCALE_FLOOR_ATOL = 6 * 2**-35
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _ep_maps(
    placement: str, rank: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """One EP4 rank's `[E]` global-to-local expert map and AITER's `[E + 1]`
    expert mask."""
    _, expert_map, expert_mask = determine_expert_map(
        ep_size=4,
        ep_rank=rank,
        global_num_experts=NUM_EXPERTS,
        expert_placement_strategy=placement,
        return_expert_mask=True,
    )
    assert expert_map is not None and expert_mask is not None
    return expert_map.to(device), expert_mask.to(device)


def _route_ids(
    num_tokens: int, kind: str, mask: torch.Tensor, g: torch.Generator
) -> torch.Tensor:
    """`[T, TOP_K]` routes; "repeat": tokens selecting an expert in several slots,
    as rows with non-finite router logits (CUDA-graph padding) do."""
    device = mask.device
    pool = NUM_EXPERTS
    if kind == "local":
        pool_ids = torch.nonzero(mask[:-1]).flatten()
        pool = pool_ids.numel()
    elif kind == "skewed":
        pool_ids = torch.randperm(NUM_EXPERTS, device=device, generator=g)[: TOP_K + 4]
        pool = pool_ids.numel()
    ids = torch.stack(
        [
            torch.randperm(pool, device=device, generator=g)[:TOP_K]
            for _ in range(num_tokens)
        ]
    )
    if kind in ("local", "skewed"):
        ids = pool_ids[ids]
    u = torch.rand(num_tokens, device=device, generator=g)
    if kind == "padding":
        ids[u < 0.3] = -1
    elif kind == "repeat":
        ids[u < 0.2] = ids[u < 0.2][:, :1]
        pair = (u >= 0.2) & (u < 0.5)
        ids[pair, 3] = ids[pair, 1]
        ids[pair, 7] = ids[pair, 1]
        ids[u >= 0.8] = 0
    return ids.to(torch.int32).contiguous()


def _rows(num_tokens: int, g: torch.Generator, device: torch.device) -> torch.Tensor:
    """bf16 rows over the exponent range, with zero, huge, tiny and NaN rows."""
    x = torch.randn(num_tokens, HIDDEN, device=device, generator=g)
    kind = num_tokens % 4
    if kind == 1:
        scale = torch.randint(-130, 125, (num_tokens, 1), device=device, generator=g)
        x = x * torch.exp2(scale.float())
    elif kind == 2:
        x[: num_tokens // 2] = 0
        if num_tokens > 2:
            x[num_tokens // 2] = 3.0e38 * torch.sign(x[num_tokens // 2])
            x[-1] = x[-1] * 1e-38
    elif kind == 3:
        x[torch.rand(num_tokens, HIDDEN, device=device, generator=g) < 0.05] = float(
            "nan"
        )
        x[: max(1, num_tokens // 4)] = float("nan")
    return x.to(torch.bfloat16).contiguous()


def _aiter_sort_quant(
    x: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import fused_dynamic_mx_quant_moe_sort_hip

    num_tokens = x.shape[0]
    unused_weights = torch.empty(ids.shape, dtype=torch.float32, device=x.device)
    sorted_ids, _, sorted_eids, num_valid, _ = moe_sorting(
        ids,
        unused_weights,
        mask.numel(),
        HIDDEN,
        torch.bfloat16,
        SORT_BLOCK_M,
        mask,
        None,
        0,
        accumulate=False,
    )[:5]
    a1 = torch.empty(
        (num_tokens, HIDDEN // 2), dtype=torch.float4_e2m1fn_x2, device=x.device
    )
    scale = torch.empty(
        ((sorted_ids.shape[0] + 31) // 32 * 32, HIDDEN // 32),
        dtype=torch.float8_e8m0fnu,
        device=x.device,
    )
    fused_dynamic_mx_quant_moe_sort_hip(
        a1,
        scale,
        x,
        sorted_ids,
        num_valid,
        num_tokens,
        SORT_BLOCK_M,
        num_tokens * TOP_K,
    )
    return a1, scale, sorted_ids, sorted_eids, num_valid


def _sorted_row_scales(scale: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Scale bytes `[rows, HIDDEN // 32]` from AITER's swizzled e8m0 layout."""
    r = rows[:, None]
    k = torch.arange(HIDDEN // 32, device=rows.device)[None, :]
    n_pad = HIDDEN // 32
    offset = (
        (r // 32 * n_pad) * 32
        + (k // 8) * 256
        + (k % 4) * 64
        + (r % 16) * 4
        + (k % 8) // 4 * 2
        + (r % 32) // 16
    )
    return scale.view(torch.uint8).view(-1)[offset]


def _dequantize(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """`[N, HIDDEN // 2]` packed E2M1 bytes and `[N, HIDDEN // 32]` e8m0 bytes ->
    `[N, HIDDEN]` fp32."""
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(1).long()
    lut = torch.tensor(E2M1, device=codes.device)
    values = lut[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scale = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    return values * scale


def _assert_sort_quant_matches_aiter(
    x: torch.Tensor, ids: torch.Tensor, expert_map: torch.Tensor, mask: torch.Tensor
) -> None:
    """Every entry the stage kernels read: num_valid, sorted ids / expert ids up to
    num_valid, the a1 rows of tokens with a local route and the scales of every
    valid sorted row. For a token repeating an expert only one slot is kept and
    which one is unspecified in AITER, so those entries compare the token only.
    Blocks under the scale floors compare their dequantized values."""
    num_tokens = x.shape[0]
    ref = _aiter_sort_quant(x, ids, mask)
    new = dmoe.sort_quant(x, ids, expert_map, LOCAL_EXPERTS, mask.numel(), 32)
    for r, n in zip(ref, new):
        assert r.shape == n.shape and r.dtype == n.dtype
    assert torch.equal(ref[4], new[4])
    num_valid = int(ref[4][0])
    ref_ids, new_ids = ref[2][:num_valid], new[2][:num_valid]
    token = ref_ids & 0xFFFFFF
    slots = torch.arange(TOP_K, device=ids.device)
    repeats = (
        (ids[:, None, :] == ids[:, :, None]) & (slots[None, :] != slots[:, None])
    ).any(dim=(1, 2))
    valid = token < num_tokens
    token_only = valid & repeats[token.clamp(max=num_tokens - 1).long()]
    assert torch.equal(
        torch.where(token_only, token, ref_ids),
        torch.where(token_only, new_ids & 0xFFFFFF, new_ids),
    )
    assert torch.equal(
        ref[3][: num_valid // SORT_BLOCK_M], new[3][: num_valid // SORT_BLOCK_M]
    )
    rows = torch.nonzero(valid).flatten()
    if rows.numel() == 0:
        return
    # NaN does not raise a block's amax in either quant.
    amax = x.float().nan_to_num(nan=0.0).abs().view(num_tokens, HIDDEN // 32, 32)
    amax = amax.amax(dim=-1)
    floor = amax < SCALE_FLOOR
    row_floor = floor[token[rows].long()]
    ref_scales = _sorted_row_scales(ref[1], rows)
    new_scales = _sorted_row_scales(new[1], rows)
    assert torch.equal(ref_scales[~row_floor], new_scales[~row_floor])
    tokens = torch.unique(token[rows].long())
    first = torch.zeros(num_tokens, dtype=torch.long, device=x.device)
    first[token[rows].long()] = torch.arange(rows.numel(), device=x.device)
    ref_a1, new_a1 = (a.view(torch.uint8)[tokens] for a in (ref[0], new[0]))
    byte_floor = floor[tokens].repeat_interleave(16, dim=1)
    assert torch.equal(ref_a1[~byte_floor], new_a1[~byte_floor])
    torch.testing.assert_close(
        _dequantize(new_a1, new_scales[first[tokens]]),
        _dequantize(ref_a1, ref_scales[first[tokens]]),
        atol=SCALE_FLOOR_ATOL,
        rtol=0,
        equal_nan=True,
    )


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize(
    "placement, rank", [("linear", 0), ("linear", 3), ("round_robin", 1)]
)
@pytest.mark.parametrize(
    "route_kind", ["random", "skewed", "local", "padding", "repeat"]
)
@torch.inference_mode()
def test_sort_quant_matches_the_aiter_sort_and_quant(
    placement: str, rank: int, route_kind: str
) -> None:
    """One `sort_quant` launch writes the buffers of AITER's moe_sorting +
    `fused_dynamic_mx_quant_moe_sort_hip` for T = 1..512: bit for bit, except
    blocks under the quant's scale floor."""
    device = torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(0)
    expert_map, mask = _ep_maps(placement, rank, device)
    for num_tokens in SORT_QUANT_TOKENS:
        ids = _route_ids(num_tokens, route_kind, mask, g)
        _assert_sort_quant_matches_aiter(
            _rows(num_tokens, g, device), ids, expert_map, mask
        )


def _prefill_moe_routing(
    kind: str, num_tokens: int, num_experts: int, local_start: int, local: int
) -> torch.Tensor:
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    if kind == "skewed_to_local":
        logits[:, local_start : local_start + local] += 6.0
    elif kind == "skewed_away":
        logits[:, local_start : local_start + local] -= 20.0
    return torch.topk(logits, 8, dim=-1).indices.to(torch.int32)


@pytest.mark.skipif(not ROCM_GFX950_AITER, reason="requires gfx950 and AITER")
@pytest.mark.parametrize(
    "local_start, kind",
    [(0, "uniform"), (128, "uniform"), (0, "skewed_to_local"), (128, "skewed_away")]
    + [(None, "uniform")],
    ids=lambda v: "no_ep" if v is None else str(v),
)
@pytest.mark.parametrize("num_tokens", [1, 37, 1000, 5000, 8192])
@torch.inference_mode()
def test_rocm_prefill_moe_prequant_rows_match_the_bf16_rows(
    rocm_aiter_moe, local_start: int | None, kind: str, num_tokens: int
) -> None:
    """Muse-sized MoE rank (EP4 or no EP): the experts fed one pre-quantized MXFP4
    row per token (Ulysses) match the experts quantizing the same BF16 rows
    themselves, after the finalize."""
    from aiter.ops.quant import per_1x32_f4_quant_hip

    from vllm.models.muse_spark.amd.decode_moe import prequant_routes_experts

    torch.manual_seed(num_tokens)
    num_experts, top_k, hidden_size = 256, 8, 4096
    ep_size = 1 if local_start is None else 4
    local = num_experts // ep_size
    device = torch.device("cuda")
    dtype = torch.bfloat16
    w13_float = (
        torch.randn(local, 2 * hidden_size, hidden_size, dtype=dtype, device=device)
        / hidden_size**0.5
    )
    w2_float = (
        torch.randn(local, hidden_size, hidden_size, dtype=dtype, device=device)
        / hidden_size**0.5
    )
    w13, w2, quant_config = _mxfp4_weights(w13_float, w2_float)
    config = _moe_config(
        parallel_config=_parallel_config(ep_size=ep_size),
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=hidden_size,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )
    experts = MuseSparkAiterMxfp4Experts(config, quant_config)
    reducer = experts.finalize_weight_and_reduce_impl()
    expert_map = expert_mask = None
    if local_start is not None:
        expert_map, expert_mask = _ep_maps("linear", local_start // local, device)
    topk_ids = _prefill_moe_routing(
        kind, num_tokens, num_experts, local_start or 0, local
    )
    topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1)
    rows = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    a1, a1_scale = per_1x32_f4_quant_hip(rows, shuffle=False)
    if expert_mask is not None and (
        prequant_routes_experts(
            a1,
            a1_scale,
            topk_ids,
            w13,
            w2,
            quant_config,
            expert_mask,
            expert_map,
        )
        is None
    ):
        pytest.skip("AITER lacks the kernels for pre-quantized rows")

    route_buffer, launch = _route_launcher(
        experts,
        rows,
        w13,
        w2,
        topk_weights,
        topk_ids,
        intermediate_size=hidden_size,
        num_experts=num_experts,
        num_local_experts=local,
        expert_map=expert_mask,
    )
    out = torch.empty(num_tokens, hidden_size, dtype=dtype, device=device)

    def finalize() -> torch.Tensor:
        return reducer.apply(out, route_buffer, topk_weights, topk_ids, False).clone()

    launch()
    reference = finalize()
    usp.attach_prequant(rows, a1, a1_scale, local_index=expert_map)
    launch()
    prequant = finalize()
    assert usp.take_prequant(rows) is None, "the experts did not take the rows"
    assert torch.isfinite(prequant).all()
    _assert_close_to_per_route(prequant, reference)
