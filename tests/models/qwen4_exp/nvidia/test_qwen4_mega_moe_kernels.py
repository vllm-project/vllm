# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level checks of the Qwen4 MoE megakernel on DEP2/4/8.

- `test_width_sweep`: a step at every kernel-variant boundary of the runtime
  (each `warmup_hints()` size and its neighbours, 1, 2, 3 and the capacity),
  eager through the layer and as a CUDA graph replayed on new inputs, with
  uniform, skewed and one-rank routing and with idle ranks, against a float64
  reference and the stock FlashInfer CuTeDSL MoE.
- `test_float64_two_sided`: against the exact float64 layer the megakernel is
  not less accurate than the stock MoE.
- `test_no_compile_after_warmup`: after the layer's warmup a step at every
  token count up to the capacity compiles no kernel, and every rank holds the
  same kernels.
- `test_race_stress`: CUDA graphs of back-to-back steps of mixed sizes, one
  rank stalled before, inside or after a step, replayed in random order and
  checked against the same steps run one at a time.

The float64 reference computes the layer from the checkpoint's E2M1 codes,
block scales and `weight_scale_2`, never from the kernel-format weights, and
only over the experts the routing selects.
"""

import math
import random

import pytest
import torch

from tests.distributed.eplb_utils import distributed_run
from tests.models.qwen4_exp.nvidia.qwen4_mega_moe_utils import (
    HIDDEN,
    INTER,
    NUM_EXPERTS,
    TOP_K,
    RandomExperts,
    dep_rank,
    make_flashinfer_reference,
    make_layer,
    mega_moe_of,
    route,
)
from vllm import _custom_ops as ops
from vllm.forward_context import set_forward_context
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

CAPACITY = 8192
EP_SIZES = [2, 4, 8]

# Row bound: |out_t - ref_t| <= TAU_BF16 * |ref_t| + env_t for every token t.
# The megakernel and the reference use the same NVFP4 codes of the weights and
# of the input (`test_nvfp4_reference_matches_scaled_fp4_quant`); products of
# E2M1 and E4M3 values are exact in fp32 and the K = 2560 / 640 sums are off
# by ~3e-6. What remains:
# - bf16 rounding of the routed sum: per-rank partials accumulate in bf16
#   (at most TOP_K roundings) and the output is rounded once more, each with a
#   relative RMS error <= 2^-7 / sqrt(12) = 2.26e-3, so sqrt(11) * 2.26e-3 =
#   7.5e-3, plus 4% for the RMS over the 2560 columns of a row;
# - SwiGLU outputs (or their block scales) within DELTA of an E2M1 (E4M3)
#   rounding boundary may round the other way in the kernel: `env_t` is the
#   row's move if all of them did (exact per element, summed).
# Two independently rounded results (qwen4 vs stock, run vs run) differ by up
# to sqrt(2) * TAU_BF16 (and 2 * env_t).
TAU_BF16 = 8e-3
TAU_PAIR = math.sqrt(2.0) * TAU_BF16
# >= 7x the kernel's relative error of a SwiGLU output, in E2M1 grid units
DELTA = 2e-5

# max / mean expert load of the skewed routing (FlashInfer's MoE benchmarks)
SKEW = 19.0

requires_sm100 = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="The Qwen4 MoE megakernel requires SM100",
)

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _unpack_e2m1(codes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """uint8 `[..., n / 2]` -> `[..., n]`, element 2i in the low nibble."""
    values = torch.tensor(_E2M1, dtype=dtype, device=codes.device)
    lut = torch.cat([values, -values])
    return torch.stack(
        [lut[(codes & 0xF).long()], lut[(codes >> 4).long()]], -1
    ).flatten(-2)


def _round_e2m1(x: torch.Tensor) -> torch.Tensor:
    """To the E2M1 grid, ties to even, saturating at 6 (`cvt.rn.satfinite`)."""
    a = x.abs().clamp(max=6.0).unsqueeze(-1)
    midpoints = torch.tensor(_E2M1_MIDPOINTS, dtype=x.dtype, device=x.device)
    below = (midpoints < a).sum(-1)
    code = below + ((midpoints == a).any(-1) & (below % 2 == 1)).long()
    values = torch.tensor(_E2M1, dtype=x.dtype, device=x.device)
    return torch.copysign(values[code], x)


def _to_e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.float().clamp(max=448.0).to(torch.float8_e4m3fn).float()


def _quantize_nvfp4(x: torch.Tensor, gscale: float, fc1: bool = True):
    """NVFP4 of `x` along the last dim as the kernels compute it: block scale
    `e4m3(amax16 / 6 * gs)` in fp32; element scale `rcp(sf) * gs` in FC1's
    epilogue, `rcp(sf * rcp(gs))` in DispatchSort and `scaled_fp4_quant`.
    Returns the E2M1 values `[..., n / 16, 16]` and scales `[..., n / 16, 1]`."""
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    gs = torch.tensor(gscale, dtype=torch.float32, device=x.device)
    one = torch.ones((), dtype=torch.float32, device=x.device)
    sixth = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)
    sf = _to_e4m3(gs * (blocks.abs().amax(-1, keepdim=True).float() * sixth))
    scale = (one / sf) * gs if fc1 else one / (sf * (one / gs))
    scale = torch.where(sf > 0, scale, torch.zeros_like(sf)).to(x.dtype)
    return _round_e2m1(blocks * scale), sf


def _requantize_with_envelope(x: torch.Tensor, gscale: float):
    """FC1's NVFP4 round trip of the SwiGLU output `x`, and per element the
    largest change of its dequantized value if the kernel's `x` (off by DELTA,
    relative and in grid units) rounds it or its block scale the other way."""
    blocks = x.reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    q, sf = _quantize_nvfp4(x, gscale)
    deq = q * sf.to(x.dtype) / gscale
    gs = torch.tensor(gscale, dtype=torch.float32, device=x.device)
    one = torch.ones((), dtype=torch.float32, device=x.device)
    sixth = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)

    def element_scale(s):
        return torch.where(s > 0, (one / s) * gs, torch.zeros_like(s)).to(x.dtype)

    v = blocks * element_scale(sf)
    margin = DELTA * (v.abs() + 1.0)
    element = (_round_e2m1(v + margin) - _round_e2m1(v - margin)).abs()
    element = element * sf.to(x.dtype) / gscale
    t = gs * (blocks.abs().amax(-1, keepdim=True).float() * sixth)
    lo, hi = _to_e4m3(t * (1.0 - DELTA)), _to_e4m3(t * (1.0 + DELTA))
    other = torch.where(lo != sf, lo, hi)
    deq_other = _round_e2m1(blocks * element_scale(other)) * other.to(x.dtype)
    block = torch.where(lo != hi, (deq_other / gscale - deq).abs(), 0.0)
    return deq.reshape(x.shape), torch.maximum(element, block).reshape(x.shape)


class Float64Reference:
    """The layer in float64 from the checkpoint, over the routed experts."""

    def __init__(self, experts: RandomExperts, layer):
        quant_config = layer.routed_experts.quant_method.moe_quant_config
        self.a1_gscale = quant_config.a1_gscale.reshape(-1)[:1].float()
        self.a2 = float(quant_config.a2_gscale.reshape(-1)[0])
        self.experts = experts
        self._dequantized: dict[int, tuple[torch.Tensor, ...]] = {}

    def _weights(self, index: int):
        if index not in self._dequantized:
            expert = self.experts[index]

            def dequantize(codes, block_scales, scale_2):
                scales = block_scales.view(torch.float8_e4m3fn).double()
                return (
                    _unpack_e2m1(codes, torch.float64)
                    * scales.repeat_interleave(16, dim=-1)
                    * scale_2.double()
                )

            w13 = dequantize(expert.w13, expert.w13_scale, expert.w13_scale_2)
            w2 = dequantize(expert.w2, expert.w2_scale, expert.w2_scale_2)
            self._dequantized[index] = (w13, w2, w2.norm(dim=0))
        return self._dequantized[index]

    def _input(self, x: torch.Tensor) -> torch.Tensor:
        """`scaled_fp4_quant` of the bf16 input (DispatchSort's recipe)."""
        codes, sf = ops.scaled_fp4_quant(x, self.a1_gscale, is_sf_swizzled_layout=False)
        sf = sf.view(torch.float8_e4m3fn).reshape(x.shape[0], -1).double()
        return (
            _unpack_e2m1(codes, torch.float64)
            * sf.repeat_interleave(16, dim=-1)
            / self.a1_gscale.item()
        )

    @torch.inference_mode()
    def __call__(self, x, topk_ids, topk_weights, quantize_activations: bool = True):
        """(output `[m, HIDDEN]`, envelope `[m]`); with `quantize_activations`
        the input and the SwiGLU output are NVFP4-quantized as in the kernels,
        otherwise this is the exact layer of the checkpoint (zero envelope)."""
        out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device=x.device)
        envelope = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
        x64 = self._input(x) if quantize_activations else x.double()
        flat = topk_ids.reshape(-1).long()
        weights = topk_weights.reshape(-1).double()
        order = torch.argsort(flat, stable=True)
        experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
        start = 0
        for expert, count in zip(experts.tolist(), counts.tolist()):
            pairs = order[start : start + count]
            start += count
            rows = pairs // TOP_K
            w13, w2, w2_columns = self._weights(expert)
            h = x64[rows] @ w13.T
            a = torch.nn.functional.silu(h[:, :INTER]) * h[:, INTER:]
            if quantize_activations:
                a, change = _requantize_with_envelope(a, self.a2)
                envelope.index_add_(
                    0, rows, (change @ w2_columns) * weights[pairs].abs()
                )
            out.index_add_(0, rows, (a @ w2.T) * weights[pairs].unsqueeze(1))
        return out, envelope


def _row_violations(out, expected, ref, envelope, tau: float) -> tuple[int, float]:
    """Rows of `out` farther from `expected` than `tau |ref_t| + envelope_t`
    (non-finite rows count), and the largest share of its bound a row uses."""
    error = (out.double() - expected.double()).norm(dim=1)
    bound = tau * ref.double().norm(dim=1) + envelope
    usage = (error / bound.clamp_min(1e-300)).nan_to_num(nan=math.inf)
    return int((~(error <= bound)).sum()), float(usage.max()) if len(usage) else 0.0


def _assert_on_every_rank(failures: list[str]) -> None:
    """Fail on every rank if any rank failed (no rank waits for a
    collective of another one that already raised)."""
    count = torch.tensor([len(failures)], device="cuda")
    torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.MAX)
    assert count.item() == 0, failures[:5] or "another rank failed"


_FRACTIONS = (1.0, 0.5, 0.75, 0.25, 0.9, 0.1, 0.6, 0.35)


def _tokens_per_rank(hint: int, world_size: int) -> list[int]:
    """Token counts per DP rank whose maximum (the hint) is on rank
    `hint % world_size`."""
    top = hint % world_size
    return [
        hint if r == top else max(1, round(hint * _FRACTIONS[(r - top) % world_size]))
        for r in range(world_size)
    ]


def _uniform(m: int, seed: int, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = (0.5 * torch.randn(m, HIDDEN, generator=generator, device=device)).bfloat16()
    logits = torch.randn(m, NUM_EXPERTS, generator=generator, device=device)
    return x, logits.bfloat16()


def _skewed_ids(m: int, seed: int, device) -> torch.Tensor:
    """Power-law expert popularity, the same hot experts on every rank, the
    exponent bisected to a max / mean expert load of about SKEW."""
    perm_generator = torch.Generator(device=device).manual_seed(12345)
    perm = torch.randperm(NUM_EXPERTS, generator=perm_generator, device=device)
    rank = torch.arange(1, NUM_EXPERTS + 1, device=device, dtype=torch.float32)
    lo, hi = 0.0, 3.0
    for _ in range(12):
        exponent = (lo + hi) / 2
        generator = torch.Generator(device=device).manual_seed(seed)
        popularity = rank.pow(-exponent)[perm].expand(m, -1)
        ids = torch.multinomial(popularity, TOP_K, generator=generator)
        load = torch.bincount(ids.flatten(), minlength=NUM_EXPERTS).float()
        if load.max() / load.mean() < SKEW:
            lo = exponent
        else:
            hi = exponent
    return ids.to(torch.int32).contiguous()


def _inputs(kind: str, m: int, seed: int, device):
    """(hidden states, top-k ids, weights) with uniform, skewed or one-rank
    (every token on experts 0..9) routing."""
    x, logits = _uniform(m, seed, device)
    topk_ids, topk_weights = route(x, logits)
    if kind == "skewed":
        topk_ids = _skewed_ids(m, seed + 1, device)
    elif kind == "one-rank":
        topk_ids = torch.arange(TOP_K, dtype=torch.int32, device=device)
        topk_ids = topk_ids.expand(m, -1).contiguous()
    return x, topk_ids, topk_weights


def _compare(case: str, out, x, topk_ids, topk_weights, reference, stock) -> list:
    expected, envelope = reference(x, topk_ids, topk_weights)
    stock_out = stock(x, topk_ids, topk_weights)
    failures = []
    for name, a, b, tau, env in (
        ("vs float64", out, expected, TAU_BF16, envelope),
        ("vs stock", out, stock_out, TAU_PAIR, 2 * envelope),
        ("stock vs float64 (reference check)", stock_out, expected, TAU_BF16, envelope),
    ):
        rows, usage = _row_violations(a, b, expected, env, tau)
        if rows:
            failures.append(f"{case}: {rows} rows {name} out of bound ({usage:.2f}x)")
    return failures


def _sweep_hints(workspace) -> list[int]:
    hints = {1, 2, 3, workspace.cap}
    for bound in workspace.warmup_hints():
        hints |= {bound - 1, bound, bound + 1}
    return sorted(h for h in hints if 1 <= h <= workspace.cap)


def _width_sweep(env: dict[str, str], world_size: int, port: int | None):
    with dep_rank(env, port, CAPACITY) as vllm_config:
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        experts = RandomExperts(1000, device)
        layer = make_layer(0, device, experts)
        mega_moe = mega_moe_of(layer)
        reference = Float64Reference(experts, layer)
        stock = make_flashinfer_reference(layer)
        workspace = mega_moe.workspace
        one_rank_hints = {1, workspace.tc_max_tokens + 1, workspace.cap}
        # the Lamport dispatch sends an idle rank's routing rows all the same
        idle_hints = {
            1,
            workspace.lamport_dispatch_max_tokens,
            workspace.tiny_sort_tokens + 1,
        }
        pool = torch.cuda.graph_pool_handle()
        failures: list[str] = []
        for hint in _sweep_hints(workspace):
            tokens = _tokens_per_rank(hint, world_size)
            m = tokens[rank]
            seed = 7919 * rank + 31 * hint

            # eager through the layer: its router and the hint of the DP metadata
            x, logits = _uniform(m, seed, device)
            with set_forward_context(
                None,
                vllm_config,
                num_tokens=m,
                num_tokens_across_dp=torch.tensor(tokens, dtype=torch.int32),
            ):
                out = layer(x, logits)
            torch.accelerator.synchronize()
            topk_ids, topk_weights = route(x, logits)
            case = f"rank {rank} hint {hint} eager"
            failures += _compare(case, out, x, topk_ids, topk_weights, reference, stock)

            # a captured step replayed on new skewed inputs
            static = _inputs("skewed", m, seed + 2, device)
            out = torch.empty_like(static[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                mega_moe(static[0], static[1], static[2], out, num_tokens_hint=hint)
            x, topk_ids, topk_weights = _inputs("skewed", m, seed + 3, device)
            for dst, src in zip(static, (x, topk_ids, topk_weights)):
                dst.copy_(src)
            out.fill_(float("nan"))
            graph.replay()
            torch.accelerator.synchronize()
            del graph
            case = f"rank {rank} hint {hint} graph replay"
            failures += _compare(case, out, x, topk_ids, topk_weights, reference, stock)

            if hint in one_rank_hints:
                x, topk_ids, topk_weights = _inputs("one-rank", m, seed + 4, device)
                out = torch.empty_like(x)
                mega_moe(x, topk_ids, topk_weights, out, num_tokens_hint=hint)
                torch.accelerator.synchronize()
                case = f"rank {rank} hint {hint} one-rank routing"
                failures += _compare(
                    case, out, x, topk_ids, topk_weights, reference, stock
                )

            if hint in idle_hints:
                active = m if rank % 2 == 0 else 0
                inputs = _inputs("uniform", m, seed + 5, device)
                x, topk_ids, topk_weights = (t[:active] for t in inputs)
                out = torch.empty_like(x)
                mega_moe(x, topk_ids, topk_weights, out, num_tokens_hint=hint)
                torch.accelerator.synchronize()
                if active:
                    case = f"rank {rank} hint {hint} odd ranks idle"
                    failures += _compare(
                        case, out, x, topk_ids, topk_weights, reference, stock
                    )
        _assert_on_every_rank(failures)


def _float64_two_sided(env: dict[str, str], world_size: int, port: int | None):
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        experts = RandomExperts(1000, device)
        layer = make_layer(0, device, experts)
        mega_moe = mega_moe_of(layer)
        reference = Float64Reference(experts, layer)
        stock = make_flashinfer_reference(layer)
        workspace = mega_moe.workspace
        tc = workspace.tc_max_tokens
        failures: list[str] = []
        for hint in sorted({1, 7, 64, tc, tc + 1, 600, 2000, workspace.cap}):
            m = _tokens_per_rank(hint, world_size)[rank]
            for kind in ("uniform", "skewed"):
                x, topk_ids, topk_weights = _inputs(
                    kind, m, 104729 * rank + hint, device
                )
                out = torch.empty_like(x)
                mega_moe(x, topk_ids, topk_weights, out, num_tokens_hint=hint)
                stock_out = stock(x, topk_ids, topk_weights)
                emulated, envelope = reference(x, topk_ids, topk_weights)
                exact, _ = reference(x, topk_ids, topk_weights, False)
                case = f"rank {rank} hint {hint} {kind}"
                rows, usage = _row_violations(
                    out, emulated, emulated, envelope, TAU_BF16
                )
                if rows:
                    failures.append(f"{case}: {rows} rows vs float64 ({usage:.2f}x)")
                # |q4 - exact| <= |stock - exact| + |q4 - emulated| + |stock - emulated|
                sums = torch.stack(
                    [
                        (out.double() - exact).pow(2).sum(),
                        (stock_out.double() - exact).pow(2).sum(),
                        exact.pow(2).sum(),
                        envelope.pow(2).sum(),
                        emulated.pow(2).sum(),
                    ]
                )
                torch.distributed.all_reduce(sums)
                q4_error, stock_error = (sums[:2] / sums[2]).sqrt().tolist()
                envelope_share = (sums[3] / sums[4]).sqrt().item()
                if q4_error > stock_error + 2 * (TAU_BF16 + envelope_share):
                    failures.append(
                        f"{case}: rel-L2 to the exact layer {q4_error:.4e}, stock "
                        f"{stock_error:.4e}"
                    )
        _assert_on_every_rank(failures)


def _kernel_caches(workspace) -> dict[str, set]:
    """The keys of every cache of kernels the runtime compiles on first use."""
    from vllm.models.qwen4_exp.nvidia.moe.gemm import api

    return {
        "DispatchSort": set(workspace._dispatch_fns),
        "Combine": set(workspace._combine_fns),
        "TcGemm": set(workspace._tc_fns),
        "FC1": set(api._fc1_cache),
        "FC2": set(api._fc2_cache),
    }


def _no_compile_after_warmup(env: dict[str, str], world_size: int, port: int | None):
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layer = make_layer(0, device, RandomExperts(1000, device))
        mega_moe = mega_moe_of(layer)
        workspace = mega_moe.workspace
        warm = _kernel_caches(workspace)
        x, topk_ids, topk_weights = _inputs("uniform", workspace.cap, rank, device)
        out = torch.empty_like(x)
        for hint in range(1, workspace.cap + 1):
            mega_moe(
                x[:hint],
                topk_ids[:hint],
                topk_weights[:hint],
                out[:hint],
                num_tokens_hint=hint,
            )
            if hint % 512 == 0:
                torch.accelerator.synchronize()
        torch.accelerator.synchronize()
        swept = _kernel_caches(workspace)
        new = {name: keys - warm[name] for name, keys in swept.items()}
        failures = [f"rank {rank}: {name} compiled {k}" for name, k in new.items() if k]
        if not torch.isfinite(out).all():
            failures.append(f"rank {rank}: non-finite output at the capacity")
        kernels = [None] * world_size
        torch.distributed.all_gather_object(
            kernels, {name: sorted(map(repr, keys)) for name, keys in swept.items()}
        )
        if any(k != kernels[0] for k in kernels):
            failures.append(f"rank {rank}: the ranks compiled different kernels")
        _assert_on_every_rank(failures)


def _stress_hints(workspace) -> list[int]:
    tc = workspace.tc_max_tokens
    hints = {
        *(1, 8, 16, 17, 64, 65, 128, tc, tc + 1, 300, 513, 700, 1100),
        workspace.small_dispatch_tokens + 1,
        2600,
        workspace.chunked_min_tokens + 7,
        workspace.stream_min_tokens + 3,
    }
    return sorted(h for h in hints if h <= min(workspace.cap, 7000))


def _race_stress(
    env: dict[str, str], world_size: int, port: int | None, replays: int, graphs: int
):
    """`graphs` CUDA graphs of 3 back-to-back steps with random hints; in each
    one rank sleeps 0-80 us before, inside (before TcGemm / FC1) or after (before
    Combine) one step. Every row must stay within the run-to-run bound of the
    same step run alone and synchronized."""
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layer = make_layer(0, device, RandomExperts(1000, device))
        mega_moe = mega_moe_of(layer)
        workspace = mega_moe.workspace
        rng = random.Random(20261129)
        hints = _stress_hints(workspace)
        steps, expected, norms = {}, {}, {}
        for hint in hints:
            kind = ("uniform", "skewed")[hint % 2]
            m = _tokens_per_rank(hint, world_size)[rank]
            x, topk_ids, topk_weights = _inputs(kind, m, 1299709 * rank + hint, device)
            steps[hint] = (x, topk_ids, topk_weights, torch.empty_like(x))
            mega_moe(x, topk_ids, topk_weights, steps[hint][3], num_tokens_hint=hint)
            torch.accelerator.synchronize()
            torch.distributed.barrier()
            expected[hint] = steps[hint][-1].clone()
            norms[hint] = expected[hint].float().norm(dim=1).clamp_min(1e-30)

        # stall one rank between the kernels of a step: the runtime launches
        # them through these methods
        stall = {"where": None, "cycles": 0}
        launchers = {"_tc": "inside", "_fc1": "inside", "_combine_into": "after"}
        originals = {name: getattr(workspace, name) for name in launchers}

        def stalled(name):
            def launch(*args, **kwargs):
                if stall["cycles"] and stall["where"] == launchers[name]:
                    torch.cuda._sleep(stall["cycles"])
                return originals[name](*args, **kwargs)

            return launch

        cycles_per_us = torch.cuda.get_device_properties(device).clock_rate / 1e3
        bad = torch.zeros(graphs, dtype=torch.int64, device=device)
        pool = torch.cuda.graph_pool_handle()
        captured = []
        for name in launchers:
            setattr(workspace, name, stalled(name))
        try:
            for index in range(graphs):
                sequence = [rng.choice(hints) for _ in range(3)]
                stalled_rank = rng.randrange(world_size)
                stalled_step = rng.randrange(3)
                where = rng.choice(("before", "inside", "after"))
                cycles = int(rng.choice((0, 1, 5, 20, 80)) * cycles_per_us)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    for step, hint in enumerate(sequence):
                        on = rank == stalled_rank and step == stalled_step
                        if on and cycles and where == "before":
                            torch.cuda._sleep(cycles)
                        stall.update(where=where if on else None, cycles=cycles)
                        x, topk_ids, topk_weights, out = steps[hint]
                        mega_moe(x, topk_ids, topk_weights, out, num_tokens_hint=hint)
                        stall["where"] = None
                        error = (out.float() - expected[hint].float()).norm(dim=1)
                        bad[index] += (~(error <= TAU_PAIR * norms[hint])).sum()
                captured.append(graph)
        finally:
            for name, launch in originals.items():
                setattr(workspace, name, launch)
        torch.distributed.barrier()
        for _ in range(replays):
            captured[rng.randrange(graphs)].replay()
        torch.accelerator.synchronize()
        torch.distributed.all_reduce(bad)
        failures = [f"graph {i}: {int(n)} bad rows" for i, n in enumerate(bad) if n]
        _assert_on_every_rank(failures)


def _run(worker, ep: int, *args) -> None:
    if torch.accelerator.device_count() < ep:
        pytest.skip(f"Need at least {ep} GPUs")
    distributed_run(worker, ep, get_open_port(), *args)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_width_sweep(ep: int):
    """Every kernel variant the runtime can pick, at and around its switch
    points, matches float64 and the stock MoE within the derived bound."""
    _run(_width_sweep, ep)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_float64_two_sided(ep: int):
    """Matching the stock MoE is not required where the megakernel is the more
    accurate one: both are measured against float64."""
    _run(_float64_two_sided, ep)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_no_compile_after_warmup(ep: int):
    """A step of any size the workspace holds runs on kernels compiled by the
    warmup, so no CUDA graph capture or serving step compiles."""
    _run(_no_compile_after_warmup, ep)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_race_stress(ep: int):
    """No rank's stall corrupts another step: 3000 replays, CI-sized."""
    _run(_race_stress, ep, 3000, 48)


@pytest.mark.optional
@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_race_stress_100k(ep: int):
    """The long version of `test_race_stress` (`--optional`)."""
    _run(_race_stress, ep, 100_000, 192)


@requires_sm100
def test_nvfp4_reference_matches_scaled_fp4_quant():
    """The reference's NVFP4 quantization is DispatchSort's: the same codes and
    block scales as `scaled_fp4_quant`, over four decades of magnitudes."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    scale = torch.logspace(-3, 1, HIDDEN, device="cuda")
    x = (
        torch.randn(257, HIDDEN, generator=generator, device="cuda") * scale
    ).bfloat16()
    gscale = torch.tensor([37.5], device="cuda")
    codes, sf = ops.scaled_fp4_quant(x, gscale, is_sf_swizzled_layout=False)
    sf = sf.view(torch.float8_e4m3fn).reshape(x.shape[0], -1, 1).float()
    values, sf_ref = _quantize_nvfp4(x.float(), 37.5, fc1=False)
    torch.testing.assert_close(sf_ref, sf, rtol=0, atol=0)
    torch.testing.assert_close(
        values.flatten(-2), _unpack_e2m1(codes, torch.float32), rtol=0, atol=0
    )
