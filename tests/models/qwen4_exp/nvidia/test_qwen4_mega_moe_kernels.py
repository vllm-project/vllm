# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level checks of the Qwen4 MoE megakernel on DEP2/4/8, which routes
the tokens from their router logits.

- `test_width_sweep`: a step at every kernel-variant boundary of the runtime
  (each `warmup_hints()` size and its neighbours, 1, 2, 3 and the capacity),
  eager through the layer, eager on vLLM's top-k as with EPLB and as a CUDA
  graph replayed on new inputs, with uniform, skewed and one-rank routing and
  with idle ranks, against a float64 reference and the stock FlashInfer
  CuTeDSL MoE on vLLM's top-k routing of the same logits, which the kernels
  must reproduce. The stock MoE must meet the same float64 bound, so against
  the exact layer the megakernel is not less accurate than the stock MoE
  beyond twice that bound. `test_width_sweep_dep2_direct_and_streaming` runs
  it at DEP4's switch points of FC2's direct writes and the streaming
  dispatch on DEP2, which does not run them otherwise.
- `test_no_compile_after_warmup`: after the layer's warmup a step at those
  sizes compiles no kernel, and every rank compiled the same kernels.
- `test_race_stress`: CUDA graphs of back-to-back steps of mixed sizes, one
  rank delayed before or slowed during a step, replayed in random order and
  checked against the same steps run one at a time.
- `test_epoch_wraparound`: a small batch, then the chunked combine and the
  streaming dispatch with the epoch crossing 2^31 and 2^32 and their flags up
  to and over 2^31 calls old, one rank late, against the same bounds.

The float64 reference computes the layer from the checkpoint's E2M1 codes,
block scales and `weight_scale_2`, never from the kernel-format weights, and
only over the experts the routing selects.
"""

import math
import random
from collections.abc import Generator
from contextlib import contextmanager
from unittest.mock import patch

import cutlass.cute as cute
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
    logits_routing_to,
    make_flashinfer_reference,
    make_layer,
    mega_moe_of,
    route,
)
from vllm import _custom_ops as ops
from vllm.distributed import get_ep_group
from vllm.forward_context import set_forward_context
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.adapter import (
    supports_current_device,
)
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.layout import MAX_CHUNKS, MAX_GROUPS
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.runtime import get_workspace
from vllm.models.qwen4_exp.nvidia.cutedsl_mega_moe.variants import SWITCH_POINTS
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
    not supports_current_device(),
    reason="The Qwen4 MoE megakernel requires SM100 or SM103",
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
    def __call__(self, x, topk_ids, topk_weights):
        """(output `[m, HIDDEN]`, envelope `[m]`); the input and the SwiGLU
        output are NVFP4-quantized as in the kernels."""
        out = torch.zeros(x.shape[0], HIDDEN, dtype=torch.float64, device=x.device)
        envelope = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
        x64 = self._input(x)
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
            a, change = _requantize_with_envelope(a, self.a2)
            envelope.index_add_(0, rows, (change @ w2_columns) * weights[pairs].abs())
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
    """(hidden states, router logits) with uniform, skewed or one-rank (every
    token on experts 0..9) routing."""
    x, logits = _uniform(m, seed, device)
    if kind == "skewed":
        logits = logits_routing_to(_skewed_ids(m, seed + 1, device), seed + 2)
        # As in vLLM's top-k, signed zeros tie for the last slot (the lower
        # expert wins), and a NaN or +Inf logit leaves the token no weight.
        rows = ((-0.0, 0.0), (0.0, -0.0), (math.inf, 0.0), (math.nan, 0.0))
        for row, (a, b) in zip(range(m), rows):
            logits[row] = -8.0
            logits[row, : TOP_K - 1] = 1.0
            logits[row, TOP_K - 1] = a
            logits[row, TOP_K] = b
    elif kind == "one-rank":
        topk_ids = torch.arange(TOP_K, dtype=torch.int32, device=device)
        logits = logits_routing_to(topk_ids.expand(m, -1).contiguous(), seed + 2)
    return x, logits


def _compare(case: str, out, x, logits, reference, stock) -> list:
    topk_ids, topk_weights = route(x, logits)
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


def _width_sweep(
    env: dict[str, str],
    world_size: int,
    port: int | None,
    switch_points: dict[str, int] | None = None,
):
    """`switch_points` replace those of the EP size in `SWITCH_POINTS` and
    limit the sweep to them and their neighbours."""
    tuned = {
        name: {**SWITCH_POINTS[name], world_size: point}
        for name, point in (switch_points or {}).items()
    }
    with (
        patch.dict(SWITCH_POINTS, tuned),
        dep_rank(env, port, CAPACITY) as vllm_config,
    ):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        experts = RandomExperts(1000, device)
        layer = make_layer(0, device, experts)
        mega_moe = mega_moe_of(layer)
        reference = Float64Reference(experts, layer)
        stock = make_flashinfer_reference(layer)
        workspace = get_workspace(get_ep_group().device_group, CAPACITY, device)
        tuning = workspace.tuning
        one_rank_hints = {1, tuning.tc_max + 1, workspace.cap}
        # the Lamport dispatch sends an idle rank's routing rows all the same
        idle_hints = {1, tuning.lamport_dispatch_max, tuning.tiny_sort + 1}
        pool = torch.cuda.graph_pool_handle()
        failures: list[str] = []
        hints = _sweep_hints(workspace)
        if switch_points:
            hints = sorted(p + d for p in switch_points.values() for d in (-1, 0, 1))
        for hint in hints:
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
            case = f"rank {rank} hint {hint} eager"
            failures += _compare(case, out, x, logits, reference, stock)

            # the kernels with EPLB, on vLLM's top-k of the same logits
            out = mega_moe(x, *route(x, logits), torch.empty_like(x), hint)
            torch.accelerator.synchronize()
            case = f"rank {rank} hint {hint} on vLLM's top-k"
            failures += _compare(case, out, x, logits, reference, stock)

            # a captured step replayed on new skewed inputs, with tied logits
            static = _inputs("skewed", m, seed + 2, device)
            out = torch.empty_like(static[0])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                topk_ids = mega_moe.route(*static, out, num_tokens_hint=hint)
            x, logits = _inputs("skewed", m, seed + 3, device)
            for dst, src in zip(static, (x, logits)):
                dst.copy_(src)
            out.fill_(float("nan"))
            graph.replay()
            torch.accelerator.synchronize()
            del graph
            case = f"rank {rank} hint {hint} graph replay"
            if not torch.equal(topk_ids, route(x, logits)[0]):
                failures.append(f"{case}: top-k ids differ from vLLM's")
            failures += _compare(case, out, x, logits, reference, stock)

            if hint in one_rank_hints:
                x, logits = _inputs("one-rank", m, seed + 4, device)
                out = torch.empty_like(x)
                mega_moe.route(x, logits, out, num_tokens_hint=hint)
                torch.accelerator.synchronize()
                case = f"rank {rank} hint {hint} one-rank routing"
                failures += _compare(case, out, x, logits, reference, stock)

            if hint in idle_hints:
                active = m if rank % 2 == 0 else 0
                inputs = _inputs("uniform", m, seed + 5, device)
                x, logits = (t[:active] for t in inputs)
                out = torch.empty_like(x)
                mega_moe.route(x, logits, out, num_tokens_hint=hint)
                torch.accelerator.synchronize()
                if active:
                    case = f"rank {rank} hint {hint} odd ranks idle"
                    failures += _compare(case, out, x, logits, reference, stock)
        _assert_on_every_rank(failures)


@contextmanager
def _compiled_kernels() -> Generator[list[str], None, None]:
    """Names of the kernels CuTe DSL compiles in the block. The megakernel
    has no compile counter; it looks `cute.compile` up on the module at each
    compile, so the wrapper sees every compile (and an empty warmup list fails
    the test instead of passing)."""
    compiled: list[str] = []
    compile_kernel = cute.compile

    def compile_and_record(kernel, *args, **kwargs):
        compiled.append(getattr(kernel, "__qualname__", type(kernel).__name__))
        return compile_kernel(kernel, *args, **kwargs)

    cute.compile = compile_and_record
    try:
        yield compiled
    finally:
        cute.compile = compile_kernel


def _no_compile_after_warmup(env: dict[str, str], world_size: int, port: int | None):
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        with _compiled_kernels() as warmup:
            layer = make_layer(0, device, RandomExperts(1000, device))
        mega_moe = mega_moe_of(layer)
        workspace = get_workspace(get_ep_group().device_group, CAPACITY, device)
        x, logits = _inputs("uniform", workspace.cap, rank, device)
        out = torch.empty_like(x)
        with _compiled_kernels() as swept:
            for hint in _sweep_hints(workspace):
                mega_moe.route(x[:hint], logits[:hint], out[:hint], hint)
            torch.accelerator.synchronize()
        failures = [f"rank {rank}: compiled {name} after the warmup" for name in swept]
        if not warmup:
            failures.append(f"rank {rank}: the warmup compiled no kernel")
        if not torch.isfinite(out).all():
            failures.append(f"rank {rank}: non-finite output at the capacity")
        kernels = [None] * world_size
        torch.distributed.all_gather_object(kernels, sorted(warmup))
        if any(k != kernels[0] for k in kernels):
            failures.append(f"rank {rank}: the ranks compiled different kernels")
        _assert_on_every_rank(failures)


def _stress_hints(workspace) -> list[int]:
    tuning = workspace.tuning
    tc = tuning.tc_max
    hints = {
        *(1, 8, 16, 17, 64, 65, 128, tc, tc + 1, 300, 513, 700, 1100),
        tuning.small_dispatch + 1,
        2600,
        tuning.chunked_min + 7,
        tuning.stream_min + 3,
    }
    return sorted(h for h in hints if h <= min(workspace.cap, 7000))


def _race_stress(
    env: dict[str, str], world_size: int, port: int | None, replays: int, graphs: int
):
    """`graphs` CUDA graphs of 3 back-to-back steps with random hints; in each
    one rank runs a chain of 0-16 element-wise kernels (up to ~80 us) before
    one step, on its stream (the rank enters the step late) or on a second
    stream (the rank's kernels of the step slow down at random points). Every
    row, written into a NaN-filled output, must stay within the run-to-run
    bound of the same step run alone and synchronized."""
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layer = make_layer(0, device, RandomExperts(1000, device))
        mega_moe = mega_moe_of(layer)
        workspace = get_workspace(get_ep_group().device_group, CAPACITY, device)
        rng = random.Random(20261129)
        hints = _stress_hints(workspace)
        steps, expected, norms = {}, {}, {}
        for hint in hints:
            kind = ("uniform", "skewed")[hint % 2]
            m = _tokens_per_rank(hint, world_size)[rank]
            x, logits = _inputs(kind, m, 1299709 * rank + hint, device)
            steps[hint] = (x, logits, torch.empty_like(x))
            mega_moe.route(*steps[hint], num_tokens_hint=hint)
            torch.accelerator.synchronize()
            torch.distributed.barrier()
            expected[hint] = steps[hint][-1].clone()
            norms[hint] = expected[hint].float().norm(dim=1).clamp_min(1e-30)

        busy = torch.zeros(1 << 22, device=device)
        side = torch.cuda.Stream(device)
        bad = torch.zeros(graphs, dtype=torch.int64, device=device)
        pool = torch.cuda.graph_pool_handle()
        captured = []
        for index in range(graphs):
            sequence = [rng.choice(hints) for _ in range(3)]
            delayed_rank = rng.randrange(world_size)
            delayed_step = rng.randrange(3)
            beside = rng.random() < 0.5
            kernels = rng.choice((0, 1, 4, 16))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                main = torch.cuda.current_stream()
                delayed = rank == delayed_rank and kernels > 0
                for step, hint in enumerate(sequence):
                    if delayed and step == delayed_step:
                        if beside:
                            side.wait_stream(main)
                        with torch.cuda.stream(side if beside else main):
                            for _ in range(kernels):
                                busy.add_(1.0)
                    out = steps[hint][-1]
                    out.fill_(float("nan"))
                    mega_moe.route(*steps[hint], num_tokens_hint=hint)
                    error = (out.float() - expected[hint].float()).norm(dim=1)
                    bad[index] += (~(error <= TAU_PAIR * norms[hint])).sum()
                if delayed and beside:
                    main.wait_stream(side)
            captured.append(graph)
        torch.distributed.barrier()
        for _ in range(replays):
            captured[rng.randrange(graphs)].replay()
        torch.accelerator.synchronize()
        torch.distributed.all_reduce(bad)
        failures = [f"graph {i}: {int(n)} bad rows" for i, n in enumerate(bad) if n]
        _assert_on_every_rank(failures)


# (epoch, how far the flags that only some calls set lag the first step's
# target): the epoch crosses 2^31, then 2^32, and steps 2 and 3 (the chunked
# combine and the streaming dispatch) see a lag of up to 2^31, the largest a
# signed 32-bit difference orders, then above it.
_EPOCH_SEEDS = (((1 << 31) - 2, (1 << 31) - 2), ((1 << 32) - 2, (1 << 31) + 1))
# about 1 ms: the step's other ranks wait for the late one
_LATE_CYCLES = 1 << 21


def _epoch_words(workspace) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """int64 views of the epoch and the counters every call bumps, and of the
    flags that only some calls set."""
    sl, ll, n = workspace.sl, workspace.ll, workspace.geo.num_ranks
    lws = workspace.lws.view(torch.int64)

    def words(offset: int, count: int) -> torch.Tensor:
        return workspace.buf[offset : offset + 8 * count].view(torch.int64)

    every = [lws[ll.epoch // 8 :][:1], words(sl.disp_cnt, n), words(sl.comb_cnt, n)]
    some = [
        lws[ll.tables_ready // 8 :][:1],
        words(sl.rout_flag, n),
        words(sl.chunk_flag, MAX_CHUNKS * n),
        words(sl.grp_flag, MAX_GROUPS * n),
    ]
    return every, some


def _seed_epoch(workspace, epoch: int, lag: int) -> int:
    """With every rank idle: the epoch and the counters every call bumps to
    `epoch` (plus 1 to keep the epoch's parity: the parity sets alternate),
    the flags that only some calls set `lag` below the next call's target,
    and TcGemm's last tag to `epoch + 1`, so that its next one crosses 2^31
    or 2^32, with no job flag set. Returns the epoch."""
    torch.accelerator.synchronize()
    torch.distributed.barrier()
    every, some = _epoch_words(workspace)
    workspace.tc_flags.view(torch.int64)[:1].fill_(epoch + 1)
    workspace.tc_job_flags.zero_()
    epoch += (int(every[0]) - epoch) % 2
    for words in every:
        words.fill_(epoch)
    for words in some:
        words.fill_(epoch + 1 - lag)
    torch.accelerator.synchronize()
    torch.distributed.barrier()
    return epoch


def _epoch_wraparound(env: dict[str, str], world_size: int, port: int | None):
    """From each seed of `_EPOCH_SEEDS`: a small batch, the chunked combine,
    then the streaming dispatch (where the EP size has it), a different rank
    late in each step. Every row must be within the float64 bound and the
    epoch and the counters must advance by one per step."""
    with dep_rank(env, port, CAPACITY):
        rank = torch.distributed.get_rank()
        device = torch.device("cuda", torch.accelerator.current_device_index())
        experts = RandomExperts(1000, device)
        layer = make_layer(0, device, experts)
        mega_moe = mega_moe_of(layer)
        reference = Float64Reference(experts, layer)
        stock = make_flashinfer_reference(layer)
        workspace = get_workspace(get_ep_group().device_group, CAPACITY, device)
        tuning = workspace.tuning
        hints = [1, tuning.chunked_min, tuning.stream_min]
        hints = [hint for hint in hints if hint <= workspace.cap]
        failures: list[str] = []
        for seed, lag in _EPOCH_SEEDS:
            epoch = _seed_epoch(workspace, seed, lag)
            for step, hint in enumerate(hints):
                m = _tokens_per_rank(hint, world_size)[rank]
                x, logits = _inputs("uniform", m, 7919 * rank + epoch + step, device)
                out = torch.empty_like(x)
                if rank == step % world_size:
                    torch.cuda._sleep(_LATE_CYCLES)
                mega_moe.route(x, logits, out, num_tokens_hint=hint)
                torch.accelerator.synchronize()
                case = f"rank {rank} epoch {epoch + step} hint {hint}"
                failures += _compare(case, out, x, logits, reference, stock)
            every, _ = _epoch_words(workspace)
            if any((words != epoch + len(hints)).any() for words in every):
                failures.append(f"rank {rank}: epoch or counters off after {seed}")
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
def test_width_sweep_dep2_direct_and_streaming():
    """FC2's direct writes and the streaming dispatch, which DEP2 (the EP size
    of the required CI) does not run, at DEP4's switch points on DEP2."""
    _run(_width_sweep, 2, {"DIRECT_MIN": 513, "STREAM_MIN": 6400})


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_no_compile_after_warmup(ep: int):
    """A step at and around every kernel-variant boundary runs on kernels
    compiled by the warmup, so no CUDA graph capture or serving step
    compiles."""
    _run(_no_compile_after_warmup, ep)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_race_stress(ep: int):
    """No late or slow rank corrupts another step: 3000 replays, CI-sized."""
    _run(_race_stress, ep, 3000, 48)


@pytest.mark.optional
@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_race_stress_100k(ep: int):
    """The long version of `test_race_stress` (`--optional`)."""
    _run(_race_stress, ep, 100_000, 192)


@requires_sm100
@pytest.mark.parametrize("ep", EP_SIZES)
def test_epoch_wraparound(ep: int):
    """Flags that only some variants set, 2^31 calls old and older, and
    TcGemm's job flags that no call set end no wait early while the epoch and
    TcGemm's tag cross 2^31 and 2^32."""
    _run(_epoch_wraparound, ep)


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
