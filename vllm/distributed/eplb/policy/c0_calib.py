# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
import statistics
import time
from dataclasses import replace

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_ep_group
from vllm.logger import init_logger
from vllm.model_executor.layers import fused_moe as moe
from vllm.model_executor.layers.fused_moe import deep_gemm_mega_moe as mega
from vllm.model_executor.layers.fused_moe import deep_gemm_utils as dgu
from vllm.model_executor.layers.fused_moe.runner import moe_runner_interface
from vllm.model_executor.layers.fused_moe.utils import _resize_cache
from vllm.platforms import current_platform
from vllm.utils import deep_gemm as dg

logger = init_logger(__name__)
_LARGE = (128, 160, 192, 256, 384, 512)
_N_REPS = 5
_DS_N, _DS_A = 32, (12, 16, 24, 32, 48)
_DS_Q_N, _DS_ROUTES = 48, (288, 1152, 2304)  # Rank 0 in B48, Half48, All48.


def fit_c0(active_pairs, large_pairs, local_experts) -> tuple[float, float, float]:
    a, active = zip(*active_pairs)
    c, large = zip(*large_pairs)
    s = statistics.linear_regression(a, active).slope
    q = statistics.linear_regression(c, [t / local_experts for t in large]).slope
    if not s > q > 0 or not math.isfinite(c0 := (s - q) / q):
        raise ValueError("Expected a positive, finite active-expert cost")
    return c0, s, q


def build_megamoe_routing(rank: int, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    # EP8, top-6. Vary active experts at 32 tokens, then rank 0 load at 48.
    a, g = (
        torch.arange(n * 6, device=device).view(n, 6) + rank * n * 6
        for n in (_DS_N, _DS_Q_N)
    )
    ids = [48 * (a % 8) + (a // 8) % active for active in _DS_A]
    pair = g // 2
    peer = 48 * (1 + pair % 7) + (pair // 7) % 48
    ids.append(48 * (g % 8) + (g // 8) % 48)
    ids.append(torch.where(g % 2 == 0, pair % 48, peer))
    ids.append(g % 48)
    weights = torch.full_like(g, 1 / 6, dtype=torch.float32)
    return [(row, weights[: len(row)]) for row in ids]


def _active(local):
    return sorted({max(1, local * i // 8) for i in (1, 2, 4, 6, 8)})


def _measure(run, layer, device, ep=None):
    before = torch.accelerator.memory_allocated(device)
    launch = scrub = start = warmup = None
    try:
        size, launch = run(layer, device) if ep is None else run(layer, device, ep)
        scrub = torch.zeros(256 << 20, dtype=torch.uint8, device=device)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

        def start(scrub=scrub):
            scrub.add_(1)
            if ep is not None:
                # One-byte NCCL barrier on the current stream, outside the events.
                dist.all_reduce(scrub[:1], dist.ReduceOp.MAX, group=ep.device_group)
            begin.record()

        warmup = start if ep is not None else lambda: None
        for i in list(range(size)) * 2:
            launch(i, warmup)

        times = torch.empty((2, size, _N_REPS), dtype=torch.float64, device="cpu")
        for sweep, order in enumerate((range(size), reversed(range(size)))):
            for i in order:
                samples = []
                for _ in range(_N_REPS):
                    launch(i, start)
                    end.record()
                    end.synchronize()
                    samples.append(begin.elapsed_time(end) * 1000)
                times[sweep, i] = times.new_tensor(samples)
    finally:
        del launch, scrub, start, warmup
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()
    rank = get_ep_group().rank_in_group
    logger.info("c0 rank=%d samples_us=%s", rank, times.tolist())
    return times, torch.accelerator.memory_allocated(device) - before


def _grouped_parts(layer):
    routed = experts = layer
    if isinstance(layer, moe_runner_interface.MoERunnerInterface):
        routed = getattr(layer, "routed_experts", layer)
        experts = getattr(layer._quant_method.moe_kernel, "fused_experts", None)
    if isinstance(experts, moe.TritonOrDeepGemmExperts):
        experts = experts.experts
    return routed, experts


def _prepare_grouped(layer, device):
    routed, experts = _grouped_parts(layer)
    w1, w2 = (routed.w13_weight, experts.w1_scale), (routed.w2_weight, experts.w2_scale)
    local, n, k = w1[0].shape
    base = dg.get_mk_alignment_for_contiguous_layout()[0]
    layouts = []
    for a, c in [(a, 1) for a in _active(local)] + [(local, c) for c in _LARGE]:
        _, align = dgu.compute_aligned_M_and_alignment(a * c, 1, local, base, None)
        stride = math.ceil(c / align) * align
        ends = [i * stride + c for i in range(a)] + [a * stride] * (local - a)
        layouts.append((a * stride, align, w1[0].new_tensor(ends, dtype=torch.int32)))

    rows = max(layout[0] for layout in layouts)
    row = (torch.arange(k, device=device) % 16 - 7.5) / 16
    x = row.to(torch.float8_e4m3fn).expand(rows, k).contiguous()
    scales = x.new_full((math.ceil(k / 512), rows), 0x7F7F7F7F, dtype=torch.int32)
    out = torch.empty((rows, max(n, k)), dtype=torch.bfloat16, device=device)
    quant = x.new_empty((rows, w2[0].size(2)))
    gemm = dg.m_grouped_fp8_gemm_nt_contiguous
    activation = experts.moe_config.activation

    def launch(i, start):
        m, align, ends = layouts[i]
        inp = x[:m], _resize_cache(scales, (scales.size(0), m)).T
        up, down = _resize_cache(out, (m, n)), _resize_cache(out, (m, k))
        with dg.mk_alignment_scope(align):
            start()
            gemm(inp, w1, up, ends, use_psum_layout=True)
            hidden = experts._act_mul_quant(up, quant[:m], activation, ends, align)
            gemm(hidden, w2, down, ends, use_psum_layout=True)

    return len(layouts), launch


def _prepare_megamoe(layer, device, ep):
    buf, fmt = layer.get_symm_buffer(create=False), layer.weight_format
    kernel = getattr(dg._import_deep_gemm(), fmt.kernel)
    routes = build_megamoe_routing(ep.rank_in_group, device)
    shape = (_DS_Q_N, layer.hidden_size)
    x = torch.full(shape, 0.25, dtype=torch.bfloat16, device=device)
    x[:, 1::2].neg_()
    y = torch.empty_like(x)
    kwargs = dict(layer._kernel_kwargs, fast_math=layer.fast_math)
    if layer.has_fused_shared_experts:
        kwargs["shared_l1_weights"] = layer._kernel_weights("shared_l1")
        kwargs["shared_l2_weights"] = layer._kernel_weights("shared_l2")
    kwargs.update(layer._post_expert_norm_kwargs())
    shared = layer.shared_spec and layer.shared_spec.scale_group_k

    def launch(i, start):
        ids, weights = routes[i]
        n = len(ids)
        if layer._block_m_from_mean_tokens:
            kwargs["num_tokens_for_block_m"] = n
        if layer._shared_takes_x_bf16:
            kwargs["x_bf16"] = x[:n]
        mega.prepare_megamoe_inputs(
            x[:n],
            weights,
            ids,
            buf.x[:n],
            buf.x_sf[:n] if fmt.hidden_quant is not None else None,
            buf.topk_idx[:n],
            buf.topk_weights[:n],
            shared_x_sf=buf.shared_l1_acts_sf if shared else None,
            shared_block_m=layer.get_block_m(n) if shared else None,
            hidden_quant=fmt.hidden_quant,
            eplb_state=None,
        )
        start()
        kernel(y[:n], layer.l1_weights, layer.l2_weights, buf, **kwargs)

    return len(routes), launch


def _backend(layer, ep):
    if isinstance(layer, mega.DeepGemmMegaMoEExperts):
        shape = ep.world_size, layer.num_local_experts, layer.top_k
        buf = layer.get_symm_buffer(create=False) if shape == (8, 48, 6) else None
        if buf and min(layer.max_num_tokens, buf.num_max_tokens_per_rank) >= _DS_Q_N:
            return None if layer.weight_format.uses_nvfp4_api else "megamoe"
    elif moe.HAS_TRITON:
        routed, experts = _grouped_parts(layer)
        if (
            isinstance(experts, moe.DeepGemmExperts)
            and current_platform.is_device_capability_family(100)
            and dg.DeepGemmQuantScaleFMT.from_oracle() == dg.DeepGemmQuantScaleFMT.UE8M0
            and routed.w13_weight.dtype == torch.float8_e4m3fn
            and experts.block_shape == [128, 128]
        ):
            return "grouped"
    return None


def calibrate_decode_c0(state, ms) -> None:
    started, ep = time.perf_counter(), get_ep_group()
    pd, layer = ms.adaptive_pd, ms.model.moe_layers[0]
    backend = _backend(layer, ep)
    ready = torch.tensor([backend == "grouped", backend == "megamoe"], device="cpu")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=ep.cpu_group)
    result = torch.tensor([0, pd.layer_c0[0], 0, 0], dtype=torch.float64, device="cpu")
    times, delta = None, 0
    if ready[1]:
        times, delta = _measure(_prepare_megamoe, layer, state.device, ep)
        dist.all_reduce(times, op=dist.ReduceOp.MAX, group=ep.cpu_group)
    elif ready[0] and ep.rank_in_group == 0:
        try:
            times, delta = _measure(_prepare_grouped, layer, state.device)
        except Exception:
            logger.warning("EPLB grouped probe failed", exc_info=True)
    if times is not None and ep.rank_in_group == 0:
        times = times.median(dim=2).values
        try:
            if ready[1]:
                rates = []
                for sweep, t in zip(("forward", "reverse"), times.tolist()):
                    load = statistics.linear_regression(_DS_A, t[:5]).slope
                    q = statistics.linear_regression(_DS_ROUTES, t[5:]).slope
                    fmt = "c0 %s load_us=%.4f q_us=%.5f delta_us=%.2f"
                    logger.info(fmt, sweep, load, q, t[-1] - t[5])
                    rates.append((load, q))
                if not all(0 < x < math.inf for row in rates for x in row):
                    raise ValueError
                load, q = map(statistics.mean, zip(*rates))
                fit = load / q, load, q
            else:
                local = ms.model.num_local_physical_experts
                avg, active = times.mean(0).tolist(), _active(local)
                fit = fit_c0(zip(active, avg), zip(_LARGE, avg[len(active) :]), local)
            result[:] = result.new_tensor([1, *fit])
        except ValueError:
            pass
    dist.broadcast(result, group=ep.cpu_group, group_src=0)
    ok, c0, s, q = result.tolist()
    if ok:
        ms.adaptive_pd = replace(pd, layer_c0=(c0,) * len(pd.layer_m), c0_source="live")
    load = s if ready[1] else s - q
    wall_ms = (time.perf_counter() - started) * 1000
    source = ms.adaptive_pd.c0_source
    msg = (
        "EPLB decode_c0_calib model=%s backend=%s source=%s c0=%.4f "
        "T_load_us=%.4f T_tok_us=%.5f wall_ms=%.1f delta_alloc_bytes=%d"
    )
    logger.info(msg, ms.model_name, backend, source, c0, load, q, wall_ms, delta)
