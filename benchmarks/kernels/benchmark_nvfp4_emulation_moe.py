# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune or compare the ROCm NVFP4 emulation MoE using a real MiniMax layer.

This is a per-TP-shard benchmark: it times the routed experts (including
alignment, activation QDQ, and the local top-k sum), not routing, shared
experts, or TP communication. Tuning distributes token counts across the
visible GPUs, with one copy of the same TP shard per worker.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import statistics
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from utils import Bench, CudaGraphBenchParams

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

Config = dict[str, Any]
ConfigPair = tuple[Config, Config]


def load_layer(model: Path, prefix: str, experts: int, width: int, rank: int):
    """Read only the selected layer and TP slice, in the emulation layout."""
    index = json.loads((model / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    start, end = rank * width, (rank + 1) * width
    with ExitStack() as stack:
        files = {}

        def source(key):
            shard = weight_map[key]
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(model / shard, framework="pt")
                )
            return files[shard]

        def read_expert(expert, proj, kind):
            key = f"{prefix}.experts.{expert}.{proj}.{kind}"
            shard = source(key)
            if kind == "weight_global_scale":
                return shard.get_tensor(key).reshape(())
            view = shard.get_slice(key)
            if proj != "w2":
                return view[start:end, :]
            pack = 2 if kind == "weight_packed" else 16
            return view[:, start // pack : end // pack]

        bundles = []
        for projections in (("w1", "w3"), ("w2",)):
            tensors = []
            for kind in ("weight_packed", "weight_scale", "weight_global_scale"):
                parts = []
                for expert in range(experts):
                    p = [read_expert(expert, proj, kind) for proj in projections]
                    if kind == "weight_global_scale":
                        if len(p) == 2 and not torch.equal(*p):
                            raise ValueError("FC1 gate and up global scales differ")
                        parts.append(p[0])
                    else:
                        parts.append(torch.cat(p, dim=0))
                tensors.append(torch.stack(parts).cuda())
            packed, scale, encode_scale = tensors
            bundles.append(
                (packed.view(torch.uint8), scale, 1.0 / encode_scale.float())
            )

        gate_key = f"{prefix}.gate.weight"
        bias_key = f"{prefix}.e_score_correction_bias"
        gate = source(gate_key).get_tensor(gate_key).cuda().float()
        bias = source(bias_key).get_tensor(bias_key).cuda().float()
    return bundles, gate, bias


class ConfiguredExperts(Nvfp4QuantizationEmulationTritonExperts):
    configs: ConfigPair | None = None

    def _get_gemm_configs(self, *args, **kwargs) -> ConfigPair:
        if self.configs is not None:
            return self.configs
        return super()._get_gemm_configs(*args, **kwargs)


def benchmark_us(fn: Callable[[], None], repeats: int = 20, samples: int = 5) -> float:
    graph = Bench(CudaGraphBenchParams(repeats), "NVFP4 MoE", "", "", fn).g
    assert graph is not None
    graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    timings = []
    for _ in range(samples):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) * 1000 / repeats)
    return statistics.median(timings)


def candidates(m: int, stage: int, bm: int, seed: Config) -> Iterator[Config]:
    """Narrow the standard ROCm MoE space for packed K16 weight scales."""
    seed = {**seed, "BLOCK_SIZE_M": bm, "USE_GFX950_FP4_CVT": True}
    yield seed
    ns = (16, 32, 64) if m <= 8 else (32, 64, 128)
    ks = (32, 64, 128, 256) if stage == 0 else (32, 64, 128)
    warps = (1, 2, 4) if bm <= 32 else (2, 4)
    for bn, bk, w in itertools.product(ns, ks, warps):
        if not 256 * w <= bn * bk <= 8192 * w:
            continue
        yield {
            "BLOCK_SIZE_M": bm,
            "BLOCK_SIZE_N": bn,
            "BLOCK_SIZE_K": bk,
            "GROUP_SIZE_M": 1,
            "num_warps": w,
            "num_stages": 2,
            "matrix_instr_nonkdim": 16,
            "USE_GFX950_FP4_CVT": True,
            "COMPACT_SCALE_LOAD": seed.get("COMPACT_SCALE_LOAD", False),
        }


def tune(
    m: int,
    seed: ConfigPair,
    experts: ConfiguredExperts,
    run: Callable[[ConfiguredExperts], None],
    matches: Callable[[], bool],
) -> ConfigPair:
    """Sweep each GEMM in turn with a shared routing block size."""
    block_sizes = (16,) if m <= 32 else (16, 32, 64)
    seen = {}

    def score(pair: ConfigPair) -> float:
        key = json.dumps(pair, sort_keys=True)
        if key not in seen:
            experts.configs = pair
            try:
                run(experts)
                seen[key] = (
                    benchmark_us(lambda: run(experts), repeats=12, samples=3)
                    if matches()
                    else float("inf")
                )
            except triton.runtime.errors.OutOfResources:
                seen[key] = float("inf")
        return seen[key]

    finalists = [seed]
    for bm in block_sizes:
        first, second = ({**cfg, "BLOCK_SIZE_M": bm} for cfg in seed)
        if bm >= 64:
            first["num_warps"] = max(2, first.get("num_warps", 4))
            second["num_warps"] = max(2, second.get("num_warps", 4))
        first = min(candidates(m, 0, bm, first), key=lambda c: score((c, second)))
        second = min(candidates(m, 1, bm, second), key=lambda c: score((first, c)))
        for stage in (0, 1):
            base = (first, second)[stage]
            variants = (
                {
                    **base,
                    "COMPACT_SCALE_LOAD": compact,
                    "num_stages": stages,
                    "waves_per_eu": waves,
                }
                for compact, stages, waves in itertools.product(
                    (False, True), (1, 2, 3), (0, 1, 3)
                )
            )
            if stage == 0:
                first = min(
                    itertools.chain((first,), variants),
                    key=lambda c: score((c, second)),
                )
            else:
                second = min(
                    itertools.chain((second,), variants),
                    key=lambda c: score((first, c)),
                )
        finalists.append((first, second))
    return min(finalists, key=score)


@torch.inference_mode()
def benchmark_on_gpu(
    args: argparse.Namespace, gpu_id: int, batch_sizes: list[int]
) -> dict[int, dict[str, Config]]:
    torch.accelerator.set_device_index(gpu_id)
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        raise RuntimeError("This benchmark requires ROCm gfx950")
    config = json.loads((args.model / "config.json").read_text())["text_config"]
    hidden = config["hidden_size"]
    num_experts = config["num_local_experts"]
    top_k = config["num_experts_per_tok"]
    width, remainder = divmod(config["intermediate_size"], args.tp_size)
    if remainder or width % 16:
        raise SystemExit("TP-sharded intermediate width must be divisible by 16")
    prefix = f"language_model.model.layers.{args.layer}.block_sparse_moe"
    bundles, gate, bias = load_layer(args.model, prefix, num_experts, width, args.rank)
    (w1, s1, g1), (w2, s2, g2) = bundles
    activation = MoEActivation.SWIGLUOAI_UNINTERLEAVE
    limit, alpha, beta = config["swiglu_limit"], config["swiglu_alpha"], 1.0
    moe = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=width,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=activation,
        device="cuda",
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        swiglu_limit=limit,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
    )
    a_scale = torch.ones((), device="cuda", dtype=torch.float32)

    def make_experts():
        quant = nvfp4_moe_quant_config(
            g1,
            g2,
            a_scale,
            a_scale,
            s1,
            s2,
            is_scale_swizzled=False,
            gemm1_alpha=alpha,
            gemm1_beta=beta,
            gemm1_clamp_limit=limit,
        )
        return ConfiguredExperts(moe, quant, per_token_activation=True)

    baseline, tuned = make_experts(), make_experts()
    # Recover the original software decode and generic launch settings.
    baseline.use_gfx950_fp4_cvt = False

    def benchmark_batch(m: int) -> dict[str, Config]:
        torch.manual_seed(args.seed)
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        scores = (x.float() @ gate.T).sigmoid()
        ids = (scores + bias).topk(top_k, sorted=False).indices.int().contiguous()
        weights = scores.gather(1, ids.long())
        weights = config["routed_scaling_factor"] * (
            weights / weights.sum(1, keepdim=True)
        )
        out = torch.empty_like(x)
        workspace13 = torch.empty(m * top_k * width, device="cuda", dtype=x.dtype)
        workspace2 = torch.empty(
            m * top_k * max(hidden, 2 * width), device="cuda", dtype=x.dtype
        )

        def run(experts):
            experts.apply(
                out,
                x,
                w1,
                w2,
                weights,
                ids,
                activation,
                num_experts,
                expert_map=None,
                a1q_scale=None,
                a2_scale=None,
                workspace13=workspace13,
                workspace2=workspace2,
                expert_tokens_meta=None,
                apply_router_weight_on_input=False,
            )

        run(baseline)
        reference = out.clone().view(torch.int16)

        def matches():
            return torch.equal(reference, out.view(torch.int16))

        tuned.configs = None
        seed = tuned._get_gemm_configs(w1, w2, x.dtype, m, top_k)
        if args.tune:
            tuned.configs = tune(m, seed, tuned, run, matches)
        run(tuned)
        equal = matches()
        if not equal:
            raise RuntimeError(f"Non-bitwise result at M={m}, TP rank {args.rank}")
        times = [[], []]
        arms = (baseline, tuned)
        for i in range(4):
            for arm in (i % 2, 1 - i % 2):
                times[arm].append(benchmark_us(partial(run, arms[arm]), repeats=40))
        base_us, tuned_us = map(statistics.median, times)
        result = {
            "m": m,
            "gpu": gpu_id,
            "rank": args.rank,
            "baseline_us": round(base_us, 2),
            "tuned_us": round(tuned_us, 2),
            "speedup": round(base_us / tuned_us, 3),
            "bitwise_equal": equal,
        }
        print(json.dumps(result), flush=True)
        pair = tuned.configs or seed
        return {
            stage: {k: v for k, v in cfg.items() if k != "USE_GFX950_FP4_CVT"}
            for stage, cfg in zip(("fc1", "fc2"), pair, strict=True)
        }

    return {m: benchmark_batch(m) for m in batch_sizes}


def main(args: argparse.Namespace) -> None:
    if not current_platform.is_rocm():
        raise SystemExit("This benchmark requires ROCm gfx950")
    if not 0 <= args.rank < args.tp_size:
        raise SystemExit("--rank must be in [0, --tp-size)")
    if any(m <= 0 for m in args.batch_sizes):
        raise SystemExit("--batch-sizes must be positive")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise SystemExit("--batch-sizes must not contain duplicates")

    visible_gpus = torch.accelerator.device_count()
    if not visible_gpus:
        raise SystemExit("No visible GPUs")
    num_gpus = args.num_gpus
    if num_gpus is None:
        num_gpus = visible_gpus if args.tune else 1
    if not 1 <= num_gpus <= visible_gpus:
        raise SystemExit(f"--num-gpus must be in [1, {visible_gpus}]")
    num_gpus = min(num_gpus, len(args.batch_sizes))

    if num_gpus == 1:
        configs = benchmark_on_gpu(args, 0, args.batch_sizes)
    else:
        # As in the block-FP8 tuner, load one problem per GPU and split M.
        # Start with the largest shapes to spread the more expensive searches.
        shapes = sorted(args.batch_sizes, reverse=True)
        batches = [shapes[i::num_gpus] for i in range(num_gpus)]
        for gpu_id, batch_sizes in enumerate(batches):
            print(f"GPU {gpu_id}: M={batch_sizes}", flush=True)
        configs = {}
        with ProcessPoolExecutor(
            max_workers=num_gpus, mp_context=mp.get_context("spawn")
        ) as executor:
            futures = [
                executor.submit(benchmark_on_gpu, args, gpu_id, batch_sizes)
                for gpu_id, batch_sizes in enumerate(batches)
            ]
            for future in futures:
                configs.update(future.result())

    if args.output is not None:
        output_configs = {"triton_version": triton.__version__}
        output_configs.update((str(m), configs[m]) for m in sorted(configs))
        args.output.write_text(json.dumps(output_configs, indent=4) + "\n")
        print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tp-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--batch-sizes", type=int, nargs="+", required=True)
    parser.add_argument(
        "--num-gpus",
        type=int,
        help="Number of visible GPUs to use (default: all for tuning, one otherwise)",
    )
    parser.add_argument(
        "--tune", action="store_true", help="Search instead of using the saved configs"
    )
    parser.add_argument(
        "--output", type=Path, help="Write the selected configs as JSON"
    )
    main(parser.parse_args())
