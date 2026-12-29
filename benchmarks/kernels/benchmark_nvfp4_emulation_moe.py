# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tune or compare ROCm NVFP4 MoE emulation.

Use synthetic inputs with explicit dimensions or load real compressed-tensors
or ModelOpt NVFP4 weights with separate gate, up, and down tensors per expert.

This is a per-TP-shard benchmark: it times the routed experts (including
alignment, activation QDQ, and the local top-k sum), not routing, shared
experts, or TP communication. Tuning distributes token counts across the
visible GPUs, with one copy of the same TP shard per worker.

On gfx1201, --compare-flydsl compares the existing per-token NVFP4 emulation
benchmark to the opt-in FlyDSL backend on identical weights and routes.
The latter uses FP8 activations, so output equality is not expected.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import statistics
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import regex as re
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


def shard_width(intermediate: int, tp_size: int) -> int:
    width, remainder = divmod(intermediate, tp_size)
    if remainder or width <= 0 or width % 16:
        raise ValueError("TP-sharded intermediate width must be divisible by 16")
    return width


def load_layer(model: Path, layer: int, rank: int, tp_size: int):
    """Read a TP shard from an NVFP4 checkpoint with per-expert tensors."""
    index_path = model / "model.safetensors.index.json"
    with ExitStack() as stack:
        files = {}
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())["weight_map"]
        else:
            name = "model.safetensors"
            handle = stack.enter_context(safe_open(model / name, framework="pt"))
            files[name] = handle
            weight_map = dict.fromkeys(handle.keys(), name)

        def source(key):
            shard = weight_map[key]
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(model / shard, framework="pt")
                )
            return files[shard]

        pattern = re.compile(
            rf"(.+\.layers\.{layer}\..+)\.experts\.(\d+)\."
            r"(w1|gate_proj)\.(weight_packed|weight)"
        )
        matches = []
        for key in weight_map:
            if match := pattern.fullmatch(key):
                prefix, expert, proj, weight_kind = match.groups()
                scale_kind = (
                    "weight_global_scale"
                    if weight_kind == "weight_packed"
                    else "weight_scale_2"
                )
                stem = f"{prefix}.experts.{expert}.{proj}"
                if f"{stem}.{scale_kind}" in weight_map:
                    matches.append((prefix, expert, proj, weight_kind, scale_kind))
        layers = {(prefix, proj, w, s) for prefix, _, proj, w, s in matches}
        if len(layers) != 1:
            raise ValueError(
                f"Expected one per-expert NVFP4 MoE in layer {layer}; found {layers}. "
                "Check --layer or use synthetic dimensions instead."
            )
        ((prefix, gate_proj, weight_kind, scale_kind),) = layers
        experts = sorted(int(expert) for _, expert, _, _, _ in matches)
        up, down = ("w3", "w2") if gate_proj == "w1" else ("up_proj", "down_proj")

        def key_for(expert, proj, kind):
            return f"{prefix}.experts.{expert}.{proj}.{kind}"

        def shape(proj, kind):
            key = key_for(experts[0], proj, kind)
            return source(key).get_slice(key).get_shape()

        intermediate = shape(gate_proj, weight_kind)[0]
        hidden, packed_columns = shape(down, weight_kind)
        if intermediate % packed_columns:
            raise ValueError("Unsupported padded NVFP4 checkpoint format")
        width = shard_width(intermediate, tp_size)
        start, end = rank * width, (rank + 1) * width
        values_per_packed_column = intermediate // packed_columns

        def read_expert(expert, proj, kind):
            key = key_for(expert, proj, kind)
            shard = source(key)
            if kind == scale_kind:
                return shard.get_tensor(key).reshape(())
            view = shard.get_slice(key)
            if proj != down:
                return view[start:end, :]
            pack = values_per_packed_column if kind == weight_kind else 16
            if width % pack:
                raise ValueError("TP shard splits a packed weight or scale group")
            return view[:, start // pack : end // pack]

        bundles = []
        for projections in ((gate_proj, up), (down,)):
            tensors = []
            for kind in (weight_kind, "weight_scale", scale_kind):
                parts = []
                for expert in experts:
                    p = [read_expert(expert, proj, kind) for proj in projections]
                    if kind == scale_kind:
                        if len(p) == 2 and not torch.equal(*p):
                            raise ValueError("FC1 gate and up global scales differ")
                        parts.append(p[0])
                    else:
                        parts.append(torch.cat(p, dim=0))
                tensors.append(torch.stack(parts).cuda())
            packed, scale, global_scale = tensors
            # Compressed-tensors stores the encode multiplier; ModelOpt
            # already stores the decode multiplier.
            global_scale = global_scale.float()
            if scale_kind == "weight_global_scale":
                global_scale = global_scale.reciprocal()
            bundles.append((packed.view(torch.uint8), scale, global_scale))

        def get_optional(suffix):
            key = f"{prefix}.{suffix}"
            if key in weight_map:
                return source(key).get_tensor(key).cuda().float()
            return None

        # Gate rows are indexed by expert ID. With sparse IDs, use synthetic
        # routing rather than mistake a gate's row index for a loaded expert.
        gate = (
            get_optional("gate.weight")
            if experts == list(range(len(experts)))
            else None
        )
        bias = get_optional("e_score_correction_bias") if gate is not None else None
    return bundles, gate, bias, len(experts), hidden, width


def synthetic_weights(num_experts: int, hidden: int, width: int):
    def weight(n, k):
        w = torch.randint(
            256, (num_experts, n, k // 2), device="cuda", dtype=torch.uint8
        )
        s = (torch.rand((num_experts, n, k // 16), device="cuda") + 0.125).to(
            torch.float8_e4m3fn
        )
        g = torch.full((num_experts,), 0.125, device="cuda", dtype=torch.float32)
        return w, s, g

    return weight(2 * width, hidden), weight(hidden, width)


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
    seed = {**seed, "BLOCK_SIZE_M": bm}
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
            "USE_GFX950_FP4_CVT": seed["USE_GFX950_FP4_CVT"],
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
    from vllm.platforms.rocm import on_gfx950, on_gfx1201

    if args.compare_flydsl:
        if not on_gfx1201():
            raise RuntimeError("--compare-flydsl requires ROCm gfx1201")
    elif not on_gfx950():
        raise RuntimeError("This benchmark requires ROCm gfx950")
    torch.manual_seed(args.seed)
    config = {}
    gate = bias = None
    if args.model is not None:
        model_config = json.loads((args.model / "config.json").read_text())
        config = model_config.get("text_config", model_config)
        bundles, gate, bias, num_experts, hidden, width = load_layer(
            args.model, args.layer, args.rank, args.tp_size
        )
    else:
        num_experts, hidden = args.num_experts, args.hidden_size
        width = shard_width(args.intermediate_size, args.tp_size)
        bundles = synthetic_weights(num_experts, hidden, width)
    if hidden <= 0 or hidden % 16:
        raise ValueError("Hidden size must be divisible by 16")
    top_k = (
        args.top_k
        or config.get("num_experts_per_tok")
        or config.get("num_experts_per_token")
    )
    if top_k is None or not 0 < top_k <= num_experts:
        raise ValueError("Pass --top-k between 1 and the number of experts")
    (w1, s1, g1), (w2, s2, g2) = bundles
    limit, alpha, beta = config.get("swiglu_limit"), config.get("swiglu_alpha"), 1.0
    activation = (
        MoEActivation.SWIGLUOAI_UNINTERLEAVE
        if limit is not None and alpha is not None
        else MoEActivation.SILU
    )
    if gate is not None and gate.shape != (num_experts, hidden):
        raise ValueError("Checkpoint gate dimensions do not match the expert weights")
    scoring = config.get("scoring_func", "sigmoid" if bias is not None else "softmax")
    if scoring not in ("sigmoid", "softmax"):
        raise ValueError(f"Unsupported router scoring function {scoring!r}")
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

    flydsl = None
    if args.compare_flydsl:
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
            make_nvfp4_moe_quant_config,
            select_nvfp4_moe_backend,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kNvfp4Dynamic,
            kNvfp4Static,
        )

        # The tuner uses a placeholder beta of 1.0. Forward only the actual
        # checkpoint overrides to the capability checks.
        requested = replace(
            moe, moe_backend="flydsl", swiglu_beta=config.get("swiglu_beta")
        )
        backend, cls = select_nvfp4_moe_backend(requested, kNvfp4Static, kNvfp4Dynamic)
        quant = make_nvfp4_moe_quant_config(backend, s1, s2, g1, g2, a_scale, a_scale)
        flydsl = cls(requested, quant)

    def benchmark_batch(m: int) -> dict[str, Config]:
        torch.manual_seed(args.seed)
        x = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)
        logits = (
            torch.randn(m, num_experts, device=x.device)
            if gate is None
            else x.float() @ gate.T
        )
        scores = logits.sigmoid() if scoring == "sigmoid" else logits.softmax(dim=-1)
        selection_scores = scores if bias is None else scores + bias
        ids = selection_scores.topk(top_k, sorted=False).indices.int().contiguous()
        weights = scores.gather(1, ids.long())
        if config.get("norm_topk_prob", True):
            weights = weights / weights.sum(1, keepdim=True)
        weights = weights * config.get("routed_scaling_factor", 1.0)
        out = torch.empty_like(x)
        workspace13 = torch.empty(m * top_k * width, device="cuda", dtype=x.dtype)
        size = m * top_k * max(hidden, 2 * width)
        if flydsl is not None:
            _, (scratch,), _ = flydsl.workspace_shapes(
                m, 2 * width, hidden, top_k, num_experts, num_experts, None, activation
            )
            size = max(size, scratch)
        workspace2 = torch.empty(size, device="cuda", dtype=x.dtype)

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

        def compare(candidate):
            times = [[], []]
            arms = (baseline, candidate)
            for i in range(4):
                for arm in (i % 2, 1 - i % 2):
                    times[arm].append(benchmark_us(partial(run, arms[arm]), repeats=40))
            base_us, tuned_us = map(statistics.median, times)
            return {
                "m": m,
                "gpu": gpu_id,
                "rank": args.rank,
                "baseline_us": round(base_us, 2),
                "tuned_us": round(tuned_us, 2),
                "speedup": round(base_us / tuned_us, 3),
            }

        if flydsl is not None:
            run(flydsl)
            ref = reference.view(x.dtype).float()
            if not torch.isfinite(out).all() or not torch.isfinite(ref).all():
                raise RuntimeError(f"Non-finite output at M={m}")
            # Measures the effect of changing activation precision. Correctness
            # against a matching FP8 reference is checked in the kernel tests.
            delta = (out.float() - ref).norm() / ref.norm().clamp_min(1e-12)
            result = compare(flydsl)
            result["flydsl_us"] = result.pop("tuned_us")
            result["relative_l2_vs_emulation"] = delta.item()
            print(json.dumps(result), flush=True)
            return {}

        tuned.configs = None
        seed = tuned._get_gemm_configs(w1, w2, x.dtype, m, top_k)
        # Tune hardware decode last so its config is exported as before.
        for use_fp4_cvt in (False, True) if args.tune else (True,):
            if args.tune:
                fc1, fc2 = seed
                arm_seed = (
                    {**fc1, "USE_GFX950_FP4_CVT": use_fp4_cvt},
                    {**fc2, "USE_GFX950_FP4_CVT": use_fp4_cvt},
                )
                tuned.configs = tune(m, arm_seed, tuned, run, matches)
            run(tuned)
            equal = matches()
            if not equal:
                raise RuntimeError(f"Non-bitwise result at M={m}, TP rank {args.rank}")
            result = compare(tuned)
            result["bitwise_equal"] = equal
            if args.tune:
                result["use_gfx950_fp4_cvt"] = use_fp4_cvt
            print(json.dumps(result), flush=True)
        pair = tuned.configs or seed
        return {
            stage: {k: v for k, v in cfg.items() if k != "USE_GFX950_FP4_CVT"}
            for stage, cfg in zip(("fc1", "fc2"), pair, strict=True)
        }

    return {m: benchmark_batch(m) for m in batch_sizes}


def main(args: argparse.Namespace) -> None:
    if not current_platform.is_rocm():
        raise SystemExit("This benchmark requires ROCm")
    if args.compare_flydsl and (args.tune or args.output is not None):
        raise SystemExit("--compare-flydsl cannot be used with --tune or --output")
    if not 0 <= args.rank < args.tp_size:
        raise SystemExit("--rank must be in [0, --tp-size)")
    if any(m <= 0 for m in args.batch_sizes):
        raise SystemExit("--batch-sizes must be positive")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise SystemExit("--batch-sizes must not contain duplicates")
    synthetic_dims = (args.num_experts, args.hidden_size, args.intermediate_size)
    if args.model is None:
        if any(v is None or v <= 0 for v in (*synthetic_dims, args.top_k)):
            raise SystemExit(
                "Synthetic mode needs --num-experts, --hidden-size, "
                "--intermediate-size and --top-k"
            )
    elif any(v is not None for v in synthetic_dims):
        raise SystemExit("Do not combine --model with synthetic dimensions")
    if args.top_k is not None and args.top_k <= 0:
        raise SystemExit("--top-k must be positive")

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
    parser.add_argument("--model", type=Path, help="Local per-expert NVFP4 checkpoint")
    parser.add_argument(
        "--layer", type=int, default=3, help="MoE layer in the checkpoint"
    )
    parser.add_argument(
        "--num-experts", type=int, help="Expert count for synthetic mode"
    )
    parser.add_argument(
        "--hidden-size", type=int, help="Hidden width for synthetic mode"
    )
    parser.add_argument(
        "--intermediate-size",
        type=int,
        help="Unsharded expert width for synthetic mode",
    )
    parser.add_argument(
        "--top-k", type=int, help="Experts per token; inferred for checkpoint mode"
    )
    parser.add_argument("--tp-size", type=int, default=1)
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
    parser.add_argument(
        "--compare-flydsl",
        action="store_true",
        help="Compare per-token NVFP4 emulation and FP8 FlyDSL experts on gfx1201",
    )
    main(parser.parse_args())
