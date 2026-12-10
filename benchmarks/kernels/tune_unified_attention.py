# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Tune attention with graph replay and export device-specific JSON configs.

Generate attention workloads from model configuration and requested batches.
Measure candidates over shuffled rounds using graph replay. Replay counts adapt
to measured latency, with fewer calls captured per graph for slow candidates.

Select one config for workloads sharing a selection key. Minimize the largest
slowdown relative to each workload's best measured config, then prefer the
lowest geometric-mean latency ratio among candidates within the tolerance.

Run from this script's directory::

    python tune_unified_attention.py --model mistralai/Mixtral-8x7B-Instruct-v0.1 \
      --tp-size 2 --tune --save-dir configs

The script reads model configuration without loading weights and generates
synthetic attention tensors. Without explicit batch/length options or a workload
file, it uses ten batches: decode at batch sizes 1/8/32 and KV lengths 1024/8192,
single-sequence prefills of 2048/8192 tokens, one mixed decode/prefill batch, and
an eight-sequence verification batch with four query tokens and KV length 8192.
Each model window is tuned separately. Use `--batch-size`, `--query-len` and
`--kv-len` for uniform workload ranges. Model inputs default to QKV-sliced queries
and interleaved KV; use `--q-layout contiguous --kv-layout contiguous` for
separate contiguous tensors. Omit `--tune` to benchmark existing configs
from `--save-dir`. Control timing with `--num-rounds`, `--warmup-ms` and
`--rep-ms` (defaults: 3 rounds, 10 ms graph warmup and 50 ms measurement).

For variable-length batches, pass `--workloads workloads.json` with a JSON list::

    [
      [[1, 2048], [128, 1024], [512, 4096]],
      [[1, 512], [1, 8192]]
    ]

Each pair is [Q, KV]. The file replaces the sequence/batch range options;
model properties still come from `--model`. No file is needed for CLI inputs.

Use `--num-blocks 2048 32768` to repeat each workload with fixed KV-cache
pool sizes; the default sizes the pool from each batch's KV lengths.

Set `VLLM_TRITON_USE_TD=0` for pointer loads or `1` for tensor descriptors.
The default follows serving: tensor descriptors on XPU and pointer loads on
CUDA/HIP. Each run tunes one mode, with separate configs for TD and pointer loads.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.transformers_utils.config import get_config, get_hf_text_config
from vllm.triton_utils import triton
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.attention.ops import triton_unified_attention_config as runtime
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)

NUM_ROUNDS = 3
WARMUP_MS = 10
REP_MS = 50
SELECTION_TOLERANCE = 0.01


def config_id(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def candidate_configs(static, is_3d):
    """Generate candidates with BMG's accumulator and 3D GRF limits."""
    target = triton.runtime.driver.active.get_current_target()
    is_bmg = target.backend == "xpu" and target.arch.get("arch") == "bmg"
    grf_modes = ("default", "256") if target.backend == "xpu" else (None,)
    if is_bmg and is_3d:
        grf_modes = ("256",)
    padded_head_size = triton.next_power_of_2(static.head_size)
    return [
        {"block_m": m, "tile_size": t, "num_warps": w, "num_stages": s, "grf_mode": g}
        for m in (16, 32, 64, 128)
        for t in (16, 32, 64, 128)
        for w in (2, 4, 8, 16)
        if not is_bmg or m * padded_head_size * 4 // w <= 8192
        for s in (1, 2, 3)
        for g in grf_modes
    ]


def model_windows(config, override):
    """Return model or explicit window sizes; zero means full attention."""
    if override is not None:
        return list(dict.fromkeys(override))
    window = getattr(config, "sliding_window", None) or 0
    if (
        not getattr(config, "use_sliding_window", True)
        or getattr(config, "max_window_layers", None) == 0
    ):
        return [0]
    if not isinstance(window, int):
        raise ValueError(
            "Specify --sliding-window for models with non-scalar window settings"
        )
    layer_types = getattr(config, "layer_types", None)
    if layer_types:
        if set(layer_types) - {"full_attention", "sliding_attention"}:
            raise ValueError(
                "Model input currently supports full/sliding MHA and GQA layers"
            )
        return list(
            dict.fromkeys(
                window if kind == "sliding_attention" else 0 for kind in layer_types
            )
        )
    window_layers = getattr(config, "max_window_layers", None)
    if (
        window
        and window_layers is not None
        and window_layers < config.num_hidden_layers
    ):
        return [0, window]
    if window and getattr(config, "sliding_window_pattern", None):
        return [0, window]
    return [window]


def model_dimensions(config, tp_size):
    """Return per-GPU query heads, KV heads, and head size for tensor parallelism."""
    if getattr(config, "kv_lora_rank", None) is not None or getattr(
        config, "is_encoder_decoder", False
    ):
        raise ValueError(
            "Model input supports causal MHA/GQA, not MLA or encoder-decoder attention"
        )
    q_heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or (
        1 if getattr(config, "multi_query", False) else q_heads
    )
    head_size = getattr(config, "head_dim", None)
    if head_size is None:
        if config.hidden_size % q_heads:
            raise ValueError(
                "Without head_dim, hidden_size must be divisible by num_attention_heads"
            )
        head_size = config.hidden_size // q_heads
    if getattr(config, "global_head_dim", head_size) not in (None, head_size):
        raise ValueError(
            "Models with different local/global head dimensions need separate workloads"
        )
    if q_heads % kv_heads or q_heads % tp_size:
        raise ValueError(
            "Query heads must be divisible by KV heads and tensor parallel size"
        )
    if (kv_heads >= tp_size and kv_heads % tp_size) or (
        kv_heads < tp_size and tp_size % kv_heads
    ):
        raise ValueError("KV heads must divide or be divisible by tensor parallel size")
    q_heads //= tp_size
    kv_heads = max(
        1, kv_heads // tp_size
    )  # Replicate KV heads when TP exceeds their count.
    return q_heads, kv_heads, head_size


def model_workloads(args):
    """Generate workloads from model properties and requested sequence batches."""
    config = get_config(
        model=args.model,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    if args.model_prefix:
        config = getattr(config, args.model_prefix)
    config = get_hf_text_config(config)
    q_heads, kv_heads, head_size = model_dimensions(config, args.tp_size)
    dtype = args.dtype
    if dtype == "auto":
        dtype = str(
            getattr(config, "dtype", None)
            or getattr(config, "torch_dtype", None)
            or torch.bfloat16
        )
        dtype = dtype.removeprefix("torch.")
    dtype = "float8_e4m3fn" if dtype == "fp8" else dtype
    if dtype not in ("bfloat16", "float16", "float8_e4m3fn"):
        raise ValueError("Specify --dtype bfloat16, float16 or fp8 for this model")
    use_td = envs.VLLM_TRITON_USE_TD
    if use_td is None:
        use_td = current_platform.is_xpu()
    if args.block_size % 16:
        raise ValueError("block_size must be divisible by 16")
    if use_td and dtype == "float8_e4m3fn" and args.block_size % 32:
        raise ValueError(
            "FP8 tensor-descriptor workloads require block_size divisible by 32"
        )
    windows = model_windows(config, args.sliding_window)
    softcap = getattr(config, "attn_logit_softcapping", None) or 0.0
    softmax_scale = (
        getattr(config, "query_pre_attn_scalar", None) or head_size
    ) ** -0.5
    cases = []
    if args.sequence_batches is not None:
        batches = [tuple(zip(*sequences)) for sequences in args.sequence_batches]
    else:
        batch_sizes = args.batch_size if args.batch_size is not None else [1, 8, 32]
        batches = [
            ([q] * batch, [kv] * batch)
            for batch, q, kv in product(batch_sizes, args.query_len, args.kv_len)
            if q <= kv
        ]
    for (query_lens, kv_lens), window, num_blocks in product(
        batches, windows, args.num_blocks or [None]
    ):
        cases.append(
            {
                "id": f"model-{len(cases):04d}",
                "batch": len(query_lens),
                "query_lens": list(query_lens),
                "kv_lens": list(kv_lens),
                "q_heads": q_heads,
                "kv_heads": kv_heads,
                "head_size": head_size,
                "dtype": dtype,
                "out_dtype": "bfloat16" if dtype == "float8_e4m3fn" else dtype,
                "block_size": args.block_size,
                "use_td": use_td,
                "sliding_window": window,
                "softcap": softcap,
                "softmax_scale": softmax_scale,
                "q_layout": args.q_layout,
                "kv_layout": args.kv_layout,
                "seq_threshold_3d": args.seq_threshold_3d
                if args.seq_threshold_3d is not None
                else 128 // kv_heads,
                "num_segments": args.num_segments,
            }
        )
        if num_blocks is not None:
            cases[-1]["num_blocks"] = num_blocks
    if not cases:
        raise ValueError("At least one query length must be <= a KV length")
    return cases


def choose_key(cases):
    """Minimize worst slowdown, then geometric mean within the tolerance."""
    rows = [
        {
            option["id"]: option
            for option in case["options"]
            if option["status"] == "ok" and option["samples_ms"]
        }
        for case in cases
    ]
    common = set.intersection(*(set(row) for row in rows)) if rows else set()
    if not common:
        raise ValueError(
            f"No successful config shared by workloads {[case['id'] for case in cases]}"
        )
    best = [
        min(statistics.median(option["samples_ms"]) for option in row.values())
        for row in rows
    ]
    results = []
    for identifier in sorted(common):
        times = [statistics.median(row[identifier]["samples_ms"]) for row in rows]
        ratios = [latency / minimum for latency, minimum in zip(times, best)]
        results.append(
            {
                "id": identifier,
                "config": rows[0][identifier]["config"],
                "max_regret": max(ratios) - 1,
                "geomean_ratio": math.exp(statistics.mean(map(math.log, ratios))),
            }
        )
    optimum = min(item["max_regret"] for item in results)
    tied = [
        item for item in results if item["max_regret"] <= optimum + SELECTION_TOLERANCE
    ]
    return min(tied, key=lambda item: (item["geomean_ratio"], item["id"]))


def attention_key(inputs):
    """Read the workload key from an untimed runtime call."""
    with runtime.override_config() as state:
        try:
            unified_attention(**inputs)
        except triton.runtime.autotuner.OutOfResources:
            if state["key"] is None:
                raise
        getattr(torch, inputs["q"].device.type).synchronize(inputs["q"].device)
    if state["key"] is None:
        raise ValueError("Attention did not provide a config key")
    return state["key"]


def get_profile_identity(device):
    device = torch.device(device)
    return {
        "device_name": getattr(torch, device.type).get_device_name(device),
        "backend": device.type,
        "triton_version": triton.__version__,
    }


def write_profile(
    path, identity: dict, entries, *, static_key: runtime.AttentionStaticKey
):
    data = dict(identity, static_key=asdict(static_key))
    data["entries"] = [
        {
            "key": asdict(dynamic),
            "config": asdict(config) if config is not None else None,
        }
        for dynamic, config in entries
    ]
    runtime.parse_profile(
        data, identity["device_name"], static_key, identity["backend"]
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def save_configs(winners, identity, output):
    """Write winning configs to one JSON file per device and static key."""
    partitions = defaultdict(list)
    for (static, workload), winner in winners.items():
        config = runtime.AttentionConfig(**winner)
        partitions[static].append((workload, config))
    profiles = {}
    for static, entries in partitions.items():
        name = runtime.profile_filename(identity["device_name"], static)
        destination = Path(output) / name
        write_profile(destination, identity, entries, static_key=static)
        profiles[name] = str(destination)
    return {"profiles": profiles, "accepted_keys": sum(map(len, partitions.values()))}


def allocate_case(case, device, seed):
    """Allocate synthetic inputs, output, and scratch for one workload."""
    torch.manual_seed(seed)
    dtype, out_dtype = getattr(torch, case["dtype"]), getattr(torch, case["out_dtype"])

    def random_tensor(shape):
        storage_dtype = torch.bfloat16 if case["dtype"].startswith("float8") else dtype
        return (
            torch.empty(shape, device=device, dtype=storage_dtype)
            .normal_(std=0.5)
            .to(dtype)
        )

    q_lens, kv_lens = case["query_lens"], case["kv_lens"]
    block, dim, q_heads, kv_heads = (
        case[name] for name in ("block_size", "head_size", "q_heads", "kv_heads")
    )
    counts = [(length + block - 1) // block for length in kv_lens]
    num_blocks = case.get("num_blocks", sum(counts))
    if num_blocks <= 0:
        raise ValueError("num_blocks must be positive")
    table = torch.randint(
        num_blocks, (case["batch"], max(counts)), device=device, dtype=torch.int32
    )
    storage_heads = q_heads + 2 * kv_heads if case["q_layout"] == "qkv" else q_heads
    q_storage = random_tensor((sum(q_lens), storage_heads, dim))
    q = q_storage[:, :q_heads, :]
    if case["kv_layout"] == "interleaved":
        kv_storage = random_tensor((num_blocks, block, kv_heads, 2 * dim))
        k, v = kv_storage.split(dim, dim=-1)
    else:
        k = random_tensor((num_blocks, block, kv_heads, dim))
        v = random_tensor(k.shape)
    out = torch.empty(q.shape, device=device, dtype=out_dtype)
    cumulative = [0]
    for length in q_lens:
        cumulative.append(cumulative[-1] + length)
    segments = case["num_segments"]
    buffers = {}
    # Allocate scratch for decode and short speculative verification batches.
    if max(q_lens) <= MAX_3D_QUERY_LEN:
        padded = triton.next_power_of_2(dim)
        buffers = {
            "softmax_segm_output": torch.empty(
                (sum(q_lens), q_heads, segments, padded),
                device=device,
                dtype=torch.float32,
            ),
            "softmax_segm_max": torch.empty(
                (sum(q_lens), q_heads, segments), device=device, dtype=torch.float32
            ),
            "softmax_segm_expsum": torch.empty(
                (sum(q_lens), q_heads, segments), device=device, dtype=torch.float32
            ),
        }
    kwargs = {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "cu_seqlens_q": torch.tensor(cumulative, device=device, dtype=torch.int32),
        "max_seqlen_q": max(q_lens),
        "seqused_k": torch.tensor(kv_lens, device=device, dtype=torch.int32),
        "max_seqlen_k": max(kv_lens),
        "softmax_scale": case.get("softmax_scale", dim**-0.5),
        "causal": True,
        "window_size": (case["sliding_window"] - 1, 0)
        if case["sliding_window"]
        else (-1, -1),
        "block_table": table,
        "softcap": case["softcap"],
        "q_descale": None,
        "k_descale": None,
        "v_descale": None,
        "seq_threshold_3D": case["seq_threshold_3d"],
        "num_par_softmax_segments": segments,
        "use_td": case.get("use_td", True),
        **buffers,
    }
    return kwargs


def benchmark_callable(fn, device, warmup_ms=WARMUP_MS, rep_ms=REP_MS):
    """Return the callable's average latency in milliseconds using graph replay."""
    backend = getattr(torch, device.type)
    started = time.perf_counter_ns()
    fn()
    backend.synchronize(device)
    eager_ms = max((time.perf_counter_ns() - started) / 1e6, 1e-6)
    slow = eager_ms >= 25
    if slow:
        calls = max(1, min(10, int(rep_ms / eager_ms)))
    else:
        for _ in range(4):
            fn()
        backend.synchronize(device)
        eager_ms = max((time.perf_counter_ns() - started) / 5e6, 1e-6)
        calls = 10
    warmup_replays = min(10000, math.ceil(warmup_ms / (calls * eager_ms)))
    graph = backend.XPUGraph() if device.type == "xpu" else backend.CUDAGraph()
    try:
        with backend.graph(graph):
            for _ in range(calls):
                fn()
        for _ in range(warmup_replays):
            graph.replay()
        backend.synchronize(device)
        start, end = (
            backend.Event(enable_timing=True),
            backend.Event(enable_timing=True),
        )

        def batch(repeats):
            backend.synchronize(device)
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            backend.synchronize(device)
            event_ms = start.elapsed_time(end)
            if not math.isfinite(event_ms) or event_ms <= 0:
                raise RuntimeError(f"Invalid graph latency {event_ms}")
            return event_ms

        probe = 1 if slow else max(1, min(20, math.ceil(rep_ms / (calls * eager_ms))))
        estimate = batch(probe) / probe
        repeats = max(1, min(10000, math.ceil(rep_ms / estimate)))

        return batch(repeats) / (repeats * calls)
    finally:
        graph.reset()


def time_options(
    options,
    inputs,
    device,
    seed,
    num_rounds=NUM_ROUNDS,
    warmup_ms=WARMUP_MS,
    rep_ms=REP_MS,
):
    """Time shuffled candidates and record resource failures."""
    generator = random.Random(seed)
    for _ in range(num_rounds):
        order = [option for option in options if option["status"] in ("pending", "ok")]
        generator.shuffle(order)
        for option in order:
            config = runtime.AttentionConfig(**option["config"])
            try:
                with runtime.override_config(config):
                    if option["status"] == "pending":
                        unified_attention(**inputs)
                        getattr(torch, device.type).synchronize(device)
                        option["status"] = "ok"
                    value = benchmark_callable(
                        lambda: unified_attention(**inputs), device, warmup_ms, rep_ms
                    )
                option["samples_ms"].append(value)
            except triton.runtime.autotuner.OutOfResources as error:
                option.update(
                    status="resource_error", error=f"{type(error).__name__}: {error}"
                )
                getattr(torch, device.type).synchronize(device)


@torch.inference_mode()
def tune(args, workloads, device):
    """Measure candidate configs and export one winner per workload key."""
    identity = get_profile_identity(device)
    grouped, winners = defaultdict(list), {}
    for index, case in enumerate(workloads):
        inputs = allocate_case(case, device, args.seed + index)
        key = attention_key(inputs)
        row = {"id": case["id"], "options": []}
        grouped[key].append(row)
        configs = (
            config
            for config in candidate_configs(key[0], key[1].is_3d)
            if runtime.validate_config(
                runtime.AttentionConfig(**config), key[0], device.type
            )
        )
        for config in configs:
            option = {
                "id": config_id(config),
                "config": config,
                "status": "pending",
                "samples_ms": [],
            }
            row["options"].append(option)
        time_options(
            row["options"],
            inputs,
            device,
            args.seed + index,
            num_rounds=args.num_rounds,
            warmup_ms=args.warmup_ms,
            rep_ms=args.rep_ms,
        )
        print(f"Measured {index + 1}/{len(workloads)}: {case['id']}", flush=True)
        del inputs
    for key, cases in grouped.items():
        winners[key] = choose_key(cases)["config"]
        print(
            f"Winner for {[case['id'] for case in cases]}: {config_id(winners[key])}",
            flush=True,
        )
    return save_configs(winners, identity, args.save_dir)


@torch.inference_mode()
def benchmark(args, workloads, device):
    """Measure each workload using a saved config or the runtime fallback."""
    runtime.clear_profile_cache()
    for index, case in enumerate(workloads):
        inputs = allocate_case(case, device, args.seed + index)
        key = attention_key(inputs)
        config = runtime.load_config(key, device, str(Path(args.save_dir).resolve()))
        with runtime.override_config(config):
            samples = [
                benchmark_callable(
                    lambda inputs=inputs: unified_attention(**inputs),
                    device,
                    args.warmup_ms,
                    args.rep_ms,
                )
                for _ in range(args.num_rounds)
            ]
        print(f"{case['id']}: {statistics.median(samples) * 1000:.3f} us", flush=True)
        del inputs


def load_sequence_batches(path):
    """Load and validate batches of [Q, KV] sequence lengths from JSON."""
    batches = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(batches, list) or not batches:
        raise ValueError("Workloads must be a nonempty JSON list of batches")
    for batch in batches:
        if not isinstance(batch, list) or not batch:
            raise ValueError("Each batch must be a nonempty list of [Q, KV] pairs")
        for pair in batch:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) for n in pair)
            ):
                raise ValueError("Each sequence must be an integer [Q, KV] pair")
            if not 0 < pair[0] <= pair[1]:
                raise ValueError("Sequence lengths must satisfy 0 < Q <= KV")
    return batches


def parse_args(argv=None):
    """Parse command line arguments."""
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument(
        "--tune", action="store_true", help="Search candidates and export winners"
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./",
        help="Profile output folder, or profile input folder when benchmarking",
    )
    parser.add_argument("--device", default=f"{current_platform.device_type}:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=NUM_ROUNDS,
        help="Measurement rounds per candidate or saved config (default: 3)",
    )
    parser.add_argument(
        "--warmup-ms",
        type=float,
        default=WARMUP_MS,
        help="Graph warmup target in ms; 0 skips warmup replays (default: 10)",
    )
    parser.add_argument(
        "--rep-ms",
        type=float,
        default=REP_MS,
        help="Measurement target per round in ms (default: 50)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mixtral-8x7B-Instruct-v0.1",
        help="Hugging Face model ID or local config directory; weights are not loaded",
    )
    parser.add_argument(
        "--tp-size", "-tp", "--tensor-parallel-size", type=int, default=2
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--revision", help="Model config revision")
    parser.add_argument(
        "--model-prefix",
        help="Select a nested model configuration before extracting its text config",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "fp8"),
        default="auto",
        help="Query/K/V dtype",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        nargs="+",
        help="Sequence counts for uniform ranges (range default: 1 8 32)",
    )
    parser.add_argument(
        "--query-len",
        type=int,
        nargs="+",
        help="Query tokens per sequence; 1 selects decode (range default: 1)",
    )
    parser.add_argument(
        "--kv-len",
        type=int,
        nargs="+",
        help="KV tokens per sequence, including query tokens (range default: 1024)",
    )
    parser.add_argument(
        "--workloads",
        type=Path,
        help="JSON batches of [Q, KV] pairs; replaces batch/Q/KV ranges",
    )
    parser.add_argument(
        "--seq-threshold-3d",
        type=int,
        help="Serving 3D dispatch threshold (default: 128 // per-GPU KV heads); "
        "override to match graph-capture settings",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        default=16,
        help="Requested 3D softmax segments (power of two, default: 16)",
    )
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument(
        "--num-blocks",
        type=int,
        nargs="+",
        help="KV-cache pool sizes in blocks (default: enough for each batch)",
    )
    parser.add_argument(
        "--sliding-window",
        type=int,
        nargs="+",
        help="Override model windows; 0 selects full attention",
    )
    parser.add_argument("--q-layout", choices=("contiguous", "qkv"), default="qkv")
    parser.add_argument(
        "--kv-layout", choices=("contiguous", "interleaved"), default="interleaved"
    )
    args = parser.parse_args(argv)
    if args.num_rounds <= 0:
        parser.error("--num-rounds must be positive")
    if args.num_segments <= 0 or args.num_segments & (args.num_segments - 1):
        parser.error("--num-segments must be a positive power of two")
    if not math.isfinite(args.warmup_ms) or args.warmup_ms < 0:
        parser.error("--warmup-ms must be finite and nonnegative")
    if not math.isfinite(args.rep_ms) or args.rep_ms <= 0:
        parser.error("--rep-ms must be finite and positive")
    if args.num_blocks is not None and min(args.num_blocks) <= 0:
        parser.error("--num-blocks must be positive")
    args.sequence_batches = None
    if args.workloads is not None and any(
        value is not None for value in (args.batch_size, args.query_len, args.kv_len)
    ):
        parser.error(
            "--workloads cannot be combined with --batch-size, --query-len or --kv-len"
        )
    if args.workloads is not None:
        try:
            # Load and validate the requested sequence batches.
            args.sequence_batches = load_sequence_batches(args.workloads)
        except (OSError, ValueError) as error:
            parser.error(f"{args.workloads}: {error}")
    elif all(value is None for value in (args.batch_size, args.query_len, args.kv_len)):
        args.sequence_batches = [
            [[1, kv]] * batch for batch, kv in product((1, 8, 32), (1024, 8192))
        ] + [
            [[2048, 2048]],
            [[8192, 8192]],
            [[1, 8192], [256, 4096]],
            [[4, 8192]] * 8,
        ]
    args.query_len = args.query_len if args.query_len is not None else [1]
    args.kv_len = args.kv_len if args.kv_len is not None else [1024]
    if (
        min(
            (args.batch_size or [])
            + args.query_len
            + args.kv_len
            + [args.tp_size, args.block_size]
        )
        <= 0
    ):
        parser.error(
            "Batch sizes, lengths, tensor parallel size and block size must be positive"
        )
    if args.seq_threshold_3d is not None and args.seq_threshold_3d < 0:
        parser.error("--seq-threshold-3d must be nonnegative")
    if args.sliding_window is not None and min(args.sliding_window) < 0:
        parser.error("Sliding windows must be nonnegative")
    return args


def main(args: argparse.Namespace):
    print(args)
    device = torch.device(args.device)
    if device.type not in ("xpu", "cuda"):
        raise ValueError(f"Unsupported device for offline attention tuning: {device}")
    getattr(torch, device.type).set_device(device)
    workloads = model_workloads(args)
    print(f"{'Tuning' if args.tune else 'Benchmarking'} {len(workloads)} workloads")
    started = time.perf_counter()
    if args.tune:
        result = tune(args, workloads, device)
        print(f"Exported {result['accepted_keys']} keys to {args.save_dir}")
    else:
        benchmark(args, workloads, device)
    print(f"Finished in {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main(parse_args())
