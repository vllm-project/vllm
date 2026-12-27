# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare eager launches with FULL CUDA graph replay for QSA mixed batches.

The batch mixes decode rows with prefill rows in one token-keyed step, the
composition that the mixed prefill+decode FULL graph captures. Both paths call
the same kernels; graph replay removes per-op Python dispatch, kernel-launch
gaps, and per-call workspace allocations that the graph captures into its pool.

Run a single shape with ``--num-tokens/--num-reqs/...`` or ``--sweep`` for the
batch-size, decode-ratio, sequence-length, block-topk, and head-count matrix.
Each result line is prefixed with ``QSA_MIXED_GRAPH_BENCH`` and contains
median/min/max over ``--repeats`` measurements.
"""

import itertools
import json
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from vllm.models.qwen4_exp.nvidia import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.nvidia import qsa
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops
from vllm.models.qwen4_exp.nvidia.qsa_metadata import Qwen4ExpQSANvidiaMetadata
from vllm.utils.argparse_utils import FlexibleArgumentParser

COMPRESS_RATIO = 4
PAGE_SIZE = 16
INDEXER_HEAD_DIM = 128


def _cfg(
    num_tokens: int,
    num_reqs: int,
    decode_frac: float,
    max_seq_len: int,
    block_topk: int,
) -> dict:
    return {
        "num_tokens": num_tokens,
        "num_reqs": num_reqs,
        "decode_frac": decode_frac,
        "max_seq_len": max_seq_len,
        "block_topk": block_topk,
    }


# Base matrix at the real QSA head geometry: 24 query heads, 2 KV heads,
# head_dim 256 (Qwen3.8 QSA at TP=1). The 64-token entry is the reference point
# for the decode-ratio, sequence-length, and block-topk sweeps.
SWEEP_CONFIGS = [
    _cfg(32, 4, 0.5, 8192, 512),
    _cfg(64, 8, 0.5, 8192, 512),
    _cfg(128, 16, 0.5, 8192, 512),
    _cfg(256, 32, 0.5, 8192, 512),
    _cfg(64, 8, 0.25, 8192, 512),
    _cfg(64, 8, 0.75, 8192, 512),
    _cfg(64, 8, 0.5, 4096, 512),
    _cfg(64, 8, 0.5, 16384, 512),
    _cfg(64, 8, 0.5, 32768, 512),
    _cfg(64, 8, 0.5, 8192, 256),
    _cfg(64, 8, 0.5, 8192, 1024),
]

# Per-rank QSA attention heads at TP=1/2/4/8, plus the small test geometry.
HEAD_CONFIGS = [
    {"num_heads": 4, "num_kv_heads": 2, "head_size": 128},
    {"num_heads": 24, "num_kv_heads": 2, "head_size": 256},
    {"num_heads": 12, "num_kv_heads": 1, "head_size": 256},
    {"num_heads": 6, "num_kv_heads": 1, "head_size": 256},
    {"num_heads": 3, "num_kv_heads": 1, "head_size": 256},
]


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _time_calls(fn, iters: int, warmup: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    wall_ms = (time.perf_counter() - start) * 1e3 / iters

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    torch.accelerator.synchronize()
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.accelerator.synchronize()
    device_ms = ev_start.elapsed_time(ev_end) / iters

    synced = []
    for _ in range(20):
        torch.accelerator.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.accelerator.synchronize()
        synced.append((time.perf_counter() - t0) * 1e3)
    return {
        "wall_ms": wall_ms,
        "device_ms": device_ms,
        "sync_ms_median": statistics.median(synced),
    }


def _measure_pair(eager_fn, replay_fn, iters: int, warmup: int, repeats: int):
    eager_runs: list[dict[str, float]] = []
    replay_runs: list[dict[str, float]] = []
    for repeat in range(repeats):
        # Alternate the order so clock or thermal drift does not favour one path.
        if repeat % 2 == 0:
            eager_runs.append(_time_calls(eager_fn, iters, warmup))
            replay_runs.append(_time_calls(replay_fn, iters, warmup))
        else:
            replay_runs.append(_time_calls(replay_fn, iters, warmup))
            eager_runs.append(_time_calls(eager_fn, iters, warmup))

    def aggregate(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
        return {
            "wall_ms": _stats([r["wall_ms"] for r in runs]),
            "device_ms": _stats([r["device_ms"] for r in runs]),
            "sync_ms": _stats([r["sync_ms_median"] for r in runs]),
        }

    speedup_wall = [
        e["wall_ms"] / r["wall_ms"] for e, r in zip(eager_runs, replay_runs)
    ]
    speedup_device = [
        e["device_ms"] / r["device_ms"] for e, r in zip(eager_runs, replay_runs)
    ]
    return {
        "eager": aggregate(eager_runs),
        "graph_replay": aggregate(replay_runs),
        "speedup_wall": _stats(speedup_wall),
        "speedup_device": _stats(speedup_device),
    }


def _mixed_query_lens(num_tokens: int, num_reqs: int, decode_frac: float) -> list[int]:
    num_decode = max(1, min(num_reqs - 1, round(num_reqs * decode_frac)))
    num_prefill = num_reqs - num_decode
    prefill_total = num_tokens - num_decode
    assert prefill_total >= num_prefill
    per_prefill = prefill_total // num_prefill
    prefill_lens = [per_prefill] * num_prefill
    prefill_lens[-1] += prefill_total - sum(prefill_lens)
    return [1] * num_decode + prefill_lens


def benchmark_indexer(cfg: dict, heads: dict, args) -> dict:
    device = torch.device("cuda")
    num_tokens, num_reqs = cfg["num_tokens"], cfg["num_reqs"]
    token_topk = args.token_topk
    block_topk = token_topk // COMPRESS_RATIO
    cfg = {**cfg, "block_topk": block_topk}
    max_seq_len = cfg["max_seq_len"]
    pages_per_req = max_seq_len // COMPRESS_RATIO // PAGE_SIZE
    gen = torch.Generator(device=device).manual_seed(41)

    num_heads = heads["num_heads"]
    head_dim = heads["head_size"]
    q = torch.randn(
        num_tokens,
        num_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    k_cache = torch.randn(
        num_reqs * pages_per_req,
        PAGE_SIZE,
        1,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    page_table = (
        torch.randperm(num_reqs * pages_per_req, device=device, generator=gen)
        .int()
        .view(num_reqs, pages_per_req)
    )
    qsl = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    visible = torch.empty(num_tokens, dtype=torch.int32, device=device)
    out = torch.empty(num_tokens, block_topk, dtype=torch.int32, device=device)
    out_ref = torch.empty_like(out)

    q_lens = _mixed_query_lens(num_tokens, num_reqs, cfg["decode_frac"])
    seq_lens = [
        max_seq_len if i % 2 == 0 else max_seq_len // 2 for i in range(num_reqs)
    ]

    def fill() -> None:
        qsl.copy_(torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32))
        positions: list[int] = []
        for q_len, seq_len in zip(q_lens, seq_lens):
            positions.extend(range(seq_len - q_len, seq_len))
        visible.copy_(
            torch.tensor(
                [(p + 1) // COMPRESS_RATIO for p in positions]
                + [0] * (num_tokens - len(positions)),
                dtype=torch.int32,
            )
        )

    def select(dst: torch.Tensor) -> None:
        qsa_indexer_ops.qsa_select_paged_prefill(
            q,
            k_cache,
            page_table,
            qsl,
            visible,
            token_topk,
            COMPRESS_RATIO,
            max(q_lens),
            dst,
            max_seq_len,
        )

    qsa_indexer_ops.init_gvr2(num_tokens)
    fill()
    select(out_ref)
    torch.accelerator.synchronize()

    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        fill()
        select(out)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        select(out)
    graph.replay()
    torch.accelerator.synchronize()
    # Top-k returns the same selected set, but not necessarily in the same
    # order across replays; the attention kernel consumes it as a set.
    parity = bool(torch.equal(out.sort(dim=1).values, out_ref.sort(dim=1).values))
    parity_exact = bool(torch.equal(out, out_ref))

    measured = _measure_pair(
        lambda: select(out), graph.replay, args.iters, args.warmup, args.repeats
    )
    return {
        "op": "qsa_select_paged_prefill",
        "config": cfg,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "token_topk": token_topk,
        "q_lens": q_lens,
        "seq_lens": seq_lens,
        "iters": args.iters,
        "repeats": args.repeats,
        "parity": parity,
        "parity_exact": parity_exact,
        **measured,
    }


def benchmark_attention(cfg: dict, heads: dict, args) -> dict:
    device = torch.device("cuda")
    num_tokens, num_reqs = cfg["num_tokens"], cfg["num_reqs"]
    block_topk = cfg["block_topk"]
    max_seq_len = cfg["max_seq_len"]
    num_heads = heads["num_heads"]
    num_kv_heads = heads["num_kv_heads"]
    head_size = heads["head_size"]
    pages_per_req = max_seq_len // COMPRESS_RATIO // PAGE_SIZE
    num_blocks = num_reqs * pages_per_req
    gen = torch.Generator(device=device).manual_seed(43)

    q = torch.randn(
        num_tokens,
        num_heads,
        head_size,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    gate = torch.randn(q.shape, dtype=q.dtype, device=device, generator=gen)
    kv_cache = torch.randn(
        num_blocks,
        num_kv_heads,
        PAGE_SIZE,
        2 * head_size,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    page_table = (
        torch.randperm(num_blocks, device=device, generator=gen)
        .int()
        .view(num_reqs, pages_per_req)
    )
    indices = torch.empty(num_tokens, block_topk, dtype=torch.int32, device=device)
    positions = torch.empty(num_tokens, dtype=torch.int64, device=device)
    token_to_req = torch.empty(num_tokens, dtype=torch.int32, device=device)
    seq_lens = torch.empty(num_reqs, dtype=torch.int32, device=device)
    metadata = Qwen4ExpQSANvidiaMetadata(
        num_actual_tokens=num_tokens,
        max_query_len=num_tokens,
        block_table=page_table,
        slot_mapping=torch.full((num_tokens,), -1, dtype=torch.int64, device=device),
        num_decodes=0,
        num_decode_tokens=0,
        flashinfer_prefill=None,
        seq_lens=seq_lens,
        is_mixed_full_cudagraph=True,
    )
    layer = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=COMPRESS_RATIO),
        q_dtype=torch.bfloat16,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = qsa.Qwen4ExpQSAImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        kv_cache_dtype="bfloat16",
    )
    out = torch.empty_like(q)
    out_ref = torch.empty_like(q)

    q_lens = _mixed_query_lens(num_tokens, num_reqs, cfg["decode_frac"])
    context_lens = [
        max_seq_len if i % 2 == 0 else max_seq_len // 2 for i in range(num_reqs)
    ]

    def fill() -> None:
        seq_lens.copy_(torch.tensor(context_lens, dtype=torch.int32))
        pos: list[int] = []
        owners: list[int] = []
        selected: list[list[int]] = []
        for req, (q_len, seq_len) in enumerate(zip(q_lens, context_lens)):
            for position in range(seq_len - q_len, seq_len):
                pos.append(position)
                owners.append(req)
                visible = min((position + 1) // COMPRESS_RATIO, block_topk)
                selected.append([*range(visible), *([-1] * (block_topk - visible))])
        live = len(pos)
        positions.copy_(
            torch.tensor(pos + [-1] * (num_tokens - live), dtype=torch.int64)
        )
        token_to_req.copy_(
            torch.tensor(owners + [0] * (num_tokens - live), dtype=torch.int32)
        )
        indices.copy_(torch.tensor(selected + [[0] * block_topk] * (num_tokens - live)))

    def attend(dst: torch.Tensor) -> None:
        impl.forward(
            layer,
            q,
            kv_cache,
            metadata,
            dst,
            token_to_req=token_to_req,
            use_prefill_config=True,
            output_gate=gate,
            block_indices=indices,
            positions=positions,
            use_mixed_full_graph=True,
        )

    fill()
    attend(out_ref)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend(out)
    graph.replay()
    torch.accelerator.synchronize()
    parity = bool(
        torch.allclose(out, out_ref, atol=2e-2, rtol=2e-2)
        and torch.isfinite(out).all().item()
    )
    parity_exact = bool(torch.equal(out, out_ref))

    measured = _measure_pair(
        lambda: attend(out), graph.replay, args.iters, args.warmup, args.repeats
    )
    return {
        "op": "qwen4_exp_qsa_attention",
        "config": cfg,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_size": head_size,
        "q_lens": q_lens,
        "context_lens": context_lens,
        "iters": args.iters,
        "repeats": args.repeats,
        "parity": parity,
        "parity_exact": parity_exact,
        **measured,
    }


def _emit(result: dict) -> None:
    print("QSA_MIXED_GRAPH_BENCH " + json.dumps(result, separators=(",", ":")))
    sys.stdout.flush()


def main():
    parser = FlexibleArgumentParser(description=__doc__)
    parser.add_argument("--num-tokens", type=int, default=64)
    parser.add_argument("--num-reqs", type=int, default=8)
    parser.add_argument("--decode-frac", type=float, default=0.5)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--block-topk", type=int, default=512)
    parser.add_argument("--token-topk", type=int, default=2048)
    parser.add_argument("--num-heads", type=int, default=24)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--head-size", type=int, default=256)
    parser.add_argument("--indexer-heads", type=int, default=8)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--op", choices=["indexer", "attention", "all"], default="all")
    args = parser.parse_args()

    if not args.sweep:
        cfg = _cfg(
            args.num_tokens,
            args.num_reqs,
            args.decode_frac,
            args.max_seq_len,
            args.block_topk,
        )
        if args.op in ("indexer", "all"):
            try:
                _emit(
                    benchmark_indexer(
                        cfg,
                        {
                            "num_heads": args.indexer_heads,
                            "head_size": INDEXER_HEAD_DIM,
                        },
                        args,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "op": "qsa_select_paged_prefill",
                        "config": cfg,
                        "error": repr(exc),
                    }
                )
        if args.op in ("attention", "all"):
            try:
                _emit(
                    benchmark_attention(
                        cfg,
                        {
                            "num_heads": args.num_heads,
                            "num_kv_heads": args.num_kv_heads,
                            "head_size": args.head_size,
                        },
                        args,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "op": "qwen4_exp_qsa_attention",
                        "config": cfg,
                        "error": repr(exc),
                    }
                )
        return

    max_tokens = max(c["num_tokens"] for c in SWEEP_CONFIGS)
    if args.op in ("indexer", "all"):
        qsa_indexer_ops.init_gvr2(max_tokens)
        for cfg in SWEEP_CONFIGS:
            if cfg["block_topk"] != args.block_topk:
                # The indexer's output width is token_topk // compress_ratio;
                # block-topk only parameterizes the attention sweep.
                continue
            try:
                _emit(
                    benchmark_indexer(
                        cfg,
                        {
                            "num_heads": args.indexer_heads,
                            "head_size": INDEXER_HEAD_DIM,
                        },
                        args,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "op": "qsa_select_paged_prefill",
                        "config": cfg,
                        "error": repr(exc),
                    }
                )
            torch.accelerator.empty_cache()
    if args.op in ("attention", "all"):
        default_heads = {
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
            "head_size": args.head_size,
        }
        for cfg in SWEEP_CONFIGS:
            try:
                _emit(benchmark_attention(cfg, default_heads, args))
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "op": "qwen4_exp_qsa_attention",
                        "config": cfg,
                        "error": repr(exc),
                    }
                )
            torch.accelerator.empty_cache()
        base_cfg = SWEEP_CONFIGS[1]
        for heads in HEAD_CONFIGS:
            if heads == default_heads:
                continue
            try:
                _emit(benchmark_attention(base_cfg, heads, args))
            except Exception as exc:  # noqa: BLE001
                _emit(
                    {
                        "op": "qwen4_exp_qsa_attention",
                        "config": base_cfg,
                        "heads": heads,
                        "error": repr(exc),
                    }
                )
            torch.accelerator.empty_cache()


if __name__ == "__main__":
    main()
