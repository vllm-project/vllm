# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time joint, projection and sampling calls on synthetic or replayed masks."""

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import defaultdict
from functools import partial
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
import xgrammar as xgr
from tqdm import tqdm
from transformers import AutoTokenizer

ROWS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024]
METRICS = ("joint", "projection", "sampling")


def kernels():
    from vllm.v1.worker.gpu.sample import grammar_sparse_head

    return grammar_sparse_head


def load_dataset(spec):
    """Read a JSON array, a single record, a records object or JSONL."""
    location = spec["path"]
    if location.startswith(("http://", "https://")):
        with urlopen(location, timeout=120) as response:
            raw = response.read()
    else:
        raw = Path(location).read_bytes()
    text = raw.decode("utf-8-sig")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(rows, dict):
        rows = rows.get("records", [rows])
    if not isinstance(rows, list):
        raise ValueError(f"{location}: expected JSON records or JSONL")
    rows = rows[: spec["limit"] or None]
    for index, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or "schema" not in row
            or (
                row.get("reference") is not None
                and not isinstance(row["reference"], str)
            )
        ):
            raise ValueError(
                f"{location}: record {index} requires schema "
                "and a string or null reference"
            )
    return rows, hashlib.sha256(raw).hexdigest()


def reference_variants(row):
    """Try the original JSON first, then equivalent schema-ordered object keys."""
    text = row["reference"]
    yield text

    def order(value, schema):
        if not isinstance(schema, dict):
            schema = {}
        branches = schema.get("anyOf", schema.get("oneOf", []))
        if branches:
            from jsonschema.validators import validator_for

            schema = next(
                (s for s in branches if validator_for(s)(s).is_valid(value)), schema
            )
        if isinstance(value, dict):
            properties = schema.get("properties", {})
            keys = dict.fromkeys((*properties, *value))
            return {
                key: order(value[key], properties.get(key, {}))
                for key in keys
                if key in value
            }
        if isinstance(value, list):
            return [order(item, schema.get("items", {})) for item in value]
        return value

    alternate = json.dumps(
        order(json.loads(text), row["schema"]),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if alternate != text:
        yield alternate


def reference_masks(row, tokenizer, compiler, mask):
    grammar = compiler.compile_json_schema(row["schema"])
    for text in reference_variants(row):
        matcher = xgr.GrammarMatcher(grammar)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        positions = np.empty((len(tokens), mask.shape[1]), dtype=np.int32)
        for position, token in enumerate(tokens):
            mask.fill_(-1)
            matcher.fill_next_token_bitmask(mask)
            positions[position] = mask.numpy()[0]
            if not matcher.accept_token(token):
                reason = f"Reference rejected at token {position}"
                break
        else:
            if matcher.is_completed() and tokens:
                return positions
            reason = "Incomplete reference JSON"
    raise ValueError(reason)


def replay_masks(args, tokenizer, info, sources):
    mask = xgr.allocate_token_bitmask(1, args.vocab_size)
    compiler = xgr.GrammarCompiler(info, max_threads=8, cache_limit_bytes=512 << 20)
    for spec in args.datasets:
        rows, digest = load_dataset(spec)
        name = spec["name"]
        rejected = []
        skipped = tokens = accepted = 0
        with tempfile.TemporaryFile() as storage:
            for index, row in enumerate(
                tqdm(rows, desc=f"Preparing {name}", unit="sample", leave=False)
            ):
                if not row.get("reference"):
                    skipped += 1
                    continue
                try:
                    positions = reference_masks(row, tokenizer, compiler, mask)
                except Exception as error:
                    rejected.append(
                        dict(
                            index=index,
                            id=row.get("id", index),
                            reason=f"{type(error).__name__}: {error}",
                        )
                    )
                    continue
                storage.write(positions)
                accepted += 1
                tokens += len(positions)
            sources[name] = dict(
                path=spec["path"],
                dataset_sha256=digest,
                attempted=len(rows) - skipped,
                accepted=accepted,
                skipped_no_reference=skipped,
                rejected=rejected,
                tokens=tokens,
            )
            if tokens:
                storage.flush()
                yield (
                    name,
                    np.memmap(
                        storage, dtype=np.int32, mode="r", shape=(tokens, mask.shape[1])
                    ),
                )


def model_shape(args):
    if args.vocab_size and args.hidden_size:
        return
    path = Path(args.tokenizer).expanduser()
    if path.is_dir():
        path /= "config.json"
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
        if "text_config" not in config and "hidden_size" not in config:
            config = json.loads(
                path.with_name("config.json").read_text(encoding="utf-8")
            )
    else:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            args.tokenizer, trust_remote_code=args.trust_remote_code
        ).to_dict()
    config = config.get("text_config", config)
    args.vocab_size = args.vocab_size or config["vocab_size"]
    args.hidden_size = args.hidden_size or config["hidden_size"]


def synthetic_masks(vocab, ordinary, limit, n, seed):
    """Sparse rows allow C ordinary IDs and dense rows allow C+1."""
    if len(ordinary) <= limit:
        raise ValueError("Synthetic masks require more than C non-whitespace tokens")
    rng = np.random.default_rng([seed, n, limit])
    shuffled = rng.permutation(ordinary)
    starts = rng.integers(len(ordinary), size=(n, 1))
    ids = shuffled[(starts + np.arange(limit + 1)) % len(ordinary)]
    packed = np.zeros((n, (vocab + 31) // 32), dtype=np.uint32)

    def add(mask, tokens):
        np.bitwise_or.at(
            mask,
            (np.arange(n)[:, None], tokens // 32),
            np.uint32(1) << (tokens % 32).astype(np.uint32),
        )

    add(packed, ids[:, :limit])
    dense = packed.copy()
    add(dense, ids[:, limit:])
    return packed.view(np.int32), dense.view(np.int32)


def synthetic_cases(args, ordinary):
    for limit in args.max_candidates:
        for n in args.rows:
            sparse_mask, dense_mask = synthetic_masks(
                args.vocab_size, ordinary, limit, n, args.seed
            )
            count = args.batches or max(16, min(256, (2048 + n - 1) // n))
            scores = np.random.default_rng([args.seed, n]).random((count, n))
            ranks = scores.argsort(axis=1).argsort(axis=1)
            for layout in args.sparse_layout:
                for fraction in args.fractions:
                    sparse = (
                        ranks < int(n * fraction)
                        if layout == "fixed"
                        else scores < fraction
                    )
                    point = dict(
                        n=n,
                        max_candidates=limit,
                        layout=layout,
                        fraction=fraction,
                        actual_fraction=float(sparse.mean()),
                        batches=count,
                        rows=count * n,
                    )

                    def batch(i, selection=sparse, left=sparse_mask, right=dense_mask):
                        return np.where(selection[i, :, None], left, right)

                    yield point, batch


def replay_cases(args, tokenizer, info, sources):
    for name, pool in replay_masks(args, tokenizer, info, sources):
        offset = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
        order = np.random.default_rng(args.seed + offset).permutation(len(pool))
        for n in args.rows:

            def batch(i, masks=pool, indices=order, size=n):
                return masks[indices[i * size : (i + 1) * size]]

            for limit in args.max_candidates:
                yield (
                    dict(
                        n=n,
                        max_candidates=limit,
                        dataset=name,
                        rows=len(pool),
                        batches=(len(pool) + n - 1) // n,
                    ),
                    batch,
                )


def check_sample(sample, mask, vocab):
    if (
        sample.shape != (len(mask),)
        or sample.dtype != torch.int64
        or not sample.is_cuda
    ):
        raise ValueError("Expected one CUDA int64 token per row")
    ids = sample.cpu().numpy()
    if np.any((ids < 0) | (ids >= vocab)):
        raise ValueError("Sample outside vocabulary")
    bits = mask[np.arange(len(ids)), ids // 32]
    if not np.all((bits >> (ids % 32)) & 1):
        raise ValueError("Sample outside grammar mask")


def sampling_options(args, module):
    """Allocate request state once; each batch uses views, including replay tails."""
    n, vocab = max(args.rows), args.vocab_size

    def vector(value, dtype=torch.float32):
        return torch.full((n,), value, dtype=dtype, device="cuda")

    top_k = vector(args.top_k, torch.int32) if 0 < args.top_k < vocab else None
    top_p = vector(args.top_p) if args.top_p < 1 else None
    min_p = vector(args.min_p) if args.min_p > 0 else None
    penalties = bias = None
    rep, freq, pres = (
        args.repetition_penalty,
        args.frequency_penalty,
        args.presence_penalty,
    )
    if (rep, freq, pres) != (1, 0, 0):
        # Synthetic request histories, independent of reference tokens.
        rng = np.random.default_rng(args.seed)
        prompt = rng.integers(vocab, size=(n, 128))
        bits = np.zeros((n, (vocab + 31) // 32), dtype=np.uint32)
        np.bitwise_or.at(
            bits,
            (np.arange(n)[:, None], prompt // 32),
            np.uint32(1) << (prompt % 32).astype(np.uint32),
        )
        ids = torch.as_tensor(rng.integers(vocab, size=(n, 64)), device="cuda")
        counts = torch.zeros((n, vocab), dtype=torch.int32, device="cuda")
        counts.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.int32))
        penalties = (
            vector(rep),
            vector(freq),
            vector(pres),
            torch.as_tensor(bits.view(np.int32), device="cuda"),
            counts,
        )
    if args.logit_bias:
        tokens, values = zip(*args.logit_bias.items())
        if max(tokens) >= vocab:
            raise ValueError("Logit bias token outside vocabulary")
        bias = (
            vector(len(tokens), torch.int32),
            torch.tensor(tokens, dtype=torch.int32, device="cuda").repeat(n, 1),
            torch.tensor(values, dtype=torch.float32, device="cuda").repeat(n, 1),
        )

    def for_rows(size):
        return module.SamplingOptions(
            top_k=None if top_k is None else top_k[:size],
            top_k_max=args.top_k if top_k is not None else 0,
            top_p=None if top_p is None else top_p[:size],
            min_p=None if min_p is None else min_p[:size],
            penalties=penalties and tuple(x[:size] for x in penalties),
            bias=bias and tuple(x[:size] for x in bias),
        )

    return for_rows


def time_paths(paths, trials, window):
    """Rotate paired paths; exclude all earlier asynchronous work."""
    names = list(paths)
    for trial in range(len(trials[names[0]])):
        shift = (trial + window) % len(names)
        for name in names[shift:] + names[:shift]:
            calls = paths[name]
            torch.accelerator.synchronize()
            begin = time.perf_counter()
            for call in calls:
                call()
            torch.accelerator.synchronize()
            trials[name][trial] += (time.perf_counter() - begin) * 1000


def measure(args, point, batch, module, hidden, weight, whitespace, options):
    """Replay each CPU mask once per point and reuse prepared inputs across trials."""
    n, count = point["n"], point["batches"]
    idx = torch.arange(n, dtype=torch.int32, device="cuda")
    temperature = torch.full((n,), args.temperature, dtype=torch.float32, device="cuda")
    seeds = torch.arange(n, dtype=torch.int64, device="cuda") + args.seed
    positions = torch.arange(point["rows"], dtype=torch.int64, device="cuda")
    trials = defaultdict(lambda: [0.0] * args.trials)
    # Budget 128 MiB for two sets of FP32 logits, or one pair for large N.
    width = min(args.iterations, max(1, (128 << 20) // (8 * n * args.vocab_size)))
    from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

    # Keep a separate slot for every in-flight warmup and retained projection.
    mask_pool = UvaBufferPool(
        (n, (args.vocab_size + 31) // 32), torch.int32, max_concurrency=2 * width
    )

    routing = dict(sparse=0, factored=0, dense=0, all_dense_batches=0)

    def measure_window(window, start):
        paths, samples = defaultdict(list), defaultdict(list)
        inputs = []
        for i in range(start, min(start + width, count)):
            mask = batch(i)
            size = len(mask)
            head = (hidden[:size], weight, mask, None, point["max_candidates"])
            common = (
                idx[:size],
                temperature[:size],
                seeds[:size],
                positions[i * n : i * n + size],
            )
            params = options(size)
            inputs.append((i, mask, common, params))
            for sparse, prefix in ((False, "dense_"), (True, "")):
                paths[prefix + "projection"].append(
                    partial(
                        module.project_head,
                        *head,
                        whitespace,
                        mask_pool=mask_pool,
                        sparse=sparse,
                    )
                )
                paths[prefix + "joint"].append(
                    partial(
                        module.sample_head,
                        *head,
                        whitespace,
                        *common,
                        mask_pool=mask_pool,
                        sparse=sparse,
                        params=params,
                    )
                )
            # Warm every mask-dependent branch and shape, not just the first batch.
            for name, calls in paths.items():
                if "joint" in name:
                    result = calls[-1]()
                    if i in (0, count - 1):
                        check_sample(result, mask, args.vocab_size)

        time_paths(paths, trials, window)
        for prefix in ("dense_", ""):
            for project, (i, mask, common, params) in zip(
                paths[prefix + "projection"], inputs
            ):
                projected = project()
                if not prefix:
                    sparse = projected.sparse_rows
                    ns = len(sparse) if sparse is not None else 0
                    nf = (
                        len(projected.ws_scores)
                        if projected.ws_scores is not None
                        else 0
                    )
                    routing["sparse"] += ns - nf
                    routing["factored"] += nf
                    routing["dense"] += len(mask) - ns
                    routing["all_dense_batches"] += ns == 0
                sample = partial(
                    module.sample_logits, projected, *common, params=params
                )
                samples[prefix + "sampling"].append(sample)
                if i in (0, count - 1):
                    check_sample(sample(), mask, args.vocab_size)
        time_paths(samples, trials, window)

    for window, start in enumerate(range(0, count, width)):
        measure_window(window, start)
    medians = {name: float(np.median(values)) for name, values in trials.items()}
    divisor = point["rows"] if args.datasets else count
    point["routing"] = routing
    point["trials_ms"] = trials
    point["ms"] = {name: total / divisor for name, total in medians.items()}
    point["speedup"] = {
        name: medians["dense_" + name] / medians[name] for name in METRICS
    }


def markdown_table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |", "| " + " ---: |" * len(columns)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def speedup_tables(data):
    replay = data["benchmark"] == "replay"
    args = data["args"]
    if replay:
        labels = {
            "bfcl_v4": "BFCL v4",
            "bfcl_v3": "BFCL v3",
            "glaive": "Glaive",
            "eth_cleaned": "ETH Cleaned",
            "schema_compliance": "Schema Compliance",
            "json_verifiable": "JSON Verifiable",
        }
        groups = [name for name, src in data["sources"].items() if src["tokens"]]
        columns = ["N"] + [labels.get(name, name) for name in groups]
        layouts = [None]
    else:
        groups = args["fractions"]
        columns = ["N"] + [f"{100 * f:g}%" for f in groups]
        layouts = args["sparse_layout"]
        yield " / ".join(layouts)

    points = {
        (
            p["max_candidates"],
            p["n"],
            p.get("dataset", p.get("fraction")),
            p.get("layout"),
        ): p["speedup"]
        for p in data["points"]
    }
    for limit in args["max_candidates"]:
        for key in METRICS:
            yield f"### {key.title()} speedup (C = {limit})"
            rows = []
            for n in args["rows"]:
                row = [str(n)]
                for group in groups:
                    row.append(
                        " / ".join(
                            f"{points[limit, n, group, layout][key]:.2f}×"
                            for layout in layouts
                        )
                    )
                rows.append(row)
            yield markdown_table(columns, rows)


def save_results(data, output):
    (output / "summary.json").write_text(
        json.dumps(data, indent=2, allow_nan=False), encoding="utf-8"
    )
    trials = data["args"]["trials"]
    sections = [
        f"## {data['benchmark'].title()} ({trials} trials)",
        "Speedup = median dense time / median sparse time.",
        *speedup_tables(data),
    ]
    if trials > 1 and data["points"]:
        spreads = []
        for point in data["points"]:
            times = point["trials_ms"]
            ratios = [
                a / b for a, b in zip(times["dense_joint"], times["joint"], strict=True)
            ]
            spreads.append(max(ratios) / min(ratios) - 1)
        sections.append(
            f"Joint speedup variation (max/min - 1 across trials): "
            f"median {np.median(spreads):.2%}, max {max(spreads):.2%}."
        )
    fields = ["Input", "C", "N", "Rows", "Batches", "Trial"]
    for metric in METRICS:
        fields.extend([f"Dense {metric}", f"Sparse {metric}"])
    rows = []
    for p in data["points"]:
        label = p.get("dataset") or f"{p['layout']} {p['fraction']:.1%}"
        for i in range(trials):
            row = [
                label,
                str(p["max_candidates"]),
                str(p["n"]),
                str(p["rows"]),
                str(p["batches"]),
                str(i + 1),
            ]
            for metric in METRICS:
                for prefix in ("dense_", ""):
                    row.append(f"{p['trials_ms'][prefix + metric][i]:.6f}")
            rows.append(row)
    sections.extend(
        [
            "<details>\n<summary>Raw timings (ms per trial)</summary>",
            markdown_table(fields, rows),
            "</details>",
        ]
    )
    table = "\n\n".join(sections) + "\n"
    (output / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")


def prepare_inputs(args):
    model_shape(args)
    if max(args.max_candidates) >= args.vocab_size:
        raise ValueError("Candidate limits must be smaller than vocabulary")
    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    weight = torch.randn(
        (args.vocab_size, args.hidden_size), dtype=dtype, device="cuda"
    )
    weight.mul_(args.hidden_size**-0.5)
    hidden = torch.randn((max(args.rows), args.hidden_size), dtype=dtype, device="cuda")
    tokenizer = info = None
    if args.tokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer, trust_remote_code=args.trust_remote_code
        )
        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=args.vocab_size)
    return hidden, weight, tokenizer, info


def run(args):
    module = kernels()
    hidden, weight, tokenizer, info = prepare_inputs(args)
    options = sampling_options(args, module)
    whitespace = None
    if args.datasets:
        whitespace = module.WhitespaceCandidates.from_vocab(
            info.decoded_vocab, weight, args.vocab_size
        )

    data = dict(
        schema_version=3,
        benchmark="replay" if args.datasets else "synthetic",
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        device=torch.cuda.get_device_name(),
        versions={
            p: version(p) for p in ("torch", "transformers", "xgrammar", "numpy")
        },
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        whitespace_token_count=0 if whitespace is None else len(whitespace.ids),
        metric="Independent sample_head, project_head and sample_logits; median trial.",
        unit="ms/token" if args.datasets else "ms/batch",
        sources={},
        points=[],
    )
    if args.datasets:
        cases = replay_cases(args, tokenizer, info, data["sources"])
    else:
        ordinary = (
            np.arange(args.vocab_size)
            if info is None
            else np.flatnonzero(
                [bool(token.strip(b" \t\r\n")) for token in info.decoded_vocab]
            )
        )
        cases = synthetic_cases(args, ordinary)
    for point, batch in tqdm(cases, desc=data["benchmark"], unit="point"):
        measure(args, point, batch, module, hidden, weight, whitespace, options)
        data["points"].append(point)
    save_results(data, args.output)
    if not data["points"]:
        raise ValueError("No replayable references; see sources in summary.json")


def parse_bias(text):
    values = json.loads(text)
    if not isinstance(values, dict) or not all(
        key.isdecimal()
        and type(value) in (int, float)
        and abs(value) <= np.finfo(np.float32).max
        for key, value in values.items()
    ):
        raise argparse.ArgumentTypeError("Expected JSON {token_id: finite bias}")
    return {int(key): float(value) for key, value in values.items()}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="JSON/JSONL file or HTTP(S) URL; optionally NAME=LOCATION",
    )
    parser.add_argument(
        "--limit",
        action="append",
        default=[],
        help="Optional per-file cap: 32 or NAME=32; 0 means all records",
    )
    parser.add_argument("--tokenizer", help="Tokenizer directory or HF ID")
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--rows", type=int, nargs="+", default=ROWS)
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0, 0.25, 0.5, 0.75, 1],
        help="Synthetic sparse-row fractions; used without --dataset",
    )
    parser.add_argument(
        "--sparse-layout",
        choices=("fixed", "bernoulli"),
        nargs="+",
        default=["fixed"],
        help="Synthetic batches: fixed floor(N*fraction), or independent per row",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        nargs="+",
        default=[int(os.getenv("VLLM_GRAMMAR_SPARSE_HEAD_MAX_CANDIDATES", "32"))],
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20, help="0 or -1 disables")
    parser.add_argument("--top-p", type=float, default=0.9, help="1 disables")
    parser.add_argument("--min-p", type=float, default=0.0, help="0 disables")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument(
        "--logit-bias", type=parse_bias, help="JSON e.g. '{\"42\":1.5}'"
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
        help="Maximum number of batches per timing window",
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--batches", type=int, help="Override synthetic batch count")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("result"))
    args = parser.parse_args(argv)
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative")
    if args.top_k < -1 or not 0 < args.top_p <= 1 or not 0 <= args.min_p <= 1:
        parser.error("Require top-k >= -1, top-p in (0,1], min-p in [0,1]")
    if args.temperature == 0:
        # Match vLLM's greedy normalization; do not time unused dense filters.
        args.top_k, args.top_p, args.min_p = 0, 1.0, 0.0
    if (
        not 0 < args.repetition_penalty < math.inf
        or not -2 <= args.frequency_penalty <= 2
        or not -2 <= args.presence_penalty <= 2
    ):
        parser.error(
            "Repetition penalty must be positive, frequency/presence in [-2,2]"
        )
    if args.batches is not None and (args.batches < 1 or args.dataset):
        parser.error("--batches must be positive and is only for synthetic inputs")
    limits, cap = {}, 0
    for value in args.limit:
        name, sep, count = value.rpartition("=")
        if not count.isdecimal():
            parser.error("Limits must be nonnegative integers")
        if sep:
            limits[name] = int(count)
        else:
            cap = int(count)
    args.datasets = []
    for location in args.dataset:
        named = not location.startswith(("https://", "http://")) and "=" in location
        name, location = (
            location.split("=", 1)
            if named
            else (Path(location.split("?", 1)[0]).stem, location)
        )
        args.datasets.append(
            dict(name=name, path=location, limit=limits.get(name, cap))
        )
    names = [spec["name"] for spec in args.datasets]
    if not all(names) or len(names) != len(set(names)) or limits.keys() - set(names):
        parser.error("Use unique dataset names and limits for selected files")
    if min(*args.rows, *args.max_candidates, args.iterations, args.trials) < 1:
        parser.error("Row/candidate counts and timing repetitions must be positive")
    if any(v is not None and v < 1 for v in (args.vocab_size, args.hidden_size)):
        parser.error("Model dimensions must be positive")
    if args.seed < 0 or any(not 0 <= f <= 1 for f in args.fractions):
        parser.error("Seed must be nonnegative and fractions must be in [0,1]")
    if not args.tokenizer and (
        args.datasets or not (args.vocab_size and args.hidden_size)
    ):
        parser.error(
            "Replay requires --tokenizer; synthetic requires dimensions or tokenizer"
        )
    args.rows = sorted(set(args.rows))
    args.fractions = sorted(set(args.fractions))
    args.sparse_layout = list(dict.fromkeys(args.sparse_layout))
    args.max_candidates = list(dict.fromkeys(args.max_candidates))
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("Head benchmarks require CUDA")
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        run(args)


if __name__ == "__main__":
    main()
