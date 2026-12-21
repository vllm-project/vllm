# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare native and layer-wide HiSparse caching on two CUDA GPUs."""

import argparse
import json
import os
import subprocess
import sys
import time
from hashlib import file_digest
from pathlib import Path

from summarize import PASSES, POLICIES, print_summary, summarize
from workload import (
    CORPUS_REVISION,
    LENGTHS,
    REPO,
    digest,
    make_workload,
    resolve_corpus_revision,
)

TP_SIZE = 2


def _write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _read_json(path):
    return json.loads(path.read_text())


def _prepare_workload(args):
    from vllm.tokenizers import get_tokenizer

    revision = resolve_corpus_revision(args.corpus_revision)
    tokenizer = get_tokenizer(
        args.model,
        tokenizer_mode="qwen4",
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
    )
    workload = make_workload(tokenizer, revision, args.workload_multiplier)
    requests = workload["requests"]
    config = {
        "benchmark_checkout": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "model": args.model,
        "model_revision": args.revision,
        "trust_remote_code": args.trust_remote_code,
        "corpus_revision": revision,
        "output_tokens": args.output_tokens,
        "host_gib": args.host_pool_gib,
        "kv_bytes_per_rank": args.kv_cache_memory_bytes,
        "tensor_parallel_size": TP_SIZE,
        "max_num_seqs": args.max_num_seqs,
        "workload_multiplier": args.workload_multiplier,
        "workload": [
            {key: value for key, value in request.items() if key != "input_ids"}
            for request in requests
        ],
    }
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "workload.json", workload)
    _write_json(args.output_dir / "config.json", config)
    print(
        f"Prepared {len(requests)} prompts and {len(workload['warmups'])} warmups "
        f"from {revision}.",
        flush=True,
    )
    return config


def _run_policy(output_dir, policy):
    import torch

    from vllm import LLM, SamplingParams, TokensPrompt, __version__
    from vllm import _C_stable_libtorch as extension
    from vllm.config import AttentionConfig, KVTransferConfig

    if not hasattr(torch.ops._C_cache_ops, "hisparse_layer_lru"):
        raise RuntimeError(
            "Build or install vLLM with the layer-wide LRU CUDA extension."
        )
    if torch.accelerator.device_count() < TP_SIZE:
        raise RuntimeError("The benchmark requires two visible CUDA GPUs.")
    library = Path(extension.__file__).resolve()
    with library.open("rb") as native_library:
        library_hash = file_digest(native_library, "sha256").hexdigest()
    config = _read_json(output_dir / "config.json")
    workload = _read_json(output_dir / "workload.json")
    requests = workload["requests"]
    target = output_dir / policy
    target.mkdir()
    _write_json(
        target / "runtime.json",
        {
            "vllm_version": __version__,
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpus": [torch.cuda.get_device_name(index) for index in range(TP_SIZE)],
            "cuda_extension_sha256": library_hash,
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
        },
    )
    output_tokens = config["output_tokens"]
    shared = policy == "layer-lru"
    transfer = {"host_pool_gib": config["host_gib"], "layer_hot_cache": shared}
    llm = LLM(
        model=config["model"],
        revision=config["model_revision"],
        trust_remote_code=config["trust_remote_code"],
        tensor_parallel_size=TP_SIZE,
        worker_extension_cls="hisparse_ab_worker.Extension",
        language_model_only=True,
        disable_custom_all_reduce=True,
        moe_backend="triton",
        enable_flashinfer_autotune=False,
        enforce_eager=True,
        seed=0,
        max_model_len=max(LENGTHS) + output_tokens + 64,
        max_num_seqs=config.get("max_num_seqs", 64),
        max_num_batched_tokens=4096,
        kv_cache_memory_bytes=config["kv_bytes_per_rank"],
        kv_cache_dtype="fp8_e4m3",
        attention_config=AttentionConfig(indexer_kv_dtype="fp8"),
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        disable_log_stats=False,
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config=transfer,
        ),
    )
    prompts = [TokensPrompt(prompt_token_ids=r["input_ids"]) for r in requests]
    warmups = [TokensPrompt(prompt_token_ids=ids) for ids in workload["warmups"]]
    warmup = SamplingParams(temperature=0, max_tokens=1, detokenize=False)
    sampling = SamplingParams(
        temperature=0, max_tokens=output_tokens, ignore_eos=True, detokenize=False
    )
    llm.generate(warmups[:2], warmup, use_tqdm=False)

    for phase in PASSES:
        deadline = time.monotonic() + 20
        while not llm.reset_prefix_cache(reset_connector=True):
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "HiSparse did not release its KV pages before reset."
                )
            time.sleep(0.2)
        llm.generate(warmups, warmup, use_tqdm=False)
        reservation = llm.collective_rpc(
            "reserve_ab_workspace", args=(shared, str(library))
        )
        if [rank["rank"] for rank in reservation] != list(range(TP_SIZE)):
            raise RuntimeError(
                "Workspace reservations did not come from both TP ranks."
            )
        if shared:
            native = _read_json(output_dir / "native" / f"{phase}.json")
            if reservation != native["workspace"]:
                raise RuntimeError(
                    f"{phase}: native and shared workspace budgets differ."
                )

        counted = phase == "h2d"
        if counted:
            llm.collective_rpc("start_ab_counter")
        print(f"Starting {policy}/{phase}", flush=True)
        start = time.monotonic()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        elapsed = time.monotonic() - start
        counters = llm.collective_rpc("stop_ab_counter") if counted else None
        if counted and (
            [r["rank"] for r in counters] != list(range(TP_SIZE))
            or any(r["decode_kv_h2d_bytes"] <= 0 for r in counters)
            or any((r["shared_calls"] > 0) != shared for r in counters)
        ):
            raise RuntimeError("The H2D pass did not exercise the expected policy.")

        records = []
        for request, output in zip(requests, outputs, strict=True):
            tokens = list(output.outputs[0].token_ids)
            metrics = output.metrics
            if (
                digest(output.prompt_token_ids) != request["prompt_sha256"]
                or len(tokens) != output_tokens
                or metrics is None
                or not metrics.last_token_ts > metrics.first_token_ts > 0
            ):
                raise RuntimeError(f"Invalid measurement for {request['name']}.")
            records.append(
                {
                    **{k: v for k, v in request.items() if k != "input_ids"},
                    "cached_tokens": output.num_cached_tokens,
                    "tpot_ms": (metrics.last_token_ts - metrics.first_token_ts)
                    * 1000
                    / (output_tokens - 1),
                    "preemptions": metrics.num_preemptions,
                    "token_ids": tokens,
                }
            )
        _write_json(
            target / f"{phase}.json",
            {
                "policy": policy,
                "pass": phase,
                "wall_seconds": elapsed,
                "output_tokens": len(records) * output_tokens,
                "workspace": reservation,
                "counters": counters,
                "requests": records,
            },
        )
        print(f"Finished {policy}/{phase} in {elapsed:.2f}s", flush=True)


def _run_comparison(args, config):
    script = Path(__file__).resolve()
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(script.parent), os.environ.get("PYTHONPATH")))
        ),
        "PYTHONSAFEPATH": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    env.setdefault("OMP_NUM_THREADS", "4")
    for policy in POLICIES:
        log = args.output_dir / f"{policy}.log"
        print(f"Running {policy}. Log: {log}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(
                [
                    sys.executable,
                    "-P",
                    "-u",
                    str(script),
                    "--model",
                    args.model,
                    "--output-dir",
                    str(args.output_dir),
                    "--policy",
                    policy,
                ],
                env=env,
                cwd=args.output_dir,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode:
            raise RuntimeError(
                f"{policy} exited with status {result.returncode}. See {log}."
            )
    native, shared = (
        _read_json(args.output_dir / policy / "runtime.json") for policy in POLICIES
    )
    if native != shared:
        raise RuntimeError(
            "The two policies did not use the same runtime or CUDA build."
        )
    summary = summarize(args.output_dir, config)
    _write_json(args.output_dir / "summary.json", summary)
    print_summary(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Qwen4 model ID or local path")
    parser.add_argument("--revision", help="Model and tokenizer revision")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Empty directory"
    )
    parser.add_argument("--corpus-revision", default=CORPUS_REVISION)
    parser.add_argument("--kv-cache-memory-bytes", type=int, default=4_724_464_025)
    parser.add_argument("--host-pool-gib", type=int, default=24)
    parser.add_argument("--output-tokens", type=int, default=384)
    parser.add_argument(
        "--max-num-seqs", type=int, default=64, help="Scheduler capacity (default: 64)"
    )
    parser.add_argument(
        "--workload-multiplier",
        type=int,
        choices=range(1, 5),
        default=1,
        help="Multiply the 64-prompt workload by this factor",
    )
    parser.add_argument(
        "--workload-only",
        action="store_true",
        help="Generate prompts without loading weights",
    )
    parser.add_argument("--policy", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.policy:
        _run_policy(args.output_dir, args.policy)
        return
    from vllm.v1.hisparse.whole_layer import MAX_BATCH_SIZE

    if not 1 <= args.max_num_seqs <= MAX_BATCH_SIZE:
        parser.error(f"--max-num-seqs must be between 1 and {MAX_BATCH_SIZE}.")
    if (
        args.output_tokens < 2
        or args.host_pool_gib <= 0
        or args.kv_cache_memory_bytes <= 0
    ):
        parser.error("Request at least two output tokens and positive cache budgets.")
    # Resolve local model paths before the policy subprocesses change directories.
    model = Path(args.model).expanduser()
    if model.is_dir():
        args.model = str(model.resolve())
    config = _prepare_workload(args)
    if not args.workload_only:
        _run_comparison(args, config)


if __name__ == "__main__":
    main()
