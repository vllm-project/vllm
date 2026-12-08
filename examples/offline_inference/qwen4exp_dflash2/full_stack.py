"""Check a Qwen3.8 CUDA build, serve real chat requests, and verify DDTree progress."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
FROZEN = json.loads((REF / "final-v8.json").read_text())
NATIVE = {
    "Q38_D2_CUBIN": "q38_d2.cubin",
    "Q38_DFP4_CUBIN": "q38_fp4gemv.cubin",
    "Q38_RESHC_CUBIN": "q38_reshc_m16z.cubin",
    "Q38_RESGEMV_CUBIN": "q38_resgemv_m16d.cubin",
}
PROMPTS = [
    "List the first twenty square numbers and explain how they are generated.",
    "请用中文分四点解释夜间观星为什么需要避免光污染。",
]
COUNTER = re.compile(
    r"^(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens)_total)"
    r"(?:\{[^}]*\})?\s+([^ ]+)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while part := f.read(8 << 20):
            h.update(part)
    return h.hexdigest()


def saved(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def file(path):
    require(path.is_file(), f"Missing required file: {path}")
    return path


def parameters(args):
    from draft.settings import draft_settings

    ref_paths = {}
    env = dict(FROZEN["environment"])
    for key, name in list(env.items()):
        if key.endswith("_PLANS"):
            path = file(REF / name)
            require(
                sha(path) == FROZEN["asset_sha256"][path.name],
                f"Plan SHA-256 mismatch: {path}",
            )
            env[key] = str(path)
            ref_paths[key] = str(path)
    package = args.source.resolve() / "vllm"
    required = [
        "model_executor/models/qwen3_dflash2.py",
        "v1/worker/gpu/spec_decode/tree_dyn.py",
        "q38_fp4gemv.py",
        "q38_gdn_mtp.py",
        "q38_nvfp4_moe.py",
    ]
    for name in required:
        file(package / name)
    native = args.native_dir.resolve() if args.native_dir else package
    hashes = {}
    if args.tree == "fused":
        require(
            args.width == 8 and not args.target_only,
            "The fused V8 tree requires a speculative request",
        )
        leaf = native / "v1/worker/gpu/spec_decode/dflash2"
        image = file(leaf / "q38_async_v8.cubin")
        manifest = json.loads(file(leaf / "native_ddtree_build.json").read_text())
        require(
            manifest.get(image.name) == sha(image),
            "The fused V8 tree image differs from its build manifest",
        )
        hashes[image.name] = sha(image)
    if args.ple_kv_v8:
        require(
            args.width == 8 and not args.target_only,
            "PLE projection requires a V8 tree",
        )
        image = file(package / "q38_ple_kv_v8.cubin")
        require(
            image.read_bytes()[:4] == b"\x7fELF", "Invalid PLE projection CUDA image"
        )
        env["Q38_PLE_KV_V8"] = "1"
        hashes[image.name] = sha(image)
    for key, name in NATIVE.items():
        path = file(native / name)
        with path.open("rb") as f:
            require(f.read(4) == b"\x7fELF", f"Not a CUDA ELF: {path}")
        hashes[name] = sha(path)
        env[key] = str(path)
        if args.historical_hashes:
            require(
                hashes[name] == FROZEN["native_sha256"][name],
                f"Frozen native digest differs: {path}",
            )
    target = args.model.resolve()
    draft = args.drafter.resolve()
    expected = dict(
        line.split(maxsplit=1)[::-1]
        for line in (REF / "target.sha256").read_text().splitlines()
    )
    for name in expected:
        file(target / name)
    idx = json.loads(file(target / "model.safetensors.index.json").read_text())
    require(
        set(idx["weight_map"].values()) <= set(expected),
        "Model index references unrecognized or missing shards",
    )
    for name in [
        "config.json",
        "HYBRID.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ]:
        require(
            sha(target / name) == expected[name],
            f"Frozen target metadata mismatch: {name}",
        )
    dc = json.loads(file(draft / "config.json").read_text())
    require(
        "DFlash2DraftModel" in dc.get("architectures", [])
        and dc.get("hidden_size") == 2560,
        f"Expected Qwen3.8 DFlash2 drafter, got {draft}",
    )
    df = file(draft / "model.safetensors")
    if args.verify_weights:

        def verify(name):
            require(
                sha(target / name) == expected[name],
                f"Frozen target SHA-256 mismatch: {name}",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(verify, expected))
        require(
            sha(df) == FROZEN["drafter_sha256"],
            f"Frozen drafter SHA-256 mismatch: {df}",
        )
    if args.width != 8:
        env.update(Q38_CONV_TREE_ANC="1", Q38_PLE_TREE_GATHER="1")
    draft_options = draft_settings(
        width=args.width,
        head="bf16" if args.target_only else args.head,
        body=args.body,
        tree=args.tree,
        model=str(draft),
        factors=args.factor,
    )
    env.update(draft_options["environment"])
    if env.get("Q38_SPH4"):
        factor = file(Path(env["Q38_SPH4"]))
        factor_digest = sha(factor)
        if args.historical_hashes:
            require(
                args.head == "sph4-r128"
                and factor_digest == FROZEN["asset_sha256"]["sph4_dfl_r128_s32768.pt"],
                f"Expected measured r128 sparse-head factor bytes: {factor}",
            )
    else:
        factor_digest = None
    cmd = [
        sys.executable,
        "-P",  # Keep the checkout in the current directory from shadowing the wheel.
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(target),
        "--served-model-name",
        "q38",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--max-num-seqs",
        "2" if args.width == 64 else "64",
        "--gpu-memory-utilization",
        "0.98" if args.width == 64 else "0.95",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--speculative-config",
        json.dumps(draft_options["speculative_config"]),
        "--max-num-batched-tokens",
        "4096",
        "--no-enable-prefix-caching",
    ]
    if args.target_only:
        index = cmd.index("--speculative-config")
        del cmd[index : index + 2]
    if args.width == 64:
        cmd += ["--max-model-len", "37440"]
    return (
        env,
        cmd,
        dict(
            source=str(package),
            target=str(target),
            drafter=str(draft),
            native_sha256=hashes,
            factor_sha256=factor_digest,
            target_only=args.target_only,
            verified_all_weights=args.verify_weights,
            expected_target_files=len(expected),
        ),
    )


def request(base, endpoint, payload=None, timeout=180):
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    r = Request(
        base + endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers=headers,
    )
    with urlopen(r, timeout=timeout) as res:
        return res.read().decode()


def counters(body):
    out = {}
    for line in body.splitlines():
        m = COUNTER.match(line)
        if m:
            out[m[1]] = out.get(m[1], 0) + int(float(m[2]))
    return out


def smoke_port(requested):
    # vLLM also uses SO_REUSEADDR. A completed connection can stay in
    # TIME_WAIT after its listener exited, while a live listener must still fail.
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", requested))
        listener.listen()
        return listener.getsockname()[1]


def run_gpu(args, env, cmd, report):
    import torch

    require(
        torch.cuda.is_available(),
        "CUDA unavailable; reserve one RTX PRO 6000 Blackwell Server Edition (SM120).",
    )
    require(
        torch.accelerator.device_count() == 1,
        "Select one GPU with CUDA_VISIBLE_DEVICES.",
    )
    name = torch.cuda.get_device_name(0)
    require(
        "RTX PRO 6000" in name
        and "Server Edition" in name
        and torch.cuda.get_device_capability(0) == (12, 0),
        f"Expected RTX PRO 6000 Blackwell Server Edition SM120; got {name} "
        f"SM{torch.cuda.get_device_capability(0)}",
    )
    import vllm

    source = Path(report["source"])
    for name in [
        "q38_fp4gemv.py",
        "model_executor/models/qwen3_dflash2.py",
        "v1/worker/gpu/spec_decode/tree_dyn.py",
    ]:
        loaded = file(Path(vllm.__file__).resolve().parent / name)
        require(
            sha(loaded) == sha(source / name),
            f"Active vLLM Python does not match candidate source: {loaded}. "
            "Install the integration checkout.",
        )
    versions = {k: metadata.version(k) for k in FROZEN["versions"]}
    expected = FROZEN["versions"]
    require(
        versions["flashinfer-python"] == expected["flashinfer-python"]
        and versions["triton"] == expected["triton"]
        and torch.__version__ == expected["torch"],
        f"Expected runtime {expected}; got {versions}, torch {torch.__version__}",
    )
    process_env = {k: v for k, v in os.environ.items() if not k.startswith("Q38_")}
    process_env.update(env)
    process_env.update(
        HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1", PYTHONDONTWRITEBYTECODE="1"
    )
    cache = args.cache.resolve()
    for key, rel in {
        "XDG_CACHE_HOME": "xdg",
        "CUDA_CACHE_PATH": "cuda",
        "TORCH_HOME": "torch-home",
        "TORCHINDUCTOR_CACHE_DIR": "torch",
        "TRITON_CACHE_DIR": "triton",
        "VLLM_CACHE_ROOT": "vllm",
        "FLASHINFER_WORKSPACE_BASE": "flashinfer",
        "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR": "autotune",
        "HUMMING_CACHE_DIR": "humming/cache",
        "HUMMING_TMP_DIR": "humming/tmp",
        "HF_HOME": "hf",
    }.items():
        process_env[key] = os.environ.get(key, str(cache / rel))
    if args.action == "serve":
        os.execvpe(cmd[0], cmd, process_env)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    process_env["VLLM_LOG_STATS_INTERVAL"] = "1"
    cmd = cmd + ["--cudagraph-metrics"]
    if not args.target_only:
        profile = dict(
            profiler="torch",
            torch_profiler_dir=str(out / "traces"),
            torch_profiler_activities=["CUDA"],
            torch_profiler_with_stack=False,
            torch_profiler_dump_cuda_time_total=False,
            ignore_frontend=True,
        )
        cmd += ["--profiler-config", json.dumps(profile)]
    if not args.target_only:
        cmd += ["--per-request-spec-decode-metrics", "detailed"]
    report.update(
        versions=versions,
        torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),
        command=cmd,
        environment=env,
    )
    saved(out / "config.json", report)
    with (out / "server.log").open("w") as log:
        server = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=out,
            env=process_env,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.timeout
            while time.monotonic() < deadline:
                require(
                    server.poll() is None,
                    f"Server exited with {server.returncode}. See {out / 'server.log'}",
                )
                try:
                    if "q38" in [
                        m["id"]
                        for m in json.loads(request(base, "/v1/models", timeout=3))[
                            "data"
                        ]
                    ]:
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(2)
            else:
                raise ValueError(
                    f"Server did not become ready within {args.timeout}s. "
                    f"See {out / 'server.log'}"
                )
            before = counters(request(base, "/metrics"))
            replies = []
            prefix = "Keep the following record for the next question. " + " ".join(
                f"Entry {i} is blue." for i in range(96)
            )
            for prompt in PROMPTS:
                reply = json.loads(
                    request(
                        base,
                        "/v1/chat/completions",
                        dict(
                            model="q38",
                            messages=[
                                dict(role="system", content=prefix),
                                dict(role="user", content=prompt),
                            ],
                            temperature=0,
                            max_tokens=96,
                            return_token_ids=True,
                        ),
                    )
                )
                require(
                    reply["choices"] and reply["usage"]["completion_tokens"] > 0,
                    "Chat returned no tokens",
                )
                ids = reply["prompt_token_ids"]
                generated = reply["choices"][0]["token_ids"]
                require(
                    ids and len(generated) == reply["usage"]["completion_tokens"],
                    "Missing per-request token IDs",
                )
                replies.append(reply)
                if args.target_only:
                    continue
                spec = reply["metrics"]["speculative_decoding"]
                require(
                    spec["num_spec_tokens"] == args.width - 1
                    and max(spec["per_step_drafted"]) == args.width - 1,
                    f"Per-request draft width mismatch for V{args.width}: {spec}",
                )
                require(
                    len(spec["per_step_accepted"]) == spec["num_spec_steps"]
                    and sum(spec["per_step_accepted"])
                    == spec["num_accepted_draft_tokens"],
                    "Per-request acceptance mismatch",
                )
            saved(out / "replies.json", replies)
            keys = [
                "vllm:spec_decode_num_" + k + "_total"
                for k in ("drafts", "draft_tokens", "accepted_tokens")
            ]
            delta = {}
            if not args.target_only:
                for _ in range(15):
                    after = counters(request(base, "/metrics"))
                    delta = {k: after.get(k, 0) - before.get(k, 0) for k in keys}
                    if delta[keys[2]] > 0:
                        break
                    time.sleep(1)
                steps, drafted, accepted = (delta[k] for k in keys)
                require(
                    steps > 0
                    and 0 < accepted <= drafted
                    and drafted == steps * (args.width - 1),
                    f"Unexpected DDTree counters: {delta}",
                )
            shared = 0
            for x, y in zip(*(r["prompt_token_ids"] for r in replies)):
                if x != y:
                    break
                shared += 1
            require(
                shared > 256,
                f"Expected a real shared chat prefix; observed {shared} token IDs",
            )
            graph_rows = []
            for _ in range(10):
                logs = (out / "server.log").read_text(errors="replace")
                for tokens, padded, mode, count in re.findall(
                    r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*\d+\s*\|"
                    r"\s*([A-Za-z_.]+)\s*\|\s*(\d+)\s*\|",
                    logs,
                ):
                    if (
                        int(tokens) == (1 if args.target_only else args.width)
                        and mode.split(".")[-1] == "FULL"
                        and int(count) > 0
                    ):
                        graph_rows.append(
                            dict(
                                tokens=int(tokens),
                                padded=int(padded),
                                mode=mode,
                                count=int(count),
                            )
                        )
                if graph_rows:
                    break
                time.sleep(1)
            require(
                graph_rows,
                f"No real FULL CUDA-graph dispatch at width {args.width}. "
                f"See {out / 'server.log'}",
            )

            for marker in (
                (["DFlash2-DDTree"] if not args.target_only else [])
                + ["Using FlashInfer GDN prefill kernel"]
                + ([FROZEN["sparse_log_marker"]] if env.get("Q38_SPH4") else [])
            ):
                require(
                    marker in logs,
                    f"Missing backend witness {marker!r} in {out / 'server.log'}",
                )
            witness = None
            if not args.target_only:
                from tree_trace import kernel_witness

                request(base, "/start_profile", {})
                try:
                    probe = json.loads(
                        request(
                            base,
                            "/v1/chat/completions",
                            dict(
                                model="q38",
                                messages=[dict(role="user", content=PROMPTS[0])],
                                temperature=0,
                                max_tokens=12,
                                ignore_eos=True,
                                return_token_ids=True,
                            ),
                        )
                    )
                    saved(out / "profile_request.json", probe)
                finally:
                    request(base, "/stop_profile", {}, timeout=300)
                witness = kernel_witness(out / "traces", args.width, args.tree)
                saved(out / "tree-kernels.json", witness)
                if args.ple_kv_v8:
                    require(
                        witness["observed_verify_kernels"]["ple_kv_v8"],
                        "No layer-1 V8 PLE projection was observed in the GPU trace",
                    )
                require(
                    witness["passed"],
                    f"No GPU kernel witness for {args.tree} V{args.width}. "
                    f"See {out / 'tree-kernels.json'}",
                )
            saved(
                out / "result.json",
                dict(
                    passed=True,
                    tree_kernel_witness=witness,
                    requests=len(replies),
                    width=1 if args.target_only else args.width,
                    target_only=args.target_only,
                    shared_prompt_prefix=shared,
                    graph_dispatches=graph_rows,
                    speculative_counters=delta,
                ),
            )
            print(
                f"PASS, {len(replies)} chat requests, shared input prefix {shared} "
                f"tokens, counters {delta}"
            )
        finally:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "serve", "smoke"))
    p.add_argument(
        "--ple-kv-v8",
        action="store_true",
        help=(
            "Use the optional layer-1 BF16 K/V projection for "
            "single-request V8 verification"
        ),
    )
    p.add_argument("--source", type=Path, default=HERE.parents[2])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--drafter", type=Path, required=True)
    p.add_argument(
        "--target-only",
        action="store_true",
        help="Run the target greedy reference with speculative decoding disabled",
    )
    p.add_argument(
        "--factor",
        type=Path,
        help="Calibration factor file for the selected sparse head",
    )
    p.add_argument("--width", type=int, choices=(8, 16, 32, 64), default=8)
    p.add_argument(
        "--tree", choices=("frozen", "native", "device", "fused"), default="frozen"
    )
    p.add_argument(
        "--head",
        choices=("bf16", "nvfp4", "sph4-r128", "sph4-r256"),
        default="sph4-r128",
    )
    p.add_argument("--body", choices=("bf16", "nvfp4"), default="nvfp4")
    p.add_argument(
        "--native-dir", type=Path, help="Directory of the four SM120 CUDA binaries"
    )
    p.add_argument(
        "--historical-hashes",
        action="store_true",
        help="Require original compiler output and r128 calibration bytes",
    )
    p.add_argument(
        "--verify-weights",
        action="store_true",
        help="Read and verify 100 GiB of local weight bytes",
    )
    p.add_argument(
        "--host", default="127.0.0.1", help="Bind address for the serving process"
    )
    p.add_argument(
        "--port",
        type=int,
        help="TCP port (serve defaults to 8114, smoke to an available port)",
    )
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument(
        "--output", type=Path, help="New output directory for smoke evidence"
    )
    p.add_argument(
        "--cache",
        type=Path,
        help="Scratch cache root; explicit cache environment variables take precedence",
    )
    args = p.parse_args()
    if args.action in ("serve", "smoke") and not args.cache:
        p.error("serve and smoke require --cache")
    if args.action == "smoke" and args.host != "127.0.0.1":
        p.error("smoke uses the loopback address 127.0.0.1")
    if args.action == "smoke" and not args.output:
        p.error("smoke needs a new --output directory")
    if args.port is not None and not 0 <= args.port <= 65535:
        p.error("--port must be between 0 and 65535")
    try:
        if args.action == "smoke":
            args.port = smoke_port(args.port or 0)
        elif args.port is None:
            args.port = 8114
        env, cmd, report = parameters(args)
        if args.action in ("serve", "smoke"):
            run_gpu(args, env, cmd, report)
        else:
            print(json.dumps(dict(**report, command=cmd, environment=env), indent=2))
    except (ValueError, FileNotFoundError, ImportError, OSError, KeyError) as exc:
        p.exit(1, f"Q38 validation failed: {exc}\n")


if __name__ == "__main__":
    main()
