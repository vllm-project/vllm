# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Driver-side helpers to run the inference fleet as a standard `vllm serve`
process for the sharded-RDT examples.

The trainer reaches the server's weight-sync control plane over the RLHF HTTP
routes (`HTTPVLLMWeightSyncClient`); generation uses `/v1/completions`. RDT
still needs the workers to be RayExecutorV2 tensor-transport actors sharing the
trainer's Ray cluster, so the server is launched with the Ray v2 executor and
inherits this process's env (`address=auto`). These helpers run on the
driver; `FleetClient` also runs in the trainer's processes.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from vllm.distributed.weight_transfer import HTTPVLLMWeightSyncClient


class FleetClient:
    """Drives every deployment as one fleet: the trainer's weight sync client
    for more than one vLLM server."""

    def __init__(self, endpoints: list[str]) -> None:
        self._clients = [HTTPVLLMWeightSyncClient(e) for e in endpoints]

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        for rank, client in enumerate(self._clients):
            client.init_weight_transfer_engine(
                {**init_info, "replica_rank": rank, "num_replicas": len(self._clients)}
            )

    def pause_generation(self, mode: str = "keep", clear_cache: bool = True) -> None:
        for client in self._clients:
            client.pause_generation(mode, clear_cache)

    def resume_generation(self) -> None:
        for client in self._clients:
            client.resume_generation()

    def is_paused(self) -> bool:
        return all(client.is_paused() for client in self._clients)

    def start_weight_update(self) -> None:
        for client in self._clients:
            client.start_weight_update()

    def update_weights(self, update_info: dict) -> None:
        # side by side: under a route a deployment pulls from another one
        # while that one pulls from the trainer
        with ThreadPoolExecutor(len(self._clients)) as pool:
            list(pool.map(lambda c: c.update_weights(update_info), self._clients))

    def finish_weight_update(self, weight_version: str | None = None) -> None:
        for client in self._clients:
            client.finish_weight_update(weight_version)


def launch_vllm_serve(
    model: str,
    *,
    tensor_parallel_size: int = 1,
    data_parallel_size: int = 1,
    enable_expert_parallel: bool = False,
    port: int = 8000,
    # Leave headroom for the RDT receive arena, which vLLM doesn't reserve.
    gpu_memory_utilization: float = 0.7,
    extra_args: list[str] | None = None,
) -> subprocess.Popen:
    """Start `vllm serve` for the RDT inference fleet.

    `VLLM_SERVER_DEV_MODE` exposes the RLHF weight-sync routes; the Ray v2
    executor makes the workers tensor-transport actors (RDT's data plane). The
    child inherits our env, so it joins the same Ray cluster (RAY_ADDRESS below)
    and picks up the editable vLLM install via the venv interpreter.
    """
    import ray  # here only: the other helpers also serve examples without Ray

    vllm_bin = os.path.join(os.path.dirname(sys.executable), "vllm")
    if not os.path.exists(vllm_bin):
        vllm_bin = shutil.which("vllm") or "vllm"
    cmd = [
        vllm_bin,
        "serve",
        model,
        "--port",
        str(port),
        "--enforce-eager",
        "--load-format",
        "dummy",
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--distributed-executor-backend",
        "ray",
        "--weight-transfer-config",
        json.dumps({"backend": "sharded_rdt"}),
    ]
    if tensor_parallel_size > 1:
        cmd += ["--tensor-parallel-size", str(tensor_parallel_size)]
    # Only engage the DP-ray backend when actually data-parallel: DP=1 with
    # data_parallel_backend=ray forces vLLM's DP-placement path, which fails.
    if data_parallel_size > 1:
        cmd += [
            "--data-parallel-size",
            str(data_parallel_size),
            "--data-parallel-backend",
            "ray",
        ]
    if enable_expert_parallel:
        cmd.append("--enable-expert-parallel")
    if extra_args:
        cmd += extra_args
    env = dict(
        os.environ,
        VLLM_SERVER_DEV_MODE="1",
        # sharded RDT writes through the load plan, which needs direct reload
        VLLM_RELOAD_MODE="direct",
    )
    # Pin the child to THIS Ray cluster. vLLM's ray DP backend reaches Ray
    # through a bare ``ray.init()``, which STARTS a cluster rather than
    # attaching, so wherever we started Ray ourselves (a bare CI runner) the
    # workers would come up in a second cluster and never see the producer
    # actors -- the failure is an actor lookup that cannot succeed. A bare
    # ``ray.init()`` does honour RAY_ADDRESS, so hand it over explicitly.
    if ray.is_initialized():
        env["RAY_ADDRESS"] = ray.get_runtime_context().gcs_address
    # Let the server's Ray workers use the ambient interpreter/install rather
    # than a workspace snapshot working_dir. On an Anyscale dev workspace the
    # RAY_RUNTIME_ENV_HOOK injects a git snapshot as the workers' working_dir,
    # which shadows an editable vLLM install (its compiled .so is gitignored, so
    # the snapshot lacks it). No-op off Anyscale (the var is unset there).
    env.pop("RAY_RUNTIME_ENV_HOOK", None)
    print(f"[serve] launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=env)


def wait_for_server(
    endpoint: str, proc: subprocess.Popen, timeout: float = 1800
) -> None:
    """Block until `/health` returns 200, failing fast if the server exits."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited early (code {proc.returncode})")
        try:
            if requests.get(f"{endpoint}/health", timeout=5).status_code == 200:
                print("[serve] server is healthy", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("vllm serve did not become healthy in time")


def http_generate(
    endpoint: str, model: str, prompts: list[str], max_tokens: int = 16
) -> list[str]:
    """Greedy `/v1/completions` for each prompt; returns the generated texts."""
    outs = []
    for p in prompts:
        r = requests.post(
            f"{endpoint}/v1/completions",
            json={
                "model": model,
                "prompt": p,
                "max_tokens": max_tokens,
                "temperature": 0,
            },
            timeout=120,
        )
        r.raise_for_status()
        outs.append(r.json()["choices"][0]["text"])
    return outs


def shutdown_server(proc: subprocess.Popen) -> None:
    print("[serve] shutting down vllm serve", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
