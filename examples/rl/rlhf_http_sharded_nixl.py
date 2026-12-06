# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded-NIXL weight sync on TWO GPUs, one node, with no Ray: one trainer
process -> one `vllm serve`.

  * OpenAI-compatible API for inference requests
  * HTTP endpoints for the weight-transfer control plane
  * NIXL for the weight data plane

Layout:
  Inference — GPU 0, a plain `vllm serve` process this script starts
  Training  — GPU 1, a bf16 Hugging Face model in this process; its trainer
              engine starts the trainer server, a child process on the same
              GPU that the inference worker pulls from over NIXL

The model's WEIGHTS are never read: the trainer builds the config with a fixed
seed and the server runs `--load-format dummy`, so the sync is what is under
test and nothing is downloaded but the config and tokenizer. The trainer
publishes checkpoint names (`CheckpointNameSource`), as the sharded-RDT
examples do.

What it checks (a smoke test, not a numerical equivalence check):
  - generation CHANGES after the first sync — the weights really moved;
  - generation is UNCHANGED by a second sync — the reused plan is stable.

Run:
    python examples/rl/rlhf_http_sharded_nixl.py

The server runs with `VLLM_RELOAD_MODE=direct`; sharded NIXL requires direct
reload. Set `NIXL_MODEL` to a tiny model on small GPUs.
"""

import json
import os
import shutil
import subprocess
import sys
import time

import requests
import torch
from rdt_weight_source import CheckpointNameSource
from transformers import AutoConfig, AutoModelForCausalLM

from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.sharded_nixl_trainer import (
    ShardedNIXLTrainerInitInfo,
)

MODEL_NAME = os.environ.get("NIXL_MODEL", "Qwen/Qwen1.5-MoE-A2.7B")
VLLM_PORT = int(os.environ.get("NIXL_VLLM_PORT", "8100"))
VLLM_ENDPOINT = f"http://127.0.0.1:{VLLM_PORT}"
BUFFER_BYTES = int(os.environ.get("NIXL_BUFFER_BYTES", str(1 << 30)))
NUM_BUFFERS = int(os.environ.get("NIXL_NUM_BUFFERS", "2"))

# Physical GPU for the server; the trainer takes the next one.
SERVER_GPU = "0"
TRAINER_DEVICE = 1
INFERENCE_TP_SIZE = 1

PROMPTS = ["The capital of France is", "The future of AI is"]


def start_vllm_server() -> subprocess.Popen:
    """Start `vllm serve` as a plain process on the server's GPU."""
    vllm_bin = os.path.join(os.path.dirname(sys.executable), "vllm")
    if not os.path.exists(vllm_bin):
        vllm_bin = shutil.which("vllm") or "vllm"
    cmd = [
        vllm_bin,
        "serve",
        MODEL_NAME,
        "--port",
        str(VLLM_PORT),
        "--enforce-eager",
        "--load-format",
        "dummy",
        # Leave headroom for the receive arena, which vLLM doesn't reserve.
        "--gpu-memory-utilization",
        "0.7",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "8",
        "--weight-transfer-config",
        json.dumps({"backend": "sharded_nixl"}),
    ]
    if INFERENCE_TP_SIZE > 1:
        cmd += ["--tensor-parallel-size", str(INFERENCE_TP_SIZE)]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=SERVER_GPU,
        # Exposes the weight-transfer and pause/resume endpoints.
        VLLM_SERVER_DEV_MODE="1",
        # sharded NIXL writes through the load plan, which needs direct reload
        VLLM_RELOAD_MODE="direct",
    )
    print(f"[serve] launching: {' '.join(cmd)}", flush=True)
    return subprocess.Popen(cmd, env=env)


def wait_for_server(proc: subprocess.Popen, timeout: float = 1800) -> None:
    """Block until `/health` returns 200, failing fast if the server exits."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited early (code {proc.returncode})")
        try:
            if requests.get(f"{VLLM_ENDPOINT}/health", timeout=5).status_code == 200:
                print("[serve] server is healthy", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise RuntimeError("vllm serve did not become healthy in time")


def generate() -> list[str]:
    """Greedy `/v1/completions` for each prompt; returns the generated texts."""
    outs = []
    for prompt in PROMPTS:
        response = requests.post(
            f"{VLLM_ENDPOINT}/v1/completions",
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "max_tokens": 16,
                "temperature": 0,
            },
            timeout=120,
        )
        response.raise_for_status()
        outs.append(response.json()["choices"][0]["text"])
    return outs


def sync(engine, label: str) -> None:
    """One weight sync with generation paused around it."""
    requests.post(f"{VLLM_ENDPOINT}/pause", params={"mode": "abort"}, timeout=60)
    t0 = time.perf_counter()
    engine.send_weights()
    print(f"[sync] {label} took {time.perf_counter() - t0:.3f}s", flush=True)
    requests.post(f"{VLLM_ENDPOINT}/resume", timeout=60)


def show(label: str, outputs: list[str]) -> None:
    print(f"[generate] {label}:")
    for prompt, text in zip(PROMPTS, outputs):
        print(f"  {prompt!r} -> {text!r}")


def main() -> None:
    print(
        f"[init] model {MODEL_NAME}, trainer on cuda:{TRAINER_DEVICE}, server "
        f"on GPU {SERVER_GPU}, buffer_bytes={BUFFER_BYTES}, "
        f"num_buffers={NUM_BUFFERS}",
        flush=True,
    )
    server = start_vllm_server()
    engine = None
    try:
        wait_for_server(server)
        before = generate()
        show("BEFORE sync (vLLM's own dummy init)", before)

        # The trainer server shares this process's device, so set it first.
        torch.accelerator.set_device_index(TRAINER_DEVICE)
        torch.manual_seed(0)
        config = AutoConfig.from_pretrained(MODEL_NAME)
        with torch.device("cuda"):
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)

        print("[sync] building the trainer engine...", flush=True)
        engine = WeightTransferTrainerFactory.trainer_init(
            ShardedNIXLTrainerInitInfo(
                rank=0,
                num_consumers=INFERENCE_TP_SIZE,
                buffer_bytes=BUFFER_BYTES,
                num_buffers=NUM_BUFFERS,
            ),
            client=HTTPVLLMWeightSyncClient(VLLM_ENDPOINT),
            source=CheckpointNameSource(model),
        )

        sync(engine, "iter 0")
        after = generate()
        show("AFTER sync (the trainer's weights)", after)

        # Sync again; the same weights again, so generation must not move.
        sync(engine, "iter 1")
        again = generate()

        # Greedy decoding, so both comparisons are exact.
        assert after != before, (
            f"generation did not change across the weight sync, so the sync "
            f"moved nothing: {before!r}"
        )
        assert again == after, (
            f"a second sync changed generation: {after!r} then {again!r}"
        )
        print("[ok] weights moved on sync 0 and were stable on sync 1")
    finally:
        if engine is not None:
            engine.shutdown()
        print("[serve] shutting down vllm serve", flush=True)
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()
