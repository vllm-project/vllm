# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GSM8K correctness test for CPU KV offloading on XPU.

Runs GSM8K twice on a server with `OffloadingConnector`, dropping the GPU
prefix cache (but not the CPU cache) between runs so the second run reloads
offloaded KV data from CPU. Corrupt reloaded KV drops accuracy below the
threshold, and the reload itself is asserted through the external-KV metric.

Usage:
    pytest -s -v evals/gsm8k/test_gsm8k_offloading_xpu.py
"""

import json
import time
from dataclasses import dataclass, field

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

from .gsm8k_eval import evaluate_gsm8k

if not current_platform.is_xpu():
    pytest.skip("Requires XPU", allow_module_level=True)

NUM_QUESTIONS = 200
NUM_FEWSHOT = 5

_OFFLOAD_SYNC_TIMEOUT = 60


def _kv_transfer_config(cpu_gib: int) -> str:
    return json.dumps(
        {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": cpu_gib << 30,
                "eviction_policy": "lru",
            },
        }
    )


def _reset_gpu_prefix_cache(base_url: str) -> None:
    """Drop the GPU prefix cache while keeping the CPU (connector) cache.

    The reset fails while asynchronous offload transfers still hold GPU
    blocks, so retry until it succeeds. Requires VLLM_SERVER_DEV_MODE=1.
    """
    deadline = time.monotonic() + _OFFLOAD_SYNC_TIMEOUT
    while True:
        resp = requests.post(
            f"{base_url}/reset_prefix_cache",
            params={"reset_external": "false"},
            timeout=30,
        )
        resp.raise_for_status()
        if resp.json().get("success"):
            return
        assert time.monotonic() < deadline, (
            f"prefix cache reset did not succeed within {_OFFLOAD_SYNC_TIMEOUT}s; "
            "async offload may be stuck"
        )
        requests.post(
            f"{base_url}/v1/completions",
            json={"prompt": "0", "max_tokens": 1, "temperature": 0},
            timeout=60,
        ).raise_for_status()


def _external_kv_tokens(base_url: str) -> float:
    metrics = requests.get(f"{base_url}/metrics", timeout=30)
    metrics.raise_for_status()
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in metrics.text.splitlines()
        if line.startswith("vllm:prompt_tokens_by_source_total{")
        and 'source="external_kv_transfer"' in line
    )


@dataclass(slots=True)
class OffloadingModelConfig:
    id: str
    model: str
    accuracy_threshold: float
    tolerance: float = 0.05
    extra_server_args: list[str] = field(default_factory=list)
    cpu_offload_gib: int = 4
    startup_timeout: int = 600


MODELS = [
    OffloadingModelConfig(
        id="offloading-gemma-4-e4b-it",
        model="google/gemma-4-E4B-it",
        accuracy_threshold=0.55,
        cpu_offload_gib=1,
    ),
    OffloadingModelConfig(
        id="offloading-gemma-4-e4b-it-tp2",
        model="google/gemma-4-E4B-it",
        accuracy_threshold=0.55,
        extra_server_args=["--tensor-parallel-size", "2"],
        cpu_offload_gib=2,
    ),
]


@pytest.mark.parametrize("cfg", MODELS, ids=lambda c: c.id)
def test_gsm8k_offloading_correctness(cfg: OffloadingModelConfig):
    if "--tensor-parallel-size" in cfg.extra_server_args:
        tp_size = int(
            cfg.extra_server_args[
                cfg.extra_server_args.index("--tensor-parallel-size") + 1
            ]
        )
        if current_platform.device_count() < tp_size:
            pytest.skip(f"Requires {tp_size} GPUs")

    server_args = [
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--enable-prefix-caching",
        "--no-disable-hybrid-kv-cache-manager",
        "--kv-transfer-config",
        _kv_transfer_config(cfg.cpu_offload_gib),
        "--disable-uvicorn-access-log",
        *cfg.extra_server_args,
    ]

    with RemoteOpenAIServer(
        cfg.model,
        server_args,
        # /reset_prefix_cache requires dev mode.
        env_dict={"VLLM_SERVER_DEV_MODE": "1"},
        max_wait_seconds=cfg.startup_timeout,
    ) as server:
        base_url = f"http://{server.host}:{server.port}"

        for run_idx in range(1, 3):
            results = evaluate_gsm8k(
                num_questions=NUM_QUESTIONS,
                num_shots=NUM_FEWSHOT,
                host=f"http://{server.host}",
                port=server.port,
            )

            print(
                f"GSM8K run {run_idx}/2 ({cfg.id}): "
                f"accuracy={results['accuracy']:.4f}, "
                f"invalid_rate={results['invalid_rate']:.3f}, "
                f"latency={results['latency']:.1f}s"
            )

            assert results["accuracy"] >= (cfg.accuracy_threshold - cfg.tolerance), (
                f"GSM8K run {run_idx}/2 accuracy "
                f"{results['accuracy']:.4f} below "
                f"{cfg.accuracy_threshold - cfg.tolerance:.4f}"
            )

            if run_idx == 1:
                _reset_gpu_prefix_cache(base_url)
                reloaded_before = _external_kv_tokens(base_url)
            else:
                assert _external_kv_tokens(base_url) > reloaded_before, (
                    "GSM8K run 2/2 did not reload KV through OffloadingConnector"
                )
