# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GSM8K correctness test for CPU KV offloading connectors.

Regression guard for stride computation bugs in the offloading worker
(e.g. https://github.com/vllm-project/vllm/pull/46888) and silent KV
cache data corruption during CPU offloading.  Runs GSM8K twice, dropping
the GPU prefix cache (but not the CPU cache) between runs so the second
run reloads offloaded KV data from CPU.  The reset only succeeds once
in-flight offload transfers have released their GPU blocks, so retrying
it until success also waits for offloading to complete.

Correctness is enforced via GSM8K accuracy on both runs: corrupt reloaded
KV drops accuracy below threshold.  The reload itself is only asserted for
configs with `assert_reload`, so elsewhere a silently skipped reload
(e.g. offloading disabled) would not be flagged.

Covers both KV offloading connectors (OffloadingConnector and
SimpleCPUOffloadConnector) across five architecture families, plus
UMBPStoreConnector on ROCm for Gemma 4, Qwen 3.8, GLM-5.3 (sparse MLA with
MTP) and GLM-5.3-Flash (hybrid KDA with MTP):
  - Hybrid Mamba (NemotronH: attention + Mamba)
  - Heterogeneous head dim (Gemma 4)
  - Hybrid GDN (Qwen 3.5: attention + GatedDeltaNet)
  - Compressed attention (DeepSeek-V4-Flash: CSA)
  - Pure MLA (DeepSeek-V2-Lite: TieringOffloadingSpec, TP=2, replicated
    single-slot host layout)

Usage:
    pytest -s -v evals/gsm8k/test_gsm8k_offloading.py
"""

import json
import time
from dataclasses import dataclass, field

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from tests.v1.kv_connector.umbp_test_utils import mori_has_umbp
from vllm.platforms import current_platform

from .gsm8k_eval import evaluate_gsm8k

if not current_platform.is_cuda_alike():
    pytest.skip("Requires CUDA or ROCm", allow_module_level=True)

NUM_QUESTIONS = 200
NUM_FEWSHOT = 5

_OFFLOAD_SYNC_TIMEOUT = 60


def _kv_transfer_config(
    connector: str, cpu_gib: int = 4, spec_name: str = "CPUOffloadingSpec"
) -> str:
    if connector == "OffloadingConnector":
        return json.dumps(
            {
                "kv_connector": "OffloadingConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "spec_name": spec_name,
                    "cpu_bytes_to_use": cpu_gib << 30,
                    "eviction_policy": "lru",
                },
            }
        )
    elif connector == "UMBPStoreConnector":
        return json.dumps(
            {
                "kv_connector": "UMBPStoreConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "mode": "embedded",
                    "capacity_bytes": cpu_gib << 30,
                },
            }
        )
    elif connector == "SimpleCPUOffloadConnector":
        return json.dumps(
            {
                "kv_connector": "SimpleCPUOffloadConnector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "cpu_bytes_to_use": cpu_gib << 30,
                },
            }
        )
    else:
        raise ValueError(f"Unknown connector: {connector}")


def _force_engine_step(base_url: str) -> None:
    """Force an engine step so completed offload transfers get processed."""
    requests.post(
        f"{base_url}/v1/completions",
        json={"prompt": "0", "max_tokens": 1, "temperature": 0},
        timeout=60,
    ).raise_for_status()


def _reset_gpu_prefix_cache(base_url: str) -> None:
    """Drop the GPU prefix cache while keeping the CPU (connector) cache, so
    the next run must reload KV data through the connector.

    The reset fails while asynchronous offload transfers still hold GPU
    blocks, so retry until it succeeds.  Requires VLLM_SERVER_DEV_MODE=1.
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
        _force_engine_step(base_url)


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
    connector: str
    accuracy_threshold: float
    tolerance: float = 0.05
    extra_server_args: list[str] = field(default_factory=list)
    env_dict: dict[str, str] = field(default_factory=dict)
    cpu_offload_gib: int = 4
    startup_timeout: int = 600
    spec_name: str = "CPUOffloadingSpec"
    assert_reload: bool = False
    num_shots: int = NUM_FEWSHOT
    max_tokens: int = 256
    use_chat_completions: bool = False
    chat_template_kwargs: dict[str, object] | None = None


MODELS = [
    # ── OffloadingConnector ──────────────────────────────────────────
    OffloadingModelConfig(
        id="offloading-nemotron-h-8b",
        model="nvidia/Nemotron-H-8B-Base-8K",
        connector="OffloadingConnector",
        # Block size is 1088 (Mamba align): 5-shot prompts (~730 tokens) never
        # fill a block, so nothing is offloaded. 12 shots (~2.5k tokens) share
        # two blocks. Scores 0.715-0.755 on H200.
        num_shots=12,
        accuracy_threshold=0.68,
        assert_reload=True,
        cpu_offload_gib=1,
    ),
    OffloadingModelConfig(
        id="offloading-gemma-4-e4b-it",
        model="google/gemma-4-E4B-it",
        connector="OffloadingConnector",
        # Baseline ~0.64 on 200 questions (measured on GB200).
        accuracy_threshold=0.55,
        cpu_offload_gib=1,
    ),
    OffloadingModelConfig(
        id="offloading-qwen3.5-35b",
        model="Qwen/Qwen3.5-35B-A3B",
        connector="OffloadingConnector",
        accuracy_threshold=0.75,
        extra_server_args=[
            "--tensor-parallel-size",
            "2",
            "--enable-expert-parallel",
        ],
        startup_timeout=1200,
    ),
    OffloadingModelConfig(
        id="offloading-deepseek-v4-flash",
        model="deepseek-ai/DeepSeek-V4-Flash",
        connector="OffloadingConnector",
        # Baseline ~0.97 on 200 questions (measured on GB200).
        accuracy_threshold=0.90,
        extra_server_args=[
            "--tensor-parallel-size",
            "4",
            "--enable-expert-parallel",
            "--kv-cache-dtype",
            "fp8",
            "--block-size",
            "256",
        ],
        cpu_offload_gib=16,
        startup_timeout=1200,
    ),
    OffloadingModelConfig(
        id="offloading-deepseek-v2-lite-tiering-tp2",
        model="deepseek-ai/DeepSeek-V2-Lite",
        connector="OffloadingConnector",
        # Baseline 0.360/0.345 over two runs (measured on 2xA100).
        accuracy_threshold=0.35,
        extra_server_args=[
            "--tensor-parallel-size",
            "2",
        ],
        cpu_offload_gib=8,
        startup_timeout=1200,
        spec_name="TieringOffloadingSpec",
    ),
    # ── SimpleCPUOffloadConnector ────────────────────────────────────
    OffloadingModelConfig(
        id="simple-nemotron-h-8b",
        model="nvidia/Nemotron-H-8B-Base-8K",
        connector="SimpleCPUOffloadConnector",
        # Same as offloading-nemotron-h-8b: needs 12 shots to fill a 1088 block.
        # Scores 0.720-0.740 on H200.
        num_shots=12,
        accuracy_threshold=0.68,
        assert_reload=True,
    ),
    OffloadingModelConfig(
        id="simple-gemma-4-e4b-it",
        model="google/gemma-4-E4B-it",
        connector="SimpleCPUOffloadConnector",
        accuracy_threshold=0.55,
    ),
    OffloadingModelConfig(
        id="simple-qwen3.5-35b",
        model="Qwen/Qwen3.5-35B-A3B",
        connector="SimpleCPUOffloadConnector",
        accuracy_threshold=0.75,
        extra_server_args=[
            "--tensor-parallel-size",
            "2",
            "--enable-expert-parallel",
        ],
        startup_timeout=1200,
    ),
    OffloadingModelConfig(
        id="simple-deepseek-v4-flash",
        model="deepseek-ai/DeepSeek-V4-Flash",
        connector="SimpleCPUOffloadConnector",
        accuracy_threshold=0.90,
        extra_server_args=[
            "--tensor-parallel-size",
            "4",
            "--enable-expert-parallel",
            "--kv-cache-dtype",
            "fp8",
            "--block-size",
            "256",
        ],
        cpu_offload_gib=16,
        startup_timeout=1200,
    ),
    # ── UMBPStoreConnector (embedded MORI DRAM store) ────────────────
    pytest.param(
        OffloadingModelConfig(
            id="umbp-gemma-4-e4b-it",
            model="google/gemma-4-E4B-it",
            connector="UMBPStoreConnector",
            accuracy_threshold=0.55,
            assert_reload=True,
        ),
        id="umbp-gemma-4-e4b-it",
        marks=pytest.mark.skipif(
            not (current_platform.is_rocm() and mori_has_umbp()),
            reason="requires ROCm and MORI built with UMBP",
        ),
    ),
    pytest.param(
        OffloadingModelConfig(
            id="umbp-qwen3.8-flash-next-fp8",
            model="Qwen/Qwen3.8-Flash-Next-FP8",
            connector="UMBPStoreConnector",
            # Block size is 832 (Mamba align): 5-shot prompts (~750 tokens)
            # rarely fill a block, so 12 shots are used as for Nemotron-H.
            # The model needs the chat template with thinking off; in
            # completions mode it scores 0.
            # Scores 0.980-0.990 on 4x MI350X.
            num_shots=12,
            accuracy_threshold=0.90,
            assert_reload=True,
            max_tokens=1024,
            use_chat_completions=True,
            chat_template_kwargs={"enable_thinking": False},
            extra_server_args=["--tensor-parallel-size", "4"],
            env_dict={
                "VLLM_ROCM_USE_AITER": "1",
            },
            cpu_offload_gib=16,
            startup_timeout=2400,
        ),
        id="umbp-qwen3.8-flash-next-fp8",
        marks=pytest.mark.skipif(
            not (current_platform.is_rocm() and mori_has_umbp()),
            reason="requires ROCm and MORI built with UMBP",
        ),
    ),
    pytest.param(
        OffloadingModelConfig(
            id="umbp-glm-5.3-fp8",
            model="zai-org/GLM-5.3",
            connector="UMBPStoreConnector",
            # Thinking is always on for this model, so it needs chat mode
            # and an output budget large enough to reach the answer.
            # Scores 0.990 on 4x MI350X.
            accuracy_threshold=0.90,
            assert_reload=True,
            max_tokens=1024,
            use_chat_completions=True,
            extra_server_args=[
                "--tensor-parallel-size",
                "4",
                "--tokenizer-mode",
                "glm5_next",
                "--kv-cache-dtype",
                "fp8_e4m3",
                "--speculative-config.method",
                "mtp",
                "--speculative-config.num_speculative_tokens",
                "5",
                "--reasoning-parser",
                "glm47",
                "--linear-backend",
                "aiter",
                "--moe-backend",
                "aiter",
            ],
            env_dict={
                "VLLM_ROCM_USE_AITER": "1",
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1",
                "VLLM_USE_RUST_FRONTEND": "1",
            },
            cpu_offload_gib=16,
            startup_timeout=2400,
        ),
        id="umbp-glm-5.3-fp8",
        marks=pytest.mark.skipif(
            not (current_platform.is_rocm() and mori_has_umbp()),
            reason="requires ROCm and MORI built with UMBP",
        ),
    ),
    pytest.param(
        OffloadingModelConfig(
            id="umbp-glm-5.3-flash-fp8",
            model="zai-org/GLM-5.3-Flash",
            connector="UMBPStoreConnector",
            # Block size is 1152 (Mamba align): 5-shot prompts (~650 tokens)
            # never fill a block, so 12 shots are used as for Qwen 3.8.
            # Thinking is always on, so it needs chat mode and an output
            # budget large enough to reach the answer.
            # Scores 0.985-0.990 on 4x MI350X.
            num_shots=12,
            accuracy_threshold=0.90,
            assert_reload=True,
            max_tokens=1024,
            use_chat_completions=True,
            extra_server_args=[
                "--tensor-parallel-size",
                "4",
                "--tokenizer-mode",
                "glm5_next",
                "--speculative-config.method",
                "mtp",
                "--speculative-config.num_speculative_tokens",
                "5",
                "--reasoning-parser",
                "glm47",
                "--attention-backend",
                "ROCM_AITER_MLA_SPARSE",
            ],
            env_dict={
                "VLLM_ROCM_USE_AITER": "1",
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1",
                "VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA": "1",
                "VLLM_USE_RUST_FRONTEND": "1",
            },
            cpu_offload_gib=16,
            startup_timeout=2400,
        ),
        id="umbp-glm-5.3-flash-fp8",
        marks=pytest.mark.skipif(
            not (current_platform.is_rocm() and mori_has_umbp()),
            reason="requires ROCm and MORI built with UMBP",
        ),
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

    # Prefix caching must be explicitly enabled: SimpleCPUOffloadConnector requires it.
    server_args = [
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--enable-prefix-caching",
        "--no-disable-hybrid-kv-cache-manager",
        "--kv-transfer-config",
        _kv_transfer_config(cfg.connector, cfg.cpu_offload_gib, cfg.spec_name),
        "--disable-uvicorn-access-log",
        *cfg.extra_server_args,
    ]

    with RemoteOpenAIServer(
        cfg.model,
        server_args,
        # /reset_prefix_cache requires dev mode.
        env_dict={"VLLM_SERVER_DEV_MODE": "1", **cfg.env_dict},
        max_wait_seconds=cfg.startup_timeout,
    ) as server:
        base_url = f"http://{server.host}:{server.port}"

        for run_idx in range(1, 3):
            results = evaluate_gsm8k(
                num_questions=NUM_QUESTIONS,
                num_shots=cfg.num_shots,
                max_tokens=cfg.max_tokens,
                use_chat_completions=cfg.use_chat_completions,
                chat_template_kwargs=cfg.chat_template_kwargs,
                host=f"http://{server.host}",
                port=server.port,
            )

            print(
                f"GSM8K run {run_idx}/2 + {cfg.connector} ({cfg.id}): "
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
            elif cfg.assert_reload:
                assert _external_kv_tokens(base_url) > reloaded_before, (
                    f"GSM8K run 2/2 did not reload KV through {cfg.connector}"
                )
