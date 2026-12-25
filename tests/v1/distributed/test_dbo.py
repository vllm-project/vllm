# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test Dual Batch Overlap (DBO) with Data Parallelism + Expert Parallelism.

DBO is specifically designed for DP+EP scenarios to hide communication latency
by overlapping computation of two batches. This test validates that DBO works
correctly with the DeepSeek-V2-Lite model using GSM8K evaluation.
"""

import asyncio
import inspect
import os
import time
from pathlib import Path

import openai
import pytest
import torch

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_deep_ep

# Detect Blackwell / B200 (compute capability 10.x)
try:
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        IS_BLACKWELL = cap[0] >= 10
    else:
        IS_BLACKWELL = False
except Exception:
    # Be conservative: if we can't detect, don't xfail by default
    IS_BLACKWELL = False

MODEL_NAME = "deepseek-ai/DeepSeek-V2-Lite-Chat"
DP_SIZE = 2

# GSM8K eval configuration
NUM_QUESTIONS = 256  # Fast eval for CI; but must be large enough to hit dbo thresholds
NUM_SHOTS = 5  # Few-shot examples

# Expected 0.64 with 2% buffer (based on vLLM test data)
# On ROCm, widened to 0.61 after observing 0.617 amd-ci nightly flake twice.
MIN_ACCURACY = 0.61 if current_platform.is_rocm() else 0.62

# Increase max_num_seqs to trigger DBO for decode batches
# With 64 seqs, decode batches should exceed the 32 token threshold
MAX_NUM_SEQS = 64  # Increased from 16 to trigger decode DBO

# DeepEP backends to test
DEEPEP_BACKENDS = [
    "deepep_low_latency",
    "deepep_high_throughput",
]

# Longer than one peer DeepEP transport timeout (100 s by default).
MICROBATCH_FAILURE_TIMEOUT_S = 150
MICROBATCH_FAILURE = "injected DBO expert compute failure"


@pytest.mark.skipif(not has_deep_ep(), reason="These tests require deep_ep to run")
@pytest.mark.parametrize("all2all_backend", DEEPEP_BACKENDS)
@pytest.mark.xfail(
    IS_BLACKWELL,
    reason=(
        "Temporary: DBO accuracy unstable on Blackwell "
        "(doesn't meet expectation of MIN_ACCURACY = 0.62)"
    ),
)
def test_dbo_dp_ep_gsm8k(all2all_backend: str, num_gpus_available):
    """Test DBO with DP+EP using GSM8K evaluation."""
    _run_dbo_gsm8k(all2all_backend, num_gpus_available)


# Features combined with DBO. ngram verifies multi-token queries without a
# draft model; DCP shards the KV cache across each DP rank's TP group.
V2_FEATURES = {
    "spec_decode": (
        [
            "--speculative-config",
            (
                '{"method": "ngram", "num_speculative_tokens": 2, '
                '"prompt_lookup_max": 4, "prompt_lookup_min": 2}'
            ),
        ],
        1,
    ),
    "dcp": (["--tensor-parallel-size", "2", "--decode-context-parallel-size", "2"], 2),
}


@pytest.mark.skipif(not has_deep_ep(), reason="These tests require deep_ep to run")
@pytest.mark.parametrize("feature", list(V2_FEATURES))
def test_dbo_v2_features_gsm8k(feature: str, num_gpus_available):
    """Test DBO combined with spec decode or DCP."""
    extra_args, tp_size = V2_FEATURES[feature]
    _run_dbo_gsm8k(
        "deepep_low_latency",
        num_gpus_available,
        extra_args=extra_args,
        tp_size=tp_size,
    )


@pytest.mark.parametrize("enable_ep", [False, True])
def test_dbo_tp_all_reduce_overlap_gsm8k(enable_ep: bool, num_gpus_available):
    """Test DBO all-reduce-overlap with TP (with or without EP) on one DP rank."""
    _run_dbo_gsm8k(
        all2all_backend=None,
        num_gpus_available=num_gpus_available,
        dp_size=1,
        tp_size=2,
        enable_ep=enable_ep,
        extra_args=[
            "--tensor-parallel-size",
            "2",
            "--dbo-schedule",
            "all-reduce-overlap",
        ],
    )


def _run_dbo_gsm8k(
    all2all_backend: str | None,
    num_gpus_available: int,
    extra_args: list[str] | None = None,
    tp_size: int = 1,
    dp_size: int = DP_SIZE,
    enable_ep: bool = True,
):
    lm_eval = pytest.importorskip("lm_eval")
    required_gpus = dp_size * tp_size

    if num_gpus_available < required_gpus:
        pytest.skip(f"Need at least {required_gpus} GPUs (DP={dp_size}, TP={tp_size})")

    # Server arguments for DBO
    server_args = [
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(MAX_NUM_SEQS),  # Use larger batch to trigger decode DBO
        # Note: Not using --enforce-eager to test DBO's alternate CUDA graph dispatching
        "--data-parallel-size",
        str(dp_size),
        "--enable-dbo",
        # Fix threshold so we know we trigger DBO
        "--dbo-decode-token-threshold",
        "16",
        "--dbo-prefill-token-threshold",
        "32",
    ]
    if enable_ep:
        server_args.append("--enable-expert-parallel")
    if all2all_backend is not None:
        server_args.extend(["--all2all-backend", all2all_backend])
    if extra_args:
        server_args.extend(extra_args)

    # Single-node test: keep NVSHMEM on NVLink and off host NICs to prevent
    # intermittent IB transport setup hangs (ibv_modify_qp) across NUMA sockets.
    env_dict = {
        "NVSHMEM_REMOTE_TRANSPORT": "none",
        "NVSHMEM_HCA_LIST": "none",
    }

    with RemoteOpenAIServer(
        MODEL_NAME,
        server_args,
        env_dict=env_dict,
        max_wait_seconds=600,  # Allow time for model loading with DP+EP
    ) as remote_server:
        # Use host and port directly from RemoteOpenAIServer

        base_url = f"http://{remote_server.host}:{remote_server.port}/v1/completions"

        # Run GSM8K evaluation
        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args=(
                f"pretrained={MODEL_NAME},"
                f"base_url={base_url},"
                "num_concurrent=512,max_retries=3"
            ),
            tasks=["gsm8k"],
            num_fewshot=NUM_SHOTS,
            limit=NUM_QUESTIONS,
        )
        # Validate accuracy is reasonable
        gsm8k = results["results"]["gsm8k"]
        accuracy = gsm8k.get(
            "exact_match,strict-match",
            gsm8k.get("exact_match,flexible-extract"),
        )
        assert accuracy is not None, f"gsm8k exact_match missing: {gsm8k}"
        assert accuracy >= MIN_ACCURACY, (
            f"DBO+DP+EP accuracy too low ({all2all_backend}): "
            f"{accuracy:.3f} < {MIN_ACCURACY:.3f} "
        )


def install_dbo_expert_failure(arm_path: str, fired_path: str, message: str) -> None:
    """Fail DP rank 0, microbatch 1, in expert compute, once the test arms it."""
    from pathlib import Path

    from vllm.distributed.parallel_state import get_dp_group
    from vllm.model_executor.layers.fused_moe.modular_kernel import (
        FusedMoEKernelModularImpl,
    )
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled

    fused_experts = FusedMoEKernelModularImpl._fused_experts

    def failing_fused_experts(self, *args, **kwargs):
        if (
            dbo_enabled()
            and dbo_current_ubatch_id() == 1
            and get_dp_group().rank_in_group == 0
            and Path(arm_path).exists()
        ):
            Path(fired_path).touch()
            raise RuntimeError(message)
        return fused_experts(self, *args, **kwargs)

    FusedMoEKernelModularImpl._fused_experts = failing_fused_experts


async def _send_until_engine_fails(remote_server: RemoteOpenAIServer) -> list:
    async with remote_server.get_async_client(
        timeout=MICROBATCH_FAILURE_TIMEOUT_S
    ) as client:
        return await asyncio.gather(
            *(
                client.completions.create(
                    model=MODEL_NAME,
                    prompt="Hello my name is",
                    max_tokens=256,
                    temperature=0,
                    extra_body={"ignore_eos": True},
                )
                for _ in range(2 * MAX_NUM_SEQS)
            ),
            return_exceptions=True,
        )


def _process_group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(not has_deep_ep(), reason="These tests require deep_ep to run")
def test_dbo_microbatch_failure_reports_original_error(
    num_gpus_available, tmp_path: Path, capfd
):
    """A failed microbatch unwinds its sibling and stops the server.

    The sibling is parked in a CPU handoff when the failure happens, and the
    runner only reports after joining both workers, so the reported failure
    also shows that the sibling unwound.
    """
    if num_gpus_available < DP_SIZE:
        pytest.skip(f"Need at least {DP_SIZE} GPUs")

    arm_path = tmp_path / "armed"
    fired_path = tmp_path / "fired"
    # Workers are spawned, so they only see the failure through sitecustomize.
    (tmp_path / "sitecustomize.py").write_text(
        f"{inspect.getsource(install_dbo_expert_failure)}\n"
        f"{install_dbo_expert_failure.__name__}"
        f"({str(arm_path)!r}, {str(fired_path)!r}, {MICROBATCH_FAILURE!r})\n"
    )
    pythonpath = [str(tmp_path), os.environ.get("PYTHONPATH")]

    server_args = [
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        # Graph replay would not run the Python expert path that fails.
        "--enforce-eager",
        "--data-parallel-size",
        str(DP_SIZE),
        "--enable-expert-parallel",
        "--enable-dbo",
        "--dbo-decode-token-threshold",
        "16",
        "--dbo-prefill-token-threshold",
        "32",
        "--all2all-backend",
        "deepep_high_throughput",
    ]

    with RemoteOpenAIServer(
        MODEL_NAME,
        server_args,
        env_dict={"PYTHONPATH": os.pathsep.join(filter(None, pythonpath))},
        max_wait_seconds=600,
    ) as remote_server:
        arm_path.touch()
        deadline = time.monotonic() + MICROBATCH_FAILURE_TIMEOUT_S
        results = asyncio.run(_send_until_engine_fails(remote_server))
        assert fired_path.exists(), "No step split into two microbatches"

        errors = [r for r in results if isinstance(r, Exception)]
        assert errors, "Every request succeeded after the microbatch failed"
        assert not any(isinstance(e, openai.APITimeoutError) for e in errors), (
            f"Requests did not fail within {MICROBATCH_FAILURE_TIMEOUT_S} s"
        )

        # Workers may wait for the peer's transport timeout, not any longer.
        server_group = remote_server.proc.pid
        while _process_group_alive(server_group) and time.monotonic() < deadline:
            remote_server._poll()
            time.sleep(1)
        assert not _process_group_alive(server_group), (
            f"Server processes alive {MICROBATCH_FAILURE_TIMEOUT_S} s after the failure"
        )

    captured = capfd.readouterr()
    with capfd.disabled():
        print(captured.out, end="")
        print(captured.err, end="")
    output = captured.out + captured.err
    assert "Microbatch 1 of 2 failed" in output
    assert MICROBATCH_FAILURE in output
