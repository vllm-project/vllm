# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test Dual Batch Overlap (DBO) with Data Parallelism + Expert Parallelism.

DBO is specifically designed for DP+EP scenarios to hide communication latency
by overlapping computation of two batches. This test validates that DBO works
correctly with the DeepSeek-V2-Lite model using GSM8K evaluation.
"""

import pytest
import torch

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform
from vllm.utils.import_utils import (
    check_moonep_system_support,
    has_deep_ep,
    has_moonep,
)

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


def _moonep_unsupported_reason() -> str | None:
    if not has_moonep():
        return "Requires MoonEP"
    try:
        check_moonep_system_support()
    except RuntimeError as e:
        return str(e)
    return None


_DEEPEP_MARKS = [
    pytest.mark.skipif(not has_deep_ep(), reason="These tests require deep_ep to run"),
    pytest.mark.xfail(
        IS_BLACKWELL,
        reason=(
            "Temporary: DBO accuracy unstable on Blackwell "
            "(doesn't meet expectation of MIN_ACCURACY = 0.62)"
        ),
    ),
]
_MOONEP_UNSUPPORTED = _moonep_unsupported_reason()

ALL2ALL_BACKENDS = [
    pytest.param("deepep_low_latency", marks=_DEEPEP_MARKS),
    pytest.param("deepep_high_throughput", marks=_DEEPEP_MARKS),
    pytest.param(
        "moonep",
        marks=pytest.mark.skipif(
            _MOONEP_UNSUPPORTED is not None, reason=_MOONEP_UNSUPPORTED or ""
        ),
    ),
]


@pytest.mark.parametrize("all2all_backend", ALL2ALL_BACKENDS)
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
