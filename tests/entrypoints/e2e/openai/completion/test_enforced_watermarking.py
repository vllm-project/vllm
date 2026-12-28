# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E: enforced SBW watermarking must override a greedy request's opt-out.

EngineCore's enforcement backstop consults WatermarkConfig.supports_greedy,
so with enforce=true an explicit `watermarking=false` on a temperature=0
completion is overridden for SBW (a logit-bias watermarker).
"""

import openai  # use the official client for correctness check
import pytest

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform
from vllm.v1.watermarking import SBWWatermarkDetector

MODEL_NAME = "facebook/opt-125m"


@pytest.fixture(scope="module")
def enforce_server():
    args = [
        "--enforce-eager",
        "--max-model-len",
        "512",
        "--gpu-memory-utilization",
        "0.2",
        "--logprobs-mode",
        "processed_logprobs",
        "--watermark-config",
        '{"algorithm":"sbw","key":42,"sbw_scheme":"selfhash","enforce":true}',
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def client(enforce_server):
    with enforce_server.get_client() as sync_client:
        yield sync_client


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires a CUDA-like accelerator"
)
def test_enforce_overrides_greedy_opt_out(client: openai.OpenAI):
    prompt = "Tell me a story about an explorer who discovers a mysterious island."
    detector = SBWWatermarkDetector(key=42, scheme="selfhash")

    # Explicit opt-out at temperature 0: enforcement must override it, so the
    # output detects as watermarked.
    overridden = client.completions.create(
        model=MODEL_NAME,
        prompt=prompt,
        temperature=0,
        max_tokens=256,
        extra_body={"watermarking": False, "return_token_ids": True},
    )
    tokens = overridden.choices[0].token_ids
    assert tokens, "expected generated tokens"
    result = detector.detect(list(tokens))
    assert result.is_watermarked, (
        f"enforce=true did not override the greedy opt-out: {result}"
    )

    # The same request without the opt-out is watermarked as well and must
    # reproduce the enforced output token-for-token (greedy determinism).
    requested = client.completions.create(
        model=MODEL_NAME,
        prompt=prompt,
        temperature=0,
        max_tokens=256,
        extra_body={"watermarking": True, "return_token_ids": True},
    )
    assert requested.choices[0].token_ids == tokens
