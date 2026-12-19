# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone on LiquidAI/d1-2B against the checkpoint's own answers, one
question a forward pass (`system_one(..., set_size=1)`)."""

import json
from pathlib import Path

import pybase64 as base64
import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

pytestmark = [
    pytest.mark.skipif(
        not current_platform.is_cuda(), reason="block attention needs a CUDA GPU"
    ),
    pytest.mark.skip_rust_frontend("not triaged yet"),
]

FIXTURES = Path(__file__).parent / "fixtures"
REFERENCE = json.loads((FIXTURES / "d1_2b_reference.json").read_text())
CASES = REFERENCE["cases"]
TOLERANCE = 0.02


@pytest.fixture(scope="module")
def server():
    args = [
        "--revision",
        REFERENCE["revision"],
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--logprobs-mode",
        "raw_logprobs",
        "--gpu-memory-utilization",
        "0.5",
    ]
    with RemoteOpenAIServer(REFERENCE["model"], args) as remote_server:
        yield remote_server


def decide(server, case: dict) -> dict:
    images = None
    if case["image"] is not None:
        data = base64.b64encode((FIXTURES / case["image"]).read_bytes()).decode()
        images = [f"data:image/png;base64,{data}"]
    response = requests.post(
        server.url_for("v1/systemone"),
        json={
            "model": REFERENCE["model"],
            "state": case["state"],
            "questions": {"q": case["question"]},
            "images": images,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()["answers"]["q"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_probabilities_match_the_checkpoint(server, case):
    answer = decide(server, case)
    got = list(answer["probabilities"].values())
    assert got == pytest.approx(case["probabilities"], abs=TOLERANCE)


@pytest.mark.parametrize(
    "case",
    [c for c in CASES if c["question"]["type"] == "choice"],
    ids=[c["name"] for c in CASES if c["question"]["type"] == "choice"],
)
def test_pick_matches_the_checkpoint(server, case):
    assert decide(server, case)["choice"] == case["answer"]["choice"]


SET_REFERENCE = json.loads((FIXTURES / "d1_2b_set_reference.json").read_text())
SET_CASES = SET_REFERENCE["cases"]


@pytest.mark.parametrize("case", SET_CASES, ids=[c["name"] for c in SET_CASES])
def test_packed_probabilities_match_the_checkpoint(server, case):
    """Packs of up to d1_set_size questions, against `system_one()` at its
    default set_size."""
    images = None
    if case["image"] is not None:
        data = base64.b64encode((FIXTURES / case["image"]).read_bytes()).decode()
        images = [f"data:image/png;base64,{data}"]
    response = requests.post(
        server.url_for("v1/systemone"),
        json={
            "model": REFERENCE["model"],
            "state": case["state"],
            "questions": case["questions"],
            "images": images,
        },
    )
    assert response.status_code == 200, response.text
    answers = response.json()["answers"]
    for name, expected in zip(case["questions"], case["probabilities"]):
        got = list(answers[name]["probabilities"].values())
        assert got == pytest.approx(expected, abs=TOLERANCE), name
