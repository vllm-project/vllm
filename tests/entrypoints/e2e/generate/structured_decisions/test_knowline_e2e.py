# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KnowLine decision endpoints on a marked Qwen3.5 checkpoint."""

import httpx
import pytest

from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("does not support KnowLineStrategy")

MODEL = "Qwen/Qwen3.5-0.8B"


@pytest.fixture(scope="module")
def server():
    with RemoteOpenAIServer(
        MODEL,
        [
            "--hf-overrides",
            '{"knowline_config": {}}',
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "8",
        ],
    ) as server:
        yield server


def test_systemone_wide_mixed_and_trained_noul(server):
    choices = {
        name: {f"opt{i}": f"outcome {i}" for i in range(size)}
        for name, size in [("big", 255), ("small", 5)]
    }
    questions = {k: {"type": "choice", "criteria": v} for k, v in choices.items()}
    response = httpx.post(
        server.url_for("v1", "systemone"),
        json={
            "model": MODEL,
            "state": "The parcel is late.",
            "questions": {**questions, "late": {"type": "noul"}},
        },
        timeout=120,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    noul = body["answers"]["late"]
    assert noul.keys() == {"type", "noul"} and noul["type"] == "noul"
    assert 0 <= noul["noul"] <= 1
    for name, criteria in choices.items():
        answer = body["answers"][name]
        probs = answer["probabilities"]
        assert probs.keys() == criteria.keys()
        assert min(probs.values()) >= 0 and sum(probs.values()) == pytest.approx(1)
        assert probs[answer["choice"]] == max(probs.values())
        assert 0 < body["diagnostics"][name]["label_mass"] <= 1.001


def test_decisions_endpoint_serves_trained_strategy(server):
    response = httpx.post(
        server.url_for("v1", "decisions"),
        json={
            "model": MODEL,
            "input": "The parcel is late.",
            "questions": [
                {"type": "predicate", "instructions": "Refund?"},
                {
                    "type": "choice",
                    "instructions": "Team?",
                    "choices": [
                        {"value": "billing"},
                        {"value": "shipping", "description": "parcels"},
                    ],
                },
                {
                    "type": "score",
                    "instructions": "Urgent?",
                    "levels": [
                        {"label": "low"},
                        {"label": "high", "description": "today"},
                    ],
                },
            ],
        },
        timeout=120,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    predicate, choice, score = body["answers"]
    assert predicate["type"] == "predicate" and 0 <= predicate["probability"] <= 1
    assert choice["type"] == "choice" and choice["choice"] in {"billing", "shipping"}
    assert score["type"] == "score" and 0 <= score["score"] <= 1
    # The three short questions use the checkpoint's default two-pass layout.
    assert body["usage"]["input_tokens"] == 506
