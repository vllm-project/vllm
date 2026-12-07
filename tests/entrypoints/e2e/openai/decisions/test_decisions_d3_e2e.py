# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/decisions on a classify read strategy (Decision 3.0)."""

import pytest
import requests

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "vllm-sr/d3-edge"


@pytest.fixture(scope="module")
def d3_server():
    args = ["--max-model-len", "2048", "--enforce-eager"]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.parametrize(
    "input,state",
    [
        ("The order arrived damaged and the customer has a receipt.",) * 2,
        ("", ""),
        ([], ""),
    ],
)
def test_d3_decisions_match_systemone(d3_server, input, state):
    """A classify model answers /v1/decisions with the /v1/systemone read."""
    decision = requests.post(
        d3_server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "input": input,
            "questions": [
                {"type": "predicate", "instructions": "Is there a receipt?"},
                {
                    "type": "score",
                    "instructions": "How urgent is this?",
                    "levels": [{"label": "Routine"}, {"label": "Today"}],
                },
            ],
        },
    )
    native = requests.post(
        d3_server.url_for("v1/systemone"),
        json={
            "model": MODEL_NAME,
            "state": state,
            "questions": {
                "receipt": {"type": "noul", "instructions": "Is there a receipt?"},
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent is this?",
                    "criteria": ["Routine", "Today"],
                },
            },
        },
    )
    assert decision.status_code == 200, decision.text
    assert native.status_code == 200, native.text
    predicate, score = decision.json()["answers"]
    reference = native.json()["answers"]
    assert predicate["probability"] == pytest.approx(
        reference["receipt"]["noul"], abs=1e-3
    )
    assert score["score"] == pytest.approx(reference["urgency"]["score"], abs=1e-3)
    assert decision.json()["usage"]["output_tokens"] == 0
