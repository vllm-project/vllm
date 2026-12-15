# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import requests

from tests.utils import RemoteOpenAIServer

MODEL = "fastino/GLiNER2.5-Decide"
QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "payments", "shipping": "deliveries", "x": None},
    },
    "urgent": {"type": "noul", "instructions": "Is it urgent?"},
    "tone": {"type": "score", "criteria": ["calm", "annoyed", "furious"]},
}


@pytest.fixture(scope="module")
def post():
    with RemoteOpenAIServer(
        MODEL, [], env_dict={"VLLM_GPU_SYNC_CHECK": "error"}
    ) as server:

        def request(endpoint, **body):
            return requests.post(
                server.url_for(f"v1/{endpoint}"),
                json={"model": MODEL, **body},
                timeout=120,
            )

        yield request


def test_gliner2_serves_decisions_with_default_flags(post):
    question = {
        "name": "intent",
        "type": "choice",
        "instructions": "What does the customer want?",
        "choices": [{"value": "cancel"}, {"value": "refund"}],
    }
    response = post(
        "decisions", input="Please cancel my subscription.", questions=[question]
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answers"][0]["choice"] == "cancel"
    assert 0 <= result["answers"][0]["confidence"] <= 1
    assert result["usage"]["input_tokens"] > 0
    assert result["usage"]["output_tokens"] == 0


@pytest.mark.parametrize(
    "ending,urgent,expected",
    [
        ("!", "Is [L] urgent?", [0.311055, 0.278498, 0.410446, 0.414057, 1.127119]),
        ("", "Is it urgent?", [0.345402, 0.278602, 0.375995, 0.315000, 0.718635]),
    ],
)
def test_gliner2_reads_one_schema(post, ending, urgent, expected):
    # HF FP32 reference, excluding the literal [L] in user text.
    questions = QUESTIONS | {"urgent": {"type": "noul", "instructions": urgent}}
    state = "İstanbul cafe\u0301 a\u200db, alice@example.com" + ending
    response = post("systemone", state=state, questions=questions)
    assert response.status_code == 200, response.text
    result = response.json()
    answers = result["answers"]
    probs = answers["team"]["probabilities"]
    actual = [probs[k] for k in ("billing", "shipping", "x")]
    actual.extend((answers["urgent"]["noul"], answers["tone"]["score"]))
    assert actual == pytest.approx(expected, abs=0.01)
    assert result["usage"]["input_tokens"] == 71
    assert result["usage"]["output_tokens"] == 0


WIDE_CHOICE = {"type": "choice", "criteria": {str(i): None for i in range(27)}}


@pytest.mark.parametrize(
    "extra,message",
    [
        ({"chat_template_kwargs": {"enable_thinking": True}}, "accepts text only"),
        ({"cache_salt": "example"}, "accepts text only"),
        ({"questions": {"q": WIDE_CHOICE}}, "at most 26 options"),
        ({"state": "x " * 512}, "exceeds max_model_len"),
        ({"instructions": " " * 6000}, "exceeds max_model_len"),
    ],
)
def test_gliner2_rejects_unsupported_inputs(post, extra, message):
    body = {"state": "x", "questions": QUESTIONS} | extra
    response = post("systemone", **body)
    assert response.status_code == 400, response.text
    assert message in response.text
