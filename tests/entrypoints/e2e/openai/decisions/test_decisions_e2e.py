# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import regex as re
import requests

from tests.utils import RemoteOpenAIServer
from vllm.benchmarks.lib.endpoint_request_func import (
    DECISIONS_QUESTIONS,
    SYSTEMONE_QUESTIONS,
)
from vllm.benchmarks.serve import add_cli_args
from vllm.benchmarks.serve import main as benchmark
from vllm.utils.argparse_utils import FlexibleArgumentParser

MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def server():
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "1024",
        "--enforce-eager",
        "--max-num-seqs",
        "32",
        "--enable-prefix-caching",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


def run_benchmark(server, *argv):
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    common = ["--model", MODEL_NAME, "--base-url", server.url_root]
    return benchmark(parser.parse_args([*common, *argv]))


@pytest.mark.skip_rust_frontend(
    "The Rust frontend does not serve FastAPI OpenAPI schemas"
)
@pytest.mark.parametrize("typed", [True, False])
def test_decision_cache_salt_contract(server, typed):
    response = requests.get(server.url_for("openapi.json"))
    response.raise_for_status()
    schema = response.json()["components"]["schemas"]
    name = "DecisionRequest" if typed else "StructuredDecisionRequest"
    variants = schema[name]["properties"]["cache_salt"]["anyOf"]
    field = next(item for item in variants if item["type"] == "string")
    question = {"instructions": "Did the package arrive?"}
    text = "The package has arrived."
    if typed:
        url = server.url_for("v1/decisions")
        body = {"input": text, "questions": [{"type": "predicate", **question}]}
    else:
        url = server.url_for("v1/systemone")
        body = {"state": text, "questions": {"0": {"type": "noul", **question}}}

    for salt, expected in [("a" * 128, 200), ("a" * 129, 400), ("a/b", 400)]:
        payload = {"model": MODEL_NAME, "cache_salt": salt, **body}
        result = requests.post(url, json=payload)
        assert result.status_code == expected, result.text
        accepted = field["minLength"] <= len(salt) <= field["maxLength"] and (
            re.fullmatch(field["pattern"], salt) is not None
        )
        assert accepted == (expected == 200)


def test_openai_decisions_text_questions(server):
    response = requests.post(
        server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "input": "The package arrived with a broken screen.",
            "questions": [
                {"type": "predicate", "instructions": "Is the screen broken?"},
                {
                    "type": "choice",
                    "name": "department",
                    "instructions": "Which department should handle this?",
                    "choices": [{"value": "returns"}, {"value": "billing"}],
                },
                {
                    "type": "score",
                    "name": "damage",
                    "instructions": "Rate the damage.",
                    "levels": [{"label": "undamaged"}, {"label": "broken"}],
                },
            ],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"model", "answers", "usage"}
    predicate, choice_answer, score = body["answers"]
    assert predicate["type"] == "predicate"
    assert predicate["name"] is None
    assert 0 <= predicate["probability"] <= 1
    assert choice_answer["type"] == "choice"
    assert choice_answer["name"] == "department"
    assert [p["value"] for p in choice_answer["probabilities"]] == [
        "returns",
        "billing",
    ]
    assert (
        choice_answer["choice"]
        == max(choice_answer["probabilities"], key=lambda p: p["probability"])["value"]
    )
    assert sum(
        p["probability"] for p in choice_answer["probabilities"]
    ) == pytest.approx(1)
    assert score["type"] == "score"
    assert score["name"] == "damage"
    assert [p["label"] for p in score["probabilities"]] == ["undamaged", "broken"]
    assert score["score"] == pytest.approx(
        sum(p["value"] * p["probability"] for p in score["probabilities"])
    )
    usage = body["usage"]
    assert usage["output_tokens"] == 3
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]


def test_openai_decisions_rejects_images(server):
    response = requests.post(
        server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": "https://example.com/image.png",
                        }
                    ],
                }
            ],
            "questions": [{"type": "predicate", "instructions": "Is this red?"}],
        },
    )
    assert response.status_code == 400
    assert "text input only" in response.json()["error"]["message"]


def test_openai_decisions_predicate_matches_systemone_noul(server):
    text = "The package arrived with a broken screen."
    question = "Is the screen broken?"
    decision = requests.post(
        server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "input": text,
            "questions": [{"type": "predicate", "instructions": question}],
        },
    )
    noul = requests.post(
        server.url_for("v1/systemone"),
        json={
            "model": MODEL_NAME,
            "state": text,
            "questions": {"0": {"type": "noul", "instructions": question}},
        },
    )
    assert decision.status_code == 200, decision.text
    assert noul.status_code == 200, noul.text
    assert decision.json()["answers"][0]["probability"] == pytest.approx(
        noul.json()["answers"]["0"]["noul"], abs=1e-3
    )


def test_openai_decisions_score_matches_systemone_score(server):
    text = "The data copy finished. Validation and cutover are still outstanding."
    question = {"type": "score", "instructions": "Rate migration progress."}
    levels = [
        {"label": "not started"},
        {"label": "in progress", "description": "work remains"},
        {"label": "complete"},
    ]
    criteria = ["not started", "in progress - work remains", "complete"]
    decision = requests.post(
        server.url_for("v1/decisions"),
        json={
            "model": MODEL_NAME,
            "cache_salt": "decisions-score",
            "input": text,
            "questions": [{**question, "levels": levels}],
        },
    )
    native = requests.post(
        server.url_for("v1/systemone"),
        json={
            "model": MODEL_NAME,
            "cache_salt": "systemone-score",
            "state": text,
            "questions": {"0": {**question, "criteria": criteria}},
        },
    )
    assert decision.status_code == 200, decision.text
    assert native.status_code == 200, native.text
    answer = decision.json()["answers"][0]
    reference = native.json()["answers"]["0"]
    assert [p["probability"] for p in answer["probabilities"]] == pytest.approx(
        [reference["probabilities"][str(i)] for i in range(len(levels))], abs=1e-3
    )


@pytest.mark.parametrize(
    ("backend", "endpoint"),
    [("vllm-systemone", "/v1/systemone"), ("openai-decisions", "/v1/decisions")],
)
@pytest.mark.parametrize(
    ("use_endpoint", "batch_size", "error"),
    [
        pytest.param(False, 1, "URL must end with", id="missing-endpoint"),
        pytest.param(True, 2, "batched prompts", id="batched-prompts"),
    ],
)
def test_decisions_benchmark_rejects_invalid_requests(
    server, backend, endpoint, use_endpoint, batch_size, error
):
    argv = ["--backend", backend]
    if use_endpoint:
        argv += ["--endpoint", endpoint]
    argv += ["--dataset-name", "random", "--random-input-len", "32"]
    argv += ["--random-batch-size", str(batch_size), "--num-prompts", "2"]
    with pytest.raises(ValueError, match=error):
        run_benchmark(server, *argv)


@pytest.mark.parametrize(
    ("backend", "endpoint", "input_field", "questions"),
    [
        ("vllm-systemone", "/v1/systemone", "state", SYSTEMONE_QUESTIONS),
        ("openai-decisions", "/v1/decisions", "input", DECISIONS_QUESTIONS),
    ],
)
def test_decisions_custom_benchmark_does_not_wrap_prompt(
    server, tmp_path, backend, endpoint, input_field, questions
):
    """Custom benchmarks must use the same tokens as a plain-text request."""
    prompt = "The package arrived with a broken screen."
    dataset = tmp_path / "custom.jsonl"
    dataset.write_text(json.dumps({"prompt": prompt}) + "\n")
    response = requests.post(
        server.url_for(endpoint),
        json={"model": MODEL_NAME, input_field: prompt, "questions": questions},
    )
    assert response.status_code == 200, response.text

    argv = ["--backend", backend, "--endpoint", endpoint]
    argv += ["--dataset-name", "custom", "--dataset-path", str(dataset)]
    argv += ["--num-prompts", "1", "--disable-tqdm"]
    result = run_benchmark(server, *argv)

    assert result["completed"] == 1
    assert result["total_input_tokens"] == response.json()["usage"]["input_tokens"]
