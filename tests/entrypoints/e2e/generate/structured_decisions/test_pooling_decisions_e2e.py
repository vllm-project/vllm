# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import requests

from tests.utils import RemoteOpenAIServer


def test_gliner2_decide_serves_both_endpoints_with_default_flags():
    model = "fastino/GLiNER2.5-Decide"
    text = "Please cancel my subscription."
    question = {"type": "choice", "instructions": "What does the customer want?"}
    choices = ("cancel", "refund")
    decision = dict(question, name="intent", choices=[{"value": x} for x in choices])
    systemone = dict(question, criteria=dict.fromkeys(choices))
    with RemoteOpenAIServer(
        model, [], env_dict={"VLLM_GPU_SYNC_CHECK": "error"}
    ) as server:
        for endpoint, body, key in (
            ("decisions", {"input": text, "questions": [decision]}, 0),
            (
                "systemone",
                {"state": text, "questions": {"intent": systemone}},
                "intent",
            ),
        ):
            response = requests.post(
                server.url_for(f"v1/{endpoint}"),
                json={"model": model, **body},
                timeout=120,
            )
            assert response.status_code == 200, response.text
            result = response.json()
            answer = result["answers"][key]
            assert answer["choice"] == "cancel"
            assert 0 <= answer["confidence"] <= 1
            assert result["usage"]["input_tokens"] > 0
            assert result["usage"]["output_tokens"] == 0
