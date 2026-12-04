# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
from typing import Any

import pybase64 as base64
import pytest
import requests
from PIL import Image

from tests.utils import RemoteOpenAIServer

MODEL = "startlux-models/StartLux-Decision-v1.1-0.8B-Instant"
REVISION = "6496ae641cc71b149ce9dad69bd97f2a44e7bf11"


@pytest.fixture(scope="module")
def server():
    args = [
        "--revision",
        REVISION,
        "--runner",
        "pooling",
        "--hf-overrides",
        '{"architectures":["StartLuxDecisionForSequenceClassification"],"num_labels":26}',
        "--pooler-config",
        '{"task":"classify","use_activation":false}',
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.1",
        "--limit-mm-per-prompt",
        '{"image":1,"video":0}',
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--enforce-eager",
    ]
    with RemoteOpenAIServer(MODEL, args) as remote:
        yield remote


def post_choice(server, endpoint, state, instructions, options, image):
    spec = {"type": "choice", "instructions": instructions}
    body: dict[str, Any]
    if endpoint == "decisions":
        content = [{"type": "input_text", "text": state}]
        if image:
            content.append({"type": "input_image", "image_url": image})
        body = {
            "input": [{"role": "user", "content": content}],
            "questions": [{**spec, "choices": [{"value": v} for v in options]}],
        }
    else:
        body = {
            "state": state,
            "images": [image] if image else None,
            "questions": {"choice": {**spec, "criteria": dict.fromkeys(options)}},
        }
    response = requests.post(
        server.url_for(f"v1/{endpoint}"), json={"model": MODEL, **body}, timeout=90
    )
    assert response.status_code == 200, response.text
    data = response.json()
    if endpoint == "decisions":
        answer = data["answers"][0]
        probs = {p["value"]: p["probability"] for p in answer["probabilities"]}
    else:
        answer = data["answers"]["choice"]
        probs = answer["probabilities"]
    assert data["usage"]["output_tokens"] == 0
    return answer["choice"], probs, data["usage"]["input_tokens"]


@pytest.mark.parametrize("endpoint", ["decisions", "systemone"])
@pytest.mark.parametrize("with_image", [False, True])
def test_startlux_wide_choice_matches_independent_reads(server, endpoint, with_image):
    if with_image:
        buffer = io.BytesIO()
        Image.new("RGB", (128, 128), "red").save(buffer, format="PNG")
        image = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        options = ["red" if i == 12 else f"shade {i}" for i in range(27)]
        winner = "red"
        state = "Look at the image."
        instructions = "Which option is the color shown in the image?"
        groups = [options[:14], options[14:]]
    else:
        image = None
        options = [f"candidate {i:03d}" for i in range(100)]
        options[62] = winner = "candidate 137"
        state = "The winning candidate is candidate 137."
        instructions = "Which candidate is named as the winner?"
        groups = [options[i : i + 25] for i in range(0, 100, 25)]

    first = [
        post_choice(server, endpoint, state, instructions, group, image)
        for group in groups
    ]
    finalists = [
        option
        for _, p, _ in first
        for option in sorted(p, key=p.__getitem__, reverse=True)[:3]
    ]
    _, final, final_tokens = post_choice(
        server, endpoint, state, instructions, finalists, image
    )
    choice, probs, tokens = post_choice(
        server, endpoint, state, instructions, options, image
    )
    assert choice == winner
    assert list(probs) == options
    assert sum(probs.values()) == pytest.approx(1.0)
    assert tokens == final_tokens + sum(n for _, _, n in first)
    assert sum(probs[option] for option in finalists) == pytest.approx(0.999)
    for option, prob in final.items():
        assert probs[option] == pytest.approx(0.999 * prob, abs=0.005)
