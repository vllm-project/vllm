# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pybase64 as base64
import requests

from tests.multimodal.utils import create_long_gop_video
from tests.utils import RemoteOpenAIServer


def test_systemone_validates_options_for_the_selected_video_decoder():
    model = "vllm-sr/d3-edge"
    video = base64.b64encode(create_long_gop_video(num_frames=8, fps=4)).decode()
    args = [
        "--load-format",
        "dummy",
        "--enforce-eager",
        "--max-model-len",
        "2048",
        "--media-io-kwargs",
        '{"video":{"backend":"torchcodec","hw_decoders":1}}',
    ]
    with RemoteOpenAIServer(model, args) as server:
        response = requests.post(
            server.url_for("v1/systemone"),
            json={
                "model": model,
                "state": "Watch the clip.",
                "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
                "videos": [f"data:video/mp4;base64,{video}"],
            },
        )
    assert response.status_code == 400, response.text
    message = response.json()["error"]["message"]
    assert "hw_decoders is not supported by the 'torchcodec' backend" in message
