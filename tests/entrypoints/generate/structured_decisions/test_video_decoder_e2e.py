# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pybase64 as base64
import requests

from tests.multimodal.utils import create_long_gop_video
from tests.utils import RemoteOpenAIServer


def test_systemone_decodes_video_with_torchcodec():
    model = "vllm-sr/d3-edge"
    video = base64.b64encode(create_long_gop_video(num_frames=8, fps=4)).decode()
    args = [
        "--load-format",
        "dummy",
        "--enforce-eager",
        "--max-model-len",
        "2048",
        "--media-io-kwargs",
        '{"video":{"backend":"torchcodec"}}',
    ]
    with RemoteOpenAIServer(
        model, args, env_dict={"OPENCV_VIDEOIO_PRIORITY_FFMPEG": "0"}
    ) as server:
        response = requests.post(
            server.url_for("v1/systemone"),
            json={
                "model": model,
                "state": "Watch the clip.",
                "questions": {"red": {"type": "noul", "instructions": "Is it red?"}},
                "videos": [f"data:video/mp4;base64,{video}"],
            },
        )
    assert response.status_code == 200, response.text
    assert "red" in response.json()["answers"]
