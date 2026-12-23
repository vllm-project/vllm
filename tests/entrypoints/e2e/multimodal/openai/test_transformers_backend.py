# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tests.utils import RemoteOpenAIServer
from vllm.assets.image import ImageAsset
from vllm.multimodal.utils import encode_image_url

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"


def test_chat_with_image():
    """The Rust frontend has no processor of its own for this model. It takes the one
    of the Transformers backend, which runs in a Python process."""
    args = [
        "--model-impl",
        "transformers",
        "--enforce-eager",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "2",
    ]
    url = encode_image_url(ImageAsset("stop_sign").pil_image)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "What is in this image?"},
            ],
        }
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as server:
        chat = server.get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            max_completion_tokens=10,
            temperature=0.0,
        )
    assert chat.choices[0].message.content
    assert chat.usage.prompt_tokens == 876  # Same on both frontends
