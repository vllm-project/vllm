# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chat embedding requests follow the chat template settings in the
checkpoint's Sentence Transformers config.

Qwen3-VL-Embedding's config asks for the generation prompt. Sentence
Transformers then tokenizes chat input with the processor, which appends
`<|endoftext|>`, and vLLM chat requests append it when `add_special_tokens` is
set. Only the prompt matters here, so the model has dummy weights and one
decoder layer. With dummy weights the pooled vector follows the last token, so
comparing embeddings checks the last token and `prompt_tokens` checks the
length.
"""

import json

import pytest
import requests
from transformers import AutoProcessor

from tests.models.utils import check_embeddings_close
from tests.utils import RemoteOpenAIServer
from vllm.assets.image import ImageAsset
from vllm.multimodal.utils import encode_image_url

MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
# The token counts below depend on this revision's chat template and tokenizer.
REVISION = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
TEXT = "A woman playing with her dog on a beach at sunset."
MESSAGES = [{"role": "user", "content": [{"type": "text", "text": TEXT}]}]
# Default system prompt, user turn, "<|im_start|>assistant\n", "<|endoftext|>".
ST_TEXT_TOKENS = 32
ST_IMAGE_TOKENS = 26  # 56x56 image


@pytest.fixture(scope="module")
def server():
    args = [
        "--revision",
        REVISION,
        "--runner",
        "pooling",
        "--load-format",
        "dummy",
        "--hf-overrides",
        json.dumps({"text_config": {"num_hidden_layers": 1}}),
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"image": {"count": 1, "width": 128, "height": 128}, "video": 0}),
        "--trust-request-chat-template",
        "--gpu-memory-utilization",
        "0.2",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def processor():
    return AutoProcessor.from_pretrained(MODEL_NAME, revision=REVISION)


def _st_token_ids(processor, messages: list[dict]) -> list[int]:
    """Token ids that Sentence Transformers pools for one conversation."""
    output = processor.apply_chat_template(
        [messages], add_generation_prompt=True, tokenize=True, return_dict=True
    )
    return list(output["input_ids"][0])


def _post(server: RemoteOpenAIServer, path: str, body: dict) -> dict:
    response = requests.post(server.url_for(path), json={"model": MODEL_NAME, **body})
    response.raise_for_status()
    return response.json()


def _embed(server: RemoteOpenAIServer, path: str, body: dict):
    """The first embedding of a request and its number of prompt tokens."""
    if path == "v2/embed":
        data = _post(server, path, {"embedding_types": ["float"], **body})
        tokens = data["meta"]["billed_units"]["input_tokens"]
        return data["embeddings"]["float"][0], tokens
    data = _post(server, path, {"encoding_format": "float", **body})
    key = "embedding" if path == "v1/embeddings" else "data"
    return data["data"][0][key], data["usage"]["prompt_tokens"]


@pytest.mark.parametrize(
    ("path", "body", "num_tokens"),
    [
        (
            "v1/embeddings",
            {"messages": MESSAGES, "add_special_tokens": True},
            ST_TEXT_TOKENS,
        ),
        (
            "pooling",
            {"messages": MESSAGES, "task": "embed", "add_special_tokens": True},
            ST_TEXT_TOKENS,
        ),
        # Without `add_special_tokens`, the prompt stops before `<|endoftext|>`.
        ("v1/embeddings", {"messages": MESSAGES}, ST_TEXT_TOKENS - 1),
        # `/v2/embed` has no chat options, so it relies on the defaults.
        (
            "v2/embed",
            {"inputs": [{"content": MESSAGES[0]["content"]}]},
            ST_TEXT_TOKENS - 1,
        ),
    ],
    ids=["embeddings", "pooling", "embeddings-default", "cohere-default"],
)
def test_chat_follows_sentence_transformers(server, processor, path, body, num_tokens):
    token_ids = _st_token_ids(processor, MESSAGES)
    assert len(token_ids) == ST_TEXT_TOKENS
    assert processor.tokenizer.decode(token_ids[-4:]) == (
        "<|im_start|>assistant\n<|endoftext|>"
    )

    expected, _ = _embed(server, "v1/embeddings", {"input": token_ids[:num_tokens]})
    embedding, prompt_tokens = _embed(server, path, body)

    assert prompt_tokens == num_tokens
    check_embeddings_close(
        embeddings_0_lst=[expected],
        embeddings_1_lst=[embedding],
        name_0="sentence_transformers",
        name_1=path,
    )


def test_image_chat_matches_sentence_transformers(server, processor):
    image = ImageAsset("stop_sign").pil_image.resize((56, 56))
    st_messages = [{"role": "user", "content": [{"type": "image", "image": image}]}]
    assert len(_st_token_ids(processor, st_messages)) == ST_IMAGE_TOKENS

    url = encode_image_url(image)
    content = [{"type": "image_url", "image_url": {"url": url}}]
    body = {
        "messages": [{"role": "user", "content": content}],
        "add_special_tokens": True,
    }
    _, prompt_tokens = _embed(server, "v1/embeddings", body)
    cohere = _post(server, "v2/embed", {"images": [url], "embedding_types": ["float"]})

    assert prompt_tokens == ST_IMAGE_TOKENS
    # `/v2/embed` bills the whole prompt as image tokens, without `<|endoftext|>`.
    assert cohere["meta"]["billed_units"]["image_tokens"] == ST_IMAGE_TOKENS - 1


@pytest.mark.parametrize(
    ("options", "num_tokens"),
    [
        # A request option replaces the checkpoint's setting.
        ({"add_generation_prompt": False}, 28),
        # The workaround from #33167 still works.
        (
            {
                "messages": [*MESSAGES, {"role": "assistant", "content": ""}],
                "continue_final_message": True,
                "add_special_tokens": True,
            },
            ST_TEXT_TOKENS,
        ),
    ],
    ids=["no-agp", "workaround"],
)
def test_request_options(server, options, num_tokens):
    body = {"messages": MESSAGES, **options}
    assert _embed(server, "v1/embeddings", body)[1] == num_tokens


def test_other_requests_keep_their_prompt(server, processor):
    """A request's own chat template drops the checkpoint's settings, and plain
    text keeps the completion path."""
    body = {"messages": MESSAGES, "chat_template": processor.chat_template}
    assert _embed(server, "v1/embeddings", body)[1] == 28
    assert _embed(server, "v1/embeddings", {"input": TEXT})[1] == 13
