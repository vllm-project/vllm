# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E tests for render endpoints via `vllm launch` (GPU-less serving)."""

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import pytest_asyncio
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, TokenizersBackend

from tests.utils import RemoteLaunchRenderServer
from vllm.multimodal.utils import encode_audio_url, encode_video_url
from vllm.tokenizers import get_tokenizer

pytestmark = pytest.mark.skip_rust_frontend(
    "`vllm launch render` does not start the Rust frontend yet"
)

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"
FINGERPRINT_FIXTURE = (
    Path(__file__).parents[4] / "renderers" / "render_fingerprint_fixture"
)
THINK_START_ID = 4
THINK_END_ID = 5


def test_glm47_derender_rejects_changed_container():
    model = "zai-org/GLM-4.7"
    tokenizer = get_tokenizer(tokenizer_name=model)
    args = ["--tool-call-parser", "glm47", "--enable-auto-tool-choice"]
    request = {
        "model": model,
        "messages": [{"role": "user", "content": "test"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"rows": {"type": "array"}},
                    },
                },
            }
        ],
    }
    with RemoteLaunchRenderServer(model, args) as server:
        url = server.url_for("v1/chat/completions/derender")

        def post(text, state=None, finish=None):
            ids = tokenizer.encode(text, add_special_tokens=False)
            return httpx.post(
                url,
                timeout=30,
                json={
                    "stream": True,
                    "model": model,
                    "stream_state": state,
                    "prompt_token_ids": [],
                    "chat_request": request,
                    "generate_chunk": {
                        "request_id": "test",
                        "choices": [
                            {"index": 0, "token_ids": ids, "finish_reason": finish}
                        ],
                    },
                },
            )

        head = post("<tool_call>f<arg_key>rows</arg_key><arg_value>[1]")
        assert head.status_code == 200, head.text
        data = head.json()
        delta = data["chunk"]["choices"][0]["delta"]["tool_calls"][0]
        assert delta["function"]["arguments"].endswith("[1]")
        state = data["stream_state"]
        tail = "</arg_value></tool_call>"
        assert post(tail, state, "stop").status_code == 200
        for suffix in (
            " trailing",
            "</arg_value><arg_key>rows</arg_key><arg_value>[2]",
        ):
            response = post(suffix + tail, state, "stop")
            assert response.status_code == 400, response.text
            assert "derender failed" in response.json()["error"]["message"]


@pytest.fixture
def local_chat_model(tmp_path):
    vocab = {
        "[UNK]": 0,
        "<s>": 1,
        "</s>": 2,
        "rendered": 3,
        "<think>": THINK_START_ID,
        "</think>": THINK_END_ID,
    }
    LlamaConfig(
        max_position_embeddings=1024,
        vocab_size=len(vocab),
    ).save_pretrained(tmp_path)
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.add_special_tokens(["<think>", "</think>"])
    tokenizer = TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        bos_token="<s>",
        eos_token="</s>",
        chat_template="{{ 'rendered' }}",
    )
    tokenizer.save_pretrained(tmp_path)
    return str(tmp_path)


def test_chat_render_reserves_deepseek_tokenizer_options(local_chat_model):
    with RemoteLaunchRenderServer(
        local_chat_model, ["--tokenizer-mode", "deepseek_v32"]
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        request = {"messages": [{"role": "user", "content": "Hello"}]}
        rejected = httpx.post(
            url,
            json={**request, "chat_template_kwargs": {"max_length": 16}},
            timeout=10,
        )
        assert rejected.status_code == 400, rejected.text
        assert rejected.json()["error"]["param"] == "chat_template_kwargs"

        rendered = httpx.post(
            url,
            json={**request, "chat_template_kwargs": {"enable_thinking": False}},
            timeout=10,
        )
        assert rendered.status_code == 200, rendered.text
        assert rendered.json()["token_ids"]


@pytest.mark.parametrize(
    ("key", "value"), [("return_dict", False), ("return_tensors", None)]
)
def test_chat_render_reserves_hf_tokenizer_output_options(local_chat_model, key, value):
    with RemoteLaunchRenderServer(
        local_chat_model, ["--tokenizer-mode", "hf"]
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        request = {"messages": [{"role": "user", "content": "Hello"}]}
        rendered = httpx.post(url, json=request, timeout=10)
        assert rendered.status_code == 200, rendered.text
        assert rendered.json()["token_ids"] == [3]

        rejected = httpx.post(
            url, json={**request, "chat_template_kwargs": {key: value}}, timeout=10
        )
        assert rejected.status_code == 400, rejected.text
        error = rejected.json()["error"]
        assert error["param"] == "chat_template_kwargs"
        assert key in error["message"]


def test_responses_render_leaves_unset_template_kwargs_undefined(local_chat_model):
    template = (
        "{{ 'rendered' if null_value is not defined and auto_value is not defined "
        "and set_value is defined else 'missing' }}"
    )
    with RemoteLaunchRenderServer(
        local_chat_model, ["--tokenizer-mode", "hf", "--chat-template", template]
    ) as server:
        response = httpx.post(
            server.url_for("v1/responses/render"),
            json={
                "input": "Hello",
                "chat_template_kwargs": {
                    "null_value": None,
                    "auto_value": "auto",
                    "set_value": False,
                },
            },
            timeout=10,
        )

    assert response.status_code == 200, response.text
    assert response.json()["token_ids"] == [3]


def test_responses_render_treats_null_template_kwarg_as_omitted(local_chat_model):
    with RemoteLaunchRenderServer(
        local_chat_model, ["--tokenizer-mode", "deepseek_v4"]
    ) as server:
        url = server.url_for("v1/responses/render")
        for kwargs, expected in (
            ({}, THINK_START_ID),
            ({"enable_thinking": None}, THINK_START_ID),
            ({"enable_thinking": False}, THINK_END_ID),
        ):
            response = httpx.post(
                url, json={"input": "Hello", "chat_template_kwargs": kwargs}, timeout=10
            )
            assert response.status_code == 200, response.text
            assert response.json()["token_ids"][-1] == expected


@pytest.mark.parametrize(
    ("model", "budget", "cache_gb", "device_normalize"),
    [
        ("Qwen/Qwen3-VL-Reranker-2B", 512 * 1024, 0, True),
        ("Qwen/Qwen3-VL-Reranker-2B", 2 * 1024**2, 0, False),
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", 3 * 1024**2, 1, True),
        ("google/gemma-4-E2B-it", 6 * 1024**2, 0, True),
    ],
)
def test_chat_render_rejects_over_budget_video_tensors(
    model: str, budget: int, cache_gb: int, device_normalize: bool
):
    """Each clip fits alone, but the combined preprocessing tensors do not."""
    args = [
        "--host",
        "127.0.0.1",
        "--dtype",
        "float32",
        "--max-model-len",
        "4096",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 2}',
        "--mm-processor-cache-gb",
        str(cache_gb),
        (
            "--mm-device-do-normalize"
            if device_normalize
            else "--no-mm-device-do-normalize"
        ),
    ]
    videos = [
        {"type": "video_url", "video_url": {"url": encode_video_url(frames)}}
        for frames in (
            np.zeros((4, 128, 128, 3), dtype=np.uint8),
            np.full((4, 128, 128, 3), 128, dtype=np.uint8),
        )
    ]
    with RemoteLaunchRenderServer(
        model,
        args,
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(budget)},
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        response = httpx.post(
            url,
            json={"model": model, "messages": [{"role": "user", "content": videos}]},
            timeout=30,
        )
        assert response.status_code == 400, response.text[:1000]
        assert (
            "VLLM_MAX_MEDIA_PREPROCESSING_BYTES" in response.json()["error"]["message"]
        )

        for video in videos:
            response = httpx.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": [video]}],
                },
                timeout=30,
            )
            assert response.status_code == 200, response.text[:1000]

        if cache_gb:
            response = httpx.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": videos}],
                },
                timeout=30,
            )
            assert response.status_code == 200, response.text[:1000]


def test_chat_render_llava_video_budget_uses_effective_options():
    model = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    # Two float32 frames fit without resizing, but exceed the budget at 384x384.
    with RemoteLaunchRenderServer(
        model,
        [
            "--host",
            "127.0.0.1",
            "--dtype",
            "float32",
            "--mm-processor-cache-gb",
            "0",
            "--no-mm-device-do-normalize",
            "--trust-request-mm-kwargs",
        ],
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(64 * 1024)},
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        for frame_count, videos_kwargs, status in (
            (2, {"do_resize": False}, 200),
            (2, {"size": {"shortest_edge": 24}}, 200),
            (2, {}, 400),
            (2, {"size": {"height": "invalid", "width": 24}}, 400),
            (6, {"do_resize": False, "do_sample_frames": True, "num_frames": 2}, 200),
        ):
            video_url = encode_video_url(
                np.zeros((frame_count, 32, 48, 3), dtype=np.uint8)
            )
            response = httpx.post(
                url,
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "video_url", "video_url": {"url": video_url}}
                            ],
                        }
                    ],
                    "mm_processor_kwargs": {"videos_kwargs": videos_kwargs},
                },
                timeout=30,
            )
            assert response.status_code == status, response.text[:1000]
            if not videos_kwargs:
                error = response.json()["error"]["message"]
                assert "VLLM_MAX_MEDIA_PREPROCESSING_BYTES" in error


def test_chat_render_gemma4_video_budget_uses_image_processor_options():
    model = "google/gemma-4-E2B-it"
    video_url = encode_video_url(np.zeros((2, 96, 96, 3), dtype=np.uint8))
    # With device normalization both frames are uint8. Float32 frames would
    # exceed the same budget because the output is concatenated.
    with RemoteLaunchRenderServer(
        model,
        [
            "--host",
            "127.0.0.1",
            "--dtype",
            "float32",
            "--max-model-len",
            "4096",
            "--mm-processor-cache-gb",
            "0",
            "--mm-device-do-normalize",
            "--trust-request-mm-kwargs",
        ],
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(2 * 1024**2)},
    ) as server:
        response = httpx.post(
            server.url_for("v1/chat/completions/render"),
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": video_url}}
                        ],
                    }
                ],
                "mm_processor_kwargs": {"videos_kwargs": {"do_normalize": True}},
            },
            timeout=30,
        )

    assert response.status_code == 200, response.text[:1000]


def test_chat_render_video_options_keep_default_count_limit():
    model = "Qwen/Qwen3-VL-Reranker-2B"
    video_url = encode_video_url(np.zeros((4, 16, 16, 3), dtype=np.uint8))
    content = [{"type": "video_url", "video_url": {"url": video_url}}] * 33
    with RemoteLaunchRenderServer(
        model,
        ["--limit-mm-per-prompt", '{"video": {"num_frames": 4}}'],
    ) as server:
        response = httpx.post(
            server.url_for("v1/chat/completions/render"),
            json={"model": model, "messages": [{"role": "user", "content": content}]},
            timeout=30,
        )

    assert response.status_code == 400, response.text[:1000]
    assert "At most 32 video" in response.json()["error"]["message"]


@pytest.fixture(scope="module")
def server():
    args: list[str] = []
    with RemoteLaunchRenderServer(MODEL_NAME, args, max_wait_seconds=120) as srv:
        yield srv


@pytest_asyncio.fixture
async def client(server):
    async with httpx.AsyncClient(
        base_url=server.url_for(""), timeout=30.0
    ) as http_client:
        yield http_client


# -- Chat Completion Render --


@pytest.mark.parametrize(
    "model,budget,error_text",
    [
        ("Qwen/Qwen3-ASR-0.6B", 1_000_000, "Qwen3-ASR audio preprocessing exceeds"),
        (
            "Qwen/Qwen2-Audio-7B-Instruct",
            20_000_000,
            "Qwen2-Audio preprocessing exceeds",
        ),
    ],
)
def test_chat_render_rejects_audio_preprocessing_over_budget(model, budget, error_text):
    audio_url = encode_audio_url(np.zeros(16000, dtype=np.float32), 16000)

    with RemoteLaunchRenderServer(
        model,
        [],
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(budget)},
    ) as srv:
        for count, expected_status in [(1, 200), (4, 400)]:
            response = httpx.post(
                srv.url_for("v1/chat/completions/render"),
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio_url", "audio_url": {"url": audio_url}}
                                for _ in range(count)
                            ],
                        }
                    ],
                },
                timeout=60,
            )
            assert response.status_code == expected_status, response.text[:300]
            if count == 4:
                assert error_text in response.text


@pytest.mark.asyncio
async def test_chat_render_basic(client):
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, how are you?"}],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Response should be a GenerateRequest dict
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0
    assert all(isinstance(t, int) for t in data["token_ids"])


@pytest.mark.asyncio
async def test_chat_render_multi_turn(client):
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0


@pytest.mark.asyncio
async def test_chat_render_multiple_chat_templates():
    # Ships chat_template.jinja and additional_chat_templates/reranker.jinja
    model = "Qwen/Qwen3-VL-Reranker-2B"
    with RemoteLaunchRenderServer(model, [], max_wait_seconds=120) as srv:
        async with httpx.AsyncClient(
            base_url=srv.url_for(""), timeout=30.0
        ) as http_client:
            response = await http_client.post(
                "/v1/chat/completions/render",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )

    assert response.status_code == 200
    token_ids = response.json()["token_ids"]
    assert token_ids == [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]


# -- Completion Render --


@pytest.mark.asyncio
async def test_completion_render_basic(client):
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Once upon a time",
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data, list)
    assert len(data) > 0

    first_prompt = data[0]
    assert "token_ids" in first_prompt
    assert "sampling_params" in first_prompt
    assert "model" in first_prompt
    assert "request_id" in first_prompt
    assert isinstance(first_prompt["token_ids"], list)
    assert len(first_prompt["token_ids"]) > 0
    assert first_prompt["request_id"].startswith("cmpl-")


@pytest.mark.asyncio
async def test_completion_render_multiple_prompts(client):
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": ["Hello world", "Goodbye world"],
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data, list)
    assert len(data) == 2

    for prompt in data:
        assert "token_ids" in prompt
        assert "sampling_params" in prompt
        assert "model" in prompt
        assert "request_id" in prompt
        assert len(prompt["token_ids"]) > 0
        assert prompt["request_id"].startswith("cmpl-")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,payload",
    [
        pytest.param(
            "/v1/chat/completions/render",
            {"messages": [{"role": "user", "content": "Hello"}]},
            id="chat",
        ),
        pytest.param("/v1/completions/render", {"prompt": "Hello"}, id="completion"),
        pytest.param("/v1/responses/render", {"input": "Hello"}, id="responses"),
        pytest.param(
            "/v1/messages/render",
            {
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            id="messages",
        ),
    ],
)
@pytest.mark.parametrize(
    "model_name,display_name",
    [
        pytest.param("nonexistent-model", "nonexistent-model", id="short"),
        pytest.param("x" * 256, "x" * 256, id="boundary"),
        pytest.param("x" * 257, "x" * 256 + "...", id="truncated"),
        pytest.param("x" * 16384, "x" * 256 + "...", id="oversized"),
        pytest.param("\u00e9" * 257, "\u00e9" * 256 + "...", id="unicode"),
    ],
)
async def test_render_invalid_model_error_is_bounded(
    client, endpoint, payload, model_name, display_name
):
    response = await client.post(
        endpoint,
        json={"model": model_name, **payload},
    )

    assert response.status_code == 404
    assert response.json()["error"] == {
        "message": (
            f"The model `{display_name}` does not exist. Valid aliases: {MODEL_NAME}."
        ),
        "type": "NotFoundError",
        "param": "model",
        "code": 404,
    }


def test_render_skip_model_name_validation(local_chat_model):
    with RemoteLaunchRenderServer(
        local_chat_model, ["--tokenizer-mode", "hf", "--skip-model-name-validation"]
    ) as server:
        response = httpx.post(
            server.url_for("v1/chat/completions/render"),
            json={
                "model": "gateway-alias",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            timeout=10,
        )
    assert response.status_code == 200, response.text
    assert response.json()["token_ids"] == [3]


@pytest.mark.asyncio
async def test_render_is_fast(client):
    """Render should complete quickly since there is no inference."""
    import time

    start = time.perf_counter()
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Tell me a very long story about " * 10,
        },
    )
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    assert elapsed < 2.0


# -- Health & Models --


@pytest.mark.asyncio
async def test_health_endpoint(client):
    response = await client.get("/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_models_endpoint(client):
    response = await client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "data" in data
    model_ids = [m["id"] for m in data["data"]]
    assert MODEL_NAME in model_ids


# -- Render fingerprint --


@pytest.mark.asyncio
async def test_render_fingerprint_matches_its_manifest(client):
    """The digest must be recomputable from the manifest the server exposes,
    so a mismatch can be diagnosed by diffing two manifests."""
    from vllm.renderers.fingerprint import canonical_json

    response = await client.get("/inference/v1/render_fingerprint")

    assert response.status_code == 200
    data = response.json()
    layout, digest, tag = data["render_fingerprint"].split(":")
    assert layout == "rf1"
    assert digest == hashlib.sha256(canonical_json(data["manifest"])).hexdigest()
    assert tag.startswith("vllm-py/") and ";renderer=hf;tokenizer=" in tag
    assert data["manifest"]["files"]["tokenizer.json"] is not None
    assert data["manifest"]["flags"]["max_model_len"] is None
    assert data["manifest"]["flags"]["video_pruning_method"] is None
    # Server-side defaults the operator did not pass must stay out, or a
    # frontend without that flag could never produce the same manifest.
    assert data["manifest"]["flags"]["default_chat_template_kwargs"] is None


def test_render_fingerprint_keeps_a_long_inline_chat_template():
    """An inline `--chat-template` longer than a file name must not be probed
    as a path: the server would fail to start."""
    template = (
        "{# " + "x" * 300 + " #}{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    args = ["--chat-template", template]

    with RemoteLaunchRenderServer(MODEL_NAME, args, max_wait_seconds=120) as srv:
        response = httpx.get(srv.url_for("inference/v1/render_fingerprint"))

    assert response.json()["manifest"]["flags"]["chat_template"] == template


def test_render_fingerprint_flags_match_the_shared_fixture(tmp_path):
    """The shared fixture pins the `flags` each frontend must report for one
    set of command-line flags. The server must map those flags to the same
    manifest keys, or two frontends with equal flags would never match."""
    expected = json.loads(
        (FINGERPRINT_FIXTURE / "expected.json").read_text(encoding="utf-8")
    )["manifest"]["flags"]
    template = tmp_path / "template.jinja"
    template.write_bytes(expected["chat_template"].encode())
    args = [
        "--chat-template",
        str(template),
        "--chat-template-content-format",
        expected["chat_template_content_format"],
        "--default-chat-template-kwargs",
        json.dumps(expected["default_chat_template_kwargs"]),
        "--reasoning-parser",
        expected["reasoning_parser"],
        "--trust-request-chat-template",
    ]

    with RemoteLaunchRenderServer(MODEL_NAME, args, max_wait_seconds=120) as srv:
        response = httpx.get(srv.url_for("inference/v1/render_fingerprint"))

    assert response.json()["manifest"]["flags"] == expected


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(
            ["--default-chat-template-kwargs", json.dumps({"n": 2**53 + 1})],
            id="flag value with no canonical encoding",
        ),
        pytest.param(["--skip-tokenizer-init"], id="no tokenizer"),
    ],
)
def test_render_server_starts_without_a_fingerprint_it_cannot_compute(args):
    """A fingerprint that cannot be computed must not stop the server: it
    starts and reports that it has none."""
    with RemoteLaunchRenderServer(MODEL_NAME, args, max_wait_seconds=120) as srv:
        response = httpx.get(srv.url_for("inference/v1/render_fingerprint"))

    assert response.status_code == 501


def test_render_fingerprint_records_a_parser_from_structured_outputs_config():
    """`--structured-outputs-config` sets the reasoning parser as
    `--reasoning-parser` does, so the manifest must record it too."""
    args = ["--structured-outputs-config", json.dumps({"reasoning_parser": "qwen3"})]

    with RemoteLaunchRenderServer(MODEL_NAME, args, max_wait_seconds=120) as srv:
        response = httpx.get(srv.url_for("inference/v1/render_fingerprint"))

    assert response.json()["manifest"]["flags"]["reasoning_parser"] == "qwen3"


def test_render_fingerprint_leaves_out_a_model_default_parser():
    """A model can resolve its own default parser into the parsed arguments
    (gpt-oss does). The manifest records what the operator configured, so a
    frontend that derives the default differently still matches."""
    from vllm.entrypoints.common.cli_args import (
        make_arg_parser,
        validate_parsed_serve_args,
    )
    from vllm.entrypoints.scale_out.render.fingerprint import (
        _configured_reasoning_parser,
    )
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    args = make_arg_parser(FlexibleArgumentParser()).parse_args([])
    validate_parsed_serve_args(args)
    args.structured_outputs_config.reasoning_parser = "openai_gptoss"

    assert _configured_reasoning_parser(args) is None
