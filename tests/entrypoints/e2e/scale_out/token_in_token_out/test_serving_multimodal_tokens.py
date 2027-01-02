# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for multimodal features through the /inference/v1/generate endpoint.

Mirrors test_serving_tokens.py but exercises the multimodal piping
using Qwen/Qwen3-VL-2B-Instruct end-to-end via the server's /render ->
/generate -> /detokenize path. Intentionally avoids running the HF
processor in the pytest parent process to keep os.fork() in other
tests (e.g. entrypoints/rl/weight_transfer/test_offline.py) deadlock-free.
"""

import asyncio
import copy
import hashlib
import io
import json
import threading
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import numpy as np
import pybase64 as base64
import pytest
import pytest_asyncio
import torch
from PIL import Image
from safetensors.torch import save as save_safetensors
from transformers import AutoConfig

import vllm.envs as envs
from tests.config_utils import create_test_vllm_config
from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
    encode_mm_kwargs_item,
)
from vllm.multimodal.cache import ShmObjectStoreSenderCache, processor_cache_from_config
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
)
from vllm.multimodal.utils import encode_image_url, encode_video_url

MODEL_NAME = "Qwen/Qwen3-VL-2B-Instruct"
GEN_ENDPOINT = "/inference/v1/generate"
RENDER_ENDPOINT = "/v1/chat/completions/render"
DETOKENIZE_ENDPOINT = "/detokenize"
S3_BUCKET = "mm-tensors"
S3_PREFIX = "rollouts"
# GETs of keys under `concurrent/` wait until this many are in flight.
CONCURRENT_READS = threading.Barrier(2, timeout=30)
# Keys of every GET the store served.
GET_PATHS: list[str] = []


@pytest.fixture(scope="module")
def test_image():
    return Image.new("RGB", (224, 224), color=(255, 0, 0))


@pytest.fixture(scope="module")
def s3_store():
    """Objects served by a local stand-in for an S3 endpoint, by `bucket/key`."""
    objects: dict[str, bytes] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.removeprefix("/")
            GET_PATHS.append(path)
            if "/concurrent/" in path:
                CONCURRENT_READS.wait()
            body = objects.get(path)
            self.send_response(404 if body is None else 200)
            body = body or b"<Error><Code>NoSuchKey</Code></Error>"
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}", objects
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


@pytest.fixture(scope="module")
def server(s3_store):
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--enable-scale-out",
    ]
    # The Rust frontend does not implement kwargs_refs and refuses the flag.
    if not envs.VLLM_USE_RUST_FRONTEND:
        args += [
            "--mm-tensor-refs-config",
            json.dumps(
                {
                    "s3_allowed_uri_prefix": f"s3://{S3_BUCKET}/{S3_PREFIX}",
                    # Room for about three 224x224 items, so a leaked
                    # reservation blocks later requests.
                    "max_request_bytes": 1024**2,
                    "max_reserved_bytes": 2 * 1024**2,
                }
            ),
        ]
    env = {
        "S3_ENDPOINT_URL": s3_store[0],
        "AWS_ACCESS_KEY_ID": "test",
        "AWS_SECRET_ACCESS_KEY": "test",
        "AWS_DEFAULT_REGION": "us-east-1",
    }

    with RemoteOpenAIServer(MODEL_NAME, args, env_dict=env) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server: RemoteOpenAIServer):
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    headers = {"Authorization": f"Bearer {server.DUMMY_API_KEY}"}
    async with httpx.AsyncClient(
        transport=transport,
        base_url=server.url_root,
        timeout=600,
        headers=headers,
    ) as c:
        yield c


class TestQwenFeatureValidation:
    model = "Qwen/Qwen2.5-VL-3B-Instruct"

    @pytest.fixture(scope="class")
    def qwen_client(self):
        args = [
            "--enable-scale-out",
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--max-model-len",
            "2048",
        ]
        if not envs.VLLM_USE_RUST_FRONTEND:
            args.append("--enable-prompt-embeds")
        with (
            RemoteOpenAIServer(self.model, args) as server,
            httpx.Client(
                base_url=server.url_root,
                headers={"Authorization": f"Bearer {server.DUMMY_API_KEY}"},
                timeout=120,
            ) as client,
        ):
            yield client

    def _render_features(self, client, content):
        rendered = client.post(
            RENDER_ENDPOINT,
            json={
                "model": self.model,
                "mm_payload": "tensors",
                "messages": [{"role": "user", "content": content}],
            },
        )
        rendered.raise_for_status()
        return rendered.json()

    @pytest.fixture(scope="class")
    def qwen_feature_controls(self, qwen_client, test_image):
        controls = {}

        def get_control(modality):
            if modality not in controls:
                media_type = f"{modality}_url"
                url = (
                    encode_video_url(np.stack([np.asarray(test_image)] * 4))
                    if modality == "video"
                    else encode_image_url(test_image)
                )
                content = [
                    {"type": media_type, media_type: {"url": url}},
                    {"type": "text", "text": f"What color is this {modality}?"},
                ]
                valid = self._render_features(qwen_client, content)
                valid["sampling_params"] = {"max_tokens": 1, "temperature": 0}
                generated = qwen_client.post(GEN_ENDPOINT, json=valid)
                assert generated.status_code == 200, generated.text
                assert generated.json()["choices"][0]["token_ids"]
                controls[modality] = (url, content, valid)
            return copy.deepcopy(controls[modality])

        return get_control

    @pytest.mark.skip_rust_frontend("does not support --enable-prompt-embeds")
    def test_generate_accepts_image_with_prompt_embeds(self, qwen_client, test_image):
        hidden_size = (
            AutoConfig.from_pretrained(self.model).get_text_config().hidden_size
        )
        buffer = io.BytesIO()
        torch.save(torch.zeros(2, hidden_size), buffer)
        response = qwen_client.post(
            RENDER_ENDPOINT,
            json={
                "model": self.model,
                "mm_payload": "tensors",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "prompt_embeds",
                                "data": base64.b64encode(buffer.getvalue()).decode(),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": encode_image_url(test_image)},
                            },
                            {"type": "text", "text": "Describe the image."},
                        ],
                    }
                ],
            },
        )
        response.raise_for_status()
        payload = response.json()
        assert set(payload["features"]["mm_hashes"]) == {"image", "prompt_embeds"}
        payload["sampling_params"] = {"max_tokens": 1, "temperature": 0}
        generated = qwen_client.post(GEN_ENDPOINT, json=payload)
        assert generated.status_code == 200, generated.text
        assert generated.json()["choices"][0]["token_ids"]

    @pytest.mark.skip_rust_frontend(
        "does not implement Python feature-cache transport policy"
    )
    def test_generate_lru_feature_cache_transport_policy(self, qwen_client):
        _assert_feature_cache_transport_policy(qwen_client, self.model, "lru")

    @pytest.mark.parametrize(
        ("modality", "variant"),
        [
            pytest.param(
                modality,
                variant,
                id=f"{modality}-{variant}",
                marks=(
                    pytest.mark.skip_rust_frontend(
                        f"does not validate native Qwen {modality} features"
                    )
                    if variant != "self"
                    else ()
                ),
            )
            for modality, variants in [
                ("image", ("self", "grid", "empty", "rank", "frames")),
                (
                    "video",
                    (
                        "grid",
                        "dtype",
                        "mask",
                        "cached-mask",
                        "cached-span",
                        "mixed-grid",
                    ),
                ),
            ]
            for variant in variants
        ],
    )
    def test_generate_rejects_malformed_features(
        self, qwen_client, qwen_feature_controls, modality, variant
    ):
        client = qwen_client
        media_type = f"{modality}_url"
        url, content, valid = qwen_feature_controls(modality)
        features = copy.deepcopy(valid["features"])
        if not variant.startswith("cached-"):
            features["mm_hashes"][modality][0] = f"malformed-{variant}"
        token_ids = valid["token_ids"]
        control = valid
        if variant == "mixed-grid":
            image_url = encode_image_url(Image.new("RGB", (56, 56), color="blue"))
            mixed = self._render_features(
                client,
                [*content, {"type": "image_url", "image_url": {"url": image_url}}],
            )
            token_ids = _collapse_placeholders(
                mixed["token_ids"],
                {"image": mixed["features"]["mm_placeholders"]["image"]},
            )
            features = {
                key: {"video": value["video"]}
                for key, value in mixed["features"].items()
                if value
            }
            control = {
                **valid,
                "token_ids": token_ids,
                "features": copy.deepcopy(features),
                "content_parts": [{"type": "image_url", "url": image_url}],
            }
        if variant in ("grid", "mixed-grid"):
            metadata = decode_mm_kwargs_item(features["mm_metadata"][modality][0])
            metadata[f"{modality}_grid_thw"].data = torch.tensor([1, 2, 2])
            features["mm_metadata"][modality][0] = encode_mm_kwargs_item(metadata)
        elif variant == "dtype":
            item = decode_mm_kwargs_item(features["kwargs_data"]["video"][0])
            pixels = item["pixel_values_videos"]
            pixels.data = pixels.data.to(torch.float8_e4m3fn)
            features["kwargs_data"]["video"][0] = encode_mm_kwargs_item(item)
        elif variant in ("mask", "cached-mask", "cached-span"):
            if variant.startswith("cached-"):
                warm = client.post(
                    GEN_ENDPOINT,
                    json={
                        "token_ids": _collapse_placeholders(
                            token_ids, features["mm_placeholders"]
                        ),
                        "content_parts": [{"type": media_type, "url": url}],
                        "sampling_params": valid["sampling_params"],
                        "return_token_ids": True,
                    },
                )
                warm.raise_for_status()
                result = warm.json()
                token_ids = result["prompt_token_ids"]
                features = {
                    "mm_hashes": result["mm_hashes"],
                    "mm_placeholders": result["mm_placeholders"],
                }
                cached = {**valid, "token_ids": token_ids, "features": features}
                cached_response = client.post(GEN_ENDPOINT, json=cached)
                assert cached_response.status_code == 200, cached_response.text
                assert cached_response.json()["choices"][0]["token_ids"]
                control = copy.deepcopy(cached)
            placeholder = features["mm_placeholders"][modality][0]
            if variant == "cached-span":
                offset, length = placeholder["offset"], placeholder["length"]
                token_ids = list(token_ids)
                token_ids[offset : offset + length] *= 2
                placeholder["length"] *= 2
            else:
                placeholder["is_embed"] = [
                    i % 2 == 0 for i in range(placeholder["length"])
                ]
        else:
            item = MultiModalKwargsItem({})
            if variant in ("rank", "self", "frames"):
                item = decode_mm_kwargs_item(features["kwargs_data"]["image"][0])
                if variant == "rank":
                    item["pixel_values"].data = torch.zeros(1, 1, 1)
                elif variant == "self":
                    item["self"] = item["image_grid_thw"]
                else:
                    metadata = decode_mm_kwargs_item(
                        features["mm_metadata"]["image"][0]
                    )
                    grid = metadata["image_grid_thw"].data.clone()
                    grid[0] = 2
                    metadata["image_grid_thw"].data = grid
                    features["mm_metadata"]["image"][0] = encode_mm_kwargs_item(
                        metadata
                    )
                    pixels = item["pixel_values"]
                    pixels.data = torch.cat([pixels.data, pixels.data])
                    pixels.field = MultiModalFlatField(
                        slices=[slice(0, pixels.data.shape[0])]
                    )
                    placeholder = features["mm_placeholders"]["image"][0]
                    offset, length = placeholder["offset"], placeholder["length"]
                    token_ids = list(token_ids)
                    token_ids[offset : offset + length] *= 2
                    placeholder["length"] *= 2
            features["kwargs_data"]["image"][0] = encode_mm_kwargs_item(item)

        for stream in (False, True):
            rejected = client.post(
                GEN_ENDPOINT,
                json={
                    **control,
                    "token_ids": token_ids,
                    "features": features,
                    "stream": stream,
                },
            )
            assert rejected.status_code == 400, rejected.text
            assert rejected.json()["error"]["param"] == "features"
            recovered = client.post(GEN_ENDPOINT, json=control)
            assert recovered.status_code == 200, recovered.text
            assert recovered.json()["choices"][0]["token_ids"]


def _assert_feature_cache_transport_policy(client, model, cache_mode):
    url = encode_video_url(np.zeros((4, 56, 56, 3), dtype=np.uint8))

    def assert_tokens(response, stream=False):
        assert response.status_code == 200, response.text
        if stream:
            lines = list(response.iter_lines())
            assert "data: [DONE]" in lines
            chunks = [
                json.loads(line[6:])
                for line in lines
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
        else:
            chunks = [response.json()]
        assert chunks and all("error" not in chunk for chunk in chunks), response.text
        assert any(
            choice.get("token_ids") for chunk in chunks for choice in chunk["choices"]
        ), response.text

    rendered = client.post(
        RENDER_ENDPOINT,
        json={
            "model": model,
            "mm_payload": "tensors",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": url}},
                        {"type": "text", "text": "Describe the video."},
                    ],
                }
            ],
        },
    )
    rendered.raise_for_status()
    full = rendered.json()
    full["sampling_params"] = {"max_tokens": 1, "temperature": 0}
    warm_request = {
        "token_ids": _collapse_placeholders(
            full["token_ids"], full["features"]["mm_placeholders"]
        ),
        "content_parts": [{"type": "video_url", "url": url}],
        "sampling_params": full["sampling_params"],
        "return_token_ids": True,
    }
    warm = client.post(GEN_ENDPOINT, json=warm_request)
    assert_tokens(warm)
    result = warm.json()
    cached = {
        "token_ids": result["prompt_token_ids"],
        "features": {
            "mm_hashes": result["mm_hashes"],
            "mm_placeholders": result["mm_placeholders"],
        },
        "sampling_params": full["sampling_params"],
    }
    for stream in (False, True):
        response = client.post(GEN_ENDPOINT, json={**cached, "stream": stream})
        if cache_mode == "lru":
            assert_tokens(response, stream)
        else:
            assert response.status_code == 400, response.text
            error = response.json()["error"]
            assert error["param"] == "features"
            assert "replicated LRU" in error["message"]
        assert_tokens(client.post(GEN_ENDPOINT, json=warm_request))
        assert_tokens(client.post(GEN_ENDPOINT, json=full))

    if cache_mode == "lru":
        sender = processor_cache_from_config(
            create_test_vllm_config(
                AutoConfig.from_pretrained(model),
                model_config_kwargs={
                    "dtype": "float32",
                    "max_model_len": 2048,
                    "mm_processor_cache_gb": 0.01,
                    "mm_processor_cache_type": "shm",
                },
            )
        )
        assert isinstance(sender, ShmObjectStoreSenderCache)
        try:
            fresh_hash = uuid.uuid4().hex
            item = decode_mm_kwargs_item(full["features"]["kwargs_data"]["video"][0])
            handle, _ = sender.get_and_update_item((item, []), fresh_hash)
            assert handle is not None and "address" in handle
            sender.validate_input_item(handle, fresh_hash)
            forwarded = copy.deepcopy(full)
            forwarded["features"]["mm_hashes"]["video"][0] = fresh_hash
            forwarded["features"]["kwargs_data"]["video"][0] = encode_mm_kwargs_item(
                handle
            )
            for stream in (False, True):
                rejected = client.post(
                    GEN_ENDPOINT, json={**forwarded, "stream": stream}
                )
                assert rejected.status_code == 400, rejected.text
                error = rejected.json()["error"]
                assert error["param"] == "features"
                assert "SHM handles are not accepted" in error["message"]
                assert_tokens(client.post(GEN_ENDPOINT, json=full))
        finally:
            sender.close()


@pytest.mark.skip_rust_frontend(
    "does not implement Python feature-cache transport policy"
)
def test_generate_rejects_features_without_cache():
    model = TestQwenFeatureValidation.model
    args = [
        "--enable-scale-out",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "2048",
        "--mm-processor-cache-gb",
        "0",
    ]
    with (
        RemoteOpenAIServer(model, args) as server,
        httpx.Client(
            base_url=server.url_root,
            headers={"Authorization": f"Bearer {server.DUMMY_API_KEY}"},
            timeout=120,
        ) as client,
    ):
        _assert_feature_cache_transport_policy(client, model, "none")


@pytest.mark.skip_rust_frontend(
    "does not implement Python preprocessed video pruning gate"
)
def test_generate_rejects_pruned_video_features():
    model = TestQwenFeatureValidation.model
    args = [
        "--enable-scale-out",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--max-model-len",
        "2048",
        "--video-pruning-rate",
        "0.5",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1}',
    ]
    video_url = encode_video_url(np.zeros((4, 56, 56, 3), dtype=np.uint8))
    image_url = encode_image_url(Image.new("RGB", (56, 56), color="blue"))
    with (
        RemoteOpenAIServer(model, args) as server,
        httpx.Client(
            base_url=server.url_root,
            headers={"Authorization": f"Bearer {server.DUMMY_API_KEY}"},
            timeout=120,
        ) as client,
    ):
        rendered = client.post(
            RENDER_ENDPOINT,
            json={
                "model": model,
                "mm_payload": "tensors",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": video_url}},
                            {"type": "image_url", "image_url": {"url": image_url}},
                            {"type": "text", "text": "Describe both."},
                        ],
                    }
                ],
            },
        )
        rendered.raise_for_status()
        payload = rendered.json()
        assert set(payload["features"]["mm_hashes"]) == {"image", "video"}
        payload["sampling_params"] = {"max_tokens": 1, "temperature": 0}
        for stream in (False, True):
            rejected = client.post(GEN_ENDPOINT, json={**payload, "stream": stream})
            assert rejected.status_code == 400, rejected.text
            error = rejected.json()["error"]
            assert error["param"] == "features"
            assert "video pruning" in error["message"]
            control = client.post(
                GEN_ENDPOINT,
                json={
                    "token_ids": [1, 2, 3],
                    "sampling_params": {
                        "max_tokens": 1,
                        "temperature": 0,
                        "ignore_eos": True,
                    },
                },
            )
            assert control.status_code == 200, control.text
            assert control.json()["choices"][0]["token_ids"]
            assert client.get("/health").status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("modality", ["image", "video", "audio"])
@pytest.mark.parametrize("source", ["kwargs_data", "mm_metadata"])
async def test_generate_rejects_reserved_multimodal_key(client, modality, source):
    item = MultiModalKwargsItem(
        {"self": MultiModalFieldElem(torch.zeros(1), MultiModalBatchedField())}
    )
    valid = {
        "token_ids": [1],
        "sampling_params": {"max_tokens": 1, "temperature": 0},
    }
    features = {
        "mm_hashes": {modality: [f"reserved-{modality}-{source}"]},
        "mm_placeholders": {modality: [{"offset": 0, "length": 1}]},
        source: {modality: [encode_mm_kwargs_item(item)]},
    }
    if source == "mm_metadata":
        features["kwargs_data"] = {
            modality: [encode_mm_kwargs_item(MultiModalKwargsItem({}))]
        }
    for stream in (False, True):
        rejected = await client.post(
            GEN_ENDPOINT, json={**valid, "features": features, "stream": stream}
        )
        assert rejected.status_code == 400, rejected.text
        error = rejected.json()["error"]
        assert error["param"] == "features"
        assert "self" in error["message"]
    response = await client.post(GEN_ENDPOINT, json=valid)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["token_ids"]


@pytest.mark.skip_rust_frontend("does not implement Generate raw media options")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mm_processor_kwargs", {"do_resize": True}),
        ("media_io_kwargs", {"video": {"num_frames": 2}}),
    ],
)
async def test_generate_rejects_untrusted_raw_media_options(client, field, value):
    response = await client.post(
        GEN_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "token_ids": [151655],
            "content_parts": [{"type": "image_url", "url": "not-a-media-url"}],
            "sampling_params": {"max_tokens": 1},
            field: value,
        },
    )
    assert response.status_code == 400
    assert "--trust-request-mm-kwargs" in response.json()["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("default", "KV consumer"),
        pytest.param(
            "prompt-logprobs",
            "requires reading transferred KV",
            marks=pytest.mark.skip_rust_frontend(
                "does not validate prompt logprobs with metadata-only KV handoff"
            ),
        ),
        pytest.param(
            "terminal-embedding",
            "cannot end on a media embedding token",
            marks=pytest.mark.skip_rust_frontend(
                "does not validate terminal embeddings with metadata-only KV handoff"
            ),
        ),
        pytest.param(
            "partial-kv",
            "outside transferred KV coverage",
            marks=pytest.mark.skip_rust_frontend(
                "does not validate metadata-only KV coverage"
            ),
        ),
    ],
)
async def test_metadata_only_remote_prefill_validation(client, test_image, case, error):
    render_resp = await client.post(
        RENDER_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "mm_payload": "metadata",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": encode_image_url(test_image, format="PNG")
                            },
                        }
                    ],
                }
            ],
        },
    )
    render_resp.raise_for_status()
    payload = render_resp.json()
    kv_params: dict[str, bool | int] = {"do_remote_prefill": True}
    if case == "prompt-logprobs":
        payload["sampling_params"]["prompt_logprobs"] = 1
    elif case == "terminal-embedding":
        (image,) = payload["features"]["mm_placeholders"]["image"]
        payload["token_ids"] = payload["token_ids"][: image["offset"] + image["length"]]
    elif case == "partial-kv":
        (image,) = payload["features"]["mm_placeholders"]["image"]
        kv_params["remote_num_tokens"] = image["offset"] + image["length"] - 1
    response = await client.post(
        GEN_ENDPOINT,
        json={
            **payload,
            "kv_transfer_params": kv_params,
        },
    )
    assert response.status_code == 400
    assert error in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_render_to_generate_roundtrip(client, test_image):
    """End-to-end: render a multimodal chat -> feed into generate -> decode.

    All preprocessing and detokenization happens in the server subprocess;
    the pytest parent never imports transformers or touches torch tensors.
    """
    data_url = encode_image_url(test_image, format="PNG")

    render_payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {
                        "type": "text",
                        "text": "What color is this image? Answer in one word.",
                    },
                ],
            }
        ],
    }

    render_resp = await client.post(RENDER_ENDPOINT, json=render_payload)
    render_resp.raise_for_status()
    render_data = render_resp.json()

    # Validate render output structure: keys exist and values are non-empty
    # and well-typed.
    assert "token_ids" in render_data
    assert isinstance(render_data["token_ids"], list)
    assert len(render_data["token_ids"]) > 0
    assert all(isinstance(t, int) for t in render_data["token_ids"])

    assert "features" in render_data
    features = render_data["features"]
    assert features is not None
    assert isinstance(features, dict)

    assert "mm_hashes" in features
    assert "image" in features["mm_hashes"]
    image_hashes = features["mm_hashes"]["image"]
    assert isinstance(image_hashes, list)
    assert len(image_hashes) > 0
    assert all(isinstance(h, str) and h for h in image_hashes)

    assert "mm_placeholders" in features
    assert "image" in features["mm_placeholders"]
    image_placeholders = features["mm_placeholders"]["image"]
    assert isinstance(image_placeholders, list)
    assert len(image_placeholders) > 0
    for p in image_placeholders:
        assert isinstance(p.get("offset"), int)
        assert isinstance(p.get("length"), int)
        assert p["length"] > 0

    assert "kwargs_data" in features
    assert "image" in features["kwargs_data"]
    assert len(features["kwargs_data"]["image"]) > 0

    # Build generate request from render output
    generate_payload = render_data
    generate_payload["sampling_params"] = {
        "max_tokens": 10,
        "temperature": 0.0,
    }

    gen_resp = await client.post(GEN_ENDPOINT, json=generate_payload)
    gen_resp.raise_for_status()
    gen_data = gen_resp.json()

    assert "choices" in gen_data
    assert isinstance(gen_data["choices"], list)
    assert len(gen_data["choices"]) >= 1
    choice = gen_data["choices"][0]
    assert "token_ids" in choice
    assert isinstance(choice["token_ids"], list)
    assert len(choice["token_ids"]) > 0
    assert all(isinstance(t, int) for t in choice["token_ids"])

    detok_resp = await client.post(
        DETOKENIZE_ENDPOINT,
        json={"model": MODEL_NAME, "tokens": choice["token_ids"]},
    )
    detok_resp.raise_for_status()
    detok_data = detok_resp.json()
    assert "prompt" in detok_data
    text = detok_data["prompt"]
    assert isinstance(text, str)
    assert len(text) > 0
    assert "red" in text.lower(), (
        f"Expected model to identify the red image, got: {text!r}"
    )


def _collapse_placeholders(
    token_ids: list[int], mm_placeholders: dict[str, list[dict[str, int]]]
) -> list[int]:
    """Undo placeholder expansion: each expanded range becomes one token.

    `/generate` with `content_parts` expects unexpanded placeholders and
    expands them itself, so the roundtrip must start from a collapsed prompt.
    """
    ranges = sorted(
        (r["offset"], r["length"]) for rs in mm_placeholders.values() for r in rs
    )
    collapsed: list[int] = []
    pos = 0
    for offset, length in ranges:
        collapsed.extend(token_ids[pos:offset])
        collapsed.append(token_ids[offset])
        pos = offset + length
    collapsed.extend(token_ids[pos:])
    return collapsed


async def _render_image_prompt(client, *data_urls: str) -> dict:
    render_resp = await client.post(
        RENDER_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *(
                            {"type": "image_url", "image_url": {"url": u}}
                            for u in data_urls
                        ),
                        {"type": "text", "text": "What color is this?"},
                    ],
                }
            ],
        },
    )
    render_resp.raise_for_status()
    return render_resp.json()


@pytest.mark.asyncio
async def test_generate_rejects_empty_mm_hash(client, test_image):
    valid = await _render_image_prompt(client, encode_image_url(test_image))
    valid["sampling_params"] = {"max_tokens": 1, "temperature": 0}
    features = {**valid["features"], "mm_hashes": {"image": [""]}}
    for stream in (False, True):
        rejected = await client.post(
            GEN_ENDPOINT, json={**valid, "features": features, "stream": stream}
        )
        assert rejected.status_code == 400, rejected.text

    response = await client.post(GEN_ENDPOINT, json=valid)
    response.raise_for_status()
    assert response.json()["choices"][0]["token_ids"]


@pytest.mark.asyncio
async def test_content_parts_generates_tokens(client, test_image):
    """Unexpanded prompt + content_parts must expand exactly like /render."""
    data_url = encode_image_url(test_image, format="PNG")
    render_data = await _render_image_prompt(client, data_url)
    expanded = render_data["token_ids"]
    mm_placeholders = render_data["features"]["mm_placeholders"]
    unexpanded = _collapse_placeholders(expanded, mm_placeholders)
    assert len(unexpanded) < len(expanded)

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": unexpanded,
            "content_parts": [{"type": "image_url", "url": data_url}],
            "sampling_params": {"max_tokens": 10, "temperature": 0.0},
            "return_token_ids": True,
        },
    )
    gen_resp.raise_for_status()
    gen_data = gen_resp.json()

    assert "choices" in gen_data
    choice = gen_data["choices"][0]
    assert "token_ids" in choice
    assert len(choice["token_ids"]) > 0
    assert gen_data["prompt_token_ids"] == expanded
    assert gen_data["mm_placeholders"] == mm_placeholders
    assert gen_data["mm_hashes"] == render_data["features"]["mm_hashes"]
    assert "features" not in gen_data


@pytest.mark.skip_rust_frontend("does not implement return_prompt_features")
@pytest.mark.asyncio
async def test_content_parts_returns_forwardable_features(client, test_image):
    """Return the rendered layout and metadata, without encoder inputs."""
    urls = [
        encode_image_url(test_image, format="PNG"),
        encode_image_url(Image.new("RGB", (224, 336)), format="PNG"),
    ]
    rendered = await _render_image_prompt(client, *urls)
    features = rendered["features"]
    response = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": _collapse_placeholders(
                rendered["token_ids"], features["mm_placeholders"]
            ),
            "content_parts": [{"type": "image_url", "url": url} for url in urls],
            "sampling_params": {"max_tokens": 1, "temperature": 0.0},
            "return_prompt_features": True,
        },
    )
    response.raise_for_status()
    result = response.json()
    assert result["prompt_token_ids"] == rendered["token_ids"]
    assert result["features"] == {**features, "kwargs_data": None}


@pytest.mark.skip_rust_frontend("does not implement encode_media_fragment")
@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [151656, 42], ids=["video-marker", "unknown-marker"])
async def test_generate_fragment_uses_normal_prompt_expansion(
    client, test_image, marker
):
    frames = np.stack([np.asarray(test_image)] * 2)
    payload = {
        "token_ids": [marker],
        "content_parts": [{"type": "video_url", "url": encode_video_url(frames)}],
        "sampling_params": {"max_tokens": 1, "temperature": 0.0},
        "return_prompt_features": True,
    }
    fragment = await client.post(
        GEN_ENDPOINT, json={**payload, "encode_media_fragment": "video"}
    )
    if marker == 42:
        assert fragment.status_code == 501
        assert fragment.json()["error"]["type"] == "MediaFragmentUnsupported"
        return

    fragment.raise_for_status()
    full = await client.post(GEN_ENDPOINT, json=payload)
    full.raise_for_status()
    result = fragment.json()
    assert result["media_fragment"] is True
    assert result["prompt_token_ids"] == full.json()["prompt_token_ids"]
    assert result["features"] == full.json()["features"]
    assert len(result["features"]["mm_placeholders"]["video"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cached",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skip_rust_frontend(
                "has no multimodal processor cache, so it rejects cache-only features"
            ),
        ),
    ],
)
async def test_features_with_content_parts(client, test_image, cached):
    """Earlier items as features plus a new raw item must match /render.

    With `cached`, features carry only the `mm_hashes` and `mm_placeholders`
    returned by turn 1 (as in the docs), so the earlier item resolves from the
    cache that request filled.
    """
    old_url = encode_image_url(test_image, format="PNG")
    new_url = encode_image_url(Image.new("RGB", (224, 224)), format="PNG")
    render_data = await _render_image_prompt(client, old_url, new_url)
    expanded = render_data["token_ids"]
    features = render_data["features"]
    old, new = features["mm_placeholders"]["image"]

    if cached:
        turn1 = await client.post(
            GEN_ENDPOINT,
            json={
                "token_ids": _collapse_placeholders(
                    expanded[: new["offset"]], {"image": [old]}
                ),
                "content_parts": [{"type": "image_url", "url": old_url}],
                "sampling_params": {"max_tokens": 1},
                "return_token_ids": True,
            },
        )
        turn1.raise_for_status()
        old_features = {
            "mm_hashes": turn1.json()["mm_hashes"],
            "mm_placeholders": turn1.json()["mm_placeholders"],
        }
    else:
        old_features = {k: {"image": v["image"][:1]} for k, v in features.items() if v}

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": _collapse_placeholders(expanded, {"image": [new]}),
            "features": old_features,
            "content_parts": [{"type": "image_url", "url": new_url}],
            "sampling_params": {"max_tokens": 1},
            "return_token_ids": True,
        },
    )
    gen_resp.raise_for_status()
    assert gen_resp.json()["prompt_token_ids"] == expanded
    assert gen_resp.json()["mm_placeholders"] == features["mm_placeholders"]
    assert gen_resp.json()["mm_hashes"] == features["mm_hashes"]


@pytest.mark.asyncio
async def test_content_parts_before_features_is_rejected(client, test_image):
    """A content_parts placeholder before the last features range is a 400."""
    data_url = encode_image_url(test_image, format="PNG")
    render_data = await _render_image_prompt(client, data_url, data_url)
    features = render_data["features"]

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": render_data["token_ids"],
            "features": {
                k: {"image": v["image"][1:]} for k, v in features.items() if v
            },
            "content_parts": [{"type": "image_url", "url": data_url}],
            "sampling_params": {"max_tokens": 1},
        },
    )
    assert gen_resp.status_code == 400
    # The frontends word the error differently; both say the placeholder
    # could not be matched and name where the last features range ends.
    assert (
        "Failed to apply prompt replacement" in gen_resp.text
        or "was not found in tokenized prompt" in gen_resp.text
    )
    end = max(
        r["offset"] + r["length"]
        for rs in features["mm_placeholders"].values()
        for r in rs[1:]
    )
    assert f"offset {end}" in gen_resp.text


@pytest.mark.asyncio
async def test_content_parts_placeholder_spelled_as_text_is_rejected(
    client, test_image
):
    """A placeholder spelled with regular tokens is a 400, not re-encoded
    into real special tokens by the text fallback.
    """
    data_url = encode_image_url(test_image, format="PNG")
    render_data = await _render_image_prompt(client, data_url)
    (placeholder,) = render_data["features"]["mm_placeholders"]["image"]
    unexpanded = _collapse_placeholders(
        render_data["token_ids"], {"image": [placeholder]}
    )
    start = placeholder["offset"] - 1
    vision_ids = unexpanded[start : start + 3]
    detok = await client.post(
        DETOKENIZE_ENDPOINT, json={"model": MODEL_NAME, "tokens": vision_ids}
    )
    assert detok.json()["prompt"] == "<|vision_start|><|image_pad|><|vision_end|>"

    tokenized = await asyncio.gather(
        *(
            client.post(
                "/tokenize",
                json={"model": MODEL_NAME, "prompt": c, "add_special_tokens": False},
            )
            for c in detok.json()["prompt"]
        )
    )
    spelled_ids = [t for resp in tokenized for t in resp.json()["tokens"]]

    async def generate(token_ids: list[int]) -> httpx.Response:
        return await client.post(
            GEN_ENDPOINT,
            json={
                "token_ids": token_ids,
                "content_parts": [{"type": "image_url", "url": data_url}],
                "sampling_params": {"max_tokens": 1},
            },
        )

    assert (await generate(unexpanded)).status_code == 200
    gen_resp = await generate(
        [*unexpanded[:start], *spelled_ids, *unexpanded[start + 3 :]]
    )
    assert gen_resp.status_code == 400
    assert (
        "Failed to apply prompt replacement" in gen_resp.text
        or "was not found in tokenized prompt" in gen_resp.text
    )


@pytest.mark.asyncio
async def test_content_parts_streaming(client, test_image):
    """content_parts should work with streaming."""
    import json as json_mod

    data_url = encode_image_url(test_image, format="PNG")
    render_data = await _render_image_prompt(client, data_url)
    expanded = render_data["token_ids"]
    mm_placeholders = render_data["features"]["mm_placeholders"]
    unexpanded = _collapse_placeholders(expanded, mm_placeholders)

    async with client.stream(
        "POST",
        GEN_ENDPOINT,
        json={
            "token_ids": unexpanded,
            "content_parts": [{"type": "image_url", "url": data_url}],
            "sampling_params": {"max_tokens": 8, "temperature": 0.0},
            "stream": True,
            "return_token_ids": True,
        },
    ) as resp:
        resp.raise_for_status()
        chunks = []
        async for line in resp.aiter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json_mod.loads(line[6:]))

    assert len(chunks) > 0
    prompt_metadata_chunks = [
        chunk for chunk in chunks if chunk.get("prompt_token_ids") is not None
    ]
    assert len(prompt_metadata_chunks) == 1
    assert prompt_metadata_chunks[0]["prompt_token_ids"] == expanded
    assert prompt_metadata_chunks[0]["mm_placeholders"] == mm_placeholders
    first = prompt_metadata_chunks[0]
    assert first["mm_hashes"] == render_data["features"]["mm_hashes"]
    assert all("mm_hashes" not in c for c in chunks if c is not first)


def _upload_processed_image(
    s3_store, render_data: dict, key_dir: str = "", **extra_tensors
) -> dict:
    """Store the rendered item's tensors with their batch dimension.

    Returns its `kwargs_refs` entry.
    """
    _, objects = s3_store
    item = decode_mm_kwargs_item(render_data["features"]["kwargs_data"]["image"][0])
    tensors = {}
    for name, elem in item.items():
        data = elem.data
        if isinstance(elem.field, MultiModalBatchedField):
            assert isinstance(data, torch.Tensor)
            data = data.unsqueeze(0)
        tensors[name] = data
    # A `None` value drops that tensor.
    tensors = {k: v for k, v in {**tensors, **extra_tensors}.items() if v is not None}
    payload = save_safetensors(tensors)
    key = f"{S3_PREFIX}/{key_dir}{uuid.uuid4().hex}/image-0"
    objects[f"{S3_BUCKET}/{key}"] = payload
    return {
        "uri": f"s3://{S3_BUCKET}/{key}",
        "format": "safetensors-v1",
        "nbytes": len(payload),
        "digest": hashlib.sha256(payload).hexdigest(),
    }


@pytest.mark.skip_rust_frontend(
    "does not implement --mm-tensor-refs-config (S3 kwargs_refs)"
)
@pytest.mark.asyncio
async def test_kwargs_refs_generate_like_inline_kwargs_data(
    client, s3_store, test_image
):
    """S3 tensors with layout metadata must generate the same tokens as inline ones.

    The referenced item gets a new `mm_hash` so the encoder runs on the
    loaded tensors instead of reusing the inline request's output. The
    requests run one at a time, so greedy outputs are comparable.
    """
    render_data = await _render_image_prompt(
        client, encode_image_url(test_image, format="PNG")
    )
    features = render_data["features"]
    assert features["mm_metadata"]["image"][0] is not None
    reference = _upload_processed_image(s3_store, render_data)

    outputs = []
    for request_features in (
        features,
        {
            "mm_hashes": {"image": [f"ref-{uuid.uuid4().hex}"]},
            "mm_placeholders": features["mm_placeholders"],
            "kwargs_refs": {"image": [reference]},
            "mm_metadata": features["mm_metadata"],
        },
    ):
        gen_resp = await client.post(
            GEN_ENDPOINT,
            json={
                "token_ids": render_data["token_ids"],
                "features": request_features,
                "sampling_params": {"max_tokens": 10, "temperature": 0.0},
            },
        )
        gen_resp.raise_for_status()
        outputs.append(gen_resp.json()["choices"][0]["token_ids"])

    assert outputs[0]
    assert outputs[1] == outputs[0]


@pytest.mark.skip_rust_frontend(
    "does not implement --mm-tensor-refs-config (S3 kwargs_refs)"
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "status", "error"),
    [
        ("uri", 400, "configured prefix"),
        ("request_size", 400, "in one request declare"),
        ("missing", 422, "Could not load multimodal tensor object"),
        ("conflicting_metadata", 400, "doesn't match its kwargs_refs object"),
        ("extra_tensor", 422, "not compatible with the served model"),
        ("zero_dim", 422, "not compatible with the served model"),
        ("short_rows", 422, "not compatible with the served model"),
        ("extra_rows", 422, "not compatible with the served model"),
        ("negative_grid", 422, "not compatible with the served model"),
        ("grid_only", 422, "not compatible with the served model"),
    ],
)
async def test_invalid_kwargs_refs_are_rejected(
    client, s3_store, test_image, change, status, error
):
    """Bad references fail with a client error and leave the server healthy."""
    render_data = await _render_image_prompt(
        client, encode_image_url(test_image, format="PNG")
    )
    item = decode_mm_kwargs_item(render_data["features"]["kwargs_data"]["image"][0])
    pixel_values = item["pixel_values"].data
    grid = item["image_grid_thw"].data
    assert isinstance(grid, torch.Tensor)
    grid = grid.unsqueeze(0)
    extra = {
        "extra_tensor": {"attention_mask": torch.ones(1, 4)},
        "zero_dim": {
            "pixel_values": torch.tensor(1, dtype=torch.uint8),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
        # Fewer or more patches than image_grid_thw describes.
        "short_rows": {"pixel_values": pixel_values[:-4]},
        "extra_rows": {"pixel_values": torch.cat([pixel_values, pixel_values[:4]])},
        # A negative size would slice from the end and still yield enough rows.
        "negative_grid": {
            "pixel_values": torch.cat([pixel_values, pixel_values]),
            "image_grid_thw": grid * torch.tensor([1, -1, 1]),
        },
        # Only the grid, nothing for the vision encoder.
        "grid_only": {"pixel_values": None},
    }.get(change, {})
    reference = _upload_processed_image(s3_store, render_data, **extra)
    if change == "uri":
        reference["uri"] = reference["uri"].replace(S3_PREFIX, "other", 1)
    elif change == "request_size":
        reference["nbytes"] = 1024**2 + 1
    elif change == "missing":
        s3_store[1].clear()

    features = render_data["features"]
    request_features = {
        "mm_hashes": features["mm_hashes"],
        "mm_placeholders": features["mm_placeholders"],
        "kwargs_refs": {"image": [reference]},
    }
    if change == "conflicting_metadata":
        # A stale grid in mm_metadata would undo the row-count check.
        grid_elem = item["image_grid_thw"]
        stale = replace(grid_elem, data=grid_elem.data * torch.tensor([1, 2, 1]))
        request_features["mm_metadata"] = {
            "image": [
                encode_mm_kwargs_item(MultiModalKwargsItem({"image_grid_thw": stale}))
            ]
        }
    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": render_data["token_ids"],
            "features": request_features,
            "sampling_params": {"max_tokens": 1},
        },
    )

    assert gen_resp.status_code == status
    assert error in gen_resp.text
    assert (await client.get("/health")).status_code == 200


@pytest.mark.skip_rust_frontend(
    "does not implement --mm-tensor-refs-config (S3 kwargs_refs)"
)
@pytest.mark.asyncio
async def test_kwargs_refs_are_read_concurrently(client, s3_store, test_image):
    """Two requests must be able to read their references at the same time.

    Each GET blocks until the other one arrives, so serialized reads time out.
    """
    render_data = await _render_image_prompt(
        client, encode_image_url(test_image, format="PNG")
    )
    features = render_data["features"]

    async def generate():
        reference = _upload_processed_image(s3_store, render_data, "concurrent/")
        return await client.post(
            GEN_ENDPOINT,
            json={
                "token_ids": render_data["token_ids"],
                "features": {
                    "mm_hashes": {"image": [f"ref-{uuid.uuid4().hex}"]},
                    "mm_placeholders": features["mm_placeholders"],
                    "kwargs_refs": {"image": [reference]},
                },
                "sampling_params": {"max_tokens": 1},
            },
        )

    for gen_resp in await asyncio.gather(generate(), generate()):
        gen_resp.raise_for_status()


@pytest.mark.skip_rust_frontend(
    "does not implement --mm-tensor-refs-config (S3 kwargs_refs)"
)
@pytest.mark.asyncio
async def test_kwargs_refs_release_their_memory(client, s3_store, test_image):
    """Each request returns its reservation, streamed or not.

    The server's budget fits about three of these items, so a request that
    kept its reservation would make a later one wait forever.
    """
    render_data = await _render_image_prompt(
        client, encode_image_url(test_image, format="PNG")
    )
    features = render_data["features"]
    async with asyncio.timeout(120):
        for stream in [False, True] * 4:
            body = {
                "token_ids": render_data["token_ids"],
                "features": {
                    "mm_hashes": {"image": [f"ref-{uuid.uuid4().hex}"]},
                    "mm_placeholders": features["mm_placeholders"],
                    "kwargs_refs": {
                        "image": [_upload_processed_image(s3_store, render_data)]
                    },
                },
                "sampling_params": {"max_tokens": 2},
                "stream": stream,
            }
            async with client.stream("POST", GEN_ENDPOINT, json=body) as resp:
                assert resp.status_code == 200
                text = "".join([chunk async for chunk in resp.aiter_text()])
            assert "token_ids" in text


@pytest.mark.skip_rust_frontend(
    "does not implement --mm-tensor-refs-config (S3 kwargs_refs)"
)
@pytest.mark.asyncio
async def test_bad_reference_is_rejected_before_any_download(
    client, s3_store, test_image
):
    """A disallowed reference fails the request before the valid one is read."""
    data_url = encode_image_url(test_image, format="PNG")
    render_data = await _render_image_prompt(client, data_url, data_url)
    valid = _upload_processed_image(s3_store, render_data)
    outside = {**valid, "uri": valid["uri"].replace(S3_PREFIX, "other", 1)}
    features = render_data["features"]

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "token_ids": render_data["token_ids"],
            "features": {
                "mm_hashes": features["mm_hashes"],
                "mm_placeholders": features["mm_placeholders"],
                "kwargs_refs": {"image": [valid, outside]},
            },
            "sampling_params": {"max_tokens": 1},
        },
    )

    assert gen_resp.status_code == 400
    assert "configured prefix" in gen_resp.text
    assert valid["uri"].removeprefix("s3://") not in GET_PATHS
