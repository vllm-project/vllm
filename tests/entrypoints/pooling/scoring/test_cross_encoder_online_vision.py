# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import requests
from PIL import Image, ImageDraw

from tests.utils import VLLM_PATH, RemoteOpenAIServer
from vllm.entrypoints.pooling.scoring.protocol import RerankResponse, ScoreResponse
from vllm.multimodal.utils import encode_image_url, fetch_image
from vllm.platforms import current_platform

# =============================================================================
# Constants
# =============================================================================

MODEL_NAME = "Qwen/Qwen3-VL-Reranker-2B"
HF_OVERRIDES = {
    "architectures": ["Qwen3VLForSequenceClassification"],
    "classifier_from_token": ["no", "yes"],
    "is_original_qwen3_reranker": True,
}

ROCM_ATTN_BACKENDS = [
    "ROCM_ATTN",
    "ROCM_AITER_FA",
    "TRITON_ATTN",
    "FLEX_ATTENTION",
]
ATTN_BACKENDS = ROCM_ATTN_BACKENDS if current_platform.is_rocm() else ["auto"]

# Absolute floor only matters for the low ~0.10 text-vs-text score, where a
# few thousandths of drift would otherwise exceed the relative bound.
REL_TOL = 0.05
ABS_TOL = 0.007

# ROCm: disable prefix caching and cap batch size to tame test flakiness.
ROCM_EXTRA_ARGS = (
    ["--no-enable-prefix-caching", "--max-num-seqs", "1"]
    if current_platform.is_rocm()
    else []
)

if current_platform.is_rocm():
    TEXT_VS_TEXT = 0.105243
    TEXT_VS_IMAGE = 0.742472
    TEXT_VS_TEXT_PLUS_IMAGE = 0.544568
else:
    TEXT_VS_TEXT = 0.10040374100208282
    TEXT_VS_IMAGE = 0.7423753142356873
    TEXT_VS_TEXT_PLUS_IMAGE = 0.5298863053321838

QUERY = "A cat standing in the snow."
DOCUMENT = "This product was excellent and exceeded my expectations."
IMAGE_URL = (
    "https://vllm-public-assets.s3.us-west-2.amazonaws.com/"
    "multimodal_asset/cat_snow.jpg"
)
INSTRUCTION = (
    "Given a multimodal retrieval query, retrieve candidates that "
    "visually or textually match the requested scene, object, or action."
)

# Name of the image-loader kwarg that forces a solid canvas behind alpha.
# Kept as a constant so the test can be retargeted if the media-IO schema
# renames the key (e.g. "background" or "bg_color").
BACKGROUND_COLOR_KWARG = "background_color"


# =============================================================================
# Chat-template prefixes
# =============================================================================

# Match the legacy string parser: image placeholders first, then text.
_RENDER_CONTENT = """
{%- macro render_content(parts) -%}
  {%- for part in parts if part.type == 'image' -%}
    {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
  {%- endfor -%}
  {{- parts | selectattr('type', 'eq', 'text') | map(attribute='text') | join('\\n') -}}
{%- endmacro -%}
"""

_STRUCTURED_CONTENT = (
    _RENDER_CONTENT
    + """
{%- set ns = namespace(messages=[]) -%}
{%- for message in messages -%}
  {%- set ns.messages = ns.messages + [
    dict(role=message.role, content=render_content(message.content))
  ] -%}
{%- endfor -%}
{%- set messages = ns.messages -%}
"""
)

# Exercises explicit `openai` content format with a template that the
# detector would otherwise classify as a string template.
_EXPLICIT_STRUCTURED_CONTENT = (
    _RENDER_CONTENT
    + """
{%- set query_content = messages | selectattr('role', 'eq', 'query')
    | map(attribute='content') | first -%}
{%- set document_content = messages | selectattr('role', 'eq', 'document')
    | map(attribute='content') | first -%}
{%- set messages = [
    dict(role='query', content=render_content(query_content)),
    dict(role='document', content=render_content(document_content))
] -%}
"""
)


# =============================================================================
# Shared helpers
# =============================================================================


def _make_text_document(text: str) -> dict:
    return {"type": "text", "text": text}


def _make_image_url_document(url: str) -> dict:
    return {"type": "image_url", "image_url": {"url": url}}


def _make_content_document(*parts: dict) -> dict:
    return {"content": list(parts)}


def _make_transparent_png_data_url(size: int = 64) -> str:
    """Transparent canvas with an opaque red disc in the middle."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse(
        [size // 4, size // 4, 3 * size // 4, 3 * size // 4],
        fill=(255, 0, 0, 255),
    )
    return encode_image_url(img)


def _make_precomposited_black_png_data_url(size: int = 64) -> str:
    """The transparent PNG above, flattened onto a black background."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse(
        [size // 4, size // 4, 3 * size // 4, 3 * size // 4],
        fill=(255, 0, 0),
    )
    return encode_image_url(img)


def _call_score(server: RemoteOpenAIServer, **payload) -> ScoreResponse:
    """POST /score and validate the response envelope."""
    payload.setdefault("model", MODEL_NAME)
    response = requests.post(server.url_for("score"), json=payload)
    response.raise_for_status()
    return ScoreResponse.model_validate(response.json())


def _call_rerank(server: RemoteOpenAIServer, **payload) -> RerankResponse:
    """POST /rerank and validate the response envelope."""
    payload.setdefault("model", MODEL_NAME)
    response = requests.post(server.url_for("rerank"), json=payload)
    response.raise_for_status()
    return RerankResponse.model_validate(response.json())


def _sorted_rerank_scores(rerank: RerankResponse) -> list[float]:
    """Relevance scores ordered by the document index the API reports."""
    return [r.relevance_score for r in sorted(rerank.results, key=lambda x: x.index)]


def _assert_close(actual: float, expected: float, backend: str, label: str) -> None:
    diff = abs(actual - expected)
    rel_diff = diff / abs(expected) if expected != 0 else diff
    print(
        f"[{backend}] {label}: actual={actual:.6f} expected={expected:.6f} "
        f"diff={diff:.6f} rel_diff={rel_diff:.4f} "
        f"tol={REL_TOL} abs_tol={ABS_TOL}"
    )
    assert actual == pytest.approx(expected, rel=REL_TOL, abs=ABS_TOL), (
        f"[{backend}] {label}: score mismatch — "
        f"actual={actual:.6f}, expected={expected:.6f}, "
        f"rel_diff={rel_diff:.4f}, tol={REL_TOL}, abs_tol={ABS_TOL}"
    )


# =============================================================================
# Server fixtures
# =============================================================================

_SERVER_PARAMS = [
    pytest.param((backend, None, None), id=backend) for backend in ATTN_BACKENDS
]
_STRUCTURED_SERVER_PARAM = pytest.param(
    ("auto", "openai", _EXPLICIT_STRUCTURED_CONTENT), id="structured"
)
_DEFAULT_SERVER_PARAM = pytest.param(
    ("auto", None, _STRUCTURED_CONTENT), id="structured-default"
)


@pytest.fixture(scope="module")
def server(request, tmp_path_factory):
    backend, content_format, template_prefix = request.param

    template = VLLM_PATH / "examples/pooling/score/template/qwen3_vl_reranker.jinja"
    if template_prefix is not None:
        source_template = template.read_text()
        template = tmp_path_factory.mktemp("scoring") / "score.jinja"
        template.write_text(template_prefix + source_template)

    print(f"\n=== Starting server with attention backend: {backend} ===")
    args = [
        "--enforce-eager",
        "--max-model-len",
        "8192",
        "--chat-template",
        str(template),
        "--trust-request-mm-kwargs",
        *ROCM_EXTRA_ARGS,
    ]
    if content_format is not None:
        args += ["--chat-template-content-format", content_format]

    env: dict[str, str] = {}
    if backend != "auto":
        args += ["--attention-config", json.dumps({"backend": backend})]
        if backend != "ROCM_AITER_FA":
            env["VLLM_ROCM_USE_AITER"] = "0"

    with RemoteOpenAIServer(
        MODEL_NAME, args, override_hf_configs=HF_OVERRIDES, env_dict=env
    ) as remote_server:
        print(f"=== Server ready with backend: {backend} ===")
        yield remote_server, backend


# =============================================================================
# TestScoreApiTextOnly
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiTextOnly:
    """Contract: str-vs-str and text-content envelopes are equivalent."""

    async def test_str_pair_returns_canonical_score(self, server):
        remote_server, backend = server
        score = _call_score(remote_server, queries=QUERY, documents=DOCUMENT)

        assert score.id is not None
        assert score.data is not None and len(score.data) == 1
        assert score.usage.prompt_tokens == 81
        _assert_close(score.data[0].score, TEXT_VS_TEXT, backend, "text_vs_text")

    async def test_text_content_envelope_matches_plain_str(self, server):
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(_make_text_document(DOCUMENT)),
        )

        assert score.data is not None and len(score.data) == 1
        assert score.usage.prompt_tokens == 81
        _assert_close(score.data[0].score, TEXT_VS_TEXT, backend, "text_vs_text")


# =============================================================================
# TestScoreApiImage
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiImage:
    """Contract: images reach the model identically regardless of encoding."""

    async def test_image_url_returns_canonical_score(self, server):
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(_make_image_url_document(IMAGE_URL)),
        )

        assert score.data is not None and len(score.data) == 1
        assert score.usage.prompt_tokens == 98
        _assert_close(score.data[0].score, TEXT_VS_IMAGE, backend, "text_vs_image")

    async def test_image_base64_matches_image_url(self, server):
        remote_server, backend = server
        url_score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(_make_image_url_document(IMAGE_URL)),
        )
        b64_score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(
                _make_image_url_document(encode_image_url(fetch_image(IMAGE_URL)))
            ),
        )

        assert b64_score.data is not None and len(b64_score.data) == 1
        assert b64_score.usage.prompt_tokens == 98
        _assert_close(
            b64_score.data[0].score,
            url_score.data[0].score,
            backend,
            "image_base64_vs_url",
        )
        _assert_close(
            b64_score.data[0].score,
            TEXT_VS_IMAGE,
            backend,
            "text_vs_image_base64",
        )


# =============================================================================
# TestScoreApiMixedDocument
# =============================================================================


@pytest.mark.parametrize(
    "server", _SERVER_PARAMS + [_DEFAULT_SERVER_PARAM], indirect=True
)
@pytest.mark.asyncio
class TestScoreApiMixedDocument:
    """Contract: a document may carry text + image parts in one envelope."""

    async def test_text_plus_image_envelope_scores_between_pure_modes(self, server):
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(
                _make_text_document(DOCUMENT),
                _make_image_url_document(IMAGE_URL),
            ),
        )

        assert score.data is not None and len(score.data) == 1
        assert score.usage.prompt_tokens == 107
        _assert_close(
            score.data[0].score,
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "text_vs_text_plus_image",
        )
        assert TEXT_VS_TEXT < score.data[0].score < TEXT_VS_IMAGE


# =============================================================================
# TestScoreApiBatch
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiBatch:
    """Contract: `queries` x `documents` are zipped, not cross-multiplied."""

    async def test_str_query_with_document_list_returns_ordered_scores(self, server):
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=QUERY,
            documents=[
                DOCUMENT,
                _make_content_document(_make_text_document(DOCUMENT)),
                _make_content_document(_make_image_url_document(IMAGE_URL)),
                _make_content_document(
                    _make_text_document(DOCUMENT),
                    _make_image_url_document(IMAGE_URL),
                ),
            ],
        )

        assert score.data is not None and len(score.data) == 4
        assert score.usage.prompt_tokens == 367
        _assert_close(
            score.data[0].score, TEXT_VS_TEXT, backend, "list[0]_text_vs_text"
        )
        _assert_close(
            score.data[1].score, TEXT_VS_TEXT, backend, "list[1]_text_vs_text"
        )
        _assert_close(
            score.data[2].score, TEXT_VS_IMAGE, backend, "list[2]_text_vs_image"
        )
        _assert_close(
            score.data[3].score,
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "list[3]_text_vs_text_plus_image",
        )

    async def test_list_queries_with_list_documents_pairs_pairwise(self, server):
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=[QUERY] * 4,
            documents=[
                DOCUMENT,
                _make_content_document(_make_text_document(DOCUMENT)),
                _make_content_document(_make_image_url_document(IMAGE_URL)),
                _make_content_document(
                    _make_text_document(DOCUMENT),
                    _make_image_url_document(IMAGE_URL),
                ),
            ],
        )

        assert score.data is not None and len(score.data) == 4
        assert score.usage.prompt_tokens == 367
        _assert_close(
            score.data[0].score, TEXT_VS_TEXT, backend, "paired[0]_text_vs_text"
        )
        _assert_close(
            score.data[1].score, TEXT_VS_TEXT, backend, "paired[1]_text_vs_text"
        )
        _assert_close(
            score.data[2].score, TEXT_VS_IMAGE, backend, "paired[2]_text_vs_image"
        )
        _assert_close(
            score.data[3].score,
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "paired[3]_text_vs_text_plus_image",
        )


# =============================================================================
# TestRerankApiBasics
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestRerankApiBasics:
    """Contract: `/rerank` returns the same scores as `/score`."""

    async def test_list_documents_returns_indexed_results(self, server):
        remote_server, backend = server
        rerank = _call_rerank(
            remote_server,
            query=QUERY,
            documents=[
                DOCUMENT,
                _make_content_document(_make_text_document(DOCUMENT)),
                _make_content_document(_make_image_url_document(IMAGE_URL)),
                _make_content_document(
                    _make_text_document(DOCUMENT),
                    _make_image_url_document(IMAGE_URL),
                ),
            ],
        )

        assert rerank.id is not None
        assert rerank.model is not None
        assert rerank.usage is not None
        assert len(rerank.results) == 4

        scores = _sorted_rerank_scores(rerank)
        _assert_close(scores[0], TEXT_VS_TEXT, backend, "rerank[0]_text_vs_text")
        _assert_close(scores[1], TEXT_VS_TEXT, backend, "rerank[1]_text_vs_text")
        _assert_close(scores[2], TEXT_VS_IMAGE, backend, "rerank[2]_text_vs_image")
        _assert_close(
            scores[3],
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "rerank[3]_text_vs_text_plus_image",
        )


# =============================================================================
# TestScoreApiInstruction
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiInstruction:
    """Contract: the top-level `instruction` field rewrites the template."""

    async def test_instruction_field_grows_prompt(self, server):
        remote_server, _ = server
        default = _call_score(remote_server, queries=QUERY, documents=DOCUMENT)
        instructed = _call_score(
            remote_server,
            queries=QUERY,
            documents=DOCUMENT,
            instruction=INSTRUCTION,
        )

        assert instructed.data is not None and len(instructed.data) == 1
        assert instructed.usage.prompt_tokens > default.usage.prompt_tokens


# =============================================================================
# TestRerankApiInstruction
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestRerankApiInstruction:
    async def test_instruction_field_grows_prompt(self, server):
        remote_server, _ = server
        docs = [
            DOCUMENT,
            _make_content_document(_make_text_document(DOCUMENT)),
            _make_content_document(_make_image_url_document(IMAGE_URL)),
            _make_content_document(
                _make_text_document(DOCUMENT),
                _make_image_url_document(IMAGE_URL),
            ),
        ]
        default = _call_rerank(remote_server, query=QUERY, documents=docs)
        instructed = _call_rerank(
            remote_server, query=QUERY, documents=docs, instruction=INSTRUCTION
        )

        assert instructed.id is not None
        assert instructed.model is not None
        assert instructed.usage is not None
        assert len(instructed.results) == len(default.results)
        assert instructed.usage.prompt_tokens > default.usage.prompt_tokens

    async def test_instruction_field_matches_chat_template_kwargs(self, server):
        remote_server, backend = server
        docs = [
            DOCUMENT,
            _make_content_document(_make_text_document(DOCUMENT)),
            _make_content_document(_make_image_url_document(IMAGE_URL)),
            _make_content_document(
                _make_text_document(DOCUMENT),
                _make_image_url_document(IMAGE_URL),
            ),
        ]
        field = _call_rerank(
            remote_server, query=QUERY, documents=docs, instruction=INSTRUCTION
        )
        kwargs = _call_rerank(
            remote_server,
            query=QUERY,
            documents=docs,
            chat_template_kwargs={"instruction": INSTRUCTION},
        )

        assert kwargs.usage.prompt_tokens == field.usage.prompt_tokens
        assert _sorted_rerank_scores(kwargs) == pytest.approx(
            _sorted_rerank_scores(field), rel=REL_TOL, abs=ABS_TOL
        )


# =============================================================================
# TestStructuredContent
# =============================================================================


@pytest.mark.parametrize("server", [_STRUCTURED_SERVER_PARAM], indirect=True)
@pytest.mark.asyncio
class TestStructuredContent:
    async def test_openai_format_preserves_text_and_image(self, server):
        remote_server, backend = server
        rerank = _call_rerank(
            remote_server,
            query=QUERY,
            documents=[
                _make_content_document(
                    _make_text_document(DOCUMENT),
                    _make_image_url_document(IMAGE_URL),
                )
            ],
        )

        assert len(rerank.results) == 1
        assert rerank.results[0].index == 0
        assert rerank.usage is not None
        assert rerank.usage.prompt_tokens == 107
        _assert_close(
            rerank.results[0].relevance_score,
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "structured_text_and_image",
        )


# =============================================================================
# TestScoreApiCacheSalt
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiCacheSalt:
    async def test_valid_salt_preserves_text_vs_text_score(self, server):
        remote_server, backend = server
        unsalted = _call_score(remote_server, queries=QUERY, documents=DOCUMENT)
        salted = _call_score(
            remote_server,
            queries=QUERY,
            documents=DOCUMENT,
            cache_salt="test-salt-value",
        )

        assert salted.data is not None and len(salted.data) == 1
        _assert_close(
            salted.data[0].score,
            unsalted.data[0].score,
            backend,
            "salted_vs_unsalted_text",
        )

    async def test_valid_salt_preserves_text_vs_image_score(self, server):
        remote_server, backend = server
        doc = _make_content_document(_make_image_url_document(IMAGE_URL))
        unsalted = _call_score(remote_server, queries=QUERY, documents=doc)
        salted = _call_score(
            remote_server,
            queries=QUERY,
            documents=doc,
            cache_salt="test-salt-value",
        )

        assert salted.usage.prompt_tokens == 98
        _assert_close(
            salted.data[0].score,
            unsalted.data[0].score,
            backend,
            "salted_vs_unsalted_image",
        )
        _assert_close(
            salted.data[0].score, TEXT_VS_IMAGE, backend, "text_vs_image_salted"
        )

    async def test_salt_with_empty_media_and_processor_kwargs(self, server):
        """Integration: salt + empty kwargs together must be a no-op."""
        remote_server, backend = server
        score = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(_make_image_url_document(IMAGE_URL)),
            cache_salt="test-salt-value",
            media_io_kwargs={},
            mm_processor_kwargs={},
        )

        assert score.id is not None
        assert score.data is not None and len(score.data) == 1
        assert score.usage.prompt_tokens == 98
        _assert_close(
            score.data[0].score, TEXT_VS_IMAGE, backend, "mm_and_cache_kwargs"
        )

    @pytest.mark.parametrize("invalid_salt", ["", "bad/salt"])
    async def test_invalid_salt_rejected(self, server, invalid_salt):
        remote_server, _ = server
        response = requests.post(
            remote_server.url_for("score"),
            json={
                "model": MODEL_NAME,
                "queries": QUERY,
                "documents": DOCUMENT,
                "cache_salt": invalid_salt,
            },
        )
        assert response.status_code in (400, 422)


# =============================================================================
# TestScoreApiMediaIoKwargs
# =============================================================================


@pytest.mark.parametrize("server", _SERVER_PARAMS, indirect=True)
@pytest.mark.asyncio
class TestScoreApiMediaIoKwargs:
    async def test_empty_media_io_kwargs_matches_omitted(self, server):
        remote_server, backend = server
        doc = _make_content_document(_make_image_url_document(IMAGE_URL))
        implicit = _call_score(remote_server, queries=QUERY, documents=doc)
        explicit_empty = _call_score(
            remote_server, queries=QUERY, documents=doc, media_io_kwargs={}
        )

        assert explicit_empty.usage.prompt_tokens == 98
        _assert_close(
            explicit_empty.data[0].score,
            implicit.data[0].score,
            backend,
            "media_io_kwargs_none_vs_empty",
        )
        _assert_close(
            explicit_empty.data[0].score,
            TEXT_VS_IMAGE,
            backend,
            "media_io_kwargs_default",
        )

    async def test_transparent_png_black_background_matches_precomposited(self, server):
        remote_server, backend = server
        override = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(
                _make_image_url_document(_make_transparent_png_data_url())
            ),
            media_io_kwargs={
                "image": {BACKGROUND_COLOR_KWARG: "black"},
            },
        )
        precomposited = _call_score(
            remote_server,
            queries=QUERY,
            documents=_make_content_document(
                _make_image_url_document(_make_precomposited_black_png_data_url())
            ),
        )

        assert override.data is not None and len(override.data) == 1
        assert precomposited.data is not None and len(precomposited.data) == 1
        _assert_close(
            override.data[0].score,
            precomposited.data[0].score,
            backend,
            "transparent_png_black_bg_vs_precomposited",
        )
