# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref

import pytest
from PIL import Image, ImageDraw

from tests.utils import ROCM_ENGINE_KWARGS, VLLM_PATH
from vllm import PoolingParams, ScoringRequestOutput
from vllm.exceptions import VLLMValidationError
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
TEMPLATE = VLLM_PATH / "examples/pooling/score/template/qwen3_vl_reranker.jinja"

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
ABS_TOL = 0.01

# One bf16 ULP in attention compounds to ~0.1% here, so ROCm backends each
# settle differently; these are their midpoint across backends and archs.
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

_LLM_PARAMS = [pytest.param((backend, False), id=backend) for backend in ATTN_BACKENDS]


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
    return encode_image_url(img, image_mode=None)


def _make_precomposited_black_png_data_url(size: int = 64) -> str:
    """The transparent PNG above, flattened onto a black background."""
    img = Image.new("RGB", (size, size), (0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse(
        [size // 4, size // 4, 3 * size // 4, 3 * size // 4],
        fill=(255, 0, 0),
    )
    return encode_image_url(img)


def _extract_scores(outputs: list[ScoringRequestOutput]) -> list[float]:
    scores: list[float] = []
    for out in outputs:
        assert out.finished, "scoring output should be fully finished"
        assert out.outputs.score is not None, "scoring output must carry a score"
        scores.append(float(out.outputs.score))
    return scores


def _score(engine, *args, **kwargs) -> list[float]:
    """Thin wrapper that keeps call sites readable."""
    kwargs.setdefault("use_tqdm", False)
    return _extract_scores(engine.score(*args, **kwargs))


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
# Fixtures
# =============================================================================
@pytest.fixture(scope="module")
def llm(request, vllm_runner):
    """A module-scoped offline LLM pinned to a single attention backend."""
    backend, force_prefix_caching = request.param
    engine_kwargs = ROCM_ENGINE_KWARGS.copy()
    if force_prefix_caching:
        engine_kwargs.update(enable_prefix_caching=True, block_size=16, max_num_seqs=1)
    print(f"\n=== Starting offline LLM with attention backend: {backend} ===")
    mp = pytest.MonkeyPatch()
    if backend not in ("auto", "ROCM_AITER_FA"):
        mp.setenv("VLLM_ROCM_USE_AITER", "0")
    try:
        with vllm_runner(
            MODEL_NAME,
            runner="pooling",
            max_model_len=8192,
            enforce_eager=True,
            hf_overrides=HF_OVERRIDES,
            chat_template=TEMPLATE,
            **engine_kwargs,
            **({"attention_config": {"backend": backend}} if backend != "auto" else {}),
        ) as runner:
            print(f"=== Offline LLM ready with backend: {backend} ===")
            yield weakref.proxy(runner.llm), backend
    finally:
        mp.undo()


# =============================================================================
# TestTextOnlyScoring
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestTextOnlyScoring:
    def test_single_str_pair_returns_expected_score(self, llm):
        engine, backend = llm
        scores = _score(engine, QUERY, DOCUMENT)
        assert len(scores) == 1
        _assert_close(scores[0], TEXT_VS_TEXT, backend, "text_vs_text")

    def test_wrapped_text_content_matches_plain_str(self, llm):
        engine, backend = llm
        plain = _score(engine, QUERY, DOCUMENT)[0]
        wrapped = _score(
            engine,
            QUERY,
            _make_content_document(_make_text_document(DOCUMENT)),
        )[0]
        _assert_close(wrapped, plain, backend, "text_wrapped_vs_plain")
        _assert_close(wrapped, TEXT_VS_TEXT, backend, "text_vs_text_wrapped")


# =============================================================================
# TestImageScoring
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestImageScoring:
    def test_text_vs_image_url_returns_expected_score(self, llm):
        engine, backend = llm
        scores = _score(
            engine,
            QUERY,
            _make_content_document(_make_image_url_document(IMAGE_URL)),
        )
        assert len(scores) == 1
        _assert_close(scores[0], TEXT_VS_IMAGE, backend, "text_vs_image_url")

    def test_text_vs_image_data_url_matches_image_url(self, llm):
        engine, backend = llm
        url_score = _score(
            engine,
            QUERY,
            _make_content_document(_make_image_url_document(IMAGE_URL)),
        )[0]
        data_score = _score(
            engine,
            QUERY,
            _make_content_document(
                _make_image_url_document(encode_image_url(fetch_image(IMAGE_URL)))
            ),
        )[0]
        _assert_close(data_score, url_score, backend, "image_data_url_vs_url")
        _assert_close(data_score, TEXT_VS_IMAGE, backend, "text_vs_image_base64")

    def test_text_plus_image_document_scores_between_text_and_image(self, llm):
        engine, backend = llm
        scores = _score(
            engine,
            QUERY,
            _make_content_document(
                _make_text_document(DOCUMENT),
                _make_image_url_document(IMAGE_URL),
            ),
        )
        assert len(scores) == 1
        _assert_close(
            scores[0],
            TEXT_VS_TEXT_PLUS_IMAGE,
            backend,
            "text_vs_text_plus_image",
        )
        # Ordering invariant: mixed content cannot beat the pure image
        # document, nor fall below the pure text document.
        assert TEXT_VS_TEXT < scores[0] < TEXT_VS_IMAGE


# =============================================================================
# TestBatchScoring
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestBatchScoring:
    def test_paired_queries_and_documents_preserve_order(self, llm):
        engine, backend = llm
        docs = [
            DOCUMENT,
            _make_content_document(_make_text_document(DOCUMENT)),
            _make_content_document(_make_image_url_document(IMAGE_URL)),
            _make_content_document(
                _make_text_document(DOCUMENT),
                _make_image_url_document(IMAGE_URL),
            ),
        ]
        scores = _score(engine, [QUERY] * 4, docs)
        assert len(scores) == 4

        expected = [
            TEXT_VS_TEXT,
            TEXT_VS_TEXT,
            TEXT_VS_IMAGE,
            TEXT_VS_TEXT_PLUS_IMAGE,
        ]
        labels = [
            "paired[0]_text_vs_text",
            "paired[1]_text_vs_text",
            "paired[2]_text_vs_image",
            "paired[3]_text_vs_text_plus_image",
        ]
        for actual, exp, label in zip(scores, expected, labels):
            _assert_close(actual, exp, backend, label)

    def test_list_documents_str_returns_ordered_scores(self, llm):
        engine, backend = llm
        scores = _score(
            engine,
            QUERY,
            [
                _make_content_document(_make_text_document(DOCUMENT)),
                _make_content_document(_make_image_url_document(IMAGE_URL)),
            ],
        )
        assert len(scores) == 2
        _assert_close(scores[0], TEXT_VS_TEXT, backend, "list[0]_text_vs_text")
        _assert_close(scores[1], TEXT_VS_IMAGE, backend, "list[1]_text_vs_image")


# =============================================================================
# TestInstructionHandling
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestInstructionHandling:
    def test_instruction_changes_score(self, llm):
        engine, _ = llm
        default_scores = _score(engine, QUERY, DOCUMENT)
        instructed_scores = _score(
            engine,
            QUERY,
            DOCUMENT,
            pooling_params=PoolingParams(
                extra_kwargs={"chat_template_kwargs": {"instruction": INSTRUCTION}}
            ),
        )
        assert len(default_scores) == len(instructed_scores) == 1
        assert instructed_scores[0] != pytest.approx(
            default_scores[0], rel=1e-4, abs=1e-4
        ), "an explicit instruction must not reproduce the default score"

    def test_instruction_none_matches_omitted(self, llm):
        engine, backend = llm
        omitted = _score(engine, QUERY, DOCUMENT)[0]
        explicit_none = _score(
            engine,
            QUERY,
            DOCUMENT,
            pooling_params=PoolingParams(
                extra_kwargs={"chat_template_kwargs": {"instruction": None}}
            ),
        )[0]
        _assert_close(explicit_none, omitted, backend, "instruction_none_vs_omitted")


# =============================================================================
# Cache salt
# =============================================================================
@pytest.mark.parametrize(
    "llm", [pytest.param(("auto", True), id="auto")], indirect=True
)
@pytest.mark.skip_global_cleanup
class TestCacheSaltPrefixReuse:
    """A warmed scoring prefix can be reused only with the same cache salt."""

    def test_warmed_prefix_hits_only_with_same_salt(self, llm):
        engine, _ = llm
        document = (DOCUMENT + " ") * 32
        (warmed,) = engine.score(
            QUERY, document, cache_salt="prefix-salt-a", use_tqdm=False
        )
        assert len(warmed.prompt_token_ids) > 16
        assert warmed.num_cached_tokens == 0

        (same_salt,) = engine.score(
            QUERY, document, cache_salt="prefix-salt-a", use_tqdm=False
        )
        assert same_salt.num_cached_tokens > 0

        (different_salt,) = engine.score(
            QUERY, document, cache_salt="prefix-salt-b", use_tqdm=False
        )
        assert different_salt.num_cached_tokens == 0


@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestCacheSaltScoreCompatibility:
    """A valid salt preserves scores, and None behaves like omitting the salt."""

    def test_valid_salt_preserves_text_vs_text_score(self, llm):
        engine, backend = llm
        unsalted = _score(engine, QUERY, DOCUMENT)[0]
        salted = _score(engine, QUERY, DOCUMENT, cache_salt="test-salt-value")[0]
        _assert_close(salted, unsalted, backend, "salted_vs_unsalted_text")

    def test_valid_salt_preserves_text_vs_image_score(self, llm):
        engine, backend = llm
        doc = _make_content_document(_make_image_url_document(IMAGE_URL))
        unsalted = _score(engine, QUERY, doc)[0]
        salted = _score(engine, QUERY, doc, cache_salt="test-salt-value")[0]
        _assert_close(salted, unsalted, backend, "salted_vs_unsalted_image")
        _assert_close(salted, TEXT_VS_IMAGE, backend, "text_vs_image_salted")

    def test_salt_none_matches_omitted(self, llm):
        engine, backend = llm
        omitted = _score(engine, QUERY, DOCUMENT)[0]
        explicit_none = _score(engine, QUERY, DOCUMENT, cache_salt=None)[0]
        _assert_close(explicit_none, omitted, backend, "salt_none_vs_omitted")


# =============================================================================
# TestMediaIoKwargs
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestMediaIoKwargs:
    def test_media_io_kwargs_none_matches_explicit_empty(self, llm):
        engine, backend = llm
        doc = _make_content_document(_make_image_url_document(IMAGE_URL))
        implicit = _score(engine, QUERY, doc)[0]
        explicit = _score(engine, QUERY, doc, media_io_kwargs={})[0]
        _assert_close(explicit, implicit, backend, "media_io_kwargs_none_vs_empty")
        _assert_close(explicit, TEXT_VS_IMAGE, backend, "media_io_kwargs_default")

    def test_image_loader_timeout_does_not_change_score(self, llm):
        engine, backend = llm
        doc = _make_content_document(_make_image_url_document(IMAGE_URL))
        baseline = _score(engine, QUERY, doc)[0]
        with_timeout = _score(
            engine,
            QUERY,
            doc,
            media_io_kwargs={"image": {"timeout": 10}},
        )[0]
        _assert_close(with_timeout, baseline, backend, "media_io_timeout_noop")
        _assert_close(with_timeout, TEXT_VS_IMAGE, backend, "text_vs_image_timeout")

    def test_transparent_png_with_black_background_matches_precomposited(self, llm):
        engine, backend = llm
        transparent_doc = _make_content_document(
            _make_image_url_document(_make_transparent_png_data_url())
        )
        precomposited_doc = _make_content_document(
            _make_image_url_document(_make_precomposited_black_png_data_url())
        )

        override_score = _score(
            engine,
            QUERY,
            transparent_doc,
            media_io_kwargs={
                "image": {"rgba_background_color": [0, 0, 0]},
            },
        )[0]
        precomposited_score = _score(engine, QUERY, precomposited_doc)[0]

        _assert_close(
            override_score,
            precomposited_score,
            backend,
            "transparent_png_black_bg_vs_precomposited",
        )


# =============================================================================
# TestInputValidation
# =============================================================================
@pytest.mark.parametrize("llm", _LLM_PARAMS, indirect=True)
@pytest.mark.skip_global_cleanup
class TestInputValidation:
    def test_video_audio_rejected_before_video_loading(self, llm):
        engine, _ = llm
        video = {
            "type": "video_url",
            "video_url": {"url": "data:video/mp4;base64,AA=="},
        }
        with pytest.raises(VLLMValidationError) as exc:
            _score(
                engine,
                QUERY,
                {"content": [video]},
                mm_processor_kwargs={"load_audio_from_video": True},
            )
        assert exc.value.parameter == "audio"

    @pytest.mark.parametrize("invalid_salt", ["", "bad/salt"])
    def test_blank_or_pathlike_salt_rejected(self, llm, invalid_salt):
        engine, _ = llm
        with pytest.raises(VLLMValidationError):
            engine.score(
                QUERY,
                DOCUMENT,
                cache_salt=invalid_salt,
                use_tqdm=False,
            )
