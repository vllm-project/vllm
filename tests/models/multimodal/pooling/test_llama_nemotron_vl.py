# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the LlamaNemotronVL model family:
  - nvidia/llama-nemotron-embed-vl-1b-v2  (LlamaNemotronVLForCausalLM / embed)
  - nvidia/llama-nemotron-rerank-vl-1b-v2
      (LlamaNemotronVLForSequenceClassification / rerank)

Both variants share a SigLIP vision encoder with a bidirectional LLaMA backbone.
"""

from collections.abc import Sequence
from io import BytesIO

import pybase64 as base64
import pytest
import torch
from PIL import Image
from transformers import AutoModel, AutoModelForSequenceClassification, AutoProcessor

from vllm.entrypoints.pooling.scoring.types import ScoreMultiModalParam
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.platforms import current_platform
from vllm.renderers.chat_utils import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
)
from vllm.transformers_utils.processors.nemotron_vl import (
    SIGLIP_MEAN,
    SIGLIP_STD,
    LlamaNemotronVLEmbedImageProcessor,
)

from ....conftest import IMAGE_ASSETS, HfRunner, PromptImageInput, VllmRunner
from ....utils import ROCM_ENGINE_KWARGS, create_new_process_for_each_test
from ...utils import check_embeddings_close

# Prefixes used by the model API
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Text prompts for text-only embedding
HF_TEXT_PROMPTS = [
    # T -> X (text embedding queries)
    f"{QUERY_PREFIX}The label of the object is stop sign",
    f"{QUERY_PREFIX}cherry blossom",
]

# Image prompts using the model's expected format
HF_IMAGE_PROMPTS = IMAGE_ASSETS.prompts(
    {
        # I -> X (image embedding as passage/document)
        "stop_sign": f"{PASSAGE_PREFIX}<image>",
        "cherry_blossom": f"{PASSAGE_PREFIX}<image>",
    }
)

MODELS = ["nvidia/llama-nemotron-embed-vl-1b-v2"]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize(
    ("async_scheduling", "long_prefill_token_threshold"),
    [(True, 0), (False, 128)],
    ids=["async-encoder-cache-pressure", "sync-prefill-threshold"],
)
# The in-process engine compiles the Transformers model's classes, which later HF
# runs in this process would pick up
@create_new_process_for_each_test()
def test_image_embeddings_without_chunked_prefill(
    vllm_runner, model, monkeypatch, async_scheduling, long_prefill_token_threshold
):
    """Encoder pressure and prefill caps must preserve whole bidirectional prompts."""
    # Queue both requests before scheduling, independent of arrival timing.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    images = [Image.new("RGB", (512, 512), color=color) for color in ("red", "blue")]
    prompts = [f"{PASSAGE_PREFIX}<image>"] * len(images)
    # ROCM_ENGINE_KWARGS also sets max_num_seqs, which this test needs at 2.
    engine_kwargs = {**ROCM_ENGINE_KWARGS, "max_num_seqs": 2}
    # The 384-token encoder cache fits one 256-token image, but not both.
    with vllm_runner(
        model,
        runner="pooling",
        dtype="half",
        max_model_len=384,
        max_num_batched_tokens=384,
        async_scheduling=async_scheduling,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_chunked_prefill=False,
        enforce_eager=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"max_dynamic_patch": 1, "use_thumbnail": False},
        **engine_kwargs,
    ) as vllm_model:
        batched = vllm_model.embed(prompts, images=images)
        individual = [
            vllm_model.embed([prompt], images=[image])[0]
            for prompt, image in zip(prompts, images)
        ]
    check_embeddings_close(
        embeddings_0_lst=individual,
        embeddings_1_lst=batched,
        name_0="individual",
        name_1="batch",
    )


@pytest.mark.usefixtures("default_vllm_config")
def test_device_normalization_matches_cpu_transform() -> None:
    device = current_platform.device_type
    image = Image.new("RGB", (48, 32), color=(12, 128, 240))
    processor_kwargs = dict(
        image_size=32,
        min_dynamic_patch=1,
        max_dynamic_patch=1,
        dynamic_image_size=True,
        use_thumbnail=False,
    )

    cpu_processor = LlamaNemotronVLEmbedImageProcessor(**processor_kwargs)
    device_processor = LlamaNemotronVLEmbedImageProcessor(
        **processor_kwargs, do_rescale=False, do_normalize=False
    )

    expected = cpu_processor._images_to_pixel_values_lst([image])[0]
    raw_pixels = device_processor._images_to_pixel_values_lst([image])[0]
    input_norm = FusedMMInputNorm(
        image_mean=list(SIGLIP_MEAN),
        image_std=list(SIGLIP_STD),
        rescale_factor=1 / 255,
    ).to(device)
    actual = input_norm(
        raw_pixels.flatten(start_dim=1).to(device), expected.dtype
    ).view_as(expected)

    assert raw_pixels.dtype == torch.uint8
    torch.testing.assert_close(actual, expected.to(device))


@pytest.mark.parametrize(("do_rescale", "do_normalize"), [(True, False), (False, True)])
def test_device_normalization_rejects_partial_cpu_processing(
    do_rescale: bool, do_normalize: bool
) -> None:
    with pytest.raises(ValueError, match="both enabled or both disabled"):
        LlamaNemotronVLEmbedImageProcessor(
            image_size=32,
            min_dynamic_patch=1,
            max_dynamic_patch=1,
            dynamic_image_size=True,
            use_thumbnail=False,
            do_rescale=do_rescale,
            do_normalize=do_normalize,
        )


def _run_test(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    input_cases: list[tuple[list[str], PromptImageInput]],
    model: str,
    *,
    dtype: str,
) -> None:
    """Compare HF and vLLM embeddings for all input cases.

    NOTE: Run vLLM first to avoid CUDA initialization issues with multiprocessing.
    """
    with vllm_runner(
        model,
        runner="pooling",
        dtype=dtype,
        max_model_len=2048,
        enforce_eager=True,
        trust_remote_code=True,
        **ROCM_ENGINE_KWARGS,
    ) as vllm_model:
        vllm_outputs_per_case = [
            vllm_model.embed(input_texts, images=input_images)
            for input_texts, input_images in input_cases
        ]

    with hf_runner(
        model, dtype=dtype, auto_cls=AutoModel, trust_remote_code=True
    ) as hf_model:
        hf_outputs_per_case = []
        for input_texts, input_images in input_cases:
            hf_outputs = []
            for text, image in zip(input_texts, input_images):
                with torch.inference_mode():
                    if text.startswith(QUERY_PREFIX):
                        query_text = text[len(QUERY_PREFIX) :]
                        embedding = hf_model.model.encode_queries([query_text])
                    elif text.startswith(PASSAGE_PREFIX):
                        passage_text = text[len(PASSAGE_PREFIX) :]
                        if image is not None:
                            embedding = hf_model.model.encode_documents(
                                images=[image],
                                texts=[passage_text],
                            )
                        else:
                            embedding = hf_model.model.encode_documents(
                                texts=[passage_text]
                            )
                    else:
                        raise ValueError(
                            f"Text must start with {QUERY_PREFIX!r} "
                            f"or {PASSAGE_PREFIX!r}"
                        )

                    hf_outputs.append(embedding[0].tolist())
            hf_outputs_per_case.append(hf_outputs)

    for hf_outputs, vllm_outputs in zip(hf_outputs_per_case, vllm_outputs_per_case):
        check_embeddings_close(
            embeddings_0_lst=hf_outputs,
            embeddings_1_lst=vllm_outputs,
            name_0="hf",
            name_1="vllm",
        )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", ["half"])
def test_models(
    hf_runner,
    vllm_runner,
    image_assets,
    model: str,
    dtype: str,
) -> None:
    """Test text and image embedding."""
    text_images = [None] * len(HF_TEXT_PROMPTS)
    images = [asset.pil_image for asset in image_assets]
    input_cases = [
        (HF_TEXT_PROMPTS, text_images),
        (HF_IMAGE_PROMPTS, images),
    ]

    _run_test(
        hf_runner,
        vllm_runner,
        input_cases,
        model,
        dtype=dtype,
    )


# ---------------------------------------------------------------------------
# Reranker tests — nvidia/llama-nemotron-rerank-vl-1b-v2
# ---------------------------------------------------------------------------

RERANKER_MODELS = ["nvidia/llama-nemotron-rerank-vl-1b-v2"]

RERANKER_TEXT_QUERY = "How is AI improving the intelligence and capabilities of robots?"
RERANKER_TEXT_DOCS = [
    "AI enables robots to perceive, plan, and act autonomously.",
    (
        "A biological foundation model designed to analyze DNA, RNA, "
        "and protein sequences."
    ),
]

RERANKER_IMAGE_QUERY = "photo of a red stop sign on a street"

RERANKER_SIGMOID_OVERRIDES = {
    "sbert_ce_default_activation_function": "torch.nn.modules.activation.Sigmoid"
}

RerankerDocument = tuple[str | None, Image.Image | None]
RerankerCase = tuple[str, Sequence[RerankerDocument]]


def _pil_to_data_uri(image: Image.Image) -> str:
    buf = BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def _run_hf_reranker(
    hf_runner: type[HfRunner],
    model: str,
    dtype: str,
    input_cases: Sequence[RerankerCase],
    apply_sigmoid: bool,
) -> list[list[float]]:
    """Run all HF reranker cases in one model lifecycle."""
    with hf_runner(
        model,
        dtype=dtype,
        trust_remote_code=True,
        auto_cls=AutoModelForSequenceClassification,
    ) as hf_model:
        processor = AutoProcessor.from_pretrained(
            model,
            trust_remote_code=True,
            max_input_tiles=6,
            use_thumbnail=True,
            rerank_max_length=2048,
        )
        scores_per_case = []
        for query, docs in input_cases:
            examples = [
                {
                    "question": query,
                    "doc_text": doc_text if doc_text is not None else "",
                    "doc_image": doc_image if doc_image is not None else "",
                }
                for doc_text, doc_image in docs
            ]
            batch_dict = processor.process_queries_documents_crossencoder(examples)
            batch_dict = {
                k: v.to(hf_model.model.device) if isinstance(v, torch.Tensor) else v
                for k, v in batch_dict.items()
            }
            with torch.inference_mode():
                logits = hf_model.model(**batch_dict, return_dict=True).logits
            # The checkpoint declares an Identity activation, so vLLM returns logits
            # unless hf_overrides sets a sigmoid.
            scores = logits.squeeze(-1).float()
            if apply_sigmoid:
                scores = torch.sigmoid(scores)
            scores_per_case.append(scores.detach().cpu().tolist())

    return scores_per_case


def _run_vllm_reranker(
    vllm_runner: type[VllmRunner],
    model: str,
    dtype: str,
    input_cases: Sequence[RerankerCase],
    hf_overrides: dict[str, str],
) -> list[list[float]]:
    """Run all vLLM reranker cases in one model lifecycle.

    The checkpoint declares its score template in its Sentence Transformers
    config, so no chat template is passed.
    """
    with vllm_runner(
        model,
        runner="pooling",
        dtype=dtype,
        max_model_len=2048,
        enforce_eager=True,
        trust_remote_code=True,
        hf_overrides=hf_overrides,
        **ROCM_ENGINE_KWARGS,
    ) as vllm_model:
        scores_per_case = []
        for query, docs in input_cases:
            has_images = any(img is not None for _, img in docs)

            if not has_images:
                queries = [query] * len(docs)
                doc_texts = [doc_text for doc_text, _ in docs]
                outputs = vllm_model.score(queries, doc_texts)
            else:
                query_params = [
                    ScoreMultiModalParam(
                        content=[
                            ChatCompletionContentPartTextParam(
                                type="text",
                                text=query,
                            )
                        ]
                    )
                ] * len(docs)

                doc_params = []
                for doc_text, doc_image in docs:
                    content: list = []
                    if doc_image is not None:
                        content.append(
                            ChatCompletionContentPartImageParam(
                                type="image_url",
                                image_url={"url": _pil_to_data_uri(doc_image)},
                            )
                        )
                    if doc_text:
                        content.append(
                            ChatCompletionContentPartTextParam(
                                type="text",
                                text=doc_text,
                            )
                        )
                    doc_params.append(ScoreMultiModalParam(content=content))

                raw_outputs = vllm_model.llm.score(query_params, doc_params)
                outputs = [output.outputs.score for output in raw_outputs]

            scores_per_case.append(outputs)

    return scores_per_case


def _run_reranker_test(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    model: str,
    dtype: str,
    input_cases: Sequence[RerankerCase],
    hf_overrides: dict[str, str],
) -> None:
    """Compare HF and vLLM reranker scores for all input cases.

    NOTE: Run vLLM first to avoid CUDA initialization issues with multiprocessing.
    """
    vllm_scores_per_case = _run_vllm_reranker(
        vllm_runner, model, dtype, input_cases, hf_overrides
    )
    hf_scores_per_case = _run_hf_reranker(
        hf_runner, model, dtype, input_cases, apply_sigmoid=bool(hf_overrides)
    )

    # ROCm has slightly higher variance because vLLM and HF use different
    # attention backends.
    rel_tol = 0.022 if current_platform.is_rocm() else 0.02
    for hf_scores, vllm_scores in zip(hf_scores_per_case, vllm_scores_per_case):
        assert len(hf_scores) == len(vllm_scores), (
            f"Output length mismatch: HF={len(hf_scores)}, vLLM={len(vllm_scores)}"
        )
        for i, (hf_score, vllm_score) in enumerate(zip(hf_scores, vllm_scores)):
            assert hf_score == pytest.approx(vllm_score, rel=rel_tol), (
                f"Score mismatch at index {i}: HF={hf_score:.4f}, vLLM={vllm_score:.4f}"
            )


@pytest.mark.parametrize("model", RERANKER_MODELS)
@pytest.mark.parametrize("dtype", ["half"])
@pytest.mark.parametrize(
    "hf_overrides", [{}, RERANKER_SIGMOID_OVERRIDES], ids=["logits", "sigmoid"]
)
def test_reranker(
    hf_runner,
    vllm_runner,
    image_assets,
    model: str,
    dtype: str,
    hf_overrides: dict[str, str],
) -> None:
    """Test reranking with text and image documents."""
    text_docs: list[RerankerDocument] = [(text, None) for text in RERANKER_TEXT_DOCS]
    image_docs: list[RerankerDocument] = [
        (None, asset.pil_image) for asset in image_assets
    ]
    input_cases: list[RerankerCase] = [
        (RERANKER_TEXT_QUERY, text_docs),
        (RERANKER_IMAGE_QUERY, image_docs),
    ]
    _run_reranker_test(hf_runner, vllm_runner, model, dtype, input_cases, hf_overrides)
