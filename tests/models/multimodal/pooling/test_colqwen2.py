# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColQwen2 late interaction models for multi-modal retrieval.

ColQwen2 adds a ColBERT-style projection to a Qwen2-VL or Qwen2.5-VL backbone
(both are `ColQwen2ForRetrieval` in Transformers). The per-token embeddings are
compared against the Transformers implementation for text queries and image
documents, along with the MaxSim scores computed from them.

The checkpoints were trained with colpali-engine, which feeds the backbone 3D
M-RoPE position ids. `ColQwen2ForRetrieval.forward` calls the backbone with
`input_ids=None`, so it falls back to 1D positions for image tokens unless
`position_ids` are passed; the reference below passes them explicitly.
"""

import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, ColQwen2ForRetrieval

from vllm.entrypoints.pooling.scoring.types import ScoreMultiModalParam
from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score
from vllm.multimodal.utils import encode_image_url
from vllm.renderers.chat_utils import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
)

from ....conftest import HfRunner, VllmRunner

MODELS = [
    "vidore/colqwen2-v1.0-hf",  # Qwen2-VL backbone
    "Sahil-Kabir/colqwen2.5-v0.2-hf",  # Qwen2.5-VL backbone
]

EMBED_DIM = 128
DTYPE = "bfloat16"
MAX_MODEL_LEN = 4096

QUERIES = [
    "What is shown on the red traffic sign?",
    "Pink flowers blooming on a tree in spring",
]

# bfloat16 HF vs vLLM tolerances. A small fraction of image tokens is very
# sensitive to numerics (HF bfloat16 vs float32 alone drops some below 0.2
# cosine similarity), so image tokens are checked on average and via MaxSim.
MIN_TEXT_TOKEN_COS_SIM = 0.98
MIN_IMAGE_MEAN_COS_SIM = 0.95
MAXSIM_RTOL = 0.03


def _query_prompt(processor, query: str) -> str:
    # Same formatting as ColQwen2Processor.process_queries
    suffix = processor.query_augmentation_token * 10
    return f"{processor.query_prefix}{query}{suffix}\n"


def _hf_token_embeds(
    hf_runner: type[HfRunner],
    model: str,
    queries: list[str],
    images: list[Image.Image],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    with hf_runner(model, dtype=DTYPE, auto_cls=ColQwen2ForRetrieval) as hf_model:
        processor = hf_model.processor

        def run(inputs) -> torch.Tensor:
            inputs = hf_model.wrap_device(inputs)
            hf = hf_model.model
            image_token_id = hf.config.vlm_config.image_token_id
            with torch.no_grad():
                position_ids, _ = hf.vlm.get_rope_index(
                    input_ids=inputs["input_ids"],
                    mm_token_type_ids=(inputs["input_ids"] == image_token_id).int(),
                    image_grid_thw=inputs.get("image_grid_thw"),
                    attention_mask=inputs["attention_mask"],
                )
                out = hf(**inputs, position_ids=position_ids)
            # batch size 1, so every position is attended
            return out.embeddings[0].float().cpu()

        query_embeds = [
            run(processor.process_queries(text=[q], return_tensors="pt"))
            for q in queries
        ]
        image_embeds = [
            run(processor.process_images(images=[img], return_tensors="pt"))
            for img in images
        ]

    return query_embeds, image_embeds


def _vllm_token_embeds(
    vllm_model: VllmRunner,
    processor,
    queries: list[str],
    images: list[Image.Image],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    prompts: list[str | dict] = [_query_prompt(processor, q) for q in queries]
    prompts += [
        {"prompt": processor.visual_prompt_prefix, "multi_modal_data": {"image": img}}
        for img in images
    ]
    outputs = vllm_model.get_llm().encode(prompts, pooling_task="token_embed")
    embeds = [o.outputs.data.float().cpu() for o in outputs]
    return embeds[: len(queries)], embeds[len(queries) :]


def _assert_token_embeds_close(
    hf_embeds: list[torch.Tensor],
    vllm_embeds: list[torch.Tensor],
    kind: str,
    *,
    min_cos_sim: float | None = None,
    min_mean_cos_sim: float | None = None,
) -> None:
    for i, (hf_emb, vllm_emb) in enumerate(zip(hf_embeds, vllm_embeds)):
        assert vllm_emb.shape == hf_emb.shape == (hf_emb.shape[0], EMBED_DIM), (
            f"{kind}[{i}]: shape mismatch hf={tuple(hf_emb.shape)} "
            f"vllm={tuple(vllm_emb.shape)}"
        )
        cos_sim = torch.nn.functional.cosine_similarity(hf_emb, vllm_emb, dim=-1)
        msg = (
            f"{kind}[{i}]: per-token cosine similarity "
            f"mean={cos_sim.mean().item():.4f} min={cos_sim.min().item():.4f}"
        )
        if min_cos_sim is not None:
            assert cos_sim.min().item() >= min_cos_sim, msg
        if min_mean_cos_sim is not None:
            assert cos_sim.mean().item() >= min_mean_cos_sim, msg


def _maxsim_matrix(
    queries: list[torch.Tensor], docs: list[torch.Tensor]
) -> torch.Tensor:
    return torch.tensor(
        [[compute_maxsim_score(q, d).item() for d in docs] for q in queries]
    )


@pytest.mark.parametrize("model", MODELS)
def test_colqwen2_matches_hf(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    image_assets,
    model: str,
) -> None:
    images = [asset.pil_image for asset in image_assets]

    hf_queries, hf_images = _hf_token_embeds(hf_runner, model, QUERIES, images)

    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": 1},
    ) as vllm_model:
        vllm_queries, vllm_images = _vllm_token_embeds(
            vllm_model, AutoProcessor.from_pretrained(model), QUERIES, images
        )

    _assert_token_embeds_close(
        hf_queries, vllm_queries, "query", min_cos_sim=MIN_TEXT_TOKEN_COS_SIM
    )
    _assert_token_embeds_close(
        hf_images, vllm_images, "image", min_mean_cos_sim=MIN_IMAGE_MEAN_COS_SIM
    )

    hf_scores = _maxsim_matrix(hf_queries, hf_images)
    vllm_scores = _maxsim_matrix(vllm_queries, vllm_images)
    torch.testing.assert_close(vllm_scores, hf_scores, rtol=MAXSIM_RTOL, atol=0.0)
    # Each query retrieves its matching image
    assert torch.equal(vllm_scores.argmax(dim=1), torch.arange(len(QUERIES)))


def _image_doc(image: Image.Image) -> ScoreMultiModalParam:
    return ScoreMultiModalParam(
        content=[
            ChatCompletionContentPartImageParam(
                type="image_url", image_url={"url": encode_image_url(image)}
            ),
            ChatCompletionContentPartTextParam(type="text", text="Describe the image."),
        ]
    )


@pytest.mark.parametrize("model", MODELS)
def test_colqwen2_score_text_query_image_docs(
    vllm_runner: type[VllmRunner],
    image_assets,
    model: str,
) -> None:
    assets = {asset.name: asset.pil_image for asset in image_assets}
    docs = [_image_doc(assets["stop_sign"]), _image_doc(assets["cherry_blossom"])]

    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": 1},
    ) as vllm_model:
        stop_sign_scores = vllm_model.score(QUERIES[0], docs)
        blossom_scores = vllm_model.score(QUERIES[1], docs)

    assert stop_sign_scores[0] > stop_sign_scores[1]
    assert blossom_scores[1] > blossom_scores[0]
