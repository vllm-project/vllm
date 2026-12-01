# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ColQwen2 runs on the Transformers modeling backend, which wraps the Qwen2-VL
or Qwen2.5-VL model inside `ColQwen2ForRetrieval`.

The checkpoints were trained with 3D M-RoPE positions, which vLLM uses.
`ColQwen2ForRetrieval.forward` only sees `inputs_embeds`, so it falls back to 1D
positions for image tokens unless they are passed, as the reference here does.
"""

import pytest
import torch
from transformers import AutoProcessor, ColQwen2ForRetrieval

from vllm.entrypoints.pooling.scoring.types import ScoreMultiModalParam
from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score
from vllm.multimodal.utils import encode_image_url

from ....conftest import HfRunner, VllmRunner

MODELS = [
    "vidore/colqwen2-v1.0-hf",  # Qwen2-VL
    "Sahil-Kabir/colqwen2.5-v0.2-hf",  # Qwen2.5-VL
]
QUERIES = [
    "What is shown on the red traffic sign?",
    "Pink flowers blooming on a tree in spring",
]
DTYPE = "bfloat16"


def _hf_token_embeds(hf_model: HfRunner, queries, images) -> list[torch.Tensor]:
    processor = hf_model.processor
    model = hf_model.model
    image_token_id = model.config.vlm_config.image_token_id

    def run(inputs) -> torch.Tensor:
        inputs = hf_model.wrap_device(inputs)
        input_ids = inputs["input_ids"]
        with torch.no_grad():
            position_ids, _ = model.vlm.get_rope_index(
                input_ids=input_ids,
                mm_token_type_ids=(input_ids == image_token_id).int(),
                image_grid_thw=inputs.get("image_grid_thw"),
                attention_mask=inputs["attention_mask"],
            )
            outputs = model(**inputs, position_ids=position_ids)
        return outputs.embeddings[0].float().cpu()

    all_inputs = [processor.process_queries(text=[query]) for query in queries]
    all_inputs += [processor.process_images(images=[image]) for image in images]
    return [run(inputs) for inputs in all_inputs]


def _maxsim(queries: list[torch.Tensor], docs: list[torch.Tensor]) -> torch.Tensor:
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
    num_queries = len(QUERIES)

    with hf_runner(model, dtype=DTYPE, auto_cls=ColQwen2ForRetrieval) as hf_model:
        hf_embeds = _hf_token_embeds(hf_model, QUERIES, images)

    # Same prompts as `ColQwen2Processor.process_queries` and `process_images`
    processor = AutoProcessor.from_pretrained(model)
    suffix = processor.query_augmentation_token * 10
    prompts: list[str | dict] = [
        f"{processor.query_prefix}{query}{suffix}\n" for query in QUERIES
    ]
    prompts += [
        {"prompt": processor.visual_prompt_prefix, "multi_modal_data": {"image": image}}
        for image in images
    ]
    image_docs = [
        ScoreMultiModalParam(
            content=[
                {"type": "image_url", "image_url": {"url": encode_image_url(image)}},
                {"type": "text", "text": "Describe the image."},
            ]
        )
        for image in images
    ]

    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=4096,
        limit_mm_per_prompt={"image": 1},
    ) as vllm_model:
        assert vllm_model.llm.model_config.using_transformers_backend()
        outputs = vllm_model.llm.encode(prompts, pooling_task="token_embed")
        vllm_embeds = [output.outputs.data.float().cpu() for output in outputs]
        scores = [vllm_model.score(query, image_docs) for query in QUERIES]

    for i, (hf_embed, vllm_embed) in enumerate(zip(hf_embeds, vllm_embeds)):
        assert vllm_embed.shape == hf_embed.shape
        cos_sim = torch.cosine_similarity(hf_embed, vllm_embed, dim=-1)
        # A few image tokens are very sensitive to numerics, in Transformers too
        if i < num_queries:
            assert cos_sim.min() >= 0.98
        else:
            assert cos_sim.mean() >= 0.95

    hf_scores = _maxsim(hf_embeds[:num_queries], hf_embeds[num_queries:])
    vllm_scores = _maxsim(vllm_embeds[:num_queries], vllm_embeds[num_queries:])
    torch.testing.assert_close(vllm_scores, hf_scores, rtol=0.03, atol=0.0)

    # Each query retrieves its own image, also through the chat template
    expected = torch.arange(num_queries)
    assert torch.equal(vllm_scores.argmax(dim=1), expected)
    assert torch.equal(torch.tensor(scores).argmax(dim=1), expected)
