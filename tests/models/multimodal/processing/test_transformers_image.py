# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock, patch

import pytest
import torch
import transformers
from packaging.version import Version

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig
from vllm.model_executor.models.transformers.multimodal import MultiModalMixin
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.renderers.chat_utils import MultiModalItemTracker


@pytest.mark.parametrize("model_id", ["llava-hf/llava-onevision-qwen2-0.5b-ov-hf"])
def test_multimodal_processor(model_id):
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )

    image_pil = ImageAsset("cherry_blossom").pil_image
    mm_data = {"image": image_pil}
    str_prompt = "<|im_start|>user <image>\nWhat is the content of this image?<|im_end|><|im_start|>assistant\n"  # noqa: E501
    str_processed_inputs = mm_processor(
        prompt=str_prompt,
        mm_items=mm_processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )

    ids_prompt = [
        151644,
        872,
        220,
        151646,
        198,
        3838,
        374,
        279,
        2213,
        315,
        419,
        2168,
        30,
        151645,
        151644,
        77091,
        198,
    ]
    ids_processed_inputs = mm_processor(
        prompt=ids_prompt,
        mm_items=mm_processor.info.parse_mm_data(mm_data),
        hf_processor_mm_kwargs={},
    )

    assert (
        str_processed_inputs["prompt_token_ids"]
        == ids_processed_inputs["prompt_token_ids"]
    )


def _process_two_images(separator: str):
    model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )

    image = ImageAsset("cherry_blossom").pil_image
    prompt = (
        f"<|im_start|>user <image>{separator}<image>\n"
        "What do these images show?<|im_end|><|im_start|>assistant\n"
    )

    return mm_processor(
        prompt=prompt,
        mm_items=mm_processor.info.parse_mm_data({"image": [image, image]}),
        hf_processor_mm_kwargs={},
    )


def test_image_multiple_inputs():
    """Multiple images per prompt are each detected as a separate placeholder
    and multi-modal item by the Transformers modelling backend."""
    result = _process_two_images(separator="\n and ")

    assert len(result["mm_placeholders"]["image"]) == 2
    assert len(result["mm_kwargs"]["image"]) == 2


def test_image_adjacent_inputs():
    """Adjacent images stay separate placeholders rather than merging into one."""
    result = _process_two_images(separator="")

    assert len(result["mm_placeholders"]["image"]) == 2
    assert len(result["mm_kwargs"]["image"]) == 2


def test_batch_padding_removed_from_image_items():
    """Emu3 pads every image up to the largest in the batch, which would leave an
    item's data dependent on what it was processed with and so uncacheable."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model="BAAI/Emu3-Chat-hf", model_impl="transformers")
    )
    image_token = mm_processor.info.get_hf_processor().image_token

    images = [
        ImageAsset("cherry_blossom").pil_image,
        ImageAsset("cherry_blossom").pil_image.resize((256, 1024)),
    ]
    result = mm_processor(
        prompt=f"{image_token} and {image_token}",
        mm_items=mm_processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    items = result["mm_kwargs"]["image"]
    shapes = set()
    for item in items:
        assert item is not None
        image_sizes = item["image_sizes"].data
        assert isinstance(image_sizes, torch.Tensor)
        height, width = image_sizes.flatten().tolist()
        pixel_values = item["pixel_values"].data
        assert isinstance(pixel_values, torch.Tensor)
        assert tuple(pixel_values.shape[-2:]) == (height, width)
        shapes.add(tuple(pixel_values.shape))

    # Both images would have been padded to a common shape had they been kept
    assert len(shapes) == 2


def _process_one_gemma3_image():
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model="google/gemma-3-4b-it", model_impl="transformers")
    )
    boi_token = mm_processor.info.get_hf_processor().boi_token
    return mm_processor(
        prompt=f"{boi_token} What is this?",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": ImageAsset("cherry_blossom").pil_image}
        ),
        hf_processor_mm_kwargs={},
    )


def test_non_embedding_tokens_excluded_from_placeholders():
    """Gemma3 wraps each image in text that carries no embeddings, which must be
    inside the placeholder range but masked out of it."""
    result = _process_one_gemma3_image()

    (placeholder,) = result["mm_placeholders"]["image"]
    assert placeholder.is_embed is not None
    assert 0 < int(placeholder.is_embed.sum()) < placeholder.length


def test_tokens_structuring_an_image_are_masked_not_dropped():
    """SmolVLM splits each image into tiles introduced by tokens carrying no
    embeddings. Those belong inside the placeholder and masked out, because the token
    count the processor reports is over the whole span. Idefics3 also refuses a prompt
    holding `<image>` when no images are passed, which is how the prompt has to be
    tokenized before splicing in the expansion."""
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    result = mm_processor(
        prompt="<image>What is this?",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": ImageAsset("cherry_blossom").pil_image}
        ),
        hf_processor_mm_kwargs={},
    )

    (placeholder,) = result["mm_placeholders"]["image"]
    assert placeholder.is_embed is not None
    assert 0 < int(placeholder.is_embed.sum()) < placeholder.length


def test_missing_replacement_offsets_names_the_processor():
    """A processor that reports no replacement offsets cannot be served, which must
    be said plainly rather than surfacing later as a field config mismatch."""
    model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    hf_processor_cls = type(mm_processor.info.get_hf_processor())
    hf_call = hf_processor_cls.__call__

    def without_offsets(self, *args, **kwargs):
        hf_inputs = hf_call(self, *args, **kwargs)
        hf_inputs.pop("text_replacement_offsets", None)
        return hf_inputs

    with (
        patch.object(hf_processor_cls, "__call__", without_offsets),
        pytest.raises(ValueError, match="LlavaOnevisionProcessor returned no"),
    ):
        mm_processor(
            prompt="<image>\nWhat is the content of this image?",
            mm_items=mm_processor.info.parse_mm_data(
                {"image": ImageAsset("cherry_blossom").pil_image}
            ),
            hf_processor_mm_kwargs={},
        )


def test_text_only_prompt():
    """An image model still accepts a prompt with no images."""
    model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )

    result = mm_processor(
        prompt="<|im_start|>user Hello!<|im_end|><|im_start|>assistant\n",
        mm_items=mm_processor.info.parse_mm_data({}),
        hf_processor_mm_kwargs={},
    )

    assert len(result["prompt_token_ids"]) > 0
    assert not result["mm_placeholders"]


def test_repeated_image_hits_the_processor_cache():
    """Check that mm caching is actually working."""
    model_config = ModelConfig(
        model="llava-hf/llava-onevision-qwen2-0.5b-ov-hf", model_impl="transformers"
    )
    assert model_config.multimodal_config is not None
    model_config.multimodal_config.mm_processor_cache_gb = 4
    mm_processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    cache = MultiModalProcessorOnlyCache(model_config)
    image = ImageAsset("cherry_blossom").pil_image

    def process():
        return mm_processor(
            prompt="<image>\nWhat is this?",
            mm_items=mm_processor.info.parse_mm_data({"image": image}),
            hf_processor_mm_kwargs={},
            cache=cache,
        )

    first, second = process(), process()

    assert cache.make_stats().hits > 0
    assert first["prompt_token_ids"] == second["prompt_token_ids"]
    assert first["mm_hashes"] == second["mm_hashes"]


@pytest.mark.parametrize(
    ("model_id", "prompt"),
    [
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "<image>\nWhat is this?"),
        ("google/gemma-3-4b-it", "<start_of_image> What is this?"),
        ("HuggingFaceTB/SmolVLM-256M-Instruct", "<image>What is this?"),
        ("BAAI/Emu3-Chat-hf", "<image> and more text"),
    ],
)
def test_spliced_prompt_matches_hf_expansion(model_id, prompt):
    """The prompt is tokenized without any multi-modal data and the expansion spliced
    in, so its token ids have to come out the same as the ones the HF processor
    produces itself."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    info = mm_processor.info
    image = ImageAsset("cherry_blossom").pil_image

    hf_ids = info.ctx.call_hf_processor(
        info.get_hf_processor(),
        dict(text=prompt, images=[image]),
        dict(truncation=False),
    )["input_ids"][0].tolist()

    result = mm_processor(
        prompt=prompt,
        mm_items=info.parse_mm_data({"image": image}),
        hf_processor_mm_kwargs={},
    )
    assert result["prompt_token_ids"] == hf_ids


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.23.0"),
    reason="Per-request image processor kwargs need Transformers 5.23",
)
def test_image_rows_counted_with_request_kwargs():
    """Each image's rows are counted with the request's processor kwargs, which here
    resize SmolVLM's images before they are split into tiles."""
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(
            model="HuggingFaceTB/SmolVLM-256M-Instruct", model_impl="transformers"
        )
    )
    image = ImageAsset("cherry_blossom").pil_image
    result = mm_processor(
        prompt="<image><image>",
        mm_items=mm_processor.info.parse_mm_data(
            {"image": [image, image.resize((200, 600))]}
        ),
        hf_processor_mm_kwargs={"size": {"longest_edge": 1024}},
    )

    rows = []
    for item in result["mm_kwargs"]["image"]:
        assert item is not None
        pixel_values = item["pixel_values"].data
        assert isinstance(pixel_values, torch.Tensor)
        rows.append(pixel_values.shape[1])
    assert rows == [5, 3]


@pytest.mark.parametrize(
    ("model_id", "image_sizes", "shapes"),
    [
        # Idefics3 nests the rows of each image under a batch dimension
        (
            "HuggingFaceTB/SmolVLM-256M-Instruct",
            [(100, 120), (130, 100)],
            {"pixel_values": [(1, 17, 3, 512, 512), (1, 17, 3, 512, 512)]},
        ),
        # Granite Docling nests a 2-D mask of its tiles
        pytest.param(
            "ibm-granite/granite-docling-v2-500m",
            [(640, 480), (64, 64)],
            {"pixel_attention_mask": [(1, 13), (1, 1)]},
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.23.0"),
                reason="Granite Docling needs Transformers 5.23",
            ),
        ),
        # Molmo2: one grid per image and one pooling row per image token, beside a
        # row per crop. Two two-crop images make the grids' 4 columns match 4 crops
        pytest.param(
            "allenai/Molmo2-8B",
            [(100, 120), (130, 100)],
            {
                "image_grids": [(4,), (4,)],
                "image_token_pooling": [(392, 4), (392, 4)],
            },
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.0"),
                reason="Molmo2 needs Transformers 5.20",
            ),
        ),
        # One merge size per image
        (
            "vllm/VideoLLaMA3-2B-Image-HF",
            [(640, 480), (64, 64)],
            {"image_merge_sizes": [(), ()]},
        ),
        # One target size per slice of a lone image
        (
            "hf-internal-testing/tiny-processor-minicpmv4_6",
            [(640, 480)],
            {"target_sizes": [(3, 2)]},
        ),
        # Per-prompt fields belong to no image: PaliGemma's labels, ERNIE 4.5 VL MoE's
        # token types
        (
            "google/paligemma-3b-mix-224",
            [(640, 480), (64, 64)],
            {"pixel_values": [(1, 3, 224, 224), (1, 3, 224, 224)]},
        ),
        (
            "hf-internal-testing/tiny-processor-ernie4_5_vl_moe",
            [(640, 480), (64, 64)],
            {"pixel_values": [(192, 48), (196, 48)]},
        ),
    ],
)
def test_per_image_rows_stay_with_their_image(model_id, image_sizes, shapes):
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    image = ImageAsset("cherry_blossom").pil_image
    images = [image.resize(size) for size in image_sizes]
    result = mm_processor(
        prompt=mm_processor.dummy_inputs.get_dummy_text({"image": len(images)}),
        mm_items=mm_processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    items = result["mm_kwargs"].require_data()["image"]
    assert {
        key: [tuple(torch.as_tensor(item[key].data).shape) for item in items]
        for key in shapes
    } == shapes


@pytest.mark.parametrize(
    ("model_id", "modality", "placeholder"),
    [
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "image", "<image>"),
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", "image_embeds", "<image>"),
        (
            "Qwen/Qwen3-VL-2B-Instruct",
            "video",
            "<|vision_start|><|video_pad|><|vision_end|>",
        ),
        ("ibm-granite/granite-speech-3.3-2b", "audio", "<|audio|>"),
    ],
)
def test_placeholder_str(model_id, modality, placeholder):
    """With string content, the chat frontend writes this placeholder into the
    prompt text, so the prompt replacement must find it there."""
    tracker = MultiModalItemTracker(
        ModelConfig(model=model_id, model_impl="transformers", enable_mm_embeds=True)
    )
    assert tracker.add(modality, (None, None)) == placeholder


def test_crops_split_per_image():
    """DeepSeek-OCR-2 crops images larger than a tile, besides the one global view of
    each image that `num_image_patches` counts. Its encoder can't take 0 crops."""
    model_id = "deepseek-community/DeepSeek-OCR-2"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    image = ImageAsset("cherry_blossom").pil_image
    images = [image.resize((300, 200)), image.resize((1600, 900))]
    result = mm_processor(
        prompt=mm_processor.info.get_hf_processor().image_token * 2,
        mm_items=mm_processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )

    small, wide = (item.get_data() for item in result["mm_kwargs"]["image"])
    assert len(wide["pixel_values_local"]) == 2

    model = Mock()
    MultiModalMixin._process_image_input(model, **small)
    assert "pixel_values_local" not in model._process_vision_input.call_args.kwargs
