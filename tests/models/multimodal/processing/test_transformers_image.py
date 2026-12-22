# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import patch

import numpy as np
import pytest
import torch
import transformers
from packaging.version import Version

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig
from vllm.model_executor.models.transformers.multimodal import _flatten_pixels
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.utils import group_and_batch_mm_items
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


def test_nested_image_fields_split_per_image():
    """Idefics3 returns image fields with a leading batch dimension, putting the rows
    belonging to each image one dimension further in. Slicing the batch dimension
    instead handed the first image every row and the second an empty tensor."""
    model_id = "HuggingFaceTB/SmolVLM-256M-Instruct"
    mm_processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=model_id, model_impl="transformers")
    )
    image = ImageAsset("cherry_blossom").pil_image
    result = mm_processor(
        prompt="<image> and <image>",
        mm_items=mm_processor.info.parse_mm_data({"image": [image, image]}),
        hf_processor_mm_kwargs={},
    )

    items = result["mm_kwargs"]["image"]
    assert len(items) == 2
    for item in items:
        assert item is not None
        pixel_values = item["pixel_values"].data
        num_image_patches = item["num_image_patches"].data
        assert isinstance(pixel_values, torch.Tensor)
        assert isinstance(num_image_patches, torch.Tensor)
        assert pixel_values.shape[1] == int(num_image_patches)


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


def _process_image(image=None, hf_kwargs=None, **config_kwargs):
    config = ModelConfig(model_impl="transformers", dtype="bfloat16", **config_kwargs)
    mm_processor = MULTIMODAL_REGISTRY.create_processor(config)
    if image is None:
        image = ImageAsset("cherry_blossom").pil_image
    result = mm_processor(
        prompt=mm_processor.info.get_placeholder_str("image", 0),
        mm_items=mm_processor.info.parse_mm_data({"image": image}),
        hf_processor_mm_kwargs=hf_kwargs or {},
    )
    return mm_processor.info, result["mm_kwargs"]["image"][0]


@pytest.mark.parametrize(
    ("model_id", "mm_processor_kwargs", "supported"),
    [
        ("tencent/HunyuanOCR", None, True),
        ("llava-hf/llava-onevision-qwen2-0.5b-ov-hf", None, True),
        # The operator's own mean
        ("tencent/HunyuanOCR", {"image_mean": [0.1, 0.2, 0.3]}, False),
        # Pads after normalizing
        ("BAAI/Emu3-Chat-hf", None, False),
        # Returns floats
        ("HuggingFaceTB/SmolVLM-256M-Instruct", None, False),
    ],
)
def test_mm_device_do_normalize(
    default_vllm_config, model_id, mm_processor_kwargs, supported
):
    """Pixels are normalized on the device only if that gives the same values as the
    processor would."""
    kwargs = {"model": model_id, "mm_processor_kwargs": mm_processor_kwargs}
    info, item = _process_image(**kwargs)
    pixel_values = item["pixel_values"].data
    assert info.ctx.get_mm_config().mm_device_do_normalize == supported
    assert (pixel_values.dtype == torch.uint8) == supported
    if supported:
        flat = _flatten_pixels(pixel_values[None])
        input_norm = info.get_input_norms()["image"].forward_native
        normalized = input_norm(flat, torch.bfloat16)
        pixel_values = normalized.view(pixel_values.shape)
    _, expected = _process_image(**kwargs, mm_device_do_normalize=False)
    torch.testing.assert_close(pixel_values, expected["pixel_values"].data)


def test_mm_device_do_normalize_mixed_batch(default_vllm_config):
    """Requests are batched together, so none of them may opt out of normalizing on
    the device."""
    model_id = "tencent/HunyuanOCR"
    image = ImageAsset("cherry_blossom").pil_image
    inputs = [
        (image, {}),
        (image, {"image_mean": [0.1, 0.2, 0.3]}),
        (np.asarray(image, dtype=np.float32), {}),
    ]
    results = [_process_image(*args, model=model_id) for args in inputs]
    ((_, batch),) = group_and_batch_mm_items([item for _, item in results])
    input_norm = results[0][0].get_input_norms()["image"].forward_native
    normalized = input_norm(_flatten_pixels(batch["pixel_values"]), torch.bfloat16)

    for (image, _), actual in zip(inputs, normalized.chunk(len(inputs))):
        _, item = _process_image(image, model=model_id, mm_device_do_normalize=False)
        # Float pixels are rounded to bfloat16 before rather than after normalizing
        expected = item["pixel_values"].data
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)
