# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import Mock, patch

import pytest
import torch
import transformers
from packaging.version import Version
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import Mistral3Config, TokenizersBackend
from transformers.models.pixtral import PixtralImageProcessor, PixtralProcessor

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
    encode_mm_kwargs_item,
)
from vllm.model_executor.models.transformers.multimodal import MultiModalMixin
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.renderers.chat_utils import MultiModalItemTracker


def test_mistral3_unpadded_images_keep_layout_after_transport(tmp_path):
    special_tokens = ["<unk>", "[IMG]", "[IMG_BREAK]", "[IMG_END]"]
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel(
                {token: i for i, token in enumerate(special_tokens)}, unk_token="<unk>"
            )
        ),
        unk_token="<unk>",
        additional_special_tokens=special_tokens[1:],
    )
    PixtralProcessor(
        image_processor=PixtralImageProcessor(
            size={"longest_edge": 56}, patch_size={"height": 14, "width": 14}
        ),
        tokenizer=tokenizer,
        patch_size=14,
        spatial_merge_size=2,
    ).save_pretrained(tmp_path)
    Mistral3Config(
        architectures=["Mistral3ForConditionalGeneration"],
        text_config={
            "model_type": "mistral",
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
        },
        vision_config={"model_type": "pixtral", "patch_size": 14},
        image_token_index=1,
        spatial_merge_size=2,
    ).save_pretrained(tmp_path)
    processor = MULTIMODAL_REGISTRY.create_processor(
        ModelConfig(model=str(tmp_path), model_impl="transformers")
    )
    sizes = [(56, 56), (28, 56)]
    images = [Image.new("RGB", size) for size in sizes]
    result = processor(
        prompt="[IMG][IMG]",
        mm_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={},
    )
    assert len(result["mm_kwargs"]["image"]) == len(sizes)
    for item, (width, height) in zip(result["mm_kwargs"]["image"], sizes):
        assert item is not None
        decoded = decode_mm_kwargs_item(encode_mm_kwargs_item(item))
        processor.validate_mm_field_layout("image", decoded)
        assert decoded["pixel_values"].data.shape == (3, height, width)
        torch.testing.assert_close(
            decoded["pixel_values"].data, item["pixel_values"].data
        )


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
