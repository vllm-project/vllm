# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from functools import cache

import pytest
import regex as re
import torch

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig
from vllm.exceptions import VLLMValidationError
from vllm.utils.serial_utils import tensor2base64

from .utils import assert_mm_data_inputs, media_part


@cache
def phi3v_config(**kwargs) -> ModelConfig:
    return ModelConfig(
        "microsoft/Phi-3.5-vision-instruct",
        runner="generate",
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 2},
        **kwargs,
    )


@pytest.mark.parametrize("uuid", [None, "uuid_1"])
def test_parse_chat_messages_single_image(parse_messages, image_url, uuid):
    content = [
        media_part("image_url", {"url": image_url}, uuid),
        {"type": "text", "text": "What's in the image?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\nWhat's in the image?"}
    ]
    assert_mm_data_inputs(mm_data, {"image": 1})
    assert mm_uuids == {"image": [uuid]}


def test_parse_chat_messages_ignores_misplaced_uuid(parse_messages, image_url):
    content = [
        {
            "type": "image_url",
            "image_url": {"url": image_url, "uuid": "uuid_1"},
            "bad_uuid_key": "uuid_1",
        },
        {"type": "text", "text": "What's in the image?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\nWhat's in the image?"}
    ]
    assert_mm_data_inputs(mm_data, {"image": 1})
    assert mm_uuids == {"image": [None]}


@pytest.mark.parametrize(
    ("second_type", "uuids"),
    [
        ("image_url", ["uuid_1", "uuid_2"]),
        ("image_pil", ["uuid_1", "uuid_2"]),
        ("image_pil", [None, "uuid_2"]),
        ("image_pil", [None, None]),
    ],
    ids=["url-uuids", "pil-uuids", "pil-partial-uuids", "pil-no-uuids"],
)
def test_parse_chat_messages_multiple_images(
    parse_messages, image_url, second_type, uuids
):
    values = {
        "image_url": {"url": image_url},
        "image_pil": ImageAsset("cherry_blossom").pil_image,
    }
    content = [
        media_part("image_url", values["image_url"], uuids[0]),
        media_part(second_type, values[second_type], uuids[1]),
        {"type": "text", "text": "Compare these images."},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\n<|image_2|>\nCompare these images."}
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": uuids}


@pytest.mark.parametrize("part_type", ["image_url", "image_pil", "image_embeds"])
def test_parse_chat_messages_empty_image_with_uuid(parse_messages, part_type):
    content = [
        media_part(part_type, None, "uuid_1"),
        {"type": "text", "text": "What's in the image?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}],
        phi3v_config(enable_mm_embeds=part_type == "image_embeds"),
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\nWhat's in the image?"}
    ]
    assert mm_data == {"image": [None]}
    assert mm_uuids == {"image": ["uuid_1"]}


@pytest.mark.parametrize(
    ("first_type", "second_type"),
    [
        ("image_url", "image_url"),
        ("image_url", "image_pil"),
        ("image_embeds", "image_embeds"),
    ],
)
def test_parse_chat_messages_multiple_empty_images_with_uuids(
    parse_messages, first_type, second_type
):
    content = [
        media_part(first_type, None, "uuid_1"),
        media_part(second_type, None, "uuid_2"),
        {"type": "text", "text": "Compare these images."},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}],
        phi3v_config(enable_mm_embeds=first_type == "image_embeds"),
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\n<|image_2|>\nCompare these images."}
    ]
    assert mm_data == {"image": [None, None]}
    assert mm_uuids == {"image": ["uuid_1", "uuid_2"]}


def test_parse_chat_messages_mixed_empty_images_with_uuids(parse_messages, image_url):
    content = [
        media_part("image_url", {"url": image_url}, "uuid_1"),
        media_part("image_url", None, "uuid_2"),
        {"type": "text", "text": "Compare these images."},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\n<|image_2|>\nCompare these images."}
    ]
    assert [image is None for image in mm_data["image"]] == [False, True]
    assert mm_uuids == {"image": ["uuid_1", "uuid_2"]}


def test_parse_chat_messages_multiple_image_embeds(parse_messages):
    model_config = phi3v_config(enable_mm_embeds=True)
    hidden_size = model_config.get_inputs_embeds_size()
    embeds = [torch.randn(256, hidden_size), torch.randn(128, hidden_size)]
    content = [
        *(media_part("image_embeds", tensor2base64(embed)) for embed in embeds),
        {"type": "text", "text": "Compare these images."},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], model_config
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\n<|image_2|>\nCompare these images."}
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert all(map(torch.equal, mm_data["image"], embeds))
    assert mm_uuids == {"image": [None, None]}


def test_parse_chat_messages_empty_dict_image_embeds(parse_messages):
    content = [
        media_part("image_embeds", {}),
        {"type": "text", "text": "What's in the image?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config(enable_mm_embeds=True)
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\nWhat's in the image?"}
    ]
    assert mm_data == {"image": {}}
    assert mm_uuids == {"image": [None]}


@pytest.mark.parametrize(
    ("text", "expected_content"),
    [
        ("Compare <|image_1|> to <|image_2|>.", "Compare <|image_1|> to <|image_2|>."),
        ("Compare <|image_1|> to it.", "<|image_2|>\nCompare <|image_1|> to it."),
    ],
    ids=["all", "one"],
)
def test_parse_chat_messages_placeholder_already_in_prompt(
    parse_messages, image_url, text, expected_content
):
    image = media_part("image_url", {"url": image_url})
    content = [image, image, {"type": "text", "text": text}]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [{"role": "user", "content": expected_content}]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": [None, None]}


@pytest.mark.parametrize("uuid", [None, "uuid_1"])
def test_parse_chat_messages_images_across_messages(parse_messages, image_url, uuid):
    image = media_part("image_url", {"url": image_url}, uuid)
    messages = [
        {
            "role": "user",
            "content": [image, {"type": "text", "text": "What's in this image?"}],
        },
        {"role": "assistant", "content": "Some stuff."},
        {
            "role": "user",
            "content": [image, {"type": "text", "text": "What about this one?"}],
        },
    ]

    conversation, mm_data, mm_uuids = parse_messages(messages, phi3v_config())

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\nWhat's in this image?"},
        {"role": "assistant", "content": "Some stuff."},
        {"role": "user", "content": "<|image_2|>\nWhat about this one?"},
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": [uuid, uuid]}


def test_parse_chat_messages_openai_format_text_only(parse_messages):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "What's in this text?"}]},
        {"role": "assistant", "content": "Some stuff."},
        {"role": "user", "content": "What about this one?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        messages, phi3v_config(), content_format="openai"
    )

    assert conversation == [
        {"role": "user", "content": [{"type": "text", "text": "What's in this text?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Some stuff."}]},
        {"role": "user", "content": [{"type": "text", "text": "What about this one?"}]},
    ]
    assert mm_data is None
    assert mm_uuids is None


def test_parse_chat_messages_openai_format_image_url(parse_messages, image_url):
    content = [
        media_part("image_url", {"url": image_url}),
        {"type": "text", "text": "What's in the image?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config(), content_format="openai"
    )

    assert conversation == [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "What's in the image?"},
            ],
        }
    ]
    assert_mm_data_inputs(mm_data, {"image": 1})
    assert mm_uuids == {"image": [None]}


def test_parse_chat_messages_rejects_too_many_images_in_one_message(
    parse_messages, image_url
):
    image = media_part("image_url", {"url": image_url})
    content = [image, image, image, {"type": "text", "text": "Compare these images."}]

    with pytest.raises(VLLMValidationError, match="At most"):
        parse_messages([{"role": "user", "content": content}], phi3v_config())


def test_parse_chat_messages_rejects_too_many_images_across_messages(
    parse_messages, image_url
):
    image = media_part("image_url", {"url": image_url})
    messages = [
        {
            "role": "user",
            "content": [image, {"type": "text", "text": "What's in this image?"}],
        },
        {"role": "assistant", "content": "Some stuff."},
        {
            "role": "user",
            "content": [
                image,
                image,
                {"type": "text", "text": "What about these two?"},
            ],
        },
    ]

    with pytest.raises(VLLMValidationError, match="At most"):
        parse_messages(messages, phi3v_config())


def test_parse_chat_messages_parts_without_type(parse_messages, image_url):
    content = [
        "Compare these images.",
        {"image_url": image_url},
        {"image_url": image_url},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config()
    )

    assert conversation == [
        {"role": "user", "content": "<|image_1|>\n<|image_2|>\nCompare these images."}
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": [None, None]}


@pytest.mark.parametrize("uuid", [None, "uuid_1"])
def test_parse_chat_messages_interleaved_images(parse_messages, image_url, uuid):
    image = media_part("image_url", {"url": image_url}, uuid)
    content = [
        {"type": "text", "text": "Compare"},
        image,
        {"type": "text", "text": "to"},
        image,
        {"type": "text", "text": "What differs?"},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        [{"role": "user", "content": content}], phi3v_config(interleave_mm_strings=True)
    )

    assert conversation == [
        {
            "role": "user",
            "content": "Compare\n<|image_1|>\nto\n<|image_2|>\nWhat differs?",
        }
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": [uuid, uuid]}


@pytest.mark.parametrize("uuid", [None, "uuid_1"])
def test_parse_chat_messages_interleaved_images_across_messages(
    parse_messages, image_url, uuid
):
    image = media_part("image_url", {"url": image_url}, uuid)
    question = {"type": "text", "text": "What's on this image?"}
    messages = [
        {
            "role": "user",
            "content": [question, image, {"type": "text", "text": "Be accurate."}],
        },
        {"role": "assistant", "content": "Some stuff."},
        {"role": "user", "content": [question, image]},
    ]

    conversation, mm_data, mm_uuids = parse_messages(
        messages, phi3v_config(interleave_mm_strings=True)
    )

    assert conversation == [
        {
            "role": "user",
            "content": "What's on this image?\n<|image_1|>\nBe accurate.",
        },
        {"role": "assistant", "content": "Some stuff."},
        {"role": "user", "content": "What's on this image?\n<|image_2|>"},
    ]
    assert_mm_data_inputs(mm_data, {"image": 2})
    assert mm_uuids == {"image": [uuid, uuid]}


@pytest.mark.parametrize(
    ("image_count", "text", "extra_placeholder"),
    [
        # The parser's own marker for an interleaved image, typed by a user
        (1, "<##IMAGE##>", "<##IMAGE##>"),
        (2, "Compare\n<|image_1|>\nto\n<|image_2|>", "<|image_1|>"),
    ],
    ids=["internal_sentinel", "model_placeholder"],
)
def test_parse_chat_messages_interleave_rejects_extra_placeholders(
    parse_messages, image_url, image_count, text, extra_placeholder
):
    images = [media_part("image_url", {"url": image_url})] * image_count
    content = [*images, {"type": "text", "text": text}]
    error = (
        f"Found more '{extra_placeholder}' placeholders in input prompt than "
        "actual multimodal data items."
    )

    with pytest.raises(VLLMValidationError, match=re.escape(error)):
        parse_messages(
            [{"role": "user", "content": content}],
            phi3v_config(interleave_mm_strings=True),
        )
