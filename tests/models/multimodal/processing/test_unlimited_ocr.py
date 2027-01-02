# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from PIL import Image

from vllm.config import ModelConfig
from vllm.model_executor.models.unlimited_ocr import UnlimitedOCRProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.platforms import current_platform
from vllm.transformers_utils.processors.deepseek_ocr import calculate_aspect_ratios

from .test_common import _assert_inputs_equal


@pytest.mark.parametrize("overrides, expected", [({}, 128), ({"rswa_window": 0}, None)])
def test_v2_output_window_reaches_runtime_config(overrides, expected):
    """Disabling output eviction must also disable it in the derived runtime config."""
    config = ModelConfig(model="baidu/Unlimited-OCR-2", hf_overrides=overrides)
    assert config.rswa_window == expected
    assert config.hf_text_config.rswa_window == expected


def test_v2_turns_off_requested_extensible_kv_cache(caplog_vllm):
    from vllm.engine.arg_utils import EngineArgs

    config = EngineArgs(
        model="baidu/Unlimited-OCR-2", enable_extensible_kv_cache=True
    ).create_engine_config()

    assert not config.cache_config.enable_extensible_kv_cache
    assert "does not support the extensible KV cache" in caplog_vllm.text


def test_v2_dummy_layers_preserve_dash_configuration():
    """Generic initialization and schema tests must shrink per-layer DASH metadata."""
    from functools import partial

    from tests.models.utils import dummy_hf_overrides

    config = ModelConfig(
        model="baidu/Unlimited-OCR-2",
        hf_overrides=partial(
            dummy_hf_overrides, model_arch="UnlimitedOCR2TextForCausalLM"
        ),
    )
    text = config.hf_text_config
    assert text.num_hidden_layers == 1
    assert text.sparse_attention_config["sparse_attention_freq"] == [1]
    assert text.unlimited_ocr2


def test_v2_base_mode_preserves_page_aspect_ratio():
    config = ModelConfig(
        model="baidu/Unlimited-OCR-2", max_model_len=4096, enforce_eager=True
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    hf_processor = processor.info.get_hf_processor()
    image = Image.new("RGB", (384, 768), "red")
    _, pixels, *_ = hf_processor.tokenize_with_images(
        "<PAGE><image>Multi page parsing.", [image], cropping=False
    )
    # A 1:2 page occupies the middle 512 columns of a 1024-square global view.
    assert pixels.shape == (1, 3, 1024, 1024)
    assert torch.all(pixels[0, 0, :, 256:768] == 1)
    assert torch.all(pixels[0, 1, :, 256:768] == -1)
    assert torch.all(pixels[0, :, :, :256].abs() < 0.01)
    assert torch.all(pixels[0, :, :, 768:].abs() < 0.01)


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("model", ["baidu/Unlimited-OCR", "baidu/Unlimited-OCR-2"])
def test_profiling_tokens_cover_all_crop_grids(model):
    """Every supported crop grid fits the profiled image token budget."""
    config = ModelConfig(
        model=model, max_model_len=8192, limit_mm_per_prompt={"image": 1}
    )
    mm_processor = MULTIMODAL_REGISTRY.create_processor(config)
    assert isinstance(mm_processor.info, UnlimitedOCRProcessingInfo)
    hf_processor = mm_processor.info.get_hf_processor()
    dummy_inputs = mm_processor.get_dummy_mm_inputs({"image": 1})
    budget = dummy_inputs["mm_placeholders"]["image"][0].get_num_embeds()

    for width_tiles, height_tiles in calculate_aspect_ratios(
        max_num=hf_processor.max_crops
    ):
        num_tokens = mm_processor.info.get_num_image_tokens(
            image_width=width_tiles * hf_processor.image_size,
            image_height=height_tiles * hf_processor.image_size,
        )
        assert num_tokens <= budget, (width_tiles, height_tiles, num_tokens, budget)


@pytest.mark.parametrize("model", ["baidu/Unlimited-OCR", "baidu/Unlimited-OCR-2"])
@pytest.mark.parametrize("use_uuid", [False, True])
@pytest.mark.parametrize("use_embeds", [False, True])
def test_image_cache_identity_across_image_counts(
    model: str, use_uuid: bool, use_embeds: bool
):
    config = ModelConfig(
        model=model,
        limit_mm_per_prompt={"image": 3},
        enable_mm_embeds=True,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    tokenizer = processor.info.get_tokenizer()
    images: list[torch.Tensor] | list[Image.Image]
    if use_embeds:
        images = [torch.ones(8, config.get_hidden_size())] * 3
    else:
        images = [
            Image.new("RGB", (1280, 800), color) for color in ("red", "green", "blue")
        ]
    hashes, lengths = [], []
    for count in (1, 2, 3):
        inputs = ProcessorInputs(
            prompt=tokenizer.encode("<image>\n" * count + "Describe."),
            mm_data_items=processor.info.parse_mm_data({"image": images[:count]}),
            mm_uuid_items={"image": [f"image-{i}" for i in range(count)]}
            if use_uuid
            else None,
        )
        if use_embeds:
            hashes.append(processor._get_mm_hashes(inputs)["image"][0])
            continue
        result = processor.apply(inputs, TimingContext(enabled=False))
        hashes.append(result["mm_hashes"]["image"][0])
        lengths.append(result["mm_placeholders"]["image"][0].length)
    assert hashes[1] == hashes[2]
    if not use_embeds and model.endswith("-2"):
        assert lengths[0] == lengths[1] == lengths[2]
        assert lengths[0] > 273
        assert hashes[0] == hashes[1]
    elif use_embeds:
        assert hashes[0] == hashes[1]
        if use_uuid:
            assert hashes[0] == "uuid:image-0"
    else:
        assert lengths[0] > lengths[1] == lengths[2]
        assert hashes[0] != hashes[1]


@pytest.mark.parametrize("kwargs_on_init", [False, True])
def test_image_cache_identity_without_cropping(kwargs_on_init: bool):
    mm_processor_kwargs = {"crop_mode": False}
    config = ModelConfig(
        model="baidu/Unlimited-OCR",
        limit_mm_per_prompt={"image": 2},
        mm_processor_kwargs=mm_processor_kwargs if kwargs_on_init else None,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    images = [Image.new("RGB", (1280, 800), color) for color in ("red", "blue")]
    cache = MultiModalProcessorOnlyCache(config)
    results = []
    for count in (1, 2, 1):
        inputs = ProcessorInputs(
            prompt=processor.info.get_tokenizer().encode("<image>\n" * count),
            mm_data_items=processor.info.parse_mm_data({"image": images[:count]}),
            hf_processor_mm_kwargs={} if kwargs_on_init else mm_processor_kwargs,
            cache=cache,
        )
        results.append(processor.apply(inputs, TimingContext(enabled=False)))
    assert results[0]["mm_hashes"]["image"][0] == results[1]["mm_hashes"]["image"][0]
    assert (
        results[0]["mm_placeholders"]["image"][0].length
        == results[1]["mm_placeholders"]["image"][0].length
    )
    assert results[0]["prompt_token_ids"] == results[2]["prompt_token_ids"]


@pytest.mark.parametrize("model", ["baidu/Unlimited-OCR", "baidu/Unlimited-OCR-2"])
@pytest.mark.parametrize("kwargs", [{"max_crops": 4}, {"crop_mode": False}])
@pytest.mark.parametrize("num_images", [1, 2])
def test_request_crop_kwargs_match_processed_image_tokens(model, kwargs, num_images):
    config = ModelConfig(model=model, limit_mm_per_prompt={"image": 2})
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    images = [Image.new("RGB", (1000, 6000)), Image.new("RGB", (1600, 1200))]
    images = images[:num_images]
    prompt = "<image>\n" * num_images
    hf_processor = processor.info.get_hf_processor(**kwargs)
    expected = hf_processor(prompt=prompt, images=images, **kwargs)["num_image_tokens"]
    cache = MultiModalProcessorOnlyCache(config)
    for _ in range(2):
        inputs = ProcessorInputs(
            prompt=processor.info.get_tokenizer().encode(prompt),
            mm_data_items=processor.info.parse_mm_data({"image": images}),
            hf_processor_mm_kwargs=kwargs,
            cache=cache,
        )
        result = processor.apply(inputs, TimingContext(enabled=False))
        lengths = [p.length for p in result["mm_placeholders"]["image"]]
        assert lengths == expected.tolist()


def test_v2_multi_page_request_uses_processor_cache():
    config = ModelConfig(
        model="baidu/Unlimited-OCR-2",
        limit_mm_per_prompt={"image": 2},
        max_model_len=8192,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    prompt = processor.info.get_tokenizer().encode(
        "<PAGE><image><PAGE><image>Multi page parsing."
    )
    images = [Image.new("RGB", (1920, 1080), color) for color in ("red", "blue")]
    cache = MultiModalProcessorOnlyCache(config)
    results = []
    for data in (images, [None, None]):
        inputs = ProcessorInputs(
            prompt=prompt,
            mm_data_items=processor.info.parse_mm_data({"image": data}),
            mm_uuid_items={"image": ["page-0", "page-1"]},
            cache=cache,
        )
        results.append(processor.apply(inputs, TimingContext(enabled=False)))

    assert results[0]["prompt_token_ids"] == results[1]["prompt_token_ids"]
    assert results[0]["mm_hashes"] == results[1]["mm_hashes"]


def test_v2_partial_cache_hit_matches_uncached_request():
    config = ModelConfig(
        model="baidu/Unlimited-OCR-2",
        limit_mm_per_prompt={"image": 2},
        max_model_len=8192,
    )
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    tokenizer = processor.info.get_tokenizer()
    page_a = Image.new("RGB", (1920, 1080), "red")
    page_b = Image.new("RGB", (768, 1024), "blue")

    def apply(text, data, uuids, cache):
        inputs = ProcessorInputs(
            prompt=tokenizer.encode(text),
            mm_data_items=processor.info.parse_mm_data({"image": data}),
            mm_uuid_items={"image": uuids},
            cache=cache,
        )
        return processor.apply(inputs, TimingContext(enabled=False))

    two_pages = "<PAGE><image><PAGE><image>Multi page parsing."
    expected = apply(two_pages, [page_b, page_a], ["page-b", "page-a"], None)

    cache = MultiModalProcessorOnlyCache(config)
    apply("<PAGE><image>Multi page parsing.", [page_a], ["page-a"], cache)
    actual = apply(two_pages, [page_b, None], ["page-b", "page-a"], cache)

    assert expected["mm_placeholders"]["image"][0].length != (
        expected["mm_placeholders"]["image"][1].length
    )
    _assert_inputs_equal(actual, expected)


def test_v2_gundam_matches_official_wide_page_grid():
    """The checkpoint's 16-crop preset selects 5x3, rather than the v1 7x4 grid."""
    config = ModelConfig(model="baidu/Unlimited-OCR-2", max_model_len=8192)
    processor = MULTIMODAL_REGISTRY.create_processor(config)
    images = [Image.new("RGB", (1920, 1080), color) for color in ("red", "blue")]
    inputs = ProcessorInputs(
        prompt=processor.info.get_tokenizer().encode(
            "<PAGE><image><PAGE><image>Multi page parsing."
        ),
        mm_data_items=processor.info.parse_mm_data({"image": images}),
        hf_processor_mm_kwargs={"crop_mode": True},
    )
    result = processor.apply(inputs, TimingContext(enabled=False))
    assert [p.length for p in result["mm_placeholders"]["image"]] == [1803, 1803]
    assert len(result["prompt_token_ids"]) == 3613


def test_v2_flashinfer_vision_falls_back_without_changing_dash_backend():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    config = EngineArgs(
        model="baidu/Unlimited-OCR-2",
        attention_config={"backend": "FLASHINFER"},
        mm_encoder_attn_backend="FLASHINFER",
    ).create_engine_config()
    assert config.model_config.multimodal_config is not None
    assert config.model_config.multimodal_config.mm_encoder_attn_backend == (
        AttentionBackendEnum.FLASH_ATTN
    )
    assert config.model_config.hf_text_config.unlimited_ocr2_attention_backend == (
        "FLASHINFER"
    )


@pytest.mark.asyncio
async def test_v2_async_rendering_rejects_bad_layout_and_preserves_image_cache():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.exceptions import VLLMValidationError
    from vllm.renderers import renderer_from_config

    config = EngineArgs(
        model="baidu/Unlimited-OCR-2",
        max_model_len=4096,
        mm_processor_kwargs={"crop_mode": False},
    ).create_engine_config()
    renderer = renderer_from_config(config)
    image = Image.new("RGB", (1024, 1024), "white")
    try:
        for text, images in [("Parse.", []), ("<image>Parse.", [image])]:
            prompt = {"prompt_token_ids": renderer.tokenizer.encode(text)}
            if images:
                prompt["multi_modal_data"] = {"image": images}
            with pytest.raises(VLLMValidationError, match="<PAGE><image>"):
                await renderer.process_for_engine_async(prompt, 0)
        prompt = {
            "prompt_token_ids": renderer.get_tokenizer().encode("<PAGE><image>Parse."),
            "multi_modal_data": {"image": [image]},
        }
        first = await renderer.process_for_engine_async(prompt, 0)
        cached = await renderer.process_for_engine_async(prompt, 0)
        # Chat render passes `mm_metadata_only`, which this model renders in full.
        metadata = await renderer.process_for_engine_async(
            prompt, 0, mm_metadata_only=True
        )
        assert first["prompt_token_ids"] == cached["prompt_token_ids"]
        assert metadata["prompt_token_ids"] == first["prompt_token_ids"]
        assert len(first["mm_placeholders"]["image"]) == 1
    finally:
        renderer.shutdown()


def test_v2_rejects_unsupported_runtime_before_loading():
    from vllm.engine.arg_utils import EngineArgs

    with pytest.raises(ValueError, match="does not support quantized weights"):
        EngineArgs(
            model="baidu/Unlimited-OCR-2", quantization="fp8"
        ).create_engine_config()


def test_v2_preprocessed_features_validate_page_layout_at_admission():
    """Pre-rendered scale-out inputs still need admission validation."""
    from copy import deepcopy
    from typing import cast

    from vllm.engine.arg_utils import EngineArgs
    from vllm.exceptions import VLLMValidationError
    from vllm.inputs import MultiModalInput
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine.input_processor import InputProcessor

    config = EngineArgs(
        model="baidu/Unlimited-OCR-2",
        max_model_len=4096,
        mm_processor_kwargs={"crop_mode": False},
    ).create_engine_config()
    processor = InputProcessor(config)
    renderer = processor.renderer
    try:
        rendered = renderer.process_for_engine(
            {
                "prompt_token_ids": renderer.get_tokenizer().encode(
                    "<PAGE><image>Parse."
                ),
                "multi_modal_data": {
                    "image": [Image.new("RGB", (1024, 1024), "white")]
                },
            },
            0,
        )
        assert rendered["type"] == "multimodal"
        rendered = cast(MultiModalInput, rendered)
        # InputProcessor receives already expanded image runs, as scale-out does.
        valid = processor.process_inputs(
            "valid", rendered, SamplingParams(), ("generate",)
        )
        assert valid.prompt_token_ids == rendered["prompt_token_ids"]
        page = config.model_config.hf_config.sparse_attention_config["page_token_id"]
        for ids in (
            [x for x in rendered["prompt_token_ids"] if x != page],
            [page] + rendered["prompt_token_ids"],
        ):
            invalid = deepcopy(rendered)
            invalid["prompt_token_ids"] = ids
            with pytest.raises(VLLMValidationError, match="<PAGE><image>"):
                processor.process_inputs(
                    "invalid", invalid, SamplingParams(), ("generate",)
                )
    finally:
        renderer.shutdown()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="requires ROCm AITER CK")
def test_v2_rocm_defaults_select_aiter_for_dash_and_vision():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    config = EngineArgs(
        model="baidu/Unlimited-OCR-2", enforce_eager=True
    ).create_engine_config()
    assert (
        config.model_config.hf_text_config.unlimited_ocr2_attention_backend
        == "ROCM_AITER_FA"
    )
    assert config.attention_config.backend == AttentionBackendEnum.TRITON_ATTN
    mm_config = config.model_config.multimodal_config
    assert mm_config is not None
    assert mm_config.mm_encoder_attn_backend == AttentionBackendEnum.ROCM_AITER_FA
