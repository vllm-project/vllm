# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import BatchEncoding, LlavaConfig, PreTrainedConfig, TokenizersBackend

from tests.quantization.utils import is_quant_method_supported
from tests.utils import RemoteLaunchRenderServer
from vllm import SamplingParams, envs
from vllm.config import ModelConfig, MultiModalConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptFp8Config,
    ModelOptLinearMethod,
)
from vllm.model_executor.models.nano_nemotron_vl import (
    NanoNemotronVLDummyInputsBuilder,
    NanoNemotronVLImagePixelInputsDynamic,
    NanoNemotronVLMultiModalProcessor,
    NanoNemotronVLVideoPixelInputs,
    NemotronH_Nano_VL_V2,
    _has_vision_final_layernorm,
)
from vllm.multimodal.parse import (
    MultiModalDataItems,
    MultiModalDataParser,
    VideoProcessorItems,
)
from vllm.multimodal.processing.context import profiling_media
from vllm.multimodal.utils import encode_image_url
from vllm.platforms import current_platform
from vllm.transformers_utils.processors import nano_nemotron_vl as nemotron_processors
from vllm.transformers_utils.processors.nano_nemotron_vl import (
    DynamicResolutionImageTiler,
    NanoNemotronVLProcessor,
    _bicubic_resize_and_normalize,
    cvcuda_bicubic_resize,
)

# FusedMMInputNorm runs a Triton kernel on GPU platforms, so its inputs must
# live on the platform's device.
_DEVICE = torch.device(current_platform.device_type)


@pytest.mark.parametrize("do_cpu_normalize", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_nemotron_resized_normalization_matches_reference(
    dtype: torch.dtype, do_cpu_normalize: bool, default_vllm_config
):
    pixels = torch.randint(
        0,
        256,
        (1, 19, 23, 3),
        dtype=torch.uint8,
        generator=torch.Generator().manual_seed(0),
    )
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    output = _bicubic_resize_and_normalize(
        pixels,
        size=(16, 16),
        norm_mean=mean,
        norm_std=std,
        do_cpu_normalize=do_cpu_normalize,
        dtype=dtype,
    )

    if not do_cpu_normalize:
        assert output.dtype == torch.uint8
        model = _uninitialized_model()
        nn.Module.__init__(model)
        model.input_norm = FusedMMInputNorm(
            mean.flatten().tolist(), std.flatten().tolist(), 1.0 / 255.0
        ).to(_DEVICE)
        model.llm_dtype = dtype
        output = model._normalize_pixel_values(output.to(_DEVICE)).cpu()

    resized = torch.nn.functional.interpolate(
        pixels.permute(0, 3, 1, 2).float(),
        size=(16, 16),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    expected = ((resized.float() / 255.0 - mean) / std).to(dtype)
    assert output.dtype == dtype
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.06)
    assert (output.float() - expected.float()).abs().mean() < 0.01


def test_nemotron_dynamic_device_normalization_matches_cpu_reference(
    default_vllm_config,
):
    image_mean = [0.485, 0.456, 0.406]
    image_std = [0.229, 0.224, 0.225]
    shape = (1, 7, 3 * 16 * 16)
    pixels = torch.randint(0, 256, shape, dtype=torch.uint8)

    model = _uninitialized_model()
    nn.Module.__init__(model)
    model.input_norm = FusedMMInputNorm(image_mean, image_std, 1.0 / 255.0).to(_DEVICE)
    model.llm_dtype = torch.bfloat16

    output = model._normalize_pixel_values(pixels.to(_DEVICE)).cpu()
    batch, patches, _ = pixels.shape
    expected = pixels.to(torch.float32).view(batch, patches, 3, -1)
    expected = (
        expected / 255.0 - torch.tensor(image_mean).view(1, 1, 3, 1)
    ) / torch.tensor(image_std).view(1, 1, 3, 1)
    expected = expected.view(shape)

    torch.testing.assert_close(output, expected.to(torch.bfloat16))


def test_nemotron_cpu_normalized_pixels_bypass_input_norm():
    pixels = torch.randn(1, 3, 16, 16)
    model = _uninitialized_model()
    nn.Module.__init__(model)
    model.input_norm = None

    assert model._normalize_pixel_values(pixels) is pixels


@pytest.mark.parametrize("modality", ["image", "video", "dynamic_image"])
def test_nemotron_processor_defers_normalization_to_device(
    modality: str, default_vllm_config
):
    dynamic_image = modality == "dynamic_image"
    config = SimpleNamespace(
        force_image_size=16,
        patch_size=4,
        downsample_ratio=0.5,
        use_thumbnail=False,
        norm_mean=[0.485, 0.456, 0.406],
        norm_std=[0.229, 0.224, 0.225],
        dtype=torch.bfloat16,
        vision_config=SimpleNamespace(
            args={"min_num_patches": 4, "max_num_patches": 16} if dynamic_image else {}
        ),
        sound_config=None,
    )
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])
    common_kwargs = {
        "config": config,
        "tokenizer": tokenizer,
        "max_model_len": 1024,
    }
    cpu_processor = NanoNemotronVLProcessor(**common_kwargs)
    device_kwargs = MultiModalConfig(
        mm_device_do_normalize=True
    ).merge_mm_processor_kwargs({})
    device_processor = NanoNemotronVLProcessor(**common_kwargs, **device_kwargs)

    pixels = np.random.default_rng(0).integers(0, 256, (4, 19, 23, 3), dtype=np.uint8)
    if modality == "image":
        image = Image.fromarray(pixels[0])
        cpu_values = cpu_processor._images_to_pixel_values_lst([image], 1)[0]
        raw_values = device_processor._images_to_pixel_values_lst([image], 1)[0]
    elif modality == "video":
        cpu_values = cpu_processor._videos_to_pixel_values_lst(
            [pixels], dtype=torch.bfloat16
        )[0]
        raw_values = device_processor._videos_to_pixel_values_lst([pixels])[0]
    else:
        params = DynamicResolutionImageTiler.DynamicResolutionParams(
            media=Image.fromarray(pixels[0]),
            num_tiles=1,
            num_embeddings=4,
            patch_size=(4, 4),
        )
        assert cpu_processor.dynamic_tiler is not None
        assert device_processor.dynamic_tiler is not None
        cpu_values = cpu_processor.dynamic_tiler.apply_params(
            params, dtype=torch.bfloat16
        )[0]
        raw_values = device_processor.dynamic_tiler.apply_params(params)[0]

    assert raw_values.dtype == torch.uint8
    assert cpu_values.dtype == torch.bfloat16
    assert raw_values.shape == cpu_values.shape

    # Normalizing on the device hands the encoder the same dtype as the CPU
    # path. Values differ only where the uint8 resize rounds or clips the
    # bicubic overshoot: a few elements by several levels, tiny on average.
    model = _uninitialized_model()
    nn.Module.__init__(model)
    model.input_norm = FusedMMInputNorm(
        config.norm_mean, config.norm_std, 1.0 / 255.0
    ).to(_DEVICE)
    model.llm_dtype = config.dtype
    if dynamic_image:
        cpu_values = DynamicResolutionImageTiler.stack([cpu_values], config.patch_size)
        raw_values = DynamicResolutionImageTiler.stack([raw_values], config.patch_size)
    device_values = model._normalize_pixel_values(raw_values.to(_DEVICE)).cpu()
    assert device_values.dtype == cpu_values.dtype
    assert (device_values.float() - cpu_values.float()).abs().mean() < 0.01


def test_nemotron_processor_rejects_partial_normalization():
    with pytest.raises(
        ValueError, match="requires do_rescale and do_normalize to have the same value"
    ):
        NanoNemotronVLProcessor(
            config=None,
            tokenizer=None,
            max_model_len=1024,
            do_rescale=False,
            do_normalize=True,
        )


def test_nemotron_processor_device_resize_requires_device_normalization():
    with pytest.raises(
        ValueError, match="device_resize requires mm_device_do_normalize"
    ):
        NanoNemotronVLProcessor(
            config=None, tokenizer=None, max_model_len=1024, device_resize=True
        )


class _CharTokenizer:
    """One token per character: enough for the prompt-length bookkeeping."""

    def encode(self, text: str, **kwargs) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int], **kwargs) -> str:
        return "".join(map(chr, ids))

    def __call__(self, text: str | list[str], **kwargs) -> BatchEncoding:
        if isinstance(text, list):
            return BatchEncoding({"input_ids": [self.encode(t) for t in text]})
        return BatchEncoding({"input_ids": self.encode(text)})


@pytest.mark.parametrize("select_token_ids", [True, False])
def test_nemotron_video_repl_embedding_mask(select_token_ids: bool):
    tokenizer = _CharTokenizer()
    img_context_token_ids = [3]
    repl = NanoNemotronVLProcessor.get_video_repl(
        tokens_per_frame=[2],
        frames_indices=[0],
        frame_duration_ms=500,
        tokenizer=tokenizer,
        img_start_token_ids=[1],
        img_end_token_ids=[2],
        img_context_token_ids=img_context_token_ids,
        select_token_ids=select_token_ids,
    )

    if select_token_ids:
        assert repl.is_embed is not None
        assert repl.is_embed(repl.full).tolist() == [
            token_id in img_context_token_ids for token_id in repl.full
        ]
    else:
        assert repl.is_embed is None


_NORM_MEAN = [0.485, 0.456, 0.406]
_NORM_STD = [0.229, 0.224, 0.225]


def _make_processor(
    *, static_tiling: bool = False, use_thumbnail: bool = False, **kwargs
) -> NanoNemotronVLProcessor:
    config = SimpleNamespace(
        force_image_size=16,
        patch_size=4,
        downsample_ratio=0.5,
        use_thumbnail=use_thumbnail,
        norm_mean=_NORM_MEAN,
        norm_std=_NORM_STD,
        dtype=torch.bfloat16,
        vision_config=SimpleNamespace(
            args={} if static_tiling else {"min_num_patches": 4, "max_num_patches": 64},
            # As in the Nemotron 3 Nano Omni checkpoints.
            video_target_num_patches=16,
            video_maintain_aspect_ratio=True,
        ),
        sound_config=None,
    )
    return NanoNemotronVLProcessor(
        config=config, tokenizer=_CharTokenizer(), max_model_len=1024, **kwargs
    )


@pytest.mark.core_model
@pytest.mark.parametrize("do_cpu_normalize", [False, True])
@pytest.mark.parametrize("single_image", [False, True])
def test_static_image_preprocessing_budget(
    do_cpu_normalize: bool,
    single_image: bool,
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
):
    processor = _make_processor(
        static_tiling=True,
        use_thumbnail=True,
        do_rescale=do_cpu_normalize,
        do_normalize=do_cpu_normalize,
    )
    images = [Image.new("RGB", (8, 8)), Image.new("RGB", (16, 8))]
    expected_patches = [1, 3]
    if single_image:
        images = images[1:]
        expected_patches = expected_patches[1:]
    text = "<image>" * len(images)
    dtype = torch.bfloat16 if do_cpu_normalize else torch.uint8
    # One tile for the first image, two tiles and a thumbnail for the second.
    # The outputs coexist with their concatenated copy.
    itemsize = torch.float32.itemsize if do_cpu_normalize else torch.uint8.itemsize
    required_bytes = 2 * sum(expected_patches) * 3 * 16**2 * itemsize
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", required_bytes - 1)
    with pytest.raises(VLLMValidationError, match="VLLM_MAX_MEDIA_PREPROCESSING_BYTES"):
        processor(text=text, images=images, max_num_tiles=2)
    with profiling_media():
        processor(text=text, images=images, max_num_tiles=2)
    with pytest.raises(VLLMValidationError, match="VLLM_MAX_MEDIA_PREPROCESSING_BYTES"):
        processor(text=text, images=images, max_num_tiles=2)

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", required_bytes)
    output = processor(text=text, images=images, max_num_tiles=2)
    assert output["image_num_patches"].tolist() == expected_patches
    assert output["pixel_values_flat"].dtype == dtype


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("static_tiling", "target_pixels"),
    [(True, 2 * 16**2), (False, 32**2 + 8**2)],
    ids=["static", "dynamic"],
)
def test_cpu_image_preprocessing_budget_counts_largest_source(
    static_tiling: bool,
    target_pixels: int,
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
):
    processor = _make_processor(static_tiling=static_tiling)
    images = [Image.new("RGB", (64, 64)), Image.new("RGB", (8, 8))]
    # The source float32 copies are created one at a time.
    budget = (target_pixels + 64**2) * 3 * torch.float32.itemsize
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget - 1)
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(text="<image><image>", images=images, max_num_tiles=1)
    with profiling_media():
        profiled = processor(text="<image><image>", images=images, max_num_tiles=1)

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget)
    output = processor(text="<image><image>", images=images, max_num_tiles=1)
    torch.testing.assert_close(
        output["pixel_values_flat"], profiled["pixel_values_flat"], rtol=0, atol=0
    )


@pytest.mark.core_model
def test_dynamic_uint8_image_budget_counts_resize_temporary(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    processor = _make_processor(do_rescale=False, do_normalize=False)
    image = Image.new("RGB", (48, 64))
    # The 40x24 output may coexist with the source and horizontal resize buffer.
    budget = 3 * (40 * 24 + 64 * 48 + 64 * 24)
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget - 1)
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(text="<image>", images=[image])

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget)
    output = processor(text="<image>", images=[image])
    assert output["imgs_sizes"] == [(40, 24)]
    assert output["pixel_values_flat"].shape == (60, 3 * 4**2)
    assert output["pixel_values_flat"].dtype == torch.uint8


@pytest.mark.core_model
@pytest.mark.parametrize("do_cpu_normalize", [False, True])
def test_dynamic_image_budget_counts_patch_packing(
    do_cpu_normalize: bool,
    monkeypatch: pytest.MonkeyPatch,
    default_vllm_config,
):
    processor = _make_processor(
        do_rescale=do_cpu_normalize, do_normalize=do_cpu_normalize
    )
    images = [Image.new("RGB", (8, 8)) for _ in range(3)]
    text = "<image>" * len(images)
    dtype = torch.bfloat16 if do_cpu_normalize else torch.uint8
    # The resized images, rearranged patches, and packed tensor coexist.
    budget = 3 * len(images) * 8**2 * 3 * dtype.itemsize
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget - 1)
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(text=text, images=images)

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget)
    output = processor(text=text, images=images)
    assert output["image_num_patches"].tolist() == [4, 4, 4]
    assert output["pixel_values_flat"].nbytes == budget // 3


@pytest.mark.core_model
def test_device_resize_image_budget_counts_staged_source_pixels(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    # Only configure the capability here. Actual resizing occurs in the model.
    monkeypatch.setattr(nemotron_processors, "_cvcuda_available", lambda: True)
    processor = _make_processor(
        do_rescale=False, do_normalize=False, device_resize=True
    )
    images = [Image.new("RGB", (96, 96)), Image.new("RGB", (8, 8))]
    budget = 3 * (96**2 + 8**2)
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget - 1)
    with pytest.raises(VLLMValidationError, match="Image preprocessing exceeds"):
        processor(text="<image><image>", images=images)

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_PREPROCESSING_BYTES", budget)
    output = processor(text="<image><image>", images=images)
    assert sum(tensor.nbytes for tensor in output["pixel_values_raw"]) == budget


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("static_tiling", "normalize_on_cpu", "first_image_size", "budget"),
    [(True, False, 8, 2000), (False, False, 8, 650), (False, True, 64, 20_000)],
    ids=["static", "dynamic", "dynamic-cpu-normalize"],
)
def test_render_rejects_over_budget_image_patches(
    tmp_path, static_tiling, normalize_on_cpu, first_image_size, budget
):
    vision_args = {} if static_tiling else {"min_num_patches": 4, "max_num_patches": 64}
    LlavaConfig(
        architectures=["NemotronH_Nano_VL_V2"],
        vision_config={"model_type": "clip_vision_model", "args": vision_args},
        force_image_size=16,
        patch_size=4,
        downsample_ratio=0.5,
        use_thumbnail=False,
        norm_mean=_NORM_MEAN,
        norm_std=_NORM_STD,
    ).save_pretrained(tmp_path)
    image_tokens = ["<img>", "<image>", "</img>"]
    vocab = {token: i for i, token in enumerate(["[UNK]", *image_tokens])}
    TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        additional_special_tokens=image_tokens,
        chat_template="{% for msg in messages %}{{ msg.content }}{% endfor %}",
    ).save_pretrained(tmp_path)
    images = [
        {
            "type": "image_url",
            "image_url": {
                "url": encode_image_url(Image.new("RGB", (size, size), color))
            },
        }
        for size, color in ((first_image_size, "red"), (8, "blue"))
    ]
    model = str(tmp_path)
    args = ["--host", "127.0.0.1", "--dtype", "float32", "--max-model-len", "128"]
    if normalize_on_cpu:
        args.append("--no-mm-device-do-normalize")
    with RemoteLaunchRenderServer(
        model,
        args,
        env_dict={"VLLM_MAX_MEDIA_PREPROCESSING_BYTES": str(budget)},
    ) as server:
        url = server.url_for("v1/chat/completions/render")
        for content, status in ((images, 400), (images[1:], 200)):
            response = httpx.post(
                url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                },
            )
            assert response.status_code == status, response.text[:512]
            if status == 400:
                assert (
                    "VLLM_MAX_MEDIA_PREPROCESSING_BYTES"
                    in response.json()["error"]["message"]
                )


def test_nemotron_processor_keeps_videos_of_different_sizes_apart():
    videos = [
        (np.zeros((2, h, w, 3), dtype=np.uint8), {"fps": 2.0, "frames_indices": [0, 1]})
        for h, w in [(8, 32), (32, 8)]
    ]
    _, inputs = _make_processor()._preprocess_video(["<video><video>"], videos)

    sizes = [tuple(frames.shape[-2:]) for frames in inputs["pixel_values_flat_video"]]
    assert sizes == [(8, 32), (32, 8)]
    assert inputs["video_frame_sizes"].tolist() == [list(size) for size in sizes]


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("vision_fields", "image_processor_values", "expected"),
    [
        pytest.param(
            {},
            (64, False),
            {"video_target_num_patches": 64, "video_maintain_aspect_ratio": False},
            id="explicit-false",
        ),
        pytest.param(
            {"video_target_num_patches": 16, "video_maintain_aspect_ratio": True},
            (64, False),
            {"video_target_num_patches": 16, "video_maintain_aspect_ratio": True},
            id="vision-patch-count",
        ),
        pytest.param(
            {"video_target_img_size": 32, "video_maintain_aspect_ratio": True},
            (64, False),
            {"video_maintain_aspect_ratio": True},
            id="vision-image-size",
        ),
        pytest.param({}, (None, None), {}, id="null-values"),
    ],
)
def test_nemotron_video_frame_size_config_precedence(
    tmp_path, vision_fields, image_processor_values, expected
):
    # Use local metadata to control which sizing fields each file provides.
    hf_config = LlavaConfig(architectures=["NemotronH_Omni_Reasoning_V3"])
    hf_config.vision_config.update(vision_fields)
    hf_config.save_pretrained(tmp_path)
    target_patches, maintain_aspect_ratio = image_processor_values
    image_processor_config = {
        "video_target_num_patches": target_patches,
        "video_maintain_aspect_ratio": maintain_aspect_ratio,
    }
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(image_processor_config)
    )

    config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)

    vision_config = config.hf_config.vision_config
    assert {
        key: getattr(vision_config, key)
        for key in image_processor_config
        if hasattr(vision_config, key)
    } == expected


@pytest.mark.core_model
def test_super_vl_video_frame_size_uses_image_processor_config():
    config = ModelConfig(
        model="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        skip_tokenizer_init=True,
    )

    assert config.hf_config.vision_config.video_target_num_patches == 1024
    assert config.hf_config.vision_config.video_maintain_aspect_ratio is True


@pytest.mark.parametrize(
    ("device_normalize", "cvcuda_available", "device_resize", "expected"),
    [
        (True, True, None, False),  # off by default
        (True, True, True, True),  # opted in
        (True, False, True, "requires CUDA and CV-CUDA"),  # not CUDA, or no CV-CUDA
        (False, True, True, "requires mm_device_do_normalize"),
    ],
)
def test_nemotron_device_resize_is_opt_in(
    device_normalize: bool,
    cvcuda_available: bool,
    device_resize: bool | None,
    expected: bool | str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        nemotron_processors, "_cvcuda_available", lambda: cvcuda_available
    )
    kwargs = MultiModalConfig(
        mm_device_do_normalize=device_normalize
    ).merge_mm_processor_kwargs({})
    if device_resize is not None:
        kwargs["device_resize"] = device_resize
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            _make_processor(**kwargs)
    else:
        assert _make_processor(**kwargs).device_resize is expected


def _preprocess(processor: NanoNemotronVLProcessor, modality: str, sources: list):
    if modality == "image":
        images = [Image.fromarray(source) for source in sources]
        text = ["<image>" * len(images) + " Describe."]
        return processor._preprocess_image(text, images, max_num_tiles=1)
    videos = [
        (source, {"fps": 2.0, "frames_indices": list(range(len(source)))})
        for source in sources
    ]
    return processor._preprocess_video(["<video> Describe."], videos)


def _sources(modality: str) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    shapes = [(37, 53, 3), (90, 20, 3)] if modality == "image" else [(5, 37, 53, 3)]
    return [rng.integers(0, 256, shape, dtype=np.uint8) for shape in shapes]


def test_nemotron_dynamic_cpu_pixels_are_patch_flat(default_vllm_config):
    processor = _make_processor()
    sources = _sources("image")
    _, inputs = _preprocess(processor, "image", sources)

    tiler = processor.dynamic_tiler
    assert tiler is not None
    text_prompt_length = len(
        processor.tokenizer(" Describe.", add_special_tokens=False).input_ids
    )
    params = tiler.compute_params(
        [Image.fromarray(source) for source in sources],
        tiler.max_num_tokens_available(text_prompt_length),
    )
    resized, expected_tokens = tiler.get_image_tensors(params, dtype=processor.dtype)
    expected = DynamicResolutionImageTiler.stack(resized, processor.config.patch_size)[
        0
    ]
    expected_num_patches = [
        (image.shape[-2] // processor.config.patch_size)
        * (image.shape[-1] // processor.config.patch_size)
        for image in resized
    ]

    assert len({image.shape[-2:] for image in resized}) == len(sources)
    assert inputs["imgs_sizes"] == [image.shape[-2:] for image in resized]
    assert inputs["num_tokens_per_image"] == expected_tokens
    assert inputs["image_num_patches"].tolist() == expected_num_patches
    pixels = inputs["pixel_values_flat"]
    assert pixels.shape == (sum(expected_num_patches), 3 * 4 * 4)
    torch.testing.assert_close(pixels, expected, rtol=0, atol=0)

    model = _uninitialized_model()
    model.dynamic_resolution = True
    model.patch_size = processor.config.patch_size
    parsed = model._parse_and_validate_image_input(**inputs)
    assert isinstance(parsed, NanoNemotronVLImagePixelInputsDynamic)
    assert parsed.pixel_values_flat.shape == (1, *expected.shape)
    torch.testing.assert_close(parsed.pixel_values_flat[0], pixels, rtol=0, atol=0)


@pytest.mark.parametrize("modality", ["image", "video"])
def test_nemotron_processor_device_resize_sends_source_pixels(
    modality: str, monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    monkeypatch.setattr(nemotron_processors, "_cvcuda_available", lambda: True)
    device_kwargs = MultiModalConfig(
        mm_device_do_normalize=True
    ).merge_mm_processor_kwargs({})
    sources = _sources(modality)
    text, inputs = _preprocess(
        _make_processor(**device_kwargs, device_resize=False), modality, sources
    )
    raw_text, raw_inputs = _preprocess(
        _make_processor(**device_kwargs, device_resize=True), modality, sources
    )

    # The prompt (and so every token count) and the target sizes are unchanged;
    # the decoded pixels are sent as they are.
    assert raw_text == text
    if modality == "image":
        resized = inputs.pop("pixel_values_flat")
        raw = raw_inputs.pop("pixel_values_raw")
        assert raw_inputs.keys() == inputs.keys()
        assert raw_inputs["imgs_sizes"] == inputs["imgs_sizes"]
        assert raw_inputs["num_tokens_per_image"] == inputs["num_tokens_per_image"]
        torch.testing.assert_close(
            raw_inputs["image_num_patches"], inputs["image_num_patches"]
        )
        assert resized.shape == (
            inputs["image_num_patches"].sum().item(),
            3 * 4 * 4,
        )
    else:
        resized = inputs["pixel_values_flat_video"]
        raw = raw_inputs["pixel_values_raw_video"]
        sizes = raw_inputs["video_frame_sizes"].tolist()
        torch.testing.assert_close(
            raw_inputs["video_num_patches"], inputs["video_num_patches"]
        )
        assert [tuple(size) for size in sizes] == [tuple(r.shape[-2:]) for r in resized]
    for raw_pixels, source in zip(raw, sources, strict=True):
        assert raw_pixels.dtype == torch.uint8
        assert torch.equal(raw_pixels, torch.from_numpy(source))


def test_nemotron_device_resize_profiles_a_real_video_resize(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    monkeypatch.setattr(nemotron_processors, "_cvcuda_available", lambda: True)
    device_kwargs = MultiModalConfig(
        mm_device_do_normalize=True
    ).merge_mm_processor_kwargs({})
    results = {}
    for device_resize in (False, True):
        processor = _make_processor(**device_kwargs, device_resize=device_resize)
        info = SimpleNamespace(
            get_dummy_image_size_and_max_tokens=lambda mm_counts: ((16, 16), 4),
            get_hf_processor=lambda processor=processor: processor,
            supports_video=True,
            get_hf_config=lambda: SimpleNamespace(
                force_image_size=16, patch_size=4, downsample_ratio=0.5
            ),
            get_num_frames_with_most_features=lambda seq_len, mm_counts: 4,
            ctx=SimpleNamespace(
                get_mm_config=lambda: SimpleNamespace(media_io_kwargs={})
            ),
            sound_config=None,
        )
        builder = NanoNemotronVLDummyInputsBuilder(info)
        videos = cast(list, builder.get_dummy_mm_data(64, {"video": 1}, {})["video"])
        results[device_resize] = (
            videos[0][0].shape,
            processor._preprocess_video(["<video>"], videos),
        )

    shape, (text, inputs) = results[False]
    raw_shape, (raw_text, raw_inputs) = results[True]
    # Without device_resize, profiling frames are already at the target size.
    assert tuple(inputs["pixel_values_flat_video"][0].shape[-2:]) == shape[1:3]
    # With it, they are twice the target, so the profile run includes the
    # resize on the device; the prompt and token counts are unchanged.
    assert raw_text == text
    (frame_size,) = raw_inputs["video_frame_sizes"].tolist()
    assert raw_shape[1:3] == (2 * frame_size[0], 2 * frame_size[1])
    assert tuple(frame_size) == shape[1:3]


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CV-CUDA needs CUDA")
@pytest.mark.parametrize("modality", ["image", "video"])
def test_nemotron_device_resize_rounds_fp32_resize_once(
    modality: str, default_vllm_config
):
    pytest.importorskip("cvcuda")
    device_kwargs = MultiModalConfig(
        mm_device_do_normalize=True
    ).merge_mm_processor_kwargs({})
    sources = _sources(modality)
    _, raw_inputs = _preprocess(
        _make_processor(**device_kwargs, device_resize=True), modality, sources
    )

    def fp32_resize_rounded(source: np.ndarray, size) -> torch.Tensor:
        pixels = torch.from_numpy(source).reshape(-1, *source.shape[-3:])
        resized = torch.nn.functional.interpolate(
            pixels.permute(0, 3, 1, 2).float(),
            size=tuple(size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return resized.round().clamp(0, 255).to(torch.uint8)

    model = _uninitialized_model()
    nn.Module.__init__(model)
    model.input_norm = FusedMMInputNorm(_NORM_MEAN, _NORM_STD, 1.0 / 255.0).to(_DEVICE)
    model.patch_size = 4
    model.dynamic_resolution = True
    if modality == "video":
        raw_inputs["frames_indices"] = torch.tensor(raw_inputs["frames_indices"])
    parsed = model._parse_and_validate_multimodal_inputs(**raw_inputs)
    if modality == "image":
        images = parsed["images"]
        assert isinstance(images, NanoNemotronVLImagePixelInputsDynamic)
        pixels = images.pixel_values_flat
        expected = DynamicResolutionImageTiler.stack(
            [
                fp32_resize_rounded(source, size)[0]
                for source, size in zip(sources, raw_inputs["imgs_sizes"])
            ],
            4,
        )
    else:
        videos = parsed["videos"]
        assert isinstance(videos, NanoNemotronVLVideoPixelInputs)
        pixels = videos["pixel_values_flat"]
        expected = fp32_resize_rounded(
            sources[0], raw_inputs["video_frame_sizes"][0].tolist()
        )
        # Chunked uploads give the same pixels as one upload, also without a
        # resize (reformat only).
        frames = raw_inputs["pixel_values_raw_video"][0]
        for size in ((32, 40), tuple(frames.shape[1:3])):
            torch.testing.assert_close(
                cvcuda_bicubic_resize(frames, size, _DEVICE, max_chunk_bytes=1),
                cvcuda_bicubic_resize(frames, size, _DEVICE),
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            cvcuda_bicubic_resize(frames, frames.shape[1:3], _DEVICE).cpu(),
            frames.permute(0, 3, 1, 2),
            rtol=0,
            atol=0,
        )

    # uint8 NCHW, like the CPU path, for FusedMMInputNorm to cast and normalize.
    # CV-CUDA rounds and clips the FP32 resize once: at most one level off it.
    # (torch's uint8 CPU resize can be tens of levels off it on upscales.)
    actual = pixels.cpu()
    assert actual.dtype == torch.uint8
    assert actual.shape == expected.shape
    diff = (actual.int() - expected.int()).abs()
    assert diff.max() <= 1
    assert (diff > 0).float().mean() < 1e-3


def _non_torch_device_bytes() -> int:
    torch.accelerator.synchronize()
    free, total = torch.accelerator.get_memory_info()
    return total - free - torch.accelerator.memory_reserved()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CV-CUDA needs CUDA")
def test_nemotron_device_resize_scratch_memory_stays_flat():
    # CV-CUDA keeps every scratch buffer it allocates and reuses one only for
    # requests no larger than it. Each video in this sweep (128 frames, two
    # pixels taller and wider than the last) needs more scratch than the one
    # before: without the cap and the reserved buffer, each one keeps another
    # ~0.5 GiB of device memory.
    pytest.importorskip("cvcuda")
    frames = torch.randint(0, 256, (128, 716, 716, 3), dtype=torch.uint8)
    cvcuda_bicubic_resize(frames[:, :686, :686].contiguous(), (512, 512), _DEVICE)
    before = _non_torch_device_bytes()
    for side in range(688, 718, 2):
        video = frames[:, :side, :side].contiguous()
        cvcuda_bicubic_resize(video, (512, 512), _DEVICE)
    assert _non_torch_device_bytes() - before < 64 * 1024 * 1024


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CV-CUDA needs CUDA")
def test_nemotron_device_resize_does_not_wait_for_the_gpu():
    # CV-CUDA calls cudaDeviceSynchronize for a tensor whose stream it does not
    # know, which waits for every stream, and cvcuda.clear_cache() waits for
    # the current one. A copy from pageable memory waits for its own stream,
    # so frames in host memory are uploaded on a separate one: a busy current
    # stream (the model's, mid-step) must not hold the caller either.
    pytest.importorskip("cvcuda")
    frames, next_frames = torch.randint(
        0, 256, (2, 8, 360, 640, 3), dtype=torch.uint8
    ).unbind()
    stream, other = torch.cuda.Stream(_DEVICE), torch.cuda.Stream(_DEVICE)
    with torch.cuda.stream(stream):
        expected = cvcuda_bicubic_resize(frames, (224, 384), _DEVICE)
        next_expected = cvcuda_bicubic_resize(next_frames, (224, 384), _DEVICE)
        on_device = frames.to(_DEVICE)
        for busy, video in ((other, frames), (stream, frames), (stream, on_device)):
            torch.accelerator.synchronize()
            with torch.cuda.stream(busy):
                torch.cuda._sleep(1_000_000_000)
            actual = cvcuda_bicubic_resize(video, (224, 384), _DEVICE)
            # The next upload must not reuse the first one's memory while the
            # first resize, queued behind the busy stream, has yet to read it.
            next_actual = cvcuda_bicubic_resize(next_frames, (224, 384), _DEVICE)
            assert not busy.query()
            torch.accelerator.synchronize()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(next_actual, next_expected, rtol=0, atol=0)


def _uninitialized_model() -> NemotronH_Nano_VL_V2:
    return object.__new__(NemotronH_Nano_VL_V2)  # type: ignore[type-abstract]


@pytest.mark.parametrize(
    "pixels_key", ["pixel_values_raw_video", "pixel_values_flat_video"]
)
def test_nemotron_embeds_videos_of_different_sizes_separately(pixels_key: str):
    # Videos that keep their aspect ratio can get different frame sizes, and
    # one encoder batch can hold several of them.
    model = _uninitialized_model()
    nn.Module.__init__(model)
    seen: list[dict] = []

    def record(**kwargs):
        seen.append(kwargs)
        return {}

    model._parse_and_validate_multimodal_inputs = record  # type: ignore[method-assign]
    frames = [
        torch.zeros(2, 4, 8, 3, dtype=torch.uint8),
        torch.zeros(2, 6, 6, 3, dtype=torch.uint8),
    ]
    kwargs = dict(
        **{pixels_key: frames},
        video_frame_sizes=torch.tensor([[32, 64], [48, 48]]),
        video_num_patches=torch.tensor([2, 2]),
        frames_indices=torch.tensor([[0, 1], [0, 1]]),
        frame_duration_ms=torch.tensor([500, 500]),
    )
    model.embed_multimodal(**kwargs)
    assert [k["video_frame_sizes"].tolist() for k in seen] == [[[32, 64]], [[48, 48]]]
    assert all(k[pixels_key][0] is f for k, f in zip(seen, frames))
    assert [k["video_num_patches"].tolist() for k in seen] == [[2], [2]]

    seen.clear()
    same_size = torch.tensor([[32, 64], [32, 64]])
    model.embed_multimodal(**{**kwargs, "video_frame_sizes": same_size})
    assert len(seen) == 1


@pytest.mark.parametrize("input_key", ["image_embeds", "video_embeds"])
def test_precomputed_multimodal_embeddings(input_key: str):
    model = _uninitialized_model()
    embeds = torch.randn(2, 4, 8)

    outputs = model.embed_multimodal(**{input_key: embeds})

    assert len(outputs) == len(embeds)
    assert all(torch.equal(output, embed) for output, embed in zip(outputs, embeds))


class _TextOnlyMultiModalConfig:
    def get_limit_per_prompt(self, modality: str) -> int:
        return 0


class _ImageOnlyMultiModalConfig:
    def get_limit_per_prompt(self, modality: str) -> int:
        return 1 if modality == "image" else 0


class _ModelConfig:
    multimodal_config = _TextOnlyMultiModalConfig()


class _ImageOnlyModelConfig:
    multimodal_config = _ImageOnlyMultiModalConfig()


class _LanguageModel:
    def __init__(self) -> None:
        self.loaded_weights: list[tuple[str, object]] = []

    def load_weights(self, weights):
        self.loaded_weights = list(weights)


class _MissingMultiModalModule:
    def named_parameters(self):
        raise AssertionError("multimodal weights should not be inspected")

    def load_weights(self, weights):
        raise AssertionError("multimodal weights should not be loaded")


class _AdapterModule:
    def named_parameters(self):
        return []


class _VisionModel:
    def __init__(self) -> None:
        self.loaded_weights: list[tuple[str, object]] = []

    def load_weights(self, weights):
        self.loaded_weights = list(weights)


def test_nano_nemotron_vl_skips_multimodal_weights_in_text_only_mode():
    model = _uninitialized_model()
    language_model = _LanguageModel()
    object.__setattr__(model, "model_config", _ModelConfig())
    object.__setattr__(model, "language_model", language_model)
    object.__setattr__(model, "mlp1", _AdapterModule())
    object.__setattr__(model, "vision_model", _MissingMultiModalModule())
    object.__setattr__(model, "vision_final_layernorm", _MissingMultiModalModule())
    object.__setattr__(model, "sound_encoder", None)

    language_weight = torch.tensor(1.0)
    model.load_weights(
        [
            ("language_model.layers.0.weight", language_weight),
            ("mlp1.0.weight", torch.empty(0)),
            ("vision_model.radio_model.encoder.weight", torch.empty(0)),
            ("sound_encoder.encoder.weight", torch.empty(0)),
            ("vision_projector.vision_final_layernorm.weight", torch.empty(0)),
            ("vision_projector.vision_final_layernorm.bias", torch.empty(0)),
        ]
    )

    assert language_model.loaded_weights == [("layers.0.weight", language_weight)]


def test_nano_nemotron_vl_loads_vision_weights_without_sound_encoder():
    model = _uninitialized_model()
    language_model = _LanguageModel()
    vision_model = _VisionModel()
    object.__setattr__(model, "model_config", _ImageOnlyModelConfig())
    object.__setattr__(model, "language_model", language_model)
    object.__setattr__(model, "mlp1", _AdapterModule())
    object.__setattr__(model, "vision_model", vision_model)
    object.__setattr__(model, "vision_final_layernorm", None)
    object.__setattr__(model, "sound_encoder", None)

    language_weight = torch.tensor(1.0)
    vision_weight = torch.tensor([2.0, 3.0])
    model.load_weights(
        [
            ("language_model.layers.0.weight", language_weight),
            ("vision_model.radio_model.encoder.weight", vision_weight),
        ]
    )

    assert language_model.loaded_weights == [("layers.0.weight", language_weight)]
    assert len(vision_model.loaded_weights) == 1
    name, loaded_weight = vision_model.loaded_weights[0]
    assert name == "radio_model.encoder.weight"
    assert isinstance(loaded_weight, torch.Tensor)
    torch.testing.assert_close(loaded_weight, vision_weight)
    assert loaded_weight is not vision_weight


def test_nano_nemotron_vl_requires_sound_encoder_for_sound_weights():
    model = _uninitialized_model()
    language_model = _LanguageModel()
    vision_model = _VisionModel()
    object.__setattr__(model, "model_config", _ImageOnlyModelConfig())
    object.__setattr__(model, "language_model", language_model)
    object.__setattr__(model, "mlp1", _AdapterModule())
    object.__setattr__(model, "vision_model", vision_model)
    object.__setattr__(model, "vision_final_layernorm", None)
    object.__setattr__(model, "sound_encoder", None)

    with pytest.raises(AssertionError):
        model.load_weights([("sound_encoder.encoder.weight", torch.empty(0))])


def _vision_norm_model(use_layernorm=True):
    model = _uninitialized_model()
    torch.nn.Module.__init__(model)
    model.model_config = _ImageOnlyModelConfig()
    model.language_model = _LanguageModel()
    model.vision_model = _VisionModel()
    model.sound_encoder = None
    model.input_norm = None
    model.mlp1 = torch.nn.Identity()
    model.vision_final_layernorm = (
        torch.nn.LayerNorm(4, eps=1e-6, dtype=torch.bfloat16) if use_layernorm else None
    )
    model.patch_size = 2
    model.downsample_ratio = 0.5
    model.ps_version = "v2"
    model.video_temporal_patch_size = 2
    return model


@pytest.mark.parametrize("mode", ["image", "dynamic", "video"])
@pytest.mark.parametrize("use_layernorm", [True, False])
def test_vision_layernorm_is_loaded_and_applied_before_pixel_shuffle(
    mode, use_layernorm
):
    model = _vision_norm_model(use_layernorm)
    weight = torch.tensor([2.0, 3.0, 4.0, 5.0], dtype=torch.bfloat16)
    bias = torch.tensor([0.5, -0.5, 1.0, -1.0], dtype=torch.bfloat16)
    model.load_weights(
        [
            ("vision_projector.vision_final_layernorm.weight", weight),
            ("vision_projector.vision_final_layernorm.bias", bias),
        ]
        if use_layernorm
        else []
    )
    features = torch.arange(16, dtype=torch.bfloat16).reshape(1, 4, 4)
    expected = (
        torch.nn.functional.layer_norm(features, (4,), weight, bias, eps=1e-6)
        if use_layernorm
        else features
    )
    expected = model.pixel_shuffle(expected.reshape(1, 2, 2, 4)).reshape(1, 1, 16)
    model.vision_model = lambda *args, **kwargs: (None, features)
    pixels = torch.zeros(2 if mode == "video" else 1, 3, 4, 4)
    if mode == "dynamic":
        output = model.extract_feature_dynamic(pixels, imgs_sizes=[(4, 4)])
    else:
        output = model.extract_feature(
            pixels, num_frames=2 if mode == "video" else None
        )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("flag", "num_nextn_predict_layers", "expected"),
    [
        ({}, 0, False),
        ({}, 1, True),  # MTP checkpoints (Nemotron Super) always have it
        # The config flag alone, as in the HF model.
        ({"vision_final_layernorm": True}, 0, True),
    ],
)
def test_vision_final_layernorm_follows_config_flag_or_mtp(
    flag, num_nextn_predict_layers, expected
):
    text_config = PreTrainedConfig(num_nextn_predict_layers=num_nextn_predict_layers)
    config = PreTrainedConfig(text_config=text_config, **flag)
    assert _has_vision_final_layernorm(config) is expected


def _make_mm_items_with_video_bytes(
    video_bytes: bytes,
) -> MultiModalDataItems:
    """Build a minimal MultiModalDataItems with one video entry."""
    items = MultiModalDataItems()
    items["video"] = VideoProcessorItems(
        data=[None],
        metadata=[{"original_video_bytes": video_bytes}],
    )
    return items


_RADIO_BLOCK = "vision_model.radio_model.model.blocks.0"


@pytest.mark.core_model
@pytest.mark.parametrize(
    "exclude_modules",
    [
        # nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8
        ["language_model.lm_head", "mlp1*", "sound_encoder*", "vision_model*"],
        # nvidia/NVIDIA-Nemotron-Nano-12B-v2-VL-FP8
        ["model.layers.mlp1*", "model.layers.vision_model*", "lm_head"],
    ],
    ids=["omni", "nano-12b-v2"],
)
def test_checkpoint_names_map_to_vision_modules(exclude_modules):
    """Quantization configs name the RADIO tower in its legacy checkpoint form;
    mapped, they reach the module paths, so the excludes of real FP8
    checkpoints keep the tower and projector unquantized."""
    mapper = NemotronH_Nano_VL_V2.hf_to_vllm_mapper.get_rename_mapper()
    assert mapper.apply_list(
        [f"{_RADIO_BLOCK}.attn.qkv", f"{_RADIO_BLOCK}.attn", f"{_RADIO_BLOCK}.mlp.fc1"]
    ) == [
        "vision_model.encoder.layer.0.attention.qkv",
        "vision_model.encoder.layer.0.attention",
        "vision_model.encoder.layer.0.mlp.fc1",
    ]
    quant_config = ModelOptFp8Config.from_config(
        {"quantization": {"quant_algo": "FP8", "exclude_modules": exclude_modules}}
    )
    quant_config.apply_vllm_mapper(mapper)
    for name in (
        "vision_model.encoder.layer.0.attention.qkv",
        "vision_model.encoder.layer.0.mlp.fc1",
        "mlp1.1",
        "mlp1.3",
    ):
        assert quant_config.is_layer_excluded(name)
    assert not quant_config.is_layer_excluded(
        "language_model.model.layers.0.mixer.in_proj"
    )


@pytest.mark.core_model
@pytest.mark.skipif(
    not (
        is_quant_method_supported("modelopt_mixed")
        and is_quant_method_supported("modelopt")
    ),
    reason="ModelOpt mixed-precision FP8 is not supported on this platform.",
)
def test_quantized_vision_layers_load_from_checkpoint(
    tmp_path, vllm_runner, enable_pickle
):
    """A MIXED_PRECISION recipe that names tower and projector layers loads
    their FP8 checkpoint tensors and runs image generation end to end."""
    recipe = {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "kv_cache_quant_algo": None,
        "quantized_layers": {
            name: {"quant_algo": "FP8"}
            for name in (
                f"{_RADIO_BLOCK}.attn.qkv",
                f"{_RADIO_BLOCK}.mlp.fc1",
                "mlp1.1",
            )
        },
    }
    LlavaConfig(
        architectures=["NemotronH_Nano_VL_V2"],
        vision_config={
            "model_type": "clip_vision_model",
            "patch_size": 16,
            "args": {"model": "vit_small_patch16_224", "cpe_max_size": 224},
        },
        text_config={
            "model_type": "nemotron_h",
            "architectures": ["NemotronHForCausalLM"],
            "dtype": "bfloat16",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "hybrid_override_pattern": "M*",
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "mamba_num_heads": 2,
            "mamba_head_dim": 32,
            "ssm_state_size": 16,
            "n_groups": 1,
            "conv_kernel": 4,
            "use_conv_bias": True,
            "use_bias": False,
            "mamba_hidden_act": "silu",
        },
        force_image_size=224,
        patch_size=16,
        downsample_ratio=0.5,
        use_thumbnail=False,
        template="n5h_5p5_nanov2",
        ps_version="v2",
        image_tag_type="internvl",
        vit_hidden_size=384,
        projector_hidden_size=64,
        norm_mean=_NORM_MEAN,
        norm_std=_NORM_STD,
        quantization_config=recipe,
    ).save_pretrained(tmp_path)
    image_tokens = ["<img>", "<image>", "</img>"]
    vocab = {token: i for i, token in enumerate(["[UNK]", *image_tokens])}
    TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        additional_special_tokens=image_tokens,
    ).save_pretrained(tmp_path)

    gen = torch.Generator().manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * 0.02).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "language_model.backbone.embeddings.weight": rand(128, 64),
        "language_model.backbone.norm_f.weight": torch.ones(64, dtype=torch.bfloat16),
        "language_model.lm_head.weight": rand(128, 64),
        "language_model.backbone.layers.0.norm.weight": torch.ones(
            64, dtype=torch.bfloat16
        ),
        # Mamba: in_proj = [z, x, B, C, dt], conv over [x, B, C].
        "language_model.backbone.layers.0.mixer.in_proj.weight": rand(162, 64),
        "language_model.backbone.layers.0.mixer.conv1d.weight": rand(96, 1, 4),
        "language_model.backbone.layers.0.mixer.conv1d.bias": rand(96),
        "language_model.backbone.layers.0.mixer.A_log": torch.zeros(2),
        "language_model.backbone.layers.0.mixer.D": torch.ones(2),
        "language_model.backbone.layers.0.mixer.dt_bias": torch.zeros(2),
        "language_model.backbone.layers.0.mixer.norm.weight": torch.ones(
            64, dtype=torch.bfloat16
        ),
        "language_model.backbone.layers.0.mixer.out_proj.weight": rand(64, 64),
        "language_model.backbone.layers.1.norm.weight": torch.ones(
            64, dtype=torch.bfloat16
        ),
        "language_model.backbone.layers.1.mixer.q_proj.weight": rand(64, 64),
        "language_model.backbone.layers.1.mixer.k_proj.weight": rand(64, 64),
        "language_model.backbone.layers.1.mixer.v_proj.weight": rand(64, 64),
        "language_model.backbone.layers.1.mixer.o_proj.weight": rand(64, 64),
        "vision_model.radio_model.model.patch_generator.embedder.weight": rand(
            384, 3 * 16 * 16
        ),
        "vision_model.radio_model.model.patch_generator.pos_embed": rand(1, 196, 384),
        "vision_model.radio_model.model.patch_generator.cls_token.token": rand(1, 384),
        "mlp1.0.weight": torch.ones(4 * 384, dtype=torch.bfloat16),
        "mlp1.3.weight": rand(64, 64),
    }
    for i in range(12):
        block = f"vision_model.radio_model.model.blocks.{i}"
        tensors |= {
            f"{block}.norm1.weight": torch.ones(384, dtype=torch.bfloat16),
            f"{block}.norm1.bias": torch.zeros(384, dtype=torch.bfloat16),
            f"{block}.attn.qkv.weight": rand(3 * 384, 384),
            f"{block}.attn.qkv.bias": torch.zeros(3 * 384, dtype=torch.bfloat16),
            f"{block}.attn.proj.weight": rand(384, 384),
            f"{block}.attn.proj.bias": torch.zeros(384, dtype=torch.bfloat16),
            f"{block}.ls1": torch.full((384,), 0.1, dtype=torch.bfloat16),
            f"{block}.norm2.weight": torch.ones(384, dtype=torch.bfloat16),
            f"{block}.norm2.bias": torch.zeros(384, dtype=torch.bfloat16),
            f"{block}.mlp.fc1.weight": rand(1536, 384),
            f"{block}.mlp.fc1.bias": torch.zeros(1536, dtype=torch.bfloat16),
            f"{block}.mlp.fc2.weight": rand(384, 1536),
            f"{block}.mlp.fc2.bias": torch.zeros(384, dtype=torch.bfloat16),
            f"{block}.ls2": torch.full((384,), 0.1, dtype=torch.bfloat16),
        }
    shapes = {
        f"{_RADIO_BLOCK}.attn.qkv": (3 * 384, 384),
        f"{_RADIO_BLOCK}.mlp.fc1": (1536, 384),
        "mlp1.1": (64, 4 * 384),
    }
    expected_fp8: dict[str, torch.Tensor] = {}
    for name, shape in shapes.items():
        q = torch.randint(-4, 5, shape, generator=gen).to(torch.float8_e4m3fn)
        tensors[f"{name}.weight"] = q
        tensors[f"{name}.weight_scale"] = torch.tensor(2.0**-7)
        tensors[f"{name}.input_scale"] = torch.tensor(2.0**-4)
        expected_fp8[name] = q.float() * 2.0**-7
    save_file(tensors, tmp_path / "model.safetensors")

    def check_model(loaded: nn.Module) -> None:
        model = cast(NemotronH_Nano_VL_V2, loaded)
        layer = model.vision_model.encoder.layer[0]
        for name, linear in zip(
            shapes, (layer.attention.qkv, layer.mlp.fc1, model.mlp1[1])
        ):
            assert isinstance(linear.quant_method, ModelOptLinearMethod)
            assert linear.weight.dtype == current_platform.fp8_dtype()
            # Compare dequantized values: backends may transpose the weight or
            # rescale it (FNUZ), but must keep weight * scale.
            weight = linear.weight.float() * linear.weight_scale
            if weight.shape != shapes[name]:
                weight = weight.t()
            assert torch.equal(weight.cpu(), expected_fp8[name])
        for linear in (
            layer.attention.proj,
            model.vision_model.encoder.layer[1].mlp.fc1,
        ):
            assert linear.weight.dtype == torch.bfloat16
        assert isinstance(model.mlp1[3].quant_method, UnquantizedLinearMethod)
        assert model.mlp1[3].weight.dtype == torch.bfloat16

    with vllm_runner(
        str(tmp_path),
        dtype="bfloat16",
        enforce_eager=True,
        enable_flashinfer_autotune=False,
        max_model_len=256,
        max_num_seqs=1,
        kv_cache_memory_bytes=16 << 20,
        gpu_memory_utilization=0.5,
        limit_mm_per_prompt={"image": 1, "video": 0},
        mm_processor_kwargs={"max_num_tiles": 1},
    ) as llm:
        llm.apply_model(check_model)
        _, logprobs = llm.generate(
            ["<image>", "<image>"],
            SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=5),
            images=[
                Image.new("RGB", (224, 224), "red"),
                Image.new("RGB", (224, 224), "blue"),
            ],
            return_logprobs=True,
        )
    assert [len(seq) for seq in logprobs] == [4, 4]
    assert all(
        math.isfinite(lp.logprob)
        for seq in logprobs
        for step in seq
        for lp in step.values()
    )
    first_step = [{tok: lp.logprob for tok, lp in seq[0].items()} for seq in logprobs]
    assert first_step[0] != first_step[1]


def test_extract_audio_from_videos_passes_max_duration():
    """_extract_audio_from_videos must forward VLLM_MAX_AUDIO_DECODE_DURATION_S
    to load_audio_pyav so decompression-bomb audio is rejected."""
    dummy_audio = (np.zeros(16000, dtype=np.float32), 16000.0)
    mm_items = _make_mm_items_with_video_bytes(b"\x00" * 64)

    processor = object.__new__(NanoNemotronVLMultiModalProcessor)
    processor.data_parser = MultiModalDataParser(
        target_sr=dummy_audio[1], target_channels=1
    )

    target = "vllm.model_executor.models.nano_nemotron_vl.load_audio_pyav"
    with patch(target, return_value=dummy_audio) as mock_load:
        processor._extract_audio_from_videos(mm_items)

    mock_load.assert_called_once()
    _, kwargs = mock_load.call_args
    assert kwargs["max_duration_s"] == envs.VLLM_MAX_AUDIO_DECODE_DURATION_S


def test_extract_audio_from_videos_rejects_oversized_audio():
    """When load_audio_pyav raises due to duration limit the video is
    marked as having no audio instead of crashing the server."""
    mm_items = _make_mm_items_with_video_bytes(b"\x00" * 64)

    processor = object.__new__(NanoNemotronVLMultiModalProcessor)

    target = "vllm.model_executor.models.nano_nemotron_vl.load_audio_pyav"
    with patch(
        target,
        side_effect=ValueError("Audio exceeds maximum allowed duration"),
    ):
        _, audio_items, has_audio = processor._extract_audio_from_videos(mm_items)

    assert audio_items == []
    assert has_audio == [False]


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("model", "trust_remote_code"),
    [
        ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16", True),
        ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", False),
    ],
)
@pytest.mark.parametrize(
    ("requested", "expected"), [("auto", "float32"), ("bfloat16", "bfloat16")]
)
def test_omni_mamba_ssm_cache_dtype(
    model: str, trust_remote_code: bool, requested: str, expected: str
):
    """Omni archs get the NemotronH float32 SSM-cache default; explicit wins."""
    vllm_config = EngineArgs(
        model=model,
        trust_remote_code=trust_remote_code,
        mamba_ssm_cache_dtype=requested,
        max_model_len=4096,
    ).create_engine_config()
    assert vllm_config.cache_config.mamba_ssm_cache_dtype == expected


_CG_STUB_VLLM_CFG = cast(
    Any,
    SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=5120),
        model_config=SimpleNamespace(max_model_len=4096),
    ),
)


def _make_cg_stub_model(
    *,
    dynamic_resolution: bool = False,
    mm_device_do_normalize: bool = True,
    video_temporal_patch_size: int = 1,
    video_pruning_rate: float | None = None,
    video_target_num_patches: int | None = None,
    video_target_img_size: int | None = None,
    vision_final_layernorm: bool = False,
    max_num_patches: int | None = 256,
    ps_version: str = "v2",
    attn_backend=None,
    dynamic_fp8: bool = False,
    param_device: str = "meta",
) -> NemotronH_Nano_VL_V2:
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    model = _uninitialized_model()
    nn.Module.__init__(model)
    model.patch_size, model.downsample_ratio, model.ps_version = 16, 0.5, ps_version
    model.num_image_token = 4  # (64 // 16)^2 * 0.5^2
    model.dynamic_resolution = dynamic_resolution
    model.video_temporal_patch_size = video_temporal_patch_size
    model.video_pruning_rate = video_pruning_rate
    model.llm_dtype = torch.bfloat16
    vision_args = (
        {"min_num_patches": 16, "max_num_patches": max_num_patches}
        if dynamic_resolution
        else {}
    )
    model.config = SimpleNamespace(
        force_image_size=64,
        patch_size=16,
        downsample_ratio=0.5,
        text_config=SimpleNamespace(hidden_size=64),
        vision_config=SimpleNamespace(
            args=vision_args,
            video_target_num_patches=video_target_num_patches,
            video_target_img_size=video_target_img_size,
        ),
    )
    model.input_norm = (
        FusedMMInputNorm(_NORM_MEAN, _NORM_STD, 1.0 / 255.0)
        if mm_device_do_normalize
        else None
    )
    vision_model = nn.Module()
    vision_model.embeddings = nn.Module()
    vision_model.embeddings.num_skip, vision_model.embeddings.embed_dim = 4, 32
    vision_model.embeddings.position_embedding = nn.Parameter(
        torch.empty((1, 16, 32), device=param_device, dtype=torch.bfloat16)
    )
    attn = SimpleNamespace(
        attn_backend=attn_backend or AttentionBackendEnum.FLASH_ATTN,
        _fp8_dynamic_scale=dynamic_fp8,
    )
    vision_model.encoder = SimpleNamespace(
        layer=[SimpleNamespace(attention=SimpleNamespace(attn=attn))]
    )
    model.vision_model = vision_model
    model.vision_final_layernorm = (
        nn.LayerNorm(32, device=param_device, dtype=torch.bfloat16)
        if vision_final_layernorm
        else None
    )
    model.mlp1 = nn.Linear(128, 64, device=param_device, dtype=torch.bfloat16)
    return model


def test_nano_nemotron_vl_encoder_cudagraph_config_and_guards(default_vllm_config):
    from vllm.model_executor.models.utils import StageMissingLayer
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    # Static tiling: image + video with tile-multiple min_token_budget (incl. SDPA).
    static = _make_cg_stub_model()
    cfg = static.get_encoder_cudagraph_config()
    assert cfg.modalities == ["image", "video"] and cfg.out_hidden_size == 64
    assert cfg.buffer_keys == ["pixel_values_flat"]
    assert cfg.paths["default"].min_token_budget == 4
    assert cfg.eager_fallback_fast_path and static.get_max_frames_per_video() == 1
    assert _make_cg_stub_model(
        attn_backend=AttentionBackendEnum.TORCH_SDPA
    ).get_encoder_cudagraph_config().modalities == ["image", "video"]

    # Video-only disables: EVS, T>1 temporal compression, custom video frame sizing.
    for kw in (
        {"video_pruning_rate": 0.5},
        {"video_temporal_patch_size": 2},
        {"video_target_num_patches": 16},
        {"video_target_img_size": 64},
    ):
        m = _make_cg_stub_model(**kw)
        assert m.get_encoder_cudagraph_config().modalities == ["image"]
        assert m.get_max_frames_per_video() == 0

    # Dynamic resolution: image-only with packed gather/cu_seqlens buffers.
    dyn = _make_cg_stub_model(dynamic_resolution=True, vision_final_layernorm=True)
    dyn_cfg = dyn.get_encoder_cudagraph_config()
    assert dyn_cfg.modalities == ["image"] and dyn.get_max_frames_per_video() == 0
    assert dyn_cfg.paths["default"].min_token_budget is None
    assert dyn_cfg.buffer_keys == [
        "pixel_values_flat",
        "pos_embeds",
        "input_gather_idx",
        "output_gather_idx",
        "cu_seqlens",
        "max_seqlen",
    ]

    # Full-disable guards: non-capturable backends, dynamic FP8, CPU weights, PP stage.
    for kw in (
        {"dynamic_resolution": True, "attn_backend": AttentionBackendEnum.TORCH_SDPA},
        {"attn_backend": AttentionBackendEnum.FLASHINFER},
        {"dynamic_fp8": True},
        {"param_device": "cpu"},
    ):
        assert _make_cg_stub_model(**kw).get_encoder_cudagraph_config().modalities == []
    missing = _make_cg_stub_model()
    missing.vision_model = StageMissingLayer("vision_tower", missing.vision_model)
    assert missing.get_encoder_cudagraph_config().modalities == []


def test_nano_nemotron_vl_encoder_cudagraph_static_specs_select_and_capture(
    default_vllm_config,
):
    model = _make_cg_stub_model(mm_device_do_normalize=True)
    assert model.get_encoder_cudagraph_budget_range(_CG_STUB_VLLM_CFG) == (4, 4096)

    # Static images: flat tiles + CPU image_num_patches.
    img_pv = torch.arange(3 * 3 * 64 * 64, dtype=torch.uint8).reshape(3, 3, 64, 64)
    img_b = {"pixel_values_flat": img_pv, "image_num_patches": torch.tensor([1, 2])}
    specs = model.get_encoder_cudagraph_item_specs(img_b)
    assert [(s.input_size, s.output_tokens) for s in specs] == [(1, 4), (2, 8)]

    reordered = model.select_encoder_cudagraph_items(img_b, [1, 0])
    assert reordered["image_num_patches"].tolist() == [2, 1]
    torch.testing.assert_close(
        reordered["pixel_values_flat"],
        torch.cat([img_pv[1:3], img_pv[:1]]),
        rtol=0,
        atol=0,
    )
    assert (
        model.get_encoder_cudagraph_item_specs(
            model.select_encoder_cudagraph_items(img_b, [])
        )
        == []
    )

    # Static videos: stacked 5D and ragged list[Tensor].
    vid_5d = {
        "pixel_values_flat_video": torch.zeros((2, 3, 3, 64, 64), dtype=torch.uint8),
        "video_num_patches": torch.tensor([3, 3]),
    }
    assert model.get_input_modality(vid_5d) == "video"
    v_specs = model.get_encoder_cudagraph_item_specs(vid_5d)
    assert [(s.input_size, s.output_tokens) for s in v_specs] == [(3, 12), (3, 12)]
    sel_5d = model.select_encoder_cudagraph_items(vid_5d, [1])
    assert isinstance(sel_5d["pixel_values_flat_video"], list)
    assert model._flatten_static_pixel_values(sel_5d).shape == (3, 3, 64, 64)

    vid_list = {
        "pixel_values_flat_video": [
            torch.ones((1, 3, 64, 64), dtype=torch.uint8),
            torch.full((2, 3, 64, 64), 2, dtype=torch.uint8),
        ],
        "video_num_patches": torch.tensor([1, 2]),
    }
    flat_list = model._flatten_static_pixel_values(
        model.select_encoder_cudagraph_items(vid_list, [1, 0])
    )
    assert flat_list.shape == (3, 3, 64, 64)
    assert flat_list[:2].eq(2).all() and flat_list[2:].eq(1).all()

    for do_norm, exp_dtype in ((True, torch.uint8), (False, torch.bfloat16)):
        cap = _make_cg_stub_model(
            mm_device_do_normalize=do_norm
        ).prepare_encoder_cudagraph_capture_inputs(
            12, 4, 4, torch.device("cpu"), torch.bfloat16
        )
        assert cap.values["pixel_values_flat"].shape == (3, 3, 64, 64)
        assert cap.values["pixel_values_flat"].dtype == exp_dtype


@pytest.mark.parametrize("ps_version", ["v1", "v2"])
def test_nano_nemotron_vl_encoder_cudagraph_dynamic_gather_matches_pixel_shuffle(
    ps_version: str, default_vllm_config
):
    model = _make_cg_stub_model(
        dynamic_resolution=True, max_num_patches=None, ps_version=ps_version
    )
    # min_num_patches=16, r=2 -> min_tokens=4 (also handles max_num_patches=None).
    assert model.get_encoder_cudagraph_budget_range(_CG_STUB_VLLM_CFG) == (4, 4096)

    imgs_sizes = [(32, 64), (64, 32)]  # 2x4=8 patches (2 tok), 4x2=8 patches (2 tok)
    num_skip = model.vision_model.embeddings.num_skip
    in_idx, out_idx, cu_seqlens = model._build_dynamic_gather_metadata(
        imgs_sizes, device=torch.device("cpu")
    )
    assert cu_seqlens.tolist() == [0, 8 + num_skip, 16 + 2 * num_skip]

    # Verify input/output gather match eager CLS insertion + pixel_shuffle_dynamic_res.
    dim = 6
    cls_tok = torch.arange(num_skip * dim, dtype=torch.float32).reshape(num_skip, dim)
    patches = (1000 + torch.arange(16 * dim, dtype=torch.float32)).reshape(16, dim)
    packed = torch.cat([cls_tok, patches]).index_select(0, in_idx)
    torch.testing.assert_close(
        packed,
        torch.cat([cls_tok, patches[:8], cls_tok, patches[8:]]),
        rtol=0,
        atol=0,
    )
    gathered = packed.index_select(0, out_idx).reshape(1, -1, dim * 4)
    expected = model.pixel_shuffle_dynamic_res(
        patches.unsqueeze(0), imgs_sizes=imgs_sizes
    )
    torch.testing.assert_close(gathered, expected, rtol=0, atol=0)

    # Verify capture buffer shapes, CPU max_seqlen, reordering, and empty selection.
    cap = model.prepare_encoder_cudagraph_capture_inputs(
        8, 3, 0, torch.device("cpu"), torch.bfloat16
    )
    vals = cap.values
    assert vals["pixel_values_flat"].shape == (32, 3 * 16 * 16)
    assert vals["pixel_values_flat"].dtype == torch.uint8
    assert vals["pos_embeds"].shape == (32, 32)
    assert vals["input_gather_idx"].shape == (32 + 3 * num_skip,)
    assert vals["output_gather_idx"].shape == (32,)
    assert vals["cu_seqlens"].shape == (4,)
    assert vals["max_seqlen"].device.type == "cpu"
    assert vals["max_seqlen"].item() == 32 + num_skip

    dyn_b = {
        "pixel_values_flat": torch.arange(16 * 3 * 16 * 16, dtype=torch.uint8).reshape(
            16, 3 * 16 * 16
        ),
        "image_num_patches": torch.tensor([8, 8]),
        "imgs_sizes": imgs_sizes,
        "num_tokens_per_image": [2, 2],
    }
    d_specs = model.get_encoder_cudagraph_item_specs(dyn_b)
    assert [(s.input_size, s.output_tokens) for s in d_specs] == [(8, 2), (8, 2)]
    assert model.select_encoder_cudagraph_items(dyn_b, [1, 0])["imgs_sizes"] == [
        (64, 32),
        (32, 64),
    ]
    assert (
        model.get_encoder_cudagraph_item_specs(
            model.select_encoder_cudagraph_items(dyn_b, [])
        )
        == []
    )
