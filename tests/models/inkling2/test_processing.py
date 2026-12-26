# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 image preprocessing and placeholder expansion."""

import io
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import vllm.envs as envs
from vllm.config.multimodal import MultiModalConfig
from vllm.models.inkling2.processing import (
    IMAGE_MARKER_ID,
    IMAGE_PAD_ID,
    Inkling2DummyInputsBuilder,
    Inkling2ImageProcessor,
    Inkling2MultiModalProcessor,
    Inkling2ProcessingInfo,
)
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.media import ImageMediaIO, MediaWithBytes
from vllm.multimodal.processing import (
    InputProcessingContext,
    ProcessorInputs,
    TimingContext,
)


def _raw(pixels) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pixels, dtype=np.float32)).bfloat16()


def _png(image: Image.Image, **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **kwargs)
    return buffer.getvalue()


@pytest.fixture
def processor() -> Inkling2MultiModalProcessor:
    mm_config = MultiModalConfig()
    model_config = SimpleNamespace(
        model="inkling2",
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
    )
    info = Inkling2ProcessingInfo(InputProcessingContext(model_config, None))
    return Inkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))


def test_grid_covers_image_without_extra_column():
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, (39, 41, 3), dtype=np.uint8)
    out = Inkling2ImageProcessor().preprocess([Image.fromarray(pixels)])

    assert out["vision_grid_thw"].tolist() == [[1, 1, 2]]
    patches = out["vision_pixels"]
    assert patches.dtype == torch.bfloat16
    assert patches.shape == (2, 40, 40, 3)
    # Row-major cells of raw values; pixels beyond the image are -1.
    assert torch.equal(patches[0, :39], _raw(pixels[:, :40]))
    assert torch.equal(patches[1, :39, :1], _raw(pixels[:, 40:]))
    assert (patches[1, :, 1:] == -1).all()
    assert (patches[:, 39] == -1).all()


def test_transparency_composited_on_checkerboard():
    rgba = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba[0, 0] = (10, 20, 30, 255)
    image = Image.fromarray(rgba, "RGBA")
    expected = np.where(
        (np.arange(16)[None, :] // 8 + np.arange(16)[:, None] // 8) % 2 == 0, 204, 153
    )
    expected = np.repeat(expected[:, :, None], 3, axis=2)
    expected[0, 0] = (10, 20, 30)

    encoded = _png(image)
    processor = Inkling2ImageProcessor()
    loaded = ImageMediaIO(image_mode=None).load_bytes(encoded)
    for image_input in (image, encoded, loaded):
        patches = processor.preprocess([image_input])["vision_pixels"]
        assert torch.equal(patches[0, :16, :16], _raw(expected))


def _process_images(processor, images, cache=None):
    inputs = ProcessorInputs(
        prompt=[IMAGE_MARKER_ID] * len(images),
        mm_data_items=processor.info.parse_mm_data({"image": images}),
        cache=cache,
    )
    result = processor.apply(inputs, TimingContext(enabled=False))
    return result["mm_kwargs"].get_data()


def test_uncached_preprocessing_uses_loaded_pixels(processor):
    encoded = _png(Image.new("RGBA", (2, 2), (0, 0, 0, 0)))
    image = ImageMediaIO(rgba_background_color=(10, 20, 30)).load_bytes(encoded)
    patches = _process_images(processor, [image])["vision_pixels"]
    assert torch.equal(patches[0, :2, :2], _raw(np.asarray(image.media)))


def test_premultiplied_grayscale_transparency(processor):
    image = Image.new("LA", (8, 8), (0, 0))
    image.putpixel((1, 0), (50, 255))
    loaded = ImageMediaIO(image_mode="La").load_bytes(_png(image))
    patches = _process_images(processor, [loaded])["vision_pixels"]
    assert patches[0, 0, :2].tolist() == [[204] * 3, [50] * 3]


def test_preprocessing_uses_oriented_rgb_tensor():
    image = Image.fromarray(np.arange(24, dtype=np.uint8).reshape(4, 2, 3))
    exif = Image.Exif()
    exif[0x0112] = 6
    encoded = _png(image, exif=exif.tobytes())
    pixels = np.array(image.transpose(Image.Transpose.ROTATE_270))
    loaded = MediaWithBytes(
        torch.from_numpy(pixels).permute(2, 0, 1), encoded, channels_first=True
    )
    patches = Inkling2ImageProcessor().preprocess([loaded])["vision_pixels"]

    assert torch.equal(patches[0, :2, :4], _raw(pixels))


@pytest.mark.parametrize("shape", [(8, 9, 3), (8, 9, 4), (41, 3, 3)])
def test_preprocessing_preserves_tensor_layout(shape):
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = Image.fromarray(pixels)
    processor = Inkling2ImageProcessor()
    expected = processor.preprocess([image])
    hwc = torch.from_numpy(pixels)
    chw = hwc.permute(2, 0, 1)
    for item in (hwc, chw, chw.contiguous(), MediaWithBytes(chw, _png(image))):
        actual = processor.preprocess([item])
        assert torch.equal(actual["vision_grid_thw"], expected["vision_grid_thw"])
        assert torch.equal(actual["vision_pixels"], expected["vision_pixels"])


@pytest.mark.parametrize(
    "dtype, value, expected",
    [(np.float32, 1.0, 1), (np.float32, 0.5, 127), (np.float64, 1 - 1e-8, 255)],
)
def test_direct_float_scaling(processor, dtype, value, expected):
    pixels = np.full((8, 9, 3), value, dtype=dtype)
    for image in (pixels, torch.from_numpy(pixels)):
        patches = _process_images(processor, [image])["vision_pixels"]
        assert patches[0, 0, 0].tolist() == [expected] * 3


def test_ambiguous_direct_float_alpha_requires_layout(processor):
    pixels = torch.zeros((41, 2, 4), dtype=torch.float32)
    for data in (pixels, pixels.movedim(-1, 0)):
        with pytest.raises(ValueError, match="Unable to infer channel dimension"):
            _process_images(processor, [data])


@pytest.mark.parametrize("channels", [2, 4])
def test_direct_alpha_layouts_use_the_same_background(processor, channels):
    pixels = torch.zeros((8, 9, channels), dtype=torch.uint8)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for data in (pixels, pixels.movedim(-1, 0)):
        for item in (data, data.numpy()):
            for mode in (None, cache):
                result = _process_images(processor, [item], mode)
                assert result["vision_pixels"][0, 0, 0].tolist() == [255] * 3


def test_rgb_cache_key_preserves_exif_uuid(processor):
    images = [Image.new("RGB", (8, 8), color) for color in ("black", "white", "white")]
    for image, value in zip(images, (1, 1, 2)):
        image.getexif()[Image.ExifTags.Base.ImageID] = uuid.UUID(int=value)
    inputs = ProcessorInputs(
        prompt=[IMAGE_MARKER_ID] * len(images),
        mm_data_items=processor.info.parse_mm_data({"image": images}),
    )
    a, b, c = inputs.get_mm_hashes("inkling2", "blake3")["image"]
    assert a == b and b != c


def test_rgb_cache_key_matches_across_backends(processor):
    pixels = torch.arange(8 * 9 * 3, dtype=torch.uint8).reshape(8, 9, 3)
    encoded = _png(Image.fromarray(pixels.numpy()))
    pil = ImageMediaIO().load_bytes(encoded)
    chw = MediaWithBytes(pixels.movedim(-1, 0), encoded, channels_first=True)
    inputs = ProcessorInputs(
        prompt=[IMAGE_MARKER_ID] * 2,
        mm_data_items=processor.info.parse_mm_data({"image": [pil, chw]}),
    )
    first, second = inputs.get_mm_hashes("inkling2", "blake3")["image"]
    assert first == second


def test_native_cmyk_palette(processor):
    image = Image.new("P", (8, 8), 1)
    image.putpalette([7, 100, 150, 240] * 20, "CMYK")
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for mode in (None, cache, cache):
        patches = _process_images(processor, [image], mode)["vision_pixels"]
        assert torch.equal(patches[0, :8, :8], _raw(image.convert("RGB")))


@pytest.mark.parametrize("alpha", [None, 1, bytes(2)])
def test_serialized_empty_palette(processor, alpha):
    image = Image.new("P", (8, 8), 1)
    if alpha is not None:
        image.info["transparency"] = alpha
    restored = Image.Image()
    restored.__setstate__(image.__getstate__())
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for mode in (None, cache):
        patches = _process_images(processor, [restored], mode)["vision_pixels"]
        assert patches[0, 0, 0].tolist() == [0 if alpha is None else 204] * 3


def test_cache_key_preserves_serialized_palette(processor):
    image = Image.new("P", (8, 8), 1)
    image.putpalette(bytes(24))
    loaded = ImageMediaIO(image_mode=None).load_bytes(_png(image, transparency=0))
    assert isinstance(loaded.media, Image.Image)
    restored = Image.Image()
    restored.__setstate__(loaded.media.__getstate__())
    images = [loaded, MediaWithBytes(restored, loaded.original_bytes)]
    inputs = ProcessorInputs(
        prompt=[IMAGE_MARKER_ID] * 2,
        mm_data_items=processor.info.parse_mm_data({"image": images}),
    )
    a, b = inputs.get_mm_hashes("inkling2", "blake3")["image"]
    assert a == b


def test_numpy_palette_key(processor):
    image = Image.new("P", (8, 8), 1)
    image.putpalette(bytes(24))
    loaded = ImageMediaIO(image_mode=None).load_bytes(_png(image, transparency=1))
    assert isinstance(loaded.media, Image.Image)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for key, mode in ((1, cache), (np.uint8(1), cache), (np.uint8(1), None)):
        loaded.media.info["transparency"] = key
        result = _process_images(processor, [loaded], mode)
        assert result["vision_pixels"][0, 0, 0].tolist() == [204] * 3


def test_cache_preserves_palette_transparency(processor):
    image = Image.new("P", (8, 8), 1)
    image.putpalette(bytes(24))
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for transparency, expected in ((0, 0), (bytes(8), 204)):
        encoded = _png(image, transparency=transparency)
        loaded = ImageMediaIO(image_mode=None).load_bytes(encoded)
        result = _process_images(processor, [loaded], cache)
        assert result["vision_pixels"][0, 0, 0].tolist() == [expected] * 3


@pytest.mark.parametrize("mode", ["1", "L", "I", "I;16"])
def test_numpy_grayscale_transparency(processor, mode):
    image = Image.new(mode, (8, 8), 0)
    image.info["transparency"] = np.uint8(0)
    patches = _process_images(processor, [image])["vision_pixels"]
    assert patches[0, 0, 0].tolist() == [204] * 3


@pytest.mark.parametrize("convert", [False, True])
@pytest.mark.parametrize("fmt", ["TGA", "PNG"])
def test_palette_conversion_preserves_source_alpha(processor, convert, fmt):
    image = Image.new("P", (8, 8), 1)
    if fmt == "PNG":
        image.putpalette(bytes(24))
    buffer = io.BytesIO()
    image.save(buffer, fmt)
    loader = ImageMediaIO(image_mode=None)
    loaded = loader.load_bytes(buffer.getvalue())
    assert isinstance(loaded.media, Image.Image)
    loaded.media.info["transparency"] = 1
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    first = _process_images(processor, [loaded], cache)
    assert first["vision_pixels"][0, 0, 0].tolist() == [204] * 3
    if convert:
        loaded.media.convert("RGBA")
    loaded.media.info["transparency"] = 0
    fresh = loader.load_bytes(buffer.getvalue())
    assert isinstance(fresh.media, Image.Image)
    fresh.media.info["transparency"] = 0
    for item in (loaded, fresh):
        result = _process_images(processor, [item], cache)
        uncached = _process_images(processor, [item])
        assert torch.equal(result["vision_pixels"], uncached["vision_pixels"])
        if not convert or item is fresh:
            assert result["vision_pixels"][0, 0, 0].tolist() == [0] * 3


def test_cache_uses_current_image_pixels(processor):
    image = ImageMediaIO().load_bytes(_png(Image.new("RGB", (81, 50))))
    assert isinstance(image.media, Image.Image)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    initial = _process_images(processor, [image], cache)
    assert initial["vision_grid_thw"].tolist() == [[1, 2, 3]]
    image.media.thumbnail((20, 20))
    resized = _process_images(processor, [image], cache)
    assert resized["vision_grid_thw"].tolist() == [[1, 1, 1]]
    image.media.putpixel((0, 0), (12, 34, 56))
    edited = _process_images(processor, [image], cache)
    assert edited["vision_pixels"][0, 0, 0].tolist() == [12, 34, 56]


def test_cache_preserves_decoded_orientation(processor):
    pixels = torch.zeros((3, 41, 8), dtype=torch.uint8)
    image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
    exif = Image.Exif()
    exif[0x0112] = 6
    encoded = _png(image, exif=exif.tobytes())
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for item, grid in (
        (ImageMediaIO().load_bytes(encoded), [1, 1, 2]),
        (MediaWithBytes(image, encoded), [1, 2, 1]),
        (MediaWithBytes(pixels, encoded, channels_first=True), [1, 2, 1]),
    ):
        result = _process_images(processor, [item], cache)
        assert result["vision_grid_thw"].tolist() == [grid]


def test_cache_preserves_decoded_transparency(processor):
    color = (1, 1, 1)
    encoded = _png(Image.new("RGB", (8, 8), color), transparency=color)
    loaded = ImageMediaIO(image_mode=None).load_bytes(encoded)
    array = np.array(loaded.media)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for item, expected in (
        (loaded, [204, 204, 204]),
        (MediaWithBytes(array, encoded), [1, 1, 1]),
        (MediaWithBytes(torch.from_numpy(array), encoded), [1, 1, 1]),
        (
            MediaWithBytes(
                torch.from_numpy(array).permute(2, 0, 1), encoded, channels_first=True
            ),
            [1, 1, 1],
        ),
    ):
        result = _process_images(processor, [item], cache)
        assert result["vision_pixels"][0, 0, 0].tolist() == expected


@pytest.mark.parametrize("as_tensor", [False, True])
def test_wrapped_numpy_layout_survives_cache(processor, as_tensor):
    pixels = np.zeros((3, 41, 3), dtype=np.uint8)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for first in (False, True):
        image = Image.fromarray(pixels.transpose(1, 2, 0) if first else pixels)
        encoded = _png(image, compress_level=0)
        media = torch.from_numpy(pixels) if as_tensor else pixels
        wrapped = MediaWithBytes(media, encoded, channels_first=first)
        grid = _process_images(processor, [wrapped], cache)["vision_grid_thw"]
        assert grid.tolist() == ([[1, 2, 1]] if first else [[1, 1, 2]])


@pytest.mark.parametrize("width", [1, 2, 4])
def test_legacy_rgb_conversion_preserves_narrow_layout(processor, width):
    image = Image.new("L", (width, 41), 50)
    pixels = torch.full((3, 41, width), 50, dtype=torch.uint8)
    loaded = MediaWithBytes.__new__(MediaWithBytes)
    loaded.__setstate__(
        {
            "media": pixels,
            "original_bytes": _png(image),
            "io_config": {"image_mode": "RGB"},
        }
    )
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for mode in (None, cache):
        result = _process_images(processor, [loaded], mode)
        assert result["vision_grid_thw"].tolist() == [[1, 2, 1]]
        assert result["vision_pixels"][1, 0, 0].tolist() == [50] * 3


@pytest.mark.parametrize("layout", ["torchcodec", "contiguous", "hwc", "normalized"])
def test_preprocessing_preserves_legacy_layout(layout):
    chw = layout in ("torchcodec", "contiguous")
    shape = (41, 3, 3) if chw else (3, 41, 4)
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = Image.fromarray(pixels)
    tensor = torch.from_numpy(pixels)
    if chw:
        tensor = tensor.permute(2, 0, 1)
        if layout == "contiguous":
            tensor = tensor.contiguous()
    elif layout == "normalized":
        tensor = tensor.float() / 255
    loaded = MediaWithBytes.__new__(MediaWithBytes)
    loaded.__setstate__(
        {
            "media": tensor,
            "original_bytes": _png(image),
            "io_config": None,
        }
    )
    processor = Inkling2ImageProcessor()
    result = processor.preprocess([loaded])
    expected = processor.preprocess([image])
    assert torch.equal(result["vision_grid_thw"], expected["vision_grid_thw"])
    assert torch.equal(result["vision_pixels"], expected["vision_pixels"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("channels", [3, 4])
def test_preprocessing_uses_normalized_binary_chw(dtype, channels):
    tensor = torch.ones((channels, 8, 41), dtype=dtype)
    tensor[-1, 0, 0] = 0
    image = Image.fromarray(tensor.permute(1, 2, 0).byte().numpy() * 255)
    wrapped = MediaWithBytes(tensor.requires_grad_(), _png(image))
    processor = Inkling2ImageProcessor()
    assert torch.equal(
        processor.preprocess([wrapped])["vision_pixels"],
        processor.preprocess([image])["vision_pixels"],
    )


@pytest.mark.parametrize("channels_first", [False, True])
@pytest.mark.parametrize("channels", [3, 4])
def test_preprocessing_preserves_wrapped_float_layout(
    processor, channels_first, channels
):
    pixels = np.arange(3 * 41 * channels, dtype=np.uint8).reshape(3, 41, channels)
    image = Image.fromarray(pixels)
    tensor = torch.from_numpy(pixels).float() / 255
    if channels_first:
        tensor = tensor.permute(2, 0, 1)
    wrapped = MediaWithBytes(tensor, _png(image), channels_first=channels_first)
    expected = Inkling2ImageProcessor().preprocess([image])
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for mode in (None, cache, cache):
        actual = _process_images(processor, [wrapped], mode)
        assert torch.equal(actual["vision_grid_thw"], expected["vision_grid_thw"])
        assert torch.equal(actual["vision_pixels"], expected["vision_pixels"])


@pytest.mark.parametrize(
    "shape",
    [(8, 9, 3), (8, 9, 4), (1, 41, 3), (3, 41, 1), (3, 41, 2), (3, 41, 3), (3, 41, 4)],
)
def test_preprocessing_preserves_wrapped_hwc_tensor(shape):
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    image = Image.fromarray(pixels[..., 0] if shape[-1] == 1 else pixels)
    wrapped = MediaWithBytes(torch.from_numpy(pixels), _png(image))
    processor = Inkling2ImageProcessor()
    expected = processor.preprocess([image])
    actual = processor.preprocess([wrapped])

    assert torch.equal(actual["vision_grid_thw"], expected["vision_grid_thw"])
    assert torch.equal(actual["vision_pixels"], expected["vision_pixels"])


def test_mixed_cache_misses_preserve_transparency(processor):
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    wrapped = MediaWithBytes(torch.from_numpy(rgba), _png(Image.fromarray(rgba)))
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)

    expected = _process_images(processor, [wrapped, rgb])["vision_pixels"]
    assert expected[0, 0, 0].tolist() == [204, 204, 204]
    for warmup in ([], [rgb], [wrapped]):
        cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
        if warmup:
            _process_images(processor, warmup, cache)
        actual = _process_images(processor, [wrapped, rgb], cache)
        assert torch.equal(actual["vision_pixels"], expected)


@pytest.mark.parametrize("as_bytes", [bytes, bytearray, memoryview])
def test_wrapped_encoded_image(processor, as_bytes):
    encoded = _png(Image.new("RGB", (8, 8), (10, 20, 30)))
    wrapped = MediaWithBytes(as_bytes(encoded), encoded)
    cache = MultiModalProcessorOnlyCache(processor.info.ctx.model_config)
    for mode in (None, cache, cache):
        patches = _process_images(processor, [wrapped], mode)["vision_pixels"]
        assert patches[0, 0, 0].tolist() == [10, 20, 30]


def test_encoded_image_respects_pixel_limit(monkeypatch):
    monkeypatch.setitem(vars(envs), "VLLM_MAX_IMAGE_PIXELS", 4)
    encoded = _png(Image.new("RGB", (3, 2)))

    with pytest.raises(ValueError, match="maximum of 4 pixels"):
        Inkling2ImageProcessor().preprocess([encoded])


def test_placeholder_expansion(processor):
    images = [Image.new("RGB", (100, 50)), Image.new("RGBA", (40, 40))]
    prompt = [200000, IMAGE_MARKER_ID, 200010, 200000, IMAGE_MARKER_ID, 200010]
    inputs = ProcessorInputs(
        prompt=prompt, mm_data_items=processor.info.parse_mm_data({"image": images})
    )
    out = processor.apply(inputs, TimingContext(enabled=False))

    assert out["prompt_token_ids"] == (
        [200000, IMAGE_MARKER_ID]
        + [IMAGE_PAD_ID] * 6
        + [200010, 200000, IMAGE_MARKER_ID, IMAGE_PAD_ID, 200010]
    )
    ranges = out["mm_placeholders"]["image"]
    assert [(r.offset, r.length) for r in ranges] == [(1, 7), (10, 2)]
    assert [int(r.is_embed.sum()) for r in ranges] == [6, 1]
    data = out["mm_kwargs"].get_data()
    assert data["vision_pixels"].shape == (7, 40, 40, 3)
    assert data["vision_grid_thw"].tolist() == [[1, 2, 3], [1, 1, 1]]
