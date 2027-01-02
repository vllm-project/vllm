# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pybase64
import pytest
from PIL import Image, ImageChops

from vllm.multimodal.image import (
    _has_transparency,
    convert_image_mode,
    normalize_image,
)
from vllm.multimodal.media import MediaConnector
from vllm.multimodal.parse import MultiModalDataParser

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent / "assets"
assert ASSETS_DIR.exists()


def test_rgb_to_rgb():
    # Start with an RGB image.
    original_image = Image.open(ASSETS_DIR / "image1.png").convert("RGB")
    converted_image = convert_image_mode(original_image, "RGB")

    # RGB to RGB should be a no-op.
    diff = ImageChops.difference(original_image, converted_image)
    assert diff.getbbox() is None


def test_rgba_to_rgb():
    original_image = Image.open(ASSETS_DIR / "rgba.png")
    original_image_numpy = np.array(original_image)

    converted_image = convert_image_mode(original_image, "RGB")
    converted_image_numpy = np.array(converted_image)

    for i in range(original_image_numpy.shape[0]):
        for j in range(original_image_numpy.shape[1]):
            # Verify that all transparent pixels are converted to white.
            if original_image_numpy[i][j][3] == 0:
                assert converted_image_numpy[i][j][0] == 255
                assert converted_image_numpy[i][j][1] == 255
                assert converted_image_numpy[i][j][2] == 255


def test_palette_with_trns_to_rgb():
    """P-mode PNG with tRNS: transparent index should become white."""
    # Built synthetically because the existing assets are RGBA PNGs;
    # this vulnerability only affects P/L/RGB images carrying a tRNS
    # chunk, which uses a different transparency mechanism.
    img = Image.new("P", (4, 4))
    palette = [0] * 768
    palette[0:3] = [255, 0, 0]
    palette[3:6] = [0, 0, 255]
    img.putpalette(palette)
    img.putpixel((0, 0), 0)
    img.putpixel((1, 0), 1)
    img.info["transparency"] = 1

    assert _has_transparency(img)
    converted = convert_image_mode(img, "RGB")
    assert converted.mode == "RGB"
    r, g, b = converted.getpixel((1, 0))
    assert (r, g, b) == (255, 255, 255)
    r, g, b = converted.getpixel((0, 0))
    assert (r, g, b) == (255, 0, 0)


def _reopen(image: Image.Image, image_format: str, **save_kwargs) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, image_format, **save_kwargs)
    return Image.open(buffer)


def _rgb_png() -> Image.Image:
    image = Image.new("RGB", (2, 1), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    return _reopen(image, "PNG", transparency=(255, 0, 0))


def _gif() -> Image.Image:
    # The transparent index 0 and the opaque index 1 are both black.
    image = Image.new("P", (2, 1))
    image.putpalette([0] * 768)
    image.putpixel((1, 0), 1)
    return _reopen(image, "GIF", transparency=0)


def _rgba_png() -> Image.Image:
    image = Image.new("RGBA", (2, 1), (255, 0, 0, 0))
    image.putpixel((1, 0), (0, 0, 255, 255))
    return _reopen(image, "PNG")


@pytest.mark.parametrize(
    "make_image",
    [
        _rgb_png,
        lambda: _rgb_png().convert("RGB"),
        _gif,
        lambda: _gif().convert("RGB"),
        _rgba_png,
    ],
    ids=["rgb_png", "rgb_png_to_rgb", "gif", "gif_to_rgb", "rgba_png"],
)
def test_transparency_offline_matches_online(make_image):
    """A PIL image passed offline and the same image sent online as a PNG
    end up with the same pixels, matching Pillow's own RGBA conversion.

    After `convert("RGB")`, Pillow keeps the transparent color in `info`
    and saves it as a tRNS chunk, so every pixel of that color is
    transparent in both pipelines, including opaque GIF pixels that share it.
    """
    image = make_image()
    buffer = BytesIO()
    image.save(buffer, "PNG")
    url = f"data:image/png;base64,{pybase64.b64encode(buffer.getvalue()).decode()}"

    parser = MultiModalDataParser()
    offline = parser.parse_mm_data({"image": image})["image"].get(0)
    online = parser.parse_mm_data({"image": MediaConnector().fetch_image(url)})
    online = online["image"].get(0)
    np.testing.assert_array_equal(np.asarray(offline), np.asarray(online))

    expected = Image.alpha_composite(
        Image.new("RGBA", image.size, (255, 255, 255, 255)), image.convert("RGBA")
    ).convert("RGB")
    np.testing.assert_array_equal(np.asarray(online), np.asarray(expected))


def test_l_mode_no_trns_to_rgb():
    """L-mode without transparency should convert directly."""
    img = Image.new("L", (4, 4), 128)
    assert not _has_transparency(img)
    converted = convert_image_mode(img, "RGB")
    assert converted.mode == "RGB"
    assert converted.getpixel((0, 0)) == (128, 128, 128)


def test_exif_transpose_normalizes_orientation():
    """Image with EXIF orientation 3 (180-degree rotation) should be
    normalized so pixel data matches visual display."""
    # Built synthetically because the existing assets are PNGs which
    # don't carry EXIF orientation metadata; we need a JPEG with an
    # injected EXIF orientation=3 tag.
    img = Image.new("RGB", (2, 1))
    img.putpixel((0, 0), (255, 0, 0))
    img.putpixel((1, 0), (0, 0, 255))

    buf = BytesIO()
    img.save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    exif_orientation_3 = (
        b"\xff\xe1"
        + struct.pack(">H", 26)
        + b"Exif\x00\x00"
        + b"MM"
        + b"\x00\x2a"
        + b"\x00\x00\x00\x08"
        + b"\x00\x01"
        + b"\x01\x12"
        + b"\x00\x03"
        + b"\x00\x00\x00\x01"
        + b"\x00\x03"
        + b"\x00\x00"
        + b"\x00\x00\x00\x00"
    )

    soi = jpeg_bytes[:2]
    rest = jpeg_bytes[2:]
    patched = soi + exif_orientation_3 + rest

    rotated = Image.open(BytesIO(patched))
    normalized = normalize_image(rotated)
    assert normalized.size == (2, 1)


def test_normalize_image_no_exif():
    """Images without EXIF should pass through unchanged."""
    img = Image.new("RGB", (4, 4), (100, 100, 100))
    result = normalize_image(img)
    assert result.size == img.size
    assert result.mode == img.mode


def _reopen_png(mode: str, orientation: int | None = None) -> Image.Image:
    if mode == "P":
        img = Image.fromarray(np.arange(24, dtype=np.uint8).reshape(4, 6), mode="P")
        img.putpalette([(i * 7) % 256 for i in range(768)])
    else:
        arr = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
        img = Image.fromarray(arr, mode="RGB")
    save_kwargs: dict[str, bytes] = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112], exif[270] = orientation, "desc"
        save_kwargs["exif"] = exif.tobytes()
    return _reopen(img, "PNG", **save_kwargs)


@pytest.mark.parametrize("mode", ["RGB", "P"])
@pytest.mark.parametrize("orientation", [None, 1, 0])
def test_normalize_image_in_place_upright(mode: str, orientation: int | None):
    img_ref = _reopen_png(mode, orientation)
    img_in_place = _reopen_png(mode, orientation)
    expected = normalize_image(img_ref)
    actual = normalize_image(img_in_place, in_place=True)

    assert type(actual) is Image.Image and actual is not img_in_place
    assert (actual.mode, actual.size) == (expected.mode, expected.size)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    if mode == "P":
        assert actual.getpalette() == expected.getpalette()
    assert dict(actual.getexif()) == dict(expected.getexif())
    assert actual.info == expected.info

    marker = 255 if mode == "P" else (255, 255, 255)
    assert img_in_place.getpixel((0, 0)) != marker
    actual.putpixel((0, 0), marker)
    assert img_in_place.getpixel((0, 0)) == marker
    expected.putpixel((0, 0), marker)
    assert img_ref.getpixel((0, 0)) != marker
    mem_img = Image.new("RGB", (6, 4), (1, 2, 3))
    assert normalize_image(mem_img, in_place=True) is mem_img


@pytest.mark.parametrize("orientation", [2, 6])
def test_normalize_image_in_place_transposed(orientation: int):
    img_ref = _reopen_png("RGB", orientation)
    img_in_place = _reopen_png("RGB", orientation)
    img_in_place.load()
    orig = (img_in_place.size, img_in_place.tobytes())

    expected = normalize_image(img_ref)
    actual = normalize_image(img_in_place, in_place=True)

    assert type(actual) is Image.Image and actual is not img_in_place
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert dict(actual.getexif()) == dict(expected.getexif())
    assert 0x0112 not in actual.getexif()
    assert (img_in_place.size, img_in_place.tobytes()) == orig
    assert img_in_place.getexif().get(0x0112) == orientation


def test_normalize_image_in_place_exif_rewrite_failure(monkeypatch):
    img = _reopen_png("RGB", 6)
    img.load()
    orig = (img.size, img.tobytes())

    def _boom(_self):
        raise RuntimeError("EXIF serialize failed")

    monkeypatch.setattr(Image.Exif, "tobytes", _boom)
    out = normalize_image(img, in_place=True)
    assert out is img and (out.size, out.tobytes()) == orig
    assert out.getexif().get(0x0112) == 6


def test_normalize_image_in_place_corrupt_exif():
    buf = BytesIO()
    Image.new("RGB", (6, 4), (10, 20, 30)).save(buf, format="PNG")
    good, payload = buf.getvalue(), b"NOT_EXIF_DATA"
    crc = zlib.crc32(b"eXIf" + payload)
    chunk = struct.pack(">I", len(payload)) + b"eXIf" + payload + struct.pack(">I", crc)
    corrupt = good[: 8 + 25] + chunk + good[8 + 25 :]

    expected = normalize_image(Image.open(BytesIO(corrupt)))
    actual = normalize_image(Image.open(BytesIO(corrupt)), in_place=True)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    assert dict(actual.getexif()) == dict(expected.getexif()) == {}
