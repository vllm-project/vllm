# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
import struct
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pybase64 as base64
import pytest
import torch
from PIL import Image, features
from PIL.BlpImagePlugin import BLPFormatError

from vllm.exceptions import VLLMValidationError
from vllm.multimodal import image as image_utils
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.image import ALLOWED_IMAGE_FORMATS, open_image
from vllm.multimodal.media import ImageMediaIO, MediaConnector, MediaDecodedBudget
from vllm.multimodal.media import image as media_image_module
from vllm.multimodal.media.base import MediaWithBytes
from vllm.multimodal.media.video import VideoMediaIO
from vllm.utils.import_utils import has_torchcodec_image_decoding
from vllm.utils.mem_constants import MiB_bytes

from ..test_image import make_test_png_bytes

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


def test_image_media_io_rgba_custom_background(tmp_path):
    """Test RGBA to RGB conversion with custom background colors."""
    # Create a simple RGBA image with transparent and opaque pixels
    rgba_image = Image.new("RGBA", (10, 10), (255, 0, 0, 255))  # Red with full opacity

    # Make top-left quadrant transparent
    for i in range(5):
        for j in range(5):
            rgba_image.putpixel((i, j), (0, 0, 0, 0))  # Fully transparent

    # Save the test image to tmp_path
    test_image_path = tmp_path / "test_rgba.png"
    rgba_image.save(test_image_path)

    # Test 1: Default white background (backward compatibility)
    image_io_default = ImageMediaIO()
    converted_default = image_io_default.load_file(test_image_path)
    default_numpy = np.array(converted_default)

    # Check transparent pixels are white
    assert default_numpy[0][0][0] == 255  # R
    assert default_numpy[0][0][1] == 255  # G
    assert default_numpy[0][0][2] == 255  # B
    # Check opaque pixels remain red
    assert default_numpy[5][5][0] == 255  # R
    assert default_numpy[5][5][1] == 0  # G
    assert default_numpy[5][5][2] == 0  # B

    # Test 2: Custom black background via kwargs
    image_io_black = ImageMediaIO(rgba_background_color=(0, 0, 0))
    converted_black = image_io_black.load_file(test_image_path)
    black_numpy = np.array(converted_black)

    # Check transparent pixels are black
    assert black_numpy[0][0][0] == 0  # R
    assert black_numpy[0][0][1] == 0  # G
    assert black_numpy[0][0][2] == 0  # B
    # Check opaque pixels remain red
    assert black_numpy[5][5][0] == 255  # R
    assert black_numpy[5][5][1] == 0  # G
    assert black_numpy[5][5][2] == 0  # B

    # Test 3: Custom blue background via kwargs (as list)
    image_io_blue = ImageMediaIO(rgba_background_color=[0, 0, 255])
    converted_blue = image_io_blue.load_file(test_image_path)
    blue_numpy = np.array(converted_blue)

    # Check transparent pixels are blue
    assert blue_numpy[0][0][0] == 0  # R
    assert blue_numpy[0][0][1] == 0  # G
    assert blue_numpy[0][0][2] == 255  # B

    # Test 4: Test with load_bytes method
    with open(test_image_path, "rb") as f:
        image_data = f.read()

    image_io_green = ImageMediaIO(rgba_background_color=(0, 255, 0))
    converted_green = image_io_green.load_bytes(image_data)
    green_numpy = np.array(converted_green)

    # Check transparent pixels are green
    assert green_numpy[0][0][0] == 0  # R
    assert green_numpy[0][0][1] == 255  # G
    assert green_numpy[0][0][2] == 0  # B


@pytest.mark.parametrize("background_color", [(255, 255, 255), (12, 34, 56)])
def test_image_media_io_rgb_png_transparency(tmp_path, background_color):
    image = Image.new("RGB", (2, 1), (255, 0, 0))
    image.putpixel((1, 0), (0, 0, 255))
    path = tmp_path / "rgb_transparency.png"
    image.save(path, transparency=(255, 0, 0))

    with Image.open(path) as source:
        reference = Image.alpha_composite(
            Image.new("RGBA", source.size, (*background_color, 255)),
            source.convert("RGBA"),
        ).convert("RGB")

    image_io = ImageMediaIO(rgba_background_color=background_color)
    converted = image_io.load_file(path)
    np.testing.assert_array_equal(np.asarray(converted), np.asarray(reference))


def test_image_media_io_no_mode_conversion(tmp_path):
    """image_mode=None skips conversion and preserves the original mode."""
    # RGBA image: opaque black pixel on a fully transparent background
    rgba_image = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    rgba_image.putpixel((5, 5), (0, 0, 0, 255))
    test_image_path = tmp_path / "test_rgba.png"
    rgba_image.save(test_image_path)

    # Default behavior: RGBA is composited onto a white background
    image_io_default = ImageMediaIO()
    converted_default = image_io_default.load_file(test_image_path)
    assert converted_default.media.mode == "RGB"
    assert converted_default.media.getpixel((0, 0)) == (255, 255, 255)
    assert converted_default.media.getpixel((5, 5)) == (0, 0, 0)

    # image_mode=None: original mode and alpha channel are preserved
    image_io_keep = ImageMediaIO(image_mode=None)
    converted_keep = image_io_keep.load_file(test_image_path)
    assert converted_keep.media.mode == "RGBA"
    assert converted_keep.media.getpixel((0, 0)) == (0, 0, 0, 0)
    assert converted_keep.media.getpixel((5, 5)) == (0, 0, 0, 255)


def test_image_media_io_rgba_background_color_validation():
    """Test that invalid rgba_background_color values are properly rejected."""
    # Test invalid types
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color="255,255,255")

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=255)

    # Test wrong number of elements
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, 255))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, 255, 255, 255))

    # Test non-integer values
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255.0, 255.0, 255.0))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, "255", 255))

    # Test out of range values
    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(256, 255, 255))

    with pytest.raises(
        ValueError, match="rgba_background_color must be a list or tuple"
    ):
        ImageMediaIO(rgba_background_color=(255, -1, 255))

    # Test that valid values work
    ImageMediaIO(rgba_background_color=(0, 0, 0))  # Should not raise
    ImageMediaIO(rgba_background_color=[255, 255, 255])  # Should not raise
    ImageMediaIO(rgba_background_color=(128, 128, 128))  # Should not raise


def test_image_media_io_load_bytes(tmp_path):
    """Test load_bytes with valid and invalid image data."""
    # Save a valid RGB image to use as source bytes
    valid_image = Image.new("RGB", (8, 8), (100, 150, 200))
    valid_path = tmp_path / "valid.png"
    valid_image.save(valid_path)

    valid_data = valid_path.read_bytes()

    # Test 1: Valid image bytes load successfully and are fully decoded
    image_io = ImageMediaIO()
    result = image_io.load_bytes(valid_data)

    # Check the returned media is a properly loaded image
    assert isinstance(result.media, Image.Image)
    assert result.media.size == (8, 8)
    assert result.media.getpixel((0, 0)) == (100, 150, 200)

    # Test 2: Garbage bytes raise ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"not an image")

    # Test 3: Truncated PNG header raises ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)

    # Test 4: Real PNG truncated mid-stream raises ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(valid_data[: len(valid_data) // 2])

    # Test 5: Empty bytes raise ValueError
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(b"")


def test_image_media_io_rejects_oversized_encoded_inputs(tmp_path):
    assert ImageMediaIO().get_max_bytes() == 256 * MiB_bytes
    assert ImageMediaIO(max_filesize_mb=0).get_max_bytes() is None
    for invalid in (-1, True, float("inf")):
        with pytest.raises(ValueError, match="max_filesize_mb"):
            ImageMediaIO(max_filesize_mb=invalid)

    buffer = BytesIO()
    Image.new("RGB", (1, 1)).save(buffer, format="PNG")
    image_bytes = buffer.getvalue() + bytes(MiB_bytes)
    image_io = ImageMediaIO(max_filesize_mb=1)
    encoded = base64.b64encode(image_bytes).decode()

    with pytest.raises(VLLMValidationError, match="max_filesize_mb") as exc_info:
        image_io.load_bytes(image_bytes)
    assert exc_info.value.parameter == "max_filesize_mb"

    with pytest.raises(VLLMValidationError, match="max_filesize_mb"):
        image_io.load_base64("image/png", encoded)

    image_path = tmp_path / "oversized.png"
    image_path.write_bytes(image_bytes)
    with pytest.raises(VLLMValidationError, match="max_filesize_mb"):
        image_io.load_file(image_path)


def test_image_media_io_load_file(tmp_path):
    """Test load_file with valid and invalid image files."""
    # Save a valid RGB image to disk
    valid_image = Image.new("RGB", (4, 4), (10, 20, 30))
    valid_path = tmp_path / "valid.png"
    valid_image.save(valid_path)

    # Test 1: Valid image file loads successfully and is fully decoded
    image_io = ImageMediaIO()
    result = image_io.load_file(valid_path)

    # Check the returned media is a properly loaded image
    assert isinstance(result.media, Image.Image)
    assert result.media.size == (4, 4)
    assert result.media.getpixel((0, 0)) == (10, 20, 30)

    # Test 2: File with garbage content raises ValueError
    bad_file = tmp_path / "bad.png"
    bad_file.write_bytes(b"this is not an image")

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(bad_file)

    # Test 3: File with truncated PNG header raises ValueError
    truncated_file = tmp_path / "truncated.png"
    truncated_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 10)

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(truncated_file)

    # Test 4: Real PNG file truncated mid-stream raises ValueError
    valid_data = valid_path.read_bytes()
    truncated_real_file = tmp_path / "truncated_real.png"
    truncated_real_file.write_bytes(valid_data[: len(valid_data) // 2])

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(truncated_real_file)


def test_image_pixel_limit_respected():
    """A small image within the pixel limit loads successfully."""
    import vllm.envs as envs

    image = Image.new("RGB", (100, 100), (255, 0, 0))

    buf = BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()

    assert envs.VLLM_MAX_IMAGE_PIXELS >= 100 * 100

    image_io = ImageMediaIO()
    result = image_io.load_bytes(data)
    assert result.media.size == (100, 100)


def test_image_pixel_limit_rejected(monkeypatch):
    """An image exceeding the pixel limit is rejected before raster decode."""
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)

    image = Image.new("RGB", (20, 20), (0, 255, 0))

    buf = BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()

    image_io = ImageMediaIO()
    with pytest.raises(ValueError, match="exceed"):
        image_io.load_bytes(data)


def test_image_decompression_bomb_rejected(monkeypatch):
    """Pillow rejects images above twice `Image.MAX_IMAGE_PIXELS` with its own
    non-OSError exception, which must surface as a client-side ValueError."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 50)

    image = Image.new("RGB", (20, 20), (0, 255, 0))

    buf = BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()

    image_io = ImageMediaIO()
    with pytest.raises(ValueError, match="Failed to load image") as exc_info:
        image_io.load_bytes(data)
    assert isinstance(exc_info.value.__cause__, Image.DecompressionBombError)


def test_image_broken_png_rejected():
    """A PNG with a corrupted chunk structure surfaces as a client-side
    ValueError (Pillow raises SyntaxError, which is not an OSError)."""
    # Real-world request bytes: stray bytes between the IDAT CRC and the
    # IEND chunk shift the stream, so Pillow reads a bogus chunk header.
    data = bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000004000000040806000000a9f19e"
        "7e000000144944415478da63fccfc0c0c0c0c0c0c0c0c0c000000e0001ff02ab"
        "ce36890000000049454e44ae426082"
    )

    image_io = ImageMediaIO()
    with pytest.raises(ValueError, match="Failed to load image") as exc_info:
        image_io.load_bytes(data)
    assert isinstance(exc_info.value.__cause__, SyntaxError)


@pytest.mark.parametrize(
    ("data", "cause"),
    [
        # AVIF without a primary item: the AVIF decoder raises RuntimeError
        # from Image.open().
        pytest.param(
            base64.b64decode(
                "AAAAIGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUIAAADrbWV0YQAAAAAAAAAh"
                "aGRscgAAAAAAAAAAcGljdAAAAAAAAAAAAAAAAAAAAAAOAGl0bQAAAAAAAQAAAB5p"
                "bG9jAAAAAEQAAAEAAQAAAAEAAAETAAAAIwAAAChpaW5mAAAAAAABAAAAGmluZmUC"
                "AAAAAAEAAGF2MDFDb2xvcgAAAABqaXBycAAAAEtpcGNvAAAAFGlzcGUAAAAAAAAA"
                "AQAAAAEAAAAQcGl4aQAAAAADCAgIAAAADGF2MUOBAAwAAAAAE2NvbHJuY2x4AAEA"
                "DQAGgAAAABdpcG1hAAAAAAAAAAEAAQQBAoME"
            ),
            RuntimeError,
            marks=pytest.mark.skipif(
                not features.check("avif"), reason="Pillow built without AVIF"
            ),
        ),
        # BLP2 header with compression 0, which Pillow does not know:
        # BLPFormatError, a NotImplementedError and so a RuntimeError, from
        # image.load().
        (
            b"BLP2"
            + struct.pack("<i", 0)
            + bytes([1, 0, 0, 0])
            + struct.pack("<II", 1, 1)
            + bytes(128 + 1024),
            BLPFormatError,
        ),
    ],
    ids=["avif-no-primary-item", "blp-unknown-compression"],
)
def test_image_decoder_error_rejected(data, cause):
    """Decoder errors that are neither OSError nor SyntaxError surface as a
    client-side ValueError instead of HTTP 500 or 501."""
    image_io = ImageMediaIO()
    with pytest.raises(ValueError, match="Failed to load image") as exc_info:
        image_io.load_bytes(data)
    assert isinstance(exc_info.value.__cause__, cause)


def test_image_pixel_limit_disabled(monkeypatch):
    """Setting VLLM_MAX_IMAGE_PIXELS=0 disables the pixel limit."""
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 0)

    image = Image.new("RGB", (1000, 1000), (0, 0, 255))

    buf = BytesIO()
    image.save(buf, format="PNG")
    data = buf.getvalue()

    image_io = ImageMediaIO()
    result = image_io.load_bytes(data)
    assert result.media.size == (1000, 1000)


def _png_bytes(width: int, height: int) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (1, 2, 3)).save(buf, format="PNG")
    return buf.getvalue()


def test_request_decoded_budget_rejects_aggregate(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 600)
    budget = MediaDecodedBudget()
    image_io = ImageMediaIO(decoded_budget=budget)
    data = _png_bytes(10, 10)

    image_io.load_bytes(data)
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        image_io.load_bytes(data)


def test_request_decoded_budget_accepts_images_within_limit(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 800)
    budget = MediaDecodedBudget()
    image_io = ImageMediaIO(decoded_budget=budget)
    data = _png_bytes(10, 10)

    image_io.load_bytes(data)
    image_io.load_bytes(data)
    assert budget.used == 800


def test_request_decoded_budget_disabled(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 0)
    budget = MediaDecodedBudget()
    image_io = ImageMediaIO(decoded_budget=budget)
    data = _png_bytes(100, 100)

    image_io.load_bytes(data)
    image_io.load_bytes(data)
    assert budget.used == 0


def test_media_connector_enforces_request_decoded_budget(monkeypatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 600)
    b64 = base64.b64encode(_png_bytes(10, 10)).decode()
    url = f"data:image/png;base64,{b64}"
    connector = MediaConnector(decoded_budget=MediaDecodedBudget())

    connector.fetch_image(url)
    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        connector.fetch_image(url)


def test_image_media_io_rejects_postscript_payload():
    """EPS/PostScript bytes must not reach an external renderer."""
    import pybase64 as base64

    eps = b"""%!PS-Adobe-3.0 EPSF-3.0
%%BoundingBox: 0 0 10 10
%%EndComments
0 0 moveto 10 10 lineto stroke
showpage
"""
    image_io = ImageMediaIO()
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(eps)

    payload = base64.b64encode(eps).decode("ascii")
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_base64("image/png", payload)


def test_image_media_io_rejects_icns(tmp_path):
    path = tmp_path / "icon.icns"
    Image.new("RGB", (128, 128), "blue").save(path)
    data = path.read_bytes()
    image_io = ImageMediaIO()

    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_bytes(data)
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_file(path)
    with pytest.raises(ValueError, match="Failed to load image"):
        image_io.load_base64("image/png", base64.b64encode(data).decode("ascii"))


def test_image_media_io_accepts_common_raster_formats(tmp_path):
    """Common Pillow-writable raster formats remain loadable."""
    image_io = ImageMediaIO()
    formats = (
        ("PNG", "ok.png"),
        ("JPEG", "ok.jpg"),
        ("WEBP", "ok.webp"),
        ("GIF", "ok.gif"),
        ("BMP", "ok.bmp"),
        ("TIFF", "ok.tiff"),
        ("PPM", "ok.ppm"),
        ("TGA", "ok.tga"),
        ("DDS", "ok.dds"),
        ("PCX", "ok.pcx"),
        ("SGI", "ok.sgi"),
        ("QOI", "ok.qoi"),
        ("JPEG2000", "ok.jp2"),
    )
    for fmt, name in formats:
        path = tmp_path / name
        Image.new("RGB", (4, 4), (1, 2, 3)).save(path, format=fmt)
        result = image_io.load_bytes(path.read_bytes())
        assert result.media.size == (4, 4)


def test_allowed_image_formats_exclude_external_renderer_plugins():
    """Formats that shell out or use stubs stay off the allowlist."""
    denied = {"EPS", "WMF", "BUFR", "GRIB", "HDF5", "MPEG"}
    assert denied.isdisjoint(ALLOWED_IMAGE_FORMATS)


def test_kimi_fused_vision_rejects_postscript_payload():
    """Kimi fused vision must use the same image format allowlist."""
    from vllm.transformers_utils.processors.kimi_k25_vision_fused import _to_pil

    eps = b"""%!PS-Adobe-3.0 EPSF-3.0
%%BoundingBox: 0 0 10 10
%%EndComments
0 0 moveto 10 10 lineto stroke
showpage
"""
    with pytest.raises(Image.UnidentifiedImageError):
        _to_pil(eps)


def test_open_image_does_not_accept_format_override():
    """The allowlist helper must not expose a formats override."""
    assert "formats" not in inspect.signature(open_image).parameters


requires_torchcodec_images = pytest.mark.skipif(
    not has_torchcodec_image_decoding(),
    reason="requires torchcodec >= 0.16",
)


def _encode(image: Image.Image, fmt: str, **save_kwargs) -> bytes:
    buffer = BytesIO()
    image.save(buffer, fmt, **save_kwargs)
    return buffer.getvalue()


def _rgb_png_16_bit() -> bytes:
    """Pillow can't write 16-bit RGB PNGs, so build one by hand."""
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 2**16, (8, 8, 3), dtype=np.uint16).astype(">u2")
    rows = b"".join(b"\x00" + row.tobytes() for row in pixels)

    def chunk(kind: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(kind + payload)
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", 8, 8, 16, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _noisy_rgb_image(width: int = 48, height: int = 32) -> Image.Image:
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))


def _jpeg_with_xmp_before_exif() -> bytes:
    """A rotated JPEG whose EXIF APP1 segment follows an XMP APP1 segment."""
    exif = Image.Exif()
    exif[0x0112] = 6
    data = _encode(_noisy_rgb_image(), "JPEG", exif=exif.tobytes())
    xmp = b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta/>"
    segment = b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp
    return data[:2] + segment + data[2:]


def _to_hwc(media: Image.Image | torch.Tensor) -> np.ndarray:
    if isinstance(media, torch.Tensor):
        return media.permute(1, 2, 0).numpy()
    return np.asarray(media)


@requires_torchcodec_images
@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "AVIF"])
@pytest.mark.parametrize("mode", ["RGB", "L"])
@pytest.mark.parametrize("orientation", [None, *range(1, 9)])
def test_torchcodec_backend_matches_pil(fmt, mode, orientation):
    """The torchcodec backend must return the same pixels as Pillow, including
    grayscale-to-RGB conversion and EXIF orientation."""
    save_kwargs = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save_kwargs["exif"] = exif.tobytes()
    data = _encode(_noisy_rgb_image().convert(mode), fmt, **save_kwargs)

    pil = ImageMediaIO().load_bytes(data)
    tc = ImageMediaIO(image_backend="torchcodec").load_bytes(data)

    assert isinstance(pil.media, Image.Image)
    assert isinstance(tc.media, torch.Tensor)
    assert tc.media.dtype == torch.uint8 and tc.media.shape[0] == 3
    np.testing.assert_array_equal(_to_hwc(tc.media), _to_hwc(pil.media))
    assert tc.io_config == pil.io_config


@requires_torchcodec_images
@pytest.mark.parametrize(
    ("data", "image_mode"),
    [
        (_encode(Image.new("RGBA", (8, 8), (255, 0, 0, 128)), "PNG"), "RGB"),
        (_encode(Image.new("RGB", (8, 8)), "PNG", transparency=(0, 0, 0)), "RGB"),
        (_encode(Image.new("CMYK", (8, 8), (0, 255, 0, 0)), "JPEG"), "RGB"),
        (_encode(Image.new("I;16", (8, 8), 1000), "PNG"), "RGB"),
        (_rgb_png_16_bit(), "RGB"),
        (_encode(Image.new("RGB", (8, 8)), "GIF"), "RGB"),
        (
            _encode(
                Image.new("RGB", (8, 8)),
                "WEBP",
                save_all=True,
                append_images=[Image.new("RGB", (8, 8), (255, 255, 255))],
            ),
            "RGB",
        ),
        (_jpeg_with_xmp_before_exif(), "RGB"),
        (_encode(Image.new("RGB", (8, 8)), "JPEG"), None),
        (_encode(Image.new("RGB", (8, 8)), "JPEG"), "L"),
    ],
    ids=[
        "rgba",
        "rgb_png_trns",
        "cmyk",
        "16bit",
        "16bit_rgb",
        "gif",
        "animated_webp",
        "jpeg_xmp_before_exif",
        "no_mode_conversion",
        "non_rgb_target",
    ],
)
def test_torchcodec_backend_uses_pil_when_outputs_would_differ(data, image_mode):
    result = ImageMediaIO(image_mode, image_backend="torchcodec").load_bytes(data)
    assert isinstance(result.media, Image.Image)
    expected = ImageMediaIO(image_mode).load_bytes(data)
    np.testing.assert_array_equal(np.asarray(result.media), np.asarray(expected.media))


@requires_torchcodec_images
def test_torchcodec_backend_checks_limits_before_decoding(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("torchcodec must not decode an over-limit image")

    import vllm.envs as envs

    monkeypatch.setattr(image_utils, "torchcodec_decode_image", fail)
    monkeypatch.setattr(envs, "VLLM_MAX_IMAGE_PIXELS", 100)
    data = _encode(Image.new("RGB", (11, 10)), "JPEG")
    with pytest.raises(ValueError, match="exceed the maximum of 100 pixels"):
        ImageMediaIO(image_backend="torchcodec").load_bytes(data)


@requires_torchcodec_images
def test_torchcodec_backend_falls_back_to_pil_on_decode_error(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("JPEG decoding was disabled at build time")

    monkeypatch.setattr(image_utils, "torchcodec_decode_image", fail)
    data = _encode(_noisy_rgb_image(), "PNG")
    result = ImageMediaIO(image_backend="torchcodec").load_bytes(data)
    assert isinstance(result.media, Image.Image)

    # Corrupt input still surfaces as a client error.
    with pytest.raises(ValueError, match="Failed to load image"):
        ImageMediaIO(image_backend="torchcodec").load_bytes(data[: len(data) // 2])


def test_torchcodec_backend_unavailable_uses_pil(monkeypatch):
    monkeypatch.setattr(
        "vllm.multimodal.media.image.has_torchcodec_image_decoding", lambda: False
    )
    image_io = ImageMediaIO(image_backend="torchcodec")
    assert image_io.image_backend == "pil"
    result = image_io.load_bytes(_encode(_noisy_rgb_image(), "JPEG"))
    assert isinstance(result.media, Image.Image)


def test_unknown_image_backend_rejected():
    with pytest.raises(ValueError, match="Unknown image_backend"):
        ImageMediaIO(image_backend="opencv")


@requires_torchcodec_images
def test_torchcodec_backend_hash_matches_pil():
    """The decoding backend must not change the multimodal cache key."""
    for mode in ["RGB", "L"]:
        data = _encode(_noisy_rgb_image().convert(mode), "JPEG")
        pil = ImageMediaIO().load_bytes(data)
        tc = ImageMediaIO(image_backend="torchcodec").load_bytes(data)
        assert MultiModalHasher.hash_kwargs(
            "blake3", image=tc
        ) == MultiModalHasher.hash_kwargs("blake3", image=pil)


@requires_torchcodec_images
def test_torchcodec_backend_jpeg_frame_list_video():
    frames = [_noisy_rgb_image(), _noisy_rgb_image().transpose(Image.FLIP_LEFT_RIGHT)]
    data = ",".join(
        base64.b64encode(_encode(frame, "JPEG")).decode() for frame in frames
    )

    def load(image_io):
        video_io = VideoMediaIO(image_io, num_frames=-1)
        frames, _ = video_io.load_base64("video/jpeg", data).media
        return frames

    expected = load(ImageMediaIO())
    actual = load(ImageMediaIO(image_backend="torchcodec"))
    assert actual.shape == (2, 32, 48, 3)
    np.testing.assert_array_equal(actual, expected)


def _load_in_place_and_copy(monkeypatch, image_io: ImageMediaIO, data: bytes):
    """Load `data` as-is and with EXIF normalization forced onto the copy path."""
    seen_in_place: list[bool] = []
    orig_normalize = media_image_module.normalize_image

    def _recording_normalize(img: Image.Image, *, in_place: bool = False):
        seen_in_place.append(in_place)
        return orig_normalize(img, in_place=in_place)

    monkeypatch.setattr(media_image_module, "normalize_image", _recording_normalize)
    actual = image_io.load_bytes(data)
    monkeypatch.setattr(
        media_image_module,
        "normalize_image",
        lambda img, *, in_place=False: orig_normalize(img, in_place=False),
    )
    expected = image_io.load_bytes(data)
    return actual, expected, seen_in_place


def _seek_result(image: Image.Image, frame: int) -> str:
    try:
        image.seek(frame)
    except Exception as e:
        return type(e).__name__
    return "ok"


def _assert_same_loaded_image(actual: MediaWithBytes, expected: MediaWithBytes):
    assert type(actual.media) is Image.Image
    assert type(expected.media) is Image.Image
    assert actual.media.format == expected.media.format
    assert actual.media.mode == expected.media.mode
    assert actual.media.size == expected.media.size
    np.testing.assert_array_equal(np.asarray(actual.media), np.asarray(expected.media))
    np.testing.assert_array_equal(
        np.asarray(actual.media.convert("RGB")),
        np.asarray(expected.media.convert("RGB")),
    )
    if actual.media.mode == "P":
        assert actual.media.getpalette() == expected.media.getpalette()
    assert dict(actual.media.getexif()) == dict(expected.media.getexif())
    assert actual.media.info == expected.media.info
    assert actual.io_config == expected.io_config
    assert getattr(actual.media, "n_frames", 1) == 1
    for image in (actual.media, expected.media):
        assert image.tell() == 0
    assert _seek_result(actual.media, 1) == _seek_result(expected.media, 1)
    assert _seek_result(actual.media, 0) == _seek_result(expected.media, 0) == "ok"

    rt_actual = type(actual.media).__new__(type(actual.media))
    rt_actual.__setstate__(actual.media.__getstate__())
    rt_expected = type(expected.media).__new__(type(expected.media))
    rt_expected.__setstate__(expected.media.__getstate__())
    assert type(rt_actual) is Image.Image
    assert rt_actual.format == rt_expected.format
    np.testing.assert_array_equal(np.asarray(rt_actual), np.asarray(rt_expected))
    assert rt_actual.tell() == rt_expected.tell() == 0
    assert _seek_result(rt_actual, 1) == _seek_result(rt_expected, 1)
    assert _seek_result(rt_actual, 0) == _seek_result(rt_expected, 0) == "ok"


@pytest.mark.parametrize("orientation", [None, 1])
def test_image_media_io_load_bytes_in_place_avoids_pixel_copy(
    monkeypatch, orientation: int | None
):
    """Detaching via _new(im) shares the decoded ImagingCore without a pixel copy."""
    data = make_test_png_bytes("RGB", orientation)
    image_io = ImageMediaIO()
    orig_open = media_image_module.open_image
    orig_normalize = media_image_module.normalize_image

    opened_in_place: list[Image.Image] = []
    monkeypatch.setattr(
        media_image_module,
        "open_image",
        lambda fp: (opened_in_place.append(im := orig_open(fp)), im)[1],
    )
    actual = image_io.load_bytes(data)

    opened_copy: list[Image.Image] = []
    monkeypatch.setattr(
        media_image_module,
        "open_image",
        lambda fp: (opened_copy.append(im := orig_open(fp)), im)[1],
    )
    monkeypatch.setattr(
        media_image_module,
        "normalize_image",
        lambda img, *, in_place=False: orig_normalize(img, in_place=False),
    )
    expected = image_io.load_bytes(data)

    assert type(actual.media) is Image.Image
    assert actual.media is not opened_in_place[0]
    assert actual.media.im is opened_in_place[0].im
    assert expected.media.im is not opened_copy[0].im


@pytest.mark.parametrize("image_mode", ["RGB", None])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
@pytest.mark.parametrize("orientation", [None, *range(1, 9)])
def test_image_media_io_load_bytes_exif_in_place_parity(
    monkeypatch, image_mode: str | None, mode: str, orientation: int | None
):
    """Static PNGs are normalized in place with identical output and hashes."""
    data = make_test_png_bytes(mode, orientation)
    image_io = ImageMediaIO(image_mode=image_mode)
    actual, expected, seen_in_place = _load_in_place_and_copy(
        monkeypatch, image_io, data
    )

    assert seen_in_place == [True]
    _assert_same_loaded_image(actual, expected)
    assert actual.original_bytes == expected.original_bytes == data
    assert MultiModalHasher.hash_kwargs(
        "blake3", image=actual
    ) == MultiModalHasher.hash_kwargs("blake3", image=expected)


@pytest.mark.parametrize("image_mode", ["RGB", None])
@pytest.mark.parametrize(
    ("fmt", "orientation"),
    [("JPEG", None), ("JPEG", 6), ("WEBP", None), ("WEBP", 6), ("BMP", None)],
)
def test_image_media_io_load_bytes_in_place_other_formats(
    monkeypatch, image_mode: str | None, fmt: str, orientation: int | None
):
    """Other allowlisted static formats also match the copy path exactly."""
    save_kwargs: dict[str, object] = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save_kwargs["exif"] = exif.tobytes()
    data = _encode(_noisy_rgb_image(), fmt, **save_kwargs)
    image_io = ImageMediaIO(image_mode=image_mode)
    actual, expected, seen_in_place = _load_in_place_and_copy(
        monkeypatch, image_io, data
    )

    assert seen_in_place == [True]
    _assert_same_loaded_image(actual, expected)


def _single_layer_psd(width: int = 6, height: int = 4) -> bytes:
    """Pillow can't write PSDs, so build a valid RGB file with one layer."""
    pixels = np.arange(3 * height * width, dtype=np.uint8).reshape(3, height, width)
    header = b"8BPS" + struct.pack(">H6xHIIHH", 1, 3, height, width, 8, 3)
    record = struct.pack(">iiiiH", 0, 0, height, width, 3)
    record += b"".join(struct.pack(">hI", c, 2 + width * height) for c in range(3))
    extra = struct.pack(">II", 0, 0) + b"\x00" * 4  # no mask/ranges, empty name
    record += b"8BIMnorm" + bytes([255, 0, 0, 0]) + struct.pack(">I", len(extra))
    record += extra
    channels = b"".join(b"\x00\x00" + pixels[c].tobytes() for c in range(3))
    layer_info = struct.pack(">h", 1) + record + channels
    layer_info += b"\x00" * (len(layer_info) % 2)
    layers = struct.pack(">I", len(layer_info)) + layer_info + struct.pack(">I", 0)
    composite = b"\x00\x00" + pixels.tobytes()
    return header + struct.pack(">III", 0, 0, len(layers)) + layers + composite


def _two_frame_png(orientation: int | None) -> bytes:
    save_kwargs: dict[str, object] = {
        "save_all": True,
        "append_images": [_noisy_rgb_image().transpose(Image.FLIP_LEFT_RIGHT)],
    }
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save_kwargs["exif"] = exif.tobytes()
    return _encode(_noisy_rgb_image(), "PNG", **save_kwargs)


def _tiff(orientation: int | None) -> bytes:
    save_kwargs: dict[str, object] = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = orientation
        save_kwargs["exif"] = exif.tobytes()
    return _encode(_noisy_rgb_image(), "TIFF", **save_kwargs)


@pytest.mark.parametrize("image_mode", ["RGB", None])
@pytest.mark.parametrize(
    "data",
    [
        _two_frame_png(None),
        _two_frame_png(6),
        _tiff(None),
        _tiff(1),
        _tiff(6),
        _single_layer_psd(),
        _encode(_noisy_rgb_image(), "ICO", sizes=[(16, 16), (32, 32), (48, 48)]),
        _encode(_noisy_rgb_image(), "GIF"),
    ],
    ids=["apng", "apng_o6", "tiff", "tiff_o1", "tiff_o6", "psd", "ico", "gif"],
)
def test_image_media_io_load_bytes_keeps_copy_for_stateful_formats(
    monkeypatch, image_mode: str | None, data: bytes
):
    """Multi-frame and format-specific files still load as a detached image."""
    image_io = ImageMediaIO(image_mode=image_mode)
    actual, expected, seen_in_place = _load_in_place_and_copy(
        monkeypatch, image_io, data
    )

    assert seen_in_place == [False]
    if image_mode is None:
        assert type(actual.media) is Image.Image
    _assert_same_loaded_image(actual, expected)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_image_media_io_load_bytes_exif_cleanup_failure_discards_rotation(
    monkeypatch, fmt: str
):
    """If EXIF metadata rewrite raises during orientation transpose, load_bytes()
    must discard the rotated pixels and keep the original unrotated pixels + tag."""
    base_img = Image.new("RGB", (6, 4), (10, 20, 30))
    base_img.putpixel((0, 0), (250, 5, 15))
    exif = Image.Exif()
    exif[0x0112] = 6
    data = _encode(base_img, fmt, exif=exif.tobytes())
    unrotated_ref = Image.open(BytesIO(data))
    unrotated_ref.load()

    def _boom_tobytes(self):
        raise RuntimeError("corrupt EXIF IFD serialization")

    monkeypatch.setattr(Image.Exif, "tobytes", _boom_tobytes)
    loaded = ImageMediaIO(image_mode=None).load_bytes(data)

    assert type(loaded.media) is Image.Image
    assert loaded.media.size == (6, 4)
    np.testing.assert_array_equal(np.asarray(loaded.media), np.asarray(unrotated_ref))
    assert loaded.media.getexif().get(0x0112) == 6
