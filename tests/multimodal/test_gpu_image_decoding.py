# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JPEG decoding with nvJPEG on the GPU, copied back to the host."""

import io
from concurrent import futures

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.multimodal import image as image_utils
from vllm.multimodal.media import ImageMediaIO
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_torchcodec_image_decoding

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not has_torchcodec_image_decoding(),
    reason="Requires CUDA and torchcodec >= 0.16",
)

WIDTH, HEIGHT = 256, 192


@pytest.fixture(autouse=True)
def _requires_gpu_image_decoding():
    # vLLM decodes images on the GPU only where nvJPEG's hardware decoder, which
    # returns the contents of reused memory for the part of a truncated image it
    # cannot decode, is not available.
    if not image_utils.gpu_image_decoding_available():
        pytest.skip("Images are not decoded on the GPU on this host")


def test_gpu_image_decoding_is_available_without_the_hardware_decoder():
    """Fails, rather than skips, when images cannot be decoded on the GPU for a
    reason other than the hardware decoder."""
    if image_utils.nvjpeg_hardware_decoder_available():
        pytest.skip("nvJPEG's hardware decoder is available")

    assert image_utils.gpu_image_decoding_available()


def _smooth_jpeg(shift: int = 0, **save_kwargs) -> bytes:
    """A smooth gradient: noise and hard edges are where the IDCTs of nvJPEG
    and libjpeg round most differently."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(float)
    wave = 8 * np.sin(xx / 40.0) * np.cos(yy / 30.0)
    pixels = np.stack(
        [
            (xx / WIDTH) * 200 + wave + shift,
            (yy / HEIGHT) * 200 - wave + shift,
            ((xx + yy) / (WIDTH + HEIGHT)) * 200 + shift,
        ],
        -1,
    ).clip(0, 255)
    buffer = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(
        buffer, format="JPEG", quality=95, **save_kwargs
    )
    return buffer.getvalue()


def _solid_jpeg(value: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT), (value, value, value)).save(
        buffer, format="JPEG", quality=92
    )
    return buffer.getvalue()


def _cut_off(data: bytes, keep: float) -> bytes:
    """`data` with its scan cut off after `keep` of it, ending with the EOI marker."""
    scan = data.index(b"\xff\xda")
    end = data.rindex(b"\xff\xd9")
    return data[: scan + int((end - scan) * keep)] + b"\xff\xd9"


def _pixels(media: Image.Image | torch.Tensor) -> np.ndarray:
    if isinstance(media, torch.Tensor):
        return media.permute(1, 2, 0).numpy()
    return np.asarray(media)


def _load_on_gpu(data: bytes):
    return (
        ImageMediaIO(image_backend="torchcodec", device="cuda").load_bytes(data).media
    )


def _assert_decoded_on_gpu_close_to_pillow(data: bytes):
    decoded = _load_on_gpu(data)
    expected = _pixels(ImageMediaIO().load_bytes(data).media)

    assert isinstance(decoded, torch.Tensor) and decoded.is_cpu
    assert _pixels(decoded).shape == expected.shape
    diff = np.abs(_pixels(decoded).astype(int) - expected.astype(int))
    assert diff.mean() < 1.0
    assert diff.max() <= 16


def test_nvjpeg_decodes_to_the_host_close_to_pillow():
    """The IDCTs of nvJPEG and libjpeg round individual pixels differently, but
    a smooth image comes out the same within a few levels."""
    _assert_decoded_on_gpu_close_to_pillow(_smooth_jpeg())


def test_nvjpeg_decodes_progressive_jpeg():
    _assert_decoded_on_gpu_close_to_pillow(_smooth_jpeg(progressive=True))


@pytest.mark.parametrize("orientation", range(1, 9))
def test_nvjpeg_applies_exif_orientation(orientation: int):
    exif = Image.Exif()
    exif[0x0112] = orientation

    _assert_decoded_on_gpu_close_to_pillow(_smooth_jpeg(exif=exif.tobytes()))


def test_nvjpeg_decodes_grayscale_jpeg_to_rgb():
    gray = Image.open(io.BytesIO(_smooth_jpeg())).convert("L")
    buffer = io.BytesIO()
    gray.save(buffer, format="JPEG", quality=95)

    _assert_decoded_on_gpu_close_to_pillow(buffer.getvalue())


def test_nvjpeg_decodes_concurrently():
    """Loading threads decode at the same time, and each gets its own image."""
    blobs = [_smooth_jpeg(shift=20 * index) for index in range(8)]

    with futures.ThreadPoolExecutor(max_workers=8) as pool:
        decoded = list(pool.map(_load_on_gpu, blobs * 4))

    for blob, tensor in zip(blobs * 4, decoded):
        expected = _pixels(ImageMediaIO().load_bytes(blob).media)
        assert np.abs(_pixels(tensor).astype(int) - expected.astype(int)).mean() < 1.0


def test_nvjpeg_discards_a_result_of_another_size(monkeypatch):
    """The pixel limit is checked against the image header, so a decode of
    another size is dropped and Pillow is used instead."""
    monkeypatch.setattr(
        image_utils,
        "torchcodec_decode_jpeg",
        lambda *args, **kwargs: torch.full(
            (3, 8, 8), 7, dtype=torch.uint8, device="cuda"
        ),
    )
    data = _smooth_jpeg()

    result = _load_on_gpu(data)

    assert isinstance(result, Image.Image)
    np.testing.assert_array_equal(
        _pixels(result), _pixels(ImageMediaIO().load_bytes(data).media)
    )


def test_truncated_jpeg_is_rejected_with_gpu_decoding():
    """A JPEG whose scan is cut off and that has no end-of-image marker must
    fail the request as it does with every other backend."""
    data = _smooth_jpeg()

    with pytest.raises(ValueError, match="Failed to load image"):
        _load_on_gpu(data[: len(data) // 2])


def test_cut_off_jpeg_does_not_show_an_earlier_image():
    """Every decoder accepts a JPEG whose scan is cut off but that ends with the
    EOI marker. The part nvJPEG cannot decode must not show the image decoded
    before it, which is what its hardware decoder returns."""
    _load_on_gpu(_solid_jpeg(255))

    decoded = _load_on_gpu(_cut_off(_solid_jpeg(16), 0.5))

    assert int(_pixels(decoded).max()) < 128


def test_other_formats_still_decode_on_the_host():
    buffer = io.BytesIO()
    Image.open(io.BytesIO(_smooth_jpeg())).save(buffer, format="PNG")

    decoded = _load_on_gpu(buffer.getvalue())

    assert isinstance(decoded, torch.Tensor) and decoded.is_cpu
    np.testing.assert_array_equal(
        _pixels(decoded), _pixels(ImageMediaIO().load_bytes(buffer.getvalue()).media)
    )
