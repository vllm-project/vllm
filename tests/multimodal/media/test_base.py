# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import pickle
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vllm.multimodal.image import convert_image_mode
from vllm.multimodal.media import ImageMediaIO, MediaWithBytes

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


def test_media_with_bytes_pickle_roundtrip():
    """Regression test for pickle/unpickle of MediaWithBytes.

    Verifies that MediaWithBytes can be pickled and unpickled without
    RecursionError. See: https://github.com/vllm-project/vllm/issues/30818
    """
    original_image = Image.open(ASSETS_DIR / "image1.png").convert("RGB")
    original_bytes = b"test_bytes_data"

    wrapper = MediaWithBytes(media=original_image, original_bytes=original_bytes)

    # Verify attribute delegation works before pickling
    assert wrapper.width == original_image.width
    assert wrapper.height == original_image.height
    assert wrapper.mode == original_image.mode

    # Pickle and unpickle (this would cause RecursionError before the fix)
    pickled = pickle.dumps(wrapper)
    unpickled = pickle.loads(pickled)

    # Verify the unpickled object works correctly
    assert unpickled.original_bytes == original_bytes
    assert unpickled.media.width == original_image.width
    assert unpickled.media.height == original_image.height

    # Verify attribute delegation works after unpickling
    assert unpickled.width == original_image.width
    assert unpickled.height == original_image.height
    assert unpickled.mode == original_image.mode


@pytest.mark.parametrize("fmt", ["PNG", "TGA"])
def test_rgba_palette_survives_pickle(fmt):
    buffer = BytesIO()
    image = Image.new("RGBA", (8, 8), (100, 100, 100, 0))
    if fmt == "TGA":
        image = image.convert("P")
    image.save(buffer, fmt)
    loaded = ImageMediaIO(image_mode="P" if fmt == "PNG" else None).load_bytes(
        buffer.getvalue()
    )
    for item in (loaded, pickle.loads(pickle.dumps(loaded))):
        assert item.media.convert("RGBA").getpixel((0, 0)) == (100, 100, 100, 0)


@pytest.mark.parametrize("remove_key", [False, True])
@pytest.mark.parametrize(
    "entries, mode", [(0, "RGB"), (1, "RGB"), (8, "RGB"), (1, "RGBA")]
)
def test_effective_palette_survives_pickle(remove_key, entries, mode):
    image = Image.new("P", (8, 8), 1)
    image.putpalette(bytes([0, 0, 0, 255][: len(mode)] * entries), mode)
    image.info["transparency"] = 1
    loaded = MediaWithBytes(image, b"")
    loaded.media.convert("RGBA")
    assert copy.copy(loaded).media is image
    assert image.palette is not None and image.palette.mode == mode
    if remove_key:
        del loaded.media.info["transparency"]
    else:
        loaded.media.info["transparency"] = 0
    restored = pickle.loads(pickle.dumps(loaded))
    expected = convert_image_mode(loaded.media, "RGB")
    assert convert_image_mode(restored.media, "RGB").tobytes() == expected.tobytes()


def test_empty_palette_survives_pickle():
    buffer = BytesIO()
    Image.new("P", (8, 8), 1).save(buffer, "TGA")
    loaded = ImageMediaIO(image_mode=None).load_bytes(buffer.getvalue())
    restored = pickle.loads(pickle.dumps(loaded))
    assert convert_image_mode(restored.media, "RGB").getpixel((0, 0)) == (0, 0, 0)


def test_cmyk_palette_survives_pickle():
    image = Image.new("P", (8, 8), 1)
    image.putpalette([7, 100, 150, 240] * 20, "CMYK")
    restored = pickle.loads(pickle.dumps(MediaWithBytes(image, b"")))
    assert restored.media.convert("RGB").tobytes() == image.convert("RGB").tobytes()


def test_numpy_image_layout_survives_pickle():
    image = np.zeros((41, 3, 3), dtype=np.uint8).transpose(2, 0, 1)
    restored = pickle.loads(pickle.dumps(MediaWithBytes(image, b"")))
    assert restored.channels_first is True
    np.testing.assert_array_equal(restored.media, image)
