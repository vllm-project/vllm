# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pickle
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from vllm.multimodal import media_utils
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.media_utils import validate_media_bytes, validate_media_source

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


@pytest.mark.parametrize(
    "data",
    [
        b"ffconcat version 1.0\nfile 'private.avi'\n",
        b"\xef\xbb\xbf#EXTM3U\n#EXT-X-TARGETDURATION:1\nprivate.ts\n",
        b" \xef\xbb\xbf#EXTM3U\nprivate.ts\n",
        b"v=0\r\nc=IN IP4 127.0.0.1\r\nm=video 1234 RTP/AVP 96\r\n",
        b"s=session\nc=IN IP6 ::1\n",
        b"<?xml version='1.0'?><MPD></MPD>",
        b"<MPD></MPD>",
        b"<CompositionPlaylist></CompositionPlaylist>",
        "<MPD></MPD>".encode("utf-16"),
    ],
)
@pytest.mark.parametrize("source_type", ["bytes", "buffer", "file"])
def test_media_reference_descriptions_rejected(tmp_path, data, source_type):
    """Reference formats must fail before a decoder can open another resource."""
    with pytest.raises(ValueError, match="playlists and stream descriptions"):
        if source_type == "bytes":
            validate_media_bytes(data)
        elif source_type == "buffer":
            validate_media_source(BytesIO(data))
        else:
            path = tmp_path / "media"
            path.write_bytes(data)
            validate_media_source(path)


@pytest.mark.parametrize(
    "data",
    [
        b"RIFF\x00\x00\x00\x00WAVE\nc=IN IP4 127.0.0.1\n",
        # A four-byte M2TS arrival timestamp followed by a TS null packet.
        b"\x3c\x00\x00\x00\x47\x1f\xff\x10" + b"\xff" * 184,
    ],
    ids=["riff", "m2ts"],
)
def test_binary_media_metadata_is_not_a_reference_description(tmp_path, data):
    path = tmp_path / "media"
    path.write_bytes(data)
    validate_media_bytes(data)
    validate_media_source(path)
    source = BytesIO(data)
    source.seek(8)
    validate_media_source(source)
    assert source.tell() == 8


@pytest.mark.parametrize(
    "suffix",
    [
        b"\xef\xbb\xbf   #EXTM3U\n",
        b"s=a\rc=IN IP4 ",
        b"\xef\xbb\xbf  c=IN IP6 ",
        b"<CompositionPlaylist>",
    ],
)
def test_media_file_recognizes_signatures_at_read_boundaries(tmp_path, suffix):
    path = tmp_path / "media"
    path.write_bytes(b" " * (media_utils._HEADER_READ_BYTES - 7) + suffix)

    with path.open("rb") as stream:
        stream.seek(8)
        with pytest.raises(ValueError, match="playlists and stream descriptions"):
            validate_media_source(stream)
        assert stream.tell() == 8


def test_media_file_stops_scanning_after_first_nul():
    read_cap = media_utils._HEADER_READ_BYTES
    source = BytesIO(b"a" * read_cap + b"\x00" + b"b" * (2 * read_cap))

    media_utils._validate_media_file(source)

    assert source.tell() == 2 * read_cap


def test_media_file_chunk_edge_is_not_a_line_boundary(tmp_path):
    path = tmp_path / "media"
    padding = b"a" * media_utils._HEADER_READ_BYTES
    path.write_bytes(padding + b"c=IN IP4 more\n" + padding[:-9] + b"\rc=IN IP4suffix")

    validate_media_source(path)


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
