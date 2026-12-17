# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import mimetypes
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from tempfile import NamedTemporaryFile, TemporaryDirectory

import aiohttp
import numpy as np
import pybase64 as base64
import pytest
import requests
import torch
from PIL import Image, ImageChops
from requests.adapters import HTTPAdapter
from urllib3.response import HTTPResponse

import vllm.envs as envs
from vllm.assets.base import VLLM_S3_BUCKET_URL
from vllm.connections import (
    HTTPConnection,
    HTTPResponseSizeExceededError,
    MediaRequestDownloadBudget,
)
from vllm.exceptions import VLLMUnprocessableEntityError, VLLMValidationError
from vllm.multimodal.image import convert_image_mode
from vllm.multimodal.inputs import PlaceholderRange
from vllm.multimodal.media import ImageMediaIO, MediaConnector, VideoMediaIO
from vllm.utils.mem_constants import MiB_bytes

# Test different image extensions (JPG/PNG) and formats (gray/RGB/RGBA)
TEST_IMAGE_ASSETS = [
    "2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg",  # "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg"
    "Grayscale_8bits_palette_sample_image.png",  # "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/Grayscale_8bits_palette_sample_image.png",
    "1280px-Venn_diagram_rgb.svg.png",  # "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/1280px-Venn_diagram_rgb.svg.png",
    "RGBA_comp.png",  # "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/RGBA_comp.png",
]

TEST_VIDEO_URLS = [
    f"{VLLM_S3_BUCKET_URL}/multimodal_asset/slow_traffic_small.mp4",
    f"{VLLM_S3_BUCKET_URL}/multimodal_asset/vtest.avi",
]


@pytest.fixture(scope="module")
def url_images(local_asset_server) -> dict[str, Image.Image]:
    return {
        image_url: local_asset_server.get_image_asset(image_url)
        for image_url in TEST_IMAGE_ASSETS
    }


def get_supported_suffixes() -> tuple[str, ...]:
    # We should at least test the file types mentioned in GPT-4 with Vision
    OPENAI_SUPPORTED_SUFFIXES = (".png", ".jpeg", ".jpg", ".webp", ".gif")

    # Additional file types that are supported by us
    EXTRA_SUPPORTED_SUFFIXES = (".bmp", ".tiff")

    return OPENAI_SUPPORTED_SUFFIXES + EXTRA_SUPPORTED_SUFFIXES


def _image_equals(a: Image.Image, b: Image.Image) -> bool:
    return (np.asarray(a) == np.asarray(convert_image_mode(b, a.mode))).all()


@pytest.mark.asyncio
@pytest.mark.parametrize("image_url", TEST_IMAGE_ASSETS, indirect=True)
async def test_fetch_image_http(image_url: str):
    connector = MediaConnector()

    image_sync = connector.fetch_image(image_url)
    image_async = await connector.fetch_image_async(image_url)
    assert _image_equals(image_sync, image_async)


@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("follow_redirects", "max_bytes"),
    [(True, None), (False, None), (False, 32)],
)
def test_fetch_image_http_redirect(
    monkeypatch: pytest.MonkeyPatch, follow_redirects: bool, max_bytes: int | None
) -> None:
    def image_buffer(color: str) -> BytesIO:
        buffer = BytesIO()
        Image.new("RGB", (1, 1), color).save(buffer, "PNG")
        buffer.seek(0)
        return buffer

    redirect_url = "https://example.com/redirect"
    image_url = "https://example.com/image.png"
    redirect_body = image_buffer("red")
    image_body = image_buffer("blue")
    redirect_size = redirect_body.getbuffer().nbytes
    image_size = image_body.getbuffer().nbytes
    redirect = HTTPResponse(
        body=redirect_body,
        headers={"Location": "/image.png"},
        status=302,
        preload_content=False,
    )
    final = HTTPResponse(body=image_body, status=200, preload_content=False)
    responses = {redirect_url: redirect, image_url: final}

    def send(adapter, request, **kwargs):
        return adapter.build_response(request, responses.pop(request.url))

    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setitem(vars(envs), "VLLM_MEDIA_CACHE", "")
    monkeypatch.setitem(vars(envs), "VLLM_MEDIA_URL_ALLOW_REDIRECTS", follow_redirects)
    monkeypatch.setitem(vars(envs), "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 1)
    budget = MediaRequestDownloadBudget()
    connector = MediaConnector(
        connection=HTTPConnection(),
        download_budget=budget,
        media_io_kwargs={"image": {"max_filesize_mb": max_bytes / MiB_bytes}}
        if max_bytes is not None
        else None,
    )
    if max_bytes is not None:
        with pytest.raises(HTTPResponseSizeExceededError) as exc_info:
            connector.fetch_image(redirect_url)
        assert exc_info.value.max_bytes == max_bytes
        assert exc_info.value.received_bytes == redirect_size
        assert budget.used == 0
        assert redirect.closed
        assert image_url in responses
        return

    image = connector.fetch_image(redirect_url)

    assert redirect.closed
    if follow_redirects:
        assert redirect.tell() == 0
        assert budget.used == image_size
        assert image.getpixel((0, 0)) == (0, 0, 255)
    else:
        assert image_url in responses
        assert budget.used == redirect_size
        assert image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_image_url", TEST_IMAGE_ASSETS)
@pytest.mark.parametrize("suffix", get_supported_suffixes())
async def test_fetch_image_base64(
    url_images: dict[str, Image.Image], raw_image_url: str, suffix: str
):
    connector = MediaConnector(
        # Domain restriction should not apply to data URLs.
        allowed_media_domains=[
            VLLM_S3_BUCKET_URL.removeprefix("https://"),
        ]
    )
    url_image = url_images[raw_image_url]

    try:
        mime_type = Image.MIME[Image.registered_extensions()[suffix]]
    except KeyError:
        try:
            mime_type = mimetypes.types_map[suffix]
        except KeyError:
            pytest.skip("No MIME type")

    with NamedTemporaryFile(suffix=suffix) as f:
        try:
            url_image.save(f.name)
        except Exception as e:
            if e.args[0] == "cannot write mode RGBA as JPEG":
                pytest.skip("Conversion not supported")

            raise

        base64_image = base64.b64encode(f.read()).decode("utf-8")
        data_url = f"data:{mime_type};base64,{base64_image}"

        data_image_sync = connector.fetch_image(data_url)
        if _image_equals(url_image, Image.open(f)):
            assert _image_equals(url_image, data_image_sync)
        else:
            pass  # Lossy format; only check that image can be opened

        data_image_async = await connector.fetch_image_async(data_url)
        assert _image_equals(data_image_sync, data_image_async)


@pytest.mark.asyncio
async def test_fetch_image_keep_original_mode():
    """media_io_kwargs can disable the default RGB conversion."""
    # RGBA image: opaque black pixel on a fully transparent background
    rgba_image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    rgba_image.putpixel((2, 2), (0, 0, 0, 255))
    buffer = BytesIO()
    rgba_image.save(buffer, "PNG")
    data_url = (
        f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"
    )

    # Default behavior: RGBA is composited onto a white background
    default_image = MediaConnector().fetch_image(data_url)
    assert default_image.mode == "RGB"
    assert default_image.getpixel((0, 0)) == (255, 255, 255)
    assert default_image.getpixel((2, 2)) == (0, 0, 0)

    # image_mode=None via media_io_kwargs: original mode is preserved
    connector = MediaConnector(media_io_kwargs={"image": {"image_mode": None}})
    image_sync = connector.fetch_image(data_url)
    image_async = await connector.fetch_image_async(data_url)
    for image in (image_sync, image_async):
        assert image.mode == "RGBA"
        assert image.getpixel((0, 0)) == (0, 0, 0, 0)
        assert image.getpixel((2, 2)) == (0, 0, 0, 255)


@pytest.mark.asyncio
@pytest.mark.parametrize("image_url", TEST_IMAGE_ASSETS, indirect=True)
async def test_fetch_image_local_files(image_url: str):
    connector = MediaConnector()

    with TemporaryDirectory() as temp_dir:
        local_connector = MediaConnector(allowed_local_media_path=temp_dir)

        origin_image = connector.fetch_image(image_url)
        origin_image.save(
            os.path.join(temp_dir, os.path.basename(image_url)),
            quality=100,
            icc_profile=origin_image.info.get("icc_profile"),
        )

        image_async = await local_connector.fetch_image_async(
            f"file://{temp_dir}/{os.path.basename(image_url)}"
        )
        image_sync = local_connector.fetch_image(
            f"file://{temp_dir}/{os.path.basename(image_url)}"
        )
        # Check that the images are equal
        assert not ImageChops.difference(image_sync, image_async).getbbox()

        with pytest.raises(ValueError, match="must be a subpath"):
            await local_connector.fetch_image_async(
                f"file://{temp_dir}/../{os.path.basename(image_url)}"
            )
        with pytest.raises(VLLMValidationError, match="Cannot load local files"):
            await connector.fetch_image_async(
                f"file://{temp_dir}/../{os.path.basename(image_url)}"
            )

        with pytest.raises(ValueError, match="must be a subpath"):
            local_connector.fetch_image(
                f"file://{temp_dir}/../{os.path.basename(image_url)}"
            )
        with pytest.raises(VLLMValidationError, match="Cannot load local files"):
            connector.fetch_image(f"file://{temp_dir}/../{os.path.basename(image_url)}")


@pytest.mark.asyncio
async def test_fetch_image_local_files_relative_allowed_path(tmp_path, monkeypatch):
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    image_path = media_dir / "image.png"
    Image.new("RGB", (1, 1), color=(255, 0, 0)).save(image_path)

    monkeypatch.chdir(tmp_path)
    local_connector = MediaConnector(allowed_local_media_path="media")

    image_sync = local_connector.fetch_image(image_path.as_uri())
    image_async = await local_connector.fetch_image_async(image_path.as_uri())

    assert image_sync.size == (1, 1)
    assert not ImageChops.difference(image_sync, image_async).getbbox()


@pytest.mark.asyncio
@pytest.mark.parametrize("image_url", [TEST_IMAGE_ASSETS[0]], indirect=True)
async def test_fetch_image_local_files_with_space_in_name(image_url: str):
    connector = MediaConnector()

    with TemporaryDirectory() as temp_dir:
        local_connector = MediaConnector(allowed_local_media_path=temp_dir)

        origin_image = connector.fetch_image(image_url)
        filename = "file name with space.jpg"
        origin_image.save(
            os.path.join(temp_dir, filename),
            quality=100,
            icc_profile=origin_image.info.get("icc_profile"),
        )

        try:
            image_async = await local_connector.fetch_image_async(
                f"file://{temp_dir}/{filename}"
            )
            image_sync = local_connector.fetch_image(f"file://{temp_dir}/{filename}")
        except FileNotFoundError as e:
            pytest.fail(f"Failed to fetch image with space in name: {e}")
        # Check that the images are equal
        assert not ImageChops.difference(image_sync, image_async).getbbox()


@pytest.mark.asyncio
async def test_fetch_image_data_url_with_params():
    """RFC 2397 allows parameters between the mediatype and the base64
    marker; they must not be rejected or leak into the media type."""
    connector = MediaConnector()

    image = Image.new("RGB", (4, 4), color=(255, 0, 0))
    with NamedTemporaryFile(suffix=".png") as f:
        image.save(f.name)
        base64_image = base64.b64encode(f.read()).decode("utf-8")

    data_url = f"data:image/png;charset=utf-8;base64,{base64_image}"
    image_sync = connector.fetch_image(data_url)
    image_async = await connector.fetch_image_async(data_url)
    assert _image_equals(image_sync, image_async)


@pytest.mark.asyncio
@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
async def test_fetch_image_data_url_enforces_file_size():
    buffer = BytesIO()
    Image.new("RGB", (1, 1), color=(255, 0, 0)).save(buffer, format="PNG")
    image_bytes = buffer.getvalue() + bytes(1 << 20)
    image_url = f"data:image/png;base64,{base64.b64encode(image_bytes).decode()}"
    connector = MediaConnector(media_io_kwargs={"image": {"max_filesize_mb": 1}})

    with pytest.raises(VLLMValidationError, match="max_filesize_mb") as exc_info:
        connector.fetch_image(image_url)
    assert exc_info.value.parameter == "max_filesize_mb"

    with pytest.raises(VLLMValidationError, match="max_filesize_mb") as exc_info:
        await connector.fetch_image_async(image_url)
    assert exc_info.value.parameter == "max_filesize_mb"


@pytest.mark.asyncio
@pytest.mark.cpu_test
@pytest.mark.skip_global_cleanup
async def test_fetch_image_http_enforces_file_size():
    buffer = BytesIO()
    Image.new("RGB", (1, 1), color=(255, 0, 0)).save(buffer, format="PNG")
    image_bytes = buffer.getvalue() + bytes(1 << 20)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(image_bytes)))
            self.end_headers()
            try:
                self.wfile.write(image_bytes)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def log_message(self, fmt: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    connector = MediaConnector(media_io_kwargs={"image": {"max_filesize_mb": 1}})
    image_url = f"http://127.0.0.1:{server.server_port}/oversized.png"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with pytest.raises(VLLMValidationError) as exc_info:
            connector.fetch_image(image_url)
        assert exc_info.value.parameter == "max_filesize_mb"

        with pytest.raises(VLLMValidationError) as exc_info:
            await connector.fetch_image_async(image_url)
        assert exc_info.value.parameter == "max_filesize_mb"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_fetch_image_data_url_malformed():
    connector = MediaConnector()

    with pytest.raises(ValueError, match="missing ','"):
        connector.fetch_image("data:image/png;base64")

    with pytest.raises(NotImplementedError, match="base64"):
        connector.fetch_image("data:text/plain,hello")

    # ";base64" requires the ";"; here "base64" is a (bogus) media type.
    with pytest.raises(NotImplementedError, match="base64"):
        connector.fetch_image("data:base64,aGVsbG8=")

    # Strict RFC 2397 grammar: lowercase "base64", no whitespace.
    with pytest.raises(NotImplementedError, match="base64"):
        connector.fetch_image("data:image/png;BASE64,aGVsbG8=")

    with pytest.raises(NotImplementedError, match="base64"):
        connector.fetch_image("data:image/png; base64,aGVsbG8=")


@pytest.mark.asyncio
async def test_fetch_image_error_conversion():
    connector = MediaConnector()
    broken_img = "data:image/png;base64,aGVsbG9fdmxsbV9jb21tdW5pdHkK"

    # PIL.UnidentifiedImageError should be converted to ValueError
    with pytest.raises(ValueError):
        await connector.fetch_image_async(broken_img)

    with pytest.raises(ValueError):
        connector.fetch_image(broken_img)


@pytest.mark.flaky(reruns=3, reruns_delay=5)
@pytest.mark.asyncio
@pytest.mark.parametrize("video_url", TEST_VIDEO_URLS)
@pytest.mark.parametrize("num_frames", [-1, 32, 1800])
async def test_fetch_video_http(video_url: str, num_frames: int):
    connector = MediaConnector(
        media_io_kwargs={
            "video": {
                "num_frames": num_frames,
            }
        }
    )

    try:
        video_sync, metadata_sync = connector.fetch_video(video_url)
        video_async, metadata_async = await connector.fetch_video_async(video_url)
    except TimeoutError as e:
        pytest.skip(f"Timeout fetching video (CI network flakiness): {e}")

    assert np.array_equal(video_sync, video_async)
    assert metadata_sync == metadata_async


@pytest.mark.asyncio
async def test_fetch_video_io_defaults_yield_to_media_io_kwargs(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.multimodal.media import connector as connector_module

    seen: list[dict] = []

    class _RecordingVideoIO:
        def __init__(self, image_io, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(connector_module, "VideoMediaIO", _RecordingVideoIO)
    connector = MediaConnector(media_io_kwargs={"video": {"max_frames": 16}})
    monkeypatch.setattr(connector, "load_from_url", lambda *a, **k: None)

    async def _load_async(*a, **k):
        return None

    monkeypatch.setattr(connector, "load_from_url_async", _load_async)
    defaults = {"max_frames": 384, "min_frames": 4}

    connector.fetch_video("data:video/mp4;base64,", video_io_defaults=defaults)
    await connector.fetch_video_async(
        "data:video/mp4;base64,", video_io_defaults=defaults
    )

    assert seen == [{"max_frames": 16, "min_frames": 4}] * 2


@pytest.mark.flaky(reruns=3, reruns_delay=5)
@pytest.mark.asyncio
@pytest.mark.parametrize("video_url", TEST_VIDEO_URLS)
@pytest.mark.parametrize("max_duration", [1, 60, 1800])
@pytest.mark.parametrize("requested_fps", [2, 24])
async def test_fetch_video_http_with_dynamic_loader(
    video_url: str,
    max_duration: int,
    requested_fps: int,
    monkeypatch: pytest.MonkeyPatch,
):
    with monkeypatch.context() as m:
        m.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv_dynamic")
        connector = MediaConnector(
            media_io_kwargs={
                "video": {
                    "max_duration": max_duration,
                    "requested_fps": requested_fps,
                }
            }
        )

        try:
            video_sync, metadata_sync = connector.fetch_video(video_url)
            video_async, metadata_async = await connector.fetch_video_async(video_url)
        except TimeoutError as e:
            pytest.skip(f"Timeout fetching video (CI network flakiness): {e}")

        assert np.array_equal(video_sync, video_async)
        assert metadata_sync == metadata_async
        assert metadata_sync["video_backend"] == "opencv_dynamic"


@pytest.mark.parametrize(
    "is_embed,start_idx,end_idx,expected",
    [
        (None, 2, 4, (2, 4)),
        (
            torch.tensor([False, True, False, True, True]),
            3,
            5,
            (1, 3),
        ),
        (
            torch.tensor([False, True, False, True, True]),
            0,
            2,
            (0, 1),
        ),
        (
            torch.tensor([True, False, True, False]),
            2,
            2,
            (1, 1),
        ),
    ],
)
def test_placeholder_range_get_embeds_indices_in_range(
    is_embed, start_idx, end_idx, expected
):
    length = len(is_embed) if is_embed is not None else 5
    pr = PlaceholderRange(offset=0, length=length, is_embed=is_embed)
    assert pr.get_embeds_indices_in_range(start_idx, end_idx) == expected


@pytest.mark.parametrize(
    "offset,is_embed,expected",
    [
        (0, None, [(0, 4)]),
        (
            2,
            torch.tensor([False, True, False, True, True]),
            [(3, 3), (5, 6)],
        ),
        (0, torch.tensor([True, True, True, True]), [(0, 3)]),
        (0, torch.tensor([False, False, False, False]), []),
    ],
)
def test_placeholder_range_extract_embeds_range(offset, is_embed, expected):
    length = len(is_embed) if is_embed is not None else 5
    pr = PlaceholderRange(offset=offset, length=length, is_embed=is_embed)
    assert pr.extract_embeds_range() == expected


@pytest.mark.flaky(reruns=3, reruns_delay=5)
@pytest.mark.asyncio
@pytest.mark.parametrize("video_url", TEST_VIDEO_URLS)
@pytest.mark.parametrize("num_frames", [-1, 32, 1800])
async def test_allowed_media_domains(video_url: str, num_frames: int):
    connector = MediaConnector(
        media_io_kwargs={
            "video": {
                "num_frames": num_frames,
            }
        },
        allowed_media_domains=[
            VLLM_S3_BUCKET_URL.removeprefix("https://"),
        ],
    )

    try:
        video_sync, metadata_sync = connector.fetch_video(video_url)
        video_async, metadata_async = await connector.fetch_video_async(video_url)
    except TimeoutError as e:
        pytest.skip(f"Timeout fetching video (CI network flakiness): {e}")

    assert np.array_equal(video_sync, video_async)
    assert metadata_sync == metadata_async

    disallowed_url = "https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png"
    with pytest.raises(ValueError):
        _, _ = connector.fetch_video(disallowed_url)

    with pytest.raises(ValueError):
        _, _ = await connector.fetch_video_async(disallowed_url)


@pytest.mark.asyncio
async def test_ssrf_bypass_backslash_in_url(local_asset_server):
    """Verify that backslash-@ URL parsing confusion cannot bypass the
    allowed_media_domains check (GHSA-v359-jj2v-j536).

    urllib3.parse_url() and aiohttp/yarl disagree on how to parse a
    backslash before `@`.  urllib3 treats `\\` as part of the path
    (encoding it as `%5C`), while yarl treats it as a userinfo
    separator, changing the effective host.  The fix normalises the URL
    through urllib3 *before* handing it to aiohttp so both layers agree.
    """
    port = local_asset_server.port
    asset = TEST_IMAGE_ASSETS[0]

    # Craft the bypass payload: urllib3 sees host=127.0.0.1, but an
    # un-patched aiohttp would see host=example.com.
    bypass_url = f"http://127.0.0.1:{port}\\@example.com/{asset}"

    connector = MediaConnector(
        allowed_media_domains=["127.0.0.1"],
    )

    # After the fix the request is made to 127.0.0.1 (the local asset
    # server) using the normalised URL.  The normalised path will be
    # /%5C@example.com/<asset> which won't match any file the server
    # knows about, so we expect an HTTP error — but crucially NOT a
    # successful fetch from example.com. The local server answers 5xx,
    # which is reported as 422 once the fetch retries are exhausted.
    with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
        connector.fetch_image(bypass_url)
    assert isinstance(exc_info.value.__cause__, requests.exceptions.HTTPError)

    with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
        await connector.fetch_image_async(bypass_url)
    assert isinstance(exc_info.value.__cause__, aiohttp.ClientResponseError)


@pytest.mark.asyncio
async def test_ssrf_bypass_backslash_disallowed_domain():
    """The reverse direction: even when the *attacker-controlled* host
    appears in the urllib3-parsed hostname position the allowlist must
    still block it.
    """
    # urllib3.parse_url sees host=example.com which is NOT in the
    # allowlist, so this must be rejected before any request is made.
    bypass_url = "https://example.com\\@safe.example.org/image.png"

    connector = MediaConnector(
        allowed_media_domains=["safe.example.org"],
    )

    with pytest.raises(ValueError, match="allowed domains"):
        connector.fetch_image(bypass_url)

    with pytest.raises(ValueError, match="allowed domains"):
        await connector.fetch_image_async(bypass_url)


def _make_cached_connector(cache_dir, *, max_mb=10, ttl_hours=24):
    """Create a MediaConnector with caching enabled via monkeypatched internals.

    We bypass __init__'s env-var path and wire up the cache fields directly
    so tests don't depend on environment variables. URLs in these tests are
    only used as cache keys (hashed to derive filenames); no HTTP requests
    are made.
    """
    connector = MediaConnector()
    connector._media_cache_dir = cache_dir
    connector._media_cache_max_bytes = max_mb * 1024 * 1024
    connector._media_cache_ttl_secs = ttl_hours * 3600
    return connector


def test_cache_put_and_get():
    """Basic round-trip: put bytes, get them back."""
    with TemporaryDirectory() as cache_dir:
        connector = _make_cached_connector(cache_dir)
        url = "https://example.com/image.png"
        data = b"fake-image-bytes"

        connector._put_cached_bytes(url, data)
        cached = connector._get_cached_bytes(url)
        assert cached == data


def test_cache_ttl_expiry():
    """Entries older than TTL are evicted on read."""
    with TemporaryDirectory() as cache_dir:
        connector = _make_cached_connector(cache_dir, ttl_hours=24)
        url = "https://example.com/old.png"
        data = b"old-data"

        connector._put_cached_bytes(url, data)

        # Backdate the file's mtime so it appears expired
        cache_path = connector._media_cache_path(url)
        expired_time = time.time() - (25 * 3600)  # 25 hours ago
        os.utime(cache_path, (expired_time, expired_time))

        assert connector._get_cached_bytes(url) is None
        assert not cache_path.exists()


def test_cache_lru_eviction():
    """Oldest entries are evicted when cache exceeds size budget."""
    with TemporaryDirectory() as cache_dir:
        # Set a very small max size: 100 bytes
        connector = _make_cached_connector(cache_dir, max_mb=0)
        connector._media_cache_max_bytes = 100

        # Write three 50-byte entries (total 150 > 100 budget)
        urls = [f"https://example.com/{i}.png" for i in range(3)]
        for i, url in enumerate(urls):
            connector._put_cached_bytes(url, b"x" * 50)
            # Stagger mtime so eviction order is deterministic
            path = connector._media_cache_path(url)
            os.utime(path, (time.time() + i, time.time() + i))

        # The oldest entry (urls[0]) should have been evicted
        assert connector._get_cached_bytes(urls[0]) is None
        # The newest entries should still be present
        assert connector._get_cached_bytes(urls[2]) == b"x" * 50


def test_cache_ttl_eviction_during_write():
    """_maybe_evict removes expired files even if under size budget."""
    with TemporaryDirectory() as cache_dir:
        connector = _make_cached_connector(cache_dir, ttl_hours=1)
        url_old = "https://example.com/stale.png"
        url_new = "https://example.com/fresh.png"

        connector._put_cached_bytes(url_old, b"stale")
        # Backdate old entry past TTL
        old_path = connector._media_cache_path(url_old)
        expired_time = time.time() - (2 * 3600)
        os.utime(old_path, (expired_time, expired_time))

        # Writing a new entry triggers _maybe_evict
        connector._put_cached_bytes(url_new, b"fresh")

        assert not old_path.exists()
        assert connector._get_cached_bytes(url_new) == b"fresh"


def test_put_cached_bytes_missing_dir():
    """_put_cached_bytes does not crash when the cache dir disappears."""
    with TemporaryDirectory() as cache_dir:
        connector = _make_cached_connector(cache_dir)
        # Remove the directory to simulate it disappearing at runtime
        shutil.rmtree(cache_dir)

        # Should not raise (graceful degradation)
        connector._put_cached_bytes("https://example.com/x.png", b"data")


def test_get_cached_bytes_file_deleted_before_read():
    """_get_cached_bytes returns None if the file vanishes mid-read."""
    with TemporaryDirectory() as cache_dir:
        connector = _make_cached_connector(cache_dir)
        url = "https://example.com/vanish.png"

        connector._put_cached_bytes(url, b"data")
        # Delete the file to simulate concurrent eviction
        connector._media_cache_path(url).unlink()

        assert connector._get_cached_bytes(url) is None


@pytest.fixture
def cached_image_eviction(local_asset_server, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_MEDIA_CACHE", str(tmp_path))
    # Each write keeps only its own entry, so a second image evicts the first.
    monkeypatch.setenv("VLLM_MEDIA_CACHE_MAX_SIZE_MB", "0")
    monkeypatch.setenv("VLLM_MEDIA_CACHE_TTL_HOURS", "24")
    reader = MediaConnector()
    writer = MediaConnector()
    url = local_asset_server.url_for("RGBA_comp.png")
    other_url = local_asset_server.url_for("Grayscale_8bits_palette_sample_image.png")
    writer.fetch_image(other_url)

    cache_path = reader._media_cache_path(url)

    @contextmanager
    def evict_after_stat():
        stat_done = threading.Event()
        eviction_done = threading.Event()
        original_stat = os.stat

        def stat_then_wait(path, *args, **kwargs):
            result = original_stat(path, *args, **kwargs)
            if path == cache_path and not stat_done.is_set():
                stat_done.set()
                assert eviction_done.wait(timeout=10)
            return result

        def evict():
            try:
                assert stat_done.wait(timeout=10)
                writer.fetch_image(other_url)
                assert not cache_path.exists()
            finally:
                eviction_done.set()

        with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
            patch.setattr(os, "stat", stat_then_wait)
            eviction = pool.submit(evict)
            try:
                yield
            finally:
                eviction.result(timeout=10)
        assert stat_done.is_set()

    return reader, url, evict_after_stat


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_fetch_image_cache_evicted_after_stat(cached_image_eviction, use_async):
    """Concurrent eviction must fall back to downloading a valid image."""
    reader, url, evict_after_stat = cached_image_eviction
    expected = reader.fetch_image(url)
    cache_path = reader._media_cache_path(url)
    cached_bytes = cache_path.read_bytes()
    old_time = time.time() - 60
    os.utime(cache_path, (old_time, old_time))
    assert _image_equals(reader.fetch_image(url), expected)
    assert cache_path.stat().st_mtime > old_time

    with evict_after_stat():
        image = (
            await reader.fetch_image_async(url)
            if use_async
            else reader.fetch_image(url)
        )

    assert _image_equals(image, expected)
    assert cache_path.read_bytes() == cached_bytes
    assert _image_equals(reader.fetch_image(url), expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_fetch_video_with_audio_loads_source_once(
    monkeypatch: pytest.MonkeyPatch, use_async: bool
):
    import vllm.multimodal.media.connector as connector_module

    payload = b"shared-video-payload"
    budget = MediaRequestDownloadBudget()
    connector = MediaConnector(download_budget=budget)
    calls: list[str] = []

    def get_bytes(url: str, **kwargs: object) -> bytes:
        calls.append(url)
        budget.charge(len(payload))
        return payload

    async def async_get_bytes(url: str, **kwargs: object) -> bytes:
        calls.append(url)
        budget.charge(len(payload))
        return payload

    monkeypatch.setattr(connector, "_get_cached_bytes", lambda _url: None)
    monkeypatch.setattr(connector, "_put_cached_bytes", lambda _url, _data: None)
    monkeypatch.setattr(connector.connection, "get_bytes", get_bytes)
    monkeypatch.setattr(connector.connection, "async_get_bytes", async_get_bytes)

    seen_video: list[bytes] = []
    seen_audio: list[bytes] = []
    monkeypatch.setattr(
        connector_module.VideoMediaIO,
        "load_bytes",
        lambda _self, data: seen_video.append(data) or "video",
    )
    monkeypatch.setattr(
        connector_module.AudioMediaIO,
        "load_bytes",
        lambda _self, data: seen_audio.append(data) or ("audio", 16000),
    )

    url = "https://example.test/video.mp4"
    if use_async:
        video, audio = await connector.fetch_video_with_audio_async(url)
    else:
        video, audio = connector.fetch_video_with_audio(url)

    assert calls == [url]
    assert video == "video"
    assert audio == ("audio", 16000)
    assert seen_video == [payload]
    assert seen_audio == [payload]
    assert budget.used == len(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("url_kind", ["data", "file"])
async def test_fetch_video_with_audio_shares_data_and_file_urls(
    tmp_path, monkeypatch: pytest.MonkeyPatch, use_async: bool, url_kind: str
):
    import vllm.multimodal.media.connector as connector_module

    payload = b"shared-video-payload"
    if url_kind == "data":
        url = "data:video/mp4;base64," + base64.b64encode(payload).decode()
    else:
        video_path = tmp_path / "video.mp4"
        video_path.write_bytes(payload)
        url = video_path.as_uri()

    connector = MediaConnector(allowed_local_media_path=str(tmp_path))
    seen_video: list[bytes] = []
    seen_audio: list[bytes] = []
    monkeypatch.setattr(
        connector_module.VideoMediaIO,
        "load_bytes",
        lambda _self, data: seen_video.append(data) or "video",
    )
    monkeypatch.setattr(
        connector_module.AudioMediaIO,
        "load_bytes",
        lambda _self, data: seen_audio.append(data) or ("audio", 16000),
    )

    if use_async:
        video, audio = await connector.fetch_video_with_audio_async(url)
    else:
        video, audio = connector.fetch_video_with_audio(url)

    assert video == "video"
    assert audio == ("audio", 16000)
    assert seen_video == [payload]
    assert seen_audio == [payload]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("url_kind", ["data", "file"])
async def test_fetch_video_enforces_file_size_for_data_and_file_urls(
    tmp_path, use_async: bool, url_kind: str
):
    payload = b"\x00" * (MiB_bytes + 1)
    if url_kind == "data":
        url = "data:video/mp4;base64," + base64.b64encode(payload).decode()
    else:
        video_path = tmp_path / "oversized.mp4"
        video_path.write_bytes(payload)
        url = video_path.as_uri()

    connector = MediaConnector(
        media_io_kwargs={"video": {"max_filesize_mb": 1}},
        allowed_local_media_path=str(tmp_path),
    )

    with pytest.raises(VLLMValidationError, match="max_filesize_mb") as exc_info:
        if use_async:
            await connector.fetch_video_async(url)
        else:
            connector.fetch_video(url)
    assert exc_info.value.parameter == "max_filesize_mb"


def test_video_media_io_default_size_limit_from_env(monkeypatch: pytest.MonkeyPatch):
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 1)
    image_io = ImageMediaIO()
    assert VideoMediaIO(image_io).get_max_bytes() == MiB_bytes
    assert VideoMediaIO(image_io, max_filesize_mb=0).get_max_bytes() is None
