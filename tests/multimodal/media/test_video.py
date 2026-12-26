# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import io
import os
import sys
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
import pybase64
import pytest
import torch
from PIL import Image

import vllm.envs as envs
from vllm.assets.base import get_vllm_public_assets
from vllm.assets.video import (
    video_get_metadata,
    video_to_ndarrays,
    video_to_pil_images_list,
)
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media import ImageMediaIO, VideoMediaIO
from vllm.multimodal.media.base import MediaDecodedBudget
from vllm.multimodal.video import (
    PYNVVIDEOCODEC_VIDEO_BACKEND,
    VIDEO_LOADER_REGISTRY,
    VideoLoader,
)
from vllm.multimodal.video_decoders.pynvvideocodec import (
    PyNvVideoCodecVideoBackendMixin,
    _pynvvc_frames_to_nhwc,
)
from vllm.utils.mem_constants import MiB_bytes

from ..utils import cosine_similarity, create_video_from_image, normalize_image

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


@VIDEO_LOADER_REGISTRY.register("assert_10_frames_1_fps")
class Assert10Frames1FPSVideoLoader(VideoLoader):
    @classmethod
    def load_bytes(
        cls, data: bytes, num_frames: int = -1, fps: float = -1.0, **kwargs
    ) -> npt.NDArray:
        assert num_frames == 10, "bad num_frames"
        assert fps == 1.0, "bad fps"
        return FAKE_OUTPUT_2


@pytest.mark.skip_global_cleanup
def test_video_request_budget_counts_torch_frames(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 16)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget))
    frames = torch.zeros((2, 2, 2, 3), dtype=torch.uint8)
    video_io.video_loader = SimpleNamespace(load_bytes=lambda *_args, **_kwargs: frames)

    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        video_io.load_bytes(b"video")


@pytest.mark.skip_global_cleanup
def test_video_media_io_max_filesize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 1)
    image_io = ImageMediaIO()
    assert VideoMediaIO(image_io).get_max_bytes() == MiB_bytes
    assert VideoMediaIO(image_io, max_filesize_mb=0).get_max_bytes() is None

    oversized = b"\x00" * (MiB_bytes + 1)
    video_path = tmp_path / "oversized.mp4"
    video_path.write_bytes(oversized)
    video_io = VideoMediaIO(image_io, max_filesize_mb=1)

    with pytest.raises(VLLMValidationError, match="max_filesize_mb") as exc_info:
        video_io.load_bytes(oversized)
    assert exc_info.value.parameter == "max_filesize_mb"
    with pytest.raises(VLLMValidationError, match="max_filesize_mb"):
        video_io.load_base64("video/mp4", pybase64.b64encode(oversized).decode())
    with pytest.raises(VLLMValidationError, match="max_filesize_mb"):
        video_io.load_file(video_path)


def _write_opencv_test_video(tmp_path: Path, side: int, num_frames: int) -> bytes:
    image_path = f"{tmp_path}/budget_frame.png"
    Image.new("RGB", (side, side), color=(0, 0, 0)).save(image_path)
    video_path = f"{tmp_path}/budget_video.mp4"
    create_video_from_image(image_path, video_path, num_frames=num_frames)
    return Path(video_path).read_bytes()


@pytest.mark.skip_global_cleanup
def test_video_request_budget_rejects_before_decoding(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """An oversized sample is rejected before its frames are allocated."""
    data = _write_opencv_test_video(tmp_path, side=512, num_frames=8)
    frame_bytes = 512 * 512 * 3
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 4 * frame_bytes)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget), num_frames=-1)

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
            video_io.load_bytes(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 2 * frame_bytes
    assert budget.used == 0


@pytest.mark.skip_global_cleanup
def test_video_request_budget_charges_decoded_frames_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    data = _write_opencv_test_video(tmp_path, side=32, num_frames=8)
    frame_bytes = 32 * 32 * 3
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 4 * frame_bytes)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget), num_frames=4)

    frames, _ = video_io.load_bytes(data).media

    assert frames.shape == (4, 32, 32, 3)
    assert budget.used == frames.nbytes


@pytest.mark.skip_global_cleanup
def test_video_request_budget_rejects_repeated_frames_before_copying(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """EmbeddingGemma2 repeats decoded frames to fill the requested indices.

    A 1 fps clip of two frames sampled at 60 fps decodes two frames and
    repeats them 32 times. The copies are charged before they are allocated.
    """
    data = _write_opencv_test_video(tmp_path, side=512, num_frames=2)
    frame_bytes = 512 * 512 * 3
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 4 * frame_bytes)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(
        ImageMediaIO(decoded_budget=budget),
        video_backend="embedding_gemma2",
        fps=60,
        max_frames=32,
    )

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
            video_io.load_bytes(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Decoding the two frames needs a few frames of buffers. The copies would
    # need 32 frames.
    assert peak < 8 * frame_bytes


@pytest.mark.skip_global_cleanup
def test_video_request_budget_charges_repeated_frames_once(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    data = _write_opencv_test_video(tmp_path, side=32, num_frames=2)
    frame_bytes = 32 * 32 * 3
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 32 * frame_bytes)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(
        ImageMediaIO(decoded_budget=budget),
        video_backend="embedding_gemma2",
        fps=60,
        max_frames=32,
    )

    frames, metadata = video_io.load_bytes(data).media

    assert frames.shape == (32, 32, 32, 3)
    assert set(metadata["frames_indices"]) == {0, 1}
    assert budget.used == frames.nbytes


def test_video_media_io_kwargs(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_VIDEO_LOADER_BACKEND", "assert_10_frames_1_fps")
        imageio = ImageMediaIO()

        # Verify that different args pass/fail assertions as expected.
        videoio = VideoMediaIO(imageio, num_frames=10, fps=1.0)
        _ = videoio.load_bytes(b"test")

        videoio = VideoMediaIO(imageio, num_frames=10, fps=1.0, not_used="not_used")
        _ = videoio.load_bytes(b"test")

        with pytest.raises(AssertionError, match="bad num_frames"):
            videoio = VideoMediaIO(imageio, **{})
            _ = videoio.load_bytes(b"test")

        with pytest.raises(AssertionError, match="bad num_frames"):
            videoio = VideoMediaIO(imageio, num_frames=9, fps=1.0)
            _ = videoio.load_bytes(b"test")

        with pytest.raises(AssertionError, match="bad fps"):
            videoio = VideoMediaIO(imageio, num_frames=10, fps=2.0)
            _ = videoio.load_bytes(b"test")


@pytest.mark.parametrize("is_color", [True, False])
@pytest.mark.parametrize("fourcc, ext", [("mp4v", "mp4"), ("XVID", "avi")])
def test_opencv_video_io_colorspace(tmp_path, is_color: bool, fourcc: str, ext: str):
    """Test all functions that use OpenCV for video I/O return RGB format.
    Both RGB and grayscale videos are tested.
    """
    image_path = get_vllm_public_assets(
        filename="stop_sign.jpg", s3_prefix="vision_model_images"
    )
    image = Image.open(image_path)

    if not is_color:
        image_path = Path(tmp_path) / "test_grayscale_image.png"
        image = image.convert("L")
        image.save(image_path)
        # Convert to gray RGB for comparison
        image = image.convert("RGB")
    video_path = f"{tmp_path}/test_RGB_video.{ext}"
    create_video_from_image(
        str(image_path),
        video_path,
        num_frames=2,
        is_color=is_color,
        fourcc=fourcc,
    )

    frames = video_to_ndarrays(video_path)
    for frame in frames:
        sim = cosine_similarity(
            normalize_image(np.array(frame)), normalize_image(np.array(image))
        )
        assert np.sum(np.isnan(sim)) / sim.size < 0.001
        assert np.nanmean(sim) > 0.99

    pil_frames = video_to_pil_images_list(video_path)
    for frame in pil_frames:
        sim = cosine_similarity(
            normalize_image(np.array(frame)), normalize_image(np.array(image))
        )
        assert np.sum(np.isnan(sim)) / sim.size < 0.001
        assert np.nanmean(sim) > 0.99

    io_frames, _ = VideoMediaIO(ImageMediaIO()).load_file(Path(video_path))
    for frame in io_frames:
        sim = cosine_similarity(
            normalize_image(np.array(frame)), normalize_image(np.array(image))
        )
        assert np.sum(np.isnan(sim)) / sim.size < 0.001
        assert np.nanmean(sim) > 0.99


def test_opencv_video_metadata_matches_sampled_frame_timeline(tmp_path):
    image_path = f"{tmp_path}/test_metadata_image.png"
    Image.new("RGB", (8, 8), color=(255, 0, 0)).save(image_path)
    video_path = f"{tmp_path}/test_metadata_video.mp4"
    create_video_from_image(image_path, video_path, num_frames=10, fps=5.0)

    metadata = video_get_metadata(video_path, num_frames=4)

    assert metadata["fps"] == pytest.approx(5.0)
    assert metadata["duration"] == pytest.approx(2.0)
    assert metadata["frames_indices"] == [0, 3, 6, 9]
    assert metadata["total_num_frames"] == 4


def _media_opencv_decode_worker_abort(*args, **kwargs):
    """Module-level abort so spawn can pickle the worker for VideoMediaIO tests."""
    os._exit(1)


def test_video_media_io_survives_opencv_decode_worker_abort(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    """VideoMediaIO rejects a crashed OpenCV child instead of dying itself."""
    from vllm.multimodal.video_decoders import opencv as opencv_decoders

    monkeypatch.setenv("VLLM_VIDEO_LOADER_BACKEND", "opencv")
    opencv_decoders._reset_decode_pool()

    data = _write_opencv_test_video(tmp_path, side=8, num_frames=6)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget), num_frames=4)
    with monkeypatch.context() as m:
        m.setattr(
            opencv_decoders, "_decode_opencv_worker", _media_opencv_decode_worker_abort
        )
        with pytest.raises(ValueError, match="terminated unexpectedly"):
            video_io.load_bytes(data)
    assert budget.used == 0

    frames, metadata = video_io.load_bytes(data).media
    assert frames.shape[0] == 4
    assert budget.used == frames.nbytes
    assert metadata["video_backend"] == "opencv"


NUM_FRAMES = 10
FAKE_OUTPUT_1 = np.random.rand(NUM_FRAMES, 1280, 720, 3)
FAKE_OUTPUT_2 = np.random.rand(NUM_FRAMES, 1280, 720, 3)


@VIDEO_LOADER_REGISTRY.register("test_video_backend_override_1")
class TestVideoBackendOverride1(VideoLoader):
    """Test loader that returns FAKE_OUTPUT_1 to verify backend selection."""

    @classmethod
    def load_bytes(
        cls, data: bytes, num_frames: int = -1, **kwargs
    ) -> tuple[npt.NDArray, dict]:
        return FAKE_OUTPUT_1, {"video_backend": "test_video_backend_override_1"}


@VIDEO_LOADER_REGISTRY.register("test_video_backend_override_2")
class TestVideoBackendOverride2(VideoLoader):
    """Test loader that returns FAKE_OUTPUT_2 to verify backend selection."""

    @classmethod
    def load_bytes(
        cls, data: bytes, num_frames: int = -1, **kwargs
    ) -> tuple[npt.NDArray, dict]:
        return FAKE_OUTPUT_2, {"video_backend": "test_video_backend_override_2"}


def test_video_media_io_backend_kwarg_override(monkeypatch: pytest.MonkeyPatch):
    """Test that video_backend kwarg can override the VLLM_VIDEO_LOADER_BACKEND
    environment variable.

    This allows users to dynamically select a different video backend
    via --media-io-kwargs without changing the global env var, which is
    useful when plugins set a default backend but a specific request
    needs a different one.
    """
    with monkeypatch.context() as m:
        # Set the env var to one backend
        m.setenv("VLLM_VIDEO_LOADER_BACKEND", "test_video_backend_override_1")

        imageio = ImageMediaIO()

        # Without video_backend kwarg, should use env var backend
        videoio_default = VideoMediaIO(imageio, num_frames=10)
        frames_default, metadata_default = videoio_default.load_bytes(b"test")
        np.testing.assert_array_equal(frames_default, FAKE_OUTPUT_1)
        assert metadata_default["video_backend"] == "test_video_backend_override_1"

        # With video_backend kwarg, should override env var
        videoio_override = VideoMediaIO(
            imageio, num_frames=10, video_backend="test_video_backend_override_2"
        )
        frames_override, metadata_override = videoio_override.load_bytes(b"test")
        np.testing.assert_array_equal(frames_override, FAKE_OUTPUT_2)
        assert metadata_override["video_backend"] == "test_video_backend_override_2"


def test_video_media_io_backend_kwarg_not_passed_to_loader(
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that video_backend kwarg is consumed by VideoMediaIO and NOT passed
    through to the underlying video loader's load_bytes method.

    This ensures the kwarg is properly popped from kwargs before forwarding.
    """

    @VIDEO_LOADER_REGISTRY.register("test_reject_video_backend_kwarg")
    class RejectVideoBackendKwargLoader(VideoLoader):
        """Test loader that fails if video_backend is passed through."""

        @classmethod
        def load_bytes(
            cls, data: bytes, num_frames: int = -1, **kwargs
        ) -> tuple[npt.NDArray, dict]:
            # This should never receive video_backend in kwargs
            if "video_backend" in kwargs:
                raise AssertionError(
                    "video_backend should be consumed by VideoMediaIO, "
                    "not passed to loader"
                )
            return FAKE_OUTPUT_1, {"received_kwargs": list(kwargs.keys())}

    with monkeypatch.context() as m:
        m.setenv("VLLM_VIDEO_LOADER_BACKEND", "test_reject_video_backend_kwarg")

        imageio = ImageMediaIO()

        # Even when video_backend is provided, it should NOT be passed to loader
        videoio = VideoMediaIO(
            imageio,
            num_frames=10,
            video_backend="test_reject_video_backend_kwarg",
            other_kwarg="should_pass_through",
        )

        # This should NOT raise AssertionError
        frames, metadata = videoio.load_bytes(b"test")
        np.testing.assert_array_equal(frames, FAKE_OUTPUT_1)
        # Verify other kwargs are still passed through
        assert "other_kwarg" in metadata["received_kwargs"]


def test_video_media_io_backend_env_var_fallback(monkeypatch: pytest.MonkeyPatch):
    """Test that when video_backend kwarg is None or not provided,
    VideoMediaIO falls back to VLLM_VIDEO_LOADER_BACKEND env var.
    """
    with monkeypatch.context() as m:
        m.setenv("VLLM_VIDEO_LOADER_BACKEND", "test_video_backend_override_2")

        imageio = ImageMediaIO()

        # Explicit None should fall back to env var
        videoio_none = VideoMediaIO(imageio, num_frames=10, video_backend=None)
        frames_none, metadata_none = videoio_none.load_bytes(b"test")
        np.testing.assert_array_equal(frames_none, FAKE_OUTPUT_2)
        assert metadata_none["video_backend"] == "test_video_backend_override_2"

        # Not providing video_backend should also fall back to env var
        videoio_missing = VideoMediaIO(imageio, num_frames=10)
        frames_missing, metadata_missing = videoio_missing.load_bytes(b"test")
        np.testing.assert_array_equal(frames_missing, FAKE_OUTPUT_2)
        assert metadata_missing["video_backend"] == "test_video_backend_override_2"


def _make_jpeg_b64_frames(n: int, width: int = 8, height: int = 8) -> list[str]:
    """Return *n* tiny base64-encoded JPEG frames."""
    frames: list[str] = []
    for i in range(n):
        img = Image.new("RGB", (width, height), color=(i % 256, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        frames.append(pybase64.b64encode(buf.getvalue()).decode("ascii"))
    return frames


@pytest.mark.parametrize(
    "fps_kwargs", [{}, {"fps": 0}, {"fps": -1}], ids=["unset", "fps0", "fps-1"]
)
def test_load_base64_jpeg_returns_metadata(fps_kwargs: dict):
    """Regression test: load_base64 with video/jpeg must return metadata.

    Previously, base64 JPEG frame sequences returned an empty dict for
    metadata, which broke downstream consumers that rely on fields like
    total_num_frames and fps. See PR #37301.

    fps <= 0 is treated as unset, so it must give the same metadata.
    """
    num_test_frames = 3

    b64_frames = _make_jpeg_b64_frames(num_test_frames)
    data = ",".join(b64_frames)

    imageio = ImageMediaIO()
    videoio = VideoMediaIO(imageio, num_frames=num_test_frames, **fps_kwargs)
    frames, metadata = videoio.load_base64("video/jpeg", data)

    # Frames array shape: (num_frames, H, W, 3)
    assert frames.shape[0] == num_test_frames

    # All required metadata keys must be present
    required_keys = {
        "total_num_frames",
        "fps",
        "duration",
        "video_backend",
        "frames_indices",
        "do_sample_frames",
    }
    assert required_keys.issubset(metadata.keys()), (
        f"Missing metadata keys: {required_keys - metadata.keys()}"
    )

    assert metadata["total_num_frames"] == num_test_frames
    assert metadata["video_backend"] == "jpeg_sequence"
    assert metadata["frames_indices"] == list(range(num_test_frames))
    assert metadata["do_sample_frames"] is False
    # Default fps=1 → duration == num_frames
    assert metadata["fps"] == 1.0
    assert metadata["duration"] == float(num_test_frames)


def test_load_base64_jpeg_sets_io_config():
    """Decode settings that altered the frames must travel with the item so
    they participate in the processor cache key (see `MediaWithBytes`)."""
    data = ",".join(_make_jpeg_b64_frames(2))

    default = VideoMediaIO(ImageMediaIO(), num_frames=2)
    default_item = default.load_base64("video/jpeg", data)
    assert default_item.io_config is not None
    assert default_item.io_config["num_frames"] == 2
    assert default_item.io_config["video_backend"] == default.video_loader_backend
    assert default_item.io_config["image_io"]["image_mode"] == "RGB"

    # Same payload, different frame decoding options: the decoded frames may
    # differ, so the item must not share a cache key with the default one.
    no_convert = VideoMediaIO(ImageMediaIO(image_mode=None), num_frames=2)
    assert no_convert.load_base64("video/jpeg", data).io_config != (
        default_item.io_config
    )


def test_load_bytes_sets_io_config():
    """The video loader's sampling options must be recorded on the item."""
    videoio = VideoMediaIO(ImageMediaIO(), num_frames=4, fps=2.0)
    videoio.video_loader = SimpleNamespace(
        load_bytes=lambda data, **kwargs: np.zeros((4, 8, 8, 3), dtype=np.uint8)
    )

    item = videoio.load_bytes(b"encoded video")

    assert item.io_config is not None
    assert item.io_config["num_frames"] == 4
    assert item.io_config["video_kwargs"] == {"fps": 2.0}


def test_load_base64_jpeg_enforces_num_frames_limit():
    """Frames beyond num_frames must be truncated in the video/jpeg path.

    Without the limit an attacker can send thousands of base64 JPEG frames
    in a single request and exhaust server memory (OOM).
    """
    num_frames_limit = 4
    sent_frames = 20

    b64_frames = _make_jpeg_b64_frames(sent_frames)
    data = ",".join(b64_frames)

    imageio = ImageMediaIO()
    videoio = VideoMediaIO(imageio, num_frames=num_frames_limit)
    frames, metadata = videoio.load_base64("video/jpeg", data)

    assert frames.shape[0] == num_frames_limit
    assert metadata["total_num_frames"] == num_frames_limit
    assert metadata["frames_indices"] == list(range(num_frames_limit))


def test_load_base64_jpeg_no_limit_when_num_frames_negative():
    """When num_frames is -1, all frames should be loaded without truncation."""
    sent_frames = 10

    b64_frames = _make_jpeg_b64_frames(sent_frames)
    data = ",".join(b64_frames)

    imageio = ImageMediaIO()
    videoio = VideoMediaIO(imageio, num_frames=-1)
    frames, metadata = videoio.load_base64("video/jpeg", data)

    assert frames.shape[0] == sent_frames
    assert metadata["total_num_frames"] == sent_frames
    assert metadata["frames_indices"] == list(range(sent_frames))


def test_load_base64_jpeg_raises_on_zero_num_frames():
    """num_frames=0 is invalid and should raise ValueError."""
    b64_frames = _make_jpeg_b64_frames(3)
    data = ",".join(b64_frames)

    imageio = ImageMediaIO()
    videoio = VideoMediaIO(imageio, num_frames=0)

    with pytest.raises(ValueError, match="num_frames must be greater than 0 or -1"):
        videoio.load_base64("video/jpeg", data)


@pytest.mark.parametrize("fps", [float("nan"), float("inf"), float("-inf")])
def test_load_base64_jpeg_raises_on_non_finite_fps(fps: float):
    data = ",".join(_make_jpeg_b64_frames(3))
    videoio = VideoMediaIO(ImageMediaIO(), num_frames=3, fps=fps)

    with pytest.raises(ValueError, match="fps must be a finite number"):
        videoio.load_base64("video/jpeg", data)


def test_pynvvideocodec_unrelated_error_propagates(
    monkeypatch: pytest.MonkeyPatch,
):
    class FakePyNvVCException(Exception):
        pass

    fake_nvc = SimpleNamespace(PyNvVCException=FakePyNvVCException)
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", fake_nvc)
    original_error = RuntimeError("GPU decoder unavailable")

    def raise_unrelated_error(cls, file_path, nvc, max_width, max_height, **kwargs):
        raise original_error

    monkeypatch.setattr(
        PyNvVideoCodecVideoBackendMixin,
        "_validate_decoder_caps",
        classmethod(lambda cls, file_path, nvc, **kwargs: (4096, 4096)),
    )
    monkeypatch.setattr(
        PyNvVideoCodecVideoBackendMixin,
        "_read_source_metadata",
        classmethod(raise_unrelated_error),
    )

    with pytest.raises(RuntimeError) as exc_info:
        PyNvVideoCodecVideoBackendMixin.decode_frames_pynvvideocodec(
            None,
            b"video",
            None,
        )

    assert exc_info.value is original_error


# ---------------------------------------------------------------------------
# GPU video backend policy tests
# ---------------------------------------------------------------------------


class TestMergeKwargsGpuBackendPolicy:
    """Verify that merge_kwargs blocks request-level GPU backend selection
    when the static (engine-level) config did not configure that backend."""

    def test_pynvvideocodec_requires_gpu(self):
        assert VIDEO_LOADER_REGISTRY.backend_requires_gpu(PYNVVIDEOCODEC_VIDEO_BACKEND)

    def test_strips_video_backend_pynv_when_not_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs=None,
            runtime_kwargs={"video_backend": "pynvvideocodec"},
        )
        assert "video_backend" not in result

    def test_strips_backend_pynv_when_not_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"num_frames": 16},
            runtime_kwargs={"backend": "pynvvideocodec"},
        )
        assert result.get("backend") != "pynvvideocodec"

    def test_preserves_video_backend_pynv_when_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"video_backend": "pynvvideocodec"},
            runtime_kwargs={"video_backend": "pynvvideocodec", "num_frames": 8},
        )
        assert result["video_backend"] == "pynvvideocodec"
        assert result["num_frames"] == 8

    def test_preserves_backend_pynv_when_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"backend": "pynvvideocodec"},
            runtime_kwargs={"backend": "pynvvideocodec"},
        )
        assert result["backend"] == "pynvvideocodec"

    def test_strips_request_level_hw_decoders_when_not_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"video_backend": "pynvvideocodec"},
            runtime_kwargs={"hw_decoders": 4},
        )
        assert "hw_decoders" not in result

    def test_prevents_request_level_hw_decoders_override(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={
                "video_backend": "pynvvideocodec",
                "hw_decoders": 2,
            },
            runtime_kwargs={"hw_decoders": 4},
        )
        assert result["hw_decoders"] == 2

    def test_prevents_request_level_pynv_dimension_override(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={
                "backend": "pynvvideocodec",
                "max_width": 3840,
                "max_height": 2160,
            },
            runtime_kwargs={"max_width": 1920, "max_height": 1080},
        )
        assert result["max_width"] == 3840
        assert result["max_height"] == 2160

    @pytest.mark.parametrize("backend", ["opencv", "torchcodec"])
    def test_software_video_backend_passes_through(self, backend: str):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs=None,
            runtime_kwargs={"video_backend": backend},
        )
        assert result["video_backend"] == backend

    @pytest.mark.parametrize("backend", ["opencv"])
    def test_software_codec_backend_passes_through(self, backend: str):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs=None,
            runtime_kwargs={"backend": backend},
        )
        assert result["backend"] == backend

    def test_strips_both_keys_independently(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs=None,
            runtime_kwargs={
                "video_backend": "pynvvideocodec",
                "backend": "pynvvideocodec",
                "num_frames": 4,
            },
        )
        assert "video_backend" not in result
        assert result.get("backend") != "pynvvideocodec"
        assert result["num_frames"] == 4

    def test_other_kwargs_preserved_when_gpu_backend_stripped(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"fps": 2},
            runtime_kwargs={
                "video_backend": "pynvvideocodec",
                "num_frames": 16,
            },
        )
        assert "video_backend" not in result
        assert result["num_frames"] == 16

    def test_static_pynv_with_different_runtime_gpu_backend(self):
        """If static sets pynv via video_backend but runtime tries to set it
        via the codec-level 'backend' key (without a static match), strip it."""
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"video_backend": "pynvvideocodec"},
            runtime_kwargs={"backend": "pynvvideocodec"},
        )
        assert result.get("backend") != "pynvvideocodec"
        assert result["video_backend"] == "pynvvideocodec"

    def test_deepstream_requires_gpu(self):
        assert VIDEO_LOADER_REGISTRY.backend_requires_gpu("deepstream")

    def test_strips_backend_deepstream_when_not_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs=None,
            runtime_kwargs={"backend": "deepstream"},
        )
        assert result.get("backend") != "deepstream"

    def test_preserves_backend_deepstream_when_static(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"backend": "deepstream"},
            runtime_kwargs={"backend": "deepstream", "num_frames": 8},
        )
        assert result["backend"] == "deepstream"
        assert result["num_frames"] == 8

    def test_strips_pool_size_from_runtime(self):
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"backend": "deepstream"},
            runtime_kwargs={"backend": "deepstream", "pool_size": 4},
        )
        assert "pool_size" not in result

    def test_unknown_backend_not_treated_as_gpu(self):
        assert not VIDEO_LOADER_REGISTRY.backend_requires_gpu("totally_unknown")

    def test_strips_request_level_device(self):
        """The decode device is a startup-only knob: a request must not move
        decoding onto the GPU when the startup config did not opt in, nor off
        it when it did."""
        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"backend": "torchcodec"},
            runtime_kwargs={"device": "cuda"},
        )
        assert "device" not in result

        result = VideoMediaIO.merge_kwargs(
            default_kwargs={"backend": "torchcodec", "device": "cuda"},
            runtime_kwargs={"device": "cpu", "num_frames": 8},
        )
        assert result["device"] == "cuda"
        assert result["num_frames"] == 8


@pytest.mark.parametrize(
    "default_kwargs",
    [
        {"backend": "torchcodec", "device": "cuda", "seek_mode": "approximate"},
        {"backend": "pynvvideocodec", "hw_decoders": 2},
    ],
)
def test_switching_backend_drops_stale_codec_options(default_kwargs):
    """Codec-specific options from the static config must not leak into a
    different codec backend selected per-request, where they would fail the
    new backend's option validation."""
    result = VideoMediaIO.merge_kwargs(
        default_kwargs={**default_kwargs, "num_frames": 8},
        runtime_kwargs={"backend": "opencv"},
    )
    assert result == {"backend": "opencv", "num_frames": 8}


def test_same_backend_keeps_codec_options():
    result = VideoMediaIO.merge_kwargs(
        default_kwargs={"backend": "torchcodec", "device": "cuda"},
        runtime_kwargs={"backend": "torchcodec", "num_frames": 8},
    )
    assert result["device"] == "cuda"
    assert result["num_frames"] == 8


@pytest.mark.parametrize("layout", ["nhwc", "nchw"])
def test_pynvvc_frames_normalized_to_nhwc(layout: str):
    """PyNvVideoCodec frame batches are normalized to NHWC regardless of the
    per-frame layout the decoder emits (it has varied across versions), so the
    HF video processors (which materialize a PIL image per frame) receive the
    same NHWC shape as every other video backend."""
    torch = pytest.importorskip("torch")

    n, h, w, c = 4, 5, 6, 3
    nhwc = torch.arange(n * h * w * c, dtype=torch.uint8).reshape(n, h, w, c)
    frames = nhwc if layout == "nhwc" else nhwc.permute(0, 3, 1, 2).contiguous()

    out = _pynvvc_frames_to_nhwc(frames)

    assert out.shape == (n, h, w, c)
    assert out.is_contiguous()
    assert torch.equal(out, nhwc)  # content preserved / correctly transposed


def _jpeg_sequence_b64(count: int, side: int) -> str:
    """A `video/jpeg` payload: `count` identical JPEG frames, comma separated."""
    buf = io.BytesIO()
    Image.new("RGB", (side, side), color=(0, 0, 0)).save(buf, format="JPEG")
    b64 = pybase64.b64encode(buf.getvalue()).decode()
    return ",".join([b64] * count)


def test_video_jpeg_budget_rejects_before_stacking(
    monkeypatch: pytest.MonkeyPatch,
):
    """`np.stack` allocates a second copy of every frame.

    ImageMediaIO charges each decoded frame as `w * h * 4`; the stacked array is
    `w * h * 3` per frame on top of that. A budget that covers only the frames
    must still refuse the sequence.
    """
    side, count = 32, 4
    frame_bytes = side * side * 4
    stacked_bytes = side * side * 3 * count
    monkeypatch.setattr(
        envs,
        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES",
        frame_bytes * count + stacked_bytes - 1,
    )
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget), num_frames=count)

    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        video_io.load_base64("video/jpeg", _jpeg_sequence_b64(count, side))


def test_video_jpeg_budget_charges_stacked_output(
    monkeypatch: pytest.MonkeyPatch,
):
    side, count = 32, 4
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 1 << 20)
    budget = MediaDecodedBudget()
    video_io = VideoMediaIO(ImageMediaIO(decoded_budget=budget), num_frames=count)

    frames, metadata = video_io.load_base64(
        "video/jpeg", _jpeg_sequence_b64(count, side)
    ).media

    assert frames.shape == (count, side, side, 3)
    assert metadata["video_backend"] == "jpeg_sequence"
    # Per-frame decodes plus the stacked output.
    assert budget.used == side * side * 4 * count + frames.nbytes


# ------------------ server video frame limit (max_num_frames) ------------------ #
FRAME_LIMIT = {"num_frames": 128, "fps": 2, "max_num_frames": 128}


@pytest.mark.parametrize("num_frames", [129, 1024])
def test_video_frame_limit_rejects_requests_above_it(num_frames):
    from vllm.exceptions import VLLMValidationError

    with pytest.raises(VLLMValidationError, match="exceeds the maximum"):
        VideoMediaIO.merge_kwargs(FRAME_LIMIT, {"num_frames": num_frames})


def test_video_frame_limit_accepts_all_frames_requests():
    """All frames (num_frames=-1) is checked against the video's real count."""
    merged = VideoMediaIO.merge_kwargs(FRAME_LIMIT, {"num_frames": -1})
    video_io = VideoMediaIO(ImageMediaIO(), **merged)
    assert video_io.num_frames == -1
    assert video_io.max_num_frames == 128


@pytest.mark.skip_global_cleanup
def test_video_frame_limit_all_frames_served_when_video_fits(tmp_path):
    data = _write_opencv_test_video(tmp_path, side=32, num_frames=8)
    video_io = VideoMediaIO(ImageMediaIO(), num_frames=-1, max_num_frames=8)

    frames, _ = video_io.load_bytes(data).media

    assert frames.shape[0] == 8


@pytest.mark.skip_global_cleanup
def test_video_frame_limit_all_frames_rejected_before_decoding(tmp_path):
    from vllm.exceptions import VLLMValidationError

    data = _write_opencv_test_video(tmp_path, side=512, num_frames=8)
    frame_bytes = 512 * 512 * 3
    video_io = VideoMediaIO(ImageMediaIO(), num_frames=-1, max_num_frames=4)

    tracemalloc.start()
    try:
        with pytest.raises(VLLMValidationError, match="has 8 frames"):
            video_io.load_bytes(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 2 * frame_bytes


def test_video_frame_limit_all_frames_base64_jpeg():
    from vllm.exceptions import VLLMValidationError

    data = ",".join(_make_jpeg_b64_frames(6))
    within = VideoMediaIO(ImageMediaIO(), num_frames=-1, max_num_frames=6)
    frames, _ = within.load_base64("video/jpeg", data)
    assert frames.shape[0] == 6

    above = VideoMediaIO(ImageMediaIO(), num_frames=-1, max_num_frames=4)
    with pytest.raises(VLLMValidationError, match="has 6 frames"):
        above.load_base64("video/jpeg", data)


def test_video_frame_limit_accepts_requests_within_it_unchanged():
    merged = VideoMediaIO.merge_kwargs(FRAME_LIMIT, {"num_frames": 64})
    video_io = VideoMediaIO(ImageMediaIO(), **merged)
    # Served exactly as asked: no clamping, and fps is not forced on it.
    assert video_io.num_frames == 64
    assert "fps" not in video_io.kwargs
    assert "max_num_frames" not in video_io.kwargs
    # fps only lowers the sampled frame count, so any fps is accepted.
    merged = VideoMediaIO.merge_kwargs(FRAME_LIMIT, {"fps": 30})
    assert VideoMediaIO(ImageMediaIO(), **merged).kwargs["fps"] == 30


def test_video_frame_limit_cannot_be_raised_by_a_request():
    merged = VideoMediaIO.merge_kwargs(
        FRAME_LIMIT, {"num_frames": 100, "max_num_frames": 4096}
    )
    assert merged["max_num_frames"] == 128


def test_video_server_default_must_respect_frame_limit():
    with pytest.raises(ValueError, match="max_num_frames"):
        VideoMediaIO(ImageMediaIO(), num_frames=256, max_num_frames=128)


def test_video_without_frame_limit_is_unchanged():
    merged = VideoMediaIO.merge_kwargs({"num_frames": 32}, {"num_frames": 1024})
    assert VideoMediaIO(ImageMediaIO(), **merged).num_frames == 1024
