# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from io import BytesIO

import numpy as np
import pytest
import torch
from PIL import Image

from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.image import convert_image_mode
from vllm.multimodal.media.image import ImageMediaIO
from vllm.multimodal.parse import (
    AudioProcessorItems,
    ImageEmbeddingItems,
    ImageProcessorItems,
    MultiModalDataParser,
    VideoProcessorItems,
)
from vllm.multimodal.utils import encode_video_url, fetch_video

H, W = 480, 640


class AudioMetadataParser(MultiModalDataParser):
    embedding_fields = {
        "audio": {"audio_embeds": "values", "audio_num_tokens": "metadata"},
    }


@pytest.mark.parametrize("allow_missing", [False, True])
def test_audio_metadata_requires_ec_consumer(allow_missing):
    parser = AudioMetadataParser(allow_missing_mm_embeddings=allow_missing)
    data = {"audio_num_tokens": torch.tensor([[3], [5]])}
    if not allow_missing:
        with pytest.raises(ValueError, match="audio_embeds"):
            parser.parse_mm_data({"audio": data})
    else:
        items = parser.parse_mm_data({"audio": data})["audio"]
        assert len(items) == 2
        assert items.get(1)["audio_num_tokens"].item() == 5
        assert items.get_processor_data() == {}


@pytest.mark.parametrize("counts", [[0], [-1], [1.5], [True], [[1, 2]]])
def test_audio_metadata_rejects_invalid_token_counts(counts):
    parser = AudioMetadataParser(allow_missing_mm_embeddings=True)
    with pytest.raises(ValueError, match="positive integer"):
        parser.parse_mm_data({"audio": {"audio_num_tokens": torch.tensor(counts)}})


def test_audio_metadata_checks_supplied_embedding_lengths():
    parser = AudioMetadataParser()
    data = {
        "audio_num_tokens": torch.tensor([3, 5]),
        "audio_embeds": [torch.zeros(3, 8), torch.zeros(5, 8)],
    }
    assert len(parser.parse_mm_data({"audio": data})["audio"]) == 2
    data["audio_num_tokens"] = torch.tensor([3, 4])
    with pytest.raises(ValueError, match="does not match"):
        parser.parse_mm_data({"audio": data})


@pytest.mark.parametrize("requires_grad", [False, True])
def test_parse_audio_tensor_detaches_before_numpy(requires_grad):
    """Audio tensors are accepted even when they require gradients."""
    parser = MultiModalDataParser()
    audio = torch.tensor([0.1, 0.2], requires_grad=requires_grad)

    items = parser.parse_mm_data({"audio": audio})["audio"]

    np.testing.assert_array_equal(items.get(0), audio.detach().numpy())


@pytest.mark.cpu_test
@pytest.mark.parametrize("use_torch", [False, True])
def test_parse_2d_audio_is_one_item(use_torch):
    """A 2-D waveform is one multi-channel clip, not a batch of mono clips.

    `normalize_audio` documents (channels, time) and (time, channels) as a
    single clip. Iterating the array instead produced one item per row, which
    later failed the item-count check against the single audio placeholder.
    """
    audio = torch.zeros(16, 2) if use_torch else np.zeros((16, 2))

    items = MultiModalDataParser().parse_mm_data({"audio": audio})["audio"]

    assert len(items) == 1
    assert items.get(0).shape == (16, 2)


@pytest.mark.parametrize(
    "modality,shape",
    [
        ("image", (3, 8, 8)),
        ("video", (2, 8, 8, 3)),
        ("audio", (1, 4, 8)),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_hash_parsed_tensor_with_grad(modality, shape, device):
    """Image, video, and embedding tensors remain hashable with gradients."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")

    tensor = torch.arange(np.prod(shape), device=device).reshape(shape).float()
    tensor.requires_grad_()
    data = {modality: [tensor]} if modality == "image" else {modality: tensor}
    items = MultiModalDataParser().parse_mm_data(data)[modality]
    item = items.get_all_items_for_hash()[0]
    assert isinstance(item, torch.Tensor)

    actual = MultiModalHasher.hash_kwargs("blake3", **{modality: item})
    expected = MultiModalHasher.hash_kwargs("blake3", **{modality: item.detach()})

    assert actual == expected


@pytest.mark.parametrize(
    "image",
    [
        Image.new("RGB", (W, H)),
        # HWC, e.g. from np.array(PIL.Image)
        np.zeros((H, W, 3), dtype=np.uint8),
        torch.zeros((H, W, 3), dtype=torch.uint8),
        # CHW, standard PyTorch / numpy convention
        np.zeros((3, H, W), dtype=np.uint8),
        torch.zeros((3, H, W), dtype=torch.uint8),
    ],
)
def test_image_size_hwc_chw(image):
    """Image sizes must be channel-layout agnostic.

    `get_image_size` determines the multimodal placeholder count; reading an
    HWC array (the layout `np.array(PIL.Image)` produces) as CHW yields a
    bogus size and a placeholder/embedding count mismatch at inference time.
    """
    items = ImageProcessorItems([image])

    assert items.get_image_size(0) == (W, H)


@pytest.mark.parametrize("shape", [(3, 16, 4), (3, 2, 1), (4, 16, 3), (1, 2, 1)])
@pytest.mark.skip_global_cleanup
def test_image_size_narrow_chw_tensor(shape):
    """Narrow PyTorch images remain CHW when their width looks like channels."""
    image = torch.zeros(shape, dtype=torch.uint8)
    items = MultiModalDataParser().parse_mm_data({"image": [image]})["image"]

    assert isinstance(items, ImageProcessorItems)
    assert items.get_image_size(0) == (shape[2], shape[1])


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.skip_global_cleanup
def test_parse_image_normalizes_negative_strides(axis):
    """Flipped NumPy images are contiguous before reaching HF processors."""
    image = np.arange(H * W * 3, dtype=np.uint8).reshape(H, W, 3)
    flipped = np.flip(image, axis=axis)

    items = MultiModalDataParser().parse_mm_data({"image": flipped})["image"]
    parsed = items.get(0)

    assert all(stride >= 0 for stride in parsed.strides)
    assert parsed.flags.c_contiguous
    np.testing.assert_array_equal(parsed, flipped)


@pytest.mark.skip_global_cleanup
def test_parse_image_preserves_positive_stride_numpy_array():
    """Positive-stride arrays remain zero-copy through image parsing."""
    image = np.zeros((H, W, 3), dtype=np.uint8)
    view = image[:, ::2]

    items = MultiModalDataParser().parse_mm_data({"image": view})["image"]

    assert items.get(0) is view


@pytest.mark.parametrize(
    "array",
    [
        np.zeros((H, W, 1), dtype=np.uint8),
        np.zeros((H, W, 2), dtype=np.uint8),
        np.zeros((H, W, 4), dtype=np.uint8),
    ],
)
@pytest.mark.skip_global_cleanup
def test_parse_image_normalizes_array_to_rgb(array):
    """In-memory arrays follow the same RGB rule as PIL inputs."""
    items = MultiModalDataParser().parse_mm_data({"image": array})["image"]

    assert items.get(0).shape == (H, W, 3)


@pytest.mark.parametrize(
    "tensor",
    [
        torch.zeros((H, W, 1), dtype=torch.uint8),
        torch.zeros((H, W, 2), dtype=torch.uint8),
        torch.zeros((H, W, 4), dtype=torch.uint8),
    ],
)
@pytest.mark.skip_global_cleanup
def test_parse_image_normalizes_tensor_to_rgb(tensor):
    """Tensor inputs follow the same RGB rule as arrays and PIL."""
    items = MultiModalDataParser().parse_mm_data({"image": tensor})["image"]

    parsed = items.get(0)
    assert isinstance(parsed, torch.Tensor)
    assert tuple(parsed.shape) == (H, W, 3)


@pytest.mark.parametrize("channels", [1, 2, 4])
@pytest.mark.skip_global_cleanup
def test_parse_image_narrow_hwc_tensor_matches_array(channels):
    """Short HWC tensors use the same layout and RGB normalization as arrays."""
    image = torch.arange(2 * 16 * channels, dtype=torch.uint8).reshape(2, 16, channels)
    parser = MultiModalDataParser()
    tensor_items = parser.parse_mm_data({"image": image})["image"]
    array_items = parser.parse_mm_data({"image": image.numpy()})["image"]

    assert isinstance(tensor_items, ImageProcessorItems)
    parsed_tensor = tensor_items.get(0)
    assert tuple(parsed_tensor.shape) == (2, 16, 3)
    np.testing.assert_array_equal(parsed_tensor.numpy(), array_items.get(0))
    assert tensor_items.get_image_size(0) == (16, 2)


@pytest.mark.skip_global_cleanup
def test_parse_image_preserves_rgb_tensor():
    """Three-channel uint8 tensors stay zero-copy."""
    image = torch.zeros((H, W, 3), dtype=torch.uint8)

    items = MultiModalDataParser().parse_mm_data({"image": image})["image"]

    assert items.get(0) is image


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("shape", [(H, W, 3), (3, H, W), (1, H, W)])
def test_parse_image_tensor_dispatch(shape):
    """uint8 HWC/CHW tensors are images; float 3-D tensors stay embeddings."""
    image = torch.zeros(shape, dtype=torch.uint8)
    items = MultiModalDataParser().parse_mm_data({"image": image})["image"]
    assert isinstance(items, ImageProcessorItems)
    assert items.get_image_size(0) == (W, H)

    embeds = torch.zeros((2, 4, 8), dtype=torch.float32)
    items = MultiModalDataParser().parse_mm_data({"image": embeds})["image"]
    assert isinstance(items, ImageEmbeddingItems)


@pytest.mark.skip_global_cleanup
def test_parse_image_forms_agree_on_rgba():
    """PIL, ndarray and MediaIO yield identical pixels for the same image."""
    image = Image.new("RGBA", (W, H), (10, 20, 30, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    forms = {
        "pil": image,
        "ndarray": np.asarray(image),
        "tensor": torch.from_numpy(np.asarray(image)),
        "media_io": ImageMediaIO().load_bytes(buffer.getvalue()),
    }
    parsed = {
        name: np.asarray(
            MultiModalDataParser().parse_mm_data({"image": value})["image"].get(0)
        )
        for name, value in forms.items()
    }

    for name, result in parsed.items():
        np.testing.assert_array_equal(result, parsed["media_io"], err_msg=name)


@pytest.mark.skip_global_cleanup
def test_parse_image_leaves_non_uint8_arrays_unchanged():
    """Arrays that MediaIO could not have produced pass through untouched."""
    image = np.zeros((H, W, 3), dtype=np.float32)

    items = MultiModalDataParser().parse_mm_data({"image": image})["image"]

    assert items.get(0) is image


@pytest.mark.parametrize("axis", [0, 1, 2, 3])
@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.skip_global_cleanup
def test_parse_video_normalizes_negative_strides(axis, with_metadata):
    """Flipped NumPy videos are contiguous before reaching HF processors."""
    video = np.arange(2 * H * W * 3, dtype=np.uint8).reshape(2, H, W, 3)
    flipped = np.flip(video, axis=axis)
    data = (flipped, {"fps": 1.0}) if with_metadata else flipped

    items = MultiModalDataParser().parse_mm_data({"video": data})["video"]
    parsed = items.get(0)

    assert all(stride >= 0 for stride in parsed.strides)
    assert parsed.flags.c_contiguous
    np.testing.assert_array_equal(parsed, flipped)


@pytest.mark.skip_global_cleanup
def test_parse_video_preserves_positive_stride_numpy_array():
    """Positive-stride arrays remain zero-copy through video parsing."""
    video = np.zeros((2, H, W, 3), dtype=np.uint8)
    view = video[:, :, ::2]

    items = MultiModalDataParser().parse_mm_data({"video": view})["video"]

    assert items.get(0) is view


@pytest.mark.parametrize("orig_sr", [None, 16000, 48000])
@pytest.mark.skip_global_cleanup
def test_parse_audio_normalizes_negative_strides(orig_sr):
    """Reversed NumPy audio is contiguous before resampling and HF processors."""
    audio = np.linspace(-1, 1, 480, dtype=np.float32)
    flipped = np.flip(audio)
    data = flipped if orig_sr is None else (flipped, orig_sr)

    parser = MultiModalDataParser(target_sr=16000)
    parsed = parser.parse_mm_data({"audio": data})["audio"].get(0)

    assert all(stride >= 0 for stride in parsed.strides)
    if orig_sr != 48000:
        assert parsed.flags.c_contiguous
        np.testing.assert_array_equal(parsed, flipped)


@pytest.mark.skip_global_cleanup
def test_parse_audio_preserves_positive_stride_numpy_array():
    """Positive-stride arrays remain zero-copy through audio parsing."""
    view = np.zeros(480, dtype=np.float32)[::2]

    items = MultiModalDataParser().parse_mm_data({"audio": view})["audio"]

    assert items.get(0) is view


@pytest.mark.parametrize(
    "frame",
    [
        Image.new("RGB", (W, H)),
        np.zeros((H, W, 3), dtype=np.uint8),
        torch.zeros((H, W, 3), dtype=torch.uint8),
        np.zeros((3, H, W), dtype=np.uint8),
        torch.zeros((3, H, W), dtype=torch.uint8),
    ],
)
def test_frame_size_hwc_chw(frame):
    """`get_frame_size` must stay consistent with `get_image_size`."""
    items = VideoProcessorItems([[frame]])

    assert items.get_frame_size(0) == (W, H)


@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.parametrize("shape", [(3, 16, 4), (3, 2, 1), (4, 16, 3), (1, 2, 1)])
@pytest.mark.skip_global_cleanup
def test_frame_size_narrow_chw_tensor(shape, with_metadata):
    """Narrow PyTorch frames remain CHW when their width looks like channels."""
    video = torch.zeros((2, *shape), dtype=torch.uint8)
    data = (list(video), {}) if with_metadata else video
    items = MultiModalDataParser().parse_mm_data({"video": data})["video"]

    assert isinstance(items, VideoProcessorItems)
    assert items.get_num_frames(0) == 2
    assert items.get_frame_size(0) == (shape[2], shape[1])


@pytest.mark.cpu_test
@pytest.mark.parametrize("needs_metadata", [False, True])
def test_parse_fetched_video_as_single_item(needs_metadata):
    """A fetched video and a one-element batch have the same frames and key."""
    video = fetch_video(encode_video_url(np.zeros((4, 16, 24, 3), dtype=np.uint8)))
    parser = MultiModalDataParser(video_needs_metadata=needs_metadata)
    items = parser.parse_mm_data({"video": video})["video"]
    batch = parser.parse_mm_data({"video": [video]})["video"]

    assert isinstance(items, VideoProcessorItems)
    assert len(items) == 1
    assert items.get_num_frames(0) == 4
    assert items.get_frame_size(0) == (24, 16)
    frames = items.get(0)
    if needs_metadata:
        frames, metadata = frames
        assert metadata == video.media[1]
    assert frames is video.media[0]
    assert MultiModalHasher.hash_kwargs(
        "blake3", video=items.get_item_for_hash(0)
    ) == MultiModalHasher.hash_kwargs("blake3", video=batch.get_item_for_hash(0))


def test_video_with_metadata_tensor_passthrough():
    """Tensor frames pass through unchanged regardless of device: HF video
    processors accept tensors, and device-resident frames (e.g. NVDEC-decoded)
    must not be copied back to host."""
    frames = torch.zeros((4, H, W, 3), dtype=torch.uint8)
    video, metadata = MultiModalDataParser()._get_video_with_metadata(frames)

    assert video is frames
    assert metadata is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_video_with_metadata_keeps_device_tensor():
    """Device-resident frames (e.g. NVDEC-decoded) pass through as tensors,
    so a device-side HF processor can consume them without a D2H copy."""
    frames = torch.zeros((4, H, W, 3), dtype=torch.uint8, device="cuda")
    video, metadata = MultiModalDataParser()._get_video_with_metadata(frames)

    assert video is frames
    assert metadata is None


@pytest.mark.parametrize(
    "frames",
    [
        [np.zeros((H, W, 3), dtype=np.uint8) for _ in range(2)],
        [torch.zeros((H, W, 3), dtype=torch.uint8) for _ in range(2)],
    ],
)
def test_parse_video_frame_list_as_single_video(frames):
    """A list of decoded frames must represent one video item."""
    items = MultiModalDataParser().parse_mm_data({"video": frames})["video"]

    assert items.get_count() == 1
    video = items.get(0)
    assert isinstance(video, np.ndarray)
    np.testing.assert_array_equal(video, np.stack([np.asarray(f) for f in frames]))


@pytest.mark.parametrize("mode", ["L", "LA", "RGBA", "P"])
@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.skip_global_cleanup
def test_parse_video_converts_pil_frames_to_rgb(mode, with_metadata):
    """PIL video frames are converted to RGB like PIL images."""
    rng = np.random.default_rng(0)
    channels = {"L": (), "LA": (2,), "RGBA": (4,), "P": (3,)}[mode]
    frames = [
        Image.fromarray(rng.integers(0, 256, (H, W, *channels), dtype=np.uint8))
        for _ in range(2)
    ]
    if mode == "P":
        frames = [frame.convert("P") for frame in frames]
    data = (frames, {"fps": 1.0}) if with_metadata else frames

    parsed = MultiModalDataParser().parse_mm_data({"video": data})["video"].get(0)

    expected = [convert_image_mode(frame, "RGB") for frame in frames]
    np.testing.assert_array_equal(np.array(parsed), np.array(expected))


@pytest.mark.parametrize(
    "modality,processor_cls",
    [
        ("audio", AudioProcessorItems),
        ("image", ImageProcessorItems),
        ("video", VideoProcessorItems),
    ],
)
def test_parse_mm_data_accepts_none_cached_item(modality, processor_cls):
    mm_items = MultiModalDataParser().parse_mm_data({modality: [None]})
    items = mm_items[modality]
    assert isinstance(items, processor_cls)
    assert len(items) == 1
    assert items.get(0) is None


def test_cached_audio_items_preserve_positions_during_resampling():
    waveform = np.arange(16, dtype=np.float32)
    parser = MultiModalDataParser(
        target_sr=16000, target_channels=1, audio_resample_method="scipy"
    )
    items = parser.parse_mm_data(
        {"audio": [None, (waveform, 8000), None, (waveform, 16000)]}
    )["audio"]

    assert len(items) == 4
    assert items.get(0) is None
    assert items.get(2) is None
    assert len(items.get(1)) == 32
    np.testing.assert_array_equal(items.get(3), waveform)
