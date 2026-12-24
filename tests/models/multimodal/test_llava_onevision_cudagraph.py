# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import (
    BatchFeature,
    CLIPVisionConfig,
    LlavaOnevisionConfig,
    SiglipVisionConfig,
)

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fusion.mm_input_norm import (
    FusedMMInputNorm,
    IdentityInputNorm,
)
from vllm.model_executor.models.llava import LlavaVideoPixelInputs
from vllm.model_executor.models.llava_next import LlavaNextImagePixelInputs
from vllm.model_executor.models.llava_onevision import (
    LlavaOnevisionForConditionalGeneration,
)
from vllm.transformers_utils.processors.patch_embedding import patchify_inputs
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

pytestmark = pytest.mark.core_model


@pytest.mark.parametrize("config_cls", [CLIPVisionConfig, SiglipVisionConfig])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_llava_onevision_pixel_layouts(config_cls, packed, ragged):
    config = config_cls(image_size=8, patch_size=2)
    shape = (16, 12) if packed else (3, 8, 8)
    pixels = torch.empty(2, 3, *shape)
    if ragged:
        pixels = [pixels[0, :1], pixels[1]]

    images = LlavaNextImagePixelInputs.from_tiles(pixels, None, config)
    videos = LlavaVideoPixelInputs.from_frames(pixels, config)
    assert images.pixel_values is pixels
    assert videos.pixel_values_videos is pixels

    invalid = torch.empty(2, 3, *shape[:-1], shape[-1] + 1)
    if ragged:
        invalid = [pixels[0], invalid[1]]
    error = "inconsistent shapes" if ragged else "expected"
    with pytest.raises(ValueError, match=error):
        LlavaNextImagePixelInputs.from_tiles(invalid, None, config)
    with pytest.raises(ValueError, match=error):
        LlavaVideoPixelInputs.from_frames(invalid, config)


def _model_stub():
    model = object.__new__(
        LlavaOnevisionForConditionalGeneration  # type: ignore[type-abstract]
    )
    config = LlavaOnevisionConfig(
        image_grid_pinpoints=[
            [384, 384],
            [384, 768],
            [768, 384],
            [768, 768],
        ],
        vision_feature_select_strategy="full",
        vision_config=SiglipVisionConfig(image_size=384, patch_size=14),
    )
    object.__setattr__(model, "config", config)
    object.__setattr__(model, "input_norm", IdentityInputNorm())
    return model


def test_llava_onevision_image_item_specs():
    model = _model_stub()
    pixels = [
        torch.empty(2, 3, 384, 384),
        torch.empty(2, 3, 384, 384),
    ]
    sizes = torch.tensor([[384, 384], [384, 384]])
    specs = model.get_encoder_cudagraph_item_specs(
        {"pixel_values": pixels, "image_sizes": sizes}
    )
    assert [(s.input_size, s.output_tokens) for s in specs] == [
        (2, 1485),
        (2, 1485),
    ]
    assert [s.path_output_tokens for s in specs] == [
        {"default": 1458},
        {"default": 1458},
    ]


def test_llava_onevision_video_item_specs():
    model = _model_stub()
    pixels = [torch.empty(4, 3, 384, 384), torch.empty(2, 3, 384, 384)]
    specs = model.get_encoder_cudagraph_item_specs({"pixel_values_videos": pixels})
    assert [(s.input_size, s.output_tokens) for s in specs] == [
        (4, 785),
        (2, 393),
    ]
    assert [s.path_output_tokens for s in specs] == [
        {"default": 2916},
        {"default": 1458},
    ]


def test_llava_onevision_graph_forward_flattens_projected_tokens():
    model = _model_stub()
    object.__setattr__(model, "vision_tower", object())
    object.__setattr__(
        model,
        "_image_pixels_to_features",
        lambda tower, pixels: pixels.mean(dim=(-2, -1)).unsqueeze(1),
    )
    object.__setattr__(model, "multi_modal_projector", lambda features: features + 1)
    pixels = torch.arange(24, dtype=torch.float32).reshape(2, 3, 2, 2)
    output = model.encoder_cudagraph_forward(values={"pixel_values": pixels})
    expected = pixels.mean(dim=(-2, -1)) + 1
    assert output.shape == (2, 3)
    assert torch.allclose(output, expected)


@pytest.mark.parametrize("device_normalize", [False, True])
def test_llava_onevision_capture_buffer_matches_replay_input(device_normalize):
    model = _model_stub()
    if device_normalize:
        with set_current_vllm_config(VllmConfig()):
            input_norm = FusedMMInputNorm([0.5] * 3, [0.5] * 3, 1 / 255)
        object.__setattr__(model, "input_norm", input_norm)
    capture = model.prepare_encoder_cudagraph_capture_inputs(
        token_budget=3 * 729,
        max_batch_size=8,
        max_frames_per_batch=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    # The path budget is an exact number of tiles, with the replay dtype.
    captured_pixels = capture.values["pixel_values"]
    assert captured_pixels.shape == (3, 729, 3 * 14**2)
    assert captured_pixels.dtype == (torch.uint8 if device_normalize else torch.float32)

    frames = torch.randint(
        256,
        (3, 3, 384, 384),
        generator=torch.Generator().manual_seed(0),
        dtype=captured_pixels.dtype,
    )
    patches = torch.nn.functional.unfold(frames.float(), 14, stride=14)
    patches = patches.transpose(1, 2).contiguous().to(frames.dtype)
    inputs = patchify_inputs(
        BatchFeature({"pixel_values_videos": [frames[:1], frames[1:]]}),
        model.config.vision_config,
    )
    for videos in ([frames[:1], frames[1:]], inputs["pixel_values_videos"]):
        replay = model.prepare_encoder_cudagraph_replay_buffers(
            {"pixel_values_videos": videos}, 8, 16
        )
        torch.testing.assert_close(
            replay.values["pixel_values"], patches, rtol=0, atol=0
        )


def test_llava_onevision_image_postprocess_matches_eager_merge():
    model = _model_stub()
    hidden_size = 2
    image_newline = torch.tensor([1000.0, 2000.0])
    object.__setattr__(model, "image_newline", image_newline)
    raw_tiles = torch.arange(2 * 729 * hidden_size, dtype=torch.float32)
    raw_tiles = raw_tiles.reshape(2, 729, hidden_size)
    image_size = torch.tensor([384, 384])
    expected = model._merge_image_patch_embeddings(
        image_size,
        raw_tiles,
        image_newline=image_newline,
        strategy="spatial_unpad",
    )
    dest = [None]
    model.postprocess_encoder_output(
        {"default": raw_tiles.reshape(-1, hidden_size)},
        indices=[0],
        per_item_out_tokens=[expected.shape[0]],
        dest=dest,
        batch_mm_kwargs={
            "pixel_values": [torch.empty(2, 3, 384, 384)],
            "image_sizes": image_size[None],
        },
    )
    torch.testing.assert_close(dest[0], expected, rtol=0, atol=0)


def test_llava_onevision_video_postprocess_matches_eager_path():
    model = _model_stub()
    hidden_size = 2
    image_newline = torch.tensor([1000.0, 2000.0])
    object.__setattr__(model, "image_newline", image_newline)
    raw_frames = torch.arange(4 * 729 * hidden_size, dtype=torch.float32)
    raw_frames = raw_frames.reshape(4, 729, hidden_size)
    pooled = model.apply_pooling(raw_frames)
    expected = torch.cat(
        (pooled.reshape(-1, hidden_size), image_newline[None]),
        dim=0,
    )
    dest = [None]
    model.postprocess_encoder_output(
        {"default": raw_frames.reshape(-1, hidden_size)},
        indices=[0],
        per_item_out_tokens=[expected.shape[0]],
        dest=dest,
        batch_mm_kwargs={
            "pixel_values_videos": [torch.empty(4, 3, 384, 384)],
        },
    )
    torch.testing.assert_close(dest[0], expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "height,width",
    [(384, 384), (384, 768), (768, 384), (700, 500), (500, 700)],
)
def test_llava_onevision_image_token_count_matches_eager_merge(height, width):
    model = _model_stub()
    hidden_size = 2
    image_newline = torch.zeros(hidden_size)
    object.__setattr__(model, "image_newline", image_newline)
    image_size = torch.tensor([height, width])
    padded = [torch.empty(8, 3, 384, 384)]
    num_tiles = model._get_image_tile_counts(padded, image_size[None])[0]
    raw_tiles = torch.zeros(num_tiles, 729, hidden_size)
    expected = model._merge_image_patch_embeddings(
        image_size,
        raw_tiles,
        image_newline=image_newline,
        strategy="spatial_unpad",
    )
    assert model._get_image_output_tokens(image_size) == expected.shape[0]


@pytest.mark.parametrize("max_budget", [5120, 8192])
def test_llava_onevision_fixed_tile_budgets_match_capture(max_budget):
    model = _model_stub()
    config = model.get_encoder_cudagraph_config()
    assert config.capture_axes == ()
    item_tokens = config.paths["default"].min_token_budget
    assert item_tokens == 729

    budgets = EncoderCudaGraphManager._item_multiple_budgets(item_tokens, max_budget)
    assert budgets == [729 * count for count in range(1, max_budget // 729 + 1)]
    for budget in budgets:
        count = budget // 729
        capture = model.prepare_encoder_cudagraph_capture_inputs(
            token_budget=budget,
            max_batch_size=8,
            max_frames_per_batch=16,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        pixels = capture.values["pixel_values"]
        assert pixels.shape == (count, 729, 3 * 14**2)
        selected = model.select_encoder_cudagraph_items(
            {"pixel_values_videos": [pixels]}, [0]
        )
        assert set(selected) == {"pixel_values_videos"}
        replay = model.prepare_encoder_cudagraph_replay_buffers(selected, 8, 16)
        assert replay.values["pixel_values"].shape == pixels.shape


def test_llava_onevision_missing_image_sizes_matches_eager_merge():
    model = _model_stub()
    hidden_size = 2
    image_newline = torch.zeros(hidden_size)
    object.__setattr__(model, "image_newline", image_newline)
    raw_tiles = torch.zeros(2, 729, hidden_size)
    default_size = torch.tensor([384, 384])
    expected = model._merge_image_patch_embeddings(
        default_size,
        raw_tiles,
        image_newline=image_newline,
        strategy="spatial_unpad",
    )
    specs = model.get_encoder_cudagraph_item_specs(
        {"pixel_values": [torch.empty(2, 3, 384, 384)], "image_sizes": None}
    )
    assert specs[0].output_tokens == expected.shape[0]
