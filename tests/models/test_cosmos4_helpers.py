# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests of the Cosmos4 helpers: rotary angles, MRoPE positions, media
sizing, audio-in-video prompt layout and the configuration."""

import math

import numpy as np
import pytest
import torch

from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.model_executor.models.cosmos4_audio_in_video import add_video_audio_blocks
from vllm.model_executor.models.cosmos4_positions import mrope_positions
from vllm.model_executor.models.cosmos4_rope import rotary_angles
from vllm.transformers_utils.configs.cosmos4 import Cosmos4Config, Cosmos4TextConfig

IMAGE, VIDEO, START, END = 151655, 151656, 151652, 151653
AUDIO_START, AUDIO_PAD, AUDIO_END = 151669, 151670, 151671
VIDEO_PART = [START, VIDEO, END]
IMAGE_PART = [START, IMAGE, END]
AUDIO_PART = [AUDIO_START, AUDIO_PAD, AUDIO_END]
HEAD, TEXT, TAIL = [1, 2], [7, 8, 9], [3]


# ---- rotary angles ----------------------------------------------------------


def _inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )


@pytest.mark.parametrize("head_dim", [64, 128])
def test_text_angles_are_position_times_inverse_frequency(head_dim: int) -> None:
    positions = torch.tensor([0, 1, 7, 511, 4096, 65535])
    angles = rotary_angles(positions, head_dim, 10000.0)
    expected = positions.float()[:, None] * _inv_freq(head_dim, 10000.0)
    assert angles.shape == (6, head_dim // 2) and angles.dtype == torch.float32
    assert torch.equal(angles, expected)


def test_equal_axes_reduce_to_text_angles() -> None:
    positions = torch.arange(50)
    assert torch.equal(
        rotary_angles(positions.expand(3, -1), 128, 10000.0),
        rotary_angles(positions, 128, 10000.0),
    )


@pytest.mark.parametrize("section", [(24, 20, 20), (32, 13, 19)])
def test_axis_ownership_of_frequency_slots(section: tuple[int, int, int]) -> None:
    # Temporal 1, height 2, width 3 everywhere: the angle of a slot divided by
    # its inverse frequency names the axis that owns it.
    positions = torch.tensor([[1] * 4, [2] * 4, [3] * 4])
    owner = (
        rotary_angles(positions, 128, 10000.0, section) / _inv_freq(128, 10000.0)
    ).round()
    expected = torch.ones(64)
    expected[1 : 3 * section[1] : 3] = 2
    expected[2 : 3 * section[2] : 3] = 3
    assert torch.equal(owner, expected.expand(4, -1))


def test_bad_position_shape_is_rejected() -> None:
    with pytest.raises(ValueError):
        rotary_angles(torch.zeros(2, 5), 128, 10000.0)


# ---- MRoPE positions --------------------------------------------------------


def _image(height: int, width: int) -> list[int]:
    return [START] + [IMAGE] * (height * width) + [END]


def _video(patches: int, height: int, width: int) -> list[int]:
    tokens: list[int] = []
    for index in range(patches):  # "<t seconds>" then one block per patch
        tokens += (
            [27, 100 + index, 6486, 29, START] + [VIDEO] * (height * width) + [END]
        )
    return tokens


def _reference_positions(
    ids: list[int], grids: list[tuple[int, int]]
) -> tuple[np.ndarray, int]:
    """The documented rule, token by token: a block of h * w pads at position p
    gets (p, p + row, p + column) and the next token continues at
    p + max(h, w); every other token advances all three rows by one."""
    rows: list[tuple[int, int, int]] = []
    grid_iter = iter(grids)
    position, index = 0, 0
    while index < len(ids):
        if ids[index] in (IMAGE, VIDEO):
            height, width = next(grid_iter)
            for offset in range(height * width):
                rows.append(
                    (position, position + offset // width, position + offset % width)
                )
            position += max(height, width)
            index += height * width
        else:
            rows.append((position, position, position))
            position += 1
            index += 1
    positions = np.array(rows, dtype=np.int64).T
    return positions, int(positions.max()) + 1 - len(ids)


@pytest.mark.parametrize(
    ("ids", "grids"),
    [
        ([1, 2, 3] + _image(10, 14) + [4, 5, 6, 7], [(10, 14)]),
        ([9] + _video(3, 7, 5) + [4, 5], [(7, 5)] * 3),
        (
            [1]
            + _image(4, 2)
            + [2, 3, AUDIO_START]
            + [AUDIO_PAD] * 39
            + [AUDIO_END]
            + _video(2, 3, 6)
            + _image(2, 8)
            + [7, 8, 9],
            [(4, 2), (3, 6), (3, 6), (2, 8)],
        ),
    ],
)
def test_positions_follow_the_grid_rule(
    ids: list[int], grids: list[tuple[int, int]]
) -> None:
    positions, delta = mrope_positions(ids, grids, (IMAGE, VIDEO))
    expected, expected_delta = _reference_positions(ids, grids)
    assert np.array_equal(positions, expected)
    assert delta == expected_delta


def test_audio_tokens_are_positioned_like_text() -> None:
    audio = [AUDIO_START] + [AUDIO_PAD] * 39 + [AUDIO_END]
    ids = [1] + _image(4, 2) + audio + [7]
    positions, _ = mrope_positions(ids, [(4, 2)], (IMAGE, VIDEO))
    span = positions[:, ids.index(AUDIO_START) : ids.index(AUDIO_END) + 1]
    assert (span[0] == span[1]).all() and (span[0] == span[2]).all()
    assert (np.diff(span[0]) == 1).all()


def test_text_only_and_mismatches() -> None:
    positions, delta = mrope_positions([5, 6, 7, 8], [], (IMAGE, VIDEO))
    assert positions.tolist() == [[0, 1, 2, 3]] * 3 and delta == 0
    with pytest.raises(ValueError):  # the grid is smaller than the block
        mrope_positions(_image(2, 2), [(1, 3)], (IMAGE, VIDEO))
    with pytest.raises(ValueError):  # more pads than the grids account for
        mrope_positions(_image(2, 2) + _image(2, 2), [(2, 2)], (IMAGE, VIDEO))


def test_stray_pads_outside_media_are_text() -> None:
    """Pad ids spelled by request text, with no media of their own, are
    positioned like ordinary text when the media spans are given."""
    stray_only = [5, START, IMAGE, IMAGE, END, 6, VIDEO, 7]
    positions, delta = mrope_positions(stray_only, [], (IMAGE, VIDEO), spans=[])
    assert positions.tolist() == [list(range(len(stray_only)))] * 3 and delta == 0

    image = _image(4, 2)
    ids = [1, IMAGE, 2] + image + [3, VIDEO, 4]
    start = 3 + 1  # the image's pads, after its vision start token
    positions, delta = mrope_positions(
        ids, [(4, 2)], (IMAGE, VIDEO), spans=[(start, start + 8)]
    )
    clean = [
        9 if index in (1, len(ids) - 2) else token for index, token in enumerate(ids)
    ]
    reference, reference_delta = mrope_positions(clean, [(4, 2)], (IMAGE, VIDEO))
    assert np.array_equal(positions, reference) and delta == reference_delta

    with pytest.raises(ValueError):  # the block does not fit its own range
        mrope_positions(image, [(4, 2)], (IMAGE, VIDEO), spans=[(0, 5)])


def test_preselected_timeline_keeps_loader_metadata() -> None:
    original = {"fps": 8, "total_num_frames": 4, "frames_indices": list(range(4))}
    updated = media_policy.preselected_metadata(original, 4, 2)
    assert updated["fps"] == 2 and updated["duration"] == 2
    assert updated["do_sample_frames"] is False
    assert original["fps"] == 8 and "duration" not in original
    assert updated["frames_indices"] is not original["frames_indices"]


@pytest.mark.parametrize("fps", [0, -1, True, math.nan, math.inf, 1e-320])
def test_invalid_preselected_fps(fps: float) -> None:
    with pytest.raises(ValueError):
        media_policy.preselected_metadata(
            {"total_num_frames": 2, "frames_indices": [0, 1]}, 2, fps
        )


def test_audio_token_length() -> None:
    def conv_stack(frames: int) -> int:  # three stride-2 convolutions with padding 1
        for _ in range(3):
            frames = (frames - 1) // 2 + 1
        return frames

    # A clip is encoded in chunks of 100 mel frames (one second) of 13 tokens.
    for frames in list(range(1, 400)) + [1000, 6000, 30000, 126000]:
        expected = (frames // 100) * 13 + (
            conv_stack(frames % 100) if frames % 100 else 0
        )
        assert media_policy.audio_token_length(frames) == expected
    assert media_policy.audio_token_length(100) == 13
    assert media_policy.audio_token_ceiling(1260) == 16380


# ---- audio taken from a video's own track -----------------------------------


def _add(prompt: list[int], audio_count: int) -> list[int]:
    return add_video_audio_blocks(
        prompt,
        video_placeholder=VIDEO_PART,
        audio_block=AUDIO_PART,
        audio_pad_id=AUDIO_PAD,
        audio_count=audio_count,
    )


def test_video_with_audio_track_equals_video_followed_by_audio_part() -> None:
    muxed = HEAD + VIDEO_PART + TEXT + TAIL
    assert _add(muxed, 1) == HEAD + VIDEO_PART + AUDIO_PART + TEXT + TAIL


@pytest.mark.parametrize(
    ("prompt", "audio_count"),
    [
        (HEAD + TEXT + TAIL, 0),
        (HEAD + VIDEO_PART + TEXT + TAIL, 0),
        (HEAD + VIDEO_PART + AUDIO_PART + TEXT + TAIL, 1),
        (HEAD + AUDIO_PART + TEXT + AUDIO_PART + TAIL, 2),
        (HEAD + IMAGE_PART + AUDIO_PART + TAIL, 1),
    ],
)
def test_prompt_with_all_audio_blocks_is_unchanged(
    prompt: list[int], audio_count: int
) -> None:
    snapshot = list(prompt)
    assert _add(prompt, audio_count) == snapshot
    assert prompt == snapshot  # the input is not modified


@pytest.mark.parametrize(
    ("prompt", "audio_count", "expected"),
    [
        # An explicit audio part after the video: items are [track, part].
        (
            VIDEO_PART + AUDIO_PART + TEXT,
            2,
            VIDEO_PART + AUDIO_PART + AUDIO_PART + TEXT,
        ),
        # An explicit audio part before the video: items are [part, track].
        (
            AUDIO_PART + TEXT + VIDEO_PART,
            2,
            AUDIO_PART + TEXT + VIDEO_PART + AUDIO_PART,
        ),
        # Two videos with an image between them; the image is left alone.
        (
            VIDEO_PART + IMAGE_PART + VIDEO_PART + TEXT,
            2,
            VIDEO_PART + AUDIO_PART + IMAGE_PART + VIDEO_PART + AUDIO_PART + TEXT,
        ),
    ],
)
def test_block_order_follows_content_order(
    prompt: list[int], audio_count: int, expected: list[int]
) -> None:
    result = _add(HEAD + prompt + TAIL, audio_count)
    assert result == HEAD + expected + TAIL
    assert result.count(AUDIO_PAD) == audio_count


@pytest.mark.parametrize(
    ("prompt", "audio_count"),
    [
        (HEAD + TEXT + TAIL, 1),  # an audio item, no video and no audio block
        (HEAD + VIDEO_PART + VIDEO_PART + TEXT + TAIL, 1),  # one track, two videos
        (HEAD + VIDEO_PART + TEXT + TAIL, 2),  # two items without a block, one video
        (HEAD + IMAGE_PART + TEXT + TAIL, 1),  # an image is not a video
    ],
)
def test_unplaceable_audio_is_rejected(prompt: list[int], audio_count: int) -> None:
    with pytest.raises(ValueError, match="use_audio_in_video"):
        _add(prompt, audio_count)


# ---- configuration ----------------------------------------------------------


def test_text_config_defaults_to_the_59b_layer_schedule() -> None:
    config = Cosmos4TextConfig()
    assert config.model_type == "cosmos4_text"
    assert len(config.layer_types) == config.num_hidden_layers == 48
    assert config.layer_types[:6] == ["sliding_attention"] * 5 + ["full_attention"]
    assert config.mlp_only_layers == [0]


@pytest.mark.parametrize("passes", [2, 3])
def test_loop_config_accepts_two_or_three_passes(passes: int) -> None:
    config = Cosmos4TextConfig(loop_enabled=True, loop_num_passes=passes)
    assert config.loop_num_passes == passes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"loop_num_passes": 4},
        {"loop_core_start": 0},
        {"loop_core_start": 30, "loop_core_end": 20},
        {"loop_core_end": 48},
    ],
)
def test_loop_config_refuses_other_settings(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        Cosmos4TextConfig(loop_enabled=True, **kwargs)


def test_vlm_config_builds_its_parts_and_names_the_mrope_sections() -> None:
    config = Cosmos4Config(
        text_config={"hidden_size": 256, "num_hidden_layers": 6},
        vision_config={"out_hidden_size": 256, "deepstack_visual_indexes": []},
    )
    assert config.model_type == "cosmos4"
    assert isinstance(config.text_config, Cosmos4TextConfig)
    assert config.text_config.hidden_size == config.vision_config.out_hidden_size == 256
    assert config.cosmos_audio is None
    # vLLM passes 3-row positions to a model whose config names these sections.
    assert config.mrope_section == [24, 20, 20]
    custom = Cosmos4Config(
        text_config={"rope_parameters": {"mrope_section": [32, 16, 16]}}
    )
    assert custom.mrope_section == [32, 16, 16]
