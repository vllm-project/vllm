# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt layout for audio extracted from videos with `use_audio_in_video`.

With `mm_processor_kwargs.use_audio_in_video`, vLLM loads each video's audio
track as an extra audio item in content order. The chat template writes an
audio block only for an audio content part, so a video's audio item has no
`<audio_pad>` to expand.

Training used a separate audio part directly after each video with sound.
The video blocks are followed by one contiguous block of `<audio_start>`,
audio pads and `<audio_end>`. `add_video_audio_blocks` writes that block after
each video placeholder to match the tokenization of a separate audio part.
"""

from collections.abc import Sequence


def add_video_audio_blocks(
    prompt_ids: Sequence[int],
    *,
    video_placeholder: Sequence[int],
    audio_block: Sequence[int],
    audio_pad_id: int,
    audio_count: int,
) -> list[int]:
    """Add the audio block of every video whose audio track is an item of the request.

    Args:
        prompt_ids: Prompt token ids before the media placeholders are expanded.
        video_placeholder: Token ids the chat template writes for one video.
        audio_block: Token ids of one unexpanded audio block: start, pad, end.
        audio_pad_id: ID of the single pad token in each prompt audio block.
        audio_count: Number of explicit audio parts and video tracks combined.

    Returns:
        The prompt with an audio block after each video placeholder if it lacks
        one block per video, or the original prompt if it lacks none.

    Raises:
        ValueError: The audio items without a block are not one per video of the prompt.

    """
    prompt = list(prompt_ids)
    missing = audio_count - prompt.count(audio_pad_id)
    if missing <= 0:
        return prompt
    placeholder = list(video_placeholder)
    size = len(placeholder)
    out: list[int] = []
    videos = 0
    index = 0
    while index < len(prompt):
        if prompt[index : index + size] == placeholder:
            out += placeholder
            out += audio_block
            videos += 1
            index += size
        else:
            out.append(prompt[index])
            index += 1
    if videos != missing:
        raise ValueError(
            f"{missing} audio item(s) have no audio placeholder in the prompt "
            f"and the prompt has {videos} video(s); use_audio_in_video needs one "
            "audio track per video, any other audio must be sent "
            "as its own audio content part"
        )
    return out
