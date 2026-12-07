# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prompt layout for audio that a request takes from a video's own track (``use_audio_in_video``).

With ``mm_processor_kwargs.use_audio_in_video`` vLLM loads the audio track of every video of the
request as an extra audio item, in content order, but the chat template writes an audio block only
for an audio content part. Such an audio item therefore has no ``<audio_pad>`` to expand.

Training (``audio_layout: separate_no_timestamps``) never extracted a video's own track. The layout
it did use for a video with sound is a separate audio part directly after its video: the video
blocks, then one contiguous ``<audio_start>`` pads ``<audio_end>`` block, nothing in between.
``add_video_audio_blocks`` writes that block after each video placeholder, so the request is
tokenized exactly as if it had carried the same audio as its own part after the video.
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
        audio_pad_id: Id of the audio pad token; each audio block of the prompt holds one.
        audio_count: Audio items of the request, explicit parts and video tracks together.

    Returns:
        The prompt with one audio block after each video placeholder when the prompt lacks exactly
        one audio block per video; the unchanged prompt when it lacks none.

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
            f"{missing} audio item(s) have no audio placeholder in the prompt and the prompt has {videos} "
            "video(s); use_audio_in_video needs one audio track per video, any other audio must be sent "
            "as its own audio content part"
        )
    return out
