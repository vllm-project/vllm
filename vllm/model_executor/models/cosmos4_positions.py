# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRoPE positions of a Cosmos4 VLM prompt, as the framework's ``get_rope_index`` computes them.

Every token advances the temporal, height and width rows by one, except the pad tokens of an image or
of one temporal patch of a video: a block of ``h * w`` pads starting at position ``p`` gets
``(p, p + row, p + column)`` and the token after it continues at ``p + max(h, w)``. Timestamps, vision
markers and audio tokens are ordinary tokens.
"""

import numpy as np


def mrope_positions(
    input_ids: list[int],
    grids: list[tuple[int, int]],
    vision_token_ids: tuple[int, ...],
    spans: list[tuple[int, int]] | None = None,
) -> tuple[np.ndarray, int]:
    """Positions of a prompt and the offset of the tokens generated after it.

    Args:
        input_ids: Prompt token ids, media placeholders expanded.
        grids: Merged ``(height, width)`` of every vision block in prompt order: one per image, one per
            temporal patch of a video.
        vision_token_ids: Ids of the image and video pad tokens.
        spans: ``[start, end)`` prompt range of the media item each grid belongs to (vLLM's placeholder
            range), aligned with ``grids``. When given, a block is searched only inside its item's range
            and pad ids outside every range are positioned as text. Such stray pads come from request
            text that spells a pad token literally (e.g. a model output fed back in a multi-turn
            request); vLLM tokenizes it to the pad id although no media belongs to it, and raising here
            would take down the whole engine. Without ``spans`` any pad outside the blocks is an error.

    Returns:
        ``[3,N]`` int64 positions and ``max position + 1 - N``.
    """
    pads = np.isin(np.asarray(input_ids, dtype=np.int64), vision_token_ids)  # [N]
    total = len(input_ids)
    if spans is not None and len(spans) != len(grids):
        raise ValueError(f"{len(spans)} media spans for {len(grids)} vision blocks")
    positions = np.empty((3, total), dtype=np.int64)
    cursor = 0  # sequence index
    next_position = 0
    for index, (height, width) in enumerate(grids):
        low, high = (cursor, total) if spans is None else (max(cursor, spans[index][0]), min(total, spans[index][1]))
        window = pads[low:high]
        start = low + int(np.argmax(window)) if window.any() else total
        size = height * width
        if start + size > high or not pads[start : start + size].all():
            raise ValueError(f"vision block of {height}x{width} tokens does not match the prompt at index {start}")
        text = np.arange(start - cursor) + next_position  # [text_len]
        positions[:, cursor:start] = text
        origin = next_position + (start - cursor)
        rows, columns = np.divmod(np.arange(size), width)  # [size] each
        positions[0, start : start + size] = origin
        positions[1, start : start + size] = origin + rows
        positions[2, start : start + size] = origin + columns
        next_position = origin + max(height, width)
        cursor = start + size
    if spans is None and pads[cursor:].any():
        raise ValueError("the prompt has more vision tokens than the media grids account for")
    positions[:, cursor:] = np.arange(total - cursor) + next_position
    return positions, int(positions.max()) + 1 - total if total else 0
