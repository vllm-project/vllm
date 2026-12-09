# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Clock phase arithmetic and text-to-concept index mapping for NCP models.

Purpose and Design
------------------
Text positions advance once per token while concepts span ``stride`` consecutive
text positions. Concept ``j`` closes at text position ``stride * j + stride - 1``,
and text position ``p`` reads concept ``(p + 1) // stride - 1`` (or zeros when
``p < stride - 1``). During decode, the scheduler aligns all active requests to
a shared ``phase = position % stride`` so each batch either closes a chunk for
every request or for none.

Public Functions
----------------
- ``concept_index(text_positions, stride) -> tuple[torch.Tensor, torch.Tensor]``:
  Maps a 1-D integer position tensor to ``(clamped_index, exists_mask)``, where
  ``exists_mask`` is ``False`` for positions preceding the first complete chunk.
- ``closes(phase, stride) -> bool``:
  Returns ``True`` when ``phase % stride == stride - 1`` (chunk closes on this
  decode step and the predictor tower executes).
- ``starts(phase, stride) -> bool``:
  Returns ``True`` when ``phase % stride == 0`` (a new chunk begins on this
  decode step and the accumulator resets).

Usage
-----
::

    if closes(phase, stride):
        ...
    index, exists = concept_index(positions, stride)
"""

import torch


def concept_index(
    text_positions: torch.Tensor, stride: int
) -> tuple[torch.Tensor, torch.Tensor]:
    index = torch.div(text_positions + 1, stride, rounding_mode="floor") - 1
    return index.clamp(min=0), index >= 0


def closes(phase: int, stride: int) -> bool:
    return phase % stride == stride - 1


def starts(phase: int, stride: int) -> bool:
    return phase % stride == 0
