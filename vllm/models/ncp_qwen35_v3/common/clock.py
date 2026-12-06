# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two clocks of an NCP model, and the phase a decode step is in.

A text position advances once per token. A concept covers a chunk of `stride`
consecutive text positions and is the mean of what the encoder produced for
them, so concept `j` exists only once text position `stride * j + stride - 1`
has been encoded. Text position `p` reads concept `(p + 1) // stride - 1`: the
last position of a chunk reads the concept its own chunk produced, and the next
`stride - 1` positions read that same one. Positions before the first complete
chunk read an exact zero rather than any concept.

Phase, and what alignment buys

A request's phase is `position % stride`. It is fixed by the prompt length and
then advances cyclically, so nothing but a delay can change it. The scheduler
delays a joining request by at most `stride - 1` steps so that every request in
a batch shares one phase; that wait is paid once and alignment is free
afterwards. This module is written for that guarantee rather than around it: a
decode step is in one phase, so it closes a chunk either for every request or
for none, and the predictor runs on one step in `stride` instead of on all of
them. There is no mixed-phase path to fall back to.

A prefill step is a different case. It carries many positions of one request at
once, so the chunks inside it are handled by the general arithmetic here rather
than by a phase. Alignment is a decode-time property.

Public functions

`concept_index(text_positions, stride)` maps each text position to the concept
it reads and whether that concept exists. Interface: a 1-D int tensor and the
stride; returns an index tensor of the same length, never negative, and a bool
tensor that is False where the position precedes the first complete chunk.
Principle: the caller gathers with the index and then selects on the mask, so no
step branches; the index is clamped below here and the reader clamps it above,
since only the reader knows how far its own history reaches.

`closes(phase, stride)` and `starts(phase, stride)` say what a decode step in
that phase does: close its chunk, and begin a new one. Interface: the step's
phase and the stride; return bools. Principle: both take a host-side integer,
because the answer decides which CUDA graph runs and so has to be known before
the step is launched. Deriving the phase from the positions tensor inside the
step would cost a device-to-host synchronization on every token.

Usage

    if closes(phase, stride):
        ...                                              # run the predictor
    index, exists = concept_index(positions, stride)     # prefill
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
