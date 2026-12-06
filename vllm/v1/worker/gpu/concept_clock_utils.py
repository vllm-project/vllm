# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concept-clock phase for CUDA graph capture and dispatch.

A model that implements `SupportsConceptClock` runs part of itself once per
chunk of `concept_stride` text positions rather than once per token, so a decode
step either has work for those layers or has none. Which it is depends on the
phase the batch is in, and the two differ in the kernels they launch, so each
phase needs a graph of its own and the phase has to be known before the step is
launched. These helpers are to the phase what `lora_utils` is to the active
adapter count: one function enumerating the values to capture, one computing the
value this step is dispatched with.

The scheduler keeps a batch in one phase by delaying a joining request, so this
module may read the phase from any running request.

Public functions

Every helper takes the stride from `ModelConfig.concept_stride`, the same place
the scheduler reads it, so the two sides cannot disagree about the cycle.

`get_concept_phase_for_dispatch(stride, num_computed_tokens, dummy_run)` is the
phase of this step. Interface: the stride or None, the computed-token count of
any request in the batch, and whether this is a dummy run; returns the phase or
None. Principle: one request is enough, because the scheduler's admission rule
already guarantees the batch agrees, and a disagreement is the model's error to
report rather than something to paper over here.

`begin_step()` and `current_step()` count the steps described. Interface: the
engine calls the first once, where it starts describing a step to the backends;
a model reads the second to tell one step from the next. Principle: a model
whose layers do not all advance once per token describes a step once and hands
that description to every cache group, and what makes two descriptions the same
step is a fact the engine has and the model would otherwise have to guess from
the contents of the step's own tensors.

`one_phase(counts, stride)` is the scheduler's guarantee, checked. Interface:
the computed-token count of each decoding request in the step and the stride;
returns their common phase, None when the step has none, and raises
`ValueError` naming the phases found when they differ. Principle: what depends
on the guarantee is the running sum each request keeps over its chunk, which
the model clears and divides for the whole batch from one phase, so a request
in another phase would lose its sum mid-chunk with nothing downstream looking
wrong.

Usage

    phase = one_phase(counts_of_the_decoding_requests, stride)
    phase = get_concept_phase_for_dispatch(stride, num_computed_tokens, False)
    descriptor = BatchDescriptor(num_tokens=n, concept_phase=phase)
"""

from collections.abc import Iterable


def one_phase(counts: Iterable[int], stride: int) -> int | None:
    """The phase a step's decoding requests share, or a refusal.

    The counts are each request's computed tokens, which the runner has on the
    host before the step is launched, so the scheduler's guarantee is checked
    where checking it is free and therefore always. None means the step has no
    decoding request.
    """
    phases = {count % stride for count in counts}
    if len(phases) > 1:
        raise ValueError(
            "this model requires a step's decoding requests to stand in one "
            "phase of its concept clock, which the scheduler arranges by "
            f"delaying a joining request; got phases {sorted(phases)}"
        )
    return phases.pop() if phases else None


def get_concept_phase_for_dispatch(
    stride: int | None,
    num_computed_tokens: int | None,
    dummy_run: bool,
) -> int | None:
    if stride is None:
        return None
    if dummy_run or num_computed_tokens is None:
        return 0
    return num_computed_tokens % stride


_STEP = 0


def begin_step() -> int:
    """Count the step now being described, and return which it is."""
    global _STEP
    _STEP += 1
    return _STEP


def current_step() -> int:
    """Which step is being described."""
    return _STEP
