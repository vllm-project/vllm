# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Concept-clock phase helpers for CUDA graph dispatch.

Purpose and Design
------------------
Models with `ModelConfig.concept_stride` run concept-clock layers only on
decode steps that close a chunk, so FULL decode CUDA graphs are captured and
dispatched per `concept_phase`. The scheduler aligns decoding requests to a
single phase per step; this module validates phase agreement and computes the
dispatch phase.

Public Functions
----------------
- `one_phase(counts, stride) -> int | None`:
  Returns the shared `count % stride` across decoding requests, `None` if
  there are no decoding requests, or raises `ValueError` on phase mismatch.
- `get_concept_phase_for_dispatch(stride, num_computed_tokens, dummy_run)`:
  Returns `None` when `stride is None`, `0` for dummy runs or empty
  counts, and `num_computed_tokens % stride` otherwise.

Usage
-----
::

    phase = one_phase(decode_counts, stride)
    descriptor = BatchDescriptor(num_tokens=n, concept_phase=phase)
"""

from collections.abc import Iterable


def one_phase(counts: Iterable[int], stride: int) -> int | None:
    """Return the shared concept-clock phase across decoding requests."""
    phases = {count % stride for count in counts}
    if len(phases) > 1:
        raise ValueError(
            "decoding requests in one step must share a single concept-clock "
            f"phase; got phases {sorted(phases)}"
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
