# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The words the kernels and the host share outside the kernels' arguments.

A rank's health words: word FAILED is set once any in-kernel wait of the rank
gave up (sticky: its later waits exit at once, so a failed step runs to its
end), then a record a CTA of the first wait it gave up on: flag, site, the
counter or flag seen, the target, CTA, clock. `SpecializedDecode.poll_health`
copies them to the host and raises on FAILED.
"""

RECORD_WORDS = 8
FAILED = 0
WAIT_SECONDS = 10  # an in-kernel wait gives up after this long
WAIT_TICKS = WAIT_SECONDS * 100_000_000  # s_memrealtime ticks at 100 MHz

# wait sites a record names
SITE_GRID = 1  # a grid barrier
SITE_PEER = 2  # a TP exchange line
SITE_FOLD = 3  # a split-K fold's arrival count


def health_words(ctas: int) -> int:
    """A rank's health words for a grid of `ctas`: the header, a record a CTA."""
    return (ctas + 1) * RECORD_WORDS
