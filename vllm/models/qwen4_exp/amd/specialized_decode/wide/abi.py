# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The words the kernels and the host share outside the kernels' arguments.

A rank's health words: word FAILED is set once any in-kernel wait of the rank
gave up (sticky: its later waits exit at once, so a failed step runs to its
end), then a record a CTA of the first wait it gave up on (`RECORD_FIELDS`;
`decode_records` reads them back).

The output rank's flags: one int32 word a TP rank in the first PEER_HEAD bytes
of rank 0's peer buffer. A rank whose wait gives up raises its word there and
drains the store before it sets FAILED. `runtime.guards.FailStop` reads
them after every step.
"""

from typing import Any

RECORD_WORDS = 12
RECORD_FIELDS = (
    "flag",  # 1 once the CTA gave up
    "site",  # SITE_*
    "seen",  # the counter or tag seen (a grid barrier: stripe 0's count)
    "target",  # the count or tag waited for (a grid barrier: barrier * 4)
    "cta",
    "clock",  # s_memrealtime, low 31 bits
    "layer",  # UNKNOWN_LAYER from a launch that does not say
    "launch",  # launch_id(kind, rows) of the build
    "behind_lo",  # a grid barrier: the stripes still behind (bit s: stripe s)
    "behind_hi",
)
FAILED = 0
PEER_HEAD = 256  # bytes: the output rank's flags, a word a rank
WAIT_SECONDS = 10  # an in-kernel wait gives up after this long
WAIT_TICKS = WAIT_SECONDS * 100_000_000  # s_memrealtime ticks at 100 MHz

# wait sites a record names
SITE_GRID = 1  # a grid barrier
SITE_PEER = 2  # a TP exchange line
SITE_FOLD = 3  # a split-K fold's arrival count
SITE_NAMES = {
    SITE_GRID: "grid barrier",
    SITE_PEER: "TP exchange line",
    SITE_FOLD: "fold",
}

LAUNCH_KINDS = ("gdn", "qsa_front", "qsa_back", "one")
LAUNCH_ROWS = 256  # above any build's rows
UNKNOWN_LAYER = -1


def health_words(ctas: int) -> int:
    """A rank's health words for a grid of `ctas`: the header, a record a CTA."""
    return (ctas + 1) * RECORD_WORDS


def launch_id(kind: str, rows: int) -> int:
    """The `launch` word of a build's records."""
    return LAUNCH_KINDS.index(kind) * LAUNCH_ROWS + rows


def decode_records(words: list[int]) -> list[dict[str, Any]]:
    """The records of the CTAs that gave up, from a rank's health words, the
    earliest first (the later ones mostly gave up behind it)."""
    out = []
    for at in range(RECORD_WORDS, len(words) - RECORD_WORDS + 1, RECORD_WORDS):
        w = dict(zip(RECORD_FIELDS, words[at : at + RECORD_WORDS]))
        if not w["flag"]:
            continue
        kind, rows = divmod(w["launch"], LAUNCH_ROWS)
        behind = (w["behind_hi"] & 0xFFFFFFFF) << 32 | (w["behind_lo"] & 0xFFFFFFFF)
        out.append(
            {
                "site": SITE_NAMES.get(w["site"], f"site {w['site']}"),
                "seen": w["seen"],
                "target": w["target"],
                "cta": w["cta"],
                "clock": w["clock"],
                "layer": "unknown" if w["layer"] == UNKNOWN_LAYER else w["layer"],
                "launch": (
                    f"{LAUNCH_KINDS[kind]} s{rows}" if kind < len(LAUNCH_KINDS) else "?"
                ),
                "stripes_behind": [s for s in range(64) if behind >> s & 1],
            }
        )
    return sorted(out, key=lambda r: r["clock"])


def describe_records(records: list[dict[str, Any]], limit: int = 4) -> str:
    """One line a record (the first `limit`) and the count."""
    lines = [
        f"CTA {r['cta']} at {r['site']}, layer {r['layer']} ({r['launch']}): "
        f"seen {r['seen']}, waited for {r['target']}"
        + (f", stripes behind {r['stripes_behind']}" if r["stripes_behind"] else "")
        + f", clock {r['clock']}"
        for r in records[:limit]
    ]
    more = len(records) - limit
    return "; ".join(lines) + (f"; and {more} more CTAs" if more > 0 else "")
