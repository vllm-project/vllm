# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Names for the mono kernel's sticky wait error word.

The device kernels have one 32-bit sticky error word per rank (or per module
tensor: DSpark draft head and LM head). A bounded wait that reaches its poll
limit writes the wait's code there. The code names the wait through
`WAIT_ERR_NAMES` so an assert failure or log reader can tell which poll
timed out without guessing from a generic 1.

The codes are small positive integers because they are written by traced
FlyDSL and Triton code as an Int32 constant. 0 means no wait timed out.
"""

# Re-polls before a tagged wait gives up: minutes, as `sync.DENSE_SPIN_LIMIT`,
# since ranks can be that far apart while each compiles a width's kernels.
WAIT_SPIN_LIMIT = (1 << 31) - 1

WAIT_ERR_NONE = 0
WAIT_ERR_UNCLASSIFIED = 99

WAIT_ERR_K1_FRONT_MAILBOX = 1
WAIT_ERR_K1_MAILBOX = 2
WAIT_ERR_K2_BACK_MAILBOX = 3
WAIT_ERR_K2_AHEAD_MAILBOX = 4
WAIT_ERR_K2_MAILBOX = 5
WAIT_ERR_K2_DUAL_MAILBOX = 6
WAIT_ERR_K2_EPOCH_END = 7
WAIT_ERR_FFN_MAILBOX = 8
WAIT_ERR_K2K1_MAILBOX = 9
WAIT_ERR_MOE_UG_FLAGS = 10
WAIT_ERR_DENSE_POLL = 11
WAIT_ERR_IXP_PART_WAIT = 12
WAIT_ERR_DRAFT_HEAD_POLL = 13
WAIT_ERR_LM_HEAD_POLL = 14

WAIT_ERR_NAMES = {
    WAIT_ERR_K1_FRONT_MAILBOX: "K1 front mailbox",
    WAIT_ERR_K1_MAILBOX: "K1 seam mailbox",
    WAIT_ERR_K2_BACK_MAILBOX: "K2 back mailbox",
    WAIT_ERR_K2_AHEAD_MAILBOX: "K2 ahead mailbox",
    WAIT_ERR_K2_MAILBOX: "K2 seam mailbox",
    WAIT_ERR_K2_DUAL_MAILBOX: "K2 dual mailbox",
    WAIT_ERR_K2_EPOCH_END: "K2 epoch_end mark wait",
    WAIT_ERR_FFN_MAILBOX: "FFN mailbox",
    WAIT_ERR_K2K1_MAILBOX: "K2K1 mailbox",
    WAIT_ERR_MOE_UG_FLAGS: "MoE ug_flags settle wait",
    WAIT_ERR_DENSE_POLL: "tag-free dense_poll wait",
    WAIT_ERR_IXP_PART_WAIT: "K1 index-projection part wait",
    WAIT_ERR_DRAFT_HEAD_POLL: "DSpark sharded Markov head poll",
    WAIT_ERR_LM_HEAD_POLL: "fused LM head poll",
    WAIT_ERR_UNCLASSIFIED: "unclassified wait",
}


def wait_error_name(code) -> str:
    """The wait name for an error word value, or `unknown(<code>)`."""
    try:
        c = int(code)
    except Exception:
        return f"unknown({code!r})"
    return WAIT_ERR_NAMES.get(c, f"unknown({c})")


def wait_error_text(code) -> str:
    """Short text naming the wait for a sticky error word value."""
    c = int(code)
    if c == WAIT_ERR_NONE:
        return "no wait error"
    return f"wait timeout code={c} ({wait_error_name(c)})"


WAIT_ERR_SHORT_NAMES = {
    WAIT_ERR_K1_FRONT_MAILBOX: "K1front",
    WAIT_ERR_K1_MAILBOX: "K1seam",
    WAIT_ERR_K2_BACK_MAILBOX: "K2back",
    WAIT_ERR_K2_AHEAD_MAILBOX: "K2ahead",
    WAIT_ERR_K2_MAILBOX: "K2seam",
    WAIT_ERR_K2_DUAL_MAILBOX: "K2dual",
    WAIT_ERR_K2_EPOCH_END: "K2epoch",
    WAIT_ERR_FFN_MAILBOX: "FFN",
    WAIT_ERR_K2K1_MAILBOX: "K2K1",
    WAIT_ERR_MOE_UG_FLAGS: "MoEug",
    WAIT_ERR_DENSE_POLL: "dense",
    WAIT_ERR_IXP_PART_WAIT: "ixp",
    WAIT_ERR_DRAFT_HEAD_POLL: "draft",
    WAIT_ERR_LM_HEAD_POLL: "lm",
    WAIT_ERR_UNCLASSIFIED: "unclassified",
}


def wait_error_legend() -> str:
    """All code/short-name pairs, for an assert message that cannot read the
    GPU value without synchronizing the stream. The result is kept short
    enough for the CUDA async assert message limit (255 bytes)."""
    return ", ".join(
        f"{c}={WAIT_ERR_SHORT_NAMES.get(c, n)}"
        for c, n in sorted(WAIT_ERR_NAMES.items())
    )
