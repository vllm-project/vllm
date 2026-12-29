# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The codes a timed-out wait writes to its sticky error word (0: none did)."""

# Re-polls before a tagged wait gives up: minutes, as `sync.DENSE_SPIN_LIMIT`,
# since ranks can be that far apart while each compiles a width's kernels.
WAIT_SPIN_LIMIT = (1 << 31) - 1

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
    """Every code and name, within an async assert message's 255 bytes."""
    return ", ".join(f"{c}={n}" for c, n in sorted(WAIT_ERR_NAMES.items()))
