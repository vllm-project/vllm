# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A verify row's draft history: the uncommitted draft tokens it follows.

Row 0 of a request's verify rows is fed its last committed token and the
others its drafts. Without a `draft_history` table (see `LogitsContext`), a
row follows the rows after row 0 up to itself, as in a chain.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def draft_history_len(token_idx, local_pos, draft_history_ptr, draft_history_stride):
    """Number of draft tokens the logits row `token_idx` follows."""
    if draft_history_ptr is None:
        num_drafts = local_pos
    else:
        num_drafts = tl.load(draft_history_ptr + token_idx * draft_history_stride)
    return num_drafts


@triton.jit
def draft_history_row(token_idx, local_pos, i, draft_history_ptr, draft_history_stride):
    """Logits row whose input is the `i`-th draft token (from 0) the logits row
    `token_idx` follows; `local_pos` is its offset among its request's rows."""
    if draft_history_ptr is None:
        offset = i + 1
    else:
        offset = tl.load(draft_history_ptr + token_idx * draft_history_stride + i + 1)
    return token_idx - local_pos + offset
