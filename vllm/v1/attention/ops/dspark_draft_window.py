# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""StreamingLLM page table for the DSpark draft.

The draft attends to a sink plus the last ``window`` tokens. Pages are
gathered whole, so the sink is one whole KV page, not a handful of tokens. That
is the draft's KV block, which is derived from the target's page: 784 tokens
for Qwen3.8-27B beside an UltraQuant target, so its first 784 tokens stay
visible.
The target verification backend is separate and still sees the
full context. RoPE is already stored in K, so the dropped middle is not
reapplied. The column count is fixed so a CUDA graph can capture the gather.

The window is ``SpeculativeConfig.dspark_draft_window``. Turning it off (0)
keeps the full-context draft cache, which grows linearly with the sequence
and, beside an UltraQuant target, takes pool blocks from the target's pages.
"""

import math
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

logger = init_logger(__name__)

# ``DSPARK_DRAFT_SINK`` counts tokens but the cache pins whole pages, so any
# positive value keeps exactly the first KV page. It is not a 4-token sink.
DSPARK_DRAFT_SINK = 4
# The window used when the draft runs the windowed backend and
# ``dspark_draft_window`` is unset. The cache keeps the same span: a full 262k
# bf16 draft page would pad the UltraQuant pages up to that size.
DSPARK_DRAFT_WINDOW = 2048


_KERNEL_ALIGN = 16


def dense_draft_block(
    manager_block: int, draft_bytes_per_token: int, target_page_bytes: int
) -> int | None:
    """Largest 16-aligned divisor of ``manager_block`` whose draft page fits in
    ``target_page_bytes``, or None when none does.

    The hybrid planner raises every attention block to ``manager_block``. A
    draft page that large is padded up to the target's page, or pads the
    target's. This is the block that divides the manager block and still fits
    under the target page, so neither side is padded.
    """
    best = None
    for b in range(_KERNEL_ALIGN, manager_block + 1, _KERNEL_ALIGN):
        if manager_block % b == 0 and b * draft_bytes_per_token <= target_page_bytes:
            best = b
    return best


def resolve_draft_window(
    speculative_config: "SpeculativeConfig | None",
    *,
    windowed_backend: bool,
) -> int:
    """Recent-token window of the DSpark draft, or 0 for full context.

    ``dspark_draft_window`` unset means the default window when the draft runs
    the windowed backend, which is the default for an UltraQuant target. An
    explicit 0 turns the window off. Other backends have no sink-plus-window
    gather, so a positive request is ignored there.
    """
    requested = (
        None
        if speculative_config is None
        else getattr(speculative_config, "dspark_draft_window", None)
    )
    if not windowed_backend:
        if requested:
            logger.warning_once(
                "dspark_draft_window=%d is ignored: the draft's attention "
                "backend does not gather a KV sink plus a recent window.",
                requested,
            )
        return 0
    return DSPARK_DRAFT_WINDOW if requested is None else requested


def build_draft_window_sink_tables(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    block_size: int,
    window: int,
    sink: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack sink pages in front of the recent window.

    Short sequences, those no longer than ``sink + window``, keep their real
    length. The returned ``seq_lens`` are the packed lengths the kernel walks.
    """
    # A layer with no window never calls this. Returning the full table here
    # would hand the kernel an unwindowed table without saying so.
    assert window > 0, f"the draft window gather needs a positive window, got {window}"

    device = block_table.device
    dtype = block_table.dtype
    # The metadata builder keeps seq_lens next to the block table. A silent
    # fallback here would hand the kernel an unwindowed table.
    assert seq_lens.device == device, (
        f"seq_lens is on {seq_lens.device}, block_table on {device}"
    )

    b = int(block_size)
    sink_blocks = math.ceil(int(sink) / b) if sink > 0 else 0
    win_blocks = math.ceil(max(1, int(window)) / b) + 1
    width = max(1, sink_blocks + win_blocks)
    num_reqs = seq_lens.shape[0]
    max_blocks = block_table.shape[1]
    max_col = max(0, int(max_blocks) - 1)

    used = torch.div(seq_lens + (b - 1), b, rounding_mode="floor").clamp(
        min=1, max=max_blocks
    )
    short = seq_lens <= (int(sink) + int(window))
    win_start = torch.div(seq_lens - int(window), b, rounding_mode="floor").clamp_min(0)
    win_start = torch.maximum(win_start, torch.full_like(win_start, sink_blocks))
    win_start = torch.where(short, torch.zeros_like(win_start), win_start)
    sink_n = torch.where(
        short,
        used,
        torch.full_like(used, sink_blocks).clamp(max=used),
    )
    win_n = (used - win_start).clamp_min(0)
    win_n = torch.where(short, torch.zeros_like(win_n), win_n)

    sink_tokens = sink_n * b
    window_tokens = seq_lens - win_start * b
    packed = torch.where(short, seq_lens, sink_tokens + window_tokens).to(
        dtype=seq_lens.dtype
    )

    cols = torch.arange(width, device=device)
    sink_idx = cols.unsqueeze(0).expand(num_reqs, width)
    in_sink = sink_idx < sink_n.unsqueeze(1)
    win_col = sink_idx - sink_blocks
    in_win = (sink_idx >= sink_blocks) & (win_col < win_n.unsqueeze(1)) & (win_col >= 0)
    src = torch.where(in_win, win_start.unsqueeze(1) + win_col, sink_idx)
    src = src.clamp(0, max_col)
    gathered = block_table.gather(1, src.to(dtype=torch.long))
    valid = in_sink | in_win
    page = torch.where(valid, gathered, torch.zeros_like(gathered))
    return page.to(dtype=dtype), packed
