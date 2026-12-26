# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless CSF encoding of MXFP4 (E8M0) expert block scales for b12x.

Each scale matrix is stored as a compact fixed plane plus a short list of
exception words, which b12x consumes as resident compressed expert scales.
"""

import torch

# MXFP4 (E8M0) scales: b12x consumes canonical planes per expert. Each 16-row
# slab holds one base byte per row, then every row's one-bit selectors
# (``ceil(cols / 8)`` bytes per row, low bit first); a set bit selects
# ``base + 1`` over ``base``. Exceptions are sorted uint32 words: low 24 bits a
# flat ``row * cols + col`` position, high 8 bits the exact scale byte.
# TODO: use FlashInfer's encoder (flashinfer-ai/flashinfer#9495) once the pinned
# version ships it.
MXFP4_CSF_ROWS = 16

# Upper bound for the per-chunk byte histogram (256 int32 counters per row),
# which also bounds the other temporaries of a chunk.
_MAX_HISTOGRAM_BYTES = 64 << 20


def encode_mxfp4_csf_scales(
    scales: torch.Tensor,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Encode `[experts, rows, cols]` E8M0 block scales as b12x MXFP4 planes.

    A row's base is the lowest byte whose two-value window `{base, base + 1}`
    holds the most of the row's bytes, which minimizes exceptions. The encoding
    runs on the device of `scales`. Returns each expert's fixed plane (uint8)
    and exception words (uint32) on the CPU.
    """
    if scales.dim() != 3 or scales.element_size() != 1:
        raise ValueError(
            f"Expected [experts, rows, cols] byte scales, got {scales.shape}"
        )
    experts, rows, cols = scales.shape
    if (
        experts == 0
        or rows == 0
        or rows % MXFP4_CSF_ROWS
        or not 1 <= cols <= 255
        or rows * cols > 1 << 24
    ):
        raise ValueError(
            "MXFP4 CSF needs nonempty experts, positive rows divisible by 16, "
            "1..255 columns and at most "
            f"2**24 scales per matrix, got {rows}x{cols}"
        )
    raw = scales.contiguous().view(torch.uint8)
    device = raw.device
    row_bytes = -(-cols // 8)
    shifts = torch.arange(8, dtype=torch.uint8, device=device)
    chunk = max(1, _MAX_HISTOGRAM_BYTES // (rows * 256 * 4))
    fixed: list[torch.Tensor] = []
    exceptions: list[torch.Tensor] = []
    for first in range(0, experts, chunk):
        values = raw[first : first + chunk]
        n = values.shape[0]
        rows_view = values.reshape(n * rows, cols)
        counts = torch.zeros((n * rows, 256), dtype=torch.int32, device=device)
        counts.scatter_add_(
            1,
            rows_view.to(torch.int64),
            torch.ones((1, 1), dtype=torch.int32, device=device).expand(n * rows, cols),
        )
        # argmax returns the first maximum, so the lowest base wins ties.
        bases = (counts[:, :255] + counts[:, 1:]).argmax(1).to(torch.int16)
        del counts
        offsets = rows_view.to(torch.int16) - bases[:, None]
        selected = offsets == 1
        outliers = (offsets != 0) & ~selected
        padded = torch.zeros(
            (n * rows, row_bytes * 8), dtype=torch.uint8, device=device
        )
        padded[:, :cols] = selected
        bits = (padded.view(n * rows, row_bytes, 8) << shifts).sum(2, dtype=torch.uint8)
        slabs = torch.cat(
            (
                bases.to(torch.uint8).view(n, rows // MXFP4_CSF_ROWS, MXFP4_CSF_ROWS),
                bits.view(n, rows // MXFP4_CSF_ROWS, MXFP4_CSF_ROWS * row_bytes),
            ),
            dim=2,
        )
        # Row-major nonzero keeps each expert's positions in increasing order.
        where = outliers.view(n, rows * cols).nonzero()
        positions = where[:, 1]
        bytes_ = values.reshape(n, rows * cols)[where[:, 0], positions]
        words = (bytes_.to(torch.int64) << 24) | positions
        per_expert = torch.bincount(where[:, 0], minlength=n)
        # One device-to-host copy of the counts followed by the words.
        packed = torch.cat((per_expert, words)).cpu()
        sizes = packed[:n].tolist()
        words_cpu = packed[n:].to(torch.uint32)
        fixed.extend(slabs.cpu().unbind(0))
        exceptions.extend(words_cpu.split(sizes))
    return tuple(fixed), tuple(t.contiguous() for t in exceptions)
