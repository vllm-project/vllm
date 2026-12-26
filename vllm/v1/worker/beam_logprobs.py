# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch

from vllm.utils.torch_utils import async_tensor_h2d


def beam_logit_rows(
    beam_mask: np.ndarray,
    device: torch.device,
    starts: np.ndarray | torch.Tensor | None = None,
) -> slice | torch.Tensor | None:
    """Locate beam steps in batch order. A beam step generates one token."""
    rows = np.flatnonzero(beam_mask)
    if not len(rows):
        return None
    if isinstance(starts, torch.Tensor):
        # Adaptive verification keeps the compacted request boundaries on device.
        return starts.index_select(0, async_tensor_h2d(rows, device)).long()
    if starts is not None:
        rows = starts[rows]
    if rows[-1] - rows[0] + 1 == len(rows):
        return slice(int(rows[0]), int(rows[-1]) + 1)
    return async_tensor_h2d(rows, device)


def topk_logprob_ids(
    logits: torch.Tensor,
    k: int,
    stable_rows: slice | torch.Tensor | None,
    *,
    batch_invariant: bool = False,
) -> torch.Tensor:
    stable = None
    if stable_rows is not None:
        # Break ties across the top-k cutoff for beam rows.
        stable = torch.argsort(
            logits[stable_rows], dim=-1, descending=True, stable=True
        )[:, :k]
        if stable.shape[0] == logits.shape[0]:
            return stable

    values, token_ids = torch.topk(logits, k, dim=-1)
    if batch_invariant:
        # Keep the GPU sampler's token-ID tie order within the selected top-k.
        token_ids, order = token_ids.sort(dim=-1)
        values = values.gather(-1, order)
        order = values.sort(dim=-1, descending=True, stable=True).indices
        token_ids = token_ids.gather(-1, order)
    if stable is not None:
        token_ids[stable_rows] = stable
    return token_ids
