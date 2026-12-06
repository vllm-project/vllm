# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-head attention sinks for HY4 attention PCP prefill."""

import torch

from vllm.config.parallel import ParallelGroup
from vllm.distributed.parallel_state import get_pcp_group


def gather_full_sinks_(sinks: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    """All-gather this rank's sinks into `out` across the attention PCP group.

    `out` is filled in place, so captured graphs read reloaded sinks. It is
    allocated on the first call, when `out` is None.
    """
    group = get_pcp_group(ParallelGroup.ATTENTION)
    full = group.all_gather(sinks.to(group.device), dim=0)
    if out is None:
        out = torch.empty_like(full)
    out.copy_(full)
    return out
