# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU reference for the GDP decode input plan."""

import torch

from vllm.models.nemotron_shortcut.nvidia.gdp_replay import GdpReplayPlanner
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


class ReferencePlanner(GdpReplayPlanner):
    """Replace only the Triton input packing kernel with PyTorch."""

    def _launch_plan(self, slots, loc, out, row, dst, tokens, batch, padded):
        valid = (loc[1:] - loc[:-1]).to(torch.int32)
        assert self.trackers is not None
        committed = self.trackers[slots[0].long(), :3].T
        out.zero_()
        for tensor, live in zip(out[:4], (valid, *committed), strict=True):
            tensor[:batch] = live
        out[4:] = NULL_BLOCK_ID
        for group_slots, tensor in zip(slots, out[4:], strict=True):
            tensor[:batch] = group_slots
        self.seeds[:, 0] = torch.randint(0, 2**32, (self.seeds.size(0),))
        if dst is not None:
            num_rows = dst.numel()
            repeats = (loc[1:] - loc[:-1]).long()
            request = torch.repeat_interleave(
                torch.arange(batch), repeats, output_size=num_rows
            )
            start = torch.repeat_interleave(
                loc[:batch].long(), repeats, output_size=num_rows
            )
            dst.copy_(request * tokens + torch.arange(num_rows) - start)
