# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SoloSpec draft pass of a Nemotron-H target on NVIDIA GPUs: the draft
forward runs the Mamba and MoE decoder layers with fused draft kernels where
the kernels support them (`solospec_fused_mamba.py`, `solospec_fused_moe.py`).
"""

import torch.nn as nn

from vllm.models.nemotron_h.common import solospec
from vllm.models.nemotron_h.nvidia.solospec_fused_mamba import fused_mamba_blocks
from vllm.models.nemotron_h.nvidia.solospec_fused_moe import fused_moe_blocks


class NemotronHSoloSpecSpeculator(solospec.NemotronHSoloSpecSpeculator):
    def draft_blocks(self, layers: dict[int, nn.Module]) -> dict[int, nn.Module]:
        # The kernels read the target's weights, so they do not run a layer
        # with a draft weight of its own.
        assert self.adapter is not None
        replaced = self.adapter.replaced_layers
        blocks = fused_mamba_blocks(layers, self.num_query_per_req, replaced)
        if self.options.moe_routing == "shared":
            blocks |= fused_moe_blocks(
                layers, self.num_query_per_req, self.max_num_reqs, replaced
            )
        return blocks
