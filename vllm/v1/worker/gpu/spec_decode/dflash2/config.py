# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    # Draft-side watermarking doesn't cover candidate-head drafting yet.
    supports_watermarking = False


class DFlash2TreeSpeculatorConfig(DFlash2SpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2TreeSpeculator"
    )

    @property
    def num_query_tokens(self) -> int:
        from vllm.v1.worker.gpu.spec_decode.tree import parse_tree_spec

        return parse_tree_spec(self.spec_config.speculative_token_tree).max_depth + 1

    @property
    def num_lookahead_tokens(self) -> int:
        # The target verifies all nodes; the drafter only queries each depth.
        return self.num_speculative_tokens + 1 if self.num_scheduled_spec_tokens else 0
