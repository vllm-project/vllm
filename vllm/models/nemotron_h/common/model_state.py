# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-runner state of Nemotron-H when the speculator proposes draft trees."""

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.spec_decode.tree_utils.verify_state import TreeVerifyMixin


class NemotronHModelState(TreeVerifyMixin, MambaHybridModelState):
    """Mamba-hybrid model state that verifies draft trees. The model picks it
    only when the speculator proposes draft trees
    (`speculator_config.proposes_draft_trees`); otherwise its model state is
    the stock one."""

    def get_tree_conv_history(self) -> int:
        # The Mamba fields are those of the text config: the model config
        # itself for the plain model, its `text_config` for the VL wrapper.
        return self.model_config.hf_text_config.conv_kernel - 1
