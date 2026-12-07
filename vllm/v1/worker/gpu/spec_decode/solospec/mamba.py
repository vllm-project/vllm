# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The read-only pass of Mamba2 layers in the SoloSpec draft pass.

The draft pass runs the target's own layers over a block of decode rows per
request and must leave the *committed state* as it is: the recurrent state
after the last accepted token, from which the next verification starts. In a
*read-only pass* a Mamba2 layer starts each request from its committed state,
as a verification does, and stores no conv or SSM state. `MambaMixer2` runs
one when its metadata has `read_only_state_indices_d`. With ReplaySSM, the
state block of a request holds a checkpoint, not the committed SSM state: the
drafter then writes the committed state to a second block of each request
first, and the SSM step reads it from there (`read_only_ssm_state_indices_d`).
"""

from dataclasses import replace

import torch

from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


class SoloSpecMambaDraftBuffers:
    """Persistent tensors of the read-only pass, made once so that a FULL CUDA
    graph keeps reading the same addresses. One object serves all Mamba2
    layers."""

    def __init__(
        self, max_num_reqs: int, num_spec_tokens: int, device: torch.device
    ) -> None:
        self.null_state_indices = torch.full(
            (max_num_reqs, 1 + num_spec_tokens),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )

    def read_only(
        self,
        metadata: Mamba2AttentionMetadata,
        ssm_state_indices: torch.Tensor | None = None,
    ) -> Mamba2AttentionMetadata:
        """The metadata of a read-only pass over the decode rows of `metadata`.
        With ReplaySSM, the SSM step reads the committed state from
        `ssm_state_indices`."""
        assert metadata.num_prefills == 0, "a read-only pass has decode rows only"
        # The kernels skip null destinations only on speculative decode rows.
        assert metadata.num_accepted_tokens is not None
        state_indices = metadata.state_indices_tensor_d
        assert state_indices is not None
        num_reqs = state_indices.shape[0]
        assert num_reqs <= self.null_state_indices.shape[0]
        return replace(
            metadata,
            read_only_state_indices_d=self.null_state_indices[:num_reqs],
            read_only_ssm_state_indices_d=(
                None if ssm_state_indices is None else ssm_state_indices[:num_reqs]
            ),
        )
