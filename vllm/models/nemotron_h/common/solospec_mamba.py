# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 mixer of Nemotron-H that can run the SoloSpec read-only pass.

The SoloSpec draft pass runs the target's own layers over a block of decode
rows per request and must leave the *committed state* as it is: the recurrent
state after the last accepted token, from which the next verification starts.
In a *read-only pass* a Mamba2 layer starts each request from its committed
state, as a verification does, and stores no conv or SSM state.

With SoloSpec, Nemotron-H builds `SoloSpecMambaMixer2` in place of
`MambaMixer2`. The subclass runs a read-only pass when the layer's metadata is a
`SoloSpecDraftMamba2Metadata` and is `MambaMixer2` otherwise. A flag in
`MambaMixer2` and its metadata would add a SoloSpec-only branch to the decode
path of every Mamba2 model; the subclass leaves them as they are. Its cost is a
copy of the non-ReplaySSM decode branch of `MambaMixer2.conv_ssm_forward`,
which the tests compare with the stock path. With ReplaySSM, the state block of
a request holds a checkpoint, not the committed SSM state: the draft pass then
writes the committed state to a second block of each request first
(`nvidia/solospec_replay.py`), and the SSM step reads it from there
(`ssm_state_indices_d`).

Both stock kernels read the committed state and store nothing:
- SSM: `selective_state_update` stores the state of each row at its
  destination. Every destination is the null block, whose store the Triton and
  FlashInfer kernels skip.
- Conv: `causal_conv1d_update` with `update_state=False`.
"""

from dataclasses import dataclass, fields

import torch

from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import selective_state_update
from vllm.v1.attention.backends.mamba2_attn import Mamba2AttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@dataclass(kw_only=True)
class SoloSpecDraftMamba2Metadata(Mamba2AttentionMetadata):
    """Metadata of a read-only pass: decode rows only, plus where they store."""

    # [num_reqs, 1 + K] SSM state destinations, all the null block.
    null_state_indices_d: torch.Tensor
    # [num_reqs, 1 + K] blocks of the committed SSM state, read at the column
    # of `state_indices_tensor_d` that a verification would read.
    ssm_state_indices_d: torch.Tensor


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
    ) -> SoloSpecDraftMamba2Metadata:
        """The metadata of a read-only pass over the decode rows of `metadata`.
        The SSM step reads the committed state from `ssm_state_indices`, or
        from the blocks of `metadata`."""
        assert metadata.num_prefills == 0, "a read-only pass has decode rows only"
        # The kernels skip null destinations only on speculative decode rows.
        assert metadata.num_accepted_tokens is not None
        state_indices = metadata.state_indices_tensor_d
        assert state_indices is not None
        num_reqs = state_indices.shape[0]
        assert num_reqs <= self.null_state_indices.shape[0]
        return SoloSpecDraftMamba2Metadata(
            **{f.name: getattr(metadata, f.name) for f in fields(metadata)},
            null_state_indices_d=self.null_state_indices[:num_reqs],
            ssm_state_indices_d=(
                state_indices
                if ssm_state_indices is None
                else ssm_state_indices[:num_reqs]
            ),
        )


class SoloSpecMambaMixer2(MambaMixer2):
    """`MambaMixer2` whose decode step can be a read-only pass."""

    def conv_ssm_forward(
        self,
        projected_states: torch.Tensor,
        output: torch.Tensor,
    ):
        """Runs a read-only pass for `SoloSpecDraftMamba2Metadata`, else the
        stock forward."""
        attn_metadata = get_forward_context().attn_metadata
        metadata = (
            attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
        )
        if not isinstance(metadata, SoloSpecDraftMamba2Metadata):
            return super().conv_ssm_forward(projected_states, output)

        # The decode branch of `MambaMixer2.conv_ssm_forward` without
        # ReplaySSM, without its stores.
        num_tokens = metadata.num_decode_tokens
        state_indices = metadata.state_indices_tensor_d
        assert state_indices is not None
        hidden_states_B_C, dt = torch.split(
            projected_states[:num_tokens, self.tped_intermediate_size :],
            [self.tped_conv_size, self.tped_dt_size],
            dim=-1,
        )

        hidden_states_B_C = causal_conv1d_update(
            hidden_states_B_C,
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2),
            self.conv_weights,
            self.conv1d.bias,
            self.activation,
            conv_state_indices=state_indices,
            num_accepted_tokens=metadata.num_accepted_tokens,
            query_start_loc=metadata.query_start_loc_d,
            # With ReplaySSM, `state_indices` has two columns, not 1 + K.
            max_query_len=1 + self.num_spec,
            update_state=False,
        )
        hidden_states, B, C = self.split_hidden_states_B_C_fn(hidden_states_B_C)

        n_groups = self.n_groups // self.tp_size
        selective_state_update(
            self.kv_cache[1],
            hidden_states.view(-1, self.num_heads // self.tp_size, self.head_dim),
            dt[:, :, None].expand(-1, -1, self.head_dim),
            self.A[:, None, None]
            .expand(-1, self.head_dim, self.ssm_state_size)
            .to(dtype=torch.float32),
            B.view(-1, n_groups, B.shape[1] // n_groups),
            C.view(-1, n_groups, C.shape[1] // n_groups),
            self.D[:, None].expand(-1, self.head_dim),
            self.dt_bias[:, None].expand(-1, self.head_dim),
            dt_softplus=True,
            state_batch_indices=metadata.ssm_state_indices_d,
            dst_state_batch_indices=metadata.null_state_indices_d,
            out=output[:num_tokens].view(num_tokens, -1, self.head_dim),
            num_accepted_tokens=metadata.num_accepted_tokens,
            cu_seqlens=metadata.query_start_loc_d,
            is_blackwell=self.is_blackwell,
        )
