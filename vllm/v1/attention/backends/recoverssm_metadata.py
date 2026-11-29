# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import abc
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RecoverSSMPostprocessMetadata:
    """Metadata used during postprocessing for align-mode prefix caching."""

    num_spec_decodes: int
    request_indices: torch.Tensor | None
    block_table: torch.Tensor
    num_computed_tokens: torch.Tensor
    block_size: int


class RecoverSSMMetadata(abc.ABC):
    @abc.abstractmethod
    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
        raise NotImplementedError

    @classmethod
    def commit_recoverssm_states(
        cls, step: Sequence["RecoverSSMMetadata"], num_accepted_tokens: torch.Tensor
    ) -> Sequence[RecoverSSMPostprocessMetadata | None]:
        """The commits of a step's KV cache groups whose metadata is of this
        class, in one call (a subclass may fuse them)."""
        return [m.commit_recoverssm_state(num_accepted_tokens) for m in step]
