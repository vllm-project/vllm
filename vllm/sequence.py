# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence and its related classes."""

from dataclasses import dataclass

import torch

from vllm.utils.math_utils import cdiv


# cannot use msgspec.Struct here because Dynamo does not support it
@dataclass
class IntermediateTensors:
    """For all pipeline stages except the last, we need to return the hidden
    states and residuals to be sent to the next stage. This data structure
    contains the hidden states and residuals for a request.

    The tensors named in `sequence_parallel` hold only this tensor-parallel
    rank's `cdiv(num_tokens, tp_size)` rows of the padded batch.
    """

    tensors: dict[str, torch.Tensor]
    sequence_parallel: frozenset[str]

    def __init__(
        self,
        tensors: dict[str, torch.Tensor],
        sequence_parallel: frozenset[str] = frozenset(),
    ) -> None:
        # manually define this function, so that
        # Dynamo knows `IntermediateTensors()` comes from this file.
        # Otherwise, dataclass will generate this function by evaluating
        # a string, and we will lose the information about the source file.
        self.tensors = tensors
        self.sequence_parallel = sequence_parallel

    def __getitem__(self, key: str | slice):
        if isinstance(key, str):
            return self.tensors[key]
        elif isinstance(key, slice):
            if not self.sequence_parallel:
                return self.__class__({k: v[key] for k, v in self.tensors.items()})
            from vllm.distributed import get_tensor_model_parallel_world_size

            assert key.start is None and key.step is None
            sp_key = slice(cdiv(key.stop, get_tensor_model_parallel_world_size()))
            return IntermediateTensors(
                {
                    k: v[sp_key if k in self.sequence_parallel else key]
                    for k, v in self.tensors.items()
                },
                self.sequence_parallel,
            )

    def __setitem__(self, key: str, value: torch.Tensor):
        self.tensors[key] = value

    def items(self):
        return self.tensors.items()

    def __len__(self):
        return len(self.tensors)

    def __eq__(self, other: object):
        if not isinstance(other, self.__class__):
            return False
        if self.tensors.keys() != other.tensors.keys():
            return False
        return all(torch.equal(self.tensors[k], other.tensors[k]) for k in self.tensors)

    def __repr__(self) -> str:
        return f"IntermediateTensors(tensors={self.tensors})"

    @staticmethod
    def empty_like(
        intermediate_tensors: "IntermediateTensors",
    ) -> "IntermediateTensors":
        tensors = {
            k: torch.empty_like(v) for k, v in intermediate_tensors.tensors.items()
        }
        return IntermediateTensors(tensors)
