# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where a CPU KV tensor's rows are, independent of who allocated them."""

from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True, slots=True)
class HostBufferRegion:
    """A contiguous span of a worker's host memory that a peer engine may
    register with a transfer backend."""

    base_addr: int
    nbytes: int


class TensorRows(NamedTuple):
    """Row i of a 2D int8 KV tensor starts at `base + i * stride` and holds
    `size` bytes. Copy plans need nothing more, so they can address memory that
    this process has not allocated."""

    base: int
    stride: int
    size: int
    num_rows: int

    @classmethod
    def of(cls, tensor: torch.Tensor) -> "TensorRows":
        """Describe a host KV tensor, rejecting anything else."""
        assert tensor.dtype == torch.int8
        assert tensor.ndim == 2
        assert tensor.device.type == "cpu"
        num_rows, size = tensor.shape
        return cls(tensor.data_ptr(), tensor.stride(0), size, num_rows)
