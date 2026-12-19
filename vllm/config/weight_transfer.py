# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Literal

from vllm.config.utils import config


@config
class WeightTransferConfig:
    """Configuration for weight transfer during RL training."""

    backend: (
        Literal[
            "nccl",
            "torch_dist",
            "ipc",
            "sparse_nccl",
            "sparse_disk",
            "sharded_rdt",
            "sharded_nixl",
            "nccl_m2n",
            "inproc",
        ]
        | str
    ) = "nccl"
    """The backend to use for weight transfer. Validated against the
    `WeightTransferEngineFactory` registry at engine creation time.
    """
