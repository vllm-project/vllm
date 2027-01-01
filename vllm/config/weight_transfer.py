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
    allow_partial_updates: bool = False
    """Let a direct-reload weight update leave out whole linear and MoE layers,
    e.g. the frozen base weights of merged LoRA training; they keep their runtime
    weights and skip post-load processing. A layer sent only in part, or a padded
    parameter left out, raises. Level-2 sleep, which discards all weights, cannot
    be used between updates."""
