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
    """Let a direct-reload weight update leave out parameters, e.g. the frozen
    base weights of merged LoRA training. Only safe for parameters post-load
    processing leaves unchanged (such as bf16 weights without a kernel layout);
    any other left-out parameter is silently corrupted (e.g. Blackwell bf16 MoE
    experts). Padded parameters must still be resent, and level-2 sleep, which
    discards all weights, cannot be used between updates."""
