# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup cache lifecycle interface."""

from typing import TYPE_CHECKING

from vllm.preload.transport import Seedable

if TYPE_CHECKING:
    import torch

    from vllm.preload.transport import SeedTransport


# TODO: Split CompileArtifactWarmupCache out of WarmupCache once Triton/CuteDSL
# compiled-artifact caching is wired in, collapsing WarmupCache to one pre-warmup pull.
class WarmupCache(Seedable):
    """One warmup cache shared across peers (daemons or engines)."""

    def pull_before_load(self, transport: "SeedTransport | None") -> None:
        """Pull artifacts that must be in place before model loading."""

    def pull_before_warmup(
        self, transport: "SeedTransport | None", model: "torch.nn.Module"
    ) -> None:
        """Pull artifacts keyed on the loaded model before kernel warmup."""

    def push(self, *, model: "torch.nn.Module | None" = None) -> None:
        """Push warmed-up artifacts to shared stores."""
