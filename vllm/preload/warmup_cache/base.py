# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup cache lifecycle interface."""

from typing import TYPE_CHECKING

from vllm.preload.transport import Seedable

if TYPE_CHECKING:
    import torch

    from vllm.preload.daemon import WeightCacheDaemon
    from vllm.preload.transport import SeedTransport


class WarmupCache(Seedable):
    """One warmup cache shared across peers (daemons or engines)."""

    def adopt(
        self,
        transport: "SeedTransport | None",
        *,
        model: "torch.nn.Module | None" = None,
    ) -> None:
        """Adopt cached artifacts from shared stores or a peer."""

    def publish(self, *, model: "torch.nn.Module | None" = None) -> None:
        """Publish warmed-up artifacts to shared stores."""

    def warmup(self, daemon: "WeightCacheDaemon", transport: "SeedTransport") -> None:
        """Daemon-only: adopt, run local kernel warmup, and publish."""
