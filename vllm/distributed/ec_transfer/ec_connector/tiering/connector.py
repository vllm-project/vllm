# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Public connector shell for tiered encoder-cache offloading."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.distributed.ec_transfer.ec_connector.cpu.connector import (
    ECCPUConnector,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.request import Request


class ECTieringConnector(ECCPUConnector):
    """CPU-primary connector with optional asynchronous secondary tiers.

    After an encoder cache reset, the engine uses its own filesystem keys
    until shutdown or the next opted-in versioned weight update. A restart
    uses the configured initial_weight_version or the original shared namespace.
    Use a different root_dir when restarting with different weights under
    the same model identity.
    """

    _encoder_cache_query: Callable[[Request, int], int | None]

    def reset_for_weight_version(self, weight_version: str) -> None:
        from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
            ECTieringScheduler,
        )

        assert isinstance(self.connector_scheduler, ECTieringScheduler)
        self.connector_scheduler.reset(weight_version)

    def on_new_request(self, request: Request) -> None:
        assert self.connector_scheduler is not None
        self.connector_scheduler.on_new_request(request)

    def bind_encoder_cache_query(
        self, query: Callable[[Request, int], int | None]
    ) -> None:
        super().bind_encoder_cache_query(query)
        self._encoder_cache_query = query

    def ensure_cache_available(
        self, request: Request, num_computed_tokens: int
    ) -> bool:
        assert self.connector_scheduler is not None
        local_cache_hashes = {
            feature.identifier
            for i, feature in enumerate(request.mm_features)
            if self._encoder_cache_query(request, i)
            == request.get_num_encoder_embeds(i)
        }
        return self.connector_scheduler.ensure_cache_available(
            request, num_computed_tokens, local_cache_hashes
        )

    def _make_scheduler(self, vllm_config: VllmConfig):
        from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
            ECTieringScheduler,
        )

        self._encoder_cache_query = lambda request, input_id: None
        return ECTieringScheduler(vllm_config)
