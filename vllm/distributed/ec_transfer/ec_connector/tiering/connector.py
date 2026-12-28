# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Public connector shell for tiered encoder-cache offloading."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.distributed.ec_transfer.ec_connector.cpu.connector import (
    ECCPUConnector,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import ECCPUConnectorProm

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.ec_transfer.ec_connector.metrics import (
        PromMetric,
        PromMetricT,
    )
    from vllm.v1.request import Request


class ECTieringConnector(ECCPUConnector):
    """CPU-primary connector with optional asynchronous secondary tiers.

    After an encoder cache reset, the engine uses its own filesystem keys
    until shutdown or the next explicit version selection when opted in. A restart
    uses the configured initial_weight_version or the original shared namespace.
    Use a different root_dir when restarting with different weights under
    the same model identity.
    """

    _encoder_cache_query: Callable[[Request, int], int | None]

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

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> ECCPUConnectorProm:
        return ECTieringProm(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    def _make_scheduler(self, vllm_config: VllmConfig):
        from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
            ECTieringScheduler,
        )

        self._encoder_cache_query = lambda request, input_id: None
        scheduler = ECTieringScheduler(vllm_config)
        self.select_weight_version = scheduler.select_weight_version
        return scheduler


class ECTieringProm(ECCPUConnectorProm):
    def __init__(self, vllm_config, metric_types, labelnames, per_engine_labelvalues):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        ec = vllm_config.ec_transfer_config
        if not ec.get_from_extra_config("secondary_tiers", []):
            return
        for op in ("read", "write", "delete"):
            for name, doc in (
                (
                    f"pending_{op}_jobs",
                    f"In-flight (queued or running) EC filesystem {op} jobs.",
                ),
                (
                    f"pending_{op}_bytes",
                    f"Bytes in in-flight (queued or running) EC filesystem {op} jobs.",
                ),
                (
                    f"oldest_{op}_queue_age_seconds",
                    (
                        f"Seconds the oldest waiting (not yet started) "
                        f"EC filesystem {op} job has queued."
                    ),
                ),
                (
                    f"{op}_failures",
                    (
                        f"Failed EC filesystem {op} completions "
                        "(excludes rejected submissions)."
                    ),
                ),
            ):
                name = f"vllm:ec_fs_{name}"
                if name.endswith("_failures"):
                    metric = self._counter_cls(
                        name=name, documentation=doc, labelnames=labelnames
                    )
                else:
                    metric = self._gauge_cls(
                        name=name,
                        documentation=doc,
                        labelnames=labelnames,
                        multiprocess_mode="mostrecent",
                    )
                for engine, labels in per_engine_labelvalues.items():
                    self._bound[engine, name] = metric.labels(*labels)
