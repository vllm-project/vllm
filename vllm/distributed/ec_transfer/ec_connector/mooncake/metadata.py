# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metadata exchanged by the Mooncake encoder-cache connector."""

from __future__ import annotations

from dataclasses import dataclass, field

from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (
    StoreLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.memfd_prefetch import (  # noqa: E501
    MemfdLoad,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.memfd_region import (  # noqa: E501
    MemfdDescriptor,
)


@dataclass(slots=True)
class ECMooncakeLoadSpec:
    """Describe a remote reservation or resident allocation to load."""

    mm_hash: str
    nbytes: int
    shape: tuple[int, ...]
    dtype: str
    transfer_id: str
    # The consumer pool still holds this item, so the load is a local handoff:
    # no transfer, no producer.
    local: bool = False


@dataclass(slots=True)
class ECMooncakePushSpec:
    """Describe a destination reservation prepared before a tensor is ready."""

    mm_hash: str
    nbytes: int
    shape: tuple[int, ...]
    dtype: str
    consumer_zmq: str
    transfer_id: str
    request_id: str = ""


@dataclass
class ECMooncakeConnectorMetadata(ECConnectorMetadata):
    """Worker operations emitted for one Scheduler step."""

    loads: list[ECMooncakeLoadSpec] = field(default_factory=list)
    pushes: list[ECMooncakePushSpec] = field(default_factory=list)
    freed: list[str] | None = None
    store_candidates: dict[str, TensorSpec] = field(default_factory=dict)
    store_loads: dict[str, StoreLoadSpec] = field(default_factory=dict)
    store_shared_loads: dict[str, MemfdLoad] = field(default_factory=dict)
    store_shared_region: MemfdDescriptor | None = None
    store_prefetch_stats: dict[str, int] = field(default_factory=dict)


@dataclass
class ECMooncakeWorkerMetadata(ECConnectorWorkerMetadata):
    """Completion state reported from Workers to the Scheduler."""

    loaded: set[str] = field(default_factory=set)
    failed_loads: set[str] = field(default_factory=set)
    # Items the receive pool dropped under pressure. The scheduler assumes an
    # evicted item stays resident until told otherwise.
    reclaimed: set[str] = field(default_factory=set)
    pending_saves: bool = False
    failed_saves: set[str] = field(default_factory=set)
    store_read_results: dict[str, bool] = field(default_factory=dict)
    store_copy_done: set[str] = field(default_factory=set)

    def aggregate(self, other: ECConnectorWorkerMetadata) -> ECMooncakeWorkerMetadata:
        assert isinstance(other, ECMooncakeWorkerMetadata)
        return ECMooncakeWorkerMetadata(
            # Every tensor-parallel rank gathers the embedding from its own
            # cache, so an item counts as loaded only where all of them have
            # it; one rank falling short must fail the load rather than leave
            # the scheduler believing it is ready.
            loaded=self.loaded & other.loaded,
            failed_loads=self.failed_loads | other.failed_loads,
            reclaimed=self.reclaimed | other.reclaimed,
            pending_saves=self.pending_saves or other.pending_saves,
            failed_saves=self.failed_saves | other.failed_saves,
            store_read_results={
                load_id: hit and other.store_read_results[load_id]
                for load_id, hit in self.store_read_results.items()
                if load_id in other.store_read_results
            },
            store_copy_done=self.store_copy_done & other.store_copy_done,
        )
