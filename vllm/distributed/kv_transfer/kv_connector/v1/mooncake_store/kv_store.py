# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler side of Mooncake Store as a KV store."""

from collections.abc import Callable, Sequence

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.store.interface import (
    KVKey,
    KVStoreConnector,
    LookupResult,
    StoreLoadJob,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    LOOKUP_MODE,
    PROBE_MODE,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.worker import (  # noqa: E501
    LookupKeyClient,
)
from vllm.v1.core.kv_cache_utils import BlockHash


class MooncakeKVStore(KVStoreConnector):
    """Answers which keys Mooncake Store holds, through worker rank 0, which
    owns the store client.

    A lookup leases every key it finds (`batch_is_exist`). With
    `VLLM_MOONCAKE_STORE_SELECTIVE_LEASE`, lookups probe without a lease and
    `prepare_load` leases only the keys a load reads. Without `lookup_async`
    (the default), `lookup` and the selective `prepare_load` calls after it
    wait for rank 0's answers for up to `lookup_timeout_s` together.
    """

    def __init__(self, vllm_config: VllmConfig, client: LookupKeyClient):
        assert vllm_config.kv_transfer_config is not None
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self._client = client
        self._non_block = extra_config.get("lookup_async", False)
        self._lookup_mode = (
            PROBE_MODE if envs.VLLM_MOONCAKE_STORE_SELECTIVE_LEASE else LOOKUP_MODE
        )
        self._loads: list[StoreLoadJob] = []

    def prefetch(
        self,
        request_id: str,
        keys: Callable[[], Sequence[KVKey]],
        block_hashes: Sequence[BlockHash],
    ) -> None:
        if self._non_block:
            self._client.prefetch(request_id, keys, block_hashes, self._lookup_mode)

    def lookup(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[LookupResult]:
        present = self._client.lookup(
            request_id,
            keys,
            block_hashes,
            self._lookup_mode,
            non_block=self._non_block,
        )
        if present is None:
            return [LookupResult.PENDING] * len(keys)
        return [LookupResult.HIT if hit else LookupResult.MISS for hit in present]

    def prepare_load(
        self,
        request_id: str,
        keys: Sequence[KVKey],
        block_hashes: Sequence[BlockHash],
    ) -> Sequence[bool] | None:
        if self._lookup_mode == LOOKUP_MODE:
            # The lookup already leased the keys.
            return [True] * len(keys)
        return self._client.lease(
            request_id, keys, block_hashes, non_block=self._non_block
        )

    def load(self, job: StoreLoadJob) -> None:
        self._loads.append(job)

    def take_loads(self) -> list[StoreLoadJob]:
        """Loads to send to the workers with this step."""
        loads, self._loads = self._loads, []
        return loads

    def discard_lookup(self, request_id: str) -> None:
        self._client.discard(request_id)
