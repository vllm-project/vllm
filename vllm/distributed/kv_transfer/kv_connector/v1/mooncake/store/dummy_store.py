# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from typing import Any

from vllm.distributed.mooncake_store import DEFAULT_TENANT_ID, MooncakeStoreConfig
from vllm.logger import init_logger

logger = init_logger(__name__)

MOONCAKE_NO_AVAILABLE_HANDLE = -200


class MooncakeDummyStore:
    """Bound concurrent transfers to the DummyClient's shared staging buffer."""

    def __init__(self, store: Any, config: MooncakeStoreConfig) -> None:
        if config.tenant_id != DEFAULT_TENANT_ID:
            raise ValueError(
                "DummyClient uses the tenant of the connected mooncake_client. "
                "Configure the tenant on that process and omit tenant_id here."
            )
        ret = store.setup_dummy(
            0, config.local_buffer_size, config.client_server_address
        )
        if ret != 0:
            raise RuntimeError(
                f"Mooncake setup_dummy failed for {config.client_server_address}: {ret}"
            )
        self._store = store
        # Leave room for rounding in Mooncake's suballocator.
        self._batch_budget = config.local_buffer_size * 7 // 8
        self._transfer_lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    def register_buffer(self, addr: int, size: int) -> int:
        ret = self._store.register_buffer(addr, size)
        if ret != 0:
            raise RuntimeError(
                f"Mooncake DummyClient could not register {size} KV buffer bytes: {ret}"
            )
        return ret

    def batch_get_into_multi_buffers(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]]
    ) -> list[int]:
        return self._transfer(keys, addrs, sizes)

    def batch_put_from_multi_buffers(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        config: Any,
    ) -> list[int]:
        return self._transfer(keys, addrs, sizes, config)

    def _transfer(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        config: Any = None,
    ) -> list[int]:
        group_ids = getattr(config, "group_ids", None)

        def transfer_batch(start: int, stop: int) -> list[int]:
            args = (keys[start:stop], addrs[start:stop], sizes[start:stop])
            with self._transfer_lock:
                if config is None:
                    batch_results = self._store.batch_get_into_multi_buffers(*args)
                else:
                    if group_ids:
                        config.group_ids = group_ids[start:stop]
                    try:
                        batch_results = self._store.batch_put_from_multi_buffers(
                            *args, config
                        )
                    finally:
                        if group_ids:
                            config.group_ids = group_ids
            count = stop - start
            if len(batch_results) != count:
                logger.warning(
                    "Mooncake returned %d results for %d keys",
                    len(batch_results),
                    count,
                )
                return [-1] * count
            return batch_results

        results: list[int] = []
        start = batch_bytes = 0
        for index, key_sizes in enumerate(sizes):
            key_bytes = sum(((max(1, size) + 63) // 64) * 64 for size in key_sizes)
            if start < index and batch_bytes + key_bytes > self._batch_budget:
                results.extend(transfer_batch(start, index))
                start, batch_bytes = index, 0
            if key_bytes > self._batch_budget:
                logger.warning(
                    "Mooncake key %s needs %d staging bytes, exceeding the "
                    "DummyClient batch budget of %d bytes. Increase local_buffer_size.",
                    keys[index],
                    key_bytes,
                    self._batch_budget,
                )
                results.append(MOONCAKE_NO_AVAILABLE_HANDLE)
                start = index + 1
            else:
                batch_bytes += key_bytes
        if start < len(keys):
            results.extend(transfer_batch(start, len(keys)))
        return results
