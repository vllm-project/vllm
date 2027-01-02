# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Implementation of Shared Memory Cache (see docs/configuration/optimization.md)."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from multiprocessing.synchronize import Lock as LockType
from typing import TYPE_CHECKING, TypeAlias

from typing_extensions import override

from vllm.config import VllmConfig
from vllm.distributed.device_communicators.shm_object_storage import (
    MsgpackSerde,
    SingleWriterShmObjectStorage,
    SingleWriterShmRingBuffer,
)
from vllm.logger import init_logger
from vllm.utils.cache import CacheInfo
from vllm.utils.mem_constants import GiB_bytes, MiB_bytes

from ..inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
)
from .base import (
    BaseMultiModalProcessorCache,
    BaseMultiModalReceiverCache,
    MultiModalProcessorCacheInItem,
    MultiModalProcessorCacheOutItem,
)

if TYPE_CHECKING:
    from ..processing.processor import ResolvedPromptUpdate

logger = init_logger(__name__)

ShmHandle: TypeAlias = tuple[int, int, list[int]]
TrackedShmHandle: TypeAlias = tuple[str, int, int, tuple[int, ...]]


def _get_shm_handle(mm_item: MultiModalKwargsItem) -> ShmHandle | None:
    if "address" not in mm_item:
        return None
    if "monotonic_id" not in mm_item or "signature" not in mm_item:
        raise ValueError("Missing SHM handle signature for cache key.")

    address = mm_item["address"].data
    monotonic_id = mm_item["monotonic_id"].data
    signature = mm_item["signature"].data
    if (
        type(address) is not int
        or not 0 <= address < 2**64
        or type(monotonic_id) is not int
        or not 0 <= monotonic_id < 2**32
        or not isinstance(signature, list)
        or any(type(byte) is not int or not 0 <= byte <= 255 for byte in signature)
    ):
        raise ValueError("Invalid SHM handle signature for cache key.")

    return address, monotonic_id, signature


class ShmObjectStoreSenderCache(BaseMultiModalProcessorCache):
    """The cache which is used on P0 when SHM caching is enabled.

    How to update each item:

    - If the item is already in the cache, clear the input to avoid
      unnecessary IPC.

    - If the item is not in the cache, store the data in shared memory.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__()

        self.world_size = vllm_config.parallel_config.world_size
        mm_config = vllm_config.model_config.get_multimodal_config()

        ring_buffer = SingleWriterShmRingBuffer(
            data_buffer_size=int(mm_config.mm_processor_cache_gb * GiB_bytes),
            name=mm_config.mm_shm_cache_buffer_name,
            create=True,  # sender is the writer
        )
        self._shm_cache = SingleWriterShmObjectStorage(
            max_object_size=mm_config.mm_shm_cache_max_object_size_mb * MiB_bytes,
            n_readers=self.world_size,
            ring_buffer=ring_buffer,
            serde_class=MsgpackSerde,
        )
        # cache prompt_updates for P0 only
        self._p0_cache: dict[str, Sequence[ResolvedPromptUpdate]] = {}
        self._lock = threading.RLock()

        self._hits = 0
        self._total = 0
        self._last_info = CacheInfo(hits=0, total=0)

    def _stat(self, *, delta: bool = False) -> CacheInfo:
        info = CacheInfo(hits=self._hits, total=self._total)

        if delta:
            info_delta = info - self._last_info
            self._last_info = info
            info = info_delta

        return info

    @override
    def is_cached_item(self, mm_hash: str) -> bool:
        with self._lock:
            return self._shm_cache.is_cached(mm_hash)

    @override
    def pin_cached_item(self, mm_hash: str) -> bool:
        with self._lock:
            if not self._shm_cache.is_cached(mm_hash):
                return False
            self._shm_cache.touch(mm_hash)
            return True

    @override
    def get_cached_prompt_updates(
        self, mm_hash: str
    ) -> Sequence["ResolvedPromptUpdate"]:
        with self._lock:
            if not self._shm_cache.is_cached(mm_hash):
                return ()
            return self._p0_cache.get(mm_hash, ())

    @override
    def get_and_update_item(
        self,
        mm_item: MultiModalProcessorCacheInItem,
        mm_hash: str,
    ) -> MultiModalProcessorCacheOutItem:
        with self._lock:
            if self._shm_cache.is_cached(mm_hash):
                self._hits += 1
                self._total += 1

                address, monotonic_id = self._shm_cache.get_cached(mm_hash)
                signature = self._shm_cache.get_signature(mm_hash)
                prompt_updates = self._p0_cache[mm_hash]
                return (
                    self.address_as_item(address, monotonic_id, signature),
                    prompt_updates,
                )

            assert mm_item is not None, f"Expected a cached item for {mm_hash=}"
            item, prompt_updates = mm_item

            self._total += 1

            try:
                address, monotonic_id = self._shm_cache.put(mm_hash, item)
                signature = self._shm_cache.get_signature(mm_hash)
                # Try to remove dangling items if p0 cache is too large.
                if len(self._p0_cache) >= 2 * len(self._shm_cache.key_index):
                    self.remove_dangling_items()

                self._p0_cache[mm_hash] = prompt_updates
                return (
                    self.address_as_item(address, monotonic_id, signature),
                    prompt_updates,
                )
            except ValueError as e:
                # `put` raises ValueError either for an oversize item or for a
                # duplicate key (concurrent insert); the latter is benign so we
                # only warn on the oversize case. Subsequent UUID-only requests
                # for an oversize item will fail with a cache miss.
                if "already exists" not in str(e):
                    logger.warning_once(
                        "mm_input %s too large to cache; "
                        "raise --mm-shm-cache-max-object-size-mb. (%s)",
                        mm_hash,
                        str(e),
                    )
                return mm_item
            except MemoryError as e:
                # Cache full and protected items prevent eviction.
                logger.debug(
                    "mm_input %s not cached; shm cache full, "
                    "consider raising --mm-processor-cache-gb. (%s)",
                    mm_hash,
                    str(e),
                )
                return mm_item

    @override
    def touch_sender_cache_item(self, mm_hash: str) -> None:
        """Touch the item in shared memory cache to prevent eviction."""
        with self._lock:
            self._shm_cache.touch(mm_hash)

    @override
    def release_sender_touches(self) -> None:
        with self._lock:
            self._shm_cache.release_touches()

    @override
    def validate_input_item(
        self,
        mm_item: MultiModalKwargsItem,
        mm_hash: str,
    ) -> None:
        if (handle := _get_shm_handle(mm_item)) is not None:
            address, monotonic_id, signature = handle
            with self._lock:
                self._shm_cache.verify_signature(
                    mm_hash,
                    address,
                    monotonic_id,
                    signature,
                )

    @override
    def clear_cache(self) -> None:
        with self._lock:
            self._shm_cache.clear()
            self._p0_cache.clear()

            self._hits = 0
            self._total = 0
            self._last_info = CacheInfo(hits=0, total=0)

    @override
    def make_stats(self, *, delta: bool = False) -> CacheInfo:
        with self._lock:
            return self._stat(delta=delta)

    @override
    def close(self) -> None:
        with self._lock:
            self._shm_cache.close()

    def remove_dangling_items(self) -> None:
        """Remove items that are no longer in the shared memory cache."""
        with self._lock:
            cached_hashes = self._shm_cache.key_index.keys()
            dangling_hashes = set(self._p0_cache.keys()) - cached_hashes
            for mm_hash in dangling_hashes:
                del self._p0_cache[mm_hash]

    def address_as_item(
        self,
        address: int,
        monotonic_id: int,
        signature: list[int],
    ) -> MultiModalKwargsItem:
        addr_elem = MultiModalFieldElem(
            data=address,
            field=MultiModalBatchedField(),
        )
        id_elem = MultiModalFieldElem(
            data=monotonic_id,
            field=MultiModalBatchedField(),
        )

        signature_elem = MultiModalFieldElem(
            data=signature,
            field=MultiModalBatchedField(),
        )

        return MultiModalKwargsItem(
            {
                "address": addr_elem,
                "monotonic_id": id_elem,
                "signature": signature_elem,
            }
        )


class ShmObjectStoreReceiverCache(BaseMultiModalReceiverCache):
    """The cache which is used on P1 Worker Process when SHM caching is enabled.

    How to update each item:

    - If the item has an address, replace the input with the cached item.
    - If not, return the input.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        shared_worker_lock: LockType,
    ) -> None:
        super().__init__()

        self.world_size = vllm_config.parallel_config.world_size
        mm_config = vllm_config.model_config.get_multimodal_config()

        ring_buffer = SingleWriterShmRingBuffer(
            data_buffer_size=int(mm_config.mm_processor_cache_gb * GiB_bytes),
            name=mm_config.mm_shm_cache_buffer_name,
            create=False,  # Server is a reader
        )
        self._shm_cache = SingleWriterShmObjectStorage(
            max_object_size=mm_config.mm_shm_cache_max_object_size_mb * MiB_bytes,
            n_readers=self.world_size,
            ring_buffer=ring_buffer,
            serde_class=MsgpackSerde,
            reader_lock=shared_worker_lock,
        )
        self._request_feature_handles: dict[str, dict[int, TrackedShmHandle]] = {}
        self._request_items: dict[
            str, dict[TrackedShmHandle, MultiModalKwargsItem]
        ] = {}

    @staticmethod
    def _get_feature_handle(
        feature: "MultiModalFeatureSpec",
    ) -> TrackedShmHandle | None:
        if feature.data is None or (handle := _get_shm_handle(feature.data)) is None:
            return None
        address, monotonic_id, signature = handle
        cache_key = feature.mm_hash or feature.identifier
        return cache_key, address, monotonic_id, tuple(signature)

    @override
    def get_and_update_features(
        self, mm_features: list["MultiModalFeatureSpec"]
    ) -> list["MultiModalFeatureSpec"]:
        # strip_covered_mm_data preserves address items, so None here represents
        # a stripped uncached payload and has no SHM reference to acknowledge.
        features_with_data = [
            feature for feature in mm_features if feature.data is not None
        ]
        super().get_and_update_features(features_with_data)
        for input_id, feature in enumerate(mm_features):
            source_id = feature.shm_encoder_input_source
            if source_id is None:
                continue
            source = mm_features[source_id]
            assert source.data is not None
            mm_features[input_id] = replace(
                feature, data=source.data, is_metadata_only=False
            )
        return mm_features

    def get_and_update_features_for_request(
        self,
        request_id: str,
        mm_features: list["MultiModalFeatureSpec"],
    ) -> list["MultiModalFeatureSpec"]:
        """Resolve new SHM references and reuse request-owned values."""
        feature_handles = self._request_feature_handles.get(request_id)
        resolved = self._request_items.get(request_id)

        for feature_index, feature in enumerate(mm_features):
            handle = self._get_feature_handle(feature)
            if handle is None:
                continue

            if feature_handles is None:
                feature_handles = self._request_feature_handles.setdefault(
                    request_id, {}
                )
                resolved = self._request_items.setdefault(request_id, {})
            assert resolved is not None

            # MP retains old descriptors while uni may replace them in place;
            # the feature index identifies the same issued reference in both.
            if feature_handles.get(feature_index) == handle:
                feature.data = resolved[handle]
                continue

            key, address, monotonic_id, signature = handle
            if handle in resolved:
                self._shm_cache.acknowledge(
                    key,
                    address,
                    monotonic_id,
                    list(signature),
                )
                feature.data = resolved[handle]
            else:
                feature.data = self._shm_cache.get(
                    address,
                    monotonic_id,
                    list(signature),
                    key,
                )
                resolved[handle] = feature.data
            feature_handles[feature_index] = handle

        return mm_features

    def finish_requests(self, request_ids: Iterable[str]) -> None:
        """Release resolved SHM values owned by finished requests."""
        for request_id in request_ids:
            self._request_feature_handles.pop(request_id, None)
            self._request_items.pop(request_id, None)

    @override
    def get_and_update_item(
        self,
        mm_item: MultiModalKwargsItem | None,
        mm_hash: str,
    ) -> MultiModalKwargsItem:
        assert mm_item is not None, f"Expected an address item for {mm_hash=}"
        if (handle := _get_shm_handle(mm_item)) is not None:
            address, monotonic_id, signature = handle
            return self._shm_cache.get(address, monotonic_id, signature, mm_hash)

        return mm_item

    @override
    def touch_receiver_cache_item(
        self,
        mm_hash: str,
        mm_item: MultiModalKwargsItem | None = None,
    ) -> None:
        """Validate the item's handle in shared memory cache."""
        assert mm_item is not None
        if (handle := _get_shm_handle(mm_item)) is not None:
            address, monotonic_id, signature = handle
            self._shm_cache.touch(
                mm_hash,
                address=address,
                monotonic_id=monotonic_id,
                signature=signature,
            )

    @override
    def clear_cache(self) -> None:
        self._request_feature_handles.clear()
        self._request_items.clear()
        self._shm_cache.clear()
