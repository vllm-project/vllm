# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HF3FS Metadata Server with key-based organization."""

import argparse
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import meteorjson
import requests
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RankFileMetadata:
    """Manages file page allocation for a single rank."""

    rank_id: int
    num_pages: int
    free_pages: list[int]

    def allocate_pages(self, num_pages: int) -> list[int]:
        """Allocate specified number of free pages."""
        if len(self.free_pages) < num_pages:
            return []

        allocated = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]
        return allocated

    def release_pages(self, page_indices: list[int]) -> None:
        """Release pages back to free pool."""
        for page_idx in page_indices:
            if page_idx not in self.free_pages:
                self.free_pages.append(page_idx)

    def get_free_page_count(self) -> int:
        """Get current number of free pages."""
        return len(self.free_pages)


@dataclass(slots=True)
class KeyMetadata:
    """Manages metadata for a single key across multiple ranks."""

    key: str
    rank_to_page: dict[int, int]  # rank -> allocated page index
    tp_world_size: int
    # Number of readers currently holding this key (a lease). A key is only
    # evictable while `lease_count == 0`; `lease_expiry` is the monotonic
    # deadline after which the leases are considered abandoned (client crash).
    lease_count: int = 0
    lease_expiry: float = 0.0

    def add_rank_page(self, rank: int, page_index: int) -> None:
        """Add page allocation for a specific rank."""
        self.rank_to_page[rank] = page_index

    def get_all_pages(self) -> list[tuple[int, int]]:
        """Get all (rank, page) pairs for this key."""
        return [(rank, page) for rank, page in self.rank_to_page.items()]

    def get_rank_page(self, rank: int) -> int | None:
        """Get page index for a specific rank."""
        return self.rank_to_page.get(rank)

    def is_complete(self) -> bool:
        """Check if all ranks in the TP world have allocated pages."""
        return len(self.rank_to_page) == self.tp_world_size


class GlobalMetadataState:
    """Manages global metadata state across all ranks and keys."""

    def __init__(self, lease_ttl_s: float = 120.0):
        self.global_lock = threading.RLock()
        self.rank_metadata: dict[int, RankFileMetadata] = {}
        self.key_metadata: dict[str, KeyMetadata] = {}
        # Completion order for eviction: oldest (least recently used) first.
        # Only complete keys are tracked; a partial key cannot be evicted.
        self._lru: OrderedDict[str, None] = OrderedDict()
        self.lease_ttl_s = lease_ttl_s
        self.evicted_keys = 0

    def clear(self) -> None:
        """Clear all metadata state."""
        with self.global_lock:
            self.rank_metadata.clear()
            self.key_metadata.clear()
            self._lru.clear()
            self.evicted_keys = 0
            logger.info("Cleared all metadata state")

    def initialize_rank(self, rank: int, num_pages: int) -> None:
        """Initialize a new rank with specified number of pages."""
        with self.global_lock:
            if rank not in self.rank_metadata:
                self.rank_metadata[rank] = RankFileMetadata(
                    rank, num_pages, list(range(num_pages))
                )
                logger.info("Initialized rank %s with %s pages", rank, num_pages)

    def allocate_pages_for_keys(
        self, rank: int, keys: list[tuple[str, str]]
    ) -> dict[str, int]:
        """Allocate one page for each key on the specified rank.

        Args:
            rank: Rank ID to allocate pages on
            keys: List of keys to allocate pages for

        Returns:
            Dictionary mapping key -> allocated page index

        """
        with self.global_lock:
            if rank not in self.rank_metadata:
                raise ValueError(f"Rank {rank} not initialized")

            cached_pages = {
                key: self.key_metadata[key].rank_to_page[rank]
                for key, _ in keys
                if key in self.key_metadata
                and self.key_metadata[key].is_complete()
                and rank in self.key_metadata[key].rank_to_page
            }
            new_keys = list(
                dict.fromkeys(key for key, _ in keys if key not in cached_pages)
            )
            num_pages_needed = len(new_keys)
            free_pages = self.rank_metadata[rank].get_free_page_count()
            if num_pages_needed > free_pages:
                # Reclaim least-recently-used keys, but never the keys this
                # same request is serving from cache (they are about to be
                # read by the caller).
                self.evict_lru(num_pages_needed - free_pages, exclude=cached_pages)
            allocated_pages = self.rank_metadata[rank].allocate_pages(num_pages_needed)

            if len(allocated_pages) < num_pages_needed:
                logger.warning(
                    "Rank %s only allocated %s pages for %s new keys",
                    rank,
                    len(allocated_pages),
                    num_pages_needed,
                )

            new_pages = dict(zip(new_keys, allocated_pages))
            return {
                key: cached_pages.get(key, new_pages.get(key, -1)) for key, _ in keys
            }

    def confirm_write_for_keys(
        self,
        rank: int,
        key_confirmations: list[tuple[str, int]],
        pages_to_release: list[int] | None = None,
    ) -> None:
        """Confirm write operations for keys and update metadata.

        Args:
            rank: Rank ID that confirmed the writes
            key_confirmations: List of (key, page_index) tuples
            pages_to_release: List of page indices to release back to free pool

        """
        with self.global_lock:
            # Confirm successful writes
            for key, page_index in key_confirmations:
                if key not in self.key_metadata:
                    # Need to determine tp_world_size from rank_metadata
                    tp_world_size = len(self.rank_metadata)
                    self.key_metadata[key] = KeyMetadata(key, {}, tp_world_size)

                # Add confirmed page to key metadata
                self.key_metadata[key].add_rank_page(rank, page_index)

                # Only a complete key can be evicted; track it for LRU order.
                if self.key_metadata[key].is_complete():
                    self._touch(key)

            # Release specified pages back to free pool
            if pages_to_release:
                self.rank_metadata[rank].release_pages(pages_to_release)
                logger.debug(
                    "Released %s pages on rank %s: %s",
                    len(pages_to_release),
                    rank,
                    pages_to_release,
                )

    def _touch(self, key: str) -> None:
        """Move a complete key to the most-recently-used end of the LRU."""
        meta = self.key_metadata.get(key)
        if meta is None or not meta.is_complete():
            return
        self._lru[key] = None
        self._lru.move_to_end(key)

    def acquire_keys(
        self, rank: int, keys: list[str], ttl_s: float | None = None
    ) -> dict[str, int | None]:
        """Return page locations for keys and lease them against eviction.

        The caller must call :meth:`release_keys` once the pages have been
        read. Leases expire after ``ttl_s`` so a crashed reader cannot pin
        pages forever. Leases from several readers on the same key are counted,
        and the key stays pinned until the latest deadline among its live
        leases: one reader releasing does not un-pin a key that another reader
        still holds.
        """
        with self.global_lock:
            if rank not in self.rank_metadata:
                raise ValueError(f"Rank {rank} not initialized")

            ttl = self.lease_ttl_s if ttl_s is None else ttl_s
            deadline = time.monotonic() + ttl
            results: dict[str, int | None] = {}
            for key in dict.fromkeys(keys):
                meta = self.key_metadata.get(key)
                if (
                    meta is None
                    or not meta.is_complete()
                    or rank not in meta.rank_to_page
                ):
                    results[key] = None
                    continue
                meta.lease_count += 1
                meta.lease_expiry = max(meta.lease_expiry, deadline)
                self._touch(key)
                results[key] = meta.rank_to_page[rank]
            return results

    def release_keys(self, rank: int, keys: list[str]) -> None:
        """Drop one lease per key taken by :meth:`acquire_keys`."""
        with self.global_lock:
            for key in dict.fromkeys(keys):
                meta = self.key_metadata.get(key)
                if meta is None:
                    continue
                meta.lease_count = max(0, meta.lease_count - 1)
                if meta.lease_count == 0:
                    meta.lease_expiry = 0.0

    def evict_lru(self, num_pages: int, exclude: dict[str, int] | None = None) -> int:
        """Evict least-recently-used complete, unleased keys.

        Args:
            num_pages: Stop once this many keys have been evicted.
            exclude: Keys that must not be evicted (e.g. the hits of the
                allocation call that triggered the eviction).

        Returns:
            Number of keys evicted.

        """
        with self.global_lock:
            now = time.monotonic()
            excluded = set(exclude or ())
            evicted = 0
            for key in list(self._lru.keys()):
                if evicted >= num_pages:
                    break
                meta = self.key_metadata.get(key)
                if meta is None:
                    self._lru.pop(key, None)
                    continue
                if meta.lease_count:
                    if meta.lease_expiry > now:
                        # A live reader may still touch these pages.
                        continue
                    # The reader is gone; reclaim the abandoned lease.
                    meta.lease_count = 0
                    meta.lease_expiry = 0.0
                if key in excluded or not meta.is_complete():
                    continue
                for key_rank, page in meta.get_all_pages():
                    self.rank_metadata[key_rank].release_pages([page])
                del self.key_metadata[key]
                self._lru.pop(key, None)
                self.evicted_keys += 1
                evicted += 1
                logger.info(
                    "Evicted key %s, returned %s pages", key, meta.tp_world_size
                )
            return evicted

    def batch_key_exists(self, keys: list[str]) -> list[bool]:
        """Check if keys exist in metadata and all ranks have confirmed writes.

        Args:
            keys: List of keys to check

        Returns:
            List of boolean values indicating key existence and completion

        """
        with self.global_lock:
            results = []
            for key in keys:
                if key not in self.key_metadata:
                    results.append(False)
                else:
                    # Check if all ranks in the TP world have confirmed writes
                    key_meta = self.key_metadata[key]
                    results.append(key_meta.is_complete())
            return results

    def get_key_locations(self, rank: int, keys: list[str]) -> list[int | None]:
        """Get page indices for keys on a specific rank.

        Args:
            rank: Rank ID to query
            keys: List of keys to look up

        Returns:
            List of page indices in the same order as input keys (None if key not found)

        """
        with self.global_lock:
            if rank not in self.rank_metadata:
                raise ValueError(f"Rank {rank} not initialized")

            results = []
            for key in keys:
                if key in self.key_metadata:
                    key_meta = self.key_metadata[key]
                    if key_meta.is_complete():
                        page_index = key_meta.get_rank_page(rank)
                    else:
                        page_index = None

                    results.append(page_index)
                else:
                    results.append(None)

            return results


class _MetadataJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return meteorjson.dumps(
            content, option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY
        )


class Hf3fsMetadataServer:
    """HF3FS Metadata Server with improved key-based organization."""

    def __init__(
        self,
        persistence_path: str | None = None,
        save_interval: int = 60,
        lease_ttl_s: float = 120.0,
    ):
        self.state = GlobalMetadataState(lease_ttl_s=lease_ttl_s)
        self.app = FastAPI(default_response_class=_MetadataJSONResponse)
        self._setup_routes()

    async def _read_json(self, request: Request) -> dict:
        """Parse the request body as JSON."""
        body = await request.body()
        return meteorjson.loads(body)

    def _setup_routes(self):
        """Setup FastAPI routes for new API design."""
        self.app.post("/rank/{rank}/initialize")(self.initialize_rank)
        self.app.post("/keys/batch_allocate")(self.batch_allocate_pages_for_keys)
        self.app.post("/keys/confirm_write")(self.confirm_write_for_keys)
        self.app.post("/keys/batch_exists")(self.batch_key_exists)
        self.app.post("/keys/get_locations")(self.get_key_locations)
        self.app.post("/keys/acquire")(self.acquire_keys)
        self.app.post("/keys/release")(self.release_keys)
        self.app.post("/clear")(self.clear)

    async def initialize_rank(self, rank: int, request: Request):
        """Initialize a rank with specified number of pages."""
        data = await self._read_json(request)
        role = data.get("role", "worker")
        num_pages = data.get("num_pages", 0)

        if role == "scheduler":
            return _MetadataJSONResponse(
                {"message": "Scheduler role does not require initialization"}
            )

        if role == "worker" and num_pages > 0:
            self.state.initialize_rank(rank, num_pages)
            return _MetadataJSONResponse(
                {"message": f"Rank {rank} initialized with {num_pages} pages"}
            )
        else:
            raise HTTPException(
                status_code=400, detail="Invalid initialization parameters"
            )

    async def batch_allocate_pages_for_keys(self, request: Request):
        """Allocate one page for each key on a specific rank."""
        data = await self._read_json(request)
        rank = data.get("rank")
        keys = data.get("keys", [])

        # Validate input format
        if rank is None or not isinstance(keys, list):
            raise HTTPException(
                status_code=400, detail="Invalid request format: need 'rank' and 'keys'"
            )

        try:
            # Perform allocation
            results = self.state.allocate_pages_for_keys(rank, keys)

            # Convert results to response format
            response = {"rank": rank, "results": list(results.items())}
            return _MetadataJSONResponse(response)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Allocation failed: {str(e)}"
            ) from e

    async def confirm_write_for_keys(self, request: Request):
        """Confirm write operations for keys."""
        data = await self._read_json(request)
        rank = data.get("rank")
        confirmations = data.get("confirmations", [])
        pages_to_release = data.get("pages_to_release", [])

        # Validate input format
        if rank is None or not isinstance(confirmations, list):
            raise HTTPException(
                status_code=400,
                detail="Invalid request format: need 'rank' and 'confirmations'",
            )

        try:
            self.state.confirm_write_for_keys(rank, confirmations, pages_to_release)

            return Response(status_code=204)

        except Exception as e:
            logger.error("Confirm write for keys failed: %s", e)
            raise HTTPException(
                status_code=500, detail=f"Confirmation failed: {str(e)}"
            ) from e

    async def batch_key_exists(self, request: Request):
        """Check if multiple keys exist in metadata."""
        data = await self._read_json(request)
        keys = data.get("keys", [])

        if not isinstance(keys, list):
            raise HTTPException(status_code=400, detail="Invalid keys format")

        try:
            exists_results = self.state.batch_key_exists(keys)
            return _MetadataJSONResponse({"exists": exists_results})
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Key existence check failed: {str(e)}"
            ) from e

    async def get_key_locations(self, request: Request):
        """Get page indices for keys on a specific rank."""
        data = await self._read_json(request)
        rank = data.get("rank")
        keys = data.get("keys", [])

        # Validate input format
        if rank is None or not isinstance(keys, list):
            raise HTTPException(
                status_code=400, detail="Invalid request format: need 'rank' and 'keys'"
            )

        try:
            # Get key locations
            locations = self.state.get_key_locations(rank, keys)
            return _MetadataJSONResponse({"locations": locations})
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to get key locations: {str(e)}"
            ) from e

    async def acquire_keys(self, request: Request):
        """Return locations and lease the keys against eviction."""
        data = await self._read_json(request)
        rank = data.get("rank")
        keys = data.get("keys", [])
        ttl_s = data.get("ttl")

        if rank is None or not isinstance(keys, list):
            raise HTTPException(
                status_code=400, detail="Invalid request format: need 'rank' and 'keys'"
            )

        try:
            locations = self.state.acquire_keys(rank, keys, ttl_s)
            return _MetadataJSONResponse({"locations": locations})
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to acquire keys: {str(e)}"
            ) from e

    async def release_keys(self, request: Request):
        """Drop leases taken by /keys/acquire."""
        data = await self._read_json(request)
        rank = data.get("rank")
        keys = data.get("keys", [])

        if rank is None or not isinstance(keys, list):
            raise HTTPException(
                status_code=400, detail="Invalid request format: need 'rank' and 'keys'"
            )

        try:
            self.state.release_keys(rank, keys)
            return Response(status_code=204)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to release keys: {str(e)}"
            ) from e

    async def clear(self, request: Request):
        """Clear the metadata server."""
        self.state.clear()
        return Response(status_code=204)

    def run(self, host: str = "0.0.0.0", port: int = 18000):
        """Run the metadata server."""
        import uvicorn

        logger.info("Starting improved metadata server on http://%s:%s", host, port)
        uvicorn.run(self.app, host=host, port=port)


# --- Client implementation ---
class Hf3fsMetadataInterface(ABC):
    """Interface for HF3FS metadata operations."""

    @abstractmethod
    def initialize(self, rank: int, num_pages: int = 0, role: str = "worker") -> None:
        """Initialize the metadata service with specified number of pages."""
        pass

    @abstractmethod
    def allocate_pages_for_keys(
        self, rank: int, keys: list[tuple[str, str]]
    ) -> list[tuple[str, int]]:
        """Allocate one page for each key on the specified rank."""
        pass

    @abstractmethod
    def confirm_write_for_keys(
        self,
        rank: int,
        key_confirmations: list[tuple[str, int]],
        pages_to_release: list[int] | None = None,
    ) -> None:
        """Confirm write operations for keys and optionally release pages."""
        pass

    @abstractmethod
    def batch_key_exists(self, keys: list[str]) -> list[bool]:
        """Check if keys exist and are complete across all ranks."""
        pass

    @abstractmethod
    def get_key_locations(self, rank: int, keys: list[str]) -> list[int]:
        """Get page indices for keys on a specific rank."""
        pass

    def acquire_keys(
        self, rank: int, keys: list[str], ttl_s: float | None = None
    ) -> dict[str, int | None]:
        """Return page locations for keys and protect them from eviction.

        Backends without eviction may simply return the locations, which is
        the default here; a backend that evicts must pin the keys until
        :meth:`release_keys` is called.
        """
        return dict(zip(keys, self.get_key_locations(rank, keys)))

    def release_keys(self, rank: int, keys: list[str]) -> None:
        """Drop leases taken by :meth:`acquire_keys` (no-op by default)."""
        return None


class Hf3fsGlobalMetadataClient(Hf3fsMetadataInterface):
    """Global HTTP metadata client for HF3FS."""

    def __init__(self, base_url: str = "http://localhost:18000", max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()

        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=0.3,
            status_forcelist=[500, 502, 503, 504],
            allowed_methods=["GET", "POST"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self._session.mount("http://", adapter)

    def _post(self, endpoint: str, json_data: dict) -> dict:
        """Make POST request to metadata server."""
        try:
            url = f"{self.base_url}/{endpoint}"
            headers = {"Content-Type": "application/json"}
            payload = meteorjson.dumps(json_data)
            response = self._session.post(url, data=payload, headers=headers)
            response.raise_for_status()

            if response.status_code == 204 or not response.content:
                return {}
            return meteorjson.loads(response.content)
        except requests.exceptions.RequestException as e:
            logger.error("Failed to POST to %s after retries: %s", endpoint, e)
            raise RuntimeError(f"Failed to connect to metadata server: {e}") from e

    def initialize(self, rank: int, num_pages: int = 0, role: str = "worker") -> None:
        """Initialize a rank with specified number of pages."""
        self._post(f"rank/{rank}/initialize", {"num_pages": num_pages, "role": role})

    def allocate_pages_for_keys(
        self, rank: int, keys: list[tuple[str, str]]
    ) -> list[tuple[str, int]]:
        """Allocate pages for keys on the specified rank."""
        response = self._post("keys/batch_allocate", {"rank": rank, "keys": keys})

        # Convert response to expected format
        return response.get("results", {})

    def confirm_write_for_keys(
        self,
        rank: int,
        key_confirmations: list[tuple[str, int]],
        pages_to_release: list[int] | None = None,
    ) -> None:
        """Confirm write operations for keys and optionally release pages."""
        payload = {
            "rank": rank,
            "confirmations": key_confirmations,
            "pages_to_release": pages_to_release or [],
        }

        self._post("keys/confirm_write", payload)

    def batch_key_exists(self, keys: list[str]) -> list[bool]:
        """Check if keys exist and are complete across all ranks."""
        response = self._post("keys/batch_exists", {"keys": keys})
        return response.get("exists", [])

    def get_key_locations(self, rank: int, keys: list[str]) -> list[int]:
        """Get page indices for keys on a specific rank."""
        response = self._post("keys/get_locations", {"rank": rank, "keys": keys})
        return response.get("locations", [])

    def acquire_keys(
        self, rank: int, keys: list[str], ttl_s: float | None = None
    ) -> dict[str, int | None]:
        """Return page locations for keys and lease them against eviction."""
        try:
            response = self._post(
                "keys/acquire", {"rank": rank, "keys": list(keys), "ttl": ttl_s}
            )
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code in (404, 405):
                # An older metadata server has no leases, but it never evicts
                # either, so a plain lookup is still safe against this client.
                locations = self.get_key_locations(rank, list(keys))
                return dict(zip(list(keys), locations))
            raise
        return dict(response.get("locations", {}))

    def release_keys(self, rank: int, keys: list[str]) -> None:
        """Drop leases taken by :meth:`acquire_keys`."""
        try:
            self._post("keys/release", {"rank": rank, "keys": list(keys)})
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code in (404, 405):
                return
            raise


def run_metadata_server(
    host: str = "0.0.0.0",
    port: int = 18000,
    lease_ttl_s: float = 120.0,
):
    """Run the improved HF3FS metadata server."""
    server = Hf3fsMetadataServer(lease_ttl_s=lease_ttl_s)
    server.run(host=host, port=port)


# --- Main Execution ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Improved HF3FS Metadata Server")
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Host to bind the server to."
    )
    parser.add_argument(
        "--port", type=int, default=18000, help="Port to run the server on."
    )
    parser.add_argument(
        "--lease-ttl-s",
        type=float,
        default=120.0,
        help=(
            "Seconds before a reader lease counts as abandoned. Must exceed the "
            "slowest block load, or a crashed reader would pin pages forever."
        ),
    )
    args = parser.parse_args()

    run_metadata_server(args.host, args.port, args.lease_ttl_s)
