#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenAI-compatible proxy for E+PD and E+P+D disaggregation.

Use static server URLs, or --dynamic-registration for launcher-managed HTTP
registration of E, P/PD and D instances. Both modes route OpenAI-compatible
`/v1/chat/completions` requests through encoder and inference clusters and
share encoder fan-out, metadata-only rewriting, prefill, and retry/streaming
forwarding.

For MM input we:
    1. Extract *every* image/audio/video item.
    2. Send concurrent encoder requests with all text removed,
       grouping images assigned to the same encoder.
    3. Wait for all of them to succeed.
    4. Forward the *original* request to a decode server.
"""

from __future__ import annotations

import argparse
import asyncio
import enum
import hashlib
import itertools
import json
import logging
import os
import random
import secrets
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable
from contextlib import AsyncExitStack, aclosing, asynccontextmanager, closing, suppress
from dataclasses import dataclass, field
from typing import Any, TypeVar

import aiohttp
import msgspec
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import AnyHttpUrl, BaseModel, Field, model_validator
from starlette.types import Receive, Scope, Send

###############################################################################
# FastAPI app & global state
###############################################################################

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("proxy")

DEFAULT_PROBE_INTERVAL = 5.0
DEFAULT_PROBE_TIMEOUT = 2.0
DEFAULT_FAIL_THRESHOLD = 3
# Stop probing an instance that has been down this long. 0 probes forever,
# which is what a cluster that restarts instances in place wants.
DEFAULT_EVICTED_TTL = 900.0
DEFAULT_LAYOUT_CACHE_SIZE = 4096


class InstanceRole(enum.StrEnum):
    ENCODE = "encode"
    PREFILL = "prefill"
    DECODE = "decode"
    PREFILL_DECODE = "prefill_decode"


@dataclass
class InstanceRecord:
    """One registered instance.

    Attributes:
        role: Which stage this instance serves.
        url: Base OpenAI-compatible URL, e.g. `http://host:8000`.
        ec_zmq_addrs: Mooncake TP-rank-0 control addresses, one per DP replica,
            supplied by the launcher from the consumer's fixed port config.
        dp_size: Data-parallel replicas behind `url`, so the proxy can pick
            a replica and name the same one to both halves of a request.

    """

    role: InstanceRole
    url: str
    ec_zmq_addrs: list[str] = field(default_factory=list)
    dp_size: int = 1


class InstanceRegistry:
    def __init__(
        self,
        probe_interval: float = DEFAULT_PROBE_INTERVAL,
        probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
        fail_threshold: int = DEFAULT_FAIL_THRESHOLD,
        evicted_ttl: float = DEFAULT_EVICTED_TTL,
    ):
        self._probe_interval = probe_interval
        self._probe_timeout = probe_timeout
        self._fail_threshold = fail_threshold
        self._evicted_ttl = evicted_ttl

        self._live: dict[str, InstanceRecord] = {}
        self._evicted: dict[str, InstanceRecord] = {}
        self._evicted_since: dict[str, float] = {}
        self._fail_counts: dict[str, int] = {}
        # One cursor per role, only ever incremented. Rebuilding it whenever
        # the roster changes -- what an `itertools.cycle` over a mutable list
        # forces -- restarts every fan-out at the first instance and hot-spots
        # it after each registration.
        self._cursors: dict[InstanceRole, int] = {role: 0 for role in InstanceRole}
        self._replica_cursors: dict[str, int] = {}
        self._probe_task: asyncio.Task | None = None

    def register(self, record: InstanceRecord) -> bool:
        """Add or refresh an instance without overriding its health status."""
        roles = {
            other.role
            for other in itertools.chain(self._live.values(), self._evicted.values())
        }
        split_roles = {InstanceRole.PREFILL, InstanceRole.DECODE}
        if (record.role is InstanceRole.PREFILL_DECODE and roles & split_roles) or (
            record.role in split_roles and InstanceRole.PREFILL_DECODE in roles
        ):
            raise ValueError("Cannot mix prefill_decode with standalone prefill/decode")
        key = record.url
        previous = self._live.get(key) or self._evicted.get(key)
        if previous is not None:
            if previous == record:
                return False
            if previous.role is not record.role:
                raise ValueError("Unregister the instance before changing its role")
            target = self._live if key in self._live else self._evicted
            target[key] = record
            return False
        self._live[key] = record
        logger.info("Registered instance %s: %s", record.role.value, record.url)
        return True

    def is_registered(self, url: str) -> bool:
        """Temporarily evicted instances are still registered."""
        return url in self._live or url in self._evicted

    def unregister(self, url: str) -> bool:
        """Drop an instance for good, so a probe cannot bring it back."""
        key = url
        if not self.is_registered(key):
            return False
        self._live.pop(key, None)
        self._evicted.pop(key, None)
        self._evicted_since.pop(key, None)
        self._fail_counts.pop(key, None)
        self._replica_cursors.pop(key, None)
        logger.info("Unregistered instance: %s", url)
        return True

    def instances(self, role: InstanceRole) -> list[InstanceRecord]:
        return [record for record in self._live.values() if record.role is role]

    def urls(self, role: InstanceRole) -> list[str]:
        return [record.url for record in self.instances(role)]

    def pick(self, role: InstanceRole) -> InstanceRecord | None:
        """Take the next instance of `role` in round-robin order."""
        picked = self.pick_many(role, 1)
        return picked[0] if picked else None

    def pick_many(self, role: InstanceRole, count: int) -> list[InstanceRecord]:
        """Take `count` instances, continuing the rotation across calls.

        A multimodal request fans out one encoder request per item, so the
        assignment has to be contiguous with the previous request's rather
        than restart at the first instance every time.
        """
        alive = self.instances(role)
        if not alive or count <= 0:
            return []
        start = self._cursors[role]
        self._cursors[role] = start + count
        return [alive[(start + offset) % len(alive)] for offset in range(count)]

    def next_replica(self, record: InstanceRecord) -> int:
        """Take the next data-parallel replica of `record`, round-robin.

        The encoder pushes to one replica's receive channel, so the request
        has to run on that same replica; the caller names the rank to both
        halves.
        """
        if record.dp_size <= 1:
            return 0
        cursor = self._replica_cursors.get(record.url, 0)
        self._replica_cursors[record.url] = cursor + 1
        return cursor % record.dp_size

    def status(self) -> dict[str, Any]:
        return {
            role.value: {
                "live": [record.url for record in self.instances(role)],
                "evicted": [
                    record.url
                    for record in self._evicted.values()
                    if record.role is role
                ],
            }
            for role in InstanceRole
        }

    def start_probing(self) -> None:
        if self._probe_task is None and self._probe_interval > 0:
            self._probe_task = asyncio.create_task(self._probe_loop())

    async def stop_probing(self) -> None:
        if self._probe_task is None:
            return
        self._probe_task.cancel()
        with suppress(asyncio.CancelledError):
            await self._probe_task
        self._probe_task = None

    async def _probe_loop(self) -> None:
        timeout = aiohttp.ClientTimeout(total=self._probe_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            while True:
                await asyncio.sleep(self._probe_interval)
                try:
                    await self._probe_once(session)
                except Exception:
                    logger.exception("EPD registry probe round failed")

    async def _probe_once(self, session: aiohttp.ClientSession) -> None:
        targets = list(self._live.values()) + list(self._evicted.values())
        if not targets:
            return
        results = await asyncio.gather(
            *(self._probe(session, record.url) for record in targets),
            return_exceptions=True,
        )
        now = time.monotonic()
        for record, healthy in zip(targets, results):
            current = self._live.get(record.url) or self._evicted.get(record.url)
            if current is not record:
                continue
            if healthy is True:
                self._on_probe_success(record)
            else:
                self._on_probe_failure(record, now)
        self._drop_expired(now)

    async def _probe(self, session: aiohttp.ClientSession, url: str) -> bool:
        async with session.get(f"{url}/health") as resp:
            return resp.status == 200

    def _on_probe_success(self, record: InstanceRecord) -> None:
        key = record.url
        self._fail_counts.pop(key, None)
        if key in self._evicted:
            self._evicted.pop(key, None)
            self._evicted_since.pop(key, None)
            self._live[key] = record
            logger.info(
                "Instance %s (%s) is healthy again; routing resumed",
                record.url,
                record.role.value,
            )

    def _on_probe_failure(self, record: InstanceRecord, now: float) -> None:
        key = record.url
        if key not in self._live:
            # Either already evicted, or unregistered while this probe was in
            # flight. A round snapshots its targets and then awaits, so a
            # removal inside that window would otherwise be undone by a result
            # describing a registry that no longer exists.
            return
        failures = self._fail_counts.get(key, 0) + 1
        self._fail_counts[key] = failures
        if failures < self._fail_threshold:
            return
        self._live.pop(key, None)
        self._evicted[key] = record
        self._evicted_since[key] = now
        logger.warning(
            "Instance %s (%s) failed %d consecutive probes; stopped routing "
            "to it. It rejoins on its own once it responds again.",
            record.url,
            record.role.value,
            failures,
        )

    def _drop_expired(self, now: float) -> None:
        if self._evicted_ttl <= 0:
            return
        for key, since in list(self._evicted_since.items()):
            if now - since < self._evicted_ttl:
                continue
            record = self._evicted.pop(key, None)
            self._evicted_since.pop(key, None)
            self._fail_counts.pop(key, None)
            self._replica_cursors.pop(key, None)
            if record is not None:
                logger.warning("Instance %s stayed down; forgetting it", record.url)


class InstanceRegistration(BaseModel):
    role: InstanceRole
    url: AnyHttpUrl
    ec_zmq_addrs: list[str] = Field(default_factory=list)
    dp_size: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def validate_consumer_addresses(self):
        if self.ec_zmq_addrs and len(self.ec_zmq_addrs) != self.dp_size:
            raise ValueError("Provide one Mooncake control address per DP replica")
        return self


def require_admin_key(x_api_key: str = Header(default="")) -> None:
    expected = os.getenv("ADMIN_API_KEY", "")
    if not expected or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(403, "Invalid admin API key")


@dataclass
class EPDProxyConfig:
    probe_interval: float = 5.0
    probe_timeout: float = 2.0
    fail_threshold: int = 3
    evicted_ttl: float = 900.0
    # A configured marker opts that model and modality into independent expansion.
    media_fanout_token_ids: dict[str, int] = field(default_factory=dict)
    enable_per_video_kwargs_slicing: bool = False
    enable_demand_ec: bool = False
    layout_cache_size: int = DEFAULT_LAYOUT_CACHE_SIZE


@dataclass
class _Route:
    """The instances one request was assigned to.

    Attributes:
        consumer: The stage that receives the embedding, if any stage does.
        consumer_zmq: The receive address named to the encoders.
        dp_rank: Which replica of `consumer` was named, so the request can be
            pinned to it.

    """

    encoder_urls: list[str]
    prefill: InstanceRecord | None
    decode: InstanceRecord
    consumer: InstanceRecord | None = None
    consumer_zmq: str | None = None
    dp_rank: int | None = None


class EPDProxy:
    def __init__(self, registry: InstanceRegistry):
        self.registry = registry

    # ---------------------------------------------------------------- #
    # Routing                                                          #
    # ---------------------------------------------------------------- #
    def route(self, num_items: int) -> _Route:
        decode = self.registry.pick(InstanceRole.PREFILL_DECODE) or self.registry.pick(
            InstanceRole.DECODE
        )
        if decode is None:
            raise HTTPException(
                status_code=503, detail="No decode instance is registered"
            )
        prefill = (
            self.registry.pick(InstanceRole.PREFILL)
            if decode.role is InstanceRole.DECODE
            else None
        )
        if decode.role is InstanceRole.DECODE and prefill is None:
            raise HTTPException(
                status_code=503, detail="No prefill instance is registered"
            )
        encoders = self.registry.urls(InstanceRole.ENCODE)
        if num_items and not encoders:
            raise HTTPException(
                status_code=503, detail="No encode instance is registered"
            )
        route = _Route(encoder_urls=encoders, prefill=prefill, decode=decode)
        self._name_consumer(route)
        return route

    def _name_consumer(self, route: _Route) -> None:
        """Pin the EC consumer replica and, for push connectors, its endpoint."""
        candidate = route.prefill or route.decode
        route.consumer = candidate
        rank = self.registry.next_replica(candidate)
        route.dp_rank = rank if candidate.dp_size > 1 else None
        if candidate.ec_zmq_addrs:
            route.consumer_zmq = candidate.ec_zmq_addrs[rank]


class _LayoutCache(OrderedDict[tuple[str, ...], dict[str, Any]]):
    def __init__(self, max_size: int = DEFAULT_LAYOUT_CACHE_SIZE) -> None:
        super().__init__()
        self.max_size = max_size

    def touch(self, key: tuple[str, ...]) -> dict[str, Any] | None:
        if (entry := self.get(key)) is not None:
            self.move_to_end(key)
        return entry

    def put(self, key: tuple[str, ...], entry: dict[str, Any]) -> None:
        if self.max_size <= 0:
            return
        self[key] = entry
        self.move_to_end(key)
        while len(self) > self.max_size:
            self.popitem(last=False)


app = FastAPI()
app.state.enable_per_video_kwargs_slicing = False
app.state.enable_demand_ec = False
app.state.layout_cache = _LayoutCache()
encode_session: aiohttp.ClientSession | None = None
prefill_session: aiohttp.ClientSession | None = None
decode_session: aiohttp.ClientSession | None = None

# Cursor for round-robin encoder assignment, shared across requests so the
# fan-out doesn't restart from e_urls[0] every time.
encoder_rr_idx = 0
encoder_rr_lock = asyncio.Lock()

###############################################################################
# Utils
###############################################################################


MEDIA_MODALITIES = {
    "image_url": "image",
    "audio_url": "audio",
    "input_audio": "audio",
    "video_url": "video",
}
MM_TYPES = MEDIA_MODALITIES.keys()
EPD_VIDEO_PARTITION_KEY = "_epd_video_partition"

# The embeds content type each MM item is rewritten to once the encoder has
# published its embedding out of band.
EMBEDS_TYPES = {
    "image_url": "image_embeds",
    "audio_url": "audio_embeds",
    "input_audio": "audio_embeds",
    "video_url": "video_embeds",
}

# Processor kwargs whose list value applies element-wise to a request's videos
# in order (Qwen3-VL `fps`/`num_frames`). A child
# request that carries a subset of the videos must carry the matching subset
# of the list, or the encoder samples every child with the first element and
# publishes under a hash the consumer never looks up.
PER_VIDEO_MM_KWARGS = ("fps", "num_frames")


def encoder_rr_assignment(
    e_urls: list[str], start: int, count: int
) -> tuple[list[str], int]:
    """Assign `count` items to encoder URLs starting from cursor `start`.

    Returns the per-item URL list and the cursor value the next call should
    start from, so the assignment is contiguous across calls instead of
    restarting at e_urls[0] every time.
    """
    urls = [e_urls[(start + i) % len(e_urls)] for i in range(count)]
    next_start = (start + count) % len(e_urls)
    return urls, next_start


async def _encoder_groups(
    items: list[dict], e_urls: list[str]
) -> list[tuple[str, list[int]]]:
    global encoder_rr_idx
    async with encoder_rr_lock:
        urls, encoder_rr_idx = encoder_rr_assignment(e_urls, encoder_rr_idx, len(items))
    groups: list[tuple[str, list[int]]] = []
    image_groups: dict[str, list[int]] = {}
    for idx, (item, url) in enumerate(zip(items, urls, strict=True)):
        indices = image_groups.get(url) if item["type"] == "image_url" else None
        if indices is None or (
            ENCODER_MAX_BATCH_SIZE and len(indices) >= ENCODER_MAX_BATCH_SIZE
        ):
            indices = []
            if item["type"] == "image_url":
                image_groups[url] = indices
            groups.append((url, indices))
        indices.append(idx)
    return groups


def validate_ec_consumer_routing(
    prefill_urls: list[str], consumer_addrs: list[str]
) -> None:
    """Reject the topology whose EC destination cannot be routed safely."""
    if prefill_urls and consumer_addrs:
        raise ValueError(
            "Mooncake EC consumer routing supports E+PD only; disable independent "
            "prefill or omit --ec-consumer-zmq-addrs."
        )


# Diagnostic switch: forward the original request to the decoder so the
# only difference from the rewrite path is the rewrite itself.
NO_REWRITE = False
# Maximum images per encoder subrequest; 0 leaves batches unlimited.
ENCODER_MAX_BATCH_SIZE = int(os.getenv("ENCODER_MAX_BATCH_SIZE", "0"))
if ENCODER_MAX_BATCH_SIZE < 0:
    raise ValueError("ENCODER_MAX_BATCH_SIZE must be non-negative")

# Decode-side retries for a retryable internal error (`finish_reason="error"`,
# e.g. an encoder embedding the connector could not deliver). Re-issuing runs
# the encode again, which produces a fresh transfer.
DECODE_RETRIES = 1


# Grid metadata reported by the encoder instance, keyed by item index.
# Empty when the encoder did not report any (then nothing is rewritten).
def content_uuid(item: dict) -> str:
    """Cache key for a multimodal item, derived from its content.

    Must be content-derived, not request-derived: the EC cache is keyed by this
    value, so a per-request key (a request id, say) would make every request a
    miss and throw away cross-request reuse of already-encoded media -- while
    the unmodified path, which hashes the content, would keep it. That asymmetry
    silently biases any comparison between the two.
    """
    url = (
        item.get("image_url") or item.get("audio_url") or item.get("video_url") or {}
    ).get("url") or ""
    payload = url or json.dumps(item, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _loads_audio_from_video(mm_kwargs: Any) -> bool:
    """Resolve the request setting with the same precedence as the renderer."""
    if not isinstance(mm_kwargs, dict):
        return False
    load_audio = mm_kwargs.get("load_audio_from_video")
    if load_audio is None:
        load_audio = mm_kwargs.get("use_audio_in_video")
    return bool(load_audio)


def rewrite_for_decode(req_data: dict, item_meta: dict[int, list[dict]]) -> dict:
    """Replace each media item with a metadata-only reference for the decoder.

    The decoder receives embeddings through the connector. Sending only the
    placeholder metadata avoids repeating media preprocessing.

    Each source item may produce multiple features (e.g. video and its audio).
    Their modalities, cache keys and placeholder metadata come from the encoder.
    """
    mm_items = extract_mm_items(req_data)
    load_audio = _loads_audio_from_video(req_data.get("mm_processor_kwargs"))
    # Audio processors may consume placeholders from other modalities too.
    # Keep the whole request raw if any item cannot be rewritten safely.
    raw_audio_request = any(
        item["type"] in {"audio_url", "input_audio"}
        or (item["type"] == "video_url" and load_audio)
        for item in mm_items
    ) and any(
        not item_meta.get(i) or any(not feature["metadata"] for feature in item_meta[i])
        for i in range(len(mm_items))
    )
    rewritten = 0
    transfer_items = []
    idx = 0
    new_messages = []
    for msg in req_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            new_messages.append(msg)
            continue
        new_content = []
        for item in content:
            if item.get("type") not in MM_TYPES:
                new_content.append(item)
                continue
            features = item_meta.get(idx, [])
            idx += 1
            item_uuid = item.get("uuid") or content_uuid(item)
            for feature in features:
                if transfer_id := feature.get("transfer_id"):
                    transfer_items.append(
                        {"mm_hash": feature["mm_hash"], "transfer_id": transfer_id}
                    )
            if raw_audio_request:
                new_content.append({**item, "uuid": item_uuid})
                continue
            # Whatever keys the encoder reported are the metadata its model
            # declared as needed to size the placeholder range; the proxy does
            # not need to know their names.
            # Downstream stacks per item; keep the existing per-item vector shape.
            if not features or any(not feature["metadata"] for feature in features):
                # Nothing to size the placeholder range with. A processor cache
                # hit is not a cause on its own: with the default `lru` type the
                # engine restores the item before the scheduler reports it. It
                # goes missing when the encode request failed, or under
                # `--mm-processor-cache-type shm`, where a hit replaces the item
                # with its shared-memory address and only the worker restores
                # it. Send the media so the decoder can derive the grid itself.
                new_content.append(item)
                continue
            metadata = {
                feature["modality"] + "_embeds": {
                    k: [x for v in values for x in (v if isinstance(v, list) else [v])]
                    for k, values in feature["metadata"].items()
                }
                for feature in features
            }
            new_content.append(
                {"type": EMBEDS_TYPES[item["type"]], **metadata, "uuid": item_uuid}
            )
            rewritten += 1
        new_messages.append({**msg, "content": new_content})

    if not rewritten and not raw_audio_request:
        return req_data
    if rewritten:
        logger.info("Rewrote %d media item(s) as metadata references", rewritten)
    rewritten_request = {**req_data, "messages": new_messages}
    if transfer_items:
        ec_transfer_params = dict(req_data.get("ec_transfer_params") or {})
        ec_transfer_params["ec_items"] = transfer_items
        rewritten_request["ec_transfer_params"] = ec_transfer_params
    return rewritten_request


def extract_mm_items(
    request_data: dict, *, include_video_embeds: bool = False
) -> list[dict]:
    """Return *all* image/audio/video items that appear anywhere in `messages`.

    Each returned dict looks like:
        { "type": "image_url", "image_url": {...} }
    """
    items: list[dict] = []
    for msg in request_data.get("messages", []):
        content = msg.get("content")
        if not isinstance(content, list):
            continue

        for item in content:
            item_type = item.get("type")
            if item_type in MM_TYPES or (
                include_video_embeds and item_type == "video_embeds"
            ):
                items.append(item)
    return items


def _per_video_list_options(
    mm_kwargs: dict[str, Any],
) -> list[tuple[dict[str, Any], str, list[Any]]]:
    """Resolve active per-video lists without modifying the request."""
    scoped = mm_kwargs.get("videos_kwargs")
    options = []
    for key in PER_VIDEO_MM_KWARGS:
        scope = scoped if isinstance(scoped, dict) and key in scoped else mm_kwargs
        value = scope.get(key)
        if isinstance(value, list):
            options.append((scope, key, value))
    return options


def _validate_per_video_kwargs(mm_kwargs: Any, num_videos: int) -> None:
    if not isinstance(mm_kwargs, dict) or not num_videos:
        return
    load_audio = _loads_audio_from_video(mm_kwargs)
    for scope, key, value in _per_video_list_options(mm_kwargs):
        if load_audio and scope is mm_kwargs:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Move mm_processor_kwargs.{key} to "
                    f"mm_processor_kwargs.videos_kwargs.{key} when slicing "
                    "per-video lists for videos with audio."
                ),
            )
        if len(value) < num_videos:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"mm_processor_kwargs: {key} needs at least {num_videos}"
                    " entries, one per video."
                ),
            )


def _video_positions(req_data: dict) -> tuple[dict[int, int], int]:
    """Map fan-out item indices to video positions in the parent request."""
    positions: dict[int, int] = {}
    num_videos = item_index = 0
    for item in extract_mm_items(req_data, include_video_embeds=True):
        item_type = item["type"]
        if item_type == "video_url":
            positions[item_index] = num_videos
        if item_type in ("video_url", "video_embeds"):
            num_videos += 1
        if item_type != "video_embeds":
            item_index += 1
    return positions, num_videos


def _validate_proxy_request(req_data: dict, enable_slicing: bool) -> None:
    mm_kwargs = req_data.get("mm_processor_kwargs")
    if isinstance(mm_kwargs, dict) and EPD_VIDEO_PARTITION_KEY in mm_kwargs:
        raise HTTPException(400, f"{EPD_VIDEO_PARTITION_KEY} is reserved by EPD")
    if enable_slicing:
        video_positions, num_videos = _video_positions(req_data)
        if video_positions:
            _validate_per_video_kwargs(mm_kwargs, num_videos)


EncoderResult = tuple[dict[int, list[dict]], dict[str, Any]]


async def fanout_encoder_primer(
    orig_request: dict,
    e_urls: list[str],
    req_id: str,
    consumer_zmq: str | None = None,
    *,
    enable_per_video_kwargs_slicing: bool = False,
) -> EncoderResult:
    """1. Group images by encoder, retaining per-item round-robin assignment.
    2. Send them concurrently to the encode cluster.
    3. Raise if any of them fails.

    Returns, per item index, the metadata the encoder reported in
    `ec_transfer_params`: its EC cache key and the grid its processor produced.
    The proxy still supplies the uuid so both sides key the cache the same way;
    the grid can only come from the encoder, which is the side that computed it.

    Also returns the connector handles to put on the decode body, as a fresh
    mapping. `orig_request` is left untouched so a retry re-encodes from the
    original request instead of carrying the previous attempt's handles.
    """
    logger.info("[%s] Processing multimodal items...", req_id)

    mm_items = extract_mm_items(orig_request)
    if not mm_items:
        logger.info("[%s] No multimodal items, skipping encoder", req_id)
        return {}, {}  # nothing to do

    logger.info("[%s] got %d multimodal items...", req_id, len(mm_items))
    mm_kwargs = orig_request.get("mm_processor_kwargs")
    load_audio = _loads_audio_from_video(mm_kwargs)

    video_positions: dict[int, int] = {}
    num_videos = 0
    if enable_per_video_kwargs_slicing:
        video_positions, num_videos = _video_positions(orig_request)
        if video_positions:
            _validate_per_video_kwargs(mm_kwargs, num_videos)

    tasks = []
    item_uuids: dict[int, str] = {}
    item_transfer_ids: dict[int, list[str]] = {}
    item_meta: dict[int, list[dict]] = {}
    transfer_items: dict[int, list[dict[str, str]]] = {}
    ec_params: dict[str, Any] = {}

    # Round-robin over encode servers to distribute load a bit. The cursor
    # persists across requests so fan-out doesn't restart at e_urls[0] every
    # time (which would hot-spot the first encoder for single-item requests).
    groups = await _encoder_groups(mm_items, e_urls)

    for target_url, indices in groups:
        # Derive a *child* request id:  <parent>:<index>:<random-short>
        child_req_id = f"{req_id}:{indices[0]}:{uuid.uuid4().hex[:6]}"
        headers = {"x-request-id": child_req_id, "Content-Type": "application/json"}

        # With --no-rewrite the decoder still receives the raw image and derives
        # the cache key by hashing it, so the encoder must do the same -- passing
        # a uuid here would make the two disagree and silently defeat the EC
        # transfer, leaving the decoder to encode the image itself.
        content = []
        for idx in indices:
            item = mm_items[idx]
            item_uuid = None if NO_REWRITE else (item.get("uuid") or content_uuid(item))
            if item_uuid is not None:
                item_uuids[idx] = item_uuid
            num_features = 1 + int(item["type"] == "video_url" and load_audio)
            item_transfer_ids[idx] = [uuid.uuid4().hex for _ in range(num_features)]
            content.append(item if item_uuid is None else {**item, "uuid": item_uuid})

        encoder_req = {
            "model": orig_request.get("model"),
            "messages": [
                {
                    "role": "user",
                    "content": content,
                },
            ],
            # No max_tokens cap: the encoder instance never samples, it finishes
            # once the prompt is encoded and its embeddings are published.
            "stream": False,
        }
        if "mm_processor_kwargs" in orig_request:
            encoder_req["mm_processor_kwargs"] = mm_kwargs
        if indices[0] in video_positions and isinstance(mm_kwargs, dict) and mm_kwargs:
            encoder_req["mm_processor_kwargs"] = {
                **mm_kwargs,
                EPD_VIDEO_PARTITION_KEY: [video_positions[indices[0]], num_videos],
            }
        for key in (
            "media_io_kwargs",
            "priority",
            "session_id",
        ):
            if key in orig_request:
                encoder_req[key] = orig_request[key]
        if consumer_zmq is not None:
            # Feature positions, not source UUIDs: processing options rehash
            # UUIDs and a video with audio produces two features.
            encoder_req["ec_transfer_params"] = {
                "consumer_zmq": consumer_zmq,
                "ec_items": [
                    {"transfer_id": transfer_id}
                    for idx in indices
                    for transfer_id in item_transfer_ids[idx]
                ],
            }
        tasks.append(
            encode_session.post(
                f"{target_url}/v1/chat/completions",
                data=msgspec.json.encode(encoder_req),
                headers=headers,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Fail fast if any sub-request failed
    for (_, indices), r in zip(groups, results):
        idx = indices[0]
        if isinstance(r, Exception):
            logger.error(
                "[%s] Encoder request #%d raised exception: %s",
                req_id,
                idx,
                r,
                exc_info=r,
            )
            raise HTTPException(
                status_code=502, detail=f"Encoder request failed: {str(r)}"
            )
        if r.status != 200:
            try:
                detail = await r.text()
            except Exception:
                detail = "<unable to read body>"
            logger.error(
                "[%s] Encoder request #%d returned status %s: %s",
                req_id,
                idx,
                r.status,
                detail,
            )
            raise HTTPException(
                status_code=r.status,
                detail=f"Encoder request failed: {detail}",
            )

        # Each processed feature has its own hash, position and metadata.
        try:
            params = msgspec.json.decode(await r.read()).get("ec_transfer_params") or {}
        except Exception:
            logger.warning("[%s] Could not read encoder metadata #%d", req_id, idx)
            params = {}
        if params:
            by_index = {}
            for mm_hash, reported in params.items():
                if len(indices) == 1:
                    break
                for local_index in reported.get("item_indices", []):
                    if type(local_index) is not int or not 0 <= local_index < len(
                        indices
                    ):
                        raise HTTPException(502, "Invalid encoder item index")
                    if local_index in by_index:
                        raise HTTPException(502, "Duplicate encoder item index")
                    by_index[local_index] = (mm_hash, reported)
            for local_index, idx in enumerate(indices):
                audio_in_video = (
                    len(item_transfer_ids[idx]) == 2
                    and len(params) == 2
                    and {entry.get("modality") for entry in params.values()}
                    == {
                        "video",
                        "audio",
                    }
                )
                if audio_in_video:
                    features = sorted(
                        params.items(), key=lambda pair: pair[1]["modality"] != "video"
                    )
                    positions = [entry.get("item_indices") for _, entry in features]
                    if positions not in ([[0], [1]], [[1], [0]]):
                        raise HTTPException(502, "Invalid encoder audio/video indices")
                else:
                    matched = by_index.get(local_index)
                    if matched is None:
                        # Compatibility with encoders without position metadata.
                        mm_hash = item_uuids.get(idx)
                        if mm_hash in params:
                            matched = (mm_hash, params[mm_hash])
                        elif len(indices) == 1 and len(params) == 1:
                            matched = next(iter(params.items()))
                        else:
                            raise HTTPException(
                                502, "Encoder metadata cannot be matched"
                            )
                    features = [matched]
                item_meta[idx] = []
                for mm_hash, reported in features:
                    feature_index = reported["item_indices"][0] if audio_in_video else 0
                    # Push IDs are per occurrence; reports may be grouped by hash.
                    transfer_id = item_transfer_ids[idx][feature_index]
                    if consumer_zmq is None:
                        transfer_id = reported.get("transfer_id") or transfer_id
                    item_meta[idx].append(
                        {
                            "metadata": reported.get("metadata") or {},
                            "modality": reported.get("modality")
                            or EMBEDS_TYPES[mm_items[idx]["type"]].removesuffix(
                                "_embeds"
                            ),
                            "mm_hash": mm_hash,
                            "transfer_id": transfer_id,
                        }
                    )
                # Whatever the encoder reported alongside `metadata` is the
                # connector's own handle on the published embedding (for NIXL,
                # peer_host/peer_port/size_bytes). The decoder's connector
                # looks it up by mm_hash on the request, so carry it through.
                ec_params.update(features)
                if NO_REWRITE and consumer_zmq is not None:
                    transfer_items[idx] = [
                        {
                            "mm_hash": feature["mm_hash"],
                            "transfer_id": feature["transfer_id"],
                        }
                        for feature in item_meta[idx]
                    ]

    if transfer_items:
        ec_params["ec_items"] = [
            feature for idx in sorted(transfer_items) for feature in transfer_items[idx]
        ]

    logger.info(
        "[%s] All %d encoder requests completed successfully", req_id, len(groups)
    )
    return item_meta, ec_params


async def maybe_prefill(
    req_data: dict,
    p_url: str,
    req_id: str,
    dp_rank: int | None = None,
) -> dict:
    """- Do prefill-only task if p_url exist;
    - Return a new body carrying kv transfer params (for nixl connector)
    - Else, skip and return the original request data for decode

    `req_data` is never mutated: a decode retry re-enters this function with the
    same body, and one attempt's `remote_block_ids` must not reach the next.
    """
    if p_url:
        logger.info("[%s] Processing through prefill: %s", req_id, p_url)

        kv_transfer_params = await process_prefill_stage(
            req_data, p_url, req_id, dp_rank
        )
        if kv_transfer_params:
            return {**req_data, "kv_transfer_params": kv_transfer_params}

    return req_data


async def read_upstream_error(response: aiohttp.ClientResponse) -> str:
    try:
        return await response.text()
    except (aiohttp.ClientError, TimeoutError, UnicodeError):
        return "<unable to read upstream error body>"


async def process_prefill_stage(
    req_data: dict,
    p_url: str,
    req_id: str,
    dp_rank: int | None = None,
) -> dict:
    """Process request through Prefill stage and return kv_transfer_params"""
    logger.info("[%s] Sending prefill request to: %s", req_id, p_url)

    prefill_request = req_data.copy()
    prefill_request["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    prefill_request["stream"] = False
    prefill_request["max_tokens"] = 1
    if "max_completion_tokens" in prefill_request:
        prefill_request["max_completion_tokens"] = 1
    if "stream_options" in prefill_request:
        del prefill_request["stream_options"]

    headers = {"x-request-id": req_id, "Content-Type": "application/json"}
    if dp_rank is not None:
        headers["X-data-parallel-rank"] = str(dp_rank)
    try:
        async with prefill_session.post(
            f"{p_url}/v1/chat/completions",
            data=msgspec.json.encode(prefill_request),
            headers=headers,
        ) as response:
            if response.status != 200:
                detail = await read_upstream_error(response)
                logger.error(
                    "[%s] Prefill request failed with status %d: %s",
                    req_id,
                    response.status,
                    detail,
                )
                raise HTTPException(
                    status_code=response.status,
                    detail={"error": "Prefill request failed", "message": detail},
                )
            body = msgspec.json.decode(await response.read())
            logger.info("[%s] Prefill request completed successfully", req_id)
            return body.get("kv_transfer_params", {})
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Prefill processing failed: %s", str(e))
        raise HTTPException(
            status_code=500,
            detail={"error": "Prefill processing error", "message": str(e)},
        ) from e


###############################################################################
# Middleware for request/response logging
###############################################################################


async def log_requests(request: Request, call_next):
    """Middleware to log all incoming requests and responses"""
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))

    # Log incoming request
    logger.info(
        ">>> [%s] %s %s from %s",
        req_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )

    try:
        # Process request
        response = await call_next(request)

        # Log response
        logger.info(
            "<<< [%s] %s %s completed with status %d",
            req_id,
            request.method,
            request.url.path,
            response.status_code,
        )

        return response
    except Exception as e:
        # Log errors
        logger.exception(
            "!!! [%s] %s %s failed with error: %s",
            req_id,
            request.method,
            request.url.path,
            str(e),
        )
        raise


###############################################################################
# FastAPI lifecycle
###############################################################################


@app.on_event("startup")
async def on_startup() -> None:
    global encode_session, prefill_session, decode_session
    timeout = aiohttp.ClientTimeout(total=100_000)
    # vLLM closes an idle keep-alive connection after
    # VLLM_HTTP_TIMEOUT_KEEP_ALIVE seconds (5 by default), while aiohttp keeps
    # pooling it for 15. Reusing one it has already closed fails the request
    # with ServerDisconnectedError, and the server logs nothing at all: it
    # closed the socket before the request arrived. Retire ours first.
    server_keep_alive = float(os.getenv("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5"))
    connector = aiohttp.TCPConnector(
        limit=0,
        **(
            {"keepalive_timeout": server_keep_alive / 2}
            if server_keep_alive > 0
            else {"force_close": True}
        ),
    )
    encode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    prefill_session = aiohttp.ClientSession(timeout=timeout, connector=connector)
    decode_session = aiohttp.ClientSession(timeout=timeout, connector=connector)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    global encode_session, prefill_session, decode_session
    if encode_session:
        await encode_session.close()
    if prefill_session:
        await prefill_session.close()
    if decode_session:
        await decode_session.close()


###############################################################################
# Core forwarding
###############################################################################


async def prepare_for_decode(
    req_data: dict,
    req_id: str,
    e_urls: list[str],
    p_url: str,
    consumer_zmq: str | None,
    prefill_dp_rank: int | None = None,
    *,
    enable_per_video_kwargs_slicing: bool = False,
) -> tuple[dict, float, float]:
    """Encode, rewrite and prefill, returning the body to send to decode.

    `req_data` is left untouched so a retry starts from the original media
    rather than from a body whose images are already metadata references.
    """
    _t0 = time.perf_counter()
    item_meta, ec_params = await fanout_encoder_primer(
        req_data,
        e_urls,
        req_id,
        consumer_zmq,
        enable_per_video_kwargs_slicing=enable_per_video_kwargs_slicing,
    )
    encode_s = time.perf_counter() - _t0
    _t1 = time.perf_counter()
    prepared = req_data if NO_REWRITE else rewrite_for_decode(req_data, item_meta)
    if ec_params:
        # A fresh body every time: `rewrite_for_decode` hands back `req_data`
        # itself when it rewrote nothing, and this attempt's handles must not
        # outlive it into a retry.
        handles = dict(prepared.get("ec_transfer_params") or {})
        handles.update(ec_params)
        prepared = {**prepared, "ec_transfer_params": handles}
    _t2 = time.perf_counter()
    prepared = await maybe_prefill(prepared, p_url, req_id, prefill_dp_rank)
    return prepared, encode_s, _t2 - _t1


async def forward_non_stream(
    req_data: dict,
    req_id: str,
    e_urls: list[str],
    p_url: str,
    d_url: str,
    consumer_zmq: str | None,
    dp_rank: int | None = None,
    prefill_dp_rank: int | None = None,
    *,
    enable_per_video_kwargs_slicing: bool = False,
) -> Response:
    try:
        for attempt in range(DECODE_RETRIES + 1):
            _t0 = time.perf_counter()
            prepared, encode_s, rewrite_s = await prepare_for_decode(
                req_data,
                req_id,
                e_urls,
                p_url,
                consumer_zmq,
                prefill_dp_rank,
                enable_per_video_kwargs_slicing=enable_per_video_kwargs_slicing,
            )
            _t2 = time.perf_counter()

            logger.info("[%s] Forwarding to decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id, "Content-Type": "application/json"}
            if dp_rank is not None:
                headers["X-data-parallel-rank"] = str(dp_rank)

            async with decode_session.post(
                f"{d_url}/v1/chat/completions",
                data=msgspec.json.encode(prepared),
                headers=headers,
            ) as resp:
                if resp.status >= 400:
                    detail = await read_upstream_error(resp)
                    # 500 and structured 503 ec_unavailable are retryable
                    # decode errors; redoing the encode publishes the item again.
                    if (
                        _is_retryable_decode_error(resp.status, detail)
                        and attempt < DECODE_RETRIES
                    ):
                        logger.warning(
                            "[%s] Decode returned %s, re-encoding and retrying "
                            "(attempt %d/%d): %s",
                            req_id,
                            resp.status,
                            attempt + 1,
                            DECODE_RETRIES,
                            detail[:200],
                        )
                        continue
                    logger.error(
                        "[%s] Decode request returned status %s: %s",
                        req_id,
                        resp.status,
                        detail,
                    )
                    raise HTTPException(status_code=resp.status, detail=detail)
                out = await resp.read()
                _t3 = time.perf_counter()
                logger.info(
                    "STAGE %s encode=%.1f rewrite=%.1f decode=%.1f total=%.1f "
                    "attempt=%d",
                    "no-rewrite" if NO_REWRITE else "rewrite",
                    encode_s * 1e3,
                    rewrite_s * 1e3,
                    (_t3 - _t2) * 1e3,
                    (_t3 - _t0) * 1e3,
                    attempt,
                )
                return Response(
                    content=out,
                    status_code=resp.status,
                    headers={
                        "Content-Type": resp.headers.get(
                            "Content-Type", "application/json"
                        )
                    },
                )
        raise HTTPException(status_code=500, detail="Decode failed after re-encoding")

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_non_stream: %s", req_id, str(e))
        raise HTTPException(status_code=500, detail=f"Proxy error: {str(e)}") from e


class DecodeStreamingResponse(StreamingResponse):
    def __init__(
        self,
        upstream: AsyncIterator[bytes],
        cleanup: AsyncExitStack,
        first_chunk: bytes = b"",
    ):
        self._cleanup = cleanup

        async def replay() -> AsyncIterator[bytes]:
            if first_chunk:
                yield first_chunk
            async for chunk in upstream:
                yield chunk

        super().__init__(replay(), media_type="text/event-stream")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The upstream is already open, including if the first send fails.
        async with self._cleanup:
            await super().__call__(scope, receive, send)


_T = TypeVar("_T")


async def _wait_for_upstream(request: Request, work: Awaitable[_T]) -> _T | None:
    async def wait_for_disconnect() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    upstream_task = asyncio.ensure_future(work)
    disconnect_task = asyncio.create_task(wait_for_disconnect())
    tasks = (upstream_task, disconnect_task)
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if disconnect_task.done():
            disconnect_task.result()
            return None
        return upstream_task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def start_streaming(
    request: Request,
    req_data: dict,
    req_id: str,
    e_urls: list[str],
    p_url: str,
    d_url: str,
    consumer_zmq: str | None,
    dp_rank: int | None = None,
    prefill_dp_rank: int | None = None,
    *,
    enable_per_video_kwargs_slicing: bool = False,
) -> Response:
    # Check for upstream failures before sending SSE headers.
    async with AsyncExitStack() as stack:
        upstream = forward_stream(
            req_data,
            req_id,
            e_urls,
            p_url,
            d_url,
            consumer_zmq,
            dp_rank,
            prefill_dp_rank,
            enable_per_video_kwargs_slicing=enable_per_video_kwargs_slicing,
        )
        await stack.enter_async_context(aclosing(upstream))
        first_chunk = await _wait_for_upstream(request, anext(upstream, b""))
        if first_chunk is None:
            return Response(status_code=499)
        return DecodeStreamingResponse(upstream, stack.pop_all(), first_chunk)


async def forward_stream(
    req_data: dict,
    req_id: str,
    e_urls: list[str],
    p_url: str,
    d_url: str,
    consumer_zmq: str | None,
    dp_rank: int | None = None,
    prefill_dp_rank: int | None = None,
    *,
    enable_per_video_kwargs_slicing: bool = False,
) -> AsyncGenerator[bytes, None]:
    try:
        for attempt in range(DECODE_RETRIES + 1):
            _t0 = time.perf_counter()
            prepared, encode_s, rewrite_s = await prepare_for_decode(
                req_data,
                req_id,
                e_urls,
                p_url,
                consumer_zmq,
                prefill_dp_rank,
                enable_per_video_kwargs_slicing=enable_per_video_kwargs_slicing,
            )
            _t2 = time.perf_counter()

            logger.info("[%s] Starting streaming from decode: %s", req_id, d_url)
            headers = {"x-request-id": req_id, "Content-Type": "application/json"}
            if dp_rank is not None:
                headers["X-data-parallel-rank"] = str(dp_rank)

            _first = None
            async with decode_session.post(
                f"{d_url}/v1/chat/completions",
                data=msgspec.json.encode(prepared),
                headers=headers,
            ) as resp:
                if resp.status >= 400:
                    detail = await read_upstream_error(resp)
                    if (
                        _is_retryable_decode_error(resp.status, detail)
                        and attempt < DECODE_RETRIES
                    ):
                        logger.warning(
                            "[%s] Decode returned %s before streaming, re-encoding "
                            "and retrying (attempt %d/%d): %s",
                            req_id,
                            resp.status,
                            attempt + 1,
                            DECODE_RETRIES,
                            detail[:200],
                        )
                        continue
                    raise HTTPException(status_code=resp.status, detail=detail)
                async for chunk in resp.content.iter_any():
                    if chunk:
                        if _first is None:
                            _first = time.perf_counter()
                        yield chunk
            _t3 = time.perf_counter()

            logger.info(
                "STAGE %s encode=%.1f rewrite=%.2f decode_ttfb=%.1f "
                "decode_total=%.1f attempt=%d",
                "no-rewrite" if NO_REWRITE else "rewrite",
                encode_s * 1e3,
                rewrite_s * 1e3,
                ((_first or _t3) - _t2) * 1e3,
                (_t3 - _t2) * 1e3,
                attempt,
            )
            logger.info("[%s] Streaming completed", req_id)
            return

    except HTTPException:
        logger.exception("[%s] HTTPException in forward_stream", req_id)
        raise
    except Exception as e:
        logger.exception("[%s] Error in forward_stream: %s", req_id, str(e))
        raise HTTPException(
            status_code=500, detail=f"Proxy streaming error: {str(e)}"
        ) from e


###############################################################################
# Public routes
###############################################################################

GENERATE_PATH = "/inference/v1/generate"
GENERATE_MEDIA_OPTIONS = ("mm_processor_kwargs", "media_io_kwargs")


def _layout_cache_keys(
    parts: list[dict[str, Any]], body: dict[str, Any]
) -> list[tuple[str, ...] | None]:
    salt = body.get("cache_salt")
    opts = (
        str(body.get("model") or ""),
        "" if salt is None else f"s:{salt}",
        *(
            ""
            if (v := body.get(k)) is None
            else msgspec.json.encode(v, order="deterministic").decode()
            for k in GENERATE_MEDIA_OPTIONS
        ),
    )
    keys: list[tuple[str, ...] | None] = []
    for part in parts:
        if isinstance(uid := part.get("uuid"), str) and uid:
            ident: str | None = f"uuid:{uid}"
        elif isinstance(url := part.get("url"), str) and url[:5].lower() == "data:":
            raw = (
                url.encode()
                if len(part) == 2 and "type" in part
                else msgspec.json.encode(part, order="deterministic")
            )
            ident = "sha256:" + hashlib.sha256(raw).hexdigest()
        elif part.get("type") == "input_audio":
            raw = msgspec.json.encode(part, order="deterministic")
            ident = "sha256:" + hashlib.sha256(raw).hexdigest()
        else:
            ident = None
        keys.append(
            None if ident is None else (ident, MEDIA_MODALITIES[part["type"]], *opts)
        )
    return keys


def _ordered_fragment_items(
    features: dict[str, Any],
) -> list[tuple[str, dict[str, Any], str, Any]]:
    # Engine feature indices are sorted by offset, stably across modalities.
    return sorted(
        (
            (m, span, mm_hash, meta)
            for m, spans in features["mm_placeholders"].items()
            for span, mm_hash, meta in zip(
                spans, features["mm_hashes"][m], features["mm_metadata"][m], strict=True
            )
        ),
        key=lambda item: item[1]["offset"],
    )


def _fragment_ec_identifiers(response: dict[str, Any]) -> list[str]:
    """Resolve engine EC identifiers (`feature.identifier`) in feature order."""
    if isinstance(cached := response.get("ec_identifiers"), list):
        return cached
    base_hashes = [h for _, _, h, _ in _ordered_fragment_items(response["features"])]
    reported = response.get("ec_transfer_params")
    if not isinstance(reported, dict):
        return base_hashes
    by_index: dict[int, str] = {}
    for ec_id, info in reported.items():
        if isinstance(info, dict) and isinstance(
            idxs := info.get("item_indices"), list
        ):
            for idx in idxs:
                if isinstance(idx, int):
                    by_index[idx] = ec_id
    return [by_index.get(i, h) for i, h in enumerate(base_hashes)]


def _merge_ec_params(target: dict[str, Any], reported: dict[str, Any]) -> None:
    for key, value in reported.items():
        if key == "ec_items":
            continue
        existing = target.setdefault(key, value)
        if (
            isinstance(value, dict)
            and "peer_host" in value
            and (not isinstance(existing, dict) or "peer_host" not in existing)
        ):
            target[key] = value


def _extract_ec_unavailable(payload: Any) -> list[str] | None:
    """Return missing hashes for `ec_unavailable`, `[]` if omitted, else `None`."""
    if isinstance(payload, (bytes, bytearray, str)):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    err = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(err, dict) or err.get("type") != "ec_unavailable":
        return None
    hashes = err.get("missing_hashes")
    if not isinstance(hashes, list) or not all(
        isinstance(h, str) and h for h in hashes
    ):
        return []
    return list(dict.fromkeys(hashes))


def _is_retryable_decode_error(status: int, body: bytes | str) -> bool:
    return status == 500 or (
        status == 503 and _extract_ec_unavailable(body) is not None
    )


_MAX_SSE_PEEK_BYTES = 1024 * 1024


async def _peek_sse_first_event(
    content: aiohttp.StreamReader,
) -> tuple[bytes, dict[str, Any] | None, bool]:
    """Read until the first SSE `data:` event; return `(raw, err_payload, ok)`."""
    buf, pos = bytearray(), 0
    async for chunk in content.iter_any():
        if not chunk:
            continue
        buf.extend(chunk)
        while True:
            seps = [
                (i, len(s))
                for s in (b"\n\n", b"\r\n\r\n")
                if (i := buf.find(s, pos)) != -1
            ]
            if not seps:
                break
            end, sep_len = min(seps)
            if end + sep_len > _MAX_SSE_PEEK_BYTES:
                return bytes(buf), None, False
            event_bytes, pos = bytes(buf[pos:end]), end + sep_len
            data = [
                s[5:].strip()
                for line in event_bytes.splitlines()
                if (s := line.decode("utf-8", errors="replace").strip()).startswith(
                    "data:"
                )
            ]
            if not data:
                continue
            raw_data = "\n".join(data)
            if raw_data == "[DONE]":
                return bytes(buf), None, True
            try:
                parsed = json.loads(raw_data)
            except ValueError:
                return bytes(buf), None, False
            is_err = isinstance(parsed, dict) and "error" in parsed
            return bytes(buf), (parsed if is_err else None), not is_err
        if len(buf) > _MAX_SSE_PEEK_BYTES:
            return bytes(buf), None, False
    return bytes(buf), None, False


def _strip_media_fields(
    body: dict[str, Any], token_ids: list[int], features: dict[str, Any]
) -> dict[str, Any]:
    prepared = {**body, "token_ids": token_ids, "features": features}
    prepared.pop("content_parts", None)
    for key in GENERATE_MEDIA_OPTIONS:
        prepared.pop(key, None)
    return prepared


def _prefill_payload(consumer_body: dict[str, Any]) -> dict[str, Any]:
    return {
        **consumer_body,
        "stream": False,
        "stream_options": None,
        "output_mode": "tokens",
        "sampling_params": {"max_tokens": 1, "detokenize": False},
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
        },
    }


async def _read_generate_body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError as err:
        raise HTTPException(400, "Invalid Generate JSON") from err
    if not isinstance(body, dict):
        raise HTTPException(400, "Expected a Generate request object")
    parts = body.get("content_parts")
    if parts is not None and (
        not isinstance(parts, list)
        or any(
            not isinstance(part, dict)
            or not isinstance(part.get("type"), str)
            or part.get("type") not in MM_TYPES
            for part in parts
        )
    ):
        raise HTTPException(400, "Invalid Generate content_parts")
    ids = body.get("token_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(t) is not int or t < 0 for t in ids)
    ):
        raise HTTPException(400, "Expected a nonempty list of token IDs")
    if body.get("return_prompt_features") or body.get("encode_media_fragment"):
        raise HTTPException(400, "Encoder response options are for direct worker calls")
    return body


async def _generate_stage(
    session: aiohttp.ClientSession,
    url: str,
    body: dict,
    headers: dict[str, str],
) -> dict | None:
    async with session.post(url + GENERATE_PATH, json=body, headers=headers) as resp:
        if resp.status == 501 and body.get("encode_media_fragment"):
            try:
                error = (await resp.json()).get("error", {})
            except (ValueError, aiohttp.ContentTypeError):
                error = {}
            if (
                isinstance(error, dict)
                and error.get("type") == "MediaFragmentUnsupported"
            ):
                return None
        if resp.status != 200:
            if 400 <= resp.status < 500:
                raise HTTPException(resp.status, (await resp.text())[:512])
            raise HTTPException(502, "A Generate worker failed")
        return await resp.json()


def _contains_list(value: Any) -> bool:
    if isinstance(value, list):
        return True
    return isinstance(value, dict) and any(_contains_list(v) for v in value.values())


def _split_layout_entries(
    orig_ids: list[int],
    offsets: list[int],
    modality: str,
    response: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Validate and split per-item layouts from a fragment or full-prompt response."""
    features = response["features"]
    prompt_ids = response["prompt_token_ids"]
    if not isinstance(features, dict) or not isinstance(prompt_ids, list):
        raise ValueError("Invalid encoder fragment spans")
    spans = features["mm_placeholders"]
    items = _ordered_fragment_items(features)
    if not items or any(
        meta is None
        or not 0 <= span["offset"] < span["offset"] + span["length"] <= len(prompt_ids)
        for _, span, _, meta in items
    ):
        raise ValueError("Invalid encoder fragment spans")
    ec_ids = _fragment_ec_identifiers(response)
    if len(offsets) == 1:
        prefix = orig_ids[: offsets[0]]
        suffix = orig_ids[offsets[0] + 1 :]
        start = len(prefix)
        end = len(prompt_ids) - len(suffix)
        if (
            end <= start
            or prompt_ids[:start] != prefix
            or (suffix and prompt_ids[end:] != suffix)
            or any(
                span["offset"] < start or span["offset"] + span["length"] > end
                for _, span, _, _ in items
            )
        ):
            return None
        return [
            {
                "prompt_token_ids": prompt_ids[start:end],
                "features": {
                    "mm_placeholders": {
                        m: [{**s, "offset": s["offset"] - start} for s in m_spans]
                        for m, m_spans in spans.items()
                    },
                    "mm_hashes": features["mm_hashes"],
                    "mm_metadata": features["mm_metadata"],
                },
                "ec_identifiers": ec_ids,
            }
        ]
    if set(spans) != {modality} or len(items) != len(offsets):
        return None
    entries: list[dict[str, Any]] = []
    orig_pos = 0
    prompt_pos = 0
    for i, ((_, span, mm_hash, meta), offset) in enumerate(
        zip(items, offsets, strict=True)
    ):
        if (
            span["offset"] < prompt_pos
            or prompt_ids[prompt_pos : span["offset"]] != orig_ids[orig_pos:offset]
        ):
            return None
        span_end = span["offset"] + span["length"]
        entries.append(
            {
                "prompt_token_ids": prompt_ids[span["offset"] : span_end],
                "features": {
                    "mm_placeholders": {modality: [{**span, "offset": 0}]},
                    "mm_hashes": {modality: [mm_hash]},
                    "mm_metadata": {modality: [meta]},
                },
                "ec_identifiers": [ec_ids[i]],
            }
        )
        orig_pos = offset + 1
        prompt_pos = span_end
    return entries if prompt_ids[prompt_pos:] == orig_ids[orig_pos:] else None


def _split_fragments(
    fragments: list[tuple[list[int], str | None, dict[str, Any]]],
) -> tuple[dict[int, dict[str, Any]], dict[int, tuple[str | None, int | None]]] | None:
    entries_by_idx: dict[int, dict[str, Any]] = {}
    prefixes: dict[int, tuple[str | None, int | None]] = {}
    for indices, prefix, response in fragments:
        n = len(indices)
        entries = _split_layout_entries([0] * n, list(range(n)), "image", response)
        if entries is None:
            return None
        for local_idx, (idx, entry) in enumerate(zip(indices, entries, strict=True)):
            entries_by_idx[idx] = entry
            prefixes[idx] = (prefix, None if n == 1 else local_idx)
    return entries_by_idx, prefixes


def _splice_entries(
    token_ids: list[int],
    offsets: list[int],
    entries_by_idx: dict[int, dict[str, Any]],
    prefixes: dict[int, tuple[str | None, int | None]] | None = None,
) -> tuple[list[int], dict[str, Any], list[str]]:
    result_ids: list[int] = []
    result_spans: dict[str, list[dict]] = {}
    result_hashes: dict[str, list[str]] = {}
    result_metadata: dict[str, list[str]] = {}
    transfers: dict[str, list[tuple[int, str]]] = {}
    start = 0
    for idx, offset in enumerate(offsets):
        entry = entries_by_idx[idx]
        prefix, batch_idx = prefixes[idx] if prefixes is not None else (None, None)
        result_ids.extend(token_ids[start:offset])
        for item_idx, (modality, span, mm_hash, meta) in enumerate(
            _ordered_fragment_items(entry["features"])
        ):
            new_offset = len(result_ids) + span["offset"]
            result_spans.setdefault(modality, []).append({**span, "offset": new_offset})
            result_hashes.setdefault(modality, []).append(mm_hash)
            result_metadata.setdefault(modality, []).append(meta)
            if prefix is not None:
                local_idx = item_idx if batch_idx is None else batch_idx
                transfers.setdefault(modality, []).append(
                    (new_offset, f"{prefix}:{local_idx}")
                )
        result_ids.extend(entry["prompt_token_ids"])
        start = offset + 1
    result_ids.extend(token_ids[start:])
    transfer_ids = [
        tid
        for _, tid in sorted(
            (entry for m in result_spans for entry in transfers.get(m, ())),
            key=lambda entry: entry[0],
        )
    ]
    return (
        result_ids,
        {
            "mm_placeholders": result_spans,
            "mm_hashes": result_hashes,
            "mm_metadata": result_metadata,
        },
        transfer_ids,
    )


def _splice_media_fragments(
    token_ids: list[int],
    offsets: list[int],
    fragments: list[tuple[list[int], str | None, dict]],
) -> tuple[list[int], dict, list[str]] | None:
    split = _split_fragments(fragments)
    if split is None:
        return None
    entries_by_idx, prefixes = split
    return _splice_entries(token_ids, offsets, entries_by_idx, prefixes)


def _cancel_mooncake_pushes(consumer_zmq: str, transfer_ids: list[str]) -> None:
    from vllm.distributed.ec_transfer.ec_connector.mooncake.control import (
        ControlClient,
        make_cancel_request,
    )

    with closing(ControlClient(timeout_ms=1000)) as client:
        for shard in client.discover_shards(consumer_zmq) or ():
            for transfer_id in transfer_ids:
                try:
                    client.request(shard, make_cancel_request(transfer_id))
                except Exception:
                    logger.warning(
                        "Could not cancel unused EC transfer %s",
                        transfer_id,
                        exc_info=True,
                    )


def _generate_transfer_ids(prefix: str | None, response: dict) -> list[str]:
    if prefix is None:
        return []
    spans = response["features"]["mm_placeholders"]
    return [f"{prefix}:{i}" for i in range(sum(map(len, spans.values())))]


async def _cancel_mooncake_ids(
    consumer_zmq: str | None, transfer_ids: list[str]
) -> None:
    if not consumer_zmq or not transfer_ids:
        return
    try:
        await asyncio.to_thread(_cancel_mooncake_pushes, consumer_zmq, transfer_ids)
    except Exception:
        logger.warning("Could not cancel unused EC pushes", exc_info=True)


async def _encode_generate_group(
    body: dict[str, Any],
    url: str,
    indices: list[int],
    route: _Route,
    request_id: str,
    *,
    fragment_modality: str | None = None,
    marker: int | None = None,
    transfer_prefix: str | None = None,
) -> tuple[list[int], str | None, dict[str, Any] | None]:
    parts = body["content_parts"]
    if route.consumer_zmq and transfer_prefix is None:
        transfer_prefix = uuid.uuid4().hex
    encoder_body: dict[str, Any] = {
        "model": body.get("model"),
        "token_ids": (
            [marker] * len(indices)
            if fragment_modality is not None
            else body["token_ids"]
        ),
        "content_parts": [parts[i] for i in indices],
        "sampling_params": {"max_tokens": 1},
        "return_prompt_features": True,
    }
    if fragment_modality is not None:
        encoder_body["encode_media_fragment"] = fragment_modality
    for key in ("priority", "cache_salt", *GENERATE_MEDIA_OPTIONS):
        if key in body:
            encoder_body[key] = body[key]
    if route.consumer_zmq and transfer_prefix:
        encoder_body["ec_transfer_params"] = {
            "consumer_zmq": route.consumer_zmq,
            "transfer_id_prefix": transfer_prefix,
        }
    response = await _generate_stage(
        encode_session,
        url,
        encoder_body,
        {"X-Request-Id": f"{request_id}:e:{uuid.uuid4().hex}"},
    )
    return indices, transfer_prefix, response


async def _encode_fragment_groups(
    body: dict[str, Any],
    groups: list[tuple[str, list[int]]],
    route: _Route,
    marker: int,
    modality: str,
    request_id: str,
) -> tuple[list[tuple[list[int], str | None, dict[str, Any]]] | None, list[str]]:
    """Run fragment encode requests for `groups`; cancel Mooncake pushes on abort."""
    group_tids: dict[int, list[str]] = {}
    features_per_item = 2 if modality == "video" else 1

    def all_tids() -> list[str]:
        return [tid for tids in group_tids.values() for tid in tids]

    async def run_group(slot: int, url: str, indices: list[int]):
        prefix = uuid.uuid4().hex if route.consumer_zmq else None
        if prefix is not None:
            group_tids[slot] = [
                f"{prefix}:{i}" for i in range(len(indices) * features_per_item)
            ]
        try:
            result = await _encode_generate_group(
                body,
                url,
                indices,
                route,
                request_id,
                fragment_modality=modality,
                marker=marker,
                transfer_prefix=prefix,
            )
        except HTTPException:
            group_tids.pop(slot, None)
            raise
        _, actual_prefix, data = result
        if data is None:
            group_tids.pop(slot, None)
        else:
            with suppress(AttributeError, ValueError, TypeError, LookupError):
                group_tids[slot] = _generate_transfer_ids(actual_prefix, data)
        return result

    try:
        results = await asyncio.gather(
            *(
                run_group(slot, url, indices)
                for slot, (url, indices) in enumerate(groups)
            ),
            return_exceptions=True,
        )
        successful: list[tuple[list[int], str | None, dict[str, Any]]] = []
        for result in results:
            if isinstance(result, BaseException):
                raise result
            indices, prefix, data = result
            if data is not None and data.get("media_fragment") is True:
                successful.append((indices, prefix, data))
        transfer_ids = all_tids()
        if len(successful) != len(groups):
            await _cancel_mooncake_ids(route.consumer_zmq, transfer_ids)
            return None, []
        return successful, transfer_ids
    except BaseException:
        await _cancel_mooncake_ids(route.consumer_zmq, all_tids())
        raise


async def _encode_part_subset(
    body: dict[str, Any],
    indices_to_encode: list[int],
    route: _Route,
    marker: int,
    modality: str,
    request_id: str,
) -> tuple[list[tuple[list[int], str | None, dict[str, Any]]] | None, list[str]]:
    parts = body["content_parts"]
    raw_groups = await _encoder_groups(
        [parts[i] for i in indices_to_encode], route.encoder_urls
    )
    groups = [
        (url, [indices_to_encode[local_i] for local_i in local_indices])
        for url, local_indices in raw_groups
    ]
    return await _encode_fragment_groups(
        body, groups, route, marker, modality, request_id
    )


def _single_modality_offsets(
    body: dict[str, Any], markers: dict[str, int]
) -> tuple[str, int, list[int]] | None:
    parts = body["content_parts"]
    modality = MEDIA_MODALITIES[parts[0]["type"]]
    marker = markers.get(modality)
    if marker is None or any(MEDIA_MODALITIES[p["type"]] != modality for p in parts):
        return None
    offsets = [i for i, token in enumerate(body["token_ids"]) if token == marker]
    return (modality, marker, offsets) if len(offsets) == len(parts) else None


def _validate_demand_fragments(
    fragments: list[tuple[list[int], str | None, dict[str, Any]]],
    route: _Route,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any], list[dict[str, str]]] | None:
    """Validate and split demand-encoded fragments without mutating caller state."""
    entries_by_idx: dict[int, dict[str, Any]] = {}
    ec_params: dict[str, Any] = {}
    ec_items: list[dict[str, str]] = []
    for indices, prefix, response in fragments:
        reported = response.get("ec_transfer_params") or {}
        if not reported or any(
            isinstance(v, dict) and v.get("unavailable") for v in reported.values()
        ):
            return None
        try:
            n = len(indices)
            entries = _split_layout_entries([0] * n, list(range(n)), "image", response)
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        if entries is None:
            return None
        for idx, entry in zip(indices, entries, strict=True):
            entries_by_idx[idx] = entry
        _merge_ec_params(ec_params, reported)
        if route.consumer_zmq and prefix is not None:
            ec_items.extend(
                {"mm_hash": h, "transfer_id": f"{prefix}:{i}"}
                for i, h in enumerate(_fragment_ec_identifiers(response))
            )
    return entries_by_idx, ec_params, ec_items


async def _encode_generate(
    body: dict,
    route: _Route,
    markers: dict[str, int],
    request_id: str,
    *,
    layout_cache: _LayoutCache | None = None,
    cache_keys: list[tuple[str, ...] | None] | None = None,
) -> dict:
    parts = body["content_parts"]
    token_ids = body["token_ids"]
    single = _single_modality_offsets(body, markers)
    fan_out = single is not None and len(parts) > 1
    groups = await _encoder_groups(parts if fan_out else parts[:1], route.encoder_urls)
    stitched = None
    split_entries: dict[int, dict[str, Any]] | None = None
    successful: list[tuple[list[int], str | None, dict]] = []
    if fan_out and len({url for url, _ in groups}) > 1:
        assert single is not None
        modality, marker, offsets = single
        encoded, frag_tids = await _encode_fragment_groups(
            body, groups, route, marker, modality, request_id
        )
        if encoded is not None:
            successful = encoded
            try:
                split = _split_fragments(successful)
                if split is not None:
                    split_entries, prefixes = split
                    stitched = _splice_entries(
                        token_ids, offsets, split_entries, prefixes
                    )
            except (AttributeError, ValueError, TypeError, LookupError) as err:
                await _cancel_mooncake_ids(route.consumer_zmq, frag_tids)
                raise HTTPException(502, "Invalid Generate media fragments") from err
            if stitched is None:
                await _cancel_mooncake_ids(route.consumer_zmq, frag_tids)
    if stitched is None:
        prefix = uuid.uuid4().hex if route.consumer_zmq else None
        try:
            indices, prefix, response = await _encode_generate_group(
                body,
                groups[0][0],
                list(range(len(parts))),
                route,
                request_id,
                transfer_prefix=prefix,
            )
        except HTTPException:
            raise
        except BaseException:
            if prefix is not None:
                max_features = sum(1 + int(p["type"] == "video_url") for p in parts)
                await _cancel_mooncake_ids(
                    route.consumer_zmq,
                    [f"{prefix}:{i}" for i in range(max_features)],
                )
            raise
        assert response is not None
        successful = [(indices, prefix, response)]
        token_ids, features = response["prompt_token_ids"], response["features"]
        transfer_ids = _generate_transfer_ids(prefix, response)
    else:
        token_ids, features, transfer_ids = stitched

    params: dict[str, Any] = {}
    for _, _, response in successful:
        if not (reported := response.get("ec_transfer_params") or {}):
            await _cancel_mooncake_ids(route.consumer_zmq, transfer_ids)
            raise HTTPException(
                502, "The encoder did not return EC transfer parameters"
            )
        _merge_ec_params(params, reported)
    if (
        layout_cache is not None
        and cache_keys is not None
        and not any(
            isinstance(v, dict) and v.get("unavailable") for v in params.values()
        )
    ):
        if split_entries is not None:
            for idx, entry in split_entries.items():
                if (key := cache_keys[idx]) is not None:
                    layout_cache.put(key, entry)
        elif single is not None and not any(
            _contains_list(body.get(k)) for k in GENERATE_MEDIA_OPTIONS
        ):
            modality, _, offsets = single
            with suppress(AttributeError, KeyError, TypeError, ValueError):
                extracted = _split_layout_entries(
                    body["token_ids"], offsets, modality, successful[0][2]
                )
                if extracted is not None:
                    for key, entry in zip(cache_keys, extracted, strict=True):
                        if key is not None:
                            layout_cache.put(key, entry)
    if route.consumer_zmq:
        params["ec_items"] = [{"transfer_id": tid} for tid in transfer_ids]
    return {
        **_strip_media_fields(body, token_ids, features),
        "ec_transfer_params": params,
    }


@dataclass
class _DemandPrepareResult:
    prepared: dict[str, Any]
    items_by_hash: dict[str, list[tuple[int, tuple[str, ...] | None]]]
    expected_layouts: dict[int, tuple[tuple[str, ...] | None, dict[str, Any]]]
    cold_indices: list[int]
    modality: str
    marker: int
    transfer_ids: list[str]


async def _try_prepare_demand_generate(
    body: dict[str, Any],
    route: _Route,
    markers: dict[str, int],
    request_id: str,
    layout_cache: _LayoutCache,
    cache_keys: list[tuple[str, ...] | None],
) -> _DemandPrepareResult | None:
    """Prepare a demand-EC handoff using cached layouts when any item hits."""
    if (single := _single_modality_offsets(body, markers)) is None:
        return None
    modality, marker, offsets = single

    entries_by_idx: dict[int, dict[str, Any]] = {}
    expected_layouts: dict[int, tuple[tuple[str, ...] | None, dict[str, Any]]] = {}
    cold_indices: list[int] = []
    for idx, key in enumerate(cache_keys):
        if key is not None and (entry := layout_cache.touch(key)) is not None:
            entries_by_idx[idx] = entry
            expected_layouts[idx] = (key, entry)
        else:
            cold_indices.append(idx)
    if not entries_by_idx:
        return None

    ec_params: dict[str, Any] = {}
    transfer_ids: list[str] = []
    if cold_indices:
        encoded, transfer_ids = await _encode_part_subset(
            body, cold_indices, route, marker, modality, request_id
        )
        parsed = (
            _validate_demand_fragments(encoded, route) if encoded is not None else None
        )
        if parsed is None:
            await _cancel_mooncake_ids(route.consumer_zmq, transfer_ids)
            return None
        cold_entries, ec_params, ec_items = parsed
        entries_by_idx.update(cold_entries)
        for idx, entry in cold_entries.items():
            expected_layouts[idx] = (cache_keys[idx], entry)
        if ec_items:
            ec_params["ec_items"] = ec_items

    token_ids, features, _ = _splice_entries(body["token_ids"], offsets, entries_by_idx)
    for idx in cold_indices:
        key, entry = expected_layouts[idx]
        if key is not None:
            layout_cache.put(key, entry)

    items_by_hash: dict[str, list[tuple[int, tuple[str, ...] | None]]] = {}
    for idx, (key, entry) in expected_layouts.items():
        for mm_hash in _fragment_ec_identifiers(entry):
            items_by_hash.setdefault(mm_hash, []).append((idx, key))

    prepared = _strip_media_fields(body, token_ids, features)
    # Always include ec_transfer_params (even {}) to select the EC consumer path.
    prepared["ec_transfer_params"] = ec_params
    return _DemandPrepareResult(
        prepared,
        items_by_hash,
        expected_layouts,
        cold_indices,
        modality,
        marker,
        transfer_ids,
    )


async def _encode_demand_misses(
    body: dict[str, Any],
    demand: _DemandPrepareResult,
    missing_hashes: list[str],
    route: _Route,
    request_id: str,
    layout_cache: _LayoutCache,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Encode missing hashes on E and return updated `ec_transfer_params`."""
    invalidation_keys: dict[int, list[tuple[str, ...]]] = {}
    seen_hashes: set[str] = set()
    for mm_hash in missing_hashes:
        if not (sources := demand.items_by_hash.get(mm_hash)):
            return None, []
        seen_hashes.add(mm_hash)
        invalidation_keys.setdefault(sources[0][0], []).extend(
            k for _, k in sources if k is not None
        )
    # On Mooncake push routes, a failed first attempt cancels its pushed
    # transfer_ids on the consumer; re-push cold items with fresh transfer_ids.
    if route.consumer_zmq:
        for idx in demand.cold_indices:
            if idx in invalidation_keys:
                continue
            cold_hashes = _fragment_ec_identifiers(demand.expected_layouts[idx][1])
            if cold_hashes and all(h in seen_hashes for h in cold_hashes):
                continue
            seen_hashes.update(cold_hashes)
            key = demand.expected_layouts[idx][0]
            invalidation_keys[idx] = [key] if key is not None else []

    encoded, new_tids = await _encode_part_subset(
        body,
        sorted(invalidation_keys),
        route,
        demand.marker,
        demand.modality,
        request_id,
    )
    parsed = _validate_demand_fragments(encoded, route) if encoded is not None else None
    if parsed is None:
        await _cancel_mooncake_ids(route.consumer_zmq, new_tids)
        return None, []
    retry_entries, retry_ec_params, retry_ec_items = parsed
    drifted = [
        idx
        for idx, entry in retry_entries.items()
        if entry != demand.expected_layouts[idx][1]
    ]
    if drifted:
        for key in dict.fromkeys(k for idx in drifted for k in invalidation_keys[idx]):
            layout_cache.pop(key, None)
        await _cancel_mooncake_ids(route.consumer_zmq, new_tids)
        return None, []
    merged = (
        {}
        if route.consumer_zmq
        else dict(demand.prepared.get("ec_transfer_params") or {})
    )
    merged.update(retry_ec_params)
    if route.consumer_zmq and retry_ec_items:
        merged["ec_items"] = retry_ec_items
    return merged, new_tids


async def _prepare_generate(
    body: dict,
    route: _Route,
    markers: dict[str, int],
    request_id: str,
    consumer_headers: dict[str, str],
    *,
    layout_cache: _LayoutCache | None = None,
    cache_keys: list[tuple[str, ...] | None] | None = None,
) -> dict:
    consumer_body = body
    if body.get("content_parts"):
        if body.get("features") is not None:
            raise HTTPException(400, "EPD proxy requires raw content_parts or features")
        if cache_keys is None and layout_cache is not None and not NO_REWRITE:
            cache_keys = _layout_cache_keys(body["content_parts"], body)
        handoff = await _encode_generate(
            body,
            route,
            markers,
            request_id,
            layout_cache=layout_cache if cache_keys is not None else None,
            cache_keys=cache_keys,
        )
        ec_params = handoff["ec_transfer_params"]
        needs_raw_media = any(
            isinstance(item, dict) and item.get("unavailable")
            for item in ec_params.values()
        )
        consumer_body = (
            {**body, "ec_transfer_params": ec_params}
            if NO_REWRITE or needs_raw_media
            else handoff
        )
        body = handoff
    if route.prefill:
        response = await _generate_stage(
            prefill_session,
            route.prefill.url,
            _prefill_payload(consumer_body),
            consumer_headers,
        )
        kv_params = response.get("kv_transfer_params")
        if (kv_params or {}).get("do_remote_prefill") is not True:
            raise HTTPException(502, "The prefill worker did not return KV parameters")
        body = {**body, "kv_transfer_params": kv_params}
        body.pop("ec_transfer_params", None)
        return body
    return consumer_body


async def _send_demand_attempt(
    prepared: dict[str, Any],
    route: _Route,
    headers: dict[str, str],
    consumer_headers: dict[str, str],
    stack: AsyncExitStack,
) -> tuple[str, Any]:
    """Send one demand-EC attempt to P/PD, peeking the first SSE event if streaming."""
    target_body, target_headers, allow_ec_retry = prepared, consumer_headers, True
    try:
        if route.prefill:
            async with prefill_session.post(
                route.prefill.url + GENERATE_PATH,
                json=_prefill_payload(prepared),
                headers=consumer_headers,
            ) as resp:
                raw = await resp.read()
                if resp.status != 200:
                    if missing := _extract_ec_unavailable(raw):
                        return "ec_unavailable", missing
                    return "error", None
                kv_params = json.loads(raw).get("kv_transfer_params")
            if (kv_params or {}).get("do_remote_prefill") is not True:
                return "error", None
            target_body = {
                k: v for k, v in prepared.items() if k != "ec_transfer_params"
            } | {"kv_transfer_params": kv_params}
            target_headers, allow_ec_retry = headers, False

        async with AsyncExitStack() as attempt_stack:
            upstream = await attempt_stack.enter_async_context(
                decode_session.post(
                    route.decode.url + GENERATE_PATH,
                    json=target_body,
                    headers=target_headers,
                )
            )
            if prepared.get("stream") and upstream.status == 200:
                peeked, err, ok = await _peek_sse_first_event(upstream.content)
                if ok:
                    stack.push_async_exit(attempt_stack.pop_all())
                    return "stream", (upstream, peeked)
                if allow_ec_retry and (missing := _extract_ec_unavailable(err)):
                    return "ec_unavailable", missing
                return "error", None
            content = await upstream.read()
    except Exception:
        return "error", None

    if upstream.status == 200:
        return "response", Response(content, 200, media_type="application/json")
    if allow_ec_retry and (missing := _extract_ec_unavailable(content)):
        return "ec_unavailable", missing
    return "error", None


async def _generate_upstream(
    body: dict,
    route: _Route,
    markers: dict[str, int],
    request_id: str,
    stack: AsyncExitStack,
    *,
    layout_cache: _LayoutCache | None = None,
) -> Response | tuple[aiohttp.ClientResponse, bytes]:
    def attempt_headers(suffix: str = "") -> tuple[dict[str, str], dict[str, str]]:
        hdrs = {"X-Request-Id": f"{request_id}{suffix}"}
        c_hdrs = dict(hdrs)
        if route.dp_rank is not None:
            c_hdrs["X-data-parallel-rank"] = str(route.dp_rank)
        return hdrs, c_hdrs

    # A retry needs fresh EC/KV handles; the original media or text prompt
    # can be replayed, but externally provided features may have expired.
    external_handoff = (
        body.get("features") is not None
        or body.get("ec_transfer_params")
        or body.get("kv_transfer_params")
    )
    cache_keys = (
        _layout_cache_keys(body["content_parts"], body)
        if layout_cache is not None
        and not external_handoff
        and not NO_REWRITE
        and body.get("content_parts")
        else None
    )
    demand_attempted = False
    if layout_cache is not None and cache_keys is not None:
        created_tids: list[str] = []
        succeeded = False
        try:
            demand = await _try_prepare_demand_generate(
                body, route, markers, request_id, layout_cache, cache_keys
            )
            if demand is not None:
                demand_attempted = True
                created_tids.extend(demand.transfer_ids)
                hdrs, c_hdrs = attempt_headers()
                kind, value = await _send_demand_attempt(
                    demand.prepared, route, hdrs, c_hdrs, stack
                )
                if kind == "ec_unavailable":
                    retry_params, retry_tids = await _encode_demand_misses(
                        body, demand, value, route, request_id, layout_cache
                    )
                    created_tids.extend(retry_tids)
                    if retry_params is not None:
                        hdrs, c_hdrs = attempt_headers(":r1")
                        kind, value = await _send_demand_attempt(
                            {**demand.prepared, "ec_transfer_params": retry_params},
                            route,
                            hdrs,
                            c_hdrs,
                            stack,
                        )
                if kind in ("response", "stream"):
                    succeeded = True
                    return value
                logger.warning(
                    "[%s] Demand EC failed before first token; falling back to E-first",
                    request_id,
                )
        except Exception:
            logger.warning(
                "[%s] Demand EC raised before first token; falling back to E-first",
                request_id,
                exc_info=True,
            )
        finally:
            if not succeeded:
                await _cancel_mooncake_ids(route.consumer_zmq, created_tids)

    retries = 0 if external_handoff else DECODE_RETRIES
    for attempt in range(retries + 1):
        suffix = (
            f":fb{attempt}" if demand_attempted else (f":a{attempt}" if attempt else "")
        )
        hdrs, c_hdrs = attempt_headers(suffix)
        prepared = await _prepare_generate(
            body,
            route,
            markers,
            request_id,
            c_hdrs,
            layout_cache=layout_cache,
            cache_keys=cache_keys,
        )
        upstream = await decode_session.post(
            route.decode.url + GENERATE_PATH,
            json=prepared,
            headers=hdrs if route.prefill else c_hdrs,
        )
        if body.get("stream") and upstream.status == 200:
            return await stack.enter_async_context(upstream), b""
        async with upstream:
            content = await upstream.read()
        if (
            not _is_retryable_decode_error(upstream.status, content)
            or attempt == retries
        ):
            return Response(content, upstream.status, media_type="application/json")
        logger.warning(
            "[%s] Generate decode failed before streaming; retrying", request_id
        )
    raise AssertionError("Generate decode exhausted retries without a response")


async def _forward_generate(
    request: Request,
    body: dict,
    route: _Route,
    markers: dict[str, int],
    request_id: str,
    *,
    layout_cache: _LayoutCache | None = None,
) -> Response:
    async with AsyncExitStack() as stack:
        work = _generate_upstream(
            body, route, markers, request_id, stack, layout_cache=layout_cache
        )
        upstream = (
            await _wait_for_upstream(request, work)
            if body.get("stream")
            else await work
        )
        if upstream is None:
            return Response(status_code=499)
        if isinstance(upstream, Response):
            return upstream
        resp, first_chunk = upstream
        return DecodeStreamingResponse(
            resp.content.iter_any(), stack.pop_all(), first_chunk
        )


@app.post(GENERATE_PATH)
async def generate(request: Request):
    body = await _read_generate_body(request)
    req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
    index = random.randrange(len(app.state.d_urls))
    dp_size = app.state.ec_consumer_dp_size
    rank = next(app.state.replica_counter) % dp_size if dp_size > 1 else None
    ec_index = index * dp_size + (rank or 0)
    route = _Route(
        encoder_urls=app.state.e_urls,
        prefill=InstanceRecord(InstanceRole.PREFILL, p_url) if p_url else None,
        decode=InstanceRecord(InstanceRole.DECODE, app.state.d_urls[index]),
        consumer_zmq=app.state.d_ec_urls[ec_index] if app.state.d_ec_urls else None,
        dp_rank=rank,
    )
    return await _forward_generate(
        request,
        body,
        route,
        app.state.media_fanout_token_ids,
        req_id,
        layout_cache=app.state.layout_cache if app.state.enable_demand_ec else None,
    )


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        req_data = msgspec.json.decode(await request.body())
        req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        enable_slicing = app.state.enable_per_video_kwargs_slicing
        _validate_proxy_request(req_data, enable_slicing)

        e_urls = app.state.e_urls  # we want the full list for fan-out
        p_url = random.choice(app.state.p_urls) if app.state.p_urls else None
        decode_index = random.randrange(len(app.state.d_urls))
        d_url = app.state.d_urls[decode_index]
        dp_size = app.state.ec_consumer_dp_size
        # Round-robin the replica, then name it to both halves: the decoder
        # honours the rank header instead of its own balancer, and the encoder
        # pushes to that replica's control channel. Choosing once here means a
        # decode retry re-encodes to the same replica.
        dp_rank = next(app.state.replica_counter) % dp_size if dp_size > 1 else None
        ec_index = decode_index * dp_size + (dp_rank or 0)
        consumer_zmq = app.state.d_ec_urls[ec_index] if app.state.d_ec_urls else None

        is_streaming = req_data.get("stream", False)

        if is_streaming:
            return await start_streaming(
                request,
                req_data,
                req_id,
                e_urls,
                p_url,
                d_url,
                consumer_zmq,
                dp_rank,
                enable_per_video_kwargs_slicing=enable_slicing,
            )
        return await forward_non_stream(
            req_data,
            req_id,
            e_urls,
            p_url,
            d_url,
            consumer_zmq,
            dp_rank,
            enable_per_video_kwargs_slicing=enable_slicing,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Error in chat_completions endpoint: %s", str(e))
        raise HTTPException(
            status_code=500, detail=f"Request processing error: {str(e)}"
        ) from e


@app.get("/v1/models")
async def list_models():
    async with decode_session.get(f"{app.state.d_urls[0]}/v1/models") as resp:
        resp.raise_for_status()
        return await resp.json()


@app.get("/health")
async def health_check():
    async def healthy(urls):
        if not urls:
            return "empty"
        for u in urls:
            try:
                async with encode_session.get(f"{u}/health") as resp:
                    resp.raise_for_status()
            except Exception:
                return "unhealthy"
        return "healthy"

    e_status, p_status, d_status = await asyncio.gather(
        healthy(app.state.e_urls), healthy(app.state.p_urls), healthy(app.state.d_urls)
    )

    overall_healthy = all(
        status != "unhealthy" for status in (e_status, p_status, d_status)
    )

    status_code = 200 if overall_healthy else 503

    return JSONResponse(
        {
            "proxy": "healthy",
            "encode_cluster": e_status,
            "prefill_cluster": p_status,
            "decode_cluster": d_status,
        },
        status_code=status_code,
    )


###############################################################################
# Profiler fan-out
###############################################################################


async def _post_if_available(target: InstanceRecord, cmd: str, payload: dict):
    session = {
        InstanceRole.ENCODE: encode_session,
        InstanceRole.PREFILL: prefill_session,
    }.get(target.role, decode_session)
    assert session is not None
    headers = {"Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', '')}"}
    url = f"{target.url}/{cmd}_profile"
    async with session.post(url, json=payload, headers=headers) as resp:
        if resp.status == 404:
            return None
        resp.raise_for_status()
        if not 200 <= resp.status < 300:
            raise aiohttp.ClientError(f"Unexpected profiling status {resp.status}")
        # vLLM returns an empty 200. Reserve None for disabled endpoints.
        body = await resp.read()
        if not body.strip():
            return {}
        try:
            data = msgspec.json.decode(body)
        except msgspec.DecodeError:
            logger.warning("Non-JSON profiling response from %s", url)
            return {}
        return {} if data is None else data


def _register_profile_routes(app: FastAPI, registry: InstanceRegistry | None = None):
    lock = asyncio.Lock()
    # Remember successful starts even when another worker fails.
    active: dict[InstanceRole, InstanceRecord] = {}
    unreachable: set[str] = set()

    def select_targets() -> list[InstanceRecord]:
        if registry is not None:
            return [
                random.choice(records)
                for role in InstanceRole
                if (records := registry.instances(role))
            ]
        pools = {
            InstanceRole.ENCODE: app.state.e_urls,
            InstanceRole.PREFILL: app.state.p_urls,
            InstanceRole.DECODE: app.state.d_urls,
        }
        return [
            InstanceRecord(role, random.choice(urls))
            for role, urls in pools.items()
            if urls
        ]

    async def fan_out(cmd: str, targets: list[InstanceRecord], payload: dict):
        results = await asyncio.gather(
            *(_post_if_available(target, cmd, payload) for target in targets),
            return_exceptions=True,
        )
        response: dict[str, Any] = {}
        if registry is None:
            response = {"encode": None, "prefill": None, "decode": None}
        unreachable.clear()
        failed = []
        for target, result in zip(targets, results, strict=True):
            role = target.role
            if isinstance(result, BaseException):
                logger.warning(
                    "Failed to %s profiling on %s: %s", cmd, target.url, result
                )
                if cmd == "stop" and isinstance(
                    result,
                    (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError),
                ):
                    unreachable.add(target.url)
                failed.append(role.value)
                continue
            if cmd == "start":
                if result is not None:
                    active[role] = target
            else:
                del active[role]
                if result is None:
                    failed.append(role.value)
            response[role.value] = result
        if failed:
            raise HTTPException(
                502, f"Failed to {cmd} profiling on {', '.join(failed)}"
            )
        return response

    @app.post("/start_profile")
    async def start_profile(payload: dict | None = None):
        async with lock:
            # A worker may be unregistered after the last failed stop.
            if registry is not None and unreachable:
                for role, target in list(active.items()):
                    url = target.url
                    if url in unreachable and not registry.is_registered(url):
                        del active[role]
            if active:
                raise HTTPException(409, "Stop the previous profiling session first")
            targets = select_targets()
            if not targets:
                raise HTTPException(503, "No profiling targets available")
            response = await fan_out("start", targets, payload or {})
            if not active:
                raise HTTPException(
                    503, "Profiling endpoints are disabled on all targets"
                )
            return response

    @app.post("/stop_profile")
    async def stop_profile(payload: dict | None = None):
        async with lock:
            return await fan_out("stop", list(active.values()), payload or {})


_register_profile_routes(app)


def build_app(config: EPDProxyConfig | None = None) -> FastAPI:
    config = config or EPDProxyConfig()
    registry = InstanceRegistry(
        probe_interval=config.probe_interval,
        probe_timeout=config.probe_timeout,
        fail_threshold=config.fail_threshold,
        evicted_ttl=config.evicted_ttl,
    )
    proxy = EPDProxy(registry)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await on_startup()
        try:
            registry.start_probing()
            yield
        finally:
            await registry.stop_probing()
            await on_shutdown()

    app = FastAPI(lifespan=lifespan)
    app.state.proxy = proxy
    app.state.registry = registry
    app.state.layout_cache = _LayoutCache(config.layout_cache_size)

    @app.get("/instances")
    async def list_instances():
        return registry.status()

    @app.post("/instances", dependencies=[Depends(require_admin_key)])
    async def register_instance(body: InstanceRegistration):
        if body.ec_zmq_addrs and body.role not in (
            InstanceRole.PREFILL,
            InstanceRole.PREFILL_DECODE,
        ):
            raise HTTPException(400, "Only EC consumers accept Mooncake addresses")
        try:
            created = registry.register(
                InstanceRecord(
                    body.role,
                    str(body.url).rstrip("/"),
                    body.ec_zmq_addrs,
                    body.dp_size,
                )
            )
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        return {"registered": created}

    @app.delete("/instances", dependencies=[Depends(require_admin_key)])
    async def unregister_instance(url: AnyHttpUrl):
        return {"removed": registry.unregister(str(url).rstrip("/"))}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        req_data = msgspec.json.decode(await request.body())
        req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        enable_slicing = config.enable_per_video_kwargs_slicing
        _validate_proxy_request(req_data, enable_slicing)
        route = proxy.route(len(extract_mm_items(req_data)))
        args = (
            req_data,
            req_id,
            route.encoder_urls,
            route.prefill.url if route.prefill else None,
            route.decode.url,
            route.consumer_zmq,
        )
        ranks = {
            "dp_rank": route.dp_rank if route.prefill is None else None,
            "prefill_dp_rank": route.dp_rank if route.prefill is not None else None,
        }
        if req_data.get("stream", False):
            return await start_streaming(
                request,
                *args,
                **ranks,
                enable_per_video_kwargs_slicing=enable_slicing,
            )
        return await forward_non_stream(
            *args,
            **ranks,
            enable_per_video_kwargs_slicing=enable_slicing,
        )

    @app.post(GENERATE_PATH)
    async def generate(request: Request):
        body = await _read_generate_body(request)
        req_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        route = proxy.route(len(body.get("content_parts") or ()))
        return await _forward_generate(
            request,
            body,
            route,
            config.media_fanout_token_ids,
            req_id,
            layout_cache=app.state.layout_cache if config.enable_demand_ec else None,
        )

    @app.get("/v1/models")
    async def list_models():
        decode = registry.pick(InstanceRole.PREFILL_DECODE) or registry.pick(
            InstanceRole.DECODE
        )
        if decode is None:
            raise HTTPException(
                status_code=503, detail="No decode instance is registered"
            )
        async with decode_session.get(f"{decode.url}/v1/models") as resp:
            resp.raise_for_status()
            return await resp.json()

    @app.get("/health")
    async def health():
        status = registry.status()
        # An empty roster is not unhealthy: the proxy is meant to come up
        # before anything registers with it.
        return JSONResponse({"proxy": "healthy", "instances": status})

    _register_profile_routes(app, registry)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    for modality in ("image", "audio", "video"):
        parser.add_argument(
            f"--{modality}-fanout-token-id",
            type=int,
            help=(
                f"Opt into Generate fan-out for {modality} using this unexpanded "
                "marker ID. The served model must expand these items independently."
            ),
        )
    parser.add_argument(
        "--dynamic-registration",
        action="store_true",
        help="Enable launcher-managed HTTP registration for E+PD or E+P+D.",
    )
    parser.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL)
    parser.add_argument("--probe-timeout", type=float, default=DEFAULT_PROBE_TIMEOUT)
    parser.add_argument("--fail-threshold", type=int, default=DEFAULT_FAIL_THRESHOLD)
    parser.add_argument("--evicted-ttl", type=float, default=DEFAULT_EVICTED_TTL)
    parser.add_argument(
        "--log-requests",
        action="store_true",
        help=(
            "Log every request in and out, and raise the log level to DEBUG. "
            "Off by default: the proxy is on the request path."
        ),
    )
    parser.add_argument(
        "--no-rewrite",
        action="store_true",
        help="Forward images to the decoder unchanged (for stage-timing A/B).",
    )
    parser.add_argument(
        "--enable-demand-ec",
        action="store_true",
        help=(
            "Skip E on repeated media for /inference/v1/generate by caching "
            "per-item layouts and retrying missing hashes on ec_unavailable."
        ),
    )
    parser.add_argument(
        "--layout-cache-size",
        type=int,
        default=DEFAULT_LAYOUT_CACHE_SIZE,
        help="Maximum number of per-item media layouts cached for --enable-demand-ec.",
    )
    parser.add_argument(
        "--enable-per-video-kwargs-slicing",
        action="store_true",
        help=(
            "Opt in to processor-side slicing of request-level per-video kwargs. "
            "Requests without overrides follow the existing trust policy. Only enable "
            "with updated encoders and compatible consumer hashing. "
            "For videos with audio, put "
            "per-video lists in mm_processor_kwargs.videos_kwargs. Off by default."
        ),
    )
    parser.add_argument(
        "--encode-servers-urls",
        default="",
        help='Comma-separated encode URLs ("http://e1:8001,http://e2:8001")',
    )
    parser.add_argument(
        "--prefill-servers-urls",
        default="none",
        help=(
            'Comma-separated prefill URLs ("http://p1:8003,http://p2:8004") '
            'to enable E->P->D, set "disable" or "none" to enable E->PD'
        ),
    )
    parser.add_argument(
        "--decode-servers-urls",
        default="",
        help='Comma-separated decode URLs ("http://d1:8005,http://d2:8006")',
    )
    parser.add_argument(
        "--decode-retries",
        type=int,
        default=1,
        help=(
            "Re-encode and re-send when decode returns HTTP 500 or 503 "
            "ec_unavailable before streaming starts. 0 disables."
        ),
    )
    parser.add_argument(
        "--ec-consumer-zmq-addrs",
        default="",
        help=(
            "Comma-separated Mooncake EC consumer control addresses, aligned "
            "with --decode-servers-urls. Required for Mooncake EC consumers and "
            "supported only in E+PD mode. With --ec-consumer-dp-size > 1, list "
            "each server's replicas consecutively: s0r0,s0r1,s1r0,s1r1."
        ),
    )
    parser.add_argument(
        "--ec-consumer-dp-size",
        type=int,
        default=1,
        help=(
            "Data-parallel replicas per EC consumer. The proxy picks a replica "
            "round-robin and names it to both halves of the request, because an "
            "encoder push has to land where the request will run."
        ),
    )

    args = parser.parse_args()
    media_fanout_token_ids = {
        modality: marker
        for modality in ("image", "audio", "video")
        if (marker := getattr(args, f"{modality}_fanout_token_id")) is not None
    }
    app.state.media_fanout_token_ids = media_fanout_token_ids
    if args.fail_threshold < 1:
        parser.error("--fail-threshold must be at least 1")
    if args.layout_cache_size < 1:
        parser.error("--layout-cache-size must be at least 1")
    if args.enable_demand_ec and not media_fanout_token_ids:
        logger.warning(
            "--enable-demand-ec has no effect without at least one "
            "--<modality>-fanout-token-id"
        )
    if args.log_requests:
        logging.getLogger().setLevel(logging.DEBUG)
        app.middleware("http")(log_requests)
    NO_REWRITE = args.no_rewrite
    DECODE_RETRIES = max(0, args.decode_retries)
    if args.dynamic_registration:
        if not os.getenv("ADMIN_API_KEY"):
            parser.error("--dynamic-registration requires ADMIN_API_KEY")
        if (
            args.encode_servers_urls
            or args.prefill_servers_urls.lower() not in ("disable", "none", "")
            or args.decode_servers_urls
            or args.ec_consumer_zmq_addrs
        ):
            parser.error(
                "With --dynamic-registration, instances register through /instances"
            )
        app = build_app(
            EPDProxyConfig(
                probe_interval=args.probe_interval,
                probe_timeout=args.probe_timeout,
                fail_threshold=args.fail_threshold,
                evicted_ttl=args.evicted_ttl,
                media_fanout_token_ids=media_fanout_token_ids,
                enable_per_video_kwargs_slicing=args.enable_per_video_kwargs_slicing,
                enable_demand_ec=args.enable_demand_ec,
                layout_cache_size=args.layout_cache_size,
            )
        )
        if args.log_requests:
            app.middleware("http")(log_requests)
    else:
        if not args.encode_servers_urls or not args.decode_servers_urls:
            parser.error(
                "Static routing requires --encode-servers-urls "
                "and --decode-servers-urls"
            )
        app.state.enable_per_video_kwargs_slicing = args.enable_per_video_kwargs_slicing
        app.state.enable_demand_ec = args.enable_demand_ec
        app.state.layout_cache = _LayoutCache(args.layout_cache_size)
        app.state.e_urls = [
            u.strip() for u in args.encode_servers_urls.split(",") if u.strip()
        ]
        app.state.d_urls = [
            u.strip() for u in args.decode_servers_urls.split(",") if u.strip()
        ]
        app.state.d_ec_urls = [
            u.strip() for u in args.ec_consumer_zmq_addrs.split(",") if u.strip()
        ]
        if args.ec_consumer_dp_size < 1:
            parser.error("--ec-consumer-dp-size must be at least 1")
        app.state.ec_consumer_dp_size = args.ec_consumer_dp_size
        app.state.replica_counter = itertools.count()
        expected = len(app.state.d_urls) * args.ec_consumer_dp_size
        if app.state.d_ec_urls and len(app.state.d_ec_urls) != expected:
            parser.error(
                "--ec-consumer-zmq-addrs must contain one address per consumer "
                f"replica: expected {expected} "
                f"({len(app.state.d_urls)} servers x "
                f"{args.ec_consumer_dp_size} replicas), "
                f"got {len(app.state.d_ec_urls)}"
            )
        # handle prefill instances
        if args.prefill_servers_urls.lower() in ("disable", "none", ""):
            app.state.p_urls = []
            logger.info("Disaggregated prefill disabled. Running E + PD...")
        else:
            app.state.p_urls = [
                u.strip() for u in args.prefill_servers_urls.split(",") if u.strip()
            ]
            logger.info("Disaggregated prefill phase is enabled. Running E + P + D...")
        try:
            validate_ec_consumer_routing(app.state.p_urls, app.state.d_ec_urls)
        except ValueError as exc:
            parser.error(str(exc))

        logger.info("Proxy listening on %s:%s", args.host, args.port)
        logger.info("Encode servers: %s", app.state.e_urls)
        logger.info("Prefill instances %s", app.state.p_urls)
        logger.info("Decode servers: %s", app.state.d_urls)
        if app.state.ec_consumer_dp_size > 1:
            logger.info(
                "EC consumer replicas per server: %d (control addresses: %s)",
                app.state.ec_consumer_dp_size,
                app.state.d_ec_urls,
            )

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        loop="uvloop",
        access_log=True,
    )
