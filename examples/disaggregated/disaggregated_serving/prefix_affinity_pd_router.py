# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-Affinity & Zero-Downtime Hot-Reload Router for Disaggregated Serving.

Supports both NIXL PD-disaggregated (`mode: "pd"`, e.g. 3P1D / 2P2D) and
co-located multi-instance (`mode: "standalone"`) topologies behind a single
OpenAI-compatible `/v1/chat/completions` and `/v1/completions` gateway:

1. Prompt-Order & Tools-Aware O(1) Prefix-Affinity + Bounded-Load Balancing:
   - Hashes leading `system`/`developer` instructions + `tools` schema
     signatures in chat-template render order so even short first-turn agent
     prompts hit warm 20K-30K tool-schema KV caches, while 256K RAG prompts
     hash leading message blocks.
   - Seen prefixes route back to the warm backend holding their cached KV
     blocks whenever `active <= min_active + max_affinity_skew`.
2. In-Memory Atomic Config Hot-Reload:
   - Watches `--config` file `mtime` and atomically swaps active backend pools
     and gateway policies (`thinking_policy`, `stream_usage_policy`) in 0.25s
     without restarting the router process or dropping in-flight streams.
3. Public-Network Long-Context & Agentic Gateway Policies:
   - Transparent `Content-Encoding: gzip / x-gzip / deflate` request-body
     decompression with strict `max_request_bytes` bomb protection.
   - Binary fast-path JSON decoding and upstream serialization via `msgspec`
     (or `orjson`, with stdlib `json` fallback), extended Keep-Alive (75s),
     and POSIX `SO_REUSEPORT` listener support.
   - Optional `thinking_policy` (`passthrough` | `default_off` | `force_off`)
     and `stream_usage_policy` (`passthrough` | `default_on` | `force_on`) so
     streaming proxies receive final `usage` chunks without client changes.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict, deque
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit
import uuid
import zlib

import aiohttp
from aiohttp import web

try:
    import msgspec

    def _json_loads(data: bytes | str):
        return msgspec.json.decode(data)

    def _json_dumps_bytes(obj) -> bytes:
        return msgspec.json.encode(obj)

    JSON_BACKEND = "msgspec"
except ImportError:
    try:
        import orjson  # type: ignore[no-redef]

        def _json_loads(data: bytes | str):
            return orjson.loads(data)

        def _json_dumps_bytes(obj) -> bytes:
            return orjson.dumps(obj)

        JSON_BACKEND = "orjson"
    except ImportError:

        def _json_loads(data: bytes | str):
            return json.loads(data)

        def _json_dumps_bytes(obj) -> bytes:
            return json.dumps(obj, separators=(",", ":")).encode("utf-8")

        JSON_BACKEND = "stdlib"

INTERNAL_REQUEST_FIELDS = frozenset({
    "kv_transfer_params",
    "bootstrap_host",
    "bootstrap_port",
    "bootstrap_room",
    "routed_dp_rank",
    "disagg_prefill_dp_rank",
    "session_id",
    "session_params",
    "rid",
})
SUPPORTED_ENCODINGS = ("identity", "gzip", "x-gzip", "deflate")
VALID_THINKING_POLICIES = ("passthrough", "default_off", "force_off")
VALID_STREAM_USAGE_POLICIES = ("passthrough", "default_on", "force_on")


def apply_thinking_policy(
    payload: dict,
    headers,
    policy: str,
) -> tuple[object, bool | None]:
    """Apply gateway thinking policy on `/v1/chat/completions` requests."""
    caller_effort = payload.get("reasoning_effort")
    ctk_orig = payload.get("chat_template_kwargs")
    caller_ctk = dict(ctk_orig) if isinstance(ctk_orig, dict) else {}
    caller_explicit_think = (
        (caller_effort is not None and caller_effort != "none")
        or caller_ctk.get("thinking") is True
        or caller_ctk.get("enable_thinking") is True
        or caller_ctk.get("reasoning_effort") not in (None, "none")
    )
    hdr_on = headers.get("X-Enable-Thinking", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    hdr_off = headers.get("X-Disable-Thinking", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    should_disable = False
    if hdr_off:
        should_disable = True
    elif hdr_on or policy == "passthrough":
        should_disable = False
    elif policy == "force_off":
        should_disable = True
    elif policy == "default_off":
        should_disable = not caller_explicit_think

    if should_disable:
        payload["reasoning_effort"] = "none"
        caller_ctk["thinking"] = False
        caller_ctk["enable_thinking"] = False
        caller_ctk.pop("reasoning_effort", None)
        payload["chat_template_kwargs"] = caller_ctk
        return caller_effort, False
    return caller_effort, (True if caller_explicit_think else None)


def apply_stream_usage_policy(payload: dict, headers, policy: str) -> bool:
    """Auto-inject `stream_options.include_usage=True` on streaming requests."""
    if payload.get("stream") is not True:
        return False
    hdr_off = headers.get("X-Disable-Stream-Usage", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    hdr_on = headers.get("X-Enable-Stream-Usage", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if hdr_off:
        return False

    so_orig = payload.get("stream_options")
    if so_orig is not None and not isinstance(so_orig, dict):
        return False
    caller_so = dict(so_orig) if isinstance(so_orig, dict) else {}
    caller_inc = caller_so.get("include_usage")

    should_inject = False
    if hdr_on or policy == "force_on":
        should_inject = caller_inc is not True
    elif policy == "default_on":
        should_inject = caller_inc is None

    if should_inject:
        caller_so["include_usage"] = True
        payload["stream_options"] = caller_so
        return True
    return False


class PayloadTooLargeError(ValueError):
    """Raised when a compressed request body expands beyond max_request_bytes."""


class UnsupportedEncodingError(ValueError):
    """Raised when Content-Encoding specifies an unsupported codec."""


def decode_request_body(
    raw_body: bytes,
    content_encoding: str,
    max_bytes: int,
) -> tuple[bytes, bool]:
    """Decode optional Content-Encoding (gzip / x-gzip / deflate) with max_bytes cap.

    Compatible with both aiohttp versions that auto-decompress gzip/deflate via
    DeflateBuffer inside `request.read()` and raw compressed byte streams.
    """
    enc = content_encoding.strip().lower()
    if not enc or enc == "identity":
        if len(raw_body) > max_bytes:
            raise PayloadTooLargeError("raw body exceeds max_request_bytes")
        return raw_body, False

    if enc in ("gzip", "x-gzip", "deflate"):
        if len(raw_body) > max_bytes:
            raise PayloadTooLargeError("decompressed body exceeds max_request_bytes")
        stripped = raw_body.lstrip()
        if stripped.startswith(b"{") and not raw_body.startswith(b"\x1f\x8b"):
            return raw_body, True
        if enc in ("gzip", "x-gzip"):
            decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = decomp.decompress(raw_body, max_bytes + 1)
            if decomp.unconsumed_tail or len(out) > max_bytes:
                raise PayloadTooLargeError(
                    "decompressed gzip body exceeds max_request_bytes"
                )
            tail = decomp.flush()
        else:
            try:
                decomp = zlib.decompressobj(zlib.MAX_WBITS)
                out = decomp.decompress(raw_body, max_bytes + 1)
                if decomp.unconsumed_tail or len(out) > max_bytes:
                    raise PayloadTooLargeError(
                        "decompressed deflate body exceeds max_request_bytes"
                    )
                tail = decomp.flush()
            except zlib.error:
                decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                out = decomp.decompress(raw_body, max_bytes + 1)
                if decomp.unconsumed_tail or len(out) > max_bytes:
                    raise PayloadTooLargeError(
                        "decompressed deflate body exceeds max_request_bytes"
                    )
                tail = decomp.flush()
        if len(out) + len(tail) > max_bytes:
            raise PayloadTooLargeError("decompressed body exceeds max_request_bytes")
        return (out + tail if tail else out), True

    raise UnsupportedEncodingError(f"Unsupported Content-Encoding: {enc}")


def _extract_tools_signature(tools: object) -> str:
    """Fast O(1) structural fingerprint of OpenAI `tools` definitions."""
    if not isinstance(tools, list) or not tools:
        return ""
    parts: list[str] = [f"n={len(tools)}"]
    for item in tools[:48]:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            desc = fn.get("description", "")
            params = fn.get("parameters")
            p_len = (
                len(params.get("properties", {}))
                if isinstance(params, dict)
                and isinstance(params.get("properties"), dict)
                else 0
            )
            if isinstance(name, str):
                d_str = desc if isinstance(desc, str) else ""
                parts.append(f"{name}:{len(d_str)}:{p_len}:{d_str[:48]}")
        elif isinstance(item.get("name"), str):
            parts.append(str(item["name"]))
    return "|".join(parts) if len(parts) > 1 else ""


def extract_prefix_affinity_key(payload: dict, headers) -> str | None:
    """Compute an O(1) SHA-256 fingerprint of the request's leading KV blocks."""
    sess = headers.get("X-Session-Id", "").strip()
    if sess and len(sess) <= 256:
        digest = hashlib.sha256(sess.encode("utf-8", "replace")).hexdigest()[:24]
        return f"sess:{digest}"

    if "prompt" in payload:
        pr = payload.get("prompt")
        if isinstance(pr, list) and len(pr) >= 128 and isinstance(pr[0], int):
            raw = ",".join(str(x) for x in pr[:512]).encode("ascii")
            return "tok:" + hashlib.sha256(raw).hexdigest()[:24]
        if isinstance(pr, str) and len(pr) >= 512:
            raw = pr[:2048].encode("utf-8", "replace")
            return "str:" + hashlib.sha256(raw).hexdigest()[:24]

    tool_sig = _extract_tools_signature(payload.get("tools"))
    msgs = payload.get("messages")
    if isinstance(msgs, list) and msgs:
        sys_acc: list[str] = []
        sys_chars = 0
        idx = 0
        while idx < len(msgs) and idx < 4:
            msg = msgs[idx]
            if not isinstance(msg, dict) or msg.get("role") not in (
                "system",
                "developer",
            ):
                break
            content = msg.get("content")
            if isinstance(content, str) and sys_chars < 2048:
                chunk = content[: 2048 - sys_chars]
                sys_acc.append(chunk)
                sys_chars += len(chunk)
            elif isinstance(content, list):
                for part in content:
                    if (
                        isinstance(part, dict)
                        and isinstance(part.get("text"), str)
                        and sys_chars < 2048
                    ):
                        chunk = part["text"][: 2048 - sys_chars]
                        sys_acc.append(chunk)
                        sys_chars += len(chunk)
            idx += 1

        if tool_sig:
            sys_head = "".join(sys_acc)
            combined = f"{sys_head}\x00{tool_sig}"
            digest = hashlib.sha256(
                combined.encode("utf-8", "replace")
            ).hexdigest()[:24]
            return f"tool:{digest}"

        acc = list(sys_acc)
        total_chars = sys_chars
        for msg in msgs[idx:4]:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                chunk = content[: 2048 - total_chars]
                acc.append(chunk)
                total_chars += len(chunk)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chunk = part["text"][: 2048 - total_chars]
                        acc.append(chunk)
                        total_chars += len(chunk)
            if total_chars >= 2048:
                break
        joined = "".join(acc)
        if len(joined) >= 512:
            raw = joined[:2048].encode("utf-8", "replace")
            return "msg:" + hashlib.sha256(raw).hexdigest()[:24]
    elif tool_sig:
        digest = hashlib.sha256(tool_sig.encode("utf-8", "replace")).hexdigest()[:24]
        return f"tool:{digest}"
    return None


def _validate_backend_list(
    backends: list,
    seen_ids: set[str],
    seen_urls: set[str],
    label: str,
) -> None:
    if not isinstance(backends, list) or not backends:
        raise ValueError(f"{label} must be a nonempty array.")
    for backend in backends:
        identity = backend.get("id", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", identity) or identity in seen_ids:
            raise ValueError(f"Backend IDs must be unique simple names: {identity}")
        base_url = str(backend.get("base_url", "")).rstrip("/")
        endpoint = urlsplit(base_url)
        if (
            endpoint.scheme not in ("http", "https")
            or not endpoint.hostname
            or "@" in endpoint.netloc
            or endpoint.query
            or endpoint.fragment
            or endpoint.path != "/v1"
            or not endpoint.port
        ):
            raise ValueError(
                f"Backend base_url must be an HTTP(S) /v1 endpoint: {base_url}"
            )
        if base_url in seen_urls:
            raise ValueError(f"Duplicate backend base_url: {base_url}")
        seen_ids.add(identity)
        seen_urls.add(base_url)


def validate_config(config: dict) -> str:
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object.")
    if not isinstance(config.get("model"), str) or not config["model"]:
        raise ValueError("model must be a nonempty string.")
    if not 1 <= float(config.get("request_timeout_s", 600)) <= 14400:
        raise ValueError("request_timeout_s must be within 1..14400.")
    tp = str(config.get("thinking_policy", "passthrough"))
    if tp not in VALID_THINKING_POLICIES:
        raise ValueError(f"thinking_policy must be one of {VALID_THINKING_POLICIES}")
    sup = str(config.get("stream_usage_policy", "default_on"))
    if sup not in VALID_STREAM_USAGE_POLICIES:
        raise ValueError(
            f"stream_usage_policy must be one of {VALID_STREAM_USAGE_POLICIES}"
        )

    mode = str(
        config.get("mode")
        or ("standalone" if "standalone_backends" in config else "pd")
    )
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    if mode == "standalone":
        _validate_backend_list(
            config.get("standalone_backends", []),
            seen_ids,
            seen_urls,
            "standalone_backends",
        )
    elif mode == "pd":
        _validate_backend_list(
            config.get("prefill_backends", []),
            seen_ids,
            seen_urls,
            "prefill_backends",
        )
        _validate_backend_list(
            config.get("decode_backends", []),
            seen_ids,
            seen_urls,
            "decode_backends",
        )
    else:
        raise ValueError(f"Unsupported router mode: {mode}")
    return mode


class UpstreamFailure(Exception):
    def __init__(
        self,
        stage: str,
        status: int = 502,
        reason: str = "upstream_failure",
    ):
        super().__init__(f"{stage}:{status}:{reason}")
        self.stage = stage
        self.status = status
        self.reason = reason


class PrefixAffinityRouter:
    def __init__(
        self,
        config: dict,
        mode: str,
        config_path: Path | None = None,
    ):
        self.config = config
        self.mode = mode
        self.config_path = config_path
        self._last_reload_check = 0.0
        self._last_mtime_ns = self._stat_mtime_ns()
        self.reload_count = 0
        self.max_request_bytes = int(config.get("max_request_bytes", 32 * 1024 * 1024))
        self.thinking_policy = str(config.get("thinking_policy", "passthrough"))
        self.thinking_disabled_requests = 0
        self.stream_usage_policy = str(config.get("stream_usage_policy", "default_on"))
        self.stream_usage_injected_requests = 0
        self.prefix_affinity = bool(config.get("prefix_affinity", True))
        self.max_affinity_skew = int(config.get("max_affinity_skew", 220))
        self.affinity_cache_size = int(config.get("affinity_cache_size", 4096))
        self.seen_prefixes: OrderedDict[str, dict[str, str]] = OrderedDict()
        self.affinity_hits = 0
        self.affinity_misses = 0
        self.compressed_requests = 0

        if mode == "standalone":
            self.pools = {"standalone": list(config["standalone_backends"])}
        else:
            self.pools = {
                "prefill": list(config["prefill_backends"]),
                "decode": list(config["decode_backends"]),
            }
        self.by_id = {b["id"]: b for bs in self.pools.values() for b in bs}
        self.counts = {
            b["id"]: {
                "role": role,
                "active": 0,
                "requests": 0,
                "submitted": 0,
                "completed": 0,
                "errors": 0,
                "cancelled": 0,
            }
            for role, bs in self.pools.items()
            for b in bs
        }
        self.lock = asyncio.Lock()
        self.recent: deque[dict] = deque(
            maxlen=int(config.get("recent_timings_limit", 200))
        )
        self.possibly_unconsumed_prefills = 0
        self.client: aiohttp.ClientSession | None = None

    def _stat_mtime_ns(self) -> int | None:
        if self.config_path is None:
            return None
        try:
            return self.config_path.stat().st_mtime_ns
        except OSError:
            return None

    def _maybe_reload_config_locked(self, force: bool = False) -> None:
        if self.config_path is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_reload_check) < 0.25:
            return
        self._last_reload_check = now
        mtime_ns = self._stat_mtime_ns()
        if mtime_ns is None or mtime_ns == self._last_mtime_ns:
            return
        try:
            new_cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            new_mode = validate_config(new_cfg)
        except Exception:
            return
        self._last_mtime_ns = mtime_ns
        self.config = new_cfg
        self.mode = new_mode
        self.max_request_bytes = int(new_cfg.get("max_request_bytes", 32 * 1024 * 1024))
        self.thinking_policy = str(new_cfg.get("thinking_policy", "passthrough"))
        self.stream_usage_policy = str(
            new_cfg.get("stream_usage_policy", "default_on")
        )
        self.prefix_affinity = bool(new_cfg.get("prefix_affinity", True))
        self.max_affinity_skew = int(new_cfg.get("max_affinity_skew", 220))
        self.affinity_cache_size = int(new_cfg.get("affinity_cache_size", 4096))
        if new_mode == "standalone":
            self.pools = {"standalone": list(new_cfg["standalone_backends"])}
        else:
            self.pools = {
                "prefill": list(new_cfg["prefill_backends"]),
                "decode": list(new_cfg["decode_backends"]),
            }
        for role, bs in self.pools.items():
            for b in bs:
                bid = b["id"]
                self.by_id[bid] = b
                if bid not in self.counts:
                    self.counts[bid] = {
                        "role": role,
                        "active": 0,
                        "requests": 0,
                        "submitted": 0,
                        "completed": 0,
                        "errors": 0,
                        "cancelled": 0,
                    }
                else:
                    self.counts[bid]["role"] = role
        self.reload_count += 1

    async def start(self, _app: web.Application):
        timeout = float(self.config.get("request_timeout_s", 600))
        self.client = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(
                total=timeout, connect=10, sock_read=timeout
            ),
            connector=aiohttp.TCPConnector(
                limit=int(self.config.get("upstream_connections", 1024)),
                keepalive_timeout=75,
            ),
            trust_env=False,
            auto_decompress=False,
            headers={"Accept-Encoding": "identity"},
        )
        yield
        await self.client.close()

    def _pick_from_pool_locked(self, role: str, prefix_key: str | None) -> dict:
        pool = self.pools[role]
        min_active = min(self.counts[b["id"]]["active"] for b in pool)
        chosen = None

        if self.prefix_affinity and prefix_key is not None:
            entry = self.seen_prefixes.get(prefix_key)
            if entry and role in entry:
                cand_id = entry[role]
                cand = next((b for b in pool if b["id"] == cand_id), None)
                if (
                    cand is not None
                    and self.counts[cand_id]["active"]
                    <= min_active + self.max_affinity_skew
                ):
                    chosen = cand
                    self.affinity_hits += 1
                    self.seen_prefixes.move_to_end(prefix_key)

        if chosen is None:
            chosen = min(
                pool,
                key=lambda item: (
                    self.counts[item["id"]]["active"],
                    self.counts[item["id"]]["requests"],
                ),
            )
            if self.prefix_affinity and prefix_key is not None:
                self.affinity_misses += 1
                entry = self.seen_prefixes.setdefault(prefix_key, {})
                entry[role] = chosen["id"]
                self.seen_prefixes.move_to_end(prefix_key)
                while len(self.seen_prefixes) > self.affinity_cache_size:
                    self.seen_prefixes.popitem(last=False)

        stats = self.counts[chosen["id"]]
        stats["active"] += 1
        stats["requests"] += 1
        return chosen

    async def select_backends(self, prefix_key: str | None) -> list[dict]:
        async with self.lock:
            self._maybe_reload_config_locked()
            if self.mode == "standalone":
                return [self._pick_from_pool_locked("standalone", prefix_key)]
            return [
                self._pick_from_pool_locked("prefill", prefix_key),
                self._pick_from_pool_locked("decode", prefix_key),
            ]

    def release(
        self,
        backend: dict,
        error: bool = False,
        cancelled: bool = False,
    ) -> None:
        stats = self.counts[backend["id"]]
        stats["active"] -= 1
        stats["completed"] += 1
        stats["errors"] += int(error)
        stats["cancelled"] += int(cancelled)

    async def health(self, _request: web.Request) -> web.Response:
        async with self.lock:
            self._maybe_reload_config_locked(force=True)
            active_ids = {b["id"] for bs in self.pools.values() for b in bs}
            visible_stats = {
                bid: st
                for bid, st in self.counts.items()
                if bid in active_ids or st.get("active", 0) > 0
            }
            active_pools = {
                role: [b["id"] for b in bs] for role, bs in self.pools.items()
            }
        return web.json_response({
            "status": "router_alive",
            "mode": self.mode,
            "json_backend": JSON_BACKEND,
            "supported_request_encodings": list(SUPPORTED_ENCODINGS),
            "compressed_requests": self.compressed_requests,
            "thinking_policy": self.thinking_policy,
            "thinking_disabled_requests": self.thinking_disabled_requests,
            "stream_usage_policy": self.stream_usage_policy,
            "stream_usage_injected_requests": self.stream_usage_injected_requests,
            "reload_count": self.reload_count,
            "active_pools": active_pools,
            "prefix_affinity": self.prefix_affinity,
            "affinity_hits": self.affinity_hits,
            "affinity_misses": self.affinity_misses,
            "model": self.config["model"],
            "backend_stats": visible_stats,
            "recent_timings": list(self.recent),
            "possibly_unconsumed_prefills": self.possibly_unconsumed_prefills,
        })

    async def models(self, _request: web.Request) -> web.Response:
        return web.json_response({
            "object": "list",
            "data": [
                {
                    "id": self.config["model"],
                    "object": "model",
                    "owned_by": "vllm-disagg-router",
                }
            ],
        })

    async def complete(self, request: web.Request) -> web.StreamResponse:
        started = time.perf_counter()
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            raw_body = await request.read()
            decoded_bytes, was_compressed = decode_request_body(
                raw_body,
                request.headers.get("Content-Encoding", ""),
                self.max_request_bytes,
            )
            if was_compressed:
                self.compressed_requests += 1
            payload = _json_loads(decoded_bytes)
            if not isinstance(payload, dict) or payload.get("n", 1) != 1:
                raise ValueError()
            if payload.get("model", self.config["model"]) != self.config["model"]:
                raise ValueError()
            if request.path.endswith("/chat/completions"):
                if not isinstance(payload.get("messages"), list):
                    raise ValueError()
            elif "prompt" not in payload:
                raise ValueError()
        except (PayloadTooLargeError, web.HTTPRequestEntityTooLarge):
            return web.json_response({"error": "payload_too_large"}, status=413)
        except UnsupportedEncodingError:
            return web.json_response(
                {"error": "unsupported_content_encoding"}, status=415
            )
        except Exception:
            return web.json_response({"error": "invalid_request"}, status=400)

        prefix_key = extract_prefix_affinity_key(payload, request.headers)

        async with self.lock:
            self._maybe_reload_config_locked()
            cur_thinking_policy = self.thinking_policy
            cur_stream_usage_policy = self.stream_usage_policy

        if request.path.endswith("/chat/completions"):
            _, eff_thinking = apply_thinking_policy(
                payload, request.headers, cur_thinking_policy
            )
            if eff_thinking is False:
                self.thinking_disabled_requests += 1

        if apply_stream_usage_policy(
            payload, request.headers, cur_stream_usage_policy
        ):
            self.stream_usage_injected_requests += 1

        for key in INTERNAL_REQUEST_FIELDS:
            payload.pop(key, None)
        vllm_xargs = payload.get("vllm_xargs")
        if isinstance(vllm_xargs, dict):
            payload["vllm_xargs"] = {
                k: v
                for k, v in vllm_xargs.items()
                if k not in INTERNAL_REQUEST_FIELDS
            }

        payload["model"] = self.config["model"]
        request_id = "req-" + uuid.uuid4().hex
        payload["request_id"] = request_id
        headers = {"X-Request-Id": request_id, "Content-Type": "application/json"}

        if self.mode == "standalone":
            return await self._complete_standalone(
                request, payload, headers, request_id, prefix_key, started, started_at
            )
        return await self._complete_pd(
            request, payload, headers, request_id, prefix_key, started, started_at
        )

    async def _complete_standalone(
        self,
        request: web.Request,
        payload: dict,
        headers: dict,
        request_id: str,
        prefix_key: str | None,
        started: float,
        started_at: str,
    ) -> web.StreamResponse:
        assert self.client is not None
        (node,) = await self.select_backends(prefix_key)
        upstream_resp = None
        downstream = None
        outcome = "error"
        stage = "standalone"
        timings: dict[str, object] = {
            "request_id": request_id,
            "mode": "standalone",
            "prefill_backend": node["id"],
            "decode_backend": node["id"],
            "started_at": started_at,
            "prefill_s": 0.0,
            "decode_headers_s": None,
        }
        try:
            body_bytes = _json_dumps_bytes(payload)
            phase_start = time.perf_counter()
            self.counts[node["id"]]["submitted"] += 1
            upstream_resp = await self.client.post(
                node["base_url"].rstrip("/") + request.path[3:],
                data=body_bytes,
                headers=headers,
                allow_redirects=False,
            )
            if upstream_resp.status != 200:
                raise UpstreamFailure(stage, upstream_resp.status)
            hdr_s = time.perf_counter() - phase_start
            timings["decode_headers_s"] = hdr_s
            timings["prefill_s"] = hdr_s
            response_headers = {
                "Content-Type": upstream_resp.headers.get(
                    "Content-Type", "application/octet-stream"
                ),
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-Id": request_id,
                "X-Prefill-Node": node["id"],
                "X-Decode-Node": node["id"],
                "X-Prefill-Seconds": str(hdr_s),
                "X-Decode-Headers-Seconds": str(hdr_s),
            }
            if "Content-Encoding" in upstream_resp.headers:
                response_headers["Content-Encoding"] = upstream_resp.headers[
                    "Content-Encoding"
                ]
            downstream = web.StreamResponse(status=200, headers=response_headers)
            await downstream.prepare(request)
            async for chunk in upstream_resp.content.iter_any():
                await downstream.write(chunk)
            await downstream.write_eof()
            outcome = "ok"
            return downstream
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except (
            UpstreamFailure,
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ConnectionError,
        ) as error:
            timings["error_type"] = type(error).__name__
            if downstream is not None and downstream.prepared:
                downstream.force_close()
                if request.transport is not None:
                    request.transport.close()
                return downstream
            status = error.status if isinstance(error, UpstreamFailure) else 502
            if not 400 <= status <= 599:
                status = 502
            return web.json_response(
                {"error": getattr(error, "reason", "backend_unavailable"), "stage": stage},
                status=status,
            )
        finally:
            if upstream_resp is not None:
                upstream_resp.close()
            self.release(node, error=outcome != "ok", cancelled=outcome == "cancelled")
            timings.update(
                stage=stage, outcome=outcome, e2e_s=time.perf_counter() - started
            )
            self.recent.append(timings)

    async def _complete_pd(
        self,
        request: web.Request,
        payload: dict,
        headers: dict,
        request_id: str,
        prefix_key: str | None,
        started: float,
        started_at: str,
    ) -> web.StreamResponse:
        assert self.client is not None
        prefill, decode = await self.select_backends(prefix_key)
        prefill_released = False
        prefill_finished = False
        decode_submitted = False
        decode_response = None
        downstream = None
        stage, outcome = "prefill", "error"
        timings: dict[str, object] = {
            "request_id": request_id,
            "mode": "pd",
            "prefill_backend": prefill["id"],
            "decode_backend": decode["id"],
            "started_at": started_at,
            "prefill_s": None,
            "decode_headers_s": None,
        }
        try:
            prepared = dict(payload)
            prepared.update(
                stream=False,
                max_tokens=1,
                kv_transfer_params={
                    "do_remote_decode": True,
                    "do_remote_prefill": False,
                    "remote_engine_id": None,
                    "remote_block_ids": None,
                    "remote_host": None,
                    "remote_port": None,
                },
            )
            for key in ("stream_options", "min_tokens", "min_completion_tokens"):
                prepared.pop(key, None)
            if "max_completion_tokens" in prepared:
                prepared["max_completion_tokens"] = 1
            prefill_bytes = _json_dumps_bytes(prepared)
            phase_start = time.perf_counter()
            self.counts[prefill["id"]]["submitted"] += 1
            async with self.client.post(
                prefill["base_url"].rstrip("/") + request.path[3:],
                data=prefill_bytes,
                headers=headers,
                allow_redirects=False,
            ) as upstream:
                if upstream.status != 200:
                    raise UpstreamFailure(stage, upstream.status)
                try:
                    reply = _json_loads(await upstream.read())
                except Exception as err:
                    raise UpstreamFailure(
                        stage, reason="invalid_prefill_response"
                    ) from err
            metadata = (
                reply.get("kv_transfer_params") if isinstance(reply, dict) else None
            )
            if (
                not isinstance(metadata, dict)
                or not metadata.get("remote_engine_id")
                or not metadata.get("remote_block_ids")
            ):
                raise UpstreamFailure(
                    stage, reason="missing_native_kv_transfer_metadata"
                )
            payload["kv_transfer_params"] = metadata
            prefill_finished = True
            timings["prefill_s"] = time.perf_counter() - phase_start
            self.release(prefill)
            prefill_released = True

            stage = "decode"
            decode_bytes = _json_dumps_bytes(payload)
            phase_start = time.perf_counter()
            decode_submitted = True
            self.counts[decode["id"]]["submitted"] += 1
            decode_response = await self.client.post(
                decode["base_url"].rstrip("/") + request.path[3:],
                data=decode_bytes,
                headers=headers,
                allow_redirects=False,
            )
            if decode_response.status != 200:
                raise UpstreamFailure(stage, decode_response.status)
            timings["decode_headers_s"] = time.perf_counter() - phase_start
            response_headers = {
                "Content-Type": decode_response.headers.get(
                    "Content-Type", "application/octet-stream"
                ),
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Request-Id": request_id,
                "X-Prefill-Node": prefill["id"],
                "X-Decode-Node": decode["id"],
                "X-Prefill-Seconds": str(timings["prefill_s"]),
                "X-Decode-Headers-Seconds": str(timings["decode_headers_s"]),
            }
            if "Content-Encoding" in decode_response.headers:
                response_headers["Content-Encoding"] = decode_response.headers[
                    "Content-Encoding"
                ]
            downstream = web.StreamResponse(status=200, headers=response_headers)
            await downstream.prepare(request)
            async for chunk in decode_response.content.iter_any():
                await downstream.write(chunk)
            await downstream.write_eof()
            outcome = "ok"
            return downstream
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except (
            UpstreamFailure,
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ConnectionError,
        ) as error:
            timings["error_type"] = type(error).__name__
            if downstream is not None and downstream.prepared:
                downstream.force_close()
                if request.transport is not None:
                    request.transport.close()
                return downstream
            status = error.status if isinstance(error, UpstreamFailure) else 502
            if not 400 <= status <= 599:
                status = 502
            return web.json_response(
                {"error": getattr(error, "reason", "backend_unavailable"), "stage": stage},
                status=status,
            )
        finally:
            if decode_response is not None:
                decode_response.close()
            if not prefill_released:
                self.release(prefill, error=True, cancelled=outcome == "cancelled")
            self.release(decode, error=outcome != "ok", cancelled=outcome == "cancelled")
            if prefill_finished and (not decode_submitted or outcome != "ok"):
                self.possibly_unconsumed_prefills += 1
            timings.update(
                stage=stage, outcome=outcome, e2e_s=time.perf_counter() - started
            )
            self.recent.append(timings)


def create_app(
    config: dict,
    validate: bool = True,
    config_path: Path | None = None,
) -> web.Application:
    mode = validate_config(config) if validate else str(config.get("mode", "pd"))
    router = PrefixAffinityRouter(config, mode, config_path=config_path)
    app = web.Application(
        client_max_size=int(config.get("max_request_bytes", 32 * 1024 * 1024))
    )
    app["router_state"] = router
    app.cleanup_ctx.append(router.start)
    app.router.add_get("/health", router.health)
    app.router.add_get("/v1/models", router.models)
    app.router.add_post("/v1/chat/completions", router.complete)
    app.router.add_post("/v1/completions", router.complete)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_kwargs = {
        "host": args.host,
        "port": args.port,
        "handler_cancellation": True,
        "access_log": None,
        "keepalive_timeout": float(config.get("keepalive_timeout_s", 75.0)),
    }
    if sys.platform != "win32":
        run_kwargs["reuse_port"] = True
    web.run_app(create_app(config, config_path=cfg_path), **run_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
