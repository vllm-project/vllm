"""Tests for the relay's routes and request numbering (#657).

Item 1: the relay forwards only the allowlisted paths to the engine and answers 404
for the rest, judged on the path the engine would receive — so a traversal such as
"/v1/../metrics" cannot reach the keyless "/metrics".

Item 2: once MAX_LOG payloads have been written, `next_sequence()` keeps numbering
the requests, so the `[N/100000]` stdout line never goes silent.

Delegated keys: a key named by DELEGATED_KEYS_FILE (`VLLM_API_KEY_<ALIAS>`) is exchanged
for the engine's own before it reaches the engine, which accepts that one only. Adding or
removing a line grants or revokes its key without a restart, and no key reaches a log.
"""

import asyncio
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

SCRIPT = Path(__file__).resolve().parents[1] / "embedding-proxy-logger.py"


def load_relay():
    spec = importlib.util.spec_from_file_location("embedding_proxy_logger", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def relay():
    return load_relay()


def test_payload_log_is_capped_but_the_counter_is_not(relay):
    tracker = relay.RequestTracker(max_log=3)

    decisions = [tracker.next_sequence() for _ in range(6)]

    assert decisions == [True, True, True, False, False, False]
    assert tracker.logged == 3  # payload log stays capped
    assert tracker.received == 6  # numbering continues past the quota


def test_boundary_quota_minus_one_and_the_request_after_it(relay):
    tracker = relay.RequestTracker(max_log=2)

    assert tracker.next_sequence() is True  # [1/2]
    assert tracker.next_sequence() is True  # [2/2], last payload written
    assert tracker.next_sequence() is False  # [3/2], counted only

    assert tracker.received == 3
    assert tracker.logged == 2


def test_allowlist_rule_is_a_prefix_or_an_exact_path(relay):
    with mock.patch.object(relay, "ALLOWED_PATHS", ("/v1/", "/health")):
        judged = {
            "/v1/embeddings": True,
            "/v1/": True,
            "/v1": False,
            "/v1X/models": False,
            "/health": True,
            "/healthz": False,
            "/metrics": False,
            "/docs": False,
        }
        for path, expected in judged.items():
            assert relay.is_forwarded(path) is expected, path

    # An exact rule does not inherit the engine's prefix matching (/metrics.env is 200 there).
    with mock.patch.object(relay, "ALLOWED_PATHS", ("/v1/", "/metrics")):
        assert relay.is_forwarded("/metrics") is True
        assert relay.is_forwarded("/metrics.env") is False


def test_allowlist_reads_the_environment_and_defaults_to_the_api_and_health():
    with mock.patch.dict(os.environ, {"ALLOWED_PATHS": " /v1/, /metrics ,, "}):
        assert load_relay().ALLOWED_PATHS == ("/v1/", "/metrics")
    with mock.patch.dict(os.environ, {"ALLOWED_PATHS": ""}):
        assert load_relay().ALLOWED_PATHS == ("/v1/", "/health")


class RelayCase(unittest.IsolatedAsyncioTestCase):
    """The relay app in front of a stand-in engine; what that engine answers is `engine()`."""

    async def asyncSetUp(self):
        relay = load_relay()
        self.relay = relay
        self.seen = []

        engine_app = web.Application()
        engine_app.router.add_route("*", "/{path:.*}", self.engine)
        self.engine_server = TestServer(engine_app)
        await self.engine_server.start_server()
        self.addAsyncCleanup(self.engine_server.close)

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        for name, value in (
            ("TARGET", f"http://127.0.0.1:{self.engine_server.port}"),
            ("LOG_FILE", Path(self.tmp.name) / "embedding_requests.jsonl"),
            ("ALLOWED_PATHS", ("/v1/", "/health")),
        ):
            patcher = mock.patch.object(relay, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        # Registered before the client so it runs after it (cleanups are LIFO) and while
        # LOG_FILE still points into the temporary directory: wait for the payload writes.
        self.addCleanup(relay.LOG_POOL.shutdown, wait=True)
        self.addCleanup(relay.KEYS_POOL.shutdown, wait=True)

        await self.configure_relay()

        self.client = TestClient(TestServer(relay.app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def engine(self, request):
        raise NotImplementedError

    async def configure_relay(self):
        """Patch what the relay reads at start, before it starts."""

    async def get(self, path):
        async with self.client.get(path) as resp:
            return resp.status, await resp.read()

    async def raw_request(self, target, method="GET", body=b""):
        """Send `target` verbatim on the request line: no client-side URL handling can
        rewrite it, so "..", "%2e" and "//" reach the relay exactly as written."""
        reader, writer = await asyncio.open_connection("127.0.0.1", self.client.server.port)
        request = f"{method} {target} HTTP/1.1\r\nHost: t\r\nConnection: close\r\n"
        writer.write(f"{request}Content-Length: {len(body)}\r\n\r\n".encode() + body)
        await writer.drain()
        data = await reader.read(-1)
        writer.close()
        status = int(data.split(b" ", 2)[1])
        return status, data.partition(b"\r\n\r\n")[2]

class RelayRoutes(RelayCase):
    """A stand-in engine that records what reaches it and answers whatever the path."""

    async def engine(self, request):
        self.seen.append((request.method, request.path))
        status = 404 if request.path == "/v1/missing" else 200
        return web.json_response({"engine": request.path}, status=status)

    async def test_allowed_paths_reach_the_engine(self):
        body = json.dumps({"model": "m", "input": ["a", "b"]}).encode()
        async with self.client.post("/v1/embeddings", data=body) as resp:
            assert resp.status == 200
            assert await resp.json() == {"engine": "/v1/embeddings"}

        status, payload = await self.get("/v1/missing")
        assert (status, json.loads(payload)) == (404, {"engine": "/v1/missing"})
        for path in ("/v1/models", "/health", "/v1/scores"):
            assert await self.get(path) == (200, b'{"engine": "%s"}' % path.encode()), path

        assert self.seen == [
            ("POST", "/v1/embeddings"),
            ("GET", "/v1/missing"),
            ("GET", "/v1/models"),
            ("GET", "/health"),
            ("GET", "/v1/scores"),
        ]
        tracker = self.relay.tracker
        assert (tracker.count, tracker.received, tracker.logged, tracker.refused) == (5, 1, 1, 0)

    async def test_every_other_path_is_refused_before_the_engine_sees_it(self):
        refused = [
            "/",
            "/metrics",
            "/metrics.env",
            "/version",
            "/docs",
            "/openapi.json",
            "/redoc",
            "/.env",
            "/_proxy_stats/x",
            "/v1",
            "/v1X/models",
            "/healthz",
            "/v1/..",
            "/v1/../metrics",
            "/v1/%2e%2e/metrics",
            "/v1/..%2Fmetrics",
            "/v1/%2E%2E%2Fmetrics",
            "/v1/./../version",
            "/health/../version",
            "//metrics",
            "/%2Fmetrics",
        ]
        for target in refused:
            assert await self.raw_request(target) == (404, b'{"detail":"Not Found"}'), target
        assert await self.raw_request("/v1/../metrics", "POST", b"{}") == (
            404,
            b'{"detail":"Not Found"}',
        )

        assert self.seen == []
        tracker = self.relay.tracker
        assert tracker.refused == len(refused) + 1
        assert (tracker.count, tracker.received, tracker.logged) == (0, 0, 0)

    async def test_a_traversal_is_judged_on_the_path_the_engine_would_serve(self):
        assert await self.raw_request("/v1/a/../models") == (200, b'{"engine": "/v1/models"}')
        assert self.seen == [("GET", "/v1/models")]

        # Allowed-looking prefix, but the engine would serve the keyless /metrics.
        assert await self.raw_request("/health/../metrics") == (404, b'{"detail":"Not Found"}')
        assert self.seen == [("GET", "/v1/models")]

    async def test_stats_route_is_served_by_the_relay(self):
        status, payload = await self.get("/_proxy_stats")

        assert status == 200
        stats = json.loads(payload)
        assert stats["allowed_paths"] == ["/v1/", "/health"]
        assert stats["refused"] == 0
        assert stats["target"] == f"http://127.0.0.1:{self.engine_server.port}"
        assert self.seen == []


class RelayDelegatedKeys(RelayCase):
    """A stand-in engine that, like vLLM's, accepts the engine's key and nothing else."""

    ENGINE_KEY = "engine-secret-0123456789"
    KEYS = {"EPITA": "epita-secret-abcdefghij", "R1257": "r1257-secret-abcdefghij"}

    async def engine(self, request):
        self.seen.append(request.headers.get("Authorization"))
        if self.seen[-1] != f"Bearer {self.ENGINE_KEY}":
            return web.json_response({"error": "Unauthorized"}, status=401)
        return web.json_response({"engine": request.path})

    async def configure_relay(self):
        self.keys_file = Path(self.tmp.name) / "keys.env"
        self.write_keys("EPITA", "R1257")
        # Patched before the relay starts: the watch task reads the period at each turn.
        for name, value in (("KEYS", self.relay.DelegatedKeys(self.keys_file)), ("KEYS_RELOAD_SECONDS", 0.2)):
            patcher = mock.patch.object(self.relay, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_keys(self, *delegated):
        lines = [f"VLLM_API_KEY={self.ENGINE_KEY}", "HUGGING_FACE_HUB_TOKEN=hf-secret-0123456789"]
        lines += [f"VLLM_API_KEY_{alias}={self.KEYS[alias]}" for alias in delegated]
        self.keys_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    async def post(self, authorization=None):
        headers = {} if authorization is None else {"Authorization": authorization}
        async with self.client.post("/v1/embeddings", json={"model": "m", "input": ["a"]}, headers=headers) as resp:
            return resp.status, await resp.read()

    async def stats(self):
        async with self.client.get("/_proxy_stats") as resp:
            return await resp.read()

    async def test_a_delegated_key_is_exchanged_for_the_engine_key(self):
        for authorization in (
            f"Bearer {self.KEYS['EPITA']}",
            f"bearer {self.KEYS['EPITA']}",  # the engine reads the scheme case-insensitively
            f"Bearer {self.KEYS['R1257']}",
        ):
            assert (await self.post(authorization))[0] == 200, authorization
        assert self.seen == [f"Bearer {self.ENGINE_KEY}"] * 3

        stats = await self.stats()
        assert json.loads(stats)["delegated"] == {"EPITA": 2, "R1257": 1}
        for secret in ("engine-secret", "epita-secret", "r1257-secret", "hf-secret"):
            assert secret.encode() not in stats

    async def test_every_other_credential_passes_through_unchanged(self):
        for authorization, status in (
            (f"Bearer {self.ENGINE_KEY}", 200),  # the fleet's own key
            ("Bearer not-a-key", 401),
            (f"Bearer {self.KEYS['EPITA']}x", 401),
            ("Basic ZXBpdGE6", 401),
            (None, 401),
        ):
            assert (await self.post(authorization))[0] == status, authorization
        assert self.seen == [
            f"Bearer {self.ENGINE_KEY}",
            "Bearer not-a-key",
            f"Bearer {self.KEYS['EPITA']}x",
            "Basic ZXBpdGE6",
            None,
        ]
        assert json.loads(await self.stats())["delegated"] == {"EPITA": 0, "R1257": 0}

    async def test_a_line_removed_or_added_takes_effect_without_a_restart(self):
        assert (await self.post(f"Bearer {self.KEYS['EPITA']}"))[0] == 200

        self.write_keys("R1257")
        await self.relay.KEYS.reload()
        status, body = await self.post(f"Bearer {self.KEYS['EPITA']}")
        assert (status, json.loads(body)) == (401, {"error": "Unauthorized"})
        assert self.seen[-1] == f"Bearer {self.KEYS['EPITA']}"  # the engine judged it
        assert json.loads(await self.stats())["delegated"] == {"R1257": 0}

        self.write_keys("EPITA", "R1257")
        await self.relay.KEYS.reload()
        assert (await self.post(f"Bearer {self.KEYS['EPITA']}"))[0] == 200
        # The counter is cumulative: it counts both exchanges, across the revocation.
        assert json.loads(await self.stats())["delegated"] == {"EPITA": 2, "R1257": 0}

    async def test_the_watch_re_reads_the_file(self):
        assert (await self.post(f"Bearer {self.KEYS['EPITA']}"))[0] == 200

        self.write_keys("R1257")  # no reload() call: the watch alone picks the edit up
        for _ in range(50):
            await asyncio.sleep(0.1)
            if self.relay.KEYS.aliases == ("R1257",):
                break
        assert self.relay.KEYS.aliases == ("R1257",)
        assert (await self.post(f"Bearer {self.KEYS['EPITA']}"))[0] == 401

    async def test_an_unreadable_file_keeps_the_keys_last_read(self):
        self.keys_file.unlink()
        await self.relay.KEYS.reload()
        assert self.relay.KEYS.aliases == ("EPITA", "R1257")
        assert (await self.post(f"Bearer {self.KEYS['EPITA']}"))[0] == 200


def test_without_a_keys_file_nothing_is_exchanged(relay):
    with mock.patch.dict(os.environ, {"DELEGATED_KEYS_FILE": ""}):
        keys = load_relay().KEYS

    assert keys.path is None
    assert keys.aliases == ()
    assert keys.exchange("Bearer anything") is None


def test_loading_holds_digests_and_announces_the_aliases_only(relay, tmp_path, capsys):
    keys_file = tmp_path / "keys.env"
    keys_file.write_text(
        '# a comment\nVLLM_API_KEY="engine-secret-0123456789"\nVLLM_API_KEY_EPITA=epita-secret-abcdefghij\n',
        encoding="utf-8",
    )

    keys = relay.DelegatedKeys(keys_file)

    assert keys.aliases == ("EPITA",)
    assert keys.keys[0] == "engine-secret-0123456789"  # the quotes are stripped
    assert [len(digest) for digest in keys.keys[1].values()] == [32]
    assert keys.exchange("Bearer epita-secret-abcdefghij") == ("EPITA", "engine-secret-0123456789")
    printed = capsys.readouterr().out
    assert "EPITA" in printed
    assert "secret" not in printed
