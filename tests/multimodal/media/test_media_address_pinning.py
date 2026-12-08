# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guarded media URL fetches: per-hop validation and address pinning.

A per-hop URL validator resolves the media URL's host to decide whether it may
be fetched, and the HTTP client resolves the same host again when it connects.
If the two lookups disagree (DNS rebinding), the request must still be dialed
to the address that was approved, not to the rebound one.
"""

import io
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import pytest
from PIL import Image
from urllib3.connection import HTTPSConnection as _Urllib3HTTPSConnection

from vllm.connections import HTTPConnection
from vllm.utils.media_address_pinning import (
    PinnedResolver,
    _dial_pinned,
    pin_addresses,
    pinned_addresses,
)

PNG = io.BytesIO()
Image.new("RGB", (4, 4), (255, 0, 0)).save(PNG, "PNG")
PNG_BYTES = PNG.getvalue()


def _serve(
    address: str,
    port: int,
    hits: list[str],
    redirect_holder: dict[str, str] | None = None,
    hosts: list[str | None] | None = None,
) -> HTTPServer:
    """Serve PNG_BYTES, or a 302 to `redirect_holder["target"]` on /redirect."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if hosts is not None:
                hosts.append(self.headers.get("Host"))
            if self.path == "/redirect":
                target = (redirect_holder or {})["target"]
                self.send_response(302)
                self.send_header("Location", target)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(PNG_BYTES)))
            self.end_headers()
            self.wfile.write(PNG_BYTES)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = HTTPServer((address, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def two_servers():
    """An "internal" service on 127.0.0.1 and an approved one on 127.0.0.2."""
    internal_hits: list[str] = []
    approved_hits: list[str] = []
    internal_hosts: list[str | None] = []
    approved_hosts: list[str | None] = []
    internal = _serve("127.0.0.1", 0, internal_hits, hosts=internal_hosts)
    port = internal.server_address[1]
    try:
        approved = _serve("127.0.0.2", port, approved_hits, hosts=approved_hosts)
    except OSError:
        internal.shutdown()
        pytest.skip("This platform cannot bind a second loopback address")

    yield port, internal_hits, approved_hits, approved_hosts

    approved.shutdown()
    internal.shutdown()


def _fake_dns(monkeypatch, answers: dict[str, list[str]]) -> dict[str, int]:
    """Answer `host` with the given addresses, one per lookup."""
    real = socket.getaddrinfo
    calls: dict[str, int] = {}

    def fake_getaddrinfo(name, port, *args, **kwargs):
        if name not in answers:
            return real(name, port, *args, **kwargs)
        index = calls.get(name, 0)
        calls[name] = index + 1
        address = answers[name][min(index, len(answers[name]) - 1)]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return calls


def test_pin_registry_roundtrip():
    pin_addresses("Example.TEST", ["192.0.2.1", "192.0.2.2"])
    assert pinned_addresses("example.test") == ("192.0.2.1", "192.0.2.2")
    assert pinned_addresses("[example.test]") == ("192.0.2.1", "192.0.2.2")
    # A host nothing was approved for stays unpinned.
    assert pinned_addresses("unpinned.test") is None
    assert not pin_addresses("empty.test", [])


def test_dial_restores_the_url_host_for_tls():
    """urllib3 derives `host` from `_dns_host`, and TLS takes SNI and
    hostname verification from `host`, so it must be the URL host again
    once the socket exists."""
    pin_addresses("pin.test", ["192.0.2.7"])
    conn = _Urllib3HTTPSConnection("pin.test", 443)
    dialed: list[str] = []

    def fake_new_conn():
        dialed.append(conn.host)
        return socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    sock = _dial_pinned(conn, fake_new_conn)
    sock.close()

    assert dialed == ["192.0.2.7"]
    assert conn.host == "pin.test"


def test_rebinding_dials_the_approved_address(monkeypatch, two_servers):
    port, internal_hits, approved_hits, approved_hosts = two_servers
    host = "rebind.test"
    # The validator approves 127.0.0.2; a second lookup answers 127.0.0.1.
    _fake_dns(monkeypatch, {host: ["127.0.0.2", "127.0.0.1"]})

    connection = HTTPConnection()
    data = connection.get_bytes(
        f"http://{host}:{port}/x.png",
        timeout=5,
        validate_url=lambda _url: ["127.0.0.2"],
    )

    assert data == PNG_BYTES
    assert approved_hits == ["/x.png"]
    assert internal_hits == []
    # The Host header keeps the URL host, not the pinned address.
    assert approved_hosts == [f"{host}:{port}"]


@pytest.mark.asyncio
async def test_async_rebinding_dials_the_approved_address(monkeypatch, two_servers):
    port, internal_hits, approved_hits, approved_hosts = two_servers
    host = "rebind.test"
    _fake_dns(monkeypatch, {host: ["127.0.0.2", "127.0.0.1"]})

    connection = HTTPConnection()
    data = await connection.async_get_bytes(
        f"http://{host}:{port}/x.png",
        timeout=5,
        validate_url=lambda _url: ["127.0.0.2"],
    )

    assert data == PNG_BYTES
    assert approved_hits == ["/x.png"]
    assert internal_hits == []
    assert approved_hosts == [f"{host}:{port}"]


def test_redirect_target_is_validated_before_it_is_requested(monkeypatch):
    hits: list[str] = []
    redirect_holder: dict[str, str] = {}
    server = _serve("127.0.0.1", 0, hits, redirect_holder)
    port = server.server_address[1]
    redirect_holder["target"] = f"http://blocked.test:{port}/x.png"

    # Both hosts resolve to the same local server, so a missed validation
    # would show up as an extra request.
    _fake_dns(
        monkeypatch,
        {"allowed.test": ["127.0.0.1"], "blocked.test": ["127.0.0.1"]},
    )

    def validate(url: str) -> list[str]:
        if urlsplit(url).hostname == "blocked.test":
            raise ValueError("blocked.test is not allowed")
        return ["127.0.0.1"]

    connection = HTTPConnection()
    try:
        with pytest.raises(ValueError, match="blocked.test is not allowed"):
            connection.get_bytes(
                f"http://allowed.test:{port}/redirect",
                timeout=5,
                validate_url=validate,
            )
        assert hits == ["/redirect"]
    finally:
        server.shutdown()


@pytest.mark.asyncio
async def test_pinned_resolver_never_falls_back_to_system_dns():
    with pytest.raises(OSError, match="No vetted address"):
        await PinnedResolver().resolve("unpinned.test", 80)
