# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dial only the addresses that a media URL validator approved.

A per-hop media URL validator resolves a host with `getaddrinfo` to decide
whether the URL may be fetched, and the HTTP client resolves the same host
again when it connects. A host whose DNS answers change between the two
lookups (DNS rebinding) is validated as one address and dialed as another, so
the guard records the addresses it approved and the transports here only ever
dial one of those.

requests/urllib3 has no resolver hook, so the sync side routes the pool at
connection classes whose `_new_conn` targets a pinned address. urllib3
exposes the URL host as a property over `_dns_host`, and the TLS handshake
takes its SNI and hostname verification from it, so `_dns_host` is pointed
at the approved address only while the socket is created and restored before
the handshake. aiohttp exposes a resolver, so the async side is plain public
API.

The address table is bounded and only ever holds addresses that passed
validation. A host that was not pinned takes the regular transport, and the
pinned resolver fails closed rather than falling back to system DNS, so a
missing pin can only reject a request, never widen one.
"""

import socket
import threading
from collections.abc import Callable, Iterable
from typing import Any, cast

import aiohttp
import requests
import urllib3
from aiohttp.abc import AbstractResolver, ResolveResult
from requests.adapters import DEFAULT_POOLBLOCK, HTTPAdapter
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.exceptions import NewConnectionError

_PINNED_MAX_HOSTS = 1024
_PINNED_ADDRESSES: dict[str, tuple[str, ...]] = {}
_PINNED_ADDRESSES_LOCK = threading.Lock()


def _pin_key(host: str | None) -> str:
    return (host or "").lower().strip("[]")


def pin_addresses(host: str | None, addresses: Iterable[str] | None) -> bool:
    """Record the addresses `host` is allowed to be dialed at.

    Returns whether a pin was recorded, i.e. whether the transport must use
    the pinned address list for this host.
    """
    if not addresses:
        return False

    pinned = tuple(dict.fromkeys(str(address) for address in addresses))
    if not pinned:
        return False

    key = _pin_key(host)
    with _PINNED_ADDRESSES_LOCK:
        if key not in _PINNED_ADDRESSES and len(_PINNED_ADDRESSES) >= _PINNED_MAX_HOSTS:
            _PINNED_ADDRESSES.pop(next(iter(_PINNED_ADDRESSES)))
        _PINNED_ADDRESSES[key] = pinned

    return True


def pinned_addresses(host: str | None) -> tuple[str, ...] | None:
    with _PINNED_ADDRESSES_LOCK:
        return _PINNED_ADDRESSES.get(_pin_key(host))


def proxy_applies(url: str) -> bool:
    """Whether the HTTP clients reach `url` through a proxy.

    Pinning cannot be enforced through a proxy: the socket is dialed to the
    proxy, not to the URL host. Such requests keep the validator's host-level
    checks but fall back to the regular transport.
    """
    proxies = requests.utils.get_environ_proxies(url)
    return requests.utils.select_proxy(url, proxies) is not None


def _dial_pinned(
    conn: HTTPConnection,
    parent_new_conn: Callable[[], socket.socket],
) -> socket.socket:
    """Dial only addresses that a per-hop validator approved for the host."""
    addresses = pinned_addresses(conn.host)
    if addresses is None:
        return parent_new_conn()

    # `host` is a property over `_dns_host`, so pointing `_dns_host` at the
    # approved address for the socket creation also changes `host`; restore it
    # before returning, because the TLS handshake takes `server_hostname`,
    # certificate verification and the Host header from `host`.
    url_host = conn.host
    last_exc: Exception | None = None
    for address in addresses:
        conn._dns_host = address
        try:
            return parent_new_conn()
        except NewConnectionError as exc:
            last_exc = exc
        finally:
            conn._dns_host = url_host

    if last_exc is not None:
        raise last_exc
    raise NewConnectionError(conn, f"No vetted address to connect to for {conn.host!r}")


class _PinnedHTTPConnection(HTTPConnection):
    def _new_conn(self) -> socket.socket:  # unref: ignore[unused-method]
        return _dial_pinned(self, super()._new_conn)


class _PinnedHTTPSConnection(HTTPSConnection):
    def _new_conn(self) -> socket.socket:  # unref: ignore[unused-method]
        return _dial_pinned(self, super()._new_conn)


class _PinnedHTTPConnectionPool(urllib3.HTTPConnectionPool):
    ConnectionCls = cast(Any, _PinnedHTTPConnection)  # unref: ignore[unused-attribute]


class _PinnedHTTPSConnectionPool(urllib3.HTTPSConnectionPool):
    ConnectionCls = cast(Any, _PinnedHTTPSConnection)  # unref: ignore[unused-attribute]


class _PinnedHTTPAdapter(HTTPAdapter):
    def init_poolmanager(  # unref: ignore[unused-method]
        self,
        connections: int,
        maxsize: int,
        block: bool = DEFAULT_POOLBLOCK,
        **pool_kwargs: Any,
    ) -> None:
        self.poolmanager = urllib3.PoolManager(  # unref: ignore[unused-attribute]
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )
        self.poolmanager.pool_classes_by_scheme = cast(
            Any,
            {
                "http": _PinnedHTTPConnectionPool,
                "https": _PinnedHTTPSConnectionPool,
            },
        )


class PinnedResolver(AbstractResolver):
    """Resolver that only returns addresses a validator approved."""

    async def resolve(
        self,
        host: str,
        port: int = 0,
        family: int = socket.AF_UNSPEC,
    ) -> list[ResolveResult]:
        addresses = pinned_addresses(host)
        if addresses is None:
            # Fail closed: the pinned connector must never fall back to the
            # system resolver.
            raise OSError(f"No vetted address recorded for media URL host {host!r}")

        results: list[ResolveResult] = []
        for address in addresses:
            results.append(
                {
                    "hostname": host,
                    "host": address,
                    "port": port,
                    "family": (socket.AF_INET6 if ":" in address else socket.AF_INET),
                    "proto": 0,
                    "flags": 0,
                }
            )
        return results

    async def close(self) -> None:
        return None


def pinned_sync_session() -> requests.Session:
    """A requests session whose connections only dial pinned addresses."""
    adapter = _PinnedHTTPAdapter()
    session = requests.Session()
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


def pinned_async_session() -> aiohttp.ClientSession:
    """An aiohttp session whose connections only resolve pinned addresses."""
    return aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(resolver=PinnedResolver()),
        trust_env=True,
    )
