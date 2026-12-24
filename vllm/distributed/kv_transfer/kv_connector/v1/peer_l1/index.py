# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the peer L1 membership service and KV events forwarder."""

import argparse
import hashlib
import hmac
import os
import secrets
import signal
import threading
from dataclasses import dataclass
from time import monotonic

import msgspec
import zmq

from vllm.config.logging import LoggingConfig
from vllm.logger import configure_logging_if_needed, init_logger

from .config import _MAX_SEEDS, PeerL1Config, feed_endpoint, tcp_address
from .data import PeerMemory
from .placement import ForwardedPlacement, PlacementSlot
from .registry import (
    _MANIFEST_TTL_S,
    _MAX_MEMBERS,
    _REFRESH_S,
    ReplicaResolver,
    _VerifiedManifest,
    compatible,
    fetch_manifest,
)
from .session import (
    _MAX_DESCRIPTOR_BYTES,
    CREDENTIAL_BYTES,
    RPC_TIMEOUT_MS,
)

logger = init_logger("vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index")

_MAX_REGISTRATION_BYTES = 512
_INDEX_POLL_MS = 100
_MEMBERSHIP_TIMEOUT_MS = 1000


@dataclass(frozen=True)
class Membership:
    version: int
    session: int
    owners: tuple[PeerMemory, ...]


class _Forwarder:
    def __init__(self, endpoint: str):
        self.session = secrets.randbits(63) + 1
        self._session_frame = self.session.to_bytes(8, "big")
        self._seq = 0
        self.owners: tuple[PeerMemory, ...] = ()
        self._stop = threading.Event()
        self._pub = zmq.Context.instance().socket(zmq.PUB)
        try:
            self._pub.ipv6 = 1
            self._pub.bind(endpoint)
        except BaseException:
            self._pub.close(0)
            raise
        self._thread = threading.Thread(
            target=self._run, name="peer-l1-forwarder", daemon=True
        )
        self._thread.start()

    def _send(self, *frames: bytes) -> None:
        self._seq += 1
        self._pub.send_multipart(
            [self._session_frame, self._seq.to_bytes(8, "big"), *frames]
        )

    def _run(self) -> None:
        poller = zmq.Poller()
        sockets: dict[tuple[bytes, bytes, str], zmq.Socket] = {}
        sources: dict[zmq.Socket, tuple[bytes, bytes, str]] = {}
        monitors: dict[zmq.Socket, zmq.Socket] = {}
        armed: set[zmq.Socket] = set()

        def subscribe(key):
            sock = zmq.Context.instance().socket(zmq.SUB)
            monitor = sock.get_monitor_socket(events=zmq.EVENT_DISCONNECTED)
            sock.subscribe(b"")
            sock.connect(key[2])
            sockets[key] = sock
            sources[sock] = key
            monitors[monitor] = sock
            poller.register(sock, zmq.POLLIN)
            poller.register(monitor, zmq.POLLIN)

        def close(monitor, sock):
            key = sources.pop(sock)
            if sock in armed:
                self._send(*key[:2])
                armed.remove(sock)
            poller.unregister(monitor)
            poller.unregister(sock)
            del monitors[monitor], sockets[key]
            monitor.close(0)
            sock.close(0)

        active = ()
        heartbeat = monotonic()
        try:
            while not self._stop.is_set():
                owners = self.owners
                if owners is not active:
                    keys = {
                        (
                            m.endpoint.encode(),
                            m.epoch.to_bytes(8, "big"),
                            m.kv_events_endpoint,
                        )
                        for m in owners
                    }
                    for monitor, sock in list(monitors.items()):
                        if sources[sock] not in keys:
                            close(monitor, sock)
                    for key in keys - sockets.keys():
                        subscribe(key)
                    active = owners
                ready = dict(poller.poll(50))
                # Process disconnects first, even if the old SUB is also readable.
                for monitor in ready.keys() & monitors.keys():
                    sock = monitors[monitor]
                    key = sources[sock]
                    close(monitor, sock)
                    subscribe(key)
                for sock in ready.keys() & sources.keys():
                    frames = sock.recv_multipart()
                    if len(frames) == 3:
                        self._send(*sources[sock][:2], *frames)
                        armed.add(sock)
                if monotonic() >= heartbeat:
                    self._send()
                    heartbeat = monotonic() + 1
        finally:
            armed.clear()
            for monitor, sock in list(monitors.items()):
                close(monitor, sock)

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self._pub.close(0)


class PlacementIndex:
    def __init__(self, endpoint: str, credential: bytes):
        self.endpoint = endpoint
        self.feed = feed_endpoint(endpoint)
        if len(credential) != CREDENTIAL_BYTES:
            raise ValueError("Peer L1 index requires a shared credential.")
        self.credential = credential
        self._next_fetch: dict[str, float] = {}
        self._instances: dict[str, _VerifiedManifest] = {}
        self._stop = threading.Event()
        self._socket = zmq.Context.instance().socket(zmq.REP)
        try:
            self._socket.ipv6 = 1
            self._socket.maxmsgsize = _MAX_REGISTRATION_BYTES
            self._socket.bind(endpoint)
            self.forwarder = _Forwarder(self.feed)
        except BaseException:
            self._socket.close(0)
            raise
        self._set_membership(Membership(0, self.forwarder.session, ()))

    def _set_membership(self, membership: Membership) -> None:
        self.membership = membership
        self._reply = msgspec.json.encode(membership)
        logger.info(
            "peer_l1_membership version=%d session=%d owners=%d",
            membership.version,
            membership.session,
            len(membership.owners),
        )

    def _register(self, seed: str) -> None:
        tcp_address(seed)
        now = monotonic()
        if now < self._next_fetch.get(seed, 0.0):
            return
        if seed not in self._next_fetch and len(self._next_fetch) >= _MAX_SEEDS:
            raise ValueError("Peer L1 index registration limit reached.")
        self._next_fetch[seed] = now + _REFRESH_S
        manifest = fetch_manifest(
            seed,
            self.credential,
            RPC_TIMEOUT_MS,
            self._instances,
            self._stop,
            index_registration=True,
        )
        previous = self._instances.get(manifest.instance_id)
        if previous is not None and previous.manifest == manifest:
            self._instances[manifest.instance_id] = _VerifiedManifest(manifest, now)
            return
        endpoints = {m.endpoint for m in manifest.members}
        owner_count = len(manifest.members)
        replaced = []
        for identity, (existing, _) in self._instances.items():
            if identity == manifest.instance_id:
                continue
            if any(m.rank == 0 and m.endpoint == seed for m in existing.members):
                replaced.append(identity)
            elif any(m.endpoint in endpoints for m in existing.members):
                raise ValueError("Peer L1 index owner belongs to another instance.")
            else:
                owner_count += len(existing.members)
        if owner_count > _MAX_MEMBERS:
            raise ValueError("Peer L1 index owner limit reached.")
        for identity in replaced:
            del self._instances[identity]
        self._instances[manifest.instance_id] = _VerifiedManifest(manifest, now)
        self._publish()

    def _expire(self) -> None:
        cutoff = monotonic() - _MANIFEST_TTL_S
        self._next_fetch = {k: v for k, v in self._next_fetch.items() if v >= cutoff}
        expired = [k for k, v in self._instances.items() if v.verified_at < cutoff]
        if expired:
            for k in expired:
                del self._instances[k]
            self._publish()

    def _publish(self) -> None:
        owners = tuple(
            sorted(
                (
                    m
                    for entry in self._instances.values()
                    for m in entry.manifest.members
                ),
                key=lambda m: (m.instance_id, m.rank),
            )
        )
        if owners == self.membership.owners:
            return
        self.forwarder.owners = owners
        self._set_membership(
            Membership(self.membership.version + 1, self.forwarder.session, owners)
        )

    def _request(self, raw: bytes) -> bytes:
        if not hmac.compare_digest(raw[:CREDENTIAL_BYTES], self.credential):
            return b""
        session, version, seed = msgspec.json.decode(
            raw[CREDENTIAL_BYTES:], type=tuple[int, int, str]
        )
        if seed:
            try:
                self._register(seed)
            except (ConnectionError, msgspec.DecodeError) as exc:
                logger.debug("Peer L1 index could not verify %s: %s", seed, exc)
        return (
            b"="
            if (session, version) == (self.membership.session, self.membership.version)
            else self._reply
        )

    def run(self) -> None:
        refresh_at = 0.0
        while not self._stop.is_set():
            if not self.forwarder.is_alive():
                raise RuntimeError("Peer L1 KV events forwarder stopped.")
            if monotonic() >= refresh_at:
                self._expire()
                refresh_at = monotonic() + _REFRESH_S
            if self._socket.poll(_INDEX_POLL_MS):
                raw = self._socket.recv()
                try:
                    if self._socket.rcvmore:
                        while self._socket.rcvmore:
                            self._socket.recv()
                        raise ValueError("Expected one Peer L1 index request.")
                    reply = self._request(raw)
                except ValueError:
                    reply = b""
                self._socket.send(reply)

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._socket.close(0)
        self.forwarder.close()


class IndexResolver(ReplicaResolver):
    poll_interval = 0.25

    def __init__(
        self,
        config: PeerL1Config,
        local: PeerMemory,
        peers: list[PeerMemory],
        listener: ForwardedPlacement,
        slots: tuple[PlacementSlot, ...],
    ):
        super().__init__(config, local, listener)
        self._local_slots = {
            m.rank: (m, slot) for m, slot in zip(peers, slots, strict=True)
        }
        self._own: dict[tuple[str, int], PlacementSlot] = {}
        self._session = self._version = 0

    def _refresh(self) -> None:
        config = self.peer_config
        seed = self.local.endpoint if self.local.rank == 0 else ""
        try:
            with zmq.Context.instance().socket(zmq.REQ) as sock:
                sock.linger = 0
                sock.ipv6 = 1
                sock.maxmsgsize = (_MAX_SEEDS + 1) * _MAX_DESCRIPTOR_BYTES
                sock.rcvtimeo = _MEMBERSHIP_TIMEOUT_MS
                sock.connect(config.index_endpoint)
                sock.send(
                    config.credential
                    + msgspec.json.encode((self._session, self._version, seed))
                )
                raw = sock.recv()
            if raw != b"=":
                view = msgspec.json.decode(raw, type=Membership)
                self._adopt(view)
        except (zmq.ZMQError, ValueError) as exc:
            logger.debug("Peer L1 index membership unavailable: %s", exc)

    def _adopt(self, view: Membership) -> None:
        local = self.local
        self._own = {}
        remote = []
        for owner in view.owners:
            if owner.instance_id == local.instance_id:
                entry = self._local_slots.get(owner.rank)
                if entry is not None and entry[0] == owner:
                    self._own[owner.endpoint, owner.epoch] = entry[1]
            elif (
                len(remote) < _MAX_MEMBERS
                and local.rdma
                and local.layout == owner.layout
                and compatible(local, owner)
            ):
                remote.append(owner)
        self._session = view.session
        self._publish_members(tuple(remote))
        self._version = view.version

    def _subscribe(
        self, members: tuple[PeerMemory, ...], slots: tuple[PlacementSlot, ...]
    ) -> None:
        routes = self._own | {
            (m.endpoint, m.epoch): slot for m, slot in zip(members, slots, strict=True)
        }
        assert isinstance(self.listener, ForwardedPlacement)
        self.listener.set_routes(self._session, routes)


def main() -> None:
    configure_logging_if_needed(LoggingConfig())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--shared-secret-env", required=True)
    args = parser.parse_args()
    secret = os.environ.get(args.shared_secret_env)
    if not secret:
        parser.error("--shared-secret-env must name a nonempty environment variable")
    index = PlacementIndex(args.endpoint, hashlib.sha256(secret.encode()).digest())
    signal.signal(signal.SIGTERM, lambda *_: index.stop())
    try:
        index.run()
    except KeyboardInterrupt:
        pass
    finally:
        index.close()


if __name__ == "__main__":
    main()
