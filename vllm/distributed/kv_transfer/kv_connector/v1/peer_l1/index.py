# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the peer L1 membership service and placement relay."""

import argparse
import hashlib
import hmac
import os
import signal
import threading
from dataclasses import dataclass
from time import monotonic

import msgspec
import zmq

from vllm.config.logging import LoggingConfig
from vllm.logger import configure_logging_if_needed, init_logger

from .config import _MAX_SEEDS, PeerL1Config, tcp_address
from .data import PeerMemory
from .native import (
    _MAX_DESCRIPTOR_BYTES,
    CREDENTIAL_BYTES,
    RPC_TIMEOUT_MS,
    PlacementRelay,
    PlacementReplica,
    ReplicaPeer,
)
from .registry import (
    _MANIFEST_TTL_S,
    _REFRESH_S,
    RemoteSnapshot,
    ReplicaResolver,
    _VerifiedManifest,
    compatible,
    fetch_manifest,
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


def feed_endpoint(endpoint: str) -> str:
    _, port = tcp_address(endpoint)
    return f"{endpoint.rsplit(':', 1)[0]}:{port + 1}"


class PlacementIndex:
    def __init__(self, endpoint: str, credential: bytes):
        self.endpoint = endpoint
        self.feed = feed_endpoint(endpoint)
        if len(credential) != CREDENTIAL_BYTES:
            raise ValueError("Peer L1 index requires a shared credential.")
        self.credential = credential
        self._next_fetch: dict[str, tuple[float, int]] = {}
        self._instances: dict[str, _VerifiedManifest] = {}
        self._stop = threading.Event()
        self._socket = zmq.Context.instance().socket(zmq.REP)
        try:
            self._socket.ipv6 = 1
            self._socket.maxmsgsize = _MAX_REGISTRATION_BYTES
            self._socket.bind(endpoint)
            self.relay = PlacementRelay(self.feed, (), credential=credential)
        except BaseException:
            self._socket.close(0)
            raise
        self._set_membership(Membership(0, self.relay.session, ()))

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
        at, probe = self._next_fetch.get(seed, (0.0, 0))
        if now < at:
            return
        if seed not in self._next_fetch and len(self._next_fetch) >= _MAX_SEEDS:
            raise ValueError("Peer L1 index registration limit reached.")
        self._next_fetch[seed] = (now + _REFRESH_S, probe + 1)
        manifest = fetch_manifest(
            seed,
            self.credential,
            RPC_TIMEOUT_MS,
            self._instances,
            self._stop,
            probe=probe,
        )
        previous = self._instances.get(manifest.instance_id)
        if previous is not None and previous.manifest == manifest:
            self._instances[manifest.instance_id] = _VerifiedManifest(manifest, now)
            return
        endpoints = {m.endpoint for m in manifest.members}
        replaced = []
        for identity, (existing, _) in self._instances.items():
            if identity == manifest.instance_id:
                continue
            if any(m.rank == 0 and m.endpoint == seed for m in existing.members):
                replaced.append(identity)
            elif any(m.endpoint in endpoints for m in existing.members):
                raise ValueError("Peer L1 index owner belongs to another instance.")
        for identity in replaced:
            del self._instances[identity]
        self._instances[manifest.instance_id] = _VerifiedManifest(manifest, now)
        self._publish()

    def _expire(self) -> None:
        cutoff = monotonic() - _MANIFEST_TTL_S
        self._next_fetch = {k: v for k, v in self._next_fetch.items() if v[0] >= cutoff}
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
        self.relay.close()
        self.relay = PlacementRelay(
            self.feed,
            [ReplicaPeer.from_member(m) for m in owners],
            credential=self.credential,
        )
        self._set_membership(
            Membership(self.membership.version + 1, self.relay.session, owners)
        )

    def _request(self, raw: bytes) -> bytes:
        if not hmac.compare_digest(raw[:CREDENTIAL_BYTES], self.credential):
            return b""
        session, seed = msgspec.json.decode(
            raw[CREDENTIAL_BYTES:], type=tuple[int, str]
        )
        if seed:
            try:
                self._register(seed)
            except (ConnectionError, msgspec.DecodeError) as exc:
                logger.debug("Peer L1 index could not verify %s: %s", seed, exc)
        return b"=" if session == self.membership.session else self._reply

    def run(self) -> None:
        refresh_at = 0.0
        while not self._stop.is_set():
            self.relay.check()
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
        self.relay.close()


class IndexResolver(ReplicaResolver):
    poll_interval = 0.25

    def __init__(
        self, config: PeerL1Config, local: PeerMemory, peers: list[PeerMemory]
    ):
        super().__init__(config, local)
        self._peers = tuple(peers)
        self._session = 0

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
                    config.credential + msgspec.json.encode((self._session, seed))
                )
                raw = sock.recv()
            if raw != b"=":
                view = msgspec.json.decode(raw, type=Membership)
                self._adopt(view)
        except (zmq.ZMQError, ValueError) as exc:
            logger.debug("Peer L1 index membership unavailable: %s", exc)

    def _adopt(self, view: Membership) -> None:
        local = self.local
        own = {}
        remote = []
        remote_slots = []
        for slot, owner in enumerate(view.owners):
            if owner.instance_id == local.instance_id:
                own[owner.rank] = (owner, slot)
            elif (
                local.rdma and local.layout == owner.layout and compatible(local, owner)
            ):
                remote.append(owner)
                remote_slots.append(slot)
        slots = [
            own[m.rank][1] if m.rank in own and own[m.rank][0] == m else None
            for m in self._peers
        ]
        replica = PlacementReplica(
            [ReplicaPeer.from_member(m) for m in view.owners],
            credential=self.peer_config.credential,
            feed=(feed_endpoint(self.peer_config.index_endpoint), view.session),
            peer_slots=slots + remote_slots,
        )
        self._replace(RemoteSnapshot(view.session, tuple(remote), (), feed=replica))
        self._session = view.session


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
