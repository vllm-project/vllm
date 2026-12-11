# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import os
import select
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
import regex as re
from torch.utils.cpp_extension import get_cxx_compiler

from tests.v1.kv_connector.unit.peer_l1.utils import OwnerSession, drain, wait_until
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1 import native
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native import (
    RETIRE_UNPUBLISH_ONLY,
    RETIRE_WITHHOLD,
    CleanupQueue,
    NativeOwner,
    Operation,
    PlacementReplica,
)
from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.session import (
    Grant,
    NativeOwnerChannel,
    OwnerBusy,
    OwnerDeferred,
    OwnerTransportError,
    make_peer_key,
    release_grant,
)

pytestmark = pytest.mark.cpu_test


REQUEST_MAGIC = 0x4C314F574E455233


SUBSCRIPTION_MAGIC = 0x4C31535542534337
FEED_MAGIC = 0x4C31464545443031
FEED_ENVELOPE = struct.Struct("<QQII")


def test_native_build_loads_changed_sources_with_older_mtimes(tmp_path, monkeypatch):
    module = tmp_path / "native.py"
    shutil.copyfile(native.__file__, module)
    sources = tmp_path / "native"
    sources.mkdir()
    exports = set(
        re.findall(
            r"\b(l1_\w+)\(",
            (Path(native.__file__).with_suffix("") / "c_api.cpp").read_text(),
        )
    )
    stubs = "\n".join(
        f'extern "C" long long {name}() {{ return 0; }}' for name in sorted(exports)
    )
    source = sources / "c_api.cpp"
    header = sources / "version.h"
    source.write_text(
        '#include "version.h"\n'
        'extern "C" int peer_l1_test_value() { return VALUE; }\n' + stubs
    )
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "vllm_cache"))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "torch_cache"))
    for value in (1, 2, 3):
        header.write_text(f"#define VALUE {min(value, 2)}\n")
        if value == 3:
            source.write_text(source.read_text().replace("return VALUE;", "return 3;"))
        if value > 1:
            for path in (source, header):
                os.utime(path, (1, 1))
        output = subprocess.check_output(
            [
                sys.executable,
                "-c",
                (
                    "import runpy, sys; "
                    "lib = runpy.run_path(sys.argv[1])['library'](); "
                    "print(lib.peer_l1_test_value())"
                ),
                str(module),
            ],
            text=True,
            timeout=120,
        )
        assert int(output.strip().splitlines()[-1]) == value


def test_multiple_block_hashes_share_one_pin(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    a, b = [make_peer_key(b"x" * 32 + group.to_bytes(4, "little")) for group in (0, 1)]
    assert a != b
    owner.publish([a, b, a], [1, 1, 2])
    grant = channel.acquire_exact([a, b])
    assert grant.block_ids == (1, 1)
    assert owner.refs == 1
    assert owner.absorb() == ([1], [], [], [])
    channel.cancel_unsubmitted(grant.sequence)
    drain(channel.cleanup)
    assert owner.absorb() == ([], [1], [], [])
    assert not owner.retire(1, RETIRE_UNPUBLISH_ONLY)
    assert channel.acquire_exact([a]) is None
    assert channel.acquire_exact([b]) is None


def test_pin_window_absorb_release_and_wakeup(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    cleanup = channel.cleanup
    peer_keys = [make_peer_key(bytes([i])) for i in range(11)]
    owner.publish(peer_keys, list(range(1, 12)))
    grant = channel.acquire_exact(peer_keys[:10])
    assert select.select([owner.wake_fd], [], [], 1)[0]
    with pytest.raises(OwnerBusy) as busy:
        channel.acquire_exact(peer_keys[10:])
    assert busy.value.generation >= 0
    assert busy.value.pin_window == 10
    for block_id in grant.block_ids:
        assert owner.retire(block_id, RETIRE_WITHHOLD)
    assert owner.admission_reserve() == 0
    assert owner.absorb() == ([], [], [], [])
    # A stable pin does not force endless empty engine steps.
    assert not owner.pending()
    release_grant(cleanup, grant)
    wait_until(owner.pending)
    touch, free, returned, served = owner.absorb()
    assert touch == free == served == []
    assert set(returned) == set(grant.block_ids)
    assert owner.refs == 0
    assert owner.admission_reserve() == 10


@pytest.mark.parametrize("count", [8, 320])
@pytest.mark.parametrize("owner_resources", [(321, 320, 320)], indirect=True)
def test_absorb_preserves_order_within_each_action(owner_resources, count):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_keys = [make_peer_key(str(i).encode()) for i in range(count)]
    owner.publish(peer_keys, list(range(1, count + 1)))
    batches = [channel.acquire_exact(peer_keys[i::4]) for i in (0, 1)]
    owner.absorb()
    served, free = batches
    withheld = channel.acquire_exact(peer_keys[2::4])
    assert owner.retire_popped(list(withheld.block_ids)) == set(withheld.block_ids)
    release_grant(channel.cleanup, served)
    channel.cancel_unsubmitted(free.sequence)
    channel.cancel_unsubmitted(withheld.sequence)
    drain(channel.cleanup)
    touch = channel.acquire_exact(peer_keys[3::4])
    assert owner.absorb() == (
        list(touch.block_ids),
        list(free.block_ids),
        list(withheld.block_ids),
        list(served.block_ids),
    )
    channel.cancel_unsubmitted(touch.sequence)


@pytest.mark.parametrize("action", ["acquire", "release", "cancel-queued"])
@pytest.mark.parametrize("before_absorb", [False, True])
def test_absorb_preserves_acquires_and_releases(owner_resources, action, before_absorb):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_key = make_peer_key(b"handoff")
    owner.publish([peer_key], [1])
    if action == "cancel-queued":
        owner.absorb(num_free_blocks=0)
        with pytest.raises(OwnerDeferred) as queued:
            channel.acquire_exact([peer_key], defer=True)
        sequence = queued.value.sequence
    elif action == "release":
        sequence = channel.acquire_exact([peer_key]).sequence

    def rpc():
        if action == "acquire":
            return channel.acquire_exact([peer_key])
        channel.cancel_unsubmitted(sequence)
        drain(channel.cleanup)

    if before_absorb:
        grant = rpc()
    first = owner.absorb(num_free_blocks=100)
    if not before_absorb:
        grant = rpc()
    second = owner.absorb()
    touched, freed, withheld, served = [a + b for a, b in zip(first, second)]
    assert not withheld and not served
    if action == "acquire":
        assert touched == [1] and not freed
        channel.cancel_unsubmitted(grant.sequence)
        drain(channel.cleanup)
        assert owner.absorb() == ([], [1], [], [])
    else:
        assert touched == freed
    assert not owner.refs


def test_replica_snapshot_deltas_and_authoritative_full_key(owner_resources):
    owner, channel = owner_resources.owner, owner_resources.channel
    peer_key = make_peer_key(b"replica")
    owner.publish([peer_key], [1])
    replica = PlacementReplica(
        [(owner.endpoint, owner.epoch, 128)], credential=bytes(32)
    )
    try:
        wait_until(lambda: replica.query([peer_key])[0, 0] == 1)
        collision = peer_key[:8] + bytes(x ^ 0xFF for x in peer_key[8:])
        assert replica.query([collision])[0, 0]
        assert channel.acquire_exact([collision]) is None
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: replica.query([peer_key])[0, 0] == 0)
        owner.publish([peer_key], [2])
        wait_until(lambda: replica.query([peer_key])[0, 0] == 1)
        grant = channel.acquire_exact([peer_key])
        assert grant.block_ids == (2,)
        channel.cancel_unsubmitted(grant.sequence)
    finally:
        replica.close()


@pytest.mark.parametrize("queued", [False, True])
def test_owner_restart_clears_old_replica_epoch_and_rejects_old_grants(
    owner_resources, queued
):
    owner, channel = owner_resources.owner, owner_resources.channel
    cleanup = channel.cleanup
    peer_key = make_peer_key(b"incarnation")
    owner.publish([peer_key], [1])
    replica = PlacementReplica(
        [(owner.endpoint, owner.epoch, 128)], credential=bytes(32)
    )
    try:
        wait_until(lambda: replica.query([peer_key])[0, 0])
        if queued:
            owner.absorb(num_free_blocks=0)
            with pytest.raises(OwnerDeferred) as pending:
                channel.acquire_exact([peer_key], defer=True)
            assert owner.pending() and not owner.refs
        owner.close()
        replacement = NativeOwner(
            owner.endpoint, owner.epoch + 1, 128, pin_window=10, credential=bytes(32)
        )
        try:
            replacement.publish([peer_key], [2])
            wait_until(lambda: not replica.query([peer_key])[0, 0])
            with pytest.raises(OwnerTransportError):
                channel.acquire_exact([peer_key])
            current = NativeOwnerChannel(
                replacement.endpoint, replacement.epoch, channel.reader, cleanup
            )
            grant = current.acquire_exact([peer_key])
            assert grant is not None
            if queued:
                with pytest.raises(OwnerTransportError):
                    channel.acquire_exact(
                        [peer_key], defer=True, sequence=pending.value.sequence
                    )
                channel.cancel_unsubmitted(pending.value.sequence)
            assert replacement.refs == 1
            current.cancel_unsubmitted(grant.sequence)
        finally:
            replacement.close()
    finally:
        replica.close()


@pytest.mark.parametrize("peer_count", [2, 64, 65])
def test_replica_owner_membership_survives_retirement_and_log_rotation(peer_count):
    """Bitmap bit 63 and list fallback retain other owners of a shared key."""
    peer_key = make_peer_key(b"shared")
    with ExitStack() as stack:
        owners = []
        for index in range(2):
            owner = NativeOwner(
                f"vllm-peer-l1/membership/{uuid4().hex}",
                index + 1,
                128,
                pin_window=10,
                log_capacity=16,
                credential=bytes(32),
            )
            stack.callback(owner.close)
            owner.publish([peer_key], [1])
            owners.append(owner)
        # Repeated subscriptions exercise the highest owner ID with two servers.
        peers = [(owners[0].endpoint, 1, 128)] * (peer_count - 1) + [
            (owners[1].endpoint, 2, 128)
        ]
        replica = PlacementReplica(peers, credential=bytes(32))
        stack.callback(replica.close)
        wait_until(lambda: replica.query([peer_key]).all())
        owners[0].retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: not replica.query([peer_key])[0, :-1].any())
        assert replica.query([peer_key])[0, -1]
        for index in range(96):
            owners[1].publish([make_peer_key(index.to_bytes(4, "little"))], [2])
            owners[1].retire(2, RETIRE_UNPUBLISH_ONLY)
        owners[1].retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: not replica.query([peer_key]).any())
        owners[1].publish([peer_key], [3])
        wait_until(lambda: replica.query([peer_key])[0, -1])


@pytest.mark.parametrize(
    "operation", ["owner.freeze()", "cleanup.pending", "replica.query([])"]
)
def test_native_closed_handles_raise_python_errors(operation):
    """Run in a child so an ABI regression reports a failure, not a pytest crash."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from uuid import uuid4\n"
                "from vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.native "
                "import NativeOwner, CleanupQueue, PlacementReplica\n"
                "auth = bytes(32)\n"
                "owner = NativeOwner('closed/' + uuid4().hex, 1, 16, credential=auth)\n"
                "cleanup = CleanupQueue(credential=auth)\n"
                "replica = PlacementReplica([], credential=auth)\n"
                "owner.close(); cleanup.close(); replica.close()\n"
                "try:\n"
                f"    {operation}\n"
                "except RuntimeError as exc:\n"
                "    assert 'handle is closed' in str(exc), str(exc)\n"
                "else:\n"
                "    raise AssertionError('closed handle accepted')\n"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_maintenance_clock_failure_reaches_owner(native_allocation_probe):
    lib = native_allocation_probe
    published = (ctypes.c_uint8 * 17)()
    handle = lib.l1_owner_start(
        f"maintenance/{uuid4().hex}".encode(),
        1,
        16,
        8,
        4,
        1000,
        16,
        4,
        ctypes.addressof(published),
        None,
        ctypes.cast(lib.failing_clock, ctypes.c_void_p),
        (1 << 64) - 1,
    )
    assert handle > 0
    try:

        def failed():
            result = lib.l1_owner_pending(handle)
            if result < 0:
                assert lib.l1_owner_error() == b"maintenance clock failed"
                return True
            return False

        wait_until(failed)
    finally:
        lib.l1_owner_stop(handle)


@dataclass
class ControlGrant(OwnerSession):
    key: bytes
    grant: Grant


@pytest.fixture
def native_control_owner():
    with ExitStack() as stack:
        auth = make_peer_key(b"native control plane credential")
        owner = NativeOwner(
            f"control/{uuid4().hex}",
            37,
            128,
            pin_cap=64,
            pin_window=10,
            credential=auth,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=auth)
        stack.callback(cleanup.close)
        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 91, cleanup)
        owner.set_descriptors(b"hello state", b"member state")
        peer_key = make_peer_key(b"native-control-block")
        owner.publish([peer_key], [1])
        grant = channel.acquire_exact([peer_key])
        assert grant is not None
        owner.absorb()
        yield ControlGrant(owner, channel, peer_key, grant)


def control_header(
    op, epoch, reader=0, sequence=0, n=0, credential=b"", magic=REQUEST_MAGIC
):
    return struct.pack("<6Q32s", magic, op, epoch, reader, sequence, n, credential)


def control_socket(endpoint):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(2)
    sock.connect("\0" + endpoint)
    return sock


def assert_control_closed(sock):
    try:
        reply = sock.recv(1)
    except ConnectionResetError:
        reply = b""
    assert reply == b"", f"Rejected request disclosed reply bytes: {reply!r}"


@pytest.mark.skipif(os.geteuid() != 0, reason="requires a second Unix uid")
@pytest.mark.parametrize("subscription", [False, True], ids=["rpc", "subscription"])
def test_native_refuses_other_uid(native_control_owner, subscription):
    owner = native_control_owner.owner
    channel = native_control_owner.channel
    suffix = ".sub" if subscription else ""
    endpoint = f"uid/{uuid4().hex}"
    with (
        socket.socket(socket.AF_UNIX) as client,
        socket.socket(socket.AF_UNIX) as listener,
        ExitStack() as stack,
    ):
        listener.bind("\0" + endpoint + suffix)
        listener.settimeout(2)
        # Linux records the effective uid of the processes calling connect and listen.
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import socket, sys\n"
                    "client = socket.socket(fileno=int(sys.argv[1]))\n"
                    "client.connect(chr(0) + sys.argv[3])\n"
                    "socket.socket(fileno=int(sys.argv[2])).listen()"
                ),
                str(client.fileno()),
                str(listener.fileno()),
                owner.endpoint + suffix,
            ],
            user=65534,
            pass_fds=(client.fileno(), listener.fileno()),
            check=True,
            timeout=10,
        )
        client.settimeout(2)
        op = Operation.SUBSCRIBE if subscription else Operation.ACQUIRE_EXACT
        header = control_header(
            op,
            owner.epoch,
            reader=channel.reader,
            sequence=42,
            n=int(not subscription),
            credential=channel.cleanup.credential,
        )
        with suppress(BrokenPipeError, ConnectionResetError):
            client.sendall(
                header if subscription else header + native_control_owner.key
            )
        assert_control_closed(client)

        if subscription:
            replica = PlacementReplica(
                [(endpoint, owner.epoch, 128)], credential=channel.cleanup.credential
            )
            stack.callback(replica.close)
        else:
            foreign = NativeOwnerChannel(endpoint, owner.epoch, 1, channel.cleanup)
            with pytest.raises(OwnerTransportError):
                foreign.acquire_exact([native_control_owner.key])
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(2)
            assert conn.recv(1) == b""


@pytest.mark.parametrize(
    "op,n",
    [
        (Operation.RELEASE, 0),
        (Operation.ACQUIRE_EXACT, 1),
        (Operation.HELLO, 16),
        (Operation.MEMBERS, 16),
        (Operation.SUBSCRIBE, 0),
    ],
)
def test_native_unauthenticated_operations_disclose_nothing(
    native_control_owner, op, n
):
    owner, channel = native_control_owner.owner, native_control_owner.channel
    grant, peer_key = native_control_owner.grant, native_control_owner.key
    body = peer_key if op == Operation.ACQUIRE_EXACT else b""
    endpoint = owner.endpoint + (".sub" if op == Operation.SUBSCRIBE else "")
    with control_socket(endpoint) as sock:
        sock.sendall(
            control_header(op, owner.epoch, grant.reader, grant.sequence, n) + body
        )
        assert_control_closed(sock)
    assert owner.refs == 1
    assert not owner.pending()
    # The authenticated grant survives an attempted forged release/cancel.
    retry = channel.acquire_exact([peer_key], sequence=grant.sequence)
    assert retry is not None and retry.block_ids == grant.block_ids


@pytest.mark.parametrize(
    "magic,count,send_bytes",
    [(0, 1, None), (REQUEST_MAGIC, 1, 17), (REQUEST_MAGIC, 2, None)],
    ids=["wrong_magic", "truncated_header", "truncated_body"],
)
def test_native_rejects_malformed_or_idle_connections(
    native_control_owner, magic, count, send_bytes
):
    owner, channel = native_control_owner.owner, native_control_owner.channel
    grant, peer_key = native_control_owner.grant, native_control_owner.key
    cleanup = channel.cleanup
    header = control_header(
        Operation.ACQUIRE_EXACT,
        owner.epoch,
        grant.reader,
        grant.sequence,
        count,
        cleanup.credential,
        magic=magic,
    )
    data = (header + peer_key)[:send_bytes]
    with control_socket(owner.endpoint) as sock:
        sock.sendall(data)
        assert_control_closed(sock)
    assert owner.refs == 1
    assert channel.acquire_exact([peer_key], sequence=grant.sequence).block_ids == (1,)


def test_native_accepts_largest_acquire_body_and_cleanup_batch():
    with ExitStack() as stack:
        owner = NativeOwner(
            f"limits/{uuid4().hex}",
            37,
            128,
            pin_cap=65536,
            pin_window=16384,
            credential=b"a" * 32,
        )
        stack.callback(owner.close)
        cleanup = CleanupQueue(credential=b"a" * 32)
        stack.callback(cleanup.close)
        peer_key = make_peer_key(b"largest-request")
        owner.publish([peer_key], [1])
        channel = NativeOwnerChannel(
            owner.endpoint, owner.epoch, 91, cleanup, timeout_ms=1000
        )
        grant = channel.acquire_exact([peer_key] * 65536)
        assert grant is not None and grant.block_ids == (1,) * 65536
        assert owner.refs == 1
        assert owner.absorb()[0] == [1]
        with control_socket(owner.endpoint) as sock:
            sock.sendall(
                control_header(
                    Operation.CLEANUPS, owner.epoch, n=64, credential=cleanup.credential
                )
                + struct.pack("<4Q", grant.reader, grant.sequence, 0, 0) * 64
            )
            with sock.makefile("rb") as stream:
                reply = stream.read(16)
            assert struct.unpack("<2Q", reply) == (owner.epoch, 0)
        assert owner.refs == 0
        assert owner.absorb() == ([], [1], [], [])


@pytest.mark.parametrize("snapshot", [True, False])
def test_native_replica_rejects_frame_above_peer_bound(snapshot):
    endpoint = f"frame/{uuid4().hex}"
    peer_key = make_peer_key(b"frame-key")
    short_key = int.from_bytes(peer_key[:8], "little")
    with ExitStack() as stack:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stack.callback(listener.close)
        listener.settimeout(2)
        listener.bind("\0" + endpoint + ".sub")
        listener.listen()
        replica = PlacementReplica([(endpoint, 37, 128)], credential=bytes(32))
        stack.callback(replica.close)
        peer, _ = listener.accept()
        stack.callback(peer.close)
        peer.settimeout(2)
        with peer.makefile("rb") as stream:
            assert len(stream.read(80)) == 80
        if not snapshot:
            peer.sendall(struct.pack("<8Q", SUBSCRIPTION_MAGIC, 37, 0, 0, 1, 1, 10, 64))
            wait_until(lambda: replica.generation(0) == 1)
        # One above the advertised key cap, or one above the native delta bound
        # (kMaxDeltaEvents); the replica rejects at the header, before the events.
        n = 129 if snapshot else (1 << 20) + 1
        frame = struct.pack(
            "<8Q",
            SUBSCRIPTION_MAGIC,
            37,
            0 if snapshot else n,
            n,
            int(snapshot),
            2,
            10,
            64,
        )
        events = b"".join(
            struct.pack("<3Q", i + 1, short_key, 1) for i in range(min(n, 129))
        )
        with suppress(BrokenPipeError):
            peer.sendall(frame + events)
        assert_control_closed(peer)
        assert replica.generation(0) == (0 if snapshot else 1)
        assert not replica.query([peer_key]).any()
        # A rejected stream must not prevent a legal boundary snapshot on reconnect.
        peer, _ = listener.accept()
        stack.callback(peer.close)
        peer.settimeout(2)
        with peer.makefile("rb") as stream:
            assert len(stream.read(80)) == 80
        peer.sendall(
            struct.pack("<8Q", SUBSCRIPTION_MAGIC, 37, 0, 128, 1, 3, 10, 64)
            + struct.pack("<3Q", 0, short_key, 1) * 128
        )
        wait_until(lambda: replica.generation(0) == 3)
        assert replica.query([peer_key]).all()


@pytest.mark.parametrize(
    "op,n,authenticated",
    [
        (Operation.ACQUIRE_EXACT, 64, False),
        (Operation.CLEANUPS, 65, True),
        (Operation.ACQUIRE_EXACT, 65, True),
        (Operation.HELLO, 65537, True),
        (Operation.RELEASE, 1, True),
    ],
    ids=[
        "unauthenticated",
        "cleanup-cap",
        "pin-cap",
        "description-cap",
        "release-body",
    ],
)
def test_native_rejects_unsafe_counts_before_body_allocation(
    native_allocation_probe, op, n, authenticated
):
    lib = native_allocation_probe
    endpoint = f"allocation/{uuid4().hex}"
    published = (ctypes.c_uint8 * 129)()
    auth = native.credential_array(b"a" * 32)
    handle = lib.l1_owner_start(
        endpoint.encode(),
        37,
        128,
        64,
        10,
        1000,
        16,
        10,
        ctypes.addressof(published),
        auth.ctypes.data,
        None,
        (1 << 64) - 1,
    )
    assert handle > 0
    try:
        lib.reset_allocation()
        with control_socket(endpoint) as sock:
            sock.sendall(
                control_header(
                    op,
                    37,
                    n=n,
                    credential=b"a" * 32 if authenticated else b"",
                )
                + (bytes(32) if op == Operation.RELEASE else b"")
            )
            assert_control_closed(sock)
        # Poll vectors and a client node fit; even 64 Key entries need 2048 bytes.
        assert lib.largest_allocation() < 1024
    finally:
        assert lib.l1_owner_stop(handle) == 0


def test_native_flat_map_wrapped_clusters_and_fixed_cardinality_churn(tmp_path):
    source = tmp_path / "directory.cpp"
    binary = tmp_path / "directory"
    source.write_text(
        """
#include "directory.h"
#include <cassert>
#include <unordered_map>

using namespace vllm::peer_l1;
struct IdentityHash {
  size_t operator()(uint64_t key) const { return key; }
};

int main() {
  FlatMap<uint64_t, int, IdentityHash> map(8);
  std::unordered_map<uint64_t, int> expected;
  auto insert = [&](uint64_t key, int value) {
    assert(map.insert(key, value) == expected.emplace(key, value).second);
  };
  auto erase = [&](uint64_t key) {
    assert(map.erase(key) == bool(expected.erase(key)));
    assert(!map.find(key));
  };
  auto check = [&]() {
    for (auto [key, value] : expected) {
      auto* actual = map.find(key);
      assert(actual && *actual == value);
    }
    size_t entries = 0;
    map.each([&](auto key, auto value) {
      assert(expected.at(key) == value);
      ++entries;
    });
    assert(entries == expected.size());
  };

  std::vector<uint64_t> keys;
  for (uint64_t i = 1; keys.size() < 8; ++i)
    if ((mix(i) & 15) == 14) keys.push_back(i);
  for (int i = 0; i < 8; ++i) insert(keys[i], i);
  auto builds = map.rebuilds();
  insert(keys[1], 99);
  erase(keys[0]);
  check();
  erase(keys[4]);
  check();
  insert(keys[0], 0);
  insert(keys[4], 4);
  const auto first = keys.back() + 1;
  for (uint64_t i = first; i < first + 10000; ++i) {
    auto index = i % keys.size();
    erase(keys[index]);
    insert(i, int(i));
    keys[index] = i;
    check();
  }
  assert(map.rebuilds() == builds);
  insert(0, 10);
  assert(map.rebuilds() == builds + 1);
  check();
}
"""
    )
    headers = Path(native.__file__).with_suffix("")
    subprocess.run(
        [
            *shlex.split(get_cxx_compiler()),
            "-std=c++17",
            "-I",
            str(headers),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run([str(binary)], check=True, timeout=60)


@pytest.fixture
def snapshot_poll_probe(native_allocation_probe, monkeypatch):
    """Observe native poll and pause at chunk boundaries to interleave updates."""
    lib = native_allocation_probe
    real = native.library()
    for name in ("publish", "retire", "absorb", "deferred_block_ids"):
        function = getattr(lib, f"l1_owner_{name}")
        function.argtypes = getattr(real, f"l1_owner_{name}").argtypes
        function.restype = ctypes.c_int64
    lib.l1_owner_stat_schema.restype = ctypes.c_char_p
    monkeypatch.setattr(native, "library", lambda: lib)
    return lib


def test_resume_at_sequence_zero_reports_unchanged_metadata():
    with ExitStack() as stack:
        owner = NativeOwner(
            f"resume-metadata/{uuid4().hex}",
            37,
            4,
            protected_cap=0,
            credential=bytes(32),
        )
        stack.callback(owner.close)
        sock = stack.enter_context(control_socket(owner.endpoint + ".sub"))
        sock.sendall(
            control_header(Operation.SUBSCRIBE, owner.epoch, reader=1, sequence=0)
        )
        stream = stack.enter_context(sock.makefile("rb"))
        assert struct.unpack("<8Q", stream.read(64))[1:] == (37, 0, 0, 0, 0, 0, 0)


def test_subscription_resumes_and_shares_reconciled_snapshot_after_gap(
    snapshot_poll_probe,
):
    count = 65536
    with ExitStack() as stack:
        owner = NativeOwner(
            f"resume/{uuid4().hex}",
            37,
            count + 4,
            pin_window=10,
            log_capacity=16,
            credential=bytes(32),
        )
        stack.callback(owner.close)
        stack.callback(snapshot_poll_probe.snapshot_poll_step, -1)

        def stats():
            owner.absorb()
            return owner.absorb_stats()

        def connect(sequence=None):
            sock = stack.enter_context(control_socket(owner.endpoint + ".sub"))
            sock.sendall(
                control_header(
                    Operation.SUBSCRIBE,
                    owner.epoch,
                    reader=int(sequence is not None),
                    sequence=sequence or 0,
                )
            )
            return sock, stack.enter_context(sock.makefile("rb"))

        def frame(stream):
            magic, epoch, seq, n, snapshot, *_ = struct.unpack("<8Q", stream.read(64))
            assert magic == SUBSCRIPTION_MAGIC and epoch == owner.epoch
            return seq, snapshot, list(struct.iter_unpack("<3Q", stream.read(n * 24)))

        fresh_sock, fresh = connect()
        assert frame(fresh) == (0, 1, [])
        fresh.close()
        fresh_sock.close()
        peer_key = lambda value: struct.pack("<4Q", value, 0, 0, 0)
        owner.publish([peer_key(1)], [1])
        resume_sock, resumed = connect(0)
        assert frame(resumed) == (1, 0, [(1, 1, 1)])
        resumed.close()
        resume_sock.close()
        assert stats()["owner_snapshot_builds"] == 1

        owner.publish(
            [peer_key(i) for i in range(2, count + 1)], list(range(2, count + 1))
        )
        # Both readers' previous bases are beyond retention. Change one key
        # already scanned and add one below the scan cursor.
        snapshot_poll_probe.snapshot_poll_step(0)
        _, first = connect(1)
        wait_until(lambda: snapshot_poll_probe.snapshot_poll_timeout() >= 0)
        assert snapshot_poll_probe.snapshot_poll_timeout() == 0
        assert stats()["owner_snapshot_scans"] == 2
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        owner.publish([peer_key(1)], [1])
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        owner.publish([peer_key(0)], [count + 1])
        _, second = connect(0)
        snapshot_poll_probe.snapshot_poll_step(-1)
        seq, snapshot, payload = frame(first)
        assert snapshot == 1 and seq == count + 4
        assert payload == [(seq, i, 1) for i in (0, *range(2, count + 1))]
        assert frame(second) == (seq, snapshot, payload)
        assert stats()["owner_snapshot_builds"] == 2


def test_replica_resumes_only_fully_applied_delta_frames():
    endpoint = f"delta/{uuid4().hex}"
    peer_key = make_peer_key(b"first key in invalid delta")
    short = int.from_bytes(peer_key[:8], "little")
    with ExitStack() as stack:
        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.settimeout(3)
        listener.bind("\0" + endpoint + ".sub")
        listener.listen()
        replica = PlacementReplica([(endpoint, 37, 128)], credential=bytes(32))
        stack.callback(replica.close)

        def accept():
            connection = stack.enter_context(listener.accept()[0])
            connection.settimeout(3)
            stream = stack.enter_context(connection.makefile("rb"))
            return connection, stream.read(80)

        peer, request = accept()
        assert request == control_header(Operation.SUBSCRIBE, 37)
        assert replica.try_query_any([peer_key]) is None
        magic = SUBSCRIPTION_MAGIC
        peer.sendall(struct.pack("<8Q", magic, 37, 0, 0, 1, 1, 10, 64))
        wait_until(lambda: replica.try_query_any([peer_key]) is not None)
        # The first event is legal in isolation. A bad final event must leave
        # the whole sequence-zero base available for resume.
        peer.sendall(
            struct.pack("<8Q", magic, 37, 2, 2, 0, 2, 10, 64)
            + struct.pack("<6Q", 1, short, 1, 3, short, 0)
        )
        assert_control_closed(peer)
        peer, request = accept()
        assert request == control_header(Operation.SUBSCRIBE, 37, reader=1, sequence=0)
        assert not replica.query([peer_key]).any()
        peer.sendall(
            struct.pack("<8Q", magic, 37, 1, 1, 0, 3, 10, 64)
            + struct.pack("<3Q", 1, short, 1)
        )
        wait_until(lambda: replica.query([peer_key]).all())


def test_snapshot_retries_then_falls_back_when_scan_outlives_log(snapshot_poll_probe):
    with ExitStack() as stack:
        count = 65536
        owner = NativeOwner(
            f"snapshot-fallback/{uuid4().hex}",
            37,
            count + 1,
            pin_window=10,
            log_capacity=1,
            credential=bytes(32),
        )
        stack.callback(owner.close)
        stack.callback(snapshot_poll_probe.snapshot_poll_step, -1)
        peer_keys = [struct.pack("<4Q", i, 0, 0, 0) for i in range(1, count + 1)]
        owner.publish(peer_keys, list(range(1, count + 1)))
        client = stack.enter_context(control_socket(owner.endpoint + ".sub"))
        snapshot_poll_probe.snapshot_poll_step(0)
        client.sendall(control_header(Operation.SUBSCRIBE, owner.epoch))

        def attempts():
            owner.absorb()
            return owner.absorb_stats()["owner_snapshot_scans"]

        for index in range(2):
            wait_until(lambda: snapshot_poll_probe.snapshot_poll_timeout() >= 0)
            assert attempts() == index + 1
            owner.retire(2 * index + 1, RETIRE_UNPUBLISH_ONLY)
            owner.retire(2 * index + 2, RETIRE_UNPUBLISH_ONLY)
            snapshot_poll_probe.snapshot_poll_step(1 if index == 0 else -1)
        stream = stack.enter_context(client.makefile("rb"))
        _, _, seq, n, snapshot, *_ = struct.unpack("<8Q", stream.read(64))
        assert (seq, n, snapshot) == (count + 4, count - 4, 1)
        assert list(struct.iter_unpack("<3Q", stream.read(n * 24))) == [
            (seq, short, 1) for short in range(5, count + 1)
        ]
        assert attempts() == 2
        assert owner.absorb_stats()["owner_snapshot_builds"] == 1


def test_cleanup_drain_times_out_once_when_ipc_owner_never_replies(caplog):
    endpoint = f"cleanup-drain/{uuid4().hex}"
    cleanup = CleanupQueue(timeout_ms=20, credential=bytes(32))
    done = threading.Event()
    worker = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind("\0" + endpoint)
            listener.listen()
            listener.settimeout(5)
            cleanup.enqueue(cleanup.create(endpoint, 1, 1, 1))
            client, _ = listener.accept()
            with client:

                def drain():
                    cleanup.close(drain=True)
                    done.set()

                worker = threading.Thread(target=drain)
                worker.start()
                assert done.wait(5), "hung IPC owner blocked cleanup shutdown"
        warnings = [
            record.getMessage()
            for record in caplog.records
            if "Peer L1 cleanup drain timed out" in record.getMessage()
        ]
        assert warnings == ["Peer L1 cleanup drain timed out. outstanding_cleanups=1"]
    finally:
        if worker is not None:
            worker.join(timeout=5)
        else:
            cleanup.close()


def test_delayed_cancel_cannot_release_newer_grant(owner_resources):
    owner = owner_resources.owner
    endpoint = f"cleanup-blocker/{uuid4().hex}"
    with ExitStack() as stack:
        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.bind("\0" + endpoint)
        listener.listen()
        listener.settimeout(5)
        cleanup = CleanupQueue(timeout_ms=5000, credential=bytes(32))
        stack.callback(cleanup.close)
        cleanup.enqueue(cleanup.create(endpoint, 1, 1, 1))
        blocked = stack.enter_context(listener.accept()[0])
        blocked.settimeout(5)
        stream = stack.enter_context(blocked.makefile("rb"))
        assert len(stream.read(80 + 32)) == 112

        channel = NativeOwnerChannel(owner.endpoint, owner.epoch, 9, cleanup)
        peer_keys = [make_peer_key(b"old grant"), make_peer_key(b"new grant")]
        owner.publish(peer_keys, [1, 2])
        old = channel.acquire_exact(peer_keys[:1])
        assert old is not None
        channel.cancel_unsubmitted(old.sequence)
        new = channel.acquire_exact(peer_keys[1:])
        assert new is not None and new.sequence > old.sequence
        assert owner.refs == 2
        blocked.sendall(struct.pack("<2Q", 1, 0))
        drain(cleanup)
        assert owner.refs == 1
        retried = channel.acquire_exact(peer_keys[1:], sequence=new.sequence)
        assert retried is not None and retried.block_ids == new.block_ids
        channel.cancel_unsubmitted(new.sequence)
        cleanup.close(drain=True)
        assert owner.refs == 0


@pytest.mark.parametrize("peers", [2, 64, 65])
def test_first_misses_match_exhaustive_placement_across_group_starts(peers):
    with ExitStack() as stack:
        owners = [
            NativeOwner(f"bounds/{uuid4().hex}", epoch, 32, credential=bytes(32))
            for epoch in (7, 8)
        ]
        for owner in owners:
            stack.callback(owner.close)
        # Interleave full group starts for 16- and 4-token blocks.
        starts = np.array([0, 0, 4, 8, 12, 16, 16], dtype=np.int64)
        peer_keys = [
            make_peer_key(f"g{i % 2}/{i}/{start}".encode())
            for i, start in enumerate(starts)
        ]
        owners[0].publish(peer_keys[:5], list(range(1, 6)))
        owners[1].publish(peer_keys, list(range(1, 8)))
        members = [(owners[0].endpoint, 7, 32)] * (peers - 1) + [
            (owners[1].endpoint, 8, 32)
        ]
        replica = PlacementReplica(members, credential=bytes(32))
        stack.callback(replica.close)
        wait_until(lambda: replica.try_query_any(peer_keys) is not None)
        selected = [peers - 1, 0]
        matrix = replica.query(peer_keys)[:, selected]
        expected = [
            next((start for start, hit in zip(starts, col) if not hit), -1)
            for col in matrix.T
        ]
        assert expected == [-1, 16]
        assert replica.first_misses(peer_keys, starts, selected).tolist() == expected


def placement_frame(seq, snapshot, generation, window, capacity, events=()):
    return struct.pack(
        "<8Q",
        SUBSCRIPTION_MAGIC,
        37,
        seq,
        len(events),
        snapshot,
        generation,
        window,
        capacity,
    ) + b"".join(struct.pack("<3Q", *event) for event in events)


def feed_reader(stack, endpoint, session, auth=bytes(32)):
    sock = stack.enter_context(control_socket(endpoint))
    sock.sendall(control_header(Operation.SUBSCRIBE, session, credential=auth))
    sock.settimeout(15)
    return sock


def read_envelope(stream, session, kind):
    while True:
        magic, actual, slot, record = FEED_ENVELOPE.unpack(
            stream.read(FEED_ENVELOPE.size)
        )
        assert magic == FEED_MAGIC and actual == session and slot == 0
        if record != 2 or kind == 2:
            assert record == kind
            return


def test_relay_attach_cursor_empty_updates_and_upstream_gap():
    upstream, feed = (f"index/{uuid4().hex}" for _ in range(2))
    owners = [(upstream, 37, 2)]
    auth = make_peer_key(b"relay credential")
    a, b = [struct.pack("<4Q", i, 0, 0, 0) for i in (11, 12)]
    with ExitStack() as stack:
        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.settimeout(3)
        listener.bind("\0" + upstream + ".sub")
        listener.listen()
        relay = native.PlacementRelay(feed, owners, credential=auth)
        stack.callback(relay.close)
        reader = PlacementReplica(owners, credential=auth, feed=(feed, relay.session))
        stack.callback(reader.close)

        def accept_snapshot_request():
            sock = stack.enter_context(listener.accept()[0])
            sock.settimeout(3)
            stream = stack.enter_context(sock.makefile("rb"))
            assert stream.read(80) == control_header(
                Operation.SUBSCRIBE, 37, credential=auth
            )
            return sock

        owner = accept_snapshot_request()
        owner.sendall(
            placement_frame(8, 1, 1, 5, 17, [(8, 11, 1)])
            + placement_frame(9, 0, 2, 4, 13, [(9, 12, 1)])
        )
        wait_until(lambda: reader.query([a, b]).all())
        assert_control_closed(feed_reader(stack, feed, relay.session))
        wire = feed_reader(stack, feed, relay.session, auth)
        stream = stack.enter_context(wire.makefile("rb"))
        read_envelope(stream, relay.session, 0)
        assert struct.unpack("<8Q", stream.read(64)) == (
            SUBSCRIPTION_MAGIC,
            37,
            9,
            2,
            1,
            2,
            4,
            13,
        )
        assert sorted(struct.iter_unpack("<3Q", stream.read(48))) == [
            (9, 11, 1),
            (9, 12, 1),
        ]
        frames = [
            placement_frame(10, 0, 2, 4, 13, [(10, 11, 0)]),
            placement_frame(10, 0, 3, 4, 13),
            placement_frame(10, 0, 3, 4, 13),
            placement_frame(10, 0, 3, 4, 0),
        ]
        owner.sendall(b"".join(frames))
        for frame in frames:
            read_envelope(stream, relay.session, 0)
            assert stream.read(len(frame)) == frame
        wait_until(lambda: reader.capacity(0) == 0 and reader.generation(0) == 3)
        assert reader.query([a, b]).ravel().tolist() == [0, 1]
        assert reader.pin_window(0) == 4

        owner.sendall(placement_frame(12, 0, 4, 4, 9, [(12, 11, 1)]))
        read_envelope(stream, relay.session, 1)
        owner = accept_snapshot_request()
        wait_until(lambda: reader.try_query_any([b]) is None)
        assert not reader.query([b]).any()
        owner.sendall(placement_frame(12, 1, 4, 2, 9, [(12, 11, 1)]))
        wait_until(lambda: reader.query([a, b]).ravel().tolist() == [1, 0])
        assert reader.capacity(0) == 9


def test_feed_masks_lost_slot_and_rejects_slot_order_from_an_old_session():
    auth = bytes(32)
    keys = [make_peer_key(bytes([i])) for i in range(2)]
    with ExitStack() as stack:

        def start_owner(endpoint, epoch, key):
            owner = NativeOwner(
                endpoint, epoch, 8, pin_cap=5, protected_cap=3, credential=auth
            )
            stack.callback(owner.close)
            owner.publish([key], [1])
            return owner

        owners = [start_owner(f"index/{uuid4().hex}", 37, key) for key in keys]
        peers = [(owner.endpoint, owner.epoch, 8) for owner in owners]
        endpoint = f"index/{uuid4().hex}"

        def start_feed(peers):
            relay = native.PlacementRelay(endpoint, peers, credential=auth)
            stack.callback(relay.close)
            reader = PlacementReplica(
                peers, credential=auth, feed=(endpoint, relay.session)
            )
            stack.callback(reader.close)
            return relay, reader

        relay, reader = start_feed(peers)
        wait_until(lambda: reader.query(keys).tolist() == [[1, 0], [0, 1]])
        assert [reader.capacity(i) for i in range(2)] == [3, 3]
        owners[0].close()
        replacement = start_owner(owners[0].endpoint, 38, keys[0])

        def subscribed_to_replacement():
            replacement.absorb()
            return replacement.absorb_stats()["owner_subscriptions"] > 0

        wait_until(subscribed_to_replacement)
        wait_until(lambda: reader.query(keys).tolist() == [[0, 0], [0, 1]])
        assert reader.try_query_any(keys) is None
        assert reader.capacity(0) == 0
        relay.close()
        wait_until(lambda: not reader.query(keys).any())
        assert [reader.capacity(i) for i in range(2)] == [0, 0]
        new_peers = [peers[1], (replacement.endpoint, replacement.epoch, 8)]
        new_relay, new_reader = start_feed(new_peers)
        assert new_relay.session != relay.session
        assert_control_closed(feed_reader(stack, endpoint, relay.session))
        wait_until(lambda: new_reader.query(keys).tolist() == [[0, 1], [1, 0]])
        assert reader.try_query_any(keys) is None
        assert not reader.query(keys).any()


def test_reader_backlog_overflow_closes_and_recovers_from_a_smaller_snapshot():
    auth = bytes(32)
    with ExitStack() as stack:
        owners = [
            NativeOwner(f"index/{uuid4().hex}", 37, 16, credential=auth)
            for _ in range(2)
        ]
        for owner in owners:
            stack.callback(owner.close)
        owner = owners[0]
        endpoint = f"index/{uuid4().hex}"
        peers = [(o.endpoint, o.epoch, 16) for o in owners]
        # Fits two snapshot headers plus two events in total.
        relay = native.PlacementRelay(
            endpoint, peers, credential=auth, backlog_bytes=224
        )
        stack.callback(relay.close)
        reader = PlacementReplica(
            peers, credential=auth, feed=(endpoint, relay.session)
        )
        stack.callback(reader.close)
        keys = [make_peer_key(bytes([i])) for i in range(10)]
        wait_until(lambda: reader.try_query_any(keys) is not None)
        for i in range(3):
            owner.publish([keys[i]], [i + 1])
            wait_until(lambda i=i: reader.query(keys)[i, 0])
        # Each snapshot fits alone. Their sum closes only the late subscriber.
        assert_control_closed(feed_reader(stack, endpoint, relay.session))
        assert reader.query(keys[:3])[:, 0].all()
        owner.retire(1, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: not reader.query(keys[:1]).any())
        reader_wire = feed_reader(stack, endpoint, relay.session)
        stream = stack.enter_context(reader_wire.makefile("rb"))
        assert len(stream.read(224)) == 224
        # A seven-event delta also overflows an attached reader.
        owner.publish(keys[3:], list(range(4, 11)))
        heartbeat = FEED_ENVELOPE.pack(FEED_MAGIC, relay.session, 0, 2)
        rest = stream.read()
        assert (heartbeat * (len(rest) // len(heartbeat) + 1)).startswith(rest)
        wait_until(lambda: not reader.query(keys).any())
        assert reader.try_query_any(keys) is None
        for block in range(2, 9):
            owner.retire(block, RETIRE_UNPUBLISH_ONLY)
        wait_until(lambda: reader.query(keys)[:, 0].tolist() == [0] * 8 + [1, 1])


def test_feed_heartbeat_and_silent_connection_masks_ready_peer():
    endpoint, silent = (f"index/{uuid4().hex}" for _ in range(2))
    with ExitStack() as stack:
        relay = native.PlacementRelay(endpoint, [], credential=bytes(32))
        stack.callback(relay.close)
        heartbeat = stack.enter_context(
            feed_reader(stack, endpoint, relay.session).makefile("rb")
        )
        read_envelope(heartbeat, relay.session, 2)

        listener = stack.enter_context(
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        )
        listener.bind("\0" + silent)
        listener.listen()
        listener.settimeout(5)
        reader = PlacementReplica(
            [("unused", 37, 1)], credential=bytes(32), feed=(silent, relay.session)
        )
        stack.callback(reader.close)
        wire = stack.enter_context(listener.accept()[0])
        wire.settimeout(15)
        stream = stack.enter_context(wire.makefile("rb"))
        assert stream.read(80) == control_header(Operation.SUBSCRIBE, relay.session)
        key = struct.pack("<4Q", 11, 0, 0, 0)
        wire.sendall(
            FEED_ENVELOPE.pack(FEED_MAGIC, relay.session, 0, 0)
            + placement_frame(1, 1, 1, 2, 3, [(1, 11, 1)])
        )
        assert stream.read(1) == b""
        assert not reader.query([key]).any()
        assert reader.try_query_any([key]) is None
        assert reader.take_invalidations() == [0]
        assert reader.take_invalidations() == []
