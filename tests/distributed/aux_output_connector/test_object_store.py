# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import regex as re
from safetensors.numpy import save

from tests.distributed.aux_output_connector.utils import (
    DictObjectStore,
    FakeMooncake,
    fake_store,
    wait_for_writer,
)
from vllm.distributed.aux_output_connector import object_store
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjectWriter,
    AuxSampleReleaser,
    MooncakeAuxObjectStore,
    aux_namespace_prefix,
    aux_prefix,
    create_aux_object_store,
    read_aux_rows,
)
from vllm.distributed.aux_output_connector.store import BlockObjectStoreError

pytestmark = pytest.mark.cpu_test


def _rows(start, n, dtype=np.uint8):
    return (np.arange(start, start + n)[:, None, None] + np.zeros((1, 2, 3))).astype(
        dtype
    )


def _stored(blocks):
    _, store = fake_store()
    keys = [f"job/g/{i}" for i in range(len(blocks))]
    store.put_batch(keys, [save({"routed_experts": block}) for block in blocks])
    return store, keys


@pytest.mark.parametrize(
    "num_objects,dtype",
    [(3, np.uint8), (3, np.uint16), (0, np.uint8)],
    ids=["uint8", "uint16", "no-keys"],
)
def test_read_aux_rows_concatenates_objects_in_key_order(num_objects, dtype):
    store, keys = _stored([_rows(4 * i, 4, dtype) for i in range(num_objects)])
    rows = read_aux_rows(store, keys[::-1], "routed_experts")
    assert len(rows) == 4 * num_objects
    if num_objects:
        assert rows.dtype == dtype
        np.testing.assert_array_equal(
            rows, np.concatenate([_rows(8, 4), _rows(4, 4), _rows(0, 4)])
        )


def test_read_aux_rows_waits_for_an_object_through_a_write_stall(monkeypatch):
    store, keys = _stored([_rows(0, 4)])
    late = save({"routed_experts": _rows(4, 4)})
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds
        if now[0] >= 599.0 and store.get("job/g/late") is None:
            store.put_batch(["job/g/late"], [late])

    monkeypatch.setattr(
        object_store, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    rows = read_aux_rows(store, [*keys, "job/g/late"], "routed_experts")
    np.testing.assert_array_equal(rows, _rows(0, 8))
    assert now[0] >= 599.0


@pytest.mark.parametrize(
    "missing",
    ["job/g/1", "job/g/2", "job/h/1"],
    ids=["its-key", "other-key-of-its-namespace", "other-namespace"],
)
def test_read_aux_rows_stops_at_the_drop_marker_of_the_key(monkeypatch, missing):
    store, keys = _stored([_rows(0, 4)])
    store.put_batch(["job/g/1.dropped"], [b"not written within 1 s"])
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(
        object_store, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    marked = missing == "job/g/1"
    error = "dropped it: not written within 1 s" if marked else "after 600"
    with pytest.raises(BlockObjectStoreError, match=error):
        read_aux_rows(store, [*keys, missing], "routed_experts")
    assert (now[0] == 0.0) == marked


def test_read_aux_rows_raises_for_a_missing_object():
    store, keys = _stored([_rows(0, 4)])
    with pytest.raises(BlockObjectStoreError, match="'job/g/gone' is missing"):
        read_aux_rows(store, [*keys, "job/g/gone"], "routed_experts", timeout_s=0.05)


@pytest.fixture
def mooncake(tmp_path, monkeypatch):
    paths = {}
    for name, mode, segment_size in (
        ("kv", "standalone-store", 0),
        ("objects", "standalone-store", 0),
        ("embedded", "embedded", 1 << 20),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "master_server_address": f"{name}-master:50051",
                    "mode": mode,
                    "global_segment_size": segment_size,
                }
            )
        )
        paths[name] = str(path)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", paths["kv"])
    clients = []

    def make_client():
        clients.append(FakeMooncake())
        return clients[-1]

    store_module = types.ModuleType("mooncake.store")
    store_module.MooncakeDistributedStore = make_client  # type: ignore[attr-defined]
    store_module.ReplicateConfig = SimpleNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", types.ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)
    connected = []
    monkeypatch.setattr(
        "vllm.distributed.mooncake_store.setup_mooncake_store",
        lambda store, config, hostname: connected.append(config.master_server_address),
    )
    return paths, connected, clients


@pytest.mark.parametrize("name", [None, "objects"], ids=["environment", "argument"])
def test_store_connects_to_the_master_of_its_config(mooncake, name):
    paths, connected, _ = mooncake
    MooncakeAuxObjectStore.create(None if name is None else paths[name])
    assert connected == [f"{name or 'kv'}-master:50051"]


@pytest.mark.parametrize("hard_pin", [None, True], ids=["default", "hard-pin"])
def test_store_writes_objects_pinned_as_configured(mooncake, hard_pin):
    _, _, clients = mooncake
    store = MooncakeAuxObjectStore.create(
        **({} if hard_pin is None else {"hard_pin": hard_pin})
    )
    store.put_batch(["job/g/0"], [b"rows"])
    assert [config.with_hard_pin for config in clients[0].configs] == [bool(hard_pin)]
    assert store.get("job/g/0") == b"rows"


def test_store_refuses_a_mode_other_than_standalone_store(mooncake):
    paths, connected, clients = mooncake
    with pytest.raises(ValueError, match="standalone-store"):
        MooncakeAuxObjectStore.create(paths["embedded"])
    assert connected == [] and clients == []


def test_store_is_created_by_name_with_its_extra_config(mooncake):
    paths, connected, _ = mooncake
    store = create_aux_object_store("mooncake", {"config_path": paths["objects"]})
    assert isinstance(store, MooncakeAuxObjectStore)
    assert connected == ["objects-master:50051"]
    other = create_aux_object_store(
        f"{DictObjectStore.__module__}.DictObjectStore", {"bucket": "b"}
    )
    assert isinstance(other, DictObjectStore) and other.extra_config == {"bucket": "b"}
    for name in ("Mooncake", ".Store", "pkg."):
        with pytest.raises(ValueError, match=f"object_store {name!r}"):
            create_aux_object_store(name, {})


@pytest.mark.parametrize(
    "code,error",
    [(-200, BlockObjectStoreError), (-900, RuntimeError), (-600, RuntimeError)],
    ids=["no-room", "rpc-failed", "invalid-params"],
)
def test_store_retries_only_puts_mooncake_has_no_room_for(code, error):
    client, store = fake_store(code)
    with pytest.raises(error, match=f"from 'g/0': {code}") as exc_info:
        store.put_batch(["g/0"], [b"rows"])
    if error is RuntimeError:
        assert not isinstance(exc_info.value, BlockObjectStoreError)
        # The writer drops the batch at once instead of retrying it.
        writer = AuxObjectWriter(store, timeout_s=60)
        writer.put(_objects("g/0"))
        writer.close()
        writer._thread.join(10)
        # Its drop marker is attempted on drop and once more before closing.
        assert client.writes == [["g/0"], ["g/0"], ["g/0.dropped"], ["g/0.dropped"]]
        assert not client.objects


def test_store_raises_when_mooncake_fails_to_remove_a_prefix():
    client, store = fake_store()
    client.remove_by_regex = lambda pattern, force: -900  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="under 'job/g/': -900"):
        store.remove_prefix(aux_namespace_prefix("job", "g"))


def test_objects_round_trip_through_a_store_other_than_mooncake():
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    rows = _rows(0, 4)
    writer.put([("job/g/0", {"routed_experts": rows}), ("job/h/0", {"x": rows})])
    wait_for_writer(writer)
    np.testing.assert_array_equal(
        read_aux_rows(store, ["job/g/0"], "routed_experts"), rows
    )
    store.remove_prefix(aux_namespace_prefix("job", "g"))
    assert list(store.objects) == ["job/h/0"]
    writer.close()


_ECMASCRIPT_SYNTAX_CHARACTERS = set("^$\\.*+?()[]{}|")


def _released(prefix, keys, kind="mooncake"):
    if kind == "dict":
        store = client = DictObjectStore()
    else:
        client, store = fake_store()
    store.put_batch(keys, [b"rows"] * len(keys))
    store.remove_prefix(prefix)
    for pattern in getattr(client, "patterns", []):
        assert set(re.findall(r"\\(.)", pattern)) <= _ECMASCRIPT_SYNTAX_CHARACTERS
    return [key for key in keys if key not in client.objects]


@pytest.mark.parametrize(
    "prefix,namespace",
    [
        ("job", "g"),
        ("run-1", "g_1/s-0"),
        ("p+q*r?", "g"),
        ("(p)[q]{r}", "g"),
        ("p|q^r$", "g"),
        ("p#1 &~", "g"),
        ("p\\q", "g"),
    ],
    ids=[
        "plain",
        "nested",
        "quantifiers",
        "groups",
        "anchors",
        "punctuation",
        "backslash",
    ],
)
@pytest.mark.parametrize("kind", ["mooncake", "dict"])
def test_release_prefixes_remove_exactly_their_keys(prefix, namespace, kind):
    prefixes = [aux_prefix(prefix), aux_namespace_prefix(prefix, namespace)]
    keys = [
        f"{prefix}/{namespace}/ab",
        f"{prefix}/{namespace}/tail-cd",
        f"{prefix}/{namespace}x/ab",
        f"{prefix}x/{namespace}/ab",
        f"x{prefix}/{namespace}/ab",
    ]
    assert [_released(p, keys, kind) for p in prefixes] == [keys[:3], keys[:2]]


def test_release_prefixes_match_dots_literally():
    keys = ["a.b/g.0/ab", "axb/g.0/ab", "a.b/gx0/ab"]
    assert _released(aux_prefix("a.b"), keys) == [keys[0], keys[2]]
    assert _released(aux_namespace_prefix("a.b", "g.0"), keys) == keys[:1]


@pytest.mark.parametrize(
    "namespace,released",
    [("g", [0, 1, 2, 3, 4]), ("g/0", [1, 2, 3])],
    ids=["parent", "nested"],
)
def test_namespace_prefix_covers_the_namespaces_nested_in_it(namespace, released):
    keys = ["p/g/ab", "p/g/0/ab", "p/g/0/tail-cd", "p/g/0/1/ab", "p/g/01/ab", "p/g0/ab"]
    assert _released(aux_namespace_prefix("p", namespace), keys) == [
        keys[i] for i in released
    ]


_A, _B = ("p/g/a", 0, 16), ("p/g/b", 16, 32)
_S0, _S1, _S2 = ("p/g/s0", 32, 48), ("p/g/s1", 32, 48), ("p/g/s2", 32, 48)
_KEYS = [
    "p/g/a",
    "p/g/b",
    "p/g/s0",
    "p/g/s1",
    "p/g/s2",
    "p/g/tail/t",
    "p/g/x/k",
    "p/f/y",
    "p/h/z",
]


@pytest.mark.parametrize(
    "shared,steps,removed",
    [
        (
            32,
            [
                ("add", 0, [_A, _B, _S0]),
                ("add", 1, [_A, _B, _S1]),
                ("release", 0, None),
            ],
            ["p/g/s0"],
        ),
        (
            40,
            [
                ("add", 0, [_A, _B, _S0, ("p/g/tail/t", 48, 50)]),
                ("release", 0, None),
            ],
            ["p/g/tail/t"],
        ),
        (
            32,
            [
                ("add", 0, [_A, _B, _S0]),
                ("add", 1, [_A]),
                ("add", 2, [_A, _B, _S2]),
                ("release", 0, None),
                ("release", 2, None),
            ],
            ["p/g/s0", "p/g/s2"],
        ),
        (
            32,
            [
                ("add", 0, [_S0]),
                ("add", 0, [_S0, ("p/g/tail/t", 48, 50)]),
                ("add", 1, [_S0]),
                ("release", 0, None),
                ("release", 0, None),
            ],
            ["p/g/tail/t"],
        ),
        (
            32,
            [
                ("add", 0, [_S0]),
                ("add", 0, [_S0]),
                ("add", 1, [_S1]),
                ("release", 0, None),
                ("add", 0, [_S2]),
                ("release", 0, None),
            ],
            ["p/g/s0"],
        ),
        (
            32,
            [
                ("add", 0, None),
                ("add", 0, [_A, _S0, ("p/g/gone", 48, 64)]),
                ("release", 0, None),
            ],
            ["p/g/s0"],
        ),
        (
            32,
            [
                ("add", 1, [_A, _B, _S1]),
                ("release", 2, None),
                ("release", 1, None),
                ("release", 0, None),
            ],
            [key for key in _KEYS if key.startswith("p/g/")],
        ),
    ],
    ids=[
        "own-objects-removed-prompt-kept",
        "block-across-the-shared-prefix-kept",
        "prompt-kept-for-a-partial-listing",
        "listed-by-another-sample-kept",
        "turns-count-once-late-add-ignored",
        "no-listing-and-missing-key",
        "last-release-removes-namespace",
    ],
)
@pytest.mark.parametrize("kind", ["mooncake", "dict"])
def test_sample_releaser_removes_objects_no_sample_lists(shared, steps, removed, kind):
    if kind == "dict":
        store = client = DictObjectStore()
    else:
        client, store = fake_store()
    store.put_batch(_KEYS, [b"rows"] * len(_KEYS))
    releaser = AuxSampleReleaser(
        store, "p", "g", num_samples=3, num_shared_tokens=shared
    )
    for op, sample, objects in steps:
        if op == "add":
            releaser.add(sample, objects)
        else:
            releaser.release(sample)
    assert sorted(client.objects) == sorted(set(_KEYS) - set(removed))


def test_sample_releaser_retries_a_failed_namespace_removal():
    client, store = fake_store()
    store.put_batch(_KEYS, [b"rows"] * len(_KEYS))
    releaser = AuxSampleReleaser(store, "p", "g", num_samples=1, num_shared_tokens=0)
    remove_prefix = store.remove_prefix
    store.remove_prefix = Mock(side_effect=RuntimeError("down"))
    with pytest.raises(RuntimeError):
        releaser.release(0)
    store.remove_prefix = remove_prefix
    releaser.release(0)
    assert sorted(client.objects) == ["p/f/y", "p/h/z"]


def _objects(*keys):
    return [(key, {"routed_experts": np.zeros((1, 1), np.uint8)}) for key in keys]


def _writer(put, timeout_s=10.0):
    client, store = fake_store()
    put_batch = client.put_batch
    client.put_batch = lambda keys, values, config: (
        put(keys) or put_batch(keys, values, config)
    )
    return client, store, AuxObjectWriter(store, timeout_s=timeout_s)


def test_writer_writes_a_batch_a_store_refused_once():
    refusals: list[int] = []
    release = threading.Event()

    def put(keys):
        if refusals:
            return None
        refusals.append(1)
        release.wait(10)
        return -200

    client, _, writer = _writer(put)
    writer.put(_objects("g/0"))
    writer.put(_objects("h/0"))
    # Queuing never waits for the store.
    assert not release.is_set() and not client.objects
    release.set()
    wait_for_writer(writer)
    assert list(client.objects) == ["g/0", "h/0"] and refusals == [1]
    writer.close()
    writer._thread.join(10)
    assert client.closed


@pytest.mark.parametrize(
    "failure,reason",
    [("refused", BlockObjectStoreError), ("raises", RuntimeError)],
    ids=["refused-to-deadline", "put-raises"],
)
def test_writer_drops_only_the_batch_it_cannot_write(monkeypatch, failure, reason):
    logger = Mock()
    monkeypatch.setattr(object_store, "logger", logger)
    refusals = []
    queued = threading.Event()

    def put(keys):
        if keys != ["g/0"]:
            return None
        if failure == "raises":
            queued.wait(5)
            raise RuntimeError("put failed")
        refusals.append(time.monotonic())
        return -200

    client, store, writer = _writer(put, 2.0)
    start = time.monotonic()
    writer.put(_objects("g/0"))
    if failure == "refused":
        time.sleep(1.0)
    # Queued behind the failing batch, with time left to be written.
    writer.put(_objects("g/1", "h/0"))
    queued.set()
    wait_for_writer(writer)
    # Its keys are missing and get a drop marker, and later
    # objects of its namespace are written.
    assert list(client.objects) == ["g/0.dropped", "g/1", "h/0"]
    assert client.writes[-1] == ["g/1", "h/0"]
    assert len(read_aux_rows(store, ["g/1"], "routed_experts", timeout_s=0)) == 1
    logged_text = "put failed" if failure == "raises" else "Mooncake failed to"
    with pytest.raises(BlockObjectStoreError, match=f"dropped it: {logged_text}"):
        read_aux_rows(store, ["g/0"], "routed_experts", timeout_s=5)
    ((_, _, key, logged), _) = logger.error.call_args
    assert key == "g/0" and isinstance(logged, reason)
    assert logger.error.call_count == 1
    assert writer.take_dropped() == ["g/0"] and writer.take_dropped() == []
    if refusals:
        # Refusals are retried until the deadline, the last one less than a
        # retry interval before it.
        assert refusals[-1] - start >= 1.7
    # A batch queued after the failure is written as well.
    writer.put(_objects("g/2", "h/1"))
    wait_for_writer(writer)
    assert list(client.objects) == ["g/0.dropped", "g/1", "h/0", "g/2", "h/1"]
    assert logger.error.call_count == 1
    writer.close()
    writer._thread.join(10)


def test_writer_deadline_counts_from_queueing():
    # A batch queued behind a slow one keeps the deadline it was queued with.
    refusals: list[float] = []

    def put(keys):
        if keys == ["g/0"]:
            time.sleep(1.5)
            return None
        if keys == ["h/0"]:
            refusals.append(time.monotonic())
        return -200

    client, _, writer = _writer(put, 2.0)
    writer.put(_objects("g/0"))
    time.sleep(0.3)
    queued = time.monotonic()
    writer.put(_objects("h/0"))
    wait_for_writer(writer)
    assert list(client.objects) == ["g/0"]
    # Counted from the start of its write, the last refusal would come more
    # than 3 s after queueing.
    assert 1.5 <= refusals[-1] - queued < 2.5
    writer.close()


def test_writer_close_writes_the_queued_batches():
    client, _, writer = _writer(lambda keys: time.sleep(0.1))
    writer.put(_objects("g/0", "h/0"))
    writer.put(_objects("k/0"))
    writer.close()
    assert list(client.objects) == ["g/0", "h/0", "k/0"] and client.closed
    # One store call per batch.
    assert client.writes == [["g/0", "h/0"], ["k/0"]]


def test_writer_drops_the_batches_queued_behind_a_put_that_does_not_return(
    monkeypatch,
):
    logger = Mock()
    monkeypatch.setattr(object_store, "logger", logger)
    release = threading.Event()
    calls = []

    def put(keys):
        calls.append(keys)
        return release.wait(30) and None

    client, _, writer = _writer(put, 1.0)
    writer.put(_objects("g/0"))
    writer.put(_objects("h/0"))
    writer.put(_objects("h/1"))
    time.sleep(1.2)
    # Past their deadline the batches queued behind the put that does not
    # return are dropped, and the writer no longer holds their objects. While
    # the put has not returned, queuing does not wait.
    start = time.monotonic()
    k0 = _objects("k/0")
    writer.put(k0)
    assert time.monotonic() - start < 0.5
    assert [batch.objects for batch in writer._pending] == [k0]
    assert logger.error.call_count == 2
    # Closing waits for the put until the last deadline only.
    start = time.monotonic()
    writer.close()
    assert time.monotonic() - start < 1.5
    # The writer thread closes the store once the put returns, and writes
    # none of the dropped batches.
    assert not client.closed
    release.set()
    writer._thread.join(10)
    assert client.closed
    assert calls == [["g/0"], ["h/0.dropped", "h/1.dropped", "k/0.dropped"]]
    assert logger.error.call_count == 3


@pytest.mark.parametrize(
    "stuck,written",
    [
        (False, ["g/0", "h/0", "k/0"]),
        (True, ["g/0", "h/0.dropped", "k/0.dropped"]),
    ],
    ids=["write-ends", "store-stuck"],
)
def test_writer_blocks_a_full_queue_until_a_write_ends_or_misses_its_deadline(
    monkeypatch, stuck, written
):
    monkeypatch.setattr(object_store, "_MAX_QUEUED_BATCHES", 1)
    release = threading.Event()
    client, _, writer = _writer(
        lambda keys: (release.wait(30) and None) if keys == ["g/0"] else None, 2.0
    )
    writer.put(_objects("g/0"))
    if not stuck:
        threading.Timer(0.2, release.set).start()
    else:
        time.sleep(0.5)
    start = time.monotonic()
    writer.put(_objects("h/0"))
    waited = time.monotonic() - start
    if stuck:
        # The wait ends at the deadline of the head, not one timeout later.
        assert 1.0 <= waited < 2.0
    else:
        assert release.is_set() and waited < 1.5
    # Behind a stuck store the next put does not wait another deadline.
    start = time.monotonic()
    writer.put(_objects("k/0"))
    assert time.monotonic() - start < (0.5 if stuck else 1.5)
    # Behind a stuck store only the put that did not return lands, late.
    release.set()
    wait_for_writer(writer)
    writer.close()
    writer._thread.join(10)
    assert list(client.objects) == written


def test_writer_does_not_block_while_the_store_refuses_every_write(monkeypatch):
    monkeypatch.setattr(object_store, "_MAX_QUEUED_BATCHES", 2)
    accept = threading.Event()
    client, _, writer = _writer(lambda keys: None if accept.is_set() else -200, 1.0)
    writer.put(_objects("g/0"))
    writer.put(_objects("g/1"))
    # The first full queue waits until the head misses its deadline.
    start = time.monotonic()
    writer.put(_objects("g/2"))
    assert time.monotonic() - start >= 0.5
    # From then on queuing never waits, over several deadlines, also when it
    # finds the queue full.
    longest, fullest, start = 0.0, 0, time.monotonic()
    while time.monotonic() - start < 3.5:
        with writer._cond:
            fullest = max(fullest, writer._num_queued())
        before = time.monotonic()
        writer.put(_objects(f"h/{before}"))
        longest = max(longest, time.monotonic() - before)
        time.sleep(0.01)
    assert longest < 0.5 and fullest == 2
    # A put that lands ends it: batches are written again.
    accept.set()
    wait_for_writer(writer)
    writer.put(_objects("k/0"))
    writer.put(_objects("k/1"))
    wait_for_writer(writer)
    assert {"k/0", "k/1"} <= set(client.objects)
    writer.close()


def test_writer_keeps_the_batches_queued_while_the_store_fails():
    accept = threading.Event()
    client, _, writer = _writer(lambda keys: None if accept.is_set() else -200, 1.0)
    writer.put(_objects("g/0"))
    # g/0 misses its deadline: the store is failing.
    wait_for_writer(writer)
    for key in ("h/0", "h/1", "h/2"):
        writer.put(_objects(key))
    # The store recovers before their deadline: all of them are written.
    accept.set()
    wait_for_writer(writer)
    assert {"h/0", "h/1", "h/2"} <= set(client.objects)
    assert "g/0" not in client.objects
    writer.close()


@pytest.mark.parametrize("caller", [False, True], ids=["alone", "behind-a-caller"])
def test_writer_does_not_mark_a_batch_that_lands_after_its_deadline(caller):
    land = threading.Event()
    client, _, writer = _writer(lambda keys: land.wait(30) and None, 1.0)
    writer.put(_objects("g/A"))
    time.sleep(1.2)
    if caller:
        writer.put(_objects("h/0"))
    land.set()
    wait_for_writer(writer)
    writer.close()
    writer._thread.join(10)
    # Its put decides: it landed, so the store is not failing.
    assert sorted(client.objects) == ["g/A", "h/0"][: 1 + caller]
    assert not writer._failing


def test_writer_waits_on_a_full_queue_again_once_a_put_lands(monkeypatch):
    monkeypatch.setattr(object_store, "_MAX_QUEUED_BATCHES", 2)
    land, release = threading.Event(), threading.Event()

    def put(keys):
        if keys == ["f/0"]:
            return -200
        if keys == ["g/0"]:
            land.wait(30)
        elif keys == ["k/0"]:
            release.wait(30)
        return None

    client, _, writer = _writer(put, 1.0)
    writer.put(_objects("f/0"))
    wait_for_writer(writer)
    # f/0 missed its deadline; g/0 lands after its own, with no other put.
    writer.put(_objects("g/0"))
    time.sleep(1.2)
    land.set()
    wait_for_writer(writer)
    writer.put(_objects("k/0"))
    writer.put(_objects("k/1"))
    threading.Timer(0.5, release.set).start()
    start = time.monotonic()
    writer.put(_objects("k/2"))
    assert release.is_set() and time.monotonic() - start >= 0.3
    wait_for_writer(writer)
    writer.close()
    writer._thread.join(10)
    assert {"g/0", "k/0", "k/1", "k/2"} <= set(client.objects)
    assert "g/0.dropped" not in client.objects


def test_writer_does_not_spin_behind_a_batch_that_expired_during_a_marker_write(
    monkeypatch,
):
    monkeypatch.setattr(object_store, "_MAX_QUEUED_BATCHES", 2)
    land, in_marker, release = threading.Event(), threading.Event(), threading.Event()

    def put(keys):
        if keys == ["g/A"]:
            land.wait(30)
        elif keys[0].endswith(".dropped"):
            in_marker.set()
            release.wait(30)
        return None

    _, _, writer = _writer(put, 2.0)
    writer.put(_objects("g/A"))
    writer.put(_objects("g/B"))
    time.sleep(2.2)
    writer.put(_objects("g/C"))
    # g/A lands late; the writer then writes the drop marker of g/B.
    land.set()
    assert in_marker.wait(5)
    writer.put(_objects("g/D"))
    start = time.thread_time()
    writer.put(_objects("g/E"))
    assert time.thread_time() - start < 0.2
    release.set()
    writer.close()
    writer._thread.join(10)


def test_writer_writes_a_refused_drop_marker_after_the_next_put_that_lands():
    accept = threading.Event()
    attempts: list[list[str]] = []

    def put(keys):
        attempts.append(keys)
        return None if accept.is_set() else -200

    client, _, writer = _writer(put, 1.0)
    writer.put(_objects("g/0"))
    deadline = time.monotonic() + 5
    while ["g/0.dropped"] not in attempts and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ["g/0.dropped"] in attempts and "g/0.dropped" not in client.objects
    accept.set()
    writer.put(_objects("h/0"))
    wait_for_writer(writer)
    writer.close()
    writer._thread.join(10)
    assert {"h/0", "g/0.dropped"} <= set(client.objects)


def test_writer_removes_stale_drop_marker_before_rewriting_a_key():
    drop_once = [True]
    in_rewrite, release = threading.Event(), threading.Event()

    def put(keys):
        if keys == ["g/0"]:
            if drop_once[0]:
                drop_once[0] = False
                return -900
            in_rewrite.set()
            release.wait(10)
        return None

    client, store, writer = _writer(put, 5.0)
    writer.put(_objects("g/0"))
    deadline = time.monotonic() + 5
    while "g/0.dropped" not in client.objects and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "g/0.dropped" in client.objects and "g/0" not in client.objects
    writer.put(_objects("g/0"))
    assert in_rewrite.wait(5)
    assert "g/0.dropped" not in client.objects
    timer = threading.Timer(0.2, release.set)
    timer.start()
    rows = read_aux_rows(store, ["g/0"], "routed_experts", timeout_s=5.0)
    timer.cancel()
    assert len(rows) == 1
    writer.close()
    writer._thread.join(10)
    assert "g/0" in client.objects and "g/0.dropped" not in client.objects


def test_writer_discards_deferred_drop_marker_when_rewriting_a_key():
    accept = threading.Event()
    attempts: list[list[str]] = []

    def put(keys):
        attempts.append(keys)
        return None if accept.is_set() else -200

    client, _, writer = _writer(put, 0.5)
    writer.put(_objects("g/0"))
    deadline = time.monotonic() + 5
    while ["g/0.dropped"] not in attempts and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "g/0.dropped" not in client.objects
    accept.set()
    writer.put(_objects("g/0"))
    wait_for_writer(writer)
    writer.close()
    writer._thread.join(10)
    assert "g/0" in client.objects and "g/0.dropped" not in client.objects


def test_read_aux_rows_rechecks_key_when_it_lands_before_marker_check():
    _, store = fake_store()
    store.put_batch(["job/g/0.dropped"], [b"earlier drop"])
    payload = save({"routed_experts": _rows(0, 4)})
    orig_get = store.get
    first = [True]

    def racing_get(key):
        if key == "job/g/0" and first[0]:
            first[0] = False
            store.put_batch(["job/g/0"], [payload])
            return None
        return orig_get(key)

    store.get = racing_get  # type: ignore[method-assign]
    rows = read_aux_rows(store, ["job/g/0"], "routed_experts", timeout_s=1.0)
    np.testing.assert_array_equal(rows, _rows(0, 4))


def test_writer_writes_markers_for_expired_batches_before_waiting():
    in_marker, release = threading.Event(), threading.Event()

    def put(keys):
        if keys == ["g/0"]:
            return -900
        if keys == ["g/0.dropped"]:
            in_marker.set()
            release.wait(10)
        return None

    client, _, writer = _writer(put, 0.5)
    writer.put(_objects("g/0"))
    assert in_marker.wait(5)
    writer.put(_objects("g/1"))
    time.sleep(0.7)
    release.set()
    deadline = time.monotonic() + 5
    while "g/1.dropped" not in client.objects and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "g/1.dropped" in client.objects
    writer.close()
    writer._thread.join(10)


def test_writer_writes_unwritten_markers_before_closing():
    accept = threading.Event()
    client, _, writer = _writer(lambda keys: None if accept.is_set() else -200, 0.5)
    writer.put(_objects("g/0"))
    deadline = time.monotonic() + 5
    while (
        "g/0.dropped" not in writer._unwritten_markers and time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert "g/0.dropped" in writer._unwritten_markers
    assert "g/0.dropped" not in client.objects
    accept.set()
    writer.close()
    writer._thread.join(10)
    assert "g/0.dropped" in client.objects
