# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
import threading
import time
import types
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import quote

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
    DEFAULT_AUX_SALT_DIR,
    EMPTY_AUX_SALT_DIR,
    AuxObjectWriter,
    AuxSampleReleaser,
    MooncakeAuxObjectStore,
    aux_object_cache_salt,
    aux_prefix,
    aux_salt_dir,
    aux_salt_prefix,
    client_cache_salt,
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


def _objects(*keys):
    return [(key, {"routed_experts": np.zeros((1, 1), np.uint8)}) for key in keys]


def _writer(put, timeout_s=10.0):
    client, store = fake_store()
    put_batch = client.put_batch
    client.put_batch = lambda keys, values, config: (
        put(keys) or put_batch(keys, values, config)
    )
    return client, store, AuxObjectWriter(store, timeout_s=timeout_s)


@pytest.mark.parametrize(
    "num_objects,dtype", [(3, np.uint8), (3, np.uint16), (0, np.uint8)]
)
def test_read_aux_rows_order_and_empty(num_objects, dtype):
    store, keys = _stored([_rows(4 * i, 4, dtype) for i in range(num_objects)])
    rows = read_aux_rows(store, keys[::-1], "routed_experts")
    assert len(rows) == 4 * num_objects
    if num_objects:
        assert rows.dtype == dtype
        np.testing.assert_array_equal(
            rows, np.concatenate([_rows(8, 4), _rows(4, 4), _rows(0, 4)])
        )


def test_read_aux_rows_waits_stops_on_drop_marker_and_rechecks(monkeypatch):
    store, keys = _stored([_rows(0, 4)])
    store.put_batch(["job/g/1.dropped"], [b"dropped"])
    now = [0.0]

    def sleep(s):
        now[0] += s
        if now[0] >= 599.0 and store.get("job/g/late") is None:
            store.put_batch(["job/g/late"], [save({"routed_experts": _rows(4, 4)})])

    monkeypatch.setattr(
        object_store, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep)
    )
    # Waits through a stall until the object lands.
    np.testing.assert_array_equal(
        read_aux_rows(store, [*keys, "job/g/late"], "routed_experts"), _rows(0, 8)
    )
    # Stops immediately at the missing key's drop marker, not for other keys.
    now[0] = 0.0
    with pytest.raises(BlockObjectStoreError, match="dropped it: dropped"):
        read_aux_rows(store, [*keys, "job/g/1"], "routed_experts")
    assert now[0] == 0.0
    with pytest.raises(BlockObjectStoreError, match="after 600"):
        read_aux_rows(store, [*keys, "job/g/2"], "routed_experts")
    assert now[0] >= 600.0
    # Rechecks key if it lands right before the marker check.
    orig_get, first = store.get, [True]
    payload = save({"routed_experts": _rows(0, 4)})

    def racing_get(key):
        if key == "job/g/1" and first[0]:
            first[0] = False
            store.put_batch(["job/g/1"], [payload])
            return None
        return orig_get(key)

    store.get = racing_get  # type: ignore[method-assign]
    np.testing.assert_array_equal(
        read_aux_rows(store, ["job/g/1"], "routed_experts", timeout_s=1.0), _rows(0, 4)
    )


def test_store_creation_config_and_errors(tmp_path, monkeypatch):
    paths = {}
    for name, mode, seg in (
        ("kv", "standalone-store", 0),
        ("obj", "standalone-store", 0),
        ("emb", "embedded", 1 << 20),
    ):
        p = tmp_path / f"{name}.json"
        p.write_text(
            json.dumps(
                {
                    "master_server_address": f"{name}:50051",
                    "mode": mode,
                    "global_segment_size": seg,
                }
            )
        )
        paths[name] = str(p)
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", paths["kv"])
    clients, connected = [], []
    mod = types.ModuleType("mooncake.store")

    def _make_client():
        client = FakeMooncake()
        clients.append(client)
        return client

    mod.MooncakeDistributedStore = _make_client  # type: ignore[attr-defined]
    mod.ReplicateConfig = SimpleNamespace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", types.ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", mod)
    monkeypatch.setattr(
        "vllm.distributed.mooncake_store.setup_mooncake_store",
        lambda s, cfg, h: connected.append(cfg.master_server_address),
    )

    s_def = MooncakeAuxObjectStore.create()
    s_pin = MooncakeAuxObjectStore.create(paths["obj"], hard_pin=True)
    assert connected == ["kv:50051", "obj:50051"]
    for st, cl, pin in ((s_def, clients[0], False), (s_pin, clients[1], True)):
        st.put_batch(["job/g/0"], [b"rows"])
        assert [c.with_hard_pin for c in cl.configs] == [pin]
        assert st.get("job/g/0") == b"rows"
    with pytest.raises(ValueError, match="standalone-store"):
        MooncakeAuxObjectStore.create(paths["emb"])
    clients[0].remove_by_regex = lambda pattern, force: -900  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="under 'job/g/': -900"):
        s_def.remove_prefix(aux_salt_prefix("job", "g"))
    assert isinstance(
        create_aux_object_store("mooncake", {"config_path": paths["obj"]}),
        MooncakeAuxObjectStore,
    )
    other = create_aux_object_store(
        f"{DictObjectStore.__module__}.DictObjectStore", {"bucket": "b"}
    )
    assert isinstance(other, DictObjectStore) and other.extra_config == {"bucket": "b"}
    for bad in ("Mooncake", ".Store", "pkg."):
        with pytest.raises(ValueError, match=f"object_store {bad!r}"):
            create_aux_object_store(bad, {})
    # Mooncake error classification: only -200 is retryable BlockObjectStoreError.
    for code, err in ((-200, BlockObjectStoreError), (-900, RuntimeError)):
        _, st = fake_store(code)
        with pytest.raises(err, match=f"from 'g/0': {code}") as ei:
            st.put_batch(["g/0"], [b"rows"])
        assert (err is BlockObjectStoreError) == isinstance(
            ei.value, BlockObjectStoreError
        )


@pytest.mark.parametrize(
    "prefix,salt",
    [("job", "g"), ("a.b", "g.0/s-0"), ("p+q*r?(x)[y]{z}|^$\\k", "g")],
    ids=["plain", "dots-slash", "regex-chars"],
)
@pytest.mark.parametrize("kind", ["mooncake", "dict"])
def test_release_prefixes_escape_and_match_exactly(prefix, salt, kind):
    store = client = DictObjectStore() if kind == "dict" else fake_store()[0]
    if kind == "mooncake":
        client, store = fake_store()
    salt_dir = aux_salt_dir(salt)
    keys = [
        f"{prefix}/{salt_dir}/ab",
        f"{prefix}/{salt_dir}/tail-cd",
        f"{prefix}/{salt_dir}x/ab",
        f"{prefix}x/{salt_dir}/ab",
        f"x{prefix}/{salt_dir}/ab",
    ]
    for pfx, expected in (
        (aux_prefix(prefix), keys[:3]),
        (aux_salt_prefix(prefix, salt), keys[:2]),
    ):
        store.put_batch(keys, [b"r"] * len(keys))
        store.remove_prefix(pfx)
        for pat in getattr(client, "patterns", []):
            assert set(re.findall(r"\\(.)", pat)) <= set("^$\\.*+?()[]{}|")
        assert [k for k in keys if k not in client.objects] == expected


def test_salt_prefix_removes_only_its_own_salt():
    # Directories are non-empty, hold no `/`, none starts another's keys, and
    # no salt maps to the directory of requests without one or with `""`.
    salts = [None, "", "a", "a/b", "a/", "a%2Fb", "@none", "@empty", "..", "é"]
    keys = [f"p/{aux_salt_dir(salt)}/ab" for salt in salts]
    assert len(set(keys)) == len(keys)
    assert keys[:2] == [f"p/{DEFAULT_AUX_SALT_DIR}/ab", f"p/{EMPTY_AUX_SALT_DIR}/ab"]
    assert all("//" not in k for k in keys)
    for salt, key in zip(salts, keys):
        prefix = aux_salt_prefix("p", salt)
        assert "//" not in prefix
        store = DictObjectStore()
        store.put_batch(keys, [b"r"] * len(keys))
        store.remove_prefix(prefix)
        assert [k for k in keys if k not in store.objects] == [key]


def test_encoded_salt_prefix_removes_the_salts_that_start_with_it():
    salts = ["g1/s0", "g1/s1", "g1", "g10/s0", "g1%2Fs0", None]
    keys = [f"p/{aux_salt_dir(salt)}/ab" for salt in salts]
    store = DictObjectStore()
    store.put_batch(keys, [b"r"] * len(keys))
    store.remove_prefix(f"p/{quote('g1/', safe='')}")
    assert [k for k in keys if k not in store.objects] == keys[:2]


_A, _B = ("p/g/a", 0, 16), ("p/g/b", 16, 32)
_S0, _S1, _S2 = ("p/g/s0", 32, 48), ("p/g/s1", 32, 48), ("p/g/s2", 32, 48)
_TAIL = ("p/g/tail-t", 48, 50)
_KEYS = [
    "p/g/a",
    "p/g/b",
    "p/g/s0",
    "p/g/s1",
    "p/g/s2",
    "p/g/tail-t",
    "p/g%2Fx/k",
    "p/g0/y",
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
            [("add", 0, [_A, _B, _S0, _TAIL]), ("release", 0, None)],
            ["p/g/tail-t"],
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
                ("add", 0, [_S0, _TAIL]),
                ("add", 1, [_S0]),
                ("release", 0, None),
                ("release", 0, None),
                ("release", 0, None),
            ],
            ["p/g/tail-t"],
        ),
        (
            32,
            [
                ("add", 0, [_A, _S0]),
                ("add", 1, [_A, _S0]),
                ("release", 0, None),
                ("release", 1, None),
            ],
            ["p/g/s0"],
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
                ("kept", None, "p/g/s2"),
                ("add", 1, [_S2]),
                ("release", 1, None),
            ],
            ["p/g/s0", "p/g/s1", "p/g/s2"],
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
        "listed-by-another-sample-kept-repeated-release-counts-once",
        "removed-once-every-lister-is-released",
        "turns-count-once-late-add-ignored",
        "no-listing-and-missing-key",
        "last-release-removes-only-its-salt",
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
        elif op == "release":
            releaser.release(sample)
        else:
            assert objects in client.objects
    assert sorted(client.objects) == sorted(set(_KEYS) - set(removed))


@pytest.mark.parametrize(
    "num_samples,method,num_removed",
    [(1, "remove_prefix", 2), (2, "remove", 1)],
    ids=["last-release", "earlier-release"],
)
def test_sample_releaser_encodes_the_salt_and_retries_a_failed_removal(
    num_samples, method, num_removed
):
    client, store = fake_store()
    keys = ["p/g%2F1/a", "p/g%2F1/tail-t", "p/g%2F10/a", "p/g/a"]
    store.put_batch(keys, [b"rows"] * len(keys))
    releaser = AuxSampleReleaser(
        store, "p", "g/1", num_samples=num_samples, num_shared_tokens=0
    )
    releaser.add(0, [(keys[0], 0, 16)])
    remove = getattr(store, method)
    setattr(store, method, Mock(side_effect=RuntimeError("down")))
    with pytest.raises(RuntimeError):
        releaser.release(0)
    setattr(store, method, remove)
    releaser.release(0)
    assert sorted(client.objects) == keys[num_removed:]


def test_object_cache_salt_separates_scopes():
    salts = [None, "", "user", "a/g", '["a", "g"]', '["a", null]']
    outputs = salts + [
        aux_object_cache_salt(prefix, salt) for prefix in ("a", "b") for salt in salts
    ]
    assert len(set(outputs)) == len(outputs)
    for salt in salts:
        assert client_cache_salt(aux_object_cache_salt("a", salt)) == salt


def test_writer_retry_drop_marker_and_close(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(object_store, "logger", logger)
    refused, release = [False], threading.Event()

    def put(keys):
        if keys == ["g/retry"] and not refused[0]:
            refused[0] = True
            release.wait(10)
            return -200
        if keys == ["g/fail"]:
            raise RuntimeError("boom")
        return None

    client, store, writer = _writer(put, timeout_s=5.0)
    writer.put(_objects("g/retry"))
    writer.put(_objects("g/fail"))
    writer.put(_objects("g/ok", "h/ok"))
    assert not client.objects
    release.set()
    wait_for_writer(writer)
    assert writer.take_dropped() == ["g/fail"] and writer.take_dropped() == []
    assert {"g/retry", "g/fail.dropped", "g/ok", "h/ok"} <= set(client.objects)
    assert len(read_aux_rows(store, ["g/ok"], "routed_experts", timeout_s=0)) == 1
    with pytest.raises(BlockObjectStoreError, match=r"write: RuntimeError\('boom'\)"):
        read_aux_rows(store, ["g/fail"], "routed_experts", timeout_s=1)
    assert logger.error.call_count == 1
    writer.close()
    writer._thread.join(10)
    assert client.closed


@pytest.mark.parametrize(
    "cause,expected",
    [
        ("full", r"full until 0\.4 s after queuing \(Mooncake .*: -200\); raise VLLM_"),
        ("queued", r"still queued behind another write 0\.4 s after queuing"),
        ("error", r"the object store failed the write: RuntimeError\(.Mooncake .*-900"),
    ],
    ids=["store-full", "queued-behind-a-write", "write-error"],
)
def test_writer_names_the_cause_of_a_drop(monkeypatch, cause, expected):
    logger = Mock()
    monkeypatch.setattr(object_store, "logger", logger)
    monkeypatch.setattr(object_store, "_RETRY_INTERVAL_S", 0.01)
    monkeypatch.setattr(object_store, "_FULL_WARNING_INTERVAL_S", 0.25)
    release, attempts = threading.Event(), []

    def put(keys):
        attempts.append(keys)
        if keys == ["g/hung"]:
            release.wait(10)
            return None
        return {"full": -200, "error": -900}.get(cause) if keys == ["g/0"] else None

    client, store, writer = _writer(put, timeout_s=0.4)
    if cause == "queued":
        writer.put(_objects("g/hung"))
        threading.Timer(0.6, release.set).start()
    writer.put(_objects("g/0"))
    wait_for_writer(writer)
    assert re.search(expected, client.objects["g/0.dropped"].decode())
    assert re.search(expected, logger.error.call_args.args[-1])
    with pytest.raises(BlockObjectStoreError, match=expected):
        read_aux_rows(store, ["g/0"], "routed_experts", timeout_s=1)
    # While the store is full, a warning once the batch has waited one
    # interval, then at most every interval.
    warnings = [call.args for call in logger.warning.call_args_list]
    if cause == "full":
        assert 1 <= len(warnings) <= 2 < attempts.count(["g/0"])
        assert all("store is full" in w[0] and w[1:3] == (1, "g/0") for w in warnings)
        assert warnings[0][3] >= 0.25 and [w[3] for w in warnings] == sorted(
            w[3] for w in warnings
        )
    else:
        assert not warnings
    writer.close()


def test_writer_backpressure_hung_put_and_recovery(monkeypatch):
    monkeypatch.setattr(object_store, "_MAX_QUEUED_BATCHES", 2)
    accept, release = threading.Event(), threading.Event()

    def put(keys):
        if keys == ["k/0"]:
            release.wait(30)
            return None
        return None if accept.is_set() else -200

    client, _, writer = _writer(put, 0.6)
    writer.put(_objects("g/0"))
    writer.put(_objects("g/1"))
    # First full queue blocks until head misses deadline, then enters non-blocking mode.
    t0 = time.monotonic()
    writer.put(_objects("g/2"))
    assert time.monotonic() - t0 >= 0.3
    t0 = time.monotonic()
    for i in range(5):
        writer.put(_objects(f"h/{i}"))
    assert time.monotonic() - t0 < 0.3
    # Recovery writes queued batches and restores full-queue backpressure.
    accept.set()
    wait_for_writer(writer)
    writer.put(_objects("k/0"))
    writer.put(_objects("k/1"))
    threading.Timer(0.25, release.set).start()
    t0 = time.monotonic()
    writer.put(_objects("k/2"))
    assert release.is_set() and time.monotonic() - t0 >= 0.15
    writer.close()
    writer._thread.join(10)
    assert {"k/0", "k/1", "k/2"} <= set(client.objects)


@pytest.mark.parametrize("deferred", [False, True], ids=["written", "deferred"])
def test_writer_deferred_markers_and_rewrite_clears_marker(deferred):
    accept = threading.Event()
    in_rewrite, release = threading.Event(), threading.Event()
    attempts: list[list[str]] = []
    drop_once = [True]

    def put(keys):
        attempts.append(keys)
        if deferred:
            return None if accept.is_set() else -200
        if keys == ["g/0"]:
            if drop_once[0]:
                drop_once[0] = False
                return -900
            in_rewrite.set()
            release.wait(10)
        return None

    client, store, writer = _writer(put, 0.4 if deferred else 5.0)
    writer.put(_objects("g/0"))
    if deferred:
        writer.put(_objects("g/1"))
    deadline = time.monotonic() + 5
    while (
        (["g/0.dropped"] not in attempts)
        if deferred
        else ("g/0.dropped" not in client.objects)
    ) and time.monotonic() < deadline:
        time.sleep(0.01)
    if deferred:
        assert "g/0.dropped" not in client.objects
        accept.set()
        writer.put(_objects("g/0"))
        wait_for_writer(writer)
    else:
        writer.put(_objects("g/0"))
        assert in_rewrite.wait(5) and "g/0.dropped" not in client.objects
        timer = threading.Timer(0.15, release.set)
        timer.start()
        assert len(read_aux_rows(store, ["g/0"], "routed_experts", timeout_s=5.0)) == 1
        timer.cancel()
    writer.close()
    writer._thread.join(10)
    assert "g/0" in client.objects and "g/0.dropped" not in client.objects
    if deferred:
        assert "g/1.dropped" in client.objects
