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
import torch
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
    AuxObjectCorrupted,
    AuxObjectWriter,
    AuxRowsMisaligned,
    AuxSampleReleaser,
    MooncakeAuxObjectStore,
    aux_object_cache_salt,
    aux_prefix,
    aux_salt_dir,
    aux_salt_prefix,
    client_cache_salt,
    create_aux_object_store,
    read_aux_rows,
    read_aux_spans,
    verify_aux_rows,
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
    return [(key, {"routed_experts": np.zeros((1, 1), np.uint8)}, {}) for key in keys]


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
                ("add", 2, [_A, _B, _S2]),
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
                ("add", 2, [_A, _S2]),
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
                ("add", 2, [_A]),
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
                ("add", 1, [_A]),
                ("add", 2, [_A]),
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
    if num_samples > 1:
        releaser.add(1, [(keys[1], 16, 32)])
    remove = getattr(store, method)
    setattr(store, method, Mock(side_effect=RuntimeError("down")))
    with pytest.raises(RuntimeError):
        releaser.release(0)
    setattr(store, method, remove)
    releaser.release(0)
    assert sorted(client.objects) == keys[num_removed:]


def test_sample_releaser_rejects_none_salt():
    store = DictObjectStore()
    with pytest.raises(ValueError, match="non-None cache_salt"):
        AuxSampleReleaser(store, "p", None, num_samples=2, num_shared_tokens=16)


def test_read_aux_spans_uses_vectorized_get_batch_and_clear_markers_uses_remove():
    batch_calls = []

    class _BatchStore(DictObjectStore):
        def get_batch(self, keys):
            batch_calls.append(list(keys))
            return [self.objects.get(k) for k in keys]

    store = _BatchStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    t0 = np.arange(4, dtype=np.int32)
    t1 = np.arange(4, 8, dtype=np.int32)
    writer.put(
        [
            (
                "job/g/0",
                {"routed_experts": _rows(0, 4), "token_ids": t0},
                {"start": "0"},
            ),
            (
                "job/g/1",
                {"routed_experts": _rows(4, 4), "token_ids": t1},
                {"start": "4"},
            ),
        ]
    )
    wait_for_writer(writer)
    writer.close()

    rows, row_tokens, row_pos = read_aux_spans(
        store, [("job/g/0", 0, 4), ("job/g/1", 4, 8)]
    )
    assert batch_calls == [["job/g/0", "job/g/1"]]
    np.testing.assert_array_equal(rows, _rows(0, 8))
    assert row_tokens.tolist() == list(range(8))
    assert row_pos.tolist() == list(range(8))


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


_SPAN = 4
# Two samples of a group: a shared 6-token prompt, then their own outputs.
_TRAJECTORIES = [
    [7, 3, 9, 1, 4, 4, *range(10, 20)],
    [7, 3, 9, 1, 4, 4, *range(20, 30)],
]


def _written(trajectories=_TRAJECTORIES):
    """Objects of `_SPAN` positions over each trajectory, as an engine writes
    them, and the listing of each."""
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    listings = []
    for sample, tokens in enumerate(trajectories):
        objects, listing = [], []
        for start in range(0, len(tokens) - 1, _SPAN):
            end = min(start + _SPAN, len(tokens) - 1)
            key = f"job/g/{sample}-{start}"
            rows = _rows(100 * sample + start, end - start)
            token_ids = np.array(tokens[start:end], np.int32)
            fields = {"routed_experts": rows, "token_ids": token_ids}
            objects.append((key, fields, {"start": str(start)}))
            listing.append((key, start, end))
        writer.put(objects)
        listings.append(listing)
    wait_for_writer(writer)
    writer.close()
    return store, listings


def _packed(store, listings, trajectories=_TRAJECTORIES):
    """A trainer's packed batch: input ids, positions, the binding of each
    row (one placeholder for each last token, which has no row), the replay
    mask, and sequence starts."""
    inputs, positions, row_tokens, row_positions, mask = [], [], [], [], []
    for tokens, listing in zip(trajectories, listings, strict=True):
        _, row_token, row_position = read_aux_spans(store, listing)
        inputs.append(np.array(tokens))
        positions.append(np.arange(len(tokens)))
        row_tokens.append(np.append(row_token, 0))
        row_positions.append(np.append(row_position, 0))
        mask.append(np.arange(len(tokens)) < len(tokens) - 1)
    lengths = [len(tokens) for tokens in trajectories]
    return (
        np.concatenate(inputs),
        np.concatenate(positions),
        np.concatenate(row_tokens),
        np.concatenate(row_positions),
        np.concatenate(mask),
        np.cumsum([0, *lengths]),
    )


def _zigzag(array, cu_seqlens, rank, cp):
    """Rank `rank`'s part of each sequence under zigzag context parallelism:
    chunks `rank` and `2 * cp - 1 - rank` of `2 * cp`."""
    parts = []
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        chunks = np.array_split(array[start:end], 2 * cp)
        parts += [chunks[rank], chunks[2 * cp - 1 - rank]]
    return np.concatenate(parts)


def _contiguous(array, cu_seqlens, rank, cp):
    """The bug: a contiguous split where the inputs use zigzag."""
    parts = []
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        chunks = np.array_split(array[start:end], 2 * cp)
        parts += [chunks[2 * rank], chunks[2 * rank + 1]]
    return np.concatenate(parts)


def _shift_one(binding, cu_seqlens):
    """The bug: each sample's rows placed one position early."""
    shifted = binding.copy()
    for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:]):
        shifted[start : end - 1] = binding[start + 1 : end]
    return shifted


def _swap_samples(binding, cu_seqlens):
    """The bug: the rows of two samples of equal length swapped."""
    (a, b, c) = cu_seqlens
    return np.concatenate([binding[b:c], binding[a:b]])


def _swap_repeated_tokens(binding, cu_seqlens):
    """The bug: the rows of positions 4 and 5, both token 4, swapped; only
    positions tell them apart."""
    swapped = binding.copy()
    for start in cu_seqlens[:-1]:
        swapped[[start + 4, start + 5]] = binding[[start + 5, start + 4]]
    return swapped


class TestVerifyAuxRows:
    def test_aligned_rows_pass_packing_and_context_parallelism(self):
        inputs, positions, row_tokens, row_positions, mask, cu = _packed(*_written())
        verify_aux_rows(inputs, positions, row_tokens, row_positions, mask=mask)
        for rank in range(2):
            local = [_zigzag(a, cu, rank, 2) for a in (inputs, positions)]
            binding = [_zigzag(a, cu, rank, 2) for a in (row_tokens, row_positions)]
            verify_aux_rows(*local, *binding, mask=_zigzag(mask, cu, rank, 2))

    @pytest.mark.parametrize(
        "misplace,index,position,offset",
        [
            (_shift_one, 0, 0, 1),
            (_swap_samples, 6, 6, 0),
            (_swap_repeated_tokens, 4, 4, 1),
        ],
        ids=["shifted-one-position", "swapped-samples", "swapped-repeated-tokens"],
    )
    def test_misplaced_rows_are_reported(self, misplace, index, position, offset):
        inputs, positions, row_tokens, row_positions, mask, cu = _packed(*_written())
        with pytest.raises(AuxRowsMisaligned) as error:
            verify_aux_rows(
                inputs,
                positions,
                misplace(row_tokens, cu),
                misplace(row_positions, cu),
                mask=mask,
            )
        found = (error.value.index, error.value.position, error.value.offset)
        assert found == (index, position, offset)

    def test_rows_sharded_unlike_the_inputs_are_reported_on_their_rank(self):
        # Inputs are sharded zigzag, the rows contiguously: rank 0's second
        # chunk holds positions 4-7 where its tokens are positions 12-15.
        inputs, positions, row_tokens, row_positions, mask, cu = _packed(*_written())
        local = [_zigzag(a, cu, 0, 2) for a in (inputs, positions, mask)]
        binding = [_contiguous(a, cu, 0, 2) for a in (row_tokens, row_positions)]
        with pytest.raises(AuxRowsMisaligned) as error:
            verify_aux_rows(local[0], local[1], *binding, mask=local[2])
        assert (error.value.position, error.value.offset) == (12, -8)

    def test_rows_missing_from_a_replayed_position_are_reported(self):
        # The trainer fills a span it did not read with zeros, as it pads.
        inputs, positions, row_tokens, row_positions, mask, cu = _packed(*_written())
        row_tokens[4:8] = row_positions[4:8] = 0
        with pytest.raises(AuxRowsMisaligned) as error:
            verify_aux_rows(inputs, positions, row_tokens, row_positions, mask=mask)
        assert (error.value.position, error.value.offset) == (4, -4)

    def test_rows_of_other_tokens_at_their_position_are_reported(self):
        # A trajectory retokenized after the engine returned it.
        store, listings = _written()
        _, row_tokens, row_positions = read_aux_spans(store, listings[0])
        tokens = np.array(_TRAJECTORIES[0][:-1])
        tokens[9] += 1
        match = r"computed for token 13 at position 9 \(offset 0\), not token 14"
        with pytest.raises(AuxRowsMisaligned, match=match):
            verify_aux_rows(tokens, row_positions, row_tokens, row_positions)

    def test_torch_inputs_mix_with_numpy_bindings(self):
        inputs, positions, row_tokens, row_positions, mask, cu = _packed(*_written())
        # The trainer's inputs as tensors of a [samples, tokens] batch.
        batch = [torch.as_tensor(a).reshape(2, -1) for a in (inputs, positions)]
        verify_aux_rows(*batch, row_tokens, row_positions, mask=torch.tensor(mask))
        with pytest.raises(AuxRowsMisaligned) as error:
            verify_aux_rows(
                *batch,
                torch.as_tensor(_shift_one(row_tokens, cu)),
                _shift_one(row_positions, cu),
                mask=mask,
            )
        assert (error.value.index, error.value.offset) == (0, 1)

    def test_the_error_crosses_processes(self):
        orig = AuxRowsMisaligned("rows", 3, 7, -1)
        cls, args = orig.__reduce__()
        error = cls(*args)
        assert (str(error), error.index, error.position, error.offset) == (
            "rows",
            3,
            7,
            -1,
        )

    def test_a_mask_not_one_per_row_is_refused(self):
        # Broadcast, one False would skip every row.
        with pytest.raises(ValueError, match="a mask of 1"):
            verify_aux_rows([1, 2], [0, 1], [9, 9], [8, 8], mask=[False])


def test_strided_and_big_endian_fields_read_back_as_written():
    rows = np.arange(48, dtype=np.uint8).reshape(4, 2, 6)[:, :, ::2]
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    token_ids = np.arange(4, dtype=">i4")
    fields = {"routed_experts": rows, "token_ids": token_ids}
    writer.put([("job/g/0", fields, {"start": "0"})])
    wait_for_writer(writer)
    writer.close()
    np.testing.assert_array_equal(
        read_aux_rows(store, ["job/g/0"], "routed_experts"), rows
    )
    _, row_tokens, _ = read_aux_spans(store, [("job/g/0", 0, 4)])
    assert row_tokens.tolist() == [0, 1, 2, 3]


def test_read_aux_spans_reads_a_spliced_listing_from_object_starts():
    # Turn 2 holds positions [0, 6) from turn 1 and takes [6, 8) from the
    # object that starts at 4.
    store, (listing, _) = _written()
    spliced = [listing[0], ("job/g/0-4", 4, 6), ("job/g/0-4", 6, 8), listing[2]]
    rows, row_tokens, row_positions = read_aux_spans(store, spliced)
    np.testing.assert_array_equal(rows, _rows(0, 12))
    assert row_tokens.tolist() == _TRAJECTORIES[0][:12]
    assert row_positions.tolist() == list(range(12))


@pytest.mark.parametrize(
    "spans,match",
    [
        ([("job/g/0-4", 3, 6)], r"\[3, 6\) are not in .*holds \[4, 8\)"),
        ([("job/g/0-4", 6, 9)], r"\[6, 9\) are not in .*holds \[4, 8\)"),
        ([("job/g/0-0", 0, 4), ("job/g/0-8", 8, 12)], "starts at 8, not at .* 4"),
    ],
    ids=["before-object", "past-object", "gap"],
)
def test_read_aux_spans_refuses_positions_its_objects_do_not_hold(spans, match):
    store, _ = _written()
    with pytest.raises(ValueError, match=match):
        read_aux_spans(store, spans)


def _corrupt(data: bytes, how: str) -> bytes:
    if how == "payload":
        return data[:-1] + bytes([data[-1] ^ 1])
    # Same length, so the header still parses: rows reshaped, or every
    # position shifted.
    old, new = {"shape": (b"[4,2,3]", b"[2,4,3]"), "start": (b'"4"', b'"5"')}[how]
    assert data.count(old) == 1
    return data.replace(old, new)


@pytest.mark.parametrize("how", ["payload", "shape", "start"])
def test_corrupted_objects_are_refused_on_read(how):
    store, (listing, _) = _written()
    store.objects["job/g/0-4"] = _corrupt(store.objects["job/g/0-4"], how)
    with pytest.raises(AuxObjectCorrupted, match="'job/g/0-4' does not match"):
        read_aux_rows(store, [key for key, _, _ in listing], "routed_experts")
    with pytest.raises(AuxObjectCorrupted, match="'job/g/0-4' does not match"):
        read_aux_spans(store, listing)
    store.objects["job/g/0-4"] = b"\xff" * 16
    with pytest.raises(AuxObjectCorrupted, match="'job/g/0-4' does not parse"):
        read_aux_rows(store, ["job/g/0-4"], "routed_experts")


@pytest.mark.parametrize(
    "fields,match",
    [
        ({"routed_experts": _rows(0, 4)}, "has no token ids or checksum"),
        (
            {"routed_experts": _rows(0, 2), "token_ids": np.arange(4, dtype=np.int32)},
            "holds 2 rows of 'routed_experts' for 4 token ids",
        ),
    ],
    ids=["no-token-ids", "fewer-rows-than-token-ids"],
)
def test_read_aux_spans_refuses_rows_not_bound_one_per_token(fields, match):
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    writer.put([("job/g/0", fields, {"start": "0"})])
    wait_for_writer(writer)
    writer.close()
    with pytest.raises(AuxObjectCorrupted, match=match):
        read_aux_spans(store, [("job/g/0", 0, 2)])


def test_objects_without_a_checksum_read_as_rows_only():
    store, keys = _stored([_rows(0, 4)])
    np.testing.assert_array_equal(
        read_aux_rows(store, keys, "routed_experts"), _rows(0, 4)
    )
    with pytest.raises(AuxObjectCorrupted, match="has no token ids or checksum"):
        read_aux_spans(store, [(keys[0], 0, 4)])


# One object of 6 positions per kind of auxiliary output: the binding and the
# checksum do not depend on the arrays an object holds.
_ARTIFACTS = {
    "routed-experts": {"routed_experts": ((6, 3, 2), np.uint8)},
    "indexer-top-k": {"indexer_topk": ((6, 2, 8), np.int16)},
    # bfloat16 rows travel as their uint16 bits.
    "hidden-states": {"hidden_states": ((6, 16), np.uint16)},
    "top-k-logprobs": {
        "topk_logprobs": ((6, 4), np.float32),
        "topk_token_ids": ((6, 4), np.int32),
    },
    "multimodal-embedding": {"mm_embedding": ((6, 16), np.float16)},
}


@pytest.mark.parametrize("artifact", list(_ARTIFACTS), ids=list(_ARTIFACTS))
def test_every_artifact_is_bound_and_checksummed(artifact):
    rng = np.random.default_rng(0)
    fields = {
        name: rng.integers(0, 100, shape).astype(dtype)
        for name, (shape, dtype) in _ARTIFACTS[artifact].items()
    }
    tokens = np.array([5, 9, 9, 2, 7, 3, 8], np.int32)
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    writer.put([("job/g/0", {**fields, "token_ids": tokens[:6]}, {"start": "0"})])
    wait_for_writer(writer)
    writer.close()
    for name, array in fields.items():
        spans = [("job/g/0", 0, 6)]
        rows, row_tokens, row_positions = read_aux_spans(store, spans, name)
        np.testing.assert_array_equal(rows, array)
        verify_aux_rows(tokens[:6], np.arange(6), row_tokens, row_positions)
        with pytest.raises(AuxRowsMisaligned):
            verify_aux_rows(tokens[1:], np.arange(6), row_tokens, row_positions)
    store.objects["job/g/0"] = _corrupt(store.objects["job/g/0"], "payload")
    with pytest.raises(AuxObjectCorrupted, match="does not match"):
        read_aux_spans(store, [("job/g/0", 0, 6)], next(iter(fields)))


def test_parallel_writer_and_reader_roundtrip_and_corruption():
    # Exceeds parallel write/read thresholds (>= 4 objects, >= 4 MiB total).
    rng = np.random.default_rng(7)
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=10)
    num_objs = 6
    rows_per_obj = 128
    hidden_dim = 4096
    expected_rows = []
    expected_tids = []
    batch = []
    spans = []
    for i in range(num_objs):
        start = i * rows_per_obj
        tids = np.arange(start, start + rows_per_obj, dtype=np.int32)
        hs = rng.integers(-30000, 30000, (rows_per_obj, hidden_dim), dtype=np.int16)
        key = f"job/g/p-{i}"
        batch.append(
            (
                key,
                {"token_ids": tids, "hidden_states": hs},
                {"start": str(start), "hidden_states_dtype": "bfloat16"},
            )
        )
        spans.append((key, start, start + rows_per_obj))
        expected_rows.append(hs)
        expected_tids.append(tids)
    writer.put(batch)
    wait_for_writer(writer)
    writer.close()

    rows, tids, pos = read_aux_spans(store, spans, field="hidden_states")
    np.testing.assert_array_equal(rows, np.concatenate(expected_rows))
    np.testing.assert_array_equal(tids, np.concatenate(expected_tids))
    np.testing.assert_array_equal(
        pos, np.arange(num_objs * rows_per_obj, dtype=np.int64)
    )

    store.objects["job/g/p-3"] = _corrupt(store.objects["job/g/p-3"], "payload")
    with pytest.raises(AuxObjectCorrupted, match="'job/g/p-3' does not match"):
        read_aux_spans(store, spans, field="hidden_states")


def test_verify_aux_rows_readonly_numpy_emits_no_warning():
    import warnings

    import torch

    tids_ro = np.arange(16, dtype=np.int32)
    tids_ro.setflags(write=False)
    pos_ro = np.arange(16, dtype=np.int64)
    pos_ro.setflags(write=False)
    mask_ro = np.ones(16, dtype=bool)
    mask_ro.setflags(write=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Pure-NumPy path
        verify_aux_rows(tids_ro, pos_ro, tids_ro, pos_ro, mask=mask_ro)
        # Mixed torch.Tensor + read-only NumPy path (as used by trainers)
        verify_aux_rows(
            torch.arange(16, dtype=torch.int32),
            torch.arange(16, dtype=torch.int64),
            tids_ro,
            pos_ro,
            mask=mask_ro,
        )
    assert not [w for w in caught if "not writable" in str(w.message)]

    bad_tids = np.arange(16, dtype=np.int32)
    bad_tids[5] = 999
    bad_tids.setflags(write=False)
    with pytest.raises(AuxRowsMisaligned) as exc:
        verify_aux_rows(tids_ro, pos_ro, bad_tids, pos_ro)
    assert (exc.value.index, exc.value.position, exc.value.offset) == (5, 5, 0)


def test_fast_safetensors_codec_cross_compatible_with_reference_safetensors():
    from safetensors.numpy import load as ref_load
    from safetensors.numpy import save as ref_save

    from vllm.distributed.aux_output_connector._codec import (
        _checksum,
        _fast_safetensors_load,
        _serialize_object,
    )

    rng = np.random.default_rng(99)
    fields = {
        "token_ids": np.arange(32, dtype=np.int32),
        "hidden_states": rng.integers(-30000, 30000, (32, 64), dtype=np.int16),
        "routed_experts": rng.integers(0, 255, (32, 4, 2), dtype=np.uint8),
        "scores": rng.standard_normal((32, 4)).astype(np.float32),
    }
    base_meta = {"start": "128", "hidden_states_dtype": "bfloat16"}
    meta = {**base_meta, "crc32": _checksum(fields, base_meta)}

    # Fast serialize -> reference safetensors.numpy.load
    fast_bytes = _serialize_object(fields, base_meta)
    ref_loaded = ref_load(fast_bytes)
    assert set(ref_loaded) == set(fields)
    for k, arr in fields.items():
        np.testing.assert_array_equal(ref_loaded[k], arr)

    # Reference safetensors.numpy.save -> fast load
    ref_bytes = ref_save(fields, metadata=meta)
    fast_loaded, fast_meta = _fast_safetensors_load(ref_bytes)
    assert fast_meta == meta
    assert set(fast_loaded) == set(fields)
    for k, arr in fields.items():
        np.testing.assert_array_equal(fast_loaded[k], arr)


def test_writer_fires_on_done_and_roundtrips():
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5)
    done_count = 0

    def _mark_done() -> None:
        nonlocal done_count
        done_count += 1

    rng = np.random.default_rng(11)
    for step in range(2):
        batch = []
        for i in range(4):
            tids = np.arange(i * 8, (i + 1) * 8, dtype=np.int32)
            hs = rng.integers(-1000, 1000, (8, 32), dtype=np.int16)
            batch.append(
                (
                    f"job/g/s{step}-{i}",
                    {"token_ids": tids, "hidden_states": hs},
                    {"start": str(i * 8), "hidden_states_dtype": "bfloat16"},
                )
            )
        writer.put(batch, on_done=_mark_done)
    wait_for_writer(writer)
    writer.close()

    assert done_count == 2
    rows, tids, pos = read_aux_spans(
        store,
        [(f"job/g/s1-{i}", i * 8, (i + 1) * 8) for i in range(4)],
        "hidden_states",
    )
    assert rows.shape == (32, 32)
    np.testing.assert_array_equal(tids, np.arange(32, dtype=np.int32))
    np.testing.assert_array_equal(pos, np.arange(32, dtype=np.int64))


class _FakeBufferHandle:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self.size = len(data)

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._data)


class _FakeMooncakeNative:
    """Reusable fake native Mooncake client covering MR put and get_into."""

    def __init__(
        self,
        *,
        fail_register: bool = False,
        events: list[str] | None = None,
    ) -> None:
        self.objects: dict[str, bytes] = {}
        self.registered: dict[int, int] = {}
        self.unregistered: list[int] = []
        self.fail_register = fail_register
        self.events = events
        self.mr_put_calls = self.put_batch_calls = 0
        self.buf_get_calls = self.get_into_calls = 0
        self.transient_errors: dict[str, list[int]] = {}
        self.closed = False

    def register_buffer(self, ptr: int, size: int) -> int:
        if self.fail_register:
            return -1
        self.registered[ptr] = size
        return 0

    def unregister_buffer(self, ptr: int) -> int:
        self.unregistered.append(ptr)
        self.registered.pop(ptr, None)
        return 0

    def batch_put_from(
        self, keys: list[str], ptrs: list[int], sizes: list[int], _cfg
    ) -> list[int]:
        import ctypes

        if self.fail_register:
            raise AssertionError("batch_put_from must not run when register fails")
        self.mr_put_calls += 1
        if self.events is not None:
            self.events.append("mr_put")
        for k, p, sz in zip(keys, ptrs, sizes, strict=True):
            self.objects[k] = ctypes.string_at(p, sz)
        return [0] * len(keys)

    def put_batch(self, keys: list[str], values: list[bytes], _cfg) -> int:
        self.put_batch_calls += 1
        for k, v in zip(keys, values, strict=True):
            self.objects[k] = bytes(v)
        return 0

    def get_size(self, key: str) -> int:
        val = self.objects.get(key)
        return len(val) if val is not None else -1

    def batch_get_into(
        self, keys: list[str], ptrs: list[int], sizes: list[int]
    ) -> list[int]:
        import ctypes

        from vllm.distributed.aux_output_connector._mooncake import (
            _MC_BUFFER_TOO_SMALL,
            _MC_KEY_NOT_FOUND,
        )

        self.get_into_calls += 1
        rcs: list[int] = []
        for k, p, cap in zip(keys, ptrs, sizes, strict=True):
            if errs := self.transient_errors.get(k):
                rcs.append(errs.pop(0))
                continue
            val = self.objects.get(k)
            if val is None:
                rcs.append(_MC_KEY_NOT_FOUND)
            elif len(val) > cap:
                rcs.append(_MC_BUFFER_TOO_SMALL)
            else:
                ctypes.memmove(p, val, len(val))
                rcs.append(len(val))
        return rcs

    def batch_get_buffer(self, keys: list[str]) -> list[_FakeBufferHandle | None]:
        self.buf_get_calls += 1
        return [
            _FakeBufferHandle(self.objects[k]) if k in self.objects else None
            for k in keys
        ]

    def get_batch(self, keys: list[str]) -> list[bytes]:
        return [self.objects.get(k, b"") for k in keys]

    def get(self, key: str) -> bytes:
        return self.objects.get(key, b"")

    def remove(self, key: str, _sync: bool = True) -> int:
        self.objects.pop(key, None)
        return 0

    def close(self) -> None:
        self.closed = True


def _make_fake_mr_store(
    *,
    mr_put: bool = True,
    mr_get: bool = False,
    fail_register: bool = False,
    events: list[str] | None = None,
    checksum_algo: str | None = None,
) -> tuple[_FakeMooncakeNative, MooncakeAuxObjectStore]:
    native = _FakeMooncakeNative(fail_register=fail_register, events=events)
    store = MooncakeAuxObjectStore(
        native, replicate_config=object(), checksum_algo=checksum_algo
    )
    store._accepts_buffer_view = True
    store._supports_mr_put = mr_put
    store._supports_mr_get = mr_get
    return native, store


def test_mr_pipeline_double_buffered_put_and_zero_copy_buffer_read():
    native, store = _make_fake_mr_store(mr_put=True)
    writer = AuxObjectWriter(store, timeout_s=5.0)
    done_count = 0

    def _done() -> None:
        nonlocal done_count
        done_count += 1

    rng = np.random.default_rng(77)
    expected: dict[int, np.ndarray] = {}
    for step in range(4):
        batch = []
        for i in range(4):
            idx = step * 4 + i
            hs = rng.integers(-500, 500, (8, 32), dtype=np.int16)
            expected[idx] = hs
            tids = np.arange(idx * 8, (idx + 1) * 8, dtype=np.int32)
            batch.append(
                (
                    f"job/g/mr-{idx}",
                    {"token_ids": tids, "hidden_states": hs},
                    {"start": str(idx * 8), "hidden_states_dtype": "bfloat16"},
                )
            )
        writer.put(batch, on_done=_done)
    wait_for_writer(writer)
    assert done_count == 4
    # Queued bursts may be coalesced into fewer MR batch_put_from calls (1..4).
    assert 1 <= native.mr_put_calls <= 4

    spans = [(f"job/g/mr-{i}", i * 8, (i + 1) * 8) for i in range(16)]
    rows, tids, pos = read_aux_spans(store, spans, "hidden_states")
    assert native.buf_get_calls >= 1
    assert rows.shape == (128, 32)
    np.testing.assert_array_equal(
        rows, np.concatenate([expected[i] for i in range(16)])
    )
    np.testing.assert_array_equal(tids, np.arange(128, dtype=np.int32))
    np.testing.assert_array_equal(pos, np.arange(128, dtype=np.int64))

    writer.close()
    assert native.closed
    assert not native.registered
    assert len(native.unregistered) >= 1


def test_mr_pipeline_falls_back_when_register_buffer_fails():
    native, store = _make_fake_mr_store(mr_put=True, fail_register=True)
    writer = AuxObjectWriter(store, timeout_s=5.0)
    tids = np.arange(8, dtype=np.int32)
    hs = np.ones((8, 16), dtype=np.int16) * 7
    writer.put(
        [("job/g/fb-0", {"token_ids": tids, "hidden_states": hs}, {"start": "0"})]
    )
    wait_for_writer(writer)
    assert native.put_batch_calls == 1
    assert store._supports_mr_put is False
    rows, out_tids, _ = read_aux_spans(store, [("job/g/fb-0", 0, 8)], "hidden_states")
    np.testing.assert_array_equal(rows, hs)
    np.testing.assert_array_equal(out_tids, tids)
    writer.close()


@pytest.mark.parametrize("algo", [None, "auto", "crc32", "xxh3_64", "none"])
def test_checksum_algorithms_roundtrip_and_corruption_detection(algo, monkeypatch):
    from vllm.distributed.aux_output_connector._codec import (
        _load,
        _resolve_checksum_algo,
        _serialize_object,
        _xxhash,
    )

    monkeypatch.delenv("VLLM_AUX_OUTPUT_CHECKSUM", raising=False)
    if algo == "xxh3_64" and _xxhash is None:
        pytest.skip("xxhash not installed")

    resolved = _resolve_checksum_algo(algo)
    if algo in (None, "auto"):
        assert resolved == ("xxh3_64" if _xxhash is not None else "crc32")
    tids = np.arange(16, dtype=np.int32)
    hs = np.arange(16 * 32, dtype=np.int16).reshape(16, 32)
    raw = (
        _serialize_object({"token_ids": tids, "hidden_states": hs}, {"start": "0"})
        if algo is None
        else _serialize_object(
            {"token_ids": tids, "hidden_states": hs},
            {"start": "0"},
            checksum_algo=algo,
        )
    )
    fields, meta = _load("job/g/chk", raw)
    if resolved == "none":
        assert meta.get("checksum") == "none"
    else:
        assert resolved in meta
    np.testing.assert_array_equal(fields["hidden_states"], hs)
    np.testing.assert_array_equal(fields["token_ids"], tids)

    # Flip one byte in the tensor payload -> must raise AuxObjectCorrupted when hashed.
    if resolved != "none":
        corrupted = bytearray(raw)
        corrupted[-1] ^= 0xFF
        with pytest.raises(AuxObjectCorrupted, match="does not match its checksum"):
            _load("job/g/chk", bytes(corrupted))


def test_read_aux_spans_batch_pipelined_mr_get_into_and_oversized_fallback():
    from vllm.distributed.aux_output_connector.object_store import (
        read_aux_spans_batch,
    )

    native, store = _make_fake_mr_store(mr_put=True, mr_get=True)
    writer = AuxObjectWriter(store, timeout_s=5.0)
    rng = np.random.default_rng(7)
    n_seqs, blocks_per_seq, rows_per_block, width = 4, 5, 4, 16
    expected = rng.integers(
        -500,
        500,
        size=(n_seqs, blocks_per_seq * rows_per_block, width),
        dtype=np.int16,
    )
    tids = np.arange(blocks_per_seq * rows_per_block, dtype=np.int32)
    spans_list: list[list[tuple[str, int, int]]] = []
    for s in range(n_seqs):
        batch = []
        spans = []
        for b in range(blocks_per_seq):
            st, en = b * rows_per_block, (b + 1) * rows_per_block
            k = f"job/g/s{s}/b{b}"
            batch.append(
                (
                    k,
                    {"routed_experts": expected[s, st:en], "token_ids": tids[st:en]},
                    {"start": str(st)},
                )
            )
            spans.append((k, st, en))
        writer.put(batch)
        spans_list.append(spans)
    wait_for_writer(writer)

    # Trigger -600 oversized fallback and transient -703 (REPLICA_IS_NOT_READY) retry.
    native.transient_errors["job/g/s0/b0"] = [-703]
    native.transient_errors["job/g/s0/b1"] = [-600]
    prealloc = np.empty_like(expected)
    res = read_aux_spans_batch(
        store, spans_list, field="routed_experts", timeout_s=5.0, out=prealloc
    )
    assert native.get_into_calls >= 1
    assert not native.transient_errors["job/g/s0/b0"]
    assert not native.transient_errors["job/g/s0/b1"]
    assert native.buf_get_calls >= 1
    assert len(res) == n_seqs
    for s, (rows, r_tids, r_pos, _) in enumerate(res):
        np.testing.assert_array_equal(rows, expected[s])
        np.testing.assert_array_equal(r_tids, tids)
        np.testing.assert_array_equal(r_pos, np.arange(len(tids), dtype=np.int64))
    native.transient_errors["job/g/s0/b0"] = [-701]
    with pytest.raises(RuntimeError, match="-701"):
        store.get_batch_into_mr(["job/g/s0/b0"], 0)
    writer.close()
    assert not native.registered


def test_cp_token_ranges_and_slice_aux_spans():
    from vllm.distributed.aux_output_connector.object_store import (
        cp_token_ranges,
        slice_aux_spans,
    )

    assert cp_token_ranges(32, 0, 1, zigzag=True) == [(0, 32)]
    assert cp_token_ranges(32, 0, 4, zigzag=True) == [(0, 4), (28, 32)]
    assert cp_token_ranges(32, 1, 4, zigzag=True) == [(4, 8), (24, 28)]
    assert cp_token_ranges(32, 3, 4, zigzag=True) == [(12, 16), (16, 20)]
    assert cp_token_ranges(32, 2, 4, zigzag=False) == [(16, 24)]

    with pytest.raises(ValueError, match="Invalid CP"):
        cp_token_ranges(32, 4, 4)
    with pytest.raises(ValueError, match="divisible"):
        cp_token_ranges(30, 0, 4, zigzag=True)

    spans = [(f"k{i}", i * 8, (i + 1) * 8) for i in range(4)]
    # Zigzag CP=4 rank 0: [0, 4) and [28, 32) -> only k0 and k3 fetched!
    sliced = slice_aux_spans(spans, [(0, 4), (28, 32)])
    assert sliced == [("k0", 0, 4), ("k3", 28, 32)]
    # Boundary-straddling range [6, 18) -> k0[6,8), k1[8,16), k2[16,18)
    assert slice_aux_spans(spans, [(6, 18)]) == [
        ("k0", 6, 8),
        ("k1", 8, 16),
        ("k2", 16, 18),
    ]
    with pytest.raises(ValueError, match="non-overlapping"):
        slice_aux_spans(spans, [(0, 10), (8, 16)])


def test_read_aux_spans_cp_on_demand_fetches_only_needed_keys():
    from vllm.distributed.aux_output_connector.object_store import (
        cp_token_ranges,
        read_aux_spans,
        read_aux_spans_batch,
    )

    class _TrackingStore(DictObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.fetched_keys: list[str] = []

        def get(self, key: str) -> bytes | None:
            self.fetched_keys.append(key)
            return super().get(key)

        def get_batch(self, keys):
            self.fetched_keys.extend(keys)
            return [super(self.__class__, self).get(k) for k in keys]

    store = _TrackingStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    seq_len, obs, width = 32, 4, 8
    rng = np.random.default_rng(123)
    data = rng.integers(-1000, 1000, size=(seq_len, width), dtype=np.int16)
    tids = np.arange(seq_len, dtype=np.int32)
    spans = []
    batch = []
    for i in range(seq_len // obs):
        st, en = i * obs, (i + 1) * obs
        k = f"job/g/b{i}"
        batch.append(
            (
                k,
                {"routed_experts": data[st:en], "token_ids": tids[st:en]},
                {"start": str(st)},
            )
        )
        spans.append((k, st, en))
    writer.put(batch)
    wait_for_writer(writer)
    writer.close()

    # CP=4 Zigzag rank 0 needs [0, 4) and [28, 32) -> strictly 2/8 objects fetched!
    ranges = cp_token_ranges(seq_len, 0, 4, zigzag=True)
    got_rows, got_tids, got_pos = read_aux_spans(
        store, spans, field="routed_experts", token_ranges=ranges
    )
    assert set(store.fetched_keys) == {"job/g/b0", "job/g/b7"}
    exp_rows = np.concatenate([data[0:4], data[28:32]], axis=0)
    exp_tids = np.concatenate([tids[0:4], tids[28:32]])
    exp_pos = np.array([0, 1, 2, 3, 28, 29, 30, 31], dtype=np.int64)
    np.testing.assert_array_equal(got_rows, exp_rows)
    np.testing.assert_array_equal(got_tids, exp_tids)
    np.testing.assert_array_equal(got_pos, exp_pos)
    verify_aux_rows(exp_tids, exp_pos, got_tids, got_pos)

    # Batch API with token_ranges_list
    store.fetched_keys.clear()
    batch_res = read_aux_spans_batch(
        store, [spans], field="routed_experts", token_ranges_list=[ranges]
    )
    assert set(store.fetched_keys) == {"job/g/b0", "job/g/b7"}
    np.testing.assert_array_equal(batch_res[0][0], exp_rows)

    # Original span gap validation is still enforced even when token_ranges is passed
    with pytest.raises(ValueError, match="starts at 8, not at"):
        read_aux_spans(
            store, [spans[0], spans[2]], field="routed_experts", token_ranges=[(0, 4)]
        )


def test_writer_dedup_existing_skips_content_keys_and_keeps_tail_keys():
    class _ExistAwareStore(DictObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.exist_calls: list[list[str]] = []
            self.put_keys: list[str] = []
            self.inject_error_code = False

        def batch_is_exist(self, keys):
            self.exist_calls.append(list(keys))
            if self.inject_error_code:
                # Negative error code must NOT be misread as True!
                return [False for _ in keys]
            return [k in self.objects for k in keys]

        def put_batch(self, keys, values):
            self.put_keys.extend(keys)
            super().put_batch(keys, values)

    store = _ExistAwareStore()
    writer = AuxObjectWriter(store, timeout_s=5.0, dedup_existing=True)
    arr = np.arange(8, dtype=np.int32)
    # First write: k1 and tail-1 are fresh -> both written, tail-1 not queried in exist
    writer.put(
        [
            ("job/g/blk-1", {"token_ids": arr}, {"start": "0"}),
            ("job/g/tail-abc", {"token_ids": arr}, {"start": "8"}),
        ]
    )
    wait_for_writer(writer)
    assert store.exist_calls == [["job/g/blk-1"]]
    assert store.put_keys == ["job/g/blk-1", "job/g/tail-abc"]

    # Second write: blk-1 & mm-1 (if pre-existing) skipped; blk-2 written
    store.objects["job/g/mm-hash1"] = store.objects["job/g/blk-1"]
    store.put_keys.clear()
    writer.put(
        [
            ("job/g/blk-1", {"token_ids": arr}, {"start": "0"}),
            ("job/g/mm-hash1", {"token_ids": arr}, {"start": "0"}),
            ("job/g/blk-2", {"token_ids": arr}, {"start": "8"}),
        ]
    )
    wait_for_writer(writer)
    assert store.put_keys == ["job/g/blk-2"]

    # All-existing batch: 0 put_batch calls, on_done still fires
    store.put_keys.clear()
    done_flag = []
    writer.put(
        [("job/g/blk-1", {"token_ids": arr}, {"start": "0"})],
        on_done=lambda: done_flag.append(True),
    )
    wait_for_writer(writer)
    assert store.put_keys == []
    assert done_flag == [True]
    writer.close()

    # MooncakeAuxObjectStore.batch_is_exist treats negative error codes as False
    class _RawNegativeExist:
        def batch_is_exist(self, keys):
            return [1, 0, -1, -200]

    mc_store = MooncakeAuxObjectStore(_RawNegativeExist(), replicate_config=object())
    assert mc_store.batch_is_exist(["a", "b", "c", "d"]) == [True, False, False, False]


def test_audit_regressions_two_tuple_drop_memoryview_mr_abort_and_out_validation():
    from vllm.distributed.aux_output_connector._codec import _serialize_object
    from vllm.distributed.aux_output_connector.object_store import (
        _iter_mr_chunks,
        _pool_map_wait,
        _split_mr_chunks,
        read_aux_spans_batch,
    )

    # 1. AuxObjectWriter.put() accepts 2-tuple (key, fields) without crashing.
    store = DictObjectStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    writer.put([("job/g/two-tuple", {"routed_experts": _rows(0, 4)})])
    wait_for_writer(writer)
    writer.close()
    np.testing.assert_array_equal(
        read_aux_rows(store, ["job/g/two-tuple"], "routed_experts"), _rows(0, 4)
    )

    # 2. _get_batch decodes memoryview drop markers cleanly.
    native, mr_store = _make_fake_mr_store(mr_put=True, mr_get=True)
    native.objects["job/g/gone.dropped"] = b"store full"
    with pytest.raises(BlockObjectStoreError, match="dropped it: store full"):
        read_aux_spans(mr_store, [("job/g/gone", 0, 4)], timeout_s=1.0)

    # 3. _iter_mr_chunks: no deadlock on fetcher error or stall on consumer abort.
    native.objects.clear()
    for i in range(6):
        native.objects[f"job/g/ok-{i}"] = _serialize_object(
            {
                "routed_experts": _rows(i * 4, 4),
                "token_ids": np.arange(i * 4, (i + 1) * 4, dtype=np.int32),
            },
            {"start": str(i * 4)},
        )
    native.objects["job/g/miss.dropped"] = b"dropped"
    with pytest.raises(BlockObjectStoreError, match="dropped it: dropped"):
        list(
            _iter_mr_chunks(
                mr_store,
                [f"job/g/ok-{i}" for i in range(4)] + ["job/g/miss"],
                time.monotonic() + 2.0,
                2.0,
            )
        )
    # Consumer break on chunk 0 unwinds fetcher waiting on a missing key fast.
    mr_store.plan_read_chunks = lambda ks: [[k] for k in ks]  # type: ignore[method-assign]
    t0 = time.monotonic()
    gen = _iter_mr_chunks(
        mr_store, ["job/g/ok-0", "job/g/never-written"], time.monotonic() + 30.0, 30.0
    )
    chunk_keys, _ = next(gen)
    assert chunk_keys == ["job/g/ok-0"]
    gen.close()
    assert time.monotonic() - t0 < 2.0
    assert mr_store._read_mr_slots.qsize() == 2

    # 4. read_aux_spans_batch validates out and slices oversized out to exact rows;
    # missing requested field raises AuxObjectCorrupted (not KeyError).
    spans = [("job/g/ok-0", 0, 4)]
    big_out = [np.empty((10, 2, 3), dtype=np.uint8)]
    got_rows, _, _, _ = read_aux_spans_batch(
        mr_store, [spans], field="routed_experts", out=big_out
    )[0]
    assert got_rows.shape == (4, 2, 3)
    with pytest.raises(ValueError, match="out length"):
        read_aux_spans_batch(mr_store, [spans], field="routed_experts", out=[])
    with pytest.raises(ValueError, match="out\\[0\\] has shape"):
        read_aux_spans_batch(
            mr_store,
            [spans],
            field="routed_experts",
            out=[np.empty((2, 2, 3), dtype=np.uint8)],
        )
    with pytest.raises(AuxObjectCorrupted, match="has no field 'missing_field'"):
        read_aux_spans_batch(mr_store, [spans], field="missing_field")

    # 5. _split_mr_chunks bounds chunk payload size.
    objs = [(f"k{i}", {"a": np.zeros(1024, dtype=np.uint8)}, {}) for i in range(5)]
    chunks = _split_mr_chunks(objs, max_bytes=2048)
    assert [len(c) for c in chunks] == [2, 2, 1]

    # 6. _pool_map_wait drains running sibling tasks before re-raising on error.
    from concurrent.futures import ThreadPoolExecutor

    started = threading.Event()
    finished = threading.Event()

    def _task(idx: int) -> int:
        if idx == 0:
            assert started.wait(2.0)
            raise RuntimeError("boom")
        started.set()
        time.sleep(0.05)
        finished.set()
        return idx

    with (
        ThreadPoolExecutor(max_workers=2) as pool,
        pytest.raises(RuntimeError, match="boom"),
    ):
        _pool_map_wait(pool, _task, [0, 1])
    assert finished.is_set()
    mr_store.close()


def test_aux_output_metrics_counters():
    from vllm.distributed.aux_output_connector.object_store import (
        cp_token_ranges,
        get_aux_output_metrics,
        read_aux_spans,
        reset_aux_output_metrics,
    )

    reset_aux_output_metrics()
    init = get_aux_output_metrics()
    assert init == {
        "aux_write_bytes": 0,
        "aux_dedup_hit_ratio": 0.0,
        "aux_mr_slab_bytes": 0,
        "aux_cp_read_amp": 1.0,
        "aux_dropped_count": 0,
    }

    class _DedupAndDropStore(DictObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.fail_writes = False

        def batch_is_exist(self, keys):
            return [k in self.objects for k in keys]

        def put_batch(self, keys, values):
            if self.fail_writes and not all(k.endswith(".dropped") for k in keys):
                raise RuntimeError("disk full")
            super().put_batch(keys, values)

    store = _DedupAndDropStore()
    writer = AuxObjectWriter(store, timeout_s=2.0, dedup_existing=True)
    data = np.arange(16 * 4, dtype=np.int16).reshape(16, 4)
    tids = np.arange(16, dtype=np.int32)
    objs = [
        (
            f"job/g/b{i}",
            {
                "routed_experts": data[i * 4 : (i + 1) * 4],
                "token_ids": tids[i * 4 : (i + 1) * 4],
            },
            {"start": str(i * 4)},
        )
        for i in range(4)
    ]
    writer.put(objs)
    wait_for_writer(writer)
    m1 = get_aux_output_metrics()
    assert m1["aux_write_bytes"] > 0
    assert m1["aux_dedup_hit_ratio"] == 0.0

    # Re-putting 2 existing + 2 new keys -> dedup checked=8, hits=2 -> ratio=0.25
    objs2 = objs[:2] + [
        (
            f"job/g/b{i}",
            {"routed_experts": data[:4], "token_ids": tids[:4]},
            {"start": "0"},
        )
        for i in (4, 5)
    ]
    writer.put(objs2)
    wait_for_writer(writer)
    m2 = get_aux_output_metrics()
    assert m2["aux_dedup_hit_ratio"] == pytest.approx(0.25)

    # Trigger drop counter
    store.fail_writes = True
    writer.put(
        [
            (
                "job/g/drop0",
                {"routed_experts": data[:4], "token_ids": tids[:4]},
                {"start": "0"},
            )
        ]
    )
    wait_for_writer(writer)
    assert get_aux_output_metrics()["aux_dropped_count"] == 1

    # CP read amp: aligned CP=2 slice fetches 8 tokens for 8 requested (1.0),
    # while unaligned slice [2, 6) fetches 8 tokens for 4 requested (2.0).
    spans = [(f"job/g/b{i}", i * 4, (i + 1) * 4) for i in range(4)]
    read_aux_spans(
        store,
        spans,
        field="routed_experts",
        token_ranges=cp_token_ranges(16, 0, 2, zigzag=True),
    )
    assert get_aux_output_metrics()["aux_cp_read_amp"] == pytest.approx(1.0)
    reset_aux_output_metrics()
    read_aux_spans(store, spans, field="routed_experts", token_ranges=[(2, 6)])
    assert get_aux_output_metrics()["aux_cp_read_amp"] == pytest.approx(2.0)

    # MR slab bytes tracks live allocation and returns to 0 on close().
    reset_aux_output_metrics()
    _, mr_store = _make_fake_mr_store(mr_put=True)
    slab = mr_store.acquire_mr_slab(0, 1024 * 1024, is_read=False)
    assert slab is not None
    assert get_aux_output_metrics()["aux_mr_slab_bytes"] >= 64 * 1024 * 1024
    mr_store.close()
    assert get_aux_output_metrics()["aux_mr_slab_bytes"] == 0
    writer.close()


def test_aux_object_writer_flush_sync_mr_pipeline_and_markers():
    """`AuxObjectWriter.flush` waits for sync puts, Stage-2 MR sends, and drop
    markers, raises `TimeoutError` on expiry, and returns cleanly after `close`."""
    gate = threading.Event()
    entered = threading.Event()

    class _GatedStore(DictObjectStore):
        def put_batch(self, keys: list[str], values: list[bytes]) -> None:
            entered.set()
            assert gate.wait(timeout=5.0)
            super().put_batch(keys, values)

    store = _GatedStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    try:
        # Idle flush returns immediately.
        writer.flush(timeout_s=1.0)

        data = np.arange(8, dtype=np.int32).reshape(4, 2)
        tids = np.arange(4, dtype=np.int32)
        writer.put(
            [("job/g/b0", {"routed_experts": data, "token_ids": tids}, {"start": "0"})]
        )
        assert entered.wait(timeout=2.0)
        with pytest.raises(TimeoutError):
            writer.flush(timeout_s=0.05)
        gate.set()
        writer.flush(timeout_s=5.0)
        assert "job/g/b0" in store.objects
    finally:
        gate.set()
        writer.close()

    # Stage-2 MR pipeline: flush must wait for `_sender_thread` RDMA send.
    mr_gate = threading.Event()
    mr_entered = threading.Event()
    backing, mr_store = _make_fake_mr_store(mr_put=True)
    orig_mr_put = mr_store.put_batch_from_mr

    def _gated_mr_put(keys, ptrs, sizes):
        mr_entered.set()
        assert mr_gate.wait(timeout=5.0)
        return orig_mr_put(keys, ptrs, sizes)

    mr_store.put_batch_from_mr = _gated_mr_put
    mr_writer = AuxObjectWriter(mr_store, timeout_s=5.0)
    try:
        mr_writer.put(
            [("job/g/mr0", {"routed_experts": data, "token_ids": tids}, {"start": "0"})]
        )
        assert mr_entered.wait(timeout=2.0)
        with pytest.raises(TimeoutError):
            mr_writer.flush(timeout_s=0.05)
        mr_gate.set()
        mr_writer.flush(timeout_s=5.0)
        assert "job/g/mr0" in backing.objects
    finally:
        mr_gate.set()
        mr_writer.close()

    # Drop-marker settlement: flush must wait until failed-write marker lands.
    mk_gate = threading.Event()
    mk_entered = threading.Event()

    class _MarkerGatedStore(DictObjectStore):
        def put_batch(self, keys: list[str], values: list[bytes]) -> None:
            if any(k.endswith(".dropped") for k in keys):
                mk_entered.set()
                assert mk_gate.wait(timeout=5.0)
                super().put_batch(keys, values)
                return
            raise RuntimeError("injected write failure")

    mk_store = _MarkerGatedStore()
    mk_writer = AuxObjectWriter(mk_store, timeout_s=5.0)
    try:
        mk_writer.put(
            [("job/g/m0", {"routed_experts": data, "token_ids": tids}, {"start": "0"})]
        )
        assert mk_entered.wait(timeout=2.0)
        with pytest.raises(TimeoutError):
            mk_writer.flush(timeout_s=0.05)
        mk_gate.set()
        mk_writer.flush(timeout_s=5.0)
        assert "job/g/m0.dropped" in mk_store.objects
    finally:
        mk_gate.set()
        mk_writer.close()

    # Flushing an already-closed writer returns immediately without blocking.
    mk_writer.flush(timeout_s=1.0)


def test_worker_flush_aux_output_and_connector_delegation():
    """`WorkerBase.flush_aux_output` applies metadata then drains pending writes,
    and `ObjectAuxOutputWorkerConnector.flush` delegates to `AuxObjectWriter.flush`."""
    from types import SimpleNamespace

    from vllm.distributed.aux_output_connector.worker import (
        ObjectAuxOutputWorkerConnector,
    )
    from vllm.v1.worker.worker_base import WorkerBase

    events: list[tuple] = []

    class _FakeConnector:
        def begin_step(self, meta) -> None:
            events.append(("begin_step", meta))

        def flush(self, timeout_s: float | None = None) -> None:
            events.append(("flush", timeout_s))

    worker = SimpleNamespace(
        model_runner=SimpleNamespace(aux_output_connector=_FakeConnector())
    )
    WorkerBase.flush_aux_output(worker, "meta0")  # type: ignore[arg-type]
    assert events == [("begin_step", "meta0"), ("flush", None)]

    worker_none = SimpleNamespace(
        model_runner=SimpleNamespace(aux_output_connector=None)
    )
    WorkerBase.flush_aux_output(worker_none, "meta0")  # type: ignore[arg-type]

    # ObjectAuxOutputWorkerConnector.flush forwards to its AuxObjectWriter.
    flushed: list[float | None] = []
    conn = object.__new__(ObjectAuxOutputWorkerConnector)
    conn._writer = SimpleNamespace(  # type: ignore[assignment]
        flush=lambda timeout_s=None: flushed.append(timeout_s)
    )
    conn.flush(timeout_s=2.5)
    assert flushed == [2.5]
    conn._writer = None
    conn.flush()


def test_read_aux_fields_single_pass_cp_out_and_validation():
    import torch

    from vllm.distributed.aux_output_connector.fields import (
        HIDDEN_STATES,
        TOPK_LOGPROBS,
        TOPK_TOKEN_IDS,
    )
    from vllm.distributed.aux_output_connector.object_store import (
        cp_token_ranges,
        read_aux_fields,
        read_aux_fields_batch,
    )

    class _CountingStore(DictObjectStore):
        def __init__(self) -> None:
            super().__init__()
            self.get_keys: list[str] = []

        def get(self, key: str) -> bytes | None:
            self.get_keys.append(key)
            return super().get(key)

    store = _CountingStore()
    writer = AuxObjectWriter(store, timeout_s=5.0)
    n_tok, k, hidden_dim, block_size = 16, 8, 12, 4
    tids = np.arange(300, 300 + n_tok, dtype=np.int32)
    topk_ids = torch.arange(n_tok * k, dtype=torch.int32).reshape(n_tok, k)
    topk_lps = -torch.rand((n_tok, k), dtype=torch.float32)
    hidden = torch.randn((n_tok, hidden_dim), dtype=torch.bfloat16)
    spans = [(f"run/g/b{i}", i * block_size, (i + 1) * block_size) for i in range(4)]

    writer.put(
        [
            (
                key,
                {
                    "token_ids": tids[s:e],
                    TOPK_TOKEN_IDS: topk_ids[s:e].numpy(),
                    TOPK_LOGPROBS: topk_lps[s:e].numpy(),
                    HIDDEN_STATES: hidden[s:e].view(torch.int16).numpy(),
                },
                {"start": str(s), f"{HIDDEN_STATES}_dtype": "bfloat16"},
            )
            for key, s, e in spans
        ]
    )
    wait_for_writer(writer)

    # 1. Single-pass read of 3 fields fetches each of the 4 objects once.
    store.get_keys.clear()
    out_bufs = {
        TOPK_TOKEN_IDS: torch.empty((n_tok, k), dtype=torch.int32),
        TOPK_LOGPROBS: torch.empty((n_tok, k), dtype=torch.float32),
        HIDDEN_STATES: torch.empty((n_tok, hidden_dim), dtype=torch.bfloat16),
    }
    got, got_tids, got_pos = read_aux_fields(
        store,
        spans,
        (TOPK_TOKEN_IDS, TOPK_LOGPROBS, HIDDEN_STATES),
        out=out_bufs,
    )
    assert len(store.get_keys) == 4
    assert got[TOPK_TOKEN_IDS].data_ptr() == out_bufs[TOPK_TOKEN_IDS].data_ptr()
    assert got[TOPK_LOGPROBS].data_ptr() == out_bufs[TOPK_LOGPROBS].data_ptr()
    assert got[HIDDEN_STATES].data_ptr() == out_bufs[HIDDEN_STATES].data_ptr()
    assert torch.equal(got[TOPK_TOKEN_IDS], topk_ids)
    assert torch.equal(got[TOPK_LOGPROBS], topk_lps)
    assert got[HIDDEN_STATES].dtype == torch.bfloat16
    assert torch.equal(got[HIDDEN_STATES], hidden)
    verify_aux_rows(tids, np.arange(n_tok), got_tids, got_pos)

    # 2. Partial out dict + duplicate field names deduplicate cleanly.
    store.get_keys.clear()
    partial_out = {TOPK_LOGPROBS: torch.empty((n_tok + 2, k), dtype=torch.float32)}
    got2, _, _ = read_aux_fields(
        store,
        spans,
        (TOPK_TOKEN_IDS, TOPK_LOGPROBS, TOPK_TOKEN_IDS),
        out=partial_out,
    )
    assert len(store.get_keys) == 4
    assert got2[TOPK_LOGPROBS].data_ptr() == partial_out[TOPK_LOGPROBS].data_ptr()
    assert got2[TOPK_LOGPROBS].shape == (n_tok, k)
    assert torch.equal(got2[TOPK_TOKEN_IDS], topk_ids)
    assert torch.equal(got2[TOPK_LOGPROBS], topk_lps)

    # 3. Batch + CP=4 zigzag selective read + empty sequence in same batch.
    store.get_keys.clear()
    ranges = cp_token_ranges(n_tok, 0, 4, zigzag=True)
    batch_res = read_aux_fields_batch(
        store,
        [spans, []],
        (TOPK_TOKEN_IDS, TOPK_LOGPROBS),
        out=[None, None],
        token_ranges_list=[ranges, None],
    )
    assert set(store.get_keys) == {"run/g/b0", "run/g/b3"}
    assert len(store.get_keys) == 2
    cp_got, cp_tids, cp_pos = batch_res[0]
    assert torch.equal(
        cp_got[TOPK_TOKEN_IDS], torch.cat([topk_ids[0:2], topk_ids[14:16]], dim=0)
    )
    assert torch.equal(
        cp_got[TOPK_LOGPROBS], torch.cat([topk_lps[0:2], topk_lps[14:16]], dim=0)
    )
    verify_aux_rows(
        np.concatenate([tids[0:2], tids[14:16]]),
        np.array([0, 1, 14, 15], dtype=np.int64),
        cp_tids,
        cp_pos,
    )
    empty_got, empty_tids, empty_pos = batch_res[1]
    assert len(empty_got[TOPK_TOKEN_IDS]) == 0
    assert len(empty_got[TOPK_LOGPROBS]) == 0
    assert len(empty_tids) == 0 and len(empty_pos) == 0

    # 4. Input & error validation (incl. Mapping-as-out, 1-field label, dtype/shape,
    # bfloat16 vs int16 conflation, non-contiguous/read-only NumPy, inverted spans,
    # empty spans_list checks, and Iterable fields like dict_keys / frozenset).
    assert read_aux_fields_batch(store, [], frozenset({TOPK_LOGPROBS})) == []
    got_keys, _, _ = read_aux_fields(store, spans, out_bufs.keys(), out=out_bufs)
    assert set(got_keys) == set(out_bufs)

    # Pruned/empty sequence with pre-allocated out preserves dtype & 0-row shape.
    pruned_out = {
        TOPK_LOGPROBS: torch.empty((4, k), dtype=torch.float32),
        HIDDEN_STATES: torch.empty((4, hidden_dim), dtype=torch.bfloat16),
    }
    pruned_res, pruned_tids, pruned_pos = read_aux_fields(
        store, spans, (TOPK_LOGPROBS, HIDDEN_STATES), out=pruned_out, token_ranges=[]
    )
    assert pruned_res[TOPK_LOGPROBS].shape == (0, k)
    assert pruned_res[TOPK_LOGPROBS].dtype == torch.float32
    assert (
        pruned_res[TOPK_LOGPROBS].untyped_storage().data_ptr()
        == pruned_out[TOPK_LOGPROBS].untyped_storage().data_ptr()
    )
    assert pruned_res[HIDDEN_STATES].shape == (0, hidden_dim)
    assert pruned_res[HIDDEN_STATES].dtype == torch.bfloat16
    assert (
        pruned_res[HIDDEN_STATES].untyped_storage().data_ptr()
        == pruned_out[HIDDEN_STATES].untyped_storage().data_ptr()
    )
    assert len(pruned_tids) == 0 and len(pruned_pos) == 0

    # NumPy out (writable C-contiguous) works zero-copy; non-contiguous/read-only fail.
    np_out_buf = np.empty((n_tok, k), dtype=np.float32)
    got_np, _, _ = read_aux_fields(
        store, spans, (TOPK_LOGPROBS,), out={TOPK_LOGPROBS: np_out_buf}
    )
    assert got_np[TOPK_LOGPROBS].data_ptr() == np_out_buf.ctypes.data
    ro_buf = np.empty((n_tok, k), dtype=np.float32)
    ro_buf.setflags(write=False)
    with pytest.raises(ValueError, match="C-contiguous and writable"):
        read_aux_fields(store, spans, (TOPK_LOGPROBS,), out={TOPK_LOGPROBS: ro_buf})
    strided_buf = np.empty((n_tok, k * 2), dtype=np.float32)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous and writable"):
        read_aux_fields(
            store, spans, (TOPK_LOGPROBS,), out={TOPK_LOGPROBS: strided_buf}
        )

    with pytest.raises(TypeError, match="not a str"):
        read_aux_fields(store, spans, TOPK_LOGPROBS)
    with pytest.raises(TypeError, match="not a str"):
        read_aux_fields(store, spans, bytearray(b"topk"))
    with pytest.raises(TypeError, match="non-empty str"):
        read_aux_fields(store, spans, [123])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="fields must be non-empty"):
        read_aux_fields(store, spans, ())
    with pytest.raises(TypeError, match="not a mapping"):
        read_aux_fields_batch(
            store,
            [spans],
            (TOPK_LOGPROBS,),
            out={TOPK_LOGPROBS: out_bufs[TOPK_LOGPROBS]},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="token_ranges_list length"):
        read_aux_fields_batch(store, [], (TOPK_LOGPROBS,), token_ranges_list=[None])
    with pytest.raises(ValueError, match="out length"):
        read_aux_fields_batch(store, [], (TOPK_LOGPROBS,), out=[None])
    with pytest.raises(ValueError, match="unknown field"):
        read_aux_fields(
            store,
            spans,
            (TOPK_TOKEN_IDS, TOPK_LOGPROBS),
            out={"typo_field": torch.empty((n_tok, k), dtype=torch.float32)},
        )
    with pytest.raises(ValueError, match="out\\[0\\]\\['topk_logprobs'\\] has shape"):
        read_aux_fields(
            store,
            spans,
            (TOPK_LOGPROBS,),
            out={TOPK_LOGPROBS: torch.empty((2, k), dtype=torch.float32)},
        )
    with pytest.raises(ValueError, match="out\\[0\\]\\['topk_token_ids'\\] has shape"):
        read_aux_fields(
            store,
            spans,
            (TOPK_TOKEN_IDS,),
            out={TOPK_TOKEN_IDS: torch.empty((n_tok, k), dtype=torch.int64)},
        )
    # bfloat16 vs int16 out conflation must be rejected before scattering.
    with pytest.raises(ValueError, match="dtype int16, expected bfloat16"):
        read_aux_fields(
            store,
            spans,
            (HIDDEN_STATES,),
            out={HIDDEN_STATES: torch.empty((n_tok, hidden_dim), dtype=torch.int16)},
        )
    with pytest.raises(ValueError, match="invalid range"):
        read_aux_fields(store, [("run/g/b0", 4, 2)], (TOPK_LOGPROBS,))
    with pytest.raises(AuxObjectCorrupted, match="has no field 'missing'"):
        read_aux_fields(store, spans, (TOPK_TOKEN_IDS, "missing"))

    # 5. Cross-object schema/metadata mismatch must raise AuxObjectCorrupted.
    bad_store = DictObjectStore()
    bad_writer = AuxObjectWriter(bad_store, timeout_s=5.0)
    bad_writer.put(
        [
            (
                "m/b0",
                {
                    "token_ids": tids[:4],
                    "f": np.zeros((4, 4), dtype=np.float32),
                },
                {"start": "0"},
            ),
            (
                "m/b1",
                {
                    "token_ids": tids[4:8],
                    "f": np.zeros((4, 4), dtype=np.int16),
                },
                {"start": "4", "f_dtype": "bfloat16"},
            ),
        ]
    )
    wait_for_writer(bad_writer)
    with pytest.raises(AuxObjectCorrupted, match="expected trailing shape"):
        read_aux_fields(bad_store, [("m/b0", 0, 4), ("m/b1", 4, 8)], ("f",))
    # Genuine int16 object must reject torch.bfloat16 out buffer.
    bad_writer.put(
        [
            (
                "m/i16",
                {"token_ids": tids[:4], "raw_i16": np.zeros((4, 4), dtype=np.int16)},
                {"start": "0"},
            )
        ]
    )
    wait_for_writer(bad_writer)
    with pytest.raises(ValueError, match="dtype bfloat16"):
        read_aux_fields(
            bad_store,
            [("m/i16", 0, 4)],
            ("raw_i16",),
            out={"raw_i16": torch.empty((4, 4), dtype=torch.bfloat16)},
        )
    bad_writer.close()

    # 6. GRPO multi-sequence shared prefix + parallel RDMA MR pipeline path.
    native, mr_store = _make_fake_mr_store(mr_put=True, mr_get=True)
    mr_fetched_keys: list[str] = []
    orig_get_into = native.batch_get_into

    def _recording_get_into(keys: list[str], ptrs: list[int], sizes: list[int]):
        mr_fetched_keys.extend(keys)
        return orig_get_into(keys, ptrs, sizes)

    native.batch_get_into = _recording_get_into  # type: ignore[method-assign]
    mr_writer = AuxObjectWriter(mr_store, timeout_s=5.0)
    fp16 = torch.randn((n_tok, 6), dtype=torch.float16)
    mr_objs = [
        (
            f"grpo/b{i}",
            {
                "token_ids": tids[i * 4 : (i + 1) * 4],
                TOPK_TOKEN_IDS: topk_ids[i * 4 : (i + 1) * 4].numpy(),
                TOPK_LOGPROBS: topk_lps[i * 4 : (i + 1) * 4].numpy(),
                "fp16_feat": fp16[i * 4 : (i + 1) * 4].numpy(),
            },
            {"start": str(i * 4), "fp16_feat_dtype": "float16"},
        )
        for i in range(3)
    ]
    mr_objs.append(
        (
            "grpo/s1_b2",
            {
                "token_ids": tids[12:16],
                TOPK_TOKEN_IDS: topk_ids[12:16].numpy(),
                TOPK_LOGPROBS: topk_lps[12:16].numpy(),
                "fp16_feat": fp16[12:16].numpy(),
            },
            {"start": "8", "fp16_feat_dtype": "float16"},
        )
    )
    mr_writer.put(mr_objs)
    wait_for_writer(mr_writer)
    # seq0 uses [b0, b1, b2], seq1 shares prefix [b0, b1] and diverges at [s1_b2]
    seq0_spans = [("grpo/b0", 0, 4), ("grpo/b1", 4, 8), ("grpo/b2", 8, 12)]
    seq1_spans = [("grpo/b0", 0, 4), ("grpo/b1", 4, 8), ("grpo/s1_b2", 8, 12)]
    fp16_out = torch.empty((12, 6), dtype=torch.float16)
    mr_res = read_aux_fields_batch(
        mr_store,
        [seq0_spans, seq1_spans],
        (TOPK_TOKEN_IDS, TOPK_LOGPROBS, "fp16_feat"),
        out=[{"fp16_feat": fp16_out}, None],
    )
    assert native.get_into_calls >= 1
    # 4 unique keys across 2 sequences and 3 fields -> fetched once per key.
    assert len(mr_fetched_keys) == 4
    assert set(mr_fetched_keys) == {"grpo/b0", "grpo/b1", "grpo/b2", "grpo/s1_b2"}
    assert mr_res[0][0]["fp16_feat"].data_ptr() == fp16_out.data_ptr()
    assert torch.equal(mr_res[0][0]["fp16_feat"], fp16[:12])
    assert torch.equal(mr_res[0][0][TOPK_TOKEN_IDS], topk_ids[:12])
    assert torch.equal(
        mr_res[1][0][TOPK_LOGPROBS], torch.cat([topk_lps[:8], topk_lps[12:16]], dim=0)
    )
    assert mr_store._read_mr_slots.qsize() == 2
    mr_writer.close()
    mr_store.close()

    writer.close()


def test_packed_read_mr_handles_mixed_and_small_then_large_without_cliff(monkeypatch):
    """Exact packed Read MR handles small-then-large and mixed sizes with zero cliff."""
    from vllm.distributed.aux_output_connector import _mooncake
    from vllm.distributed.aux_output_connector.object_store import (
        read_aux_spans_batch,
    )

    def _rep(sz: int, kind: str, status: str = "COMPLETE"):
        def _bad(want: str):
            raise RuntimeError(f"Expected {want}")

        return SimpleNamespace(
            status=SimpleNamespace(name=status),
            is_memory_replica=lambda: kind == "mem",
            is_disk_replica=lambda: kind == "disk",
            is_local_disk_replica=lambda: kind == "local_disk",
            get_memory_descriptor=lambda: (
                SimpleNamespace(buffer_descriptor=SimpleNamespace(size=sz))
                if kind == "mem"
                else _bad("MemoryDescriptor")
            ),
            get_disk_descriptor=lambda: (
                SimpleNamespace(object_size=sz)
                if kind == "disk"
                else _bad("DiskDescriptor")
            ),
            get_local_disk_descriptor=lambda: (
                SimpleNamespace(object_size=sz)
                if kind == "local_disk"
                else _bad("LocalDiskDescriptor")
            ),
        )

    native, store = _make_fake_mr_store(mr_put=True, mr_get=True)
    desc_calls, seen_sizes, pending_once = [], [], {"mix/0"}
    kinds = ("mem", "disk", "local_disk")

    def _batch_desc(keys: list[str]):
        desc_calls.append(list(keys))
        out = {}
        for i, k in enumerate(keys):
            if (val := native.objects.get(k)) is None:
                continue
            status = "PROCESSING" if k in pending_once else "COMPLETE"
            pending_once.discard(k)
            out[k] = [_rep(len(val), kinds[i % 3], status)]
        return out

    orig_get_into = native.batch_get_into
    monkeypatch.setattr(native, "batch_get_replica_desc", _batch_desc, raising=False)
    monkeypatch.setattr(
        native,
        "batch_get_into",
        lambda ks, ptrs, szs: (
            seen_sizes.append(list(szs)),
            orig_get_into(ks, ptrs, szs),
        )[1],
    )
    monkeypatch.setattr(_mooncake, "_READ_MR_TARGET_SLAB_BYTES", 256 * 1024)

    writer = AuxObjectWriter(store, timeout_s=5.0)
    rng = np.random.default_rng(9)

    def _write_seq(prefix: str, parts: list[np.ndarray]):
        objs, spans, cur = [], [], 0
        for i, arr in enumerate(parts):
            k = f"{prefix}/{i}"
            tids = np.arange(cur, cur + len(arr), dtype=np.int32)
            objs.append(
                (k, {"hidden_states": arr, "token_ids": tids}, {"start": str(cur)})
            )
            spans.append((k, cur, cur + len(arr)))
            cur += len(arr)
        writer.put(objs)
        wait_for_writer(writer)
        return spans, cur

    # 1) Small batch first (previously latched a tiny _read_slot_cap).
    small = [rng.integers(0, 100, (16, 16), dtype=np.int16) for _ in range(4)]
    s_spans, _ = _write_seq("small", small)
    got_s, _, _, _ = read_aux_spans_batch(store, [s_spans], field="hidden_states")[0]
    np.testing.assert_array_equal(got_s, np.concatenate(small))
    assert native.buf_get_calls == 0

    # 2) Mixed large (192 KiB) + small tails (24 KiB): byte-budgeted packing.
    mix = [rng.integers(-1000, 1000, (16, 6144), dtype=np.int16) for _ in range(4)] + [
        rng.integers(-1000, 1000, (2, 6144), dtype=np.int16) for _ in range(2)
    ]
    m_spans, total = _write_seq("mix", mix)
    seen_sizes.clear()
    got_m, tids, pos, _ = read_aux_spans_batch(
        store, [m_spans], field="hidden_states", timeout_s=5.0
    )[0]
    assert native.buf_get_calls == 0 and len(seen_sizes) >= 3 and len(desc_calls) >= 2
    flat_sz = [sz for call in seen_sizes for sz in call]
    assert min(flat_sz) < max(flat_sz) // 4
    np.testing.assert_array_equal(got_m, np.concatenate(mix))
    verify_aux_rows(
        np.arange(total, dtype=np.int32), np.arange(total, dtype=np.int64), tids, pos
    )
    assert store._read_mr_slots.qsize() == 2

    # 3) Single object above _READ_MR_MAX_SLAB_BYTES falls back without poisoning MR.
    monkeypatch.setattr(_mooncake, "_READ_MR_MAX_SLAB_BYTES", 64 * 1024)
    g0, b0 = native.get_into_calls, native.buf_get_calls
    views = store.get_batch_into_mr([m_spans[0][0]], 0)
    assert len(views) == 1 and views[0] is not None
    assert (native.get_into_calls, native.buf_get_calls) == (g0, b0 + 1)
    assert store._supports_mr_get is True
    writer.close()


@pytest.mark.parametrize("use_mr", [True, False], ids=["mr-slab", "put-batch"])
def test_parallel_write_serialization_dispatches_above_threshold(monkeypatch, use_mr):
    """Large write batches serialize in parallel via _pool_map_wait."""
    monkeypatch.setattr(object_store, "_PARALLEL_READ_MIN_BYTES", 4096)
    pool_calls: list[int] = []
    orig_pool_map = object_store._pool_map_wait
    monkeypatch.setattr(
        object_store,
        "_pool_map_wait",
        lambda p, fn, items: (
            pool_calls.append(len(items)),
            orig_pool_map(p, fn, items),
        )[1],
    )
    _, store = _make_fake_mr_store(mr_put=use_mr, mr_get=use_mr)
    writer = AuxObjectWriter(store, timeout_s=5.0)
    rng = np.random.default_rng(5)
    t4 = np.arange(4, dtype=np.int32)
    tiny = rng.integers(0, 10, (4, 8), dtype=np.int16)
    # Below threshold -> inline.
    writer.put(
        [
            (f"p/t-{i}", {"hidden_states": tiny, "token_ids": t4}, {"start": "0"})
            for i in range(2)
        ]
    )
    wait_for_writer(writer)
    assert pool_calls == []

    # Above threshold -> parallel via _pool_map_wait.
    big = rng.integers(-500, 500, (6, 8, 64), dtype=np.int16)
    objs = [
        (
            f"p/b-{i}",
            {
                "hidden_states": big[i],
                "token_ids": np.arange(i * 8, (i + 1) * 8, dtype=np.int32),
            },
            {"start": str(i * 8)},
        )
        for i in range(6)
    ]
    spans = [(f"p/b-{i}", i * 8, (i + 1) * 8) for i in range(6)]
    writer.put(objs)
    wait_for_writer(writer)
    assert pool_calls == [6]
    got, tids, pos = read_aux_spans(store, spans, field="hidden_states")
    np.testing.assert_array_equal(got, big.reshape(-1, 64))
    verify_aux_rows(
        np.arange(48, dtype=np.int32), np.arange(48, dtype=np.int64), tids, pos
    )

    if use_mr:
        # Fallback exception after _try_mr_slab -> None must not double-put slot.
        monkeypatch.setattr(writer, "_try_mr_slab", lambda *a, **kw: None)
        monkeypatch.setattr(
            object_store, "_serialize_object", Mock(side_effect=RuntimeError("boom"))
        )
        writer.put(
            [("p/err", {"hidden_states": tiny, "token_ids": t4}, {"start": "0"})]
        )
        wait_for_writer(writer)
        assert writer._free_mr_slots is not None and writer._free_mr_slots.qsize() == 3
    writer.close()


def test_plan_read_chunks_batches_64mib_objects(monkeypatch):
    """64 MiB frontier hidden-state objects must pack 4-per-chunk, not 1-by-1."""
    native, store = _make_fake_mr_store(mr_put=True, mr_get=True)
    obj_bytes = 64 * 1024 * 1024
    monkeypatch.setattr(
        store,
        "_query_key_sizes",
        lambda keys: [obj_bytes] * len(keys),
    )
    chunks = store.plan_read_chunks([f"k/{i}" for i in range(8)])
    assert [len(c) for c in chunks] == [4, 4]
    store.close()
