# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Suffix-only prompt shipment (vllm/v1/engine/prompt_ship.py): the engine
rebuilds bitwise the client's prompt and the same block hashes as a full
shipment, over the real msgpack wire format and the async client's packed
int32 prompts."""

import random
import time

import pytest

from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine import prompt_ship as PS
from vllm.v1.engine.core_client import _with_packed_prompt
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

BS = 128


def _req(rid, ids, salt=None):
    return EngineCoreRequest(
        request_id=rid,
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=salt,
        data_parallel_rank=None,
    )


def _ids(r):
    return [int(t) for t in r.prompt_token_ids]


class Wire:
    """Client -> msgpack -> engine input thread, as in core_client.py/core.py."""

    def __init__(self, lookahead=0):
        init_none_hash(sha256)
        self.client = PS.ClientPromptShip()
        self.core = PS.CorePromptShip()
        self.enc = MsgpackEncoder()
        self.dec = MsgpackDecoder(EngineCoreRequest)
        self.hasher = get_request_block_hasher(BS, sha256, lookahead)
        self.sizes = []

    def send(self, req, engine=b"e0", fail=False):
        wire = self.client.prepare(_with_packed_prompt(req), engine)
        frames = self.enc.encode(wire)
        self.sizes.append(sum(len(f) for f in frames))
        got = self.dec.decode(frames)
        try:
            if fail:
                raise RuntimeError("injected preprocessing failure")
            ship = self.core.restore(got) if got.prompt_ship is not None else None
            seed = list(ship[1]) if ship and ship[1] else None
            r = Request.from_engine_core_request(got, self.hasher, seed)
            if ship is not None:
                PS.CorePromptShip.record_hashes(ship[0], r.block_hashes)
        except RuntimeError:
            self.client.finished(req.request_id, failed=True)
            return None, wire
        self.client.finished(req.request_id, failed=False)
        return r, wire


def _full(req, hasher):
    return Request.from_engine_core_request(req, hasher)


@pytest.mark.parametrize("lookahead", [0, 7])
def test_extending_turns_exact(lookahead):
    rng = random.Random(1)
    w = Wire(lookahead)
    ids = [rng.randrange(1, 150000) for _ in range(20000)]
    for turn in range(6):
        r, wire = w.send(_req(f"r{turn}", list(ids), salt="tree-1"))
        ref = _full(_req(f"x{turn}", list(ids), salt="tree-1"), w.hasher)
        assert _ids(r) == ids
        assert list(r.block_hashes) == list(ref.block_hashes)
        if turn:
            assert wire.prompt_ship[1] > 0  # referenced the previous turn
            assert len(wire.prompt_token_ids) < 4000  # suffix only
        ids = ids + [rng.randrange(1, 150000) for _ in range(rng.randrange(1, 3000))]
    assert w.sizes[-1] < w.sizes[0] / 3


def test_fallbacks_and_interleaved_subagent():
    rng = random.Random(2)
    w = Wire()
    head = [rng.randrange(1, 150000) for _ in range(12000)]
    parent = head + [rng.randrange(1, 150000) for _ in range(5000)]
    child = head + [rng.randrange(1, 150000) for _ in range(9000)]
    # same first 1024 ids (same key), interleaved: both keep extending
    for t in range(4):
        for name, ids in (("p", parent), ("c", child)):
            r, wire = w.send(_req(f"{name}{t}", list(ids)))
            assert _ids(r) == ids
            full = _full(_req("x", list(ids)), w.hasher)
            assert list(r.block_hashes) == list(full.block_hashes)
            if t:
                assert wire.prompt_ship[1] > 0
        parent = parent + [rng.randrange(1, 150000) for _ in range(700)]
        child = child + [rng.randrange(1, 150000) for _ in range(900)]
    # a non-extending prompt (edited history) under the same key: full shipment
    edited = list(parent)
    edited[13000] += 1
    r, wire = w.send(_req("e", edited))
    assert wire.prompt_ship[1] == -1 and _ids(r) == edited
    # different salt -> different key -> full shipment
    r, wire = w.send(_req("s", parent + [5], salt="other"))
    assert wire.prompt_ship[1] == -1
    # short prompts are not shipped at all
    _, wire = w.send(_req("short", parent[:100]))
    assert wire.prompt_ship is None


def test_failed_preprocessing_is_never_referenced():
    rng = random.Random(3)
    w = Wire()
    ids = [rng.randrange(1, 150000) for _ in range(10000)]
    w.send(_req("a", list(ids)))
    ids2 = ids + [1, 2, 3]
    r, _ = w.send(_req("b", list(ids2)), fail=True)  # engine stored nothing
    assert r is None
    ids3 = ids2 + [4, 5, 6]
    r, wire = w.send(_req("c", list(ids3)))
    assert _ids(r) == ids3
    # it must reference "a" (stored on both sides), never the failed "b"
    assert wire.prompt_ship[2] == len(ids)
    full = _full(_req("x", list(ids3)), w.hasher)
    assert list(r.block_hashes) == list(full.block_hashes)


def test_eviction_mirrors(monkeypatch):
    monkeypatch.setattr(PS, "MAX_STORED_TOKENS", 50000)
    rng = random.Random(4)
    w = Wire()
    trees = [[rng.randrange(1, 150000) for _ in range(9000)] for _ in range(8)]
    for t in range(3):
        for i, ids in enumerate(trees):
            r, _ = w.send(_req(f"{i}-{t}", list(ids)))
            assert _ids(r) == ids
            trees[i] = ids + [rng.randrange(1, 150000) for _ in range(50)]
    st = w.client.stores[b"e0"]
    assert st.tokens <= 50000 + 10000
    assert set(w.core.entries) == {(0, s) for s in st.entries}


@pytest.mark.parametrize("packed", [False, True])
def test_client_keeps_original_request_intact(packed):
    rng = random.Random(5)
    w = Wire()
    ids = [rng.randrange(1, 150000) for _ in range(10000)]
    w.send(_req("a", list(ids)))
    req = _req("b", ids + [7, 8])
    sent = _with_packed_prompt(req) if packed else req
    wire = w.client.prepare(sent, b"e0")
    assert req.prompt_ship is None and len(req.prompt_token_ids) == 10002
    assert [int(t) for t in wire.prompt_token_ids] == [7, 8]
