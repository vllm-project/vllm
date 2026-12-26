# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for demand-driven P/PD -> E remote encoder dispatch."""

from __future__ import annotations

import gc
import json
import threading
import time
import weakref
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests
import torch

import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as sched_mod
import vllm.distributed.ec_transfer.ec_connector.remote_encoder as remote_encoder_mod
from tests.v1.core.utils import create_requests, create_scheduler
from tests.v1.ec_connector.unit.test_scheduler_nixl_consumer import (
    _BS,
    _EC_CPU_BYTES,
    _HID,
    _N,
    _FakeSession,
    _FakeTransport,
    _feature,
    _params,
    _pixels,
    _Request,
)
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import LoRAConfig
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.distributed.ec_transfer.ec_connector.cpu.metrics import ECCPUMetricName
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.remote_encoder import (
    RemoteEncodeDispatcher,
)
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    mm_kwargs_from_features,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = pytest.mark.cpu_test


def _fake_region(_cfg: Any) -> Any:
    return SimpleNamespace(
        num_blocks=_N, block_size_bytes=_BS, cleanup=lambda keep_mapping=False: None
    )


def _req(
    features: list[MultiModalFeatureSpec],
    *,
    req_id: str = "r1",
    params: dict[str, Any] | None = None,
    token_ids: list[int] | None = None,
) -> Any:
    r: Any = _Request(features, params=params, req_id=req_id)
    if token_ids is None:
        end = max(
            (f.mm_position.offset + f.mm_position.length for f in features), default=0
        )
        token_ids = list(range(100, 100 + end))
    r.all_token_ids = token_ids
    return r


def _mock_post(monkeypatch, handler):
    calls: list[tuple[str, GenerateRequest]] = []
    lock = threading.Lock()

    def post(self, url, *, data, headers, timeout):
        body = json.loads(data)
        gen_req = GenerateRequest.model_validate(body)
        assert gen_req.features is not None
        mm_kwargs_from_features(gen_req.features)
        with lock:
            calls.append((url, gen_req))
        status, payload = handler(url, body)
        resp = requests.Response()
        resp.status_code = status
        resp._content = json.dumps(payload).encode()
        resp.url = url
        return resp

    monkeypatch.setattr(requests.Session, "post", post)
    return calls


def _wait_remote(disp: RemoteEncodeDispatcher) -> None:
    with disp._cond:
        assert disp._cond.wait_for(
            lambda: not disp._pending and disp._active_workers == 0, timeout=5.0
        ), "remote encode timed out"


def _make_consumer_sched(
    monkeypatch, session: _FakeSession, urls: list[str]
) -> ECCPUScheduler:
    def setup_nixl(sched, _cfg):
        sched._transport = _FakeTransport()
        sched._compat_hash = "c"
        sched._sessions[("h", 1)] = session

    monkeypatch.setattr(sched_mod, "create_ec_shared_region", _fake_region)
    monkeypatch.setattr(ECCPUScheduler, "_setup_nixl", setup_nixl)
    cfg = create_ec_vllm_config(ec_role="ec_consumer", encoder_output_widths={})
    cfg.ec_transfer_config.ec_connector_extra_config.update(
        {"ec_enable_p2p": True, "ec_encoder_urls": urls}
    )
    cfg.is_mm_encoder_only = False
    cfg.lora_config = None
    sched = ECCPUScheduler(cfg)
    sched._metadata_resolver._cache["image"] = {"image_grid_thw"}
    return sched


def test_config_and_connector_gates(monkeypatch):
    assert RemoteEncodeDispatcher.from_extra_config({}) is None
    disp = RemoteEncodeDispatcher.from_extra_config(
        {"ec_encoder_urls": [" http://e0:8001/ "], "ec_encoder_timeout_s": 12}
    )
    assert disp is not None
    try:
        assert disp._urls == ("http://e0:8001",) and disp._timeout_s == 12.0
    finally:
        disp.close()

    for bad in (
        {"ec_encoder_urls": ["ftp://e0:8001"]},
        {"ec_encoder_urls": ["http://e0:8001"], "ec_encoder_timeout_s": float("nan")},
        {"ec_encoder_urls": ["http://e0:8001"], "ec_encoder_max_workers": 0},
    ):
        with pytest.raises(ValueError):
            RemoteEncodeDispatcher.from_extra_config(bad)

    monkeypatch.setattr(sched_mod, "create_ec_shared_region", _fake_region)
    cfg = create_ec_vllm_config(ec_role="ec_consumer")
    cfg.ec_transfer_config.ec_connector_extra_config["ec_encoder_urls"] = [
        "http://e0:8001"
    ]
    with pytest.raises(ValueError, match="ec_enable_p2p"):
        ECCPUScheduler(cfg)

    cfg.ec_transfer_config.ec_connector = "ECTieringConnector"
    cfg.ec_transfer_config.ec_connector_extra_config["ec_enable_p2p"] = True
    with pytest.raises(ValueError, match="ECCPUConnector"):
        ECCPUScheduler(cfg)


def test_dispatcher_dedup_round_robin_wire_schema_and_close(monkeypatch):
    entered, gate = threading.Event(), threading.Event()
    barrier = threading.Barrier(4)

    def handle(url, body):
        mm_hash = body["features"]["mm_hashes"]["image"][0]
        if mm_hash == "hung":
            entered.set()
            gate.wait(timeout=5.0)
        elif mm_hash.startswith("par_"):
            barrier.wait(timeout=5.0)
        length = body["features"]["mm_placeholders"]["image"][0]["length"]
        return 200, {"ec_transfer_params": _params(mm_hash, length)}

    calls = _mock_post(monkeypatch, handle)
    disp = RemoteEncodeDispatcher(["http://e0:8001", "http://e1:8001"], max_workers=4)
    try:
        feat_a = MultiModalFeatureSpec(
            data=_pixels(),
            modality="image",
            identifier="h_a",
            mm_position=PlaceholderRange(
                offset=2, length=3, is_embed=torch.tensor([True, False, True])
            ),
        )
        feat_b = _feature("h_b", length=2, data=_pixels())
        r1 = _req([feat_a, feat_b], req_id="r1", token_ids=[1, 2, 97, 98, 99])
        r2 = _req([feat_a], req_id="r2", token_ids=[])
        assert not disp.dispatch(_req([feat_b], req_id="short", token_ids=[1]), feat_b)
        assert disp.dispatch(r1, feat_a)
        # Retries and followers skip token slicing when already in flight.
        r1.all_token_ids = None
        assert disp.dispatch(r1, feat_a)
        assert disp.dispatch(r2, feat_a)
        r1.all_token_ids = [1, 2, 97, 98, 99]
        assert disp.dispatch(r1, feat_b)
        _wait_remote(disp)

        results = {h: (w, ann) for h, w, ann in disp.poll()}
        assert {r.request_id for r in results["h_a"][0]} == {"r1", "r2"}
        assert results["h_a"][1] == _params("h_a", 3)["h_a"]
        assert {url for url, _ in calls} == {
            "http://e0:8001/inference/v1/generate",
            "http://e1:8001/inference/v1/generate",
        }
        req_a = next(
            r
            for _, r in calls
            if r.features and r.features.mm_hashes["image"] == ["h_a"]
        )
        assert req_a.token_ids == [97, 98, 99] and req_a.features is not None
        ph = req_a.features.mm_placeholders["image"][0]
        assert (ph.offset, ph.length, ph.is_embed) == (0, 3, [True, False, True])
        decoded = mm_kwargs_from_features(req_a.features)["image"][0]
        assert decoded is not None and torch.equal(
            decoded["pixel_values"].data, torch.ones(1, 3)
        )

        # 4-thread concurrent serialization + pure-daemon non-blocking close().
        for i in range(4):
            f = _feature(f"par_{i}", length=2, data=_pixels())
            assert disp.dispatch(_req([f], req_id=f"p{i}"), f)
        _wait_remote(disp)
        assert len(disp.poll()) == 4

        hung = _feature("hung", length=2, data=_pixels())
        assert disp.dispatch(_req([hung], req_id="r_hung"), hung)
        assert entered.wait(timeout=5.0)
        assert disp._workers and all(w.daemon for w in disp._workers)
        t0 = time.monotonic()
        disp.close()
        assert time.monotonic() - t0 < 1.0
        assert not disp.dispatch(_req([hung], req_id="after_close"), hung)
        gate.set()
        for w in disp._workers:
            w.join(timeout=5.0)
            assert not w.is_alive()
    finally:
        gate.set()
        disp.close()


def test_scheduler_skips_prefix_kv_and_cache_hits(monkeypatch):
    calls = _mock_post(
        monkeypatch,
        lambda url, body: (
            200,
            {
                "ec_transfer_params": _params(
                    body["features"]["mm_hashes"]["image"][0],
                    body["features"]["mm_placeholders"]["image"][0]["length"],
                )
            },
        ),
    )
    session = _FakeSession()
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", _fake_region)
    monkeypatch.setattr(
        ECCPUScheduler,
        "_setup_nixl",
        lambda c, _cfg: (
            setattr(c, "_transport", _FakeTransport()),
            c._sessions.__setitem__(("h", 1), session),
        ),
    )
    scheduler = create_scheduler(
        use_ec_connector=ECTransferConfig(
            ec_connector="ECCPUConnector",
            ec_role="ec_consumer",
            ec_connector_extra_config={
                "ec_enable_p2p": True,
                "ec_cpu_bytes": _EC_CPU_BYTES,
                "ec_encoder_urls": ["http://e0:8001"],
            },
        ),
        skip_tokenizer_init=True,
        max_model_len=64,
        enable_prefix_caching=True,
        block_size=16,
    )
    connector = scheduler.get_ec_connector()
    assert isinstance(connector, ECCPUConnector)
    assert isinstance(connector.connector_scheduler, ECCPUScheduler)
    ec_sched = connector.connector_scheduler
    manager = EncoderCacheManager(cache_size=32)
    scheduler.encoder_cache_manager = manager
    scheduler.max_num_encoder_input_tokens = 32
    connector.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)

    def add_req(req_id: str, hashes: list[str], offsets: list[int], n_tok: int) -> None:
        (req,) = create_requests(
            num_requests=1,
            num_tokens=n_tok,
            same_prompt=True,
            mm_hashes_list=[hashes],
            mm_positions=[[PlaceholderRange(offset=o, length=4) for o in offsets]],
            req_ids=[req_id],
        )
        for feat in req.mm_features:
            feat.data = _pixels()
        scheduler.add_request(req)

    try:
        # Turn 1: img_a dispatched to E -> NIXL READ -> scheduled.
        add_req("turn1", ["img_a"], [0], 16)
        assert not scheduler.schedule().num_scheduled_tokens
        _wait_remote(ec_sched._remote_encoder)
        assert not scheduler.schedule().num_scheduled_tokens
        session._results.completed.add("img_a")
        out1 = scheduler.schedule()
        assert out1.num_scheduled_tokens == {"turn1": 16}

        # Evict img_a from GPU + CPU caches so only Prefix KV covers it.
        meta = out1.ec_connector_metadata
        assert isinstance(meta, ECCPUConnectorMetadata)
        ec_sched.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECCPUWorkerMetadata(
                    completed_loads=[meta.loads["img_a"][0]]
                )
            )
        )
        scheduler.finish_requests("turn1", RequestStatus.FINISHED_STOPPED)
        scheduler.reset_encoder_cache()
        assert not ec_sched.has_cache_item("img_a")

        # Turn 2: img_a covered by Prefix KV -> only img_b dispatched to E.
        add_req("turn2", ["img_a", "img_b"], [0, 16], 32)
        assert not scheduler.schedule().num_scheduled_tokens
        _wait_remote(ec_sched._remote_encoder)
        assert [
            r.features.mm_hashes["image"][0] for _, r in calls if r.features is not None
        ] == ["img_a", "img_b"]
        assert not scheduler.schedule().num_scheduled_tokens
        session._results.completed.add("img_b")
        assert scheduler.schedule().num_scheduled_tokens == {"turn2": 16}

        # Turn 3: img_b cached in GPU/CPU encoder cache -> 0 E calls.
        add_req("turn3", ["img_b"], [0], 16)
        assert scheduler.schedule().num_scheduled_tokens == {"turn3": 16}
        assert len(calls) == 2
    finally:
        scheduler.shutdown()


def test_remote_errors_tombstone_abort_and_shutdown(monkeypatch):
    entered, gate = threading.Event(), threading.Event()

    def handle(url, body):
        mm_hash = body["features"]["mm_hashes"]["image"][0]
        if mm_hash == "h_err":
            return 500, {"error": "boom"}
        if mm_hash == "h_unavail":
            return 200, {"ec_transfer_params": {"h_unavail": {"unavailable": True}}}
        if mm_hash == "h_abort":
            entered.set()
            gate.wait(timeout=5.0)
        return 200, {"ec_transfer_params": _params(mm_hash, 2)}

    calls = _mock_post(monkeypatch, handle)
    session = _FakeSession()
    sched = _make_consumer_sched(monkeypatch, session, ["http://e0:8001"])
    try:
        r1 = _req(
            [_feature("h_err", 2, _pixels()), _feature("h_unavail", 2, _pixels())],
            req_id="r1",
        )
        assert not sched.ensure_cache_available(r1, 0)
        _wait_remote(sched._remote_encoder)
        sched.build_connector_meta(scheduler_output=None)
        assert sched.ensure_cache_available(r1, 0) and len(calls) == 2
        stats = sched.get_ec_connector_stats()
        assert (
            stats is not None and stats.reduce()[ECCPUMetricName.LOCAL_FALLBACKS] == 2
        )

        r2 = _req([_feature("h_tomb", 2, _pixels())], req_id="r2")
        assert not sched.ensure_cache_available(r2, 0)
        _wait_remote(sched._remote_encoder)
        sched.build_connector_meta(scheduler_output=None)
        assert not sched.ensure_cache_available(r2, 0) and session.started == ["h_tomb"]
        session._results.tombstoned.add("h_tomb")
        sched.build_connector_meta(scheduler_output=None)
        assert sched.ensure_cache_available(r2, 0) and len(calls) == 3

        r_abort = _req([_feature("h_abort", 2, _pixels())], req_id="r_abort")
        assert not sched.ensure_cache_available(r_abort, 0)
        assert entered.wait(timeout=5.0)
        sched.request_shutdown()
        sched.request_finished(r_abort)
        assert not sched.has_pending_push_work()
        t0 = time.monotonic()
        sched.shutdown()
        assert time.monotonic() - t0 < 1.0 and r_abort.ec_transfer_params is None
    finally:
        gate.set()
        sched.shutdown()


def test_inflight_followers_reset_and_skip_guards(monkeypatch):
    calls = _mock_post(
        monkeypatch,
        lambda url, body: (
            200,
            {
                "ec_transfer_params": _params(
                    body["features"]["mm_hashes"]["image"][0], 2
                )
            },
        ),
    )
    session = _FakeSession()
    sched = _make_consumer_sched(monkeypatch, session, ["http://e0:8001"])
    try:
        # Active follower joins READ without re-encoding.
        leader = _req([_feature("h_s", 2, _pixels())], req_id="leader")
        follower = _req([_feature("h_s", 2, _pixels())], req_id="follower")
        assert not sched.ensure_cache_available(leader, 0)
        _wait_remote(sched._remote_encoder)
        sched.build_connector_meta(scheduler_output=None)
        assert not sched.ensure_cache_available(leader, 0)
        assert not sched.ensure_cache_available(follower, 0)
        assert len(calls) == 1 and "follower" in sched._in_flight_readers["h_s"]

        # reset() strips dispatched announcements and holds post-reset arrivals.
        sched.reset()
        assert not leader.ec_transfer_params
        post = _req([_feature("h_s", 2, _pixels())], req_id="post")
        assert not sched.ensure_cache_available(post, 0) and len(calls) == 1
        session._results.completed.add("h_s")
        sched.build_connector_meta(scheduler_output=None)
        assert not sched.ensure_cache_available(post, 0)
        _wait_remote(sched._remote_encoder)
        assert len(calls) == 2

        # Abandoned leader READ: late arrival waits without joining dead readers.
        for r in (leader, follower, post):
            sched.request_finished(r)
        r_ab = _req([_feature("h_ab", 2, _pixels())], req_id="ab")
        assert not sched.ensure_cache_available(r_ab, 0)
        _wait_remote(sched._remote_encoder)
        sched.build_connector_meta(scheduler_output=None)
        assert not sched.ensure_cache_available(r_ab, 0)
        sched.request_finished(r_ab)
        late = _req([_feature("h_ab", 2, _pixels())], req_id="late")
        assert not sched.ensure_cache_available(late, 0)
        assert "h_ab" not in sched._in_flight_readers
        session._results.tombstoned.add("h_ab")
        sched.build_connector_meta(scheduler_output=None)
        assert not sched.ensure_cache_available(late, 0)
        _wait_remote(sched._remote_encoder)
        assert len(calls) == 4

        # Pre-announced, passthrough, prompt_embeds, SHM, and tower LoRA skip E.
        r_proxy = _req(
            [_feature("h_p", 2, _pixels())], params=_params("h_p", 2), req_id="p"
        )
        assert not sched.ensure_cache_available(r_proxy, 0) and "h_p" in session.started

        def mk(k: str, t: torch.Tensor) -> MultiModalKwargsItem:
            return MultiModalKwargsItem(
                {k: MultiModalFieldElem(t, MultiModalBatchedField())}
            )

        r_skip = _req(
            [
                _feature("h_emb", 2, mk("image_embeds", torch.zeros((2, _HID)))),
                MultiModalFeatureSpec(
                    data=_pixels(),
                    modality="prompt_embeds",
                    identifier="h_pe",
                    mm_position=PlaceholderRange(offset=4, length=2),
                ),
                _feature("h_shm", 2, mk("address", torch.tensor([1]))),
            ],
            req_id="skip",
        )
        assert sched.ensure_cache_available(r_skip, 0)
        sched._vllm_config.lora_config = LoRAConfig(
            max_loras=1, enable_tower_connector_lora=True
        )
        r_lora = _req([_feature("h_l", 2, _pixels())], req_id="lora")
        r_lora.lora_request = LoRARequest("a", 1, "/path/a")
        assert sched.ensure_cache_available(r_lora, 0) and len(calls) == 4
    finally:
        sched.shutdown()


def test_saturated_queue_deadline_and_queued_cancel(monkeypatch):
    from vllm.v1.serial_utils import MsgpackEncoder

    clock = [100.0]
    monkeypatch.setattr(
        remote_encoder_mod, "time", SimpleNamespace(monotonic=lambda: clock[0])
    )
    entered, gate = threading.Event(), threading.Event()
    encode_calls: list[Any] = []
    orig_encode = MsgpackEncoder.encode
    monkeypatch.setattr(
        MsgpackEncoder,
        "encode",
        lambda self, obj: (encode_calls.append(obj), orig_encode(self, obj))[1],
    )

    def handle(url, body):
        mm_hash = body["features"]["mm_hashes"]["image"][0]
        if mm_hash in ("h_slow", "h_hold"):
            entered.set()
            gate.wait(timeout=5.0)
        return 200, {"ec_transfer_params": _params(mm_hash, 2)}

    calls = _mock_post(monkeypatch, handle)

    # 1. Saturated worker: nonblocking admission and dispatch-time deadline fallback.
    session = _FakeSession()
    sched = _make_consumer_sched(monkeypatch, session, ["http://e0:8001"])
    sched._remote_encoder.close()
    sched._remote_encoder = RemoteEncodeDispatcher(
        ["http://e0:8001"], timeout_s=1.0, max_workers=1, max_queue_size=1
    )
    try:
        r_slow = _req([_feature("h_slow", 2, _pixels())], req_id="r_slow")
        r_q = _req([_feature("h_q", 2, _pixels())], req_id="r_q")
        r_sat = _req(
            [_feature("h_sat", 2, _pixels()), _feature("h_sat", 2, _pixels())],
            req_id="r_sat",
        )
        assert not sched.ensure_cache_available(r_slow, 0)
        assert entered.wait(timeout=5.0)
        assert not sched.ensure_cache_available(r_q, 0)
        with patch.object(
            sched._remote_encoder, "dispatch", wraps=sched._remote_encoder.dispatch
        ) as sat_dispatch:
            assert sched.ensure_cache_available(r_sat, 0)
        assert sat_dispatch.call_count == 1
        stats = sched.get_ec_connector_stats()
        assert (
            stats is not None and stats.reduce()[ECCPUMetricName.LOCAL_FALLBACKS] == 1
        )

        sched.build_connector_meta(scheduler_output=None)
        clock[0] += 1.1
        assert sched.ensure_cache_available(r_slow, 0)
        assert not sched._remote_encoder._pending
        assert sched.ensure_cache_available(r_q, 0)
        stats2 = sched.get_ec_connector_stats()
        assert (
            stats2 is not None and stats2.reduce()[ECCPUMetricName.LOCAL_FALLBACKS] == 2
        )
        gate.set()
        _wait_remote(sched._remote_encoder)
        assert len(calls) == 1 and len(encode_calls) == 1
    finally:
        gate.set()
        sched.shutdown()

    # 2. Queued cancel at max_queue_size=1 frees slot and inputs for a new waiter.
    entered.clear()
    gate.clear()
    disp = RemoteEncodeDispatcher(
        ["http://e0:8001"], timeout_s=5.0, max_workers=1, max_queue_size=1
    )
    try:
        r_hold = _req([_feature("h_hold", 2, _pixels())], req_id="r_hold")
        assert disp.dispatch(r_hold, r_hold.mm_features[0])
        assert entered.wait(timeout=5.0)

        for req_id, mm_hash in (("r_drop", "h_drop"), ("r_old", "h_re")):
            feat = _feature(mm_hash, 2, _pixels())
            ref = weakref.ref(feat.data)
            req = _req([feat], req_id=req_id)
            assert disp.dispatch(req, feat)
            disp.cancel_request(req_id)
            del req, feat
            gc.collect()
            assert ref() is None

        clock[0] += 2.0
        r_new = _req([_feature("h_re", 2, _pixels())], req_id="r_new")
        assert disp.dispatch(r_new, r_new.mm_features[0])
        # Expire r_hold before releasing worker to verify late completion falls back.
        clock[0] += 3.5
        gate.set()
        _wait_remote(disp)
        results = {h: (w, ann) for h, w, ann in disp.poll()}
        assert [
            r.features.mm_hashes["image"][0] for _, r in calls if r.features is not None
        ] == ["h_slow", "h_hold", "h_re"]
        assert len(encode_calls) == 3
        assert "h_drop" not in results
        assert results["h_hold"][1] is None
        assert [r.request_id for r in results["h_re"][0]] == ["r_new"]
        assert results["h_re"][1] == _params("h_re", 2)["h_re"]
    finally:
        gate.set()
        disp.close()
