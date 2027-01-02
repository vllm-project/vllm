# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and registration behaviour of the EPD proxy."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from fastapi import HTTPException
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.requests import ClientDisconnect

from examples.disaggregated.disaggregated_encoder import (
    disagg_epd_proxy as proxy_module,
)
from examples.disaggregated.disaggregated_encoder.disagg_epd_proxy import (
    EPDProxy,
    EPDProxyConfig,
    InstanceRecord,
    InstanceRegistry,
    InstanceRole,
    build_app,
    extract_mm_items,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import MultiModalFeatures

ENCODE = InstanceRole.ENCODE
PREFILL = InstanceRole.PREFILL
DECODE = InstanceRole.DECODE
PD = InstanceRole.PREFILL_DECODE

IMAGE_ITEM = {"type": "image_url", "image_url": {"url": "http://img/0.png"}}


@pytest.mark.parametrize("modality", ["image", "video"])
def test_generate_splice_preserves_source_order_and_duplicate_hash(modality):
    tokens = ([11, 12], [21, 22, 23], [11, 12])
    hashes = ("red", "blue", "red")
    paired = modality == "video"
    groups = ([1], [0], [2]) if paired else ([1], [0, 2])
    fragments = []
    for indices in groups:
        lengths = [len(tokens[i]) for i in indices]
        ids = [token for i in indices for token in tokens[i]]
        if paired:
            ids = [90, *ids, 91]  # Structural tokens are part of the replacement.
        spans = [
            {
                "offset": sum(lengths[:i]) + int(paired),
                "length": n,
                "is_embed": [True] * (n - 1) + [not paired],
            }
            for i, n in enumerate(lengths)
        ]
        placeholders = {modality: spans}
        feature_hashes = {modality: [hashes[i] for i in indices]}
        feature_metadata = {modality: [f"m{i}" for i in indices]}
        if paired:
            placeholders["audio"] = [
                {**span, "is_embed": [False] * (n - 1) + [True]}
                for span, n in zip(spans, lengths, strict=True)
            ]
            feature_hashes["audio"] = [f"a-{hashes[i]}" for i in indices]
            feature_metadata["audio"] = [f"a-m{i}" for i in indices]
            if indices == [1]:
                # Equal-offset features have the opposite local transfer order.
                placeholders = {"audio": placeholders["audio"], modality: spans}
        fragments.append(
            (
                indices,
                f"e{indices[0]}",
                {
                    "prompt_token_ids": ids,
                    "features": {
                        "mm_hashes": feature_hashes,
                        "mm_placeholders": placeholders,
                        "mm_metadata": feature_metadata,
                    },
                },
            )
        )

    result = proxy_module._splice_media_fragments(
        [1, 9, 2, 9, 3, 9, 4], [1, 3, 5], fragments
    )
    assert result is not None
    ids, features, transfers = result
    assert features["mm_hashes"][modality] == ["red", "blue", "red"]
    assert features["mm_metadata"][modality] == ["m0", "m1", "m2"]
    expected_offsets = [2, 7, 13] if paired else [1, 4, 8]
    expected_spans = [
        {"offset": offset, "length": n, "is_embed": [True] * (n - 1) + [not paired]}
        for offset, n in zip(expected_offsets, [2, 3, 2], strict=True)
    ]
    assert features["mm_placeholders"][modality] == expected_spans
    if paired:
        assert ids == [1, 90, 11, 12, 91, 2, 90, 21, 22, 23, 91, 3, 90, 11, 12, 91, 4]
        assert features["mm_hashes"]["audio"] == ["a-red", "a-blue", "a-red"]
        audio_offsets = [p["offset"] for p in features["mm_placeholders"]["audio"]]
        assert audio_offsets == expected_offsets
        assert transfers == ["e0:0", "e0:1", "e1:1", "e1:0", "e2:0", "e2:1"]
    else:
        assert ids == [1, 11, 12, 2, 21, 22, 23, 3, 11, 12, 4]
        assert transfers == ["e0:0", "e1:0", "e0:1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("modality", "fragment_status"),
    [
        ("image", status)
        for status in [
            200,
            501,
            503,
            500,
            "raw",
            "batch-gap",
            "partial-push",
            "duplicate-nixl",
            "missing-nixl",
            "no-fanout-marker",
        ]
    ]
    + [("audio", 200), ("video", 200)],
)
async def test_generate_proxy_hands_d_only_kv(monkeypatch, modality, fragment_status):
    monkeypatch.setattr(proxy_module, "NO_REWRITE", fragment_status == "raw")
    monkeypatch.setattr(proxy_module, "encoder_rr_idx", 0)
    if fragment_status == "batch-gap":
        keys = ["a", "b", "c"]
    elif fragment_status == "duplicate-nixl":
        keys = ["a", "a"]
    else:
        keys = ["a", "b"]
    mooncake = fragment_status in ("batch-gap", "partial-push")
    raw_prefill = fragment_status in ("raw", "missing-nixl")
    cancelled = Mock()
    monkeypatch.setattr(proxy_module, "_cancel_mooncake_pushes", cancelled)
    prompt_ids = [1, 9, 2, 9, 3, 9, 4] if len(keys) == 3 else [1, 9, 2, 9, 3]
    calls = []

    async def worker(request):
        stage = request.match_info["stage"]
        body = await request.json()
        calls.append((stage, body))
        if stage.startswith("e"):
            fragment = body.get("encode_media_fragment")
            if fragment and fragment_status == "partial-push" and stage == "e1":
                return web.Response(status=503)
            if fragment and fragment_status in (501, 503):
                return web.json_response(
                    {"error": {"type": "MediaFragmentUnsupported"}},
                    status=fragment_status,
                )
            token_ids = body["token_ids"]
            if fragment and fragment_status == "batch-gap" and len(token_ids) == 2:
                token_ids = [9, 99, 9]  # Token 99 cannot be assigned to one image.
            offsets = [i for i, token in enumerate(token_ids) if token == 9]
            hashes = [part["uuid"] for part in body["content_parts"]]
            reported = {"handle": request.headers["x-request-id"]}
            if fragment_status in ("duplicate-nixl", "missing-nixl"):
                reported = (
                    {"metadata": {}, "unavailable": True}
                    if stage == "e0"
                    else {"peer_host": "e1", "peer_port": 123, "size_bytes": 64}
                )
            return web.json_response(
                {
                    "media_fragment": fragment is not None,
                    "prompt_token_ids": token_ids,
                    "features": {
                        "mm_hashes": {modality: hashes},
                        "mm_placeholders": {
                            modality: [{"offset": i, "length": 1} for i in offsets],
                        },
                        "mm_metadata": {modality: ["metadata"] * len(offsets)},
                    },
                    "ec_transfer_params": dict.fromkeys(hashes, reported),
                }
            )
        if stage == "p":
            return web.json_response(
                {
                    "kv_transfer_params": {
                        "do_remote_prefill": True,
                        "handoff": sum(s == "p" for s, _ in calls),
                    }
                }
            )
        if fragment_status == 500:
            if sum(s == "d" for s, _ in calls) == 1:
                return web.Response(status=500)
            return web.Response(
                text="data: [DONE]\n\n", content_type="text/event-stream"
            )
        return web.json_response({"choices": [{"token_ids": [42]}]})

    upstream = web.Application()
    upstream.router.add_post("/{stage}/inference/v1/generate", worker)
    part_type = f"{modality}_url"
    markers = {} if fragment_status == "no-fanout-marker" else {modality: 9}
    app = build_app(EPDProxyConfig(probe_interval=0, media_fanout_token_ids=markers))
    async with (
        TestServer(upstream) as server,
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://proxy") as c,
    ):
        workers = (("e0", ENCODE), ("e1", ENCODE), ("p", PREFILL), ("d", DECODE))
        for stage, role in workers:
            addrs = ["tcp://consumer:1234"] if mooncake and role is PREFILL else []
            app.state.registry.register(
                InstanceRecord(role, str(server.make_url(f"/{stage}")), addrs)
            )
        response = await c.post(
            proxy_module.GENERATE_PATH,
            json={
                "token_ids": prompt_ids,
                "content_parts": [
                    {"type": part_type, "uuid": key, "url": f"http://media/{key}"}
                    for key in keys
                ],
                "sampling_params": {"max_tokens": 20},
                "mm_processor_kwargs": {"do_resize": True},
                "media_io_kwargs": {"image": {"example": True}},
                "stream": fragment_status == 500,
            },
        )

    stages = [stage for stage, _ in calls]
    if fragment_status == "no-fanout-marker":
        assert stages == ["e0", "p", "d"]
        first = calls[0][1]
        assert first["token_ids"] == prompt_ids
        assert "encode_media_fragment" not in first
    else:
        assert set(stages[:2]) == {"e0", "e1"}
        assert all(b["encode_media_fragment"] == modality for _, b in calls[:2])
        sizes = sorted(len(b["content_parts"]) for _, b in calls[:2])
        assert sizes == [1, len(keys) - 1]
    if mooncake:
        unused_ids = [
            f"{body['ec_transfer_params']['transfer_id_prefix']}:{i}"
            for stage, body in calls[:2]
            if not (fragment_status == "partial-push" and stage == "e1")
            for i in range(len(body["content_parts"]))
        ]
        cancelled.assert_called_once()
        address, transfer_ids = cancelled.call_args.args
        assert address == "tcp://consumer:1234"
        assert set(transfer_ids) == set(unused_ids)
    else:
        cancelled.assert_not_called()
    if fragment_status in (503, "partial-push"):
        assert response.status_code == 502
        assert len(stages) == 2
        return

    for stage, body in calls:
        if stage.startswith("e"):
            assert body["mm_processor_kwargs"] == {"do_resize": True}
            assert body["media_io_kwargs"] == {"image": {"example": True}}
        elif stage != "p" or not raw_prefill:
            assert "mm_processor_kwargs" not in body
            assert "media_io_kwargs" not in body

    if fragment_status == 500:
        assert response.text == "data: [DONE]\n\n"
        assert set(stages[4:6]) == {"e0", "e1"}
        assert stages[2:4] == stages[6:8] == ["p", "d"]
        assert calls[2][1]["ec_transfer_params"] != calls[6][1]["ec_transfer_params"]
        assert calls[3][1]["kv_transfer_params"]["handoff"] == 1
    else:
        assert response.json()["choices"] == [{"token_ids": [42]}]
        if fragment_status != "no-fanout-marker":
            assert len(stages) == (5 if fragment_status in (501, "batch-gap") else 4)
    assert stages[-2:] == ["p", "d"]
    prefill, decode = calls[-2][1], calls[-1][1]
    if raw_prefill:
        assert "features" not in prefill
        assert [p["uuid"] for p in prefill["content_parts"]] == keys
        assert "content_parts" not in decode
    else:
        assert prefill["features"] == decode["features"]
    if fragment_status == "duplicate-nixl":
        assert prefill["ec_transfer_params"]["a"]["peer_host"] == "e1"
    assert decode["features"]["mm_hashes"][modality] == keys
    assert decode["token_ids"] == prompt_ids
    assert "ec_transfer_params" in prefill and "ec_transfer_params" not in decode
    assert decode["kv_transfer_params"] == {
        "do_remote_prefill": True,
        "handoff": 2 if fragment_status == 500 else 1,
    }
    assert decode["sampling_params"]["max_tokens"] == 20


@asynccontextmanager
async def _profile_client(dynamic, worker):
    upstream = web.Application()
    upstream.router.add_post("/{stage}/{cmd}_profile", worker)
    app = build_app(EPDProxyConfig(probe_interval=0)) if dynamic else proxy_module.app
    async with (
        TestServer(upstream) as server,
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://proxy",
        ) as client,
    ):

        def url(stage):
            return str(server.make_url(f"/{stage}"))

        with pytest.MonkeyPatch.context() as patch:
            if dynamic:
                for stage, role in [("e0", ENCODE), ("e1", ENCODE), ("pd", PD)]:
                    app.state.registry.register(InstanceRecord(role, url(stage)))
            else:
                patch.setattr(app.state, "e_urls", [url("e0")], raising=False)
                patch.setattr(app.state, "p_urls", [], raising=False)
                patch.setattr(app.state, "d_urls", [url("pd")], raising=False)
            yield client, app, url


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("body", [None, {"profile_prefix": "run", "max_iterations": 3}])
async def test_profile_stops_the_workers_it_started(dynamic, body):
    calls = {"start": {}, "stop": {}}

    async def worker(request):
        stage = request.match_info["stage"]
        calls[request.match_info["cmd"]][stage] = await request.json()
        return web.Response()

    async with _profile_client(dynamic, worker) as (client, app, url):
        response = await client.post("/start_profile", json=body)
        assert response.status_code == 200
        assert response.json()["encode"] == {}
        assert len(calls["start"]) == 2 and "pd" in calls["start"]
        assert all(payload == (body or {}) for payload in calls["start"].values())
        if dynamic:
            assert app.state.registry.pick(ENCODE).url == url("e0")
            assert app.state.registry.pick(ENCODE).url == url("e1")
        else:
            app.state.e_urls = [url("e1")]
        assert (await client.post("/stop_profile")).status_code == 200
        assert calls["stop"].keys() == calls["start"].keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [False, True])
async def test_profile_skips_only_disabled_endpoints(dynamic):
    stopped = []
    disabled = True

    async def worker(request):
        stage = request.match_info["stage"]
        if request.match_info["cmd"] == "stop":
            stopped.append(stage)
        return web.Response(status=404 if disabled or stage != "pd" else 200)

    async with _profile_client(dynamic, worker) as (client, _, _):
        assert (await client.post("/start_profile", json={})).status_code == 503
        disabled = False
        result = await client.post("/start_profile", json={})
        assert result.status_code == 200
        assert result.json()["encode"] is None
        assert result.json()["prefill_decode" if dynamic else "decode"] == {}
        assert (await client.post("/stop_profile", json={})).status_code == 200
        assert stopped == ["pd"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unregister", [False, True])
async def test_profile_retries_only_failed_stops(unregister):
    stopped = []

    async def worker(request):
        stage = request.match_info["stage"]
        if request.match_info["cmd"] == "stop":
            stopped.append(stage)
            if stage == "pd" and stopped.count("pd") == 1:
                return web.Response(status=500)
        return web.json_response({"ok": True})

    async with _profile_client(True, worker) as (client, app, url):
        response = await client.post("/start_profile", json={})
        assert response.json()["encode"] == {"ok": True}
        if unregister:
            app.state.registry.unregister(url("pd"))
        assert (await client.post("/stop_profile", json={})).status_code == 502
        assert (await client.post("/start_profile")).status_code == 409
        assert (await client.post("/stop_profile", json={})).status_code == 200
        assert len(stopped) == 3 and stopped[-1] == "pd" and stopped.count("pd") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("remove_first", [False, True])
async def test_profile_recovers_after_unreachable_worker_is_unregistered(remove_first):
    async def worker(request):
        return web.Response()

    original = web.Application()
    original.router.add_post("/start_profile", worker)
    async with _profile_client(True, worker) as (client, app, url):
        registry = app.state.registry
        registry.unregister(url("pd"))
        async with TestServer(original) as server:
            old_url = str(server.make_url("")).rstrip("/")
            registry.register(InstanceRecord(PD, old_url))
            assert (await client.post("/start_profile")).status_code == 200

        if remove_first:
            registry.unregister(old_url)
        assert (await client.post("/stop_profile")).status_code == 502
        if not remove_first:
            assert (await client.post("/start_profile")).status_code == 409
            registry.unregister(old_url)
        registry.register(InstanceRecord(PD, url("pd")))
        response = await client.post("/start_profile")
        assert response.status_code == 200
        assert response.json()["prefill_decode"] == {}
        assert (await client.post("/stop_profile")).status_code == 200


@pytest.mark.asyncio
async def test_profile_partial_start_can_be_stopped():
    stopped = []

    async def worker(request):
        stage = request.match_info["stage"]
        if request.match_info["cmd"] == "stop":
            stopped.append(stage)
        return web.Response(status=200 if stage == "pd" else 500)

    async with _profile_client(True, worker) as (client, _, _):
        assert (await client.post("/start_profile", json={})).status_code == 502
        assert (await client.post("/start_profile", json={})).status_code == 409
        assert (await client.post("/stop_profile")).status_code == 200
        assert stopped == ["pd"]


@pytest.mark.asyncio
async def test_profile_stop_uses_the_original_urls_after_registration_changes():
    calls = {"start": [], "stop": []}

    async def worker(request):
        calls[request.match_info["cmd"]].append(request.match_info["stage"])
        return web.json_response({"ok": True})

    async with _profile_client(True, worker) as (client, app, url):
        assert (await client.post("/start_profile", json={})).status_code == 200
        encoder = next(stage for stage in calls["start"] if stage != "pd")
        app.state.registry.unregister(url(encoder))
        assert (await client.post("/start_profile")).status_code == 409
        assert (await client.post("/stop_profile", json={})).status_code == 200
        assert sorted(calls["stop"]) == sorted(calls["start"])


@pytest.fixture
def proxy():
    registry = InstanceRegistry(probe_interval=0)
    return EPDProxy(registry)


class TestRouting:
    def test_no_decode_instance_is_service_unavailable(self, proxy):
        """The proxy comes up before anything registers, so this is normal."""
        with pytest.raises(HTTPException) as excinfo:
            proxy.route(num_items=0)
        assert excinfo.value.status_code == 503

    def test_media_without_an_encoder_is_service_unavailable(self, proxy):
        proxy.registry.register(InstanceRecord(PD, "http://d0:8000"))
        assert proxy.route(num_items=0).decode.url == "http://d0:8000"
        with pytest.raises(HTTPException) as excinfo:
            proxy.route(num_items=1)
        assert excinfo.value.status_code == 503

    def test_prefill_is_optional(self, proxy):
        """An E+PD deployment registers no prefill instance at all."""
        proxy.registry.register(InstanceRecord(PD, "http://d0:8000"))
        assert proxy.route(num_items=0).prefill is None

    def test_encoder_roster_tracks_new_instances(self, proxy):
        proxy.registry.register(InstanceRecord(PD, "http://d0:8000"))
        for index in range(2):
            proxy.registry.register(InstanceRecord(ENCODE, f"http://e{index}:8000"))
        assert proxy.route(num_items=3).encoder_urls == [
            "http://e0:8000",
            "http://e1:8000",
        ]
        proxy.registry.unregister("http://e0:8000")
        assert proxy.route(num_items=3).encoder_urls == ["http://e1:8000"]

    @pytest.mark.parametrize("unregister", [False, True])
    def test_standalone_decode_always_requires_healthy_prefill(self, unregister):
        app = build_app()
        proxy = app.state.proxy
        proxy.registry.register(InstanceRecord(DECODE, "http://d0:8000"))
        with pytest.raises(HTTPException) as excinfo:
            proxy.route(num_items=0)
        assert excinfo.value.status_code == 503
        proxy.registry.register(InstanceRecord(PREFILL, "http://p0:8000"))
        route = proxy.route(num_items=0)
        assert route.decode.url == "http://d0:8000"
        assert route.consumer.url == "http://p0:8000"
        if unregister:
            proxy.registry.unregister("http://p0:8000")
        else:
            for _ in range(proxy.registry._fail_threshold):
                proxy.registry._on_probe_failure(route.prefill, 0)
        with pytest.raises(HTTPException) as excinfo:
            proxy.route(num_items=0)
        assert excinfo.value.status_code == 503


class TestConsumerAddress:
    """Which stage receives the embedding depends on the topology."""

    def test_shared_storage_connectors_name_no_target(self, proxy):
        """Rotate replicas without requiring a push endpoint."""
        proxy.registry.register(InstanceRecord(PD, "http://d0:8000", dp_size=2))
        route = proxy.route(num_items=0)
        assert route.consumer_zmq is None
        assert route.dp_rank == 0
        assert proxy.route(num_items=0).dp_rank == 1

    def test_decode_is_the_consumer_when_prefill_is_not_split_out(self, proxy):
        proxy.registry.register(
            InstanceRecord(PD, "http://d0:8000", ec_zmq_addrs=["tcp://d0:20001"])
        )
        assert proxy.route(num_items=0).consumer_zmq == "tcp://d0:20001"

    def test_prefill_is_the_consumer_when_it_is_split_out(self, proxy):
        """In E+P+D the prefill instance consumes the embedding, not decode.

        Reading the address out of whichever list it came from -- rather than
        from the record that reported one -- sends the push to the wrong
        instance in this topology.
        """
        proxy.registry.register(
            InstanceRecord(PREFILL, "http://p0:8000", ec_zmq_addrs=["tcp://p0:20001"])
        )
        proxy.registry.register(InstanceRecord(DECODE, "http://d0:8000"))
        assert proxy.route(num_items=0).consumer_zmq == "tcp://p0:20001"


class TestProxyApi:
    @pytest.fixture
    def client(self, monkeypatch):
        monkeypatch.setenv("ADMIN_API_KEY", "test-key")
        config = EPDProxyConfig(probe_interval=0)
        with TestClient(build_app(config)) as client:
            client.headers["X-API-Key"] = "test-key"
            yield client

    def test_proxy_serves_before_anything_registers(self, client):
        assert client.get("/health").status_code == 200
        assert client.get("/instances").json()["encode"]["live"] == []

    def test_requests_are_refused_until_a_decoder_registers(self, client):
        response = client.post(
            "/v1/chat/completions", json={"model": "m", "messages": []}
        )
        assert response.status_code == 503
        assert client.get("/v1/models").status_code == 503

    def test_http_registration_keeps_consumer_replica_and_address_together(
        self, client
    ):
        payload: dict[str, Any] = {
            "role": "prefill_decode",
            "url": "http://d0:8000/",
            "dp_size": 2,
            "ec_zmq_addrs": ["tcp://d0:20001", "tcp://d0:20003"],
        }
        assert client.post("/instances", json=payload).json() == {"registered": True}
        assert client.post("/instances", json=payload).json() == {"registered": False}
        proxy = client.app.state.proxy
        for rank in [0, 1, 0]:
            route = proxy.route(0)
            assert route.dp_rank == rank
            assert route.consumer_zmq == payload["ec_zmq_addrs"][rank]
        assert client.delete("/instances", params={"url": payload["url"]}).json() == {
            "removed": True
        }
        assert proxy.registry.pick(PD) is None

    def test_registration_rejects_invalid_topology(self, client):
        cases: list[tuple[dict[str, Any], int]] = [
            ({"dp_size": 0}, 422),
            ({"dp_size": 2, "ec_zmq_addrs": ["tcp://d0:20001"]}, 422),
            ({"role": "decode", "ec_zmq_addrs": ["tcp://d0:20001"]}, 400),
            ({"role": "encode", "ec_zmq_addrs": ["tcp://d0:20001"]}, 400),
        ]
        for fields, status in cases:
            response = client.post(
                "/instances",
                json={"url": "http://d0:8000", "role": "prefill_decode", **fields},
            )
            assert response.status_code == status

    def test_registration_requires_admin_key(self, client):
        client.headers.pop("X-API-Key")
        assert (
            client.post(
                "/instances", json={"role": "encode", "url": "http://e0:8000"}
            ).status_code
            == 403
        )
        assert (
            client.delete("/instances", params={"url": "http://e0:8000"}).status_code
            == 403
        )

    @pytest.mark.parametrize("split_role", ["prefill", "decode"])
    @pytest.mark.parametrize("combined_first", [False, True])
    def test_registration_rejects_mixed_topologies(
        self, client, split_role, combined_first
    ):
        roles = ["prefill_decode", split_role]
        if not combined_first:
            roles.reverse()
        first = {"role": roles[0], "url": "http://first:8000"}
        second = {"role": roles[1], "url": "http://second:8000"}
        assert client.post("/instances", json=first).status_code == 200
        assert client.post("/instances", json=second).status_code == 409
        # Health eviction must not silently permit a topology switch.
        registry = client.app.state.registry
        record = registry._live[first["url"]]
        for _ in range(registry._fail_threshold):
            registry._on_probe_failure(record, 0)
        assert client.post("/instances", json=second).status_code == 409
        assert client.delete("/instances", params={"url": first["url"]}).json() == {
            "removed": True
        }
        assert client.post("/instances", json=second).status_code == 200


def test_extract_mm_items_finds_media_across_messages():
    req = {
        "messages": [
            {"role": "user", "content": "plain text"},
            {"role": "user", "content": [IMAGE_ITEM, {"type": "text", "text": "hi"}]},
            {"role": "user", "content": [IMAGE_ITEM]},
        ]
    }
    assert extract_mm_items(req) == [IMAGE_ITEM, IMAGE_ITEM]


@pytest.mark.cpu_test
@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("role", "status", "body", "expected_detail"),
    [
        (PREFILL, 429, b"rate limited", "rate limited"),
        (PREFILL, 503, b"\xff", "<unable to read upstream error body>"),
        (PD, 503, b"unavailable", "unavailable"),
        (
            PD,
            503,
            b'{"error":{"type":"ec_unavailable"}}',
            '{"error":{"type":"ec_unavailable"}}',
        ),
        (PD, 429, b"\xff", "<unable to read upstream error body>"),
        (PD, 500, b"\xff", "<unable to read upstream error body>"),
    ],
)
async def test_chat_preserves_upstream_error(
    monkeypatch, stream, role, status, body, expected_detail
):
    calls = 0

    async def fail(request):
        nonlocal calls
        calls += 1
        return web.Response(status=status, body=body, content_type="text/plain")

    upstream_app = web.Application()
    upstream_app.router.add_post("/v1/chat/completions", fail)
    async with TestServer(upstream_app) as upstream, ClientSession() as session:
        url = str(upstream.make_url("/")).rstrip("/")
        app = build_app()
        registry = app.state.proxy.registry
        registry.register(InstanceRecord(role, url))
        if role == PREFILL:
            registry.register(InstanceRecord(DECODE, url + "/decode"))
        monkeypatch.setattr(proxy_module, "prefill_session", session)
        monkeypatch.setattr(proxy_module, "decode_session", session)
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://proxy",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [], "stream": stream},
            )

    assert response.status_code == status
    detail = response.json()["detail"]
    if role == PREFILL:
        detail = detail["message"]
    assert detail == expected_detail
    retryable = status == 500 or (status == 503 and b"ec_unavailable" in body)
    assert calls == (proxy_module.DECODE_RETRIES + 1 if retryable else 1)


@pytest.mark.cpu_test
@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["/v1/chat/completions", proxy_module.GENERATE_PATH])
async def test_stream_releases_decode_if_sending_headers_fails(monkeypatch, api):
    decode_closed = asyncio.Event()

    async def decode(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        try:
            await response.write(b"data: first\n\n")
            await asyncio.Future()
        finally:
            decode_closed.set()

    upstream_app = web.Application()
    upstream_app.router.add_post(api, decode)
    async with TestServer(upstream_app) as upstream, ClientSession() as session:
        app = build_app()
        url = str(upstream.make_url("/")).rstrip("/")
        app.state.proxy.registry.register(InstanceRecord(PD, url))
        monkeypatch.setattr(proxy_module, "decode_session", session)
        payload = (
            {"token_ids": [1], "sampling_params": {}}
            if api == proxy_module.GENERATE_PATH
            else {"messages": []}
        )
        messages = iter(
            [
                {
                    "type": "http.request",
                    "body": msgspec.json.encode({**payload, "stream": True}),
                }
            ]
        )

        async def receive():
            message = next(messages, None)
            if message is not None:
                return message
            await asyncio.Future()

        async def send(message):
            assert message["type"] == "http.response.start"
            assert message["status"] == 200
            raise OSError("client disconnected")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "method": "POST",
            "path": api,
            "query_string": b"",
            "headers": [],
        }
        with pytest.raises(ClientDisconnect):
            await asyncio.wait_for(app(scope, receive, send), timeout=5)
        await asyncio.wait_for(decode_closed.wait(), timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("api", ["/v1/chat/completions", proxy_module.GENERATE_PATH])
async def test_stream_disconnect_cancels_initial_encoder_request(
    monkeypatch, dynamic, api
):
    if dynamic:
        app = build_app()
        registry = app.state.proxy.registry
        registry.register(InstanceRecord(ENCODE, "http://encoder"))
        registry.register(InstanceRecord(PD, "http://decode"))
    else:
        app = proxy_module.app
        monkeypatch.setattr(app.state, "e_urls", ["http://encoder"], raising=False)
        monkeypatch.setattr(app.state, "p_urls", [], raising=False)
        monkeypatch.setattr(app.state, "d_urls", ["http://decode"], raising=False)
        monkeypatch.setattr(app.state, "d_ec_urls", [], raising=False)
        monkeypatch.setattr(app.state, "ec_consumer_dp_size", 1, raising=False)
        monkeypatch.setattr(app.state, "media_fanout_token_ids", {}, raising=False)
        monkeypatch.setattr(
            app.state, "enable_per_video_kwargs_slicing", False, raising=False
        )

    encoder_started = asyncio.Event()
    encoder_cancelled = asyncio.Event()

    async def encode(*args, **kwargs):
        encoder_started.set()
        try:
            await asyncio.Future()
        finally:
            encoder_cancelled.set()

    @asynccontextmanager
    async def slow_generate(*args, **kwargs):
        yield await encode(*args, **kwargs)

    pending = slow_generate if api == proxy_module.GENERATE_PATH else encode
    monkeypatch.setattr(proxy_module, "encode_session", Mock(post=pending))
    payload = (
        {
            "token_ids": [1],
            "content_parts": [{"type": "image_url", "url": "http://img/0.png"}],
            "sampling_params": {},
        }
        if api == proxy_module.GENERATE_PATH
        else {"messages": [{"role": "user", "content": [IMAGE_ITEM]}]}
    )
    body = msgspec.json.encode({**payload, "stream": True})
    received_body = False

    async def receive():
        nonlocal received_body
        if not received_body:
            received_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        await encoder_started.wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "method": "POST",
        "path": api,
        "query_string": b"",
        "headers": [],
    }
    sent = AsyncMock()
    await asyncio.wait_for(app(scope, receive, sent), timeout=1)
    assert encoder_cancelled.is_set()
    assert sent.await_args_list[0].args[0]["status"] == 499


@pytest.mark.parametrize("push", [False, True])
def test_encoder_handles_and_json_metadata_survive_rewrite(proxy, push, monkeypatch):
    """Keep main's hash-keyed handles and per-item push IDs after the proxy move."""
    proxy.registry.register(InstanceRecord(ENCODE, "http://encoder"))
    proxy.registry.register(
        InstanceRecord(
            PD,
            "http://decode",
            ec_zmq_addrs=["tcp://decode:14579"] if push else [],
        )
    )
    handle = {
        "metadata": {"image_grid_thw": [[1, 2, 3]]},
        "item_indices": [0, 1],
        "peer_port": 5601,
    }
    response = Mock(
        status=200,
        read=AsyncMock(
            return_value=msgspec.json.encode(
                {"ec_transfer_params": {"engine-hash": handle}}
            )
        ),
    )
    session = Mock(post=AsyncMock(return_value=response))
    monkeypatch.setattr(proxy_module, "encode_session", session)
    original = {"messages": [{"role": "user", "content": [IMAGE_ITEM, IMAGE_ITEM]}]}
    route = proxy.route(2)
    prepared, _, _ = asyncio.run(
        proxy_module.prepare_for_decode(
            original, "request", route.encoder_urls, None, route.consumer_zmq
        )
    )
    assert "ec_transfer_params" not in original
    assert prepared["ec_transfer_params"]["engine-hash"] == handle
    items = prepared["ec_transfer_params"]["ec_items"]
    assert [item["mm_hash"] for item in items] == ["engine-hash", "engine-hash"]
    assert items[0]["transfer_id"] != items[1]["transfer_id"]
    assert session.post.call_count == 1
    sent = msgspec.json.decode(session.post.call_args.kwargs["data"]).get(
        "ec_transfer_params"
    )
    if push:
        assert sent == {
            "consumer_zmq": "tcp://decode:14579",
            "ec_items": [{"transfer_id": item["transfer_id"]} for item in items],
        }
    else:
        assert sent is None
    for index in range(2):
        assert prepared["messages"][0]["content"][index]["image_embeds"] == {
            "image_grid_thw": [1, 2, 3]
        }


def test_demand_ec_layout_cache_keys_and_identities():
    assert isinstance(proxy_module.app.state.layout_cache, proxy_module._LayoutCache)
    inline = {"type": "image_url", "url": "data:image/png;base64,AAAA"}
    audio = {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}
    with_uuid = {"type": "image_url", "url": "http://img/0.png", "uuid": "u0"}
    plain_url = {"type": "image_url", "url": "http://img/0.png"}

    keys = proxy_module._layout_cache_keys(
        [inline, audio, with_uuid, plain_url],
        {"model": "m", "mm_processor_kwargs": {"max_pixels": 64}},
    )
    assert keys[0] is not None and keys[0][0].startswith("sha256:")
    assert keys[1] is not None and keys[1][0].startswith("sha256:")
    assert keys[2] is not None and keys[2][0] == "uuid:u0"
    assert keys[3] is None

    other_salt = proxy_module._layout_cache_keys(
        [with_uuid],
        {"model": "m", "cache_salt": "s2", "mm_processor_kwargs": {"max_pixels": 64}},
    )
    other_opts = proxy_module._layout_cache_keys(
        [with_uuid], {"model": "m", "mm_processor_kwargs": {"max_pixels": 128}}
    )
    assert keys[2] != other_salt[0] and keys[2] != other_opts[0]


def _expand_mock_prompt(
    token_ids: list[int], marker: int, widths: list[int], *, wrap: bool = False
) -> tuple[list[int], list[dict[str, int]]]:
    out: list[int] = []
    spans: list[dict[str, int]] = []
    widths_iter = iter(widths)
    for tok in token_ids:
        if tok == marker:
            w = next(widths_iter)
            if wrap:
                out.append(99)
            spans.append({"offset": len(out), "length": w})
            out.extend([marker] * w)
            if wrap:
                out.append(100)
        else:
            out.append(tok)
    return out, spans


def _make_demand_e_response(
    body: dict[str, Any],
    *,
    marker: int = 9,
    modality: str = "image",
    width: int = 2,
    wrap: bool = False,
    lora: bool = False,
    peer_host: str = "e0",
    hashes: list[str] | None = None,
) -> dict[str, Any]:
    parts = body["content_parts"]
    if hashes is None:
        hashes = [p.get("uuid") or f"url-{i}" for i, p in enumerate(parts)]
    prompt_ids, spans = _expand_mock_prompt(
        body["token_ids"], marker, [width] * len(parts), wrap=wrap
    )
    feats = MultiModalFeatures(
        mm_hashes={modality: hashes},
        mm_placeholders={modality: spans},
        mm_metadata={modality: ["meta"] * len(hashes)},
    ).model_dump()
    return {
        "media_fragment": bool(body.get("encode_media_fragment")),
        "prompt_token_ids": prompt_ids,
        "features": feats,
        "ec_transfer_params": {
            (f"lora:{h}" if lora else h): {
                "peer_host": peer_host,
                "peer_port": 1,
                "size_bytes": 64,
                "item_indices": [i],
            }
            for i, h in enumerate(hashes)
        },
    }


def _demand_miss_response(
    missing_hashes: list[str], *, stream: bool, leading_comment: bool = False
) -> web.Response:
    payload = {
        "error": {
            "type": "ec_unavailable",
            "code": 503,
            "message": "Encoder cache item unavailable",
            "missing_hashes": missing_hashes,
        }
    }
    if stream:
        pfx = ": keep-alive\n\n" if leading_comment else ""
        return web.Response(
            text=f"{pfx}data: {msgspec.json.encode(payload).decode()}\n\n",
            content_type="text/event-stream",
        )
    return web.json_response(payload, status=503)


def _demand_ok_response(stream: bool) -> web.Response:
    if stream:
        return web.Response(
            text='data: {"choices":[{"token_ids":[42]}]}\n\ndata: [DONE]\n\n',
            content_type="text/event-stream",
        )
    return web.json_response({"choices": [{"token_ids": [42]}]})


@asynccontextmanager
async def _demand_proxy_env(
    worker,
    *,
    mode: str = "pull",
    markers: dict[str, int] | None = None,
    layout_cache_size: int = 8,
):
    upstream = web.Application()
    upstream.router.add_post("/{stage}/inference/v1/generate", worker)
    app = build_app(
        EPDProxyConfig(
            probe_interval=0,
            media_fanout_token_ids=markers or {"image": 9},
            enable_demand_ec=True,
            layout_cache_size=layout_cache_size,
        )
    )
    async with (
        TestServer(upstream) as server,
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://proxy") as c,
    ):
        app.state.registry.register(InstanceRecord(ENCODE, str(server.make_url("/e0"))))
        if mode == "epd":
            app.state.registry.register(
                InstanceRecord(PREFILL, str(server.make_url("/p")))
            )
            app.state.registry.register(
                InstanceRecord(DECODE, str(server.make_url("/d")))
            )
        else:
            addrs = ["tcp://pd:1234"] if mode == "mooncake" else []
            app.state.registry.register(
                InstanceRecord(PD, str(server.make_url("/pd")), addrs)
            )
        yield app, c


@pytest.mark.asyncio
async def test_demand_ec_1e_cold_path_parity(monkeypatch):
    monkeypatch.setattr(proxy_module, "NO_REWRITE", False)
    calls: list[tuple[str, dict[str, Any]]] = []
    e_cfg: dict[str, Any] = {"wrap": False, "status": 200, "marker": 9, "mod": "image"}

    async def worker(request):
        stage = request.match_info["stage"]
        body = await request.json()
        calls.append((stage, body))
        if stage == "e0":
            if e_cfg["status"] != 200:
                return web.Response(status=e_cfg["status"], text="e-err")
            return web.json_response(
                _make_demand_e_response(
                    body,
                    marker=e_cfg["marker"],
                    modality=e_cfg["mod"],
                    wrap=e_cfg["wrap"],
                )
            )
        return _demand_ok_response(False)

    markers = {"image": 9, "audio": 10, "video": 11}
    async with _demand_proxy_env(worker, markers=markers) as (app, c):
        # 1. Cold 1E multi-image (data: URI + uuid) uses 1 full-prompt E call
        # (no encode_media_fragment) and warms layout_cache for subsequent hit.
        img_req = {
            "token_ids": [1, 9, 2, 9, 3],
            "content_parts": [
                {"type": "image_url", "url": "data:image/png;base64,AAAA"},
                {"type": "image_url", "uuid": "b", "url": "http://img/b"},
            ],
            "sampling_params": {"max_tokens": 4},
        }
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=img_req)
        ).status_code == 200
        e_calls = [b for s, b in calls if s == "e0"]
        assert len(e_calls) == 1 and "encode_media_fragment" not in e_calls[0]
        assert len(app.state.layout_cache) == 2

        calls.clear()
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=img_req)
        ).status_code == 200
        assert not [b for s, b in calls if s == "e0"]

        # 2. Cold 1E multi-audio (input_audio) uses 1 full-prompt E call (not N
        # separate fragment calls) and caches both clips.
        calls.clear()
        e_cfg.update(marker=10, mod="audio")
        audio_req = {
            "token_ids": [1, 10, 2, 10, 3],
            "content_parts": [
                {
                    "type": "input_audio",
                    "input_audio": {"data": "AA==", "format": "wav"},
                },
                {
                    "type": "input_audio",
                    "input_audio": {"data": "BB==", "format": "wav"},
                },
            ],
            "sampling_params": {"max_tokens": 4},
        }
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=audio_req)
        ).status_code == 200
        e_calls = [b for s, b in calls if s == "e0"]
        assert len(e_calls) == 1 and "encode_media_fragment" not in e_calls[0]
        calls.clear()
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=audio_req)
        ).status_code == 200
        assert not [b for s, b in calls if s == "e0"]

        # 3. Multi-item wrapper-token prompt and list-valued mm_processor_kwargs
        # stay on 1 full-prompt E call and skip layout caching without double-encode.
        e_cfg.update(marker=9, mod="image", wrap=True)
        app.state.layout_cache.clear()
        calls.clear()
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=img_req)
        ).status_code == 200
        assert len([b for s, b in calls if s == "e0"]) == 1
        assert len(app.state.layout_cache) == 0

        e_cfg["wrap"] = False
        calls.clear()
        list_kw_req = {**img_req, "mm_processor_kwargs": {"fps": [1, 2]}}
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=list_kw_req)
        ).status_code == 200
        assert len([b for s, b in calls if s == "e0"]) == 1
        assert len(app.state.layout_cache) == 0

        # 4. E 400 and 502 propagate on a single E call (no hidden retry).
        for status, expected in ((400, 400), (502, 502)):
            calls.clear()
            e_cfg["status"] = status
            resp = await c.post(proxy_module.GENERATE_PATH, json=img_req)
            assert resp.status_code == expected
            assert len([b for s, b in calls if s == "e0"]) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["pull", "mooncake", "epd"])
@pytest.mark.parametrize("stream", [False, True])
async def test_demand_ec_warm_hit_selective_retry_and_fallback(
    monkeypatch, mode, stream
):
    monkeypatch.setattr(proxy_module, "NO_REWRITE", False)
    monkeypatch.setattr(proxy_module, "encoder_rr_idx", 0)
    monkeypatch.setattr(proxy_module, "_cancel_mooncake_pushes", Mock())

    calls: list[tuple[str, dict[str, Any]]] = []
    req_ids: list[tuple[str, str]] = []
    scenario: dict[str, Any] = {"kind": "ok"}

    async def worker(request):
        stage = request.match_info["stage"]
        body = await request.json()
        calls.append((stage, body))
        req_ids.append((stage, request.headers.get("X-Request-Id", "")))
        if stage == "e0":
            return web.json_response(_make_demand_e_response(body))
        if stage == ("p" if mode == "epd" else "pd"):
            ec = body["ec_transfer_params"]
            present = {
                *(ec.keys() - {"ec_items"}),
                *(it["mm_hash"] for it in ec.get("ec_items") or () if "mm_hash" in it),
            }
            kind = scenario["kind"]
            if kind == "miss-b" and "b" not in present:
                return _demand_miss_response(
                    ["b"], stream=stream and mode != "epd", leading_comment=True
                )
            if kind == "dup-a" and "a" not in present:
                return _demand_miss_response(
                    ["a", "a"], stream=stream and mode != "epd"
                )
            if kind == "double-miss" and not (
                len(ec.get("ec_items") or ec) == 2 and "a" in present
            ):
                return _demand_miss_response(["b"], stream=stream and mode != "epd")
            if kind == "pre-500" and not ec:
                return web.Response(status=500)
            if kind == "empty-eof" and not ec and stream and mode != "epd":
                return web.Response(text="", content_type="text/event-stream")
            if kind == "read-err" and not ec and not stream and mode != "epd":
                resp = web.StreamResponse(status=200, headers={"Content-Length": "100"})
                await resp.prepare(request)
                await resp.write(b"{")
                request.transport.close()
                return resp
            if stage == "p":
                return web.json_response(
                    {"kv_transfer_params": {"do_remote_prefill": True}}
                )
        if stage == "d" and scenario["kind"] == "d-err":
            scenario["kind"] = "ok"
            err = '{"error":{"type":"InternalServerError","code":500,"message":"kv"}}'
            return web.Response(
                text=f"data: {err}\n\n", content_type="text/event-stream"
            )
        return _demand_ok_response(stream)

    req_body = {
        "token_ids": [1, 9, 2, 9, 3],
        "content_parts": [
            {"type": "image_url", "uuid": "a", "url": "http://img/a"},
            {"type": "image_url", "uuid": "b", "url": "http://img/b"},
        ],
        "sampling_params": {"max_tokens": 4},
        "stream": stream,
    }
    async with _demand_proxy_env(worker, mode=mode) as (app, c):

        async def post(kind: str, body: dict[str, Any] = req_body):
            calls.clear()
            req_ids.clear()
            scenario["kind"] = kind
            resp = await c.post(proxy_module.GENERATE_PATH, json=body)
            assert resp.status_code == 200
            assert (
                ('"token_ids":[42]' in resp.text)
                if stream
                else (resp.json()["choices"] == [{"token_ids": [42]}])
            )
            return [b for s, b in calls if s == "e0"]

        # Cold populates layouts; warm hit skips E with ec_transfer_params={}.
        assert len(await post("ok")) == 1 and len(app.state.layout_cache) == 2
        assert len(await post("ok")) == 0
        assert calls[0][1]["token_ids"] == [1, 9, 9, 2, 9, 9, 3]
        assert calls[0][1]["ec_transfer_params"] == {}

        # Selective partial miss encodes only "b" (and Mooncake tags mm_hash).
        e_calls = await post("miss-b")
        assert [[p["uuid"] for p in b["content_parts"]] for b in e_calls] == [["b"]]
        if mode == "mooncake":
            retry_pd = [b for s, b in calls if s == "pd"][-1]
            assert [
                it["mm_hash"] for it in retry_pd["ec_transfer_params"]["ec_items"]
            ] == ["b"]

        # Duplicate cached item encodes once even when reported twice in missing_hashes.
        dup_body = {**req_body, "content_parts": [req_body["content_parts"][0]] * 2}
        e_calls = await post("dup-a", dup_body)
        assert [[p["uuid"] for p in b["content_parts"]] for b in e_calls] == [["a"]]

        # Second miss falls back to full-prompt E-first (no encode_media_fragment),
        # using distinct X-Request-Id values across attempt 1, retry, and fallback.
        e_calls = await post("double-miss")
        assert [[p["uuid"] for p in b["content_parts"]] for b in e_calls] == [
            ["b"],
            ["a", "b"],
        ]
        assert "encode_media_fragment" not in e_calls[-1]
        consumer_ids = [
            rid for s, rid in req_ids if s == ("p" if mode == "epd" else "pd")
        ]
        assert len(consumer_ids) == 3 and len(set(consumer_ids)) == 3
        assert consumer_ids[1].endswith(":r1") and consumer_ids[2].endswith(":fb0")

        # Pre-token 500, truncated non-stream read, empty SSE EOF, and E+P+D
        # D-side SSE error all degrade cleanly to full E-first.
        assert len(await post("pre-500")) == 1
        if not stream and mode != "epd":
            assert len(await post("read-err")) == 1
        if stream:
            assert len(await post("d-err" if mode == "epd" else "empty-eof")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["pull", "mooncake", "epd"])
@pytest.mark.parametrize("stream", [False, True])
async def test_demand_ec_mixed_cold_warm_cold_miss_and_lora(monkeypatch, mode, stream):
    monkeypatch.setattr(proxy_module, "NO_REWRITE", False)
    monkeypatch.setattr(proxy_module, "encoder_rr_idx", 0)
    cancelled = Mock()
    monkeypatch.setattr(proxy_module, "_cancel_mooncake_pushes", cancelled)

    calls: list[tuple[str, dict[str, Any]]] = []
    cfg: dict[str, Any] = {"miss": None, "lora": False, "e_fail": False, "e_seq": 0}

    async def worker(request):
        stage = request.match_info["stage"]
        body = await request.json()
        calls.append((stage, body))
        if stage == "e0":
            if cfg["e_fail"]:
                cfg["e_fail"] = False
                return web.Response(status=502)
            host = f"e{cfg['e_seq']}"
            cfg["e_seq"] += 1
            return web.json_response(
                _make_demand_e_response(body, lora=cfg["lora"], peer_host=host)
            )
        if stage == ("p" if mode == "epd" else "pd"):
            ec = body["ec_transfer_params"]
            present = {
                *(ec.keys() - {"ec_items"}),
                *(it["mm_hash"] for it in ec.get("ec_items") or () if "mm_hash" in it),
            }
            if cfg["miss"] and not (set(cfg["miss"]) <= present):
                return _demand_miss_response(
                    cfg["miss"], stream=stream and mode != "epd"
                )
            if cfg["miss"] == ["c"] and stage in ("p", "pd"):
                cfg["miss"] = None
                return _demand_miss_response(["c"], stream=stream and mode != "epd")
            if stage == "p":
                return web.json_response(
                    {"kv_transfer_params": {"do_remote_prefill": True}}
                )
        return _demand_ok_response(stream)

    warm_b = {
        "token_ids": [1, 9, 2],
        "content_parts": [{"type": "image_url", "uuid": "b", "url": "http://img/b"}],
        "sampling_params": {"max_tokens": 4},
        "stream": stream,
    }
    mixed_cb = {
        "token_ids": [1, 9, 2, 9, 3],
        "content_parts": [
            {"type": "image_url", "uuid": "c", "url": "http://img/c"},
            {"type": "image_url", "uuid": "b", "url": "http://img/b"},
        ],
        "sampling_params": {"max_tokens": 4},
        "stream": stream,
    }
    async with _demand_proxy_env(worker, mode=mode) as (app, c):
        # Warm only "b".
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=warm_b)
        ).status_code == 200

        # 1. Mixed [c (cold), b (warm)]: encodes only "c", and if "c" itself is
        # reported missing on attempt 1, selectively re-encodes only "c" and
        # replaces the stale producer handle on pull routes.
        calls.clear()
        cfg.update(miss=["c"], lora=False, e_fail=False, e_seq=0)
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=mixed_cb)
        ).status_code == 200
        e_calls = [b for s, b in calls if s == "e0"]
        assert [[p["uuid"] for p in b["content_parts"]] for b in e_calls] == [
            ["c"],
            ["c"],
        ]
        if mode != "mooncake":
            consumer_calls = [
                b for s, b in calls if s == ("p" if mode == "epd" else "pd")
            ]
            assert consumer_calls[0]["ec_transfer_params"]["c"]["peer_host"] == "e0"
            assert consumer_calls[1]["ec_transfer_params"]["c"]["peer_host"] == "e1"

        # 2. Mixed [plain URL (cold), b (warm)] where E 502 on fragment falls back
        # cleanly to full E-first.
        plain_mixed = {
            **mixed_cb,
            "content_parts": [
                {"type": "image_url", "url": "http://img/plain"},
                {"type": "image_url", "uuid": "b", "url": "http://img/b"},
            ],
        }
        calls.clear()
        cfg.update(miss=None, e_fail=True)
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=plain_mixed)
        ).status_code == 200
        assert len([b for s, b in calls if s == "e0"]) == 2

        # 3. Adapter-qualified EC identifiers (tower/connector LoRA) match both
        # missing_hashes and Mooncake hash-addressed ec_items.
        lora_req = {**mixed_cb, "model": "lora-adapter"}
        calls.clear()
        cfg.update(miss=None, lora=True, e_fail=False)
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=lora_req)
        ).status_code == 200
        calls.clear()
        cfg["miss"] = ["lora:b"]
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=lora_req)
        ).status_code == 200
        e_calls = [b for s, b in calls if s == "e0"]
        assert [[p["uuid"] for p in b["content_parts"]] for b in e_calls] == [["b"]]
        if mode == "mooncake":
            retry_pd = [b for s, b in calls if s == "pd"][-1]
            assert [
                it["mm_hash"] for it in retry_pd["ec_transfer_params"]["ec_items"]
            ] == ["lora:b"]


@pytest.mark.asyncio
async def test_demand_ec_layout_drift_invalidates_and_disconnect_cancels(monkeypatch):
    monkeypatch.setattr(proxy_module, "NO_REWRITE", False)
    monkeypatch.setattr(proxy_module, "encoder_rr_idx", 0)
    cancelled = Mock()
    monkeypatch.setattr(proxy_module, "_cancel_mooncake_pushes", cancelled)

    calls: list[tuple[str, dict[str, Any]]] = []
    state: dict[str, Any] = {"width": 2, "miss": False, "hang_sse": False}
    sse_started = asyncio.Event()
    sse_release = asyncio.Event()

    async def worker(request):
        stage = request.match_info["stage"]
        body = await request.json()
        calls.append((stage, body))
        if stage == "e0":
            return web.json_response(
                _make_demand_e_response(body, width=state["width"])
            )
        if state["hang_sse"]:
            resp = web.StreamResponse(
                status=200, headers={"Content-Type": "text/event-stream"}
            )
            await resp.prepare(request)
            await resp.write(b": keep-alive\n\n")
            sse_started.set()
            await sse_release.wait()
            return resp
        if state["miss"] and not body["ec_transfer_params"]:
            return _demand_miss_response(["b"], stream=False)
        return _demand_ok_response(False)

    req_body = {
        "token_ids": [1, 9, 2, 9, 3],
        "content_parts": [
            {"type": "image_url", "uuid": "a", "url": "http://img/a"},
            {"type": "image_url", "uuid": "b", "url": "http://img/b"},
        ],
        "sampling_params": {"max_tokens": 4},
        "stream": False,
    }
    async with _demand_proxy_env(worker, mode="mooncake") as (app, c):
        # 1. Same-hash layout drift invalidates cache, cancels Mooncake push,
        # skips sending drifted retry to PD, and re-caches updated layout.
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=req_body)
        ).status_code == 200
        calls.clear()
        cancelled.reset_mock()
        state.update(width=3, miss=True)
        assert (
            await c.post(proxy_module.GENERATE_PATH, json=req_body)
        ).status_code == 200
        e_calls = [b for s, b in calls if s == "e0"]
        assert len(e_calls) == 2
        assert sum(s == "pd" for s, _ in calls) == 2
        assert all(
            len(e["prompt_token_ids"]) == 3 for e in app.state.layout_cache.values()
        )
        pfx = e_calls[0]["ec_transfer_params"]["transfer_id_prefix"]
        cancelled.assert_called_once_with("tcp://pd:1234", [f"{pfx}:0"])

        # 2. Client disconnect during _peek_sse_first_event closes upstream PD
        # response and cancels pending Mooncake pushes for the mixed cold item.
        calls.clear()
        cancelled.reset_mock()
        state.update(width=3, miss=False, hang_sse=True)
        disconnect = asyncio.Event()

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        fake_req = SimpleNamespace(receive=receive)
        route = proxy_module._Route(
            app.state.registry.urls(ENCODE),
            None,
            InstanceRecord(PD, app.state.registry.urls(PD)[0]),
            None,
            "tcp://pd:1234",
        )
        mixed_stream = {
            **req_body,
            "stream": True,
            "content_parts": [
                {"type": "image_url", "uuid": "new-cold", "url": "http://img/c"},
                {"type": "image_url", "uuid": "b", "url": "http://img/b"},
            ],
        }
        task = asyncio.create_task(
            proxy_module._forward_generate(
                fake_req,
                mixed_stream,
                route,
                {"image": 9},
                "req-disc",
                layout_cache=app.state.layout_cache,
            )
        )
        await asyncio.wait_for(sse_started.wait(), timeout=2)
        disconnect.set()
        try:
            resp = await asyncio.wait_for(task, timeout=2)
        finally:
            sse_release.set()
        assert resp.status_code == 499
        e_calls = [b for s, b in calls if s == "e0"]
        assert len(e_calls) == 1
        pfx = e_calls[0]["ec_transfer_params"]["transfer_id_prefix"]
        cancelled.assert_called_once_with("tcp://pd:1234", [f"{pfx}:0"])


@pytest.mark.asyncio
async def test_encode_fragment_groups_cancels_mooncake_pushes_on_disconnect(
    monkeypatch,
):
    cancelled = Mock()
    monkeypatch.setattr(proxy_module, "_cancel_mooncake_pushes", cancelled)
    started = asyncio.Event()
    inflight_prefix: list[str] = []

    async def fake_group(
        body, url, indices, route, req_id, *, transfer_prefix=None, **kwargs
    ):
        if url == "http://e0":
            return (
                indices,
                transfer_prefix,
                {
                    "features": {
                        "mm_placeholders": {"image": [{"offset": 0, "length": 1}]}
                    }
                },
            )
        assert transfer_prefix is not None
        inflight_prefix.append(transfer_prefix)
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(proxy_module, "_encode_generate_group", fake_group)
    route = proxy_module._Route(
        ["http://e0", "http://e1"],
        None,
        InstanceRecord(PD, "http://pd"),
        None,
        "tcp://pd:1234",
    )
    body = {
        "token_ids": [9, 9],
        "content_parts": [
            {"type": "image_url", "url": "http://img/0"},
            {"type": "image_url", "url": "http://img/1"},
        ],
    }
    task = asyncio.create_task(
        proxy_module._encode_fragment_groups(
            body, [("http://e0", [0]), ("http://e1", [1])], route, 9, "image", "req-c"
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancelled.assert_called_once()
    assert cancelled.call_args.args[0] == "tcp://pd:1234"
    cancelled_ids = cancelled.call_args.args[1]
    assert len(cancelled_ids) == 2 and f"{inflight_prefix[0]}:0" in cancelled_ids

    # Video fragment without request-level audio flag and full-prompt fallback
    # both pre-register up to 2 transfer IDs per video before E responds.
    e1_route = proxy_module._Route(
        ["http://e1"], None, InstanceRecord(PD, "http://pd"), None, "tcp://pd:1234"
    )
    for call_coro in (
        lambda: proxy_module._encode_fragment_groups(
            {
                "token_ids": [9],
                "content_parts": [{"type": "video_url", "url": "http://v/0"}],
            },
            [("http://e1", [0])],
            e1_route,
            9,
            "video",
            "req-v",
        ),
        lambda: proxy_module._encode_generate(
            {
                "token_ids": [1, 9],
                "content_parts": [{"type": "video_url", "url": "http://v/0"}],
            },
            e1_route,
            {},
            "req-full",
        ),
    ):
        cancelled.reset_mock()
        inflight_prefix.clear()
        started.clear()
        t = asyncio.create_task(call_coro())
        await asyncio.wait_for(started.wait(), timeout=2)
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
        cancelled.assert_called_once_with(
            "tcp://pd:1234", [f"{inflight_prefix[0]}:0", f"{inflight_prefix[0]}:1"]
        )


@pytest.mark.asyncio
async def test_peek_sse_first_event_rejects_oversized_single_chunk():
    async def iter_any():
        yield b'data: {"text":"' + b"x" * proxy_module._MAX_SSE_PEEK_BYTES + b'"}\n\n'

    _, err_payload, valid = await proxy_module._peek_sse_first_event(
        Mock(iter_any=iter_any)
    )
    assert err_payload is None and not valid
