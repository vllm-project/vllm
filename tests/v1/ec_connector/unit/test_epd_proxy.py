# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and registration behaviour of the EPD proxy."""

import asyncio
from contextlib import asynccontextmanager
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

    @pytest.mark.parametrize("nested", [False, True])
    def test_partial_prefill_reserves_peer_routes(self, client, nested):
        params = {"ec_transfer_params": {"partial_prefill": True, "image_peers": []}}
        body = {"vllm_xargs": params} if nested else params
        response = client.post("/v1/chat/completions", json={"messages": [], **body})
        assert response.status_code == 400

    @pytest.mark.parametrize("nested", [False, True])
    def test_generate_reserves_partial_prefill_routes(self, client, nested):
        params = {"ec_transfer_params": {"partial_prefill": True, "image_peers": []}}
        body = {"sampling_params": {"extra_args": params}} if nested else params
        response = client.post(
            proxy_module.GENERATE_PATH, json={"token_ids": [1], **body}
        )
        assert response.status_code == 400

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
    assert calls == (proxy_module.DECODE_RETRIES + 1 if status == 500 else 1)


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


@pytest.mark.cpu_test
@pytest.mark.asyncio
@pytest.mark.parametrize("mooncake", [False, True])
async def test_partial_prefill_dispatches_before_encoder_returns(monkeypatch, mooncake):
    """The encoder can only return after P starts. No timing assumptions."""
    arrived = asyncio.Event()
    received = {}
    calls = []

    async def serve(request):
        body = await request.json()
        stage = request.match_info["stage"]
        calls.append(stage)
        received[stage] = body
        if stage == "p":
            arrived.set()
            return web.json_response({"kv_transfer_params": {"id": "kv"}})
        await arrived.wait()
        return web.json_response(
            {
                "ec_transfer_params": {
                    "processed": {
                        "modality": "image",
                        "metadata": {"image_grid_thw": [1, 2, 2]},
                    }
                }
            }
        )

    app = web.Application()
    app.router.add_post("/{stage}/v1/chat/completions", serve)
    async with TestServer(app) as server, ClientSession() as session:
        encoder = str(server.make_url("/e"))
        prefill = str(server.make_url("/p"))
        peer = {"host": "h", "port": 1234, "width": 32}
        monkeypatch.setattr(proxy_module, "encode_session", session)
        monkeypatch.setattr(proxy_module, "prefill_session", session)
        monkeypatch.setattr(proxy_module, "PARTIAL_PREFILL", True, raising=False)
        monkeypatch.setattr(proxy_module, "IMAGE_PEERS", {encoder: peer}, raising=False)
        req = {
            "model": "m",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this"},
                        IMAGE_ITEM,
                    ],
                }
            ],
        }
        try:
            prepared, _, _ = await asyncio.wait_for(
                proxy_module.prepare_for_decode(
                    req, "r", [encoder], prefill, "consumer" if mooncake else None
                ),
                timeout=5,
            )
        finally:
            arrived.set()
    assert sorted(calls) == ["e", "p"]
    assert prepared["kv_transfer_params"] == {"id": "kv"}
    assert "ec_transfer_params" not in req
    assert "uuid" not in IMAGE_ITEM
    assert extract_mm_items(received["e"]) == extract_mm_items(received["p"])
    params = received["p"]["ec_transfer_params"]
    assert params["partial_prefill"]
    if mooncake:
        assert params["ec_items"] == received["e"]["ec_transfer_params"]["ec_items"]
    else:
        assert params["image_peers"] == [peer]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["nixl", "mooncake", "legacy", "failed"])
async def test_generate_partial_prefill_metadata_handoff(monkeypatch, backend):
    """Hold E open until P has received both expanded image spans."""
    received = {}
    prefill = asyncio.Event()
    completed = set()

    async def worker(request):
        name = request.match_info["stage"]
        body = await request.json()
        received[name] = body
        if name.startswith("e"):
            assert request.headers["X-vLLM-EC-Handoff"] == "early"
            key = body["content_parts"][0]["uuid"]
            data = {
                "media_fragment": True,
                "prompt_token_ids": [9, 9],
                "features": {
                    "mm_placeholders": {"image": [{"offset": 0, "length": 2}]},
                    "mm_hashes": {"image": [key]},
                    "mm_metadata": {"image": ["grid"]},
                },
            }
            if backend == "legacy":
                data["ec_transfer_params"] = {key: {"peer_host": name}}
                completed.add(name)
                return web.json_response(data)
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await resp.write(b"data: " + msgspec.json.encode(data) + b"\n\n")
            await prefill.wait()
            completed.add(name)
            failed = backend == "failed" and name == "e0"
            await resp.write(b"data: [ERROR]\n\n" if failed else b"data: [DONE]\n\n")
            return resp
        if name == "p":
            prefill.set()
            return web.json_response(
                {"kv_transfer_params": {"do_remote_prefill": True}}
            )
        assert completed == {"e0", "e1"}
        return web.json_response({"choices": [{"token_ids": [42]}]})

    monkeypatch.setattr(proxy_module, "PARTIAL_PREFILL", True)
    monkeypatch.setattr(proxy_module, "encoder_rr_idx", 0)
    upstream = web.Application()
    upstream.router.add_post("/{stage}/inference/v1/generate", worker)
    app = build_app(
        EPDProxyConfig(probe_interval=0, media_fanout_token_ids={"image": 9})
    )
    async with (
        TestServer(upstream) as server,
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://proxy") as c,
    ):
        peers = {}
        for name, role in (
            ("e0", ENCODE),
            ("e1", ENCODE),
            ("p", PREFILL),
            ("d", DECODE),
        ):
            url = str(server.make_url(f"/{name}"))
            addrs = (
                ["tcp://consumer:1234"]
                if backend == "mooncake" and role is PREFILL
                else []
            )
            app.state.registry.register(InstanceRecord(role, url, addrs))
            if role is ENCODE:
                peers[url] = {"host": name, "port": 5559, "width": 32}
        monkeypatch.setattr(proxy_module, "IMAGE_PEERS", peers)
        try:
            result = await asyncio.wait_for(
                c.post(
                    proxy_module.GENERATE_PATH,
                    json={
                        "token_ids": [1, 9, 2, 9, 3],
                        "content_parts": [
                            {"type": "image_url", "url": "http://image", "uuid": k}
                            for k in ("a", "b")
                        ],
                    },
                ),
                timeout=5,
            )
        finally:
            prefill.set()
    p = received["p"]
    assert "content_parts" not in p
    assert p["token_ids"] == [1, 9, 9, 2, 9, 9, 3]
    assert p["features"]["mm_hashes"]["image"] == ["a", "b"]
    params = p["ec_transfer_params"]
    assert bool(params.get("partial_prefill")) == (backend != "legacy")
    if backend == "mooncake":
        assert [x["transfer_id"] for x in params["ec_items"]] == [
            received[e]["ec_transfer_params"]["transfer_id_prefix"] + ":0"
            for e in ("e0", "e1")
        ]
    elif backend == "nixl":
        assert params["image_peers"] == list(peers.values())
    if backend == "failed":
        assert result.status_code == 502
        assert "d" not in received
    else:
        assert result.status_code == 200
        assert "ec_transfer_params" not in received["d"]
        assert received["d"]["features"] == p["features"]
