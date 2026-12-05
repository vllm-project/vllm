# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and registration behaviour of the EPD proxy."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock

import msgspec
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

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


@pytest.mark.asyncio
async def test_missing_prompt_layout_uses_metadata_rewrite(monkeypatch):
    monkeypatch.setattr(proxy_module, "GENERATE_HANDOFF", True)

    async def encode(url, *, data, headers):
        body = msgspec.json.decode(data)
        count = len(body["messages"][0]["content"])
        response = {
            "ec_transfer_params": {
                "same-hash": {
                    "modality": "image",
                    "item_indices": list(range(count)),
                    "metadata": {"image_grid_thw": [[1, 2, 2]]},
                }
            },
        }
        response["epd_media_fragments"] = [
            {"media_index": i} for i in body["epd_encode_image_fragments"]
        ]
        return Mock(
            status=200, read=AsyncMock(return_value=msgspec.json.encode(response))
        )

    monkeypatch.setattr(proxy_module, "encode_session", Mock(post=encode))
    original: dict[str, Any] = {
        "model": "test",
        "messages": [{"role": "user", "content": [IMAGE_ITEM] * 3}],
    }
    body, _, _ = await proxy_module.prepare_for_decode(
        original, "request", ["http://e0", "http://e1"], "", "tcp://pd:14579"
    )
    assert "epd_media_fragments" not in body and "token_ids" not in body
    assert all(p["type"] == "image_embeds" for p in body["messages"][0]["content"])
    transfers = body["ec_transfer_params"]["ec_items"]
    assert [item["mm_hash"] for item in transfers] == ["same-hash"] * 3
    assert len({item["transfer_id"] for item in transfers}) == 3
    assert original["messages"][0]["content"] == [IMAGE_ITEM] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("generate_handoff", [False, True])
async def test_handoff_keeps_duplicate_images_in_chat_and_generate(
    monkeypatch,
    generate_handoff,
):
    monkeypatch.setattr(proxy_module, "GENERATE_HANDOFF", generate_handoff)
    calls = []

    async def encode(url, *, data, headers):
        body = msgspec.json.decode(data)
        calls.append((url, body))
        indices = body["epd_encode_image_fragments"]
        response = {
            "ec_transfer_params": {
                "same": {"modality": "image", "item_indices": list(range(len(indices)))}
            },
            "epd_media_fragments": [
                {
                    "media_index": i,
                    "anchor_token_ids": [2],
                    "token_ids": [7 + i, 9],
                    "features": {
                        "mm_hashes": {"image": ["same"]},
                        "mm_placeholders": {
                            "image": [
                                {"offset": 0, "length": 2, "is_embed": [True, False]}
                            ]
                        },
                        "mm_metadata": {"image": ["metadata"]},
                    },
                }
                for i in reversed(indices)
            ],
        }
        if "epd_layout_messages" in body:
            response["epd_prompt_layout"] = {
                "token_ids": [1, 2, 3, 2, 4, 2, 5],
                "slots": [[5, 6], [1, 2], [3, 4]],
            }
        return Mock(
            status=200, read=AsyncMock(return_value=msgspec.json.encode(response))
        )

    class DecodeSession:
        @asynccontextmanager
        async def post(self, url, *, data, headers):
            body = msgspec.json.decode(data)
            if generate_handoff:
                assert url == "http://pd/inference/v1/generate"
                assert body["token_ids"] == [1, 8, 9, 3, 9, 9, 4, 7, 9, 5]
                assert "messages" not in body and "content_parts" not in body
                ranges = body["features"]["mm_placeholders"]["image"]
                assert [p["offset"] for p in ranges] == [1, 4, 7]
                assert all(p["is_embed"] == [True, False] for p in ranges)
                upstream_response = b'{"request_id":"generate-tokens-r","choices":[]}'
            else:
                assert url == "http://pd/v1/chat/completions"
                assert [f["media_index"] for f in body["epd_media_fragments"]] == [
                    0,
                    1,
                    2,
                ]
                assert all(
                    p["image_url"] is None for p in body["messages"][0]["content"]
                )
                upstream_response = b'{"id":"chatcmpl-r","object":"chat.completion"}'
            yield Mock(
                status=200,
                headers={},
                read=AsyncMock(return_value=upstream_response),
            )

    monkeypatch.setattr(proxy_module, "encode_session", Mock(post=encode))
    monkeypatch.setattr(proxy_module, "decode_session", DecodeSession())
    original = {
        "model": "test",
        "messages": [{"role": "user", "content": [IMAGE_ITEM] * 3}],
    }
    response = await proxy_module.forward_non_stream(
        original, "r", ["http://e0", "http://e1"], "", "http://pd", None
    )
    assert msgspec.json.decode(response.body)["object"] == "chat.completion"
    assert len(calls) == 2
    owners = [body for _, body in calls if "epd_layout_messages" in body]
    if generate_handoff:
        (owner,) = owners
        assert owner["epd_encode_image_fragments"] == [0, 2]
        assert all(
            p["image_url"] is None for p in owner["epd_layout_messages"][0]["content"]
        )
    else:
        assert not owners


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [False, True])
async def test_stream_disconnect_cancels_initial_encoder_request(monkeypatch, dynamic):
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

    monkeypatch.setattr(proxy_module, "encode_session", Mock(post=encode))
    body = msgspec.json.encode(
        {"stream": True, "messages": [{"role": "user", "content": [IMAGE_ITEM]}]}
    )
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
        "path": "/v1/chat/completions",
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
