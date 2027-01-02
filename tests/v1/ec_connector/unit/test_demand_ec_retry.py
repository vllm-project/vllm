# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for demand-EC `ec_unavailable` retry errors across connectors and serving."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as cpu_sched_mod
from tests.v1.core.utils import create_requests
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    config as mooncake_config_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake import (
    scheduler as mooncake_sched_mod,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.state import (
    SchedulerTransferState,
    SchedulerTransferTable,
)
from vllm.distributed.ec_transfer.ec_connector.tiering.scheduler import (
    ECTieringScheduler,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
    encode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.entrypoints.scale_out.token_in_token_out.serving import ServingTokens
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import (
    ECUnavailableError,
    RetryableRequestError,
    VLLMValidationError,
)
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput
from vllm.v1.request import RequestStatus
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

pytestmark = pytest.mark.cpu_test

_HID, _BS, _N = 8, 16, 4


def _feat(mm_hash: str, offset: int = 0, length: int = 1, *, pixels: bool = False):
    data = (
        MultiModalKwargsItem(
            {
                "pixel_values": MultiModalFieldElem(
                    data=torch.ones(1), field=MultiModalBatchedField()
                )
            }
        )
        if pixels
        else None
    )
    return MultiModalFeatureSpec(
        data=data,
        modality="image",
        identifier=mm_hash,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _req(req_id: str, features, ec_params=None):
    return SimpleNamespace(
        request_id=req_id,
        status=RequestStatus.WAITING,
        mm_features=features,
        ec_transfer_params=ec_params,
        get_num_encoder_embeds=lambda i: features[i].mm_position.length,
    )


def _cpu_consumer(monkeypatch, *, num_blocks: int = _N) -> ECCPUScheduler:
    region = SimpleNamespace(
        num_blocks=num_blocks,
        block_size_bytes=_BS,
        blocks=torch.zeros((num_blocks, _BS), dtype=torch.uint8),
        cleanup=lambda **kw: None,
        region_in_use=lambda: False,
    )
    transport = SimpleNamespace(
        poll=lambda: {}, poll_dead=lambda: [], close=lambda: None
    )
    monkeypatch.setattr(cpu_sched_mod, "create_ec_shared_region", lambda cfg: region)
    monkeypatch.setattr(
        ECCPUScheduler,
        "_setup_nixl",
        lambda self, cfg: setattr(self, "_transport", transport),
    )
    cfg = create_ec_vllm_config(
        ec_role="ec_consumer", encoder_output_widths={"image": _HID}
    )
    cfg.ec_transfer_config.ec_connector_extra_config = {
        "ec_enable_p2p": True,
        "ec_cpu_bytes": num_blocks * _BS,
    }
    return ECCPUScheduler(cfg)


def _mooncake_consumer(monkeypatch) -> mooncake_sched_mod.ECMooncakeScheduler:
    cfg = mooncake_config_mod.MooncakeECConfig(
        is_producer=False,
        is_consumer=True,
        protocol="rdma",
        buffer_device="cpu",
        control_host="127.0.0.1",
        control_port=1,
        control_addr="tcp://127.0.0.1:1",
        control_timeout_ms=100,
        push_wait_timeout_s=30.0,
        pool_size=256,
    )
    monkeypatch.setattr(
        mooncake_config_mod.MooncakeECConfig,
        "from_vllm_config",
        classmethod(lambda cls, v: cfg),
    )
    monkeypatch.setattr(mooncake_sched_mod, "ensure_mooncake_available", lambda: None)
    sched = mooncake_sched_mod.ECMooncakeScheduler(SimpleNamespace(model_config=None))
    sched._event_inbox.drain = lambda _addr: []
    return sched


@pytest.mark.parametrize("ec_params", [None, {}])
def test_cpu_consumer_unannounced_misses_hits_and_readmission(monkeypatch, ec_params):
    s = _cpu_consumer(monkeypatch)
    try:
        req = _req(
            "r-miss", [_feat("h1", 0), _feat("h2", 2), _feat("h1", 4)], ec_params
        )
        assert not s.ensure_cache_available(req, 0)
        assert s.take_unavailable_request_errors() == {
            "r-miss": RequestError(
                code="ec_unavailable",
                message="Encoder cache item unavailable",
                retryable=True,
                missing_hashes=("h1", "h2"),
            )
        }
        assert s.take_unavailable_requests() == set()
        assert s.requires_encoder_cache_readmission(req, 0)
        assert not s.requires_encoder_cache_readmission(
            _req("r-loc", [_feat("h1", pixels=True)], {}), 0
        )

        # KV coverage, GPU hit, and ready CPU hit all pass.
        assert s.ensure_cache_available(req, 5)
        s.bind_encoder_cache_query(
            lambda r, i: int(r.mm_features[i].identifier == "h1")
        )
        assert s._cache.alloc("h2", 1, (1, _HID)) is not None
        s._cache.mark_ready("h2")
        assert not s.requires_encoder_cache_readmission(req, 1)
        assert s.ensure_cache_available(req, 0)
        assert s.take_unavailable_request_errors() == {}

        # Embedding-only consumer (--limit-mm-per-prompt '{"image":0}') still
        # reports demand misses instead of bypassing encoder availability.
        s._vllm_config.model_config.multimodal_config = SimpleNamespace(
            get_limit_per_prompt=lambda m: 0 if m == "image" else 1
        )
        assert not s.ensure_cache_available(_req("r-emb-only", [_feat("h-emb")], {}), 0)
        assert s.take_unavailable_request_errors()["r-emb-only"].missing_hashes == (
            "h-emb",
        )
        s._vllm_config.model_config.multimodal_config = None

        # Active in-flight NIXL read (with allocated unready entry) defers;
        # once all original readers abort, the abandoned read fails fast.
        assert s._cache.alloc("h-inflight", 1, (1, _HID)) is not None
        s._in_flight.add("h-inflight")
        s._in_flight_readers["h-inflight"] = {"other"}
        assert not s.ensure_cache_available(
            _req("r-wait", [_feat("h-inflight")], {}), 0
        )
        assert s.take_unavailable_request_errors() == {}
        s._in_flight_readers.pop("h-inflight")
        assert not s.ensure_cache_available(
            _req("r-abandoned", [_feat("h-inflight")], {}), 0
        )
        assert s.take_unavailable_request_errors()["r-abandoned"].missing_hashes == (
            "h-inflight",
        )
        s._in_flight.discard("h-inflight")
        s._cache.discard("h-inflight")

        # Quarantined or stale (even if in_flight) blocks fail fast.
        stale = s._cache.alloc("h-stale", 1, (1, _HID))
        assert stale is not None
        s._cache.reset()
        assert stale.stale and s._cache.get("h-stale") is stale
        s._in_flight.add("h-stale")
        s._in_flight_readers["h-stale"] = {"other"}
        assert s._cache.alloc("h-quarantined", 1, (1, _HID)) is not None
        s._quarantined_blocks["h-quarantined"] = 1
        req_bad = _req("r-bad", [_feat("h-quarantined", 0), _feat("h-stale", 2)], {})
        assert not s.ensure_cache_available(req_bad, 0)
        assert s.take_unavailable_request_errors()["r-bad"].missing_hashes == (
            "h-quarantined",
            "h-stale",
        )
    finally:
        s.shutdown()


def test_cpu_consumer_pins_ready_unannounced_item_during_partial_reserve(monkeypatch):
    s = _cpu_consumer(monkeypatch, num_blocks=2)
    try:
        assert s._cache.alloc("h-hit", 1, (1, _HID)) is not None
        s._cache.mark_ready("h-hit")
        (req,) = create_requests(
            num_requests=1,
            req_ids=["r-partial"],
            mm_hashes_list=[["h-hit", "h-new"]],
            mm_positions=[[PlaceholderRange(0, 1), PlaceholderRange(2, 1)]],
        )
        for f in req.mm_features:
            f.data = None
        req.ec_transfer_params = {
            "h-new": {
                "peer_host": "127.0.0.1",
                "peer_port": 1,
                "size_bytes": _BS,
                "shape": [1, _HID],
            }
        }
        assert s._reserve_request(req, 0)
        assert s._admission_claims[req] == {"h-hit", "h-new"}
        assert s._cache.get("h-hit") is not None
    finally:
        s.shutdown()


def test_tiering_scheduler_defers_pending_secondary_lookup_before_ec_unavailable(
    monkeypatch,
):
    base = _cpu_consumer(monkeypatch)
    try:
        tier = object.__new__(ECTieringScheduler)
        tier.__dict__.update(base.__dict__)
        events: list[tuple[str, ...]] = []
        ready = False
        tier._tiering_manager = SimpleNamespace(
            release_prefetch=lambda r, h: events.append(("release", r, h)),
            ensure_primary_entry=lambda h, *a, **k: (
                events.append(("ensure", h)),
                ready,
            )[1],
        )
        req = _req("r-fs", [_feat("h-cov", 0, 2), _feat("h-disk", 2, 1)], {})
        assert not tier.ensure_cache_available(req, 2)
        assert events == [("release", "r-fs", "h-cov"), ("ensure", "h-disk")]
        assert tier.take_unavailable_request_errors() == {}

        ready = True
        assert not tier.ensure_cache_available(req, 2)
        assert tier.take_unavailable_request_errors()["r-fs"].missing_hashes == (
            "h-disk",
        )

        # A failed in-flight NIXL read is cleared by _poll_step() BEFORE
        # secondary lookup so an unannounced request still checks disk.
        events.clear()
        ready = False
        assert tier._cache.alloc("h-fail", 1, (1, _HID)) is not None
        tier._in_flight.add("h-fail")
        tier._in_flight_readers["h-fail"] = {"other"}
        tier._first_in_batch = True
        tier._sessions["127.0.0.1:1"] = SimpleNamespace(
            poll=lambda msgs, now: None,
            take_results=lambda: SimpleNamespace(
                completed=(),
                tombstoned=("h-fail",),
                quarantined=(),
                retryable=(),
                settled=(),
            ),
            close=lambda: None,
        )
        req_fail = _req("r-fail", [_feat("h-fail", 0, 1)], {})
        assert not tier.ensure_cache_available(req_fail, 0)
        assert events == [("ensure", "h-fail")]
        assert tier.take_unavailable_request_errors() == {}
    finally:
        base.shutdown()


@pytest.mark.parametrize("ec_params", [None, {}])
def test_mooncake_consumer_unannounced_omitted_and_sibling_preservation(
    monkeypatch, ec_params
):
    sched = _mooncake_consumer(monkeypatch)
    try:
        spec = ECMooncakeLoadSpec("m-warm", 64, (4, 8), "bfloat16", "t-warm")
        sched._transfers.observe_ready(spec, time.monotonic() + 3600.0)
        req = _req("mc-miss", [_feat("m-warm", 0, 2), _feat("m-miss", 4, 2)], ec_params)
        assert not sched.ensure_cache_available(req, 0)
        assert sched.take_unavailable_request_errors() == {
            "mc-miss": RequestError(
                code="ec_unavailable",
                message="Encoder cache item unavailable",
                retryable=True,
                missing_hashes=("m-miss",),
            )
        }
        sched.request_finished(req)
        assert sched._transfers.has_state("m-warm", (SchedulerTransferState.AVAILABLE,))
        assert "m-warm" not in sched._dropped

        # Embedding-only consumer (--limit-mm-per-prompt '{"image":0}') still
        # reports demand misses.
        sched._vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                multimodal_config=SimpleNamespace(
                    get_limit_per_prompt=lambda m: 0 if m == "image" else 1
                )
            )
        )
        assert not sched.ensure_cache_available(
            _req("mc-emb-only", [_feat("m-emb", 0, 2)], {}), 0
        )
        assert sched.take_unavailable_request_errors()[
            "mc-emb-only"
        ].missing_hashes == ("m-emb",)
        sched._vllm_config = SimpleNamespace(model_config=None)

        partial = _req(
            "mc-partial",
            [_feat("m-hit", 0, 2), _feat("m-new", 4, 2)],
            {"ec_items": [{"mm_hash": "m-new", "transfer_id": "t1"}]},
        )
        assert not sched.ensure_cache_available(partial, 0)
        assert sched.take_unavailable_request_errors()["mc-partial"].missing_hashes == (
            "m-hit",
        )
        sched._local_cache.add("m-hit")
        warned = Mock()
        monkeypatch.setattr(sched, "_warn_unresolved_transfer_id", warned)
        sched.update_state_after_free(partial, 0)
        sched.request_finished(partial)
        warned.assert_not_called()
    finally:
        sched.close()


def test_mooncake_transfer_id_collision_reports_each_requests_own_hash():
    table = SchedulerTransferTable(resident_capacity=16, tombstone_ttl=60.0)
    table.wait_for_event("tid-1", "req-waiter", "h-want", deadline=100.0)
    assert not table.observe_ready(
        ECMooncakeLoadSpec("h-other", 64, (4, 8), "bfloat16", "tid-1"), deadline=200.0
    )[1]
    assert table.take_unavailable_request_hashes() == {"req-waiter": ("h-want",)}

    table.observe_ready(
        ECMooncakeLoadSpec("h-existing", 64, (4, 8), "bfloat16", "tid-2"),
        deadline=200.0,
    )
    assert table.wait_for_event("tid-2", "req-new", "h-new", deadline=100.0) is None
    assert table.take_unavailable_request_hashes() == {"req-new": ("h-new",)}


@pytest.mark.asyncio
async def test_ec_unavailable_error_pipeline_and_streaming_chat():
    req_err = RequestError(
        code="ec_unavailable",
        message="Encoder cache item unavailable",
        retryable=True,
        missing_hashes=("h1", "h2"),
    )
    decoded = MsgpackDecoder(EngineCoreOutput).decode(
        MsgpackEncoder().encode(
            EngineCoreOutput(request_id="r0", new_token_ids=[], error=req_err)
        )
    )
    assert decoded.error == req_err
    exc = decoded.error.to_exception()
    assert isinstance(exc, ECUnavailableError) and exc.missing_hashes == ("h1", "h2")

    err_resp = create_error_response(exc).model_dump()["error"]
    assert (err_resp["type"], err_resp["code"], err_resp["missing_hashes"]) == (
        "ec_unavailable",
        503,
        ["h1", "h2"],
    )
    assert (
        "missing_hashes"
        not in create_error_response(RetryableRequestError("paused")).model_dump()[
            "error"
        ]
    )

    serving_chat = object.__new__(OpenAIServingChat)
    serving_chat.enable_force_include_usage = False
    serving_chat.enable_prompt_tokens_details = False
    serving_chat.enable_log_outputs = False
    serving_chat.request_logger = None
    serving_chat.return_tokens_as_token_ids = False
    serving_chat.online_renderer = SimpleNamespace(
        include_reasoning_tokens_details=False,
        parser=None,
        parser_kwargs=lambda _p: {},
        enable_auto_tools=False,
    )

    async def failing_gen():
        raise exc
        yield  # pragma: no cover

    chat_req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], stream=True
    )
    chunks = [
        c
        async for c in serving_chat.chat_completion_stream_generator(
            chat_req,
            failing_gen(),
            "req-chat",
            "m",
            [],
            None,
            SimpleNamespace(final_usage_info=None),
        )
    ]
    assert len(chunks) == 2 and chunks[1] == "data: [DONE]\n\n"
    dumped = json.loads(chunks[0].removeprefix("data: "))["error"]
    assert (dumped["type"], dumped["code"], dumped["missing_hashes"]) == (
        "ec_unavailable",
        503,
        ["h1", "h2"],
    )

    # Also verify /inference/v1/generate streaming SSE error serialization.
    serving_tokens = object.__new__(ServingTokens)
    serving_tokens.enable_force_include_usage = False
    serving_tokens.enable_prompt_tokens_details = False
    serving_tokens.return_tokens_as_token_ids = False
    gen_req = GenerateRequest.model_validate(
        {"token_ids": [1, 2], "sampling_params": {"max_tokens": 4}, "stream": True}
    )
    gen_chunks = [
        c
        async for c in serving_tokens.serve_tokens_stream_generator(
            gen_req,
            failing_gen(),
            "req-gen",
            "m",
            SimpleNamespace(final_usage_info=None),
        )
    ]
    assert len(gen_chunks) == 2 and gen_chunks[1] == "data: [DONE]\n\n"
    gen_dumped = json.loads(gen_chunks[0].removeprefix("data: "))["error"]
    assert (gen_dumped["type"], gen_dumped["code"], gen_dumped["missing_hashes"]) == (
        "ec_unavailable",
        503,
        ["h1", "h2"],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_ec_consumer", [True, False])
async def test_generate_accepts_empty_ec_transfer_params_only_on_ec_consumer(
    is_ec_consumer,
):
    meta = encode_mm_kwargs_item(
        MultiModalKwargsItem(
            {
                "image_grid_thw": MultiModalFieldElem(
                    data=torch.tensor([[1, 2, 2]]),
                    field=MultiModalBatchedField(keep_on_cpu=True),
                )
            }
        )
    )
    base = {
        "token_ids": [1, 2, 3],
        "sampling_params": {"max_tokens": 1},
        "features": {
            "mm_hashes": {"image": ["h0"]},
            "mm_placeholders": {"image": [{"offset": 0, "length": 1}]},
            "mm_metadata": {"image": [meta]},
        },
    }
    with pytest.raises(ValidationError, match="require ec_transfer_params"):
        GenerateRequest.model_validate(base)

    req = GenerateRequest.model_validate({**base, "ec_transfer_params": {}})
    serving = object.__new__(ServingTokens)
    ec_cfg = (
        ECTransferConfig(ec_connector="ECCPUConnector", ec_role="ec_consumer")
        if is_ec_consumer
        else None
    )
    serving.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(ec_transfer_config=ec_cfg, kv_transfer_config=None)
    )
    serving.model_config = SimpleNamespace(
        multimodal_config=SimpleNamespace(allow_missing_mm_embeddings=is_ec_consumer)
    )
    serving.online_renderer = SimpleNamespace(
        renderer=SimpleNamespace(mm_processor=Mock(), mm_processor_cache=None)
    )
    if is_ec_consumer:
        engine_input = await serving.build_engine_input(req)
        assert engine_input["type"] == "multimodal"
        assert dict(engine_input)["mm_metadata_only"] == {"image": {0}}
    else:
        with pytest.raises(VLLMValidationError, match="require an EC consumer"):
            await serving.build_engine_input(req)
