# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for admission control (max_num_queued_reqs / max_num_queued_tokens).

These tests cover:
- OutputProcessor.get_num_queued_tokens() token counting
- AsyncLLM.check_admission() admission control logic
- Admission rejection Prometheus samples
- Exception classes (GracefulHTTPError, QueueOverflowError, MaxQueuedTokensError)
- create_error_response() mapping GracefulHTTPError to HTTP 503
- SchedulerConfig field defaults and validation
- human_readable_int CLI notation for max_num_queued_tokens
"""

import argparse
import asyncio
import gc
import logging
import multiprocessing
import weakref
from collections.abc import Awaitable, Callable
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prometheus_client import REGISTRY
from pydantic import ValidationError

from vllm.config import VllmConfig
from vllm.config.scheduler import SchedulerConfig
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import (
    GracefulHTTPError,
    MaxQueuedTokensError,
    QueueOverflowError,
    VLLMError,
)
from vllm.lora.dp_manager import DPLoRAManager
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.utils.argparse_utils import human_readable_int
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.admission_control import (
    AdmissionReleasingStream,
    SharedAdmissionStats,
)
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.output_processor import OutputProcessor
from vllm.v1.metrics.loggers import StatLoggerManager

_ADMISSION_METRIC_MODEL = "admission-metric-test"
_ADMISSION_LOGGER = "vllm.v1.engine.async_llm"

pytestmark = pytest.mark.cpu_test

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_req_state(prompt_len: int, is_prefilling: bool = True):
    return SimpleNamespace(
        prompt_len=prompt_len,
        is_prefilling=is_prefilling,
    )


def _make_async_llm(
    max_num_queued_reqs: int | None = None,
    max_num_queued_tokens: int | None = None,
    num_unfinished: int = 0,
    num_queued_tokens: int = 0,
) -> AsyncLLM:
    """Create a bare AsyncLLM with just the attributes needed for scheduling."""
    llm = AsyncLLM.__new__(AsyncLLM)
    llm.vllm_config = VllmConfig()
    llm.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=max_num_queued_reqs,
        max_num_queued_tokens=max_num_queued_tokens,
    )
    llm.output_processor = MagicMock()
    llm.output_processor.get_num_unfinished_requests.return_value = num_unfinished
    llm.output_processor.get_num_queued_tokens.return_value = num_queued_tokens
    llm.output_processor.num_reserved_requests = 0
    llm.logger_manager = None
    llm.admission_stats = None
    return llm


def _attach_prometheus_logger(
    llm: AsyncLLM, engine_indexes: list[int] | None = None
) -> None:
    """Attach a real Prometheus logger manager to a lightweight AsyncLLM."""
    vllm_config = MagicMock()
    vllm_config.observability_config.show_hidden_metrics = False
    vllm_config.observability_config.kv_cache_metrics = False
    vllm_config.observability_config.custom_histogram_buckets = None
    vllm_config.model_config.served_model_name = _ADMISSION_METRIC_MODEL
    vllm_config.model_config.max_model_len = 2048
    vllm_config.model_config.is_diffusion = False
    vllm_config.speculative_config = None
    vllm_config.kv_transfer_config = None
    vllm_config.ec_transfer_config = None
    vllm_config.lora_config = None
    llm.logger_manager = StatLoggerManager(
        vllm_config=vllm_config,
        engine_idxs=engine_indexes,
        enable_default_loggers=False,
    )


def _admission_rejection_count(reason: str) -> float:
    """Read the Prometheus sample for one admission rejection reason."""
    value = REGISTRY.get_sample_value(
        "vllm:admission_rejections_total",
        {"model_name": _ADMISSION_METRIC_MODEL, "reason": reason},
    )
    assert value is not None
    return value


def _make_output_processor(**request_states) -> OutputProcessor:
    op = OutputProcessor.__new__(OutputProcessor)
    op.request_states = request_states
    return op


def _make_engine_request(request_id: str, n: int) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=[1],
        mm_features=None,
        sampling_params=SamplingParams(n=n),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


def _make_request_test_llm(
    max_num_queued_reqs: int,
    add_request_async: Callable[[EngineCoreRequest], Awaitable[None]],
) -> AsyncLLM:
    llm = _make_async_llm(max_num_queued_reqs=max_num_queued_reqs)
    llm.output_processor = OutputProcessor(None, collect_stats=False)
    llm.engine_core = SimpleNamespace(
        resources=SimpleNamespace(engine_dead=False),
        add_request_async=AsyncMock(side_effect=add_request_async),
        abort_requests_async=AsyncMock(),
        shutdown=MagicMock(),
    )
    llm._dp_lora_manager = DPLoRAManager(llm.engine_core)
    llm.output_handler = None
    llm.log_requests = False
    llm._run_output_handler = MagicMock()  # type: ignore[method-assign]
    llm.input_processor = MagicMock()
    llm.input_processor.assign_request_id.side_effect = lambda request: setattr(
        request, "external_req_id", request.request_id
    )
    return llm


def _make_scheduler_config(**kwargs) -> SchedulerConfig:
    return SchedulerConfig(
        runner_type="generate",
        max_model_len=4096,
        is_encoder_decoder=False,
        **kwargs,
    )


def _make_shared_stats(client_count: int = 2) -> list[SharedAdmissionStats]:
    counters = multiprocessing.RawArray(
        "q", SharedAdmissionStats.num_counters(client_count)
    )
    return [
        SharedAdmissionStats({"mp_admission_counters": counters}, client_count, index)
        for index in range(client_count)
    ]


@pytest.mark.skip_global_cleanup
def test_shared_admission_stats_aggregate_api_servers():
    server_0, server_1 = _make_shared_stats()

    server_0.set_num_requests(2)
    assert server_0.get_num_requests() == 2
    server_1.set_num_requests(3)
    assert server_0.get_num_requests() == server_1.get_num_requests() == 5

    server_0.set_num_requests(1)
    assert server_0.get_num_requests() == 4


@pytest.mark.skip_global_cleanup
def test_shared_request_snapshot_enforces_global_limit():
    server_0, server_1 = _make_shared_stats()
    server_0.set_num_requests(2)
    llm = _make_async_llm(max_num_queued_reqs=2)
    llm.admission_stats = server_1
    _attach_prometheus_logger(llm)

    with pytest.raises(QueueOverflowError):
        llm.check_admission()

    assert server_0.get_num_requests() == 2
    assert _admission_rejection_count("max_num_queued_reqs") == 1


# ---------------------------------------------------------------------------
# Exception classes
# ---------------------------------------------------------------------------


def test_graceful_http_error_carries_status_and_message():
    err = GracefulHTTPError("custom message", HTTPStatus.SERVICE_UNAVAILABLE)
    assert err.message == "custom message"
    assert err.http_status == HTTPStatus.SERVICE_UNAVAILABLE
    assert str(err) == "custom message"


def test_graceful_http_error_is_vllm_error():
    err = GracefulHTTPError("msg", HTTPStatus.TOO_MANY_REQUESTS)
    assert isinstance(err, VLLMError)


def test_queue_overflow_error():
    err = QueueOverflowError()
    assert err.http_status == HTTPStatus.SERVICE_UNAVAILABLE
    assert isinstance(err, GracefulHTTPError)
    assert "busy" in err.message.lower() or "try again" in err.message.lower()


def test_max_queued_tokens_error():
    err = MaxQueuedTokensError()
    assert err.http_status == HTTPStatus.SERVICE_UNAVAILABLE
    assert isinstance(err, GracefulHTTPError)
    assert "backlog" in err.message.lower() or "try again" in err.message.lower()


@pytest.mark.parametrize("exc_cls", [QueueOverflowError, MaxQueuedTokensError])
def test_admission_exceptions_are_vllm_errors(exc_cls):
    """Admission rejections must reach the VLLMError HTTP handler."""
    assert issubclass(exc_cls, VLLMError)


# ---------------------------------------------------------------------------
# OutputProcessor.get_num_queued_tokens
# ---------------------------------------------------------------------------


def test_queued_tokens_empty():
    assert _make_output_processor().get_num_queued_tokens() == 0


def test_queued_tokens_sums_prefilling_requests():
    op = _make_output_processor(r1=_make_req_state(100), r2=_make_req_state(200))
    assert op.get_num_queued_tokens() == 300


def test_queued_tokens_excludes_non_prefilling():
    op = _make_output_processor(
        r1=_make_req_state(100, is_prefilling=True),
        r2=_make_req_state(200, is_prefilling=False),
        r3=_make_req_state(50, is_prefilling=True),
    )
    assert op.get_num_queued_tokens() == 150


def test_queued_tokens_all_non_prefilling():
    op = _make_output_processor(
        r1=_make_req_state(100, is_prefilling=False),
        r2=_make_req_state(200, is_prefilling=False),
    )
    assert op.get_num_queued_tokens() == 0


# ---------------------------------------------------------------------------
# AsyncLLM.check_admission
# ---------------------------------------------------------------------------


def test_admission_no_limits_allows_everything():
    llm = _make_async_llm(num_unfinished=999, num_queued_tokens=999)
    llm.check_admission()


# -- max_num_queued_reqs ----------------------------------------------------


def test_admission_reqs_allows_when_under_limit():
    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=5)
    _attach_prometheus_logger(llm)
    llm.check_admission()
    llm.check_admission()
    assert _admission_rejection_count("max_num_queued_reqs") == 0
    assert _admission_rejection_count("max_num_queued_tokens") == 0


def test_admission_reqs_rejects_at_limit(caplog):
    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=10)
    _attach_prometheus_logger(llm, engine_indexes=[0, 1, 2])
    with (
        caplog.at_level(logging.INFO, logger=_ADMISSION_LOGGER),
        pytest.raises(QueueOverflowError),
    ):
        llm.check_admission()
    assert _admission_rejection_count("max_num_queued_reqs") == 1
    assert _admission_rejection_count("max_num_queued_tokens") == 0
    assert not any(
        "Request queue full" in record.getMessage() for record in caplog.records
    )


def test_admission_reqs_rejects_with_n():
    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=8)
    _attach_prometheus_logger(llm)
    with pytest.raises(QueueOverflowError):
        llm.check_admission(3)
    assert _admission_rejection_count("max_num_queued_reqs") == 1
    assert _admission_rejection_count("max_num_queued_tokens") == 0


def test_admission_reqs_allows_n_at_boundary():
    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=7)
    llm.check_admission(3)


def test_admission_reqs_rejects_when_zero_limit():
    llm = _make_async_llm(max_num_queued_reqs=0, num_unfinished=0)
    with pytest.raises(QueueOverflowError):
        llm.check_admission()


# -- max_num_queued_tokens --------------------------------------------------


def test_admission_tokens_allows_when_under_limit():
    llm = _make_async_llm(max_num_queued_tokens=1000, num_queued_tokens=500)
    llm.check_admission()


def test_admission_tokens_rejects_at_limit():
    llm = _make_async_llm(max_num_queued_tokens=1000, num_queued_tokens=1000)
    _attach_prometheus_logger(llm)
    with pytest.raises(MaxQueuedTokensError):
        llm.check_admission()
    assert _admission_rejection_count("max_num_queued_reqs") == 0
    assert _admission_rejection_count("max_num_queued_tokens") == 1


def test_admission_tokens_rejects_over_limit():
    llm = _make_async_llm(max_num_queued_tokens=1000, num_queued_tokens=1500)
    with pytest.raises(MaxQueuedTokensError):
        llm.check_admission()


def test_admission_tokens_rejects_when_zero_limit():
    llm = _make_async_llm(max_num_queued_tokens=0, num_queued_tokens=0)
    with pytest.raises(MaxQueuedTokensError):
        llm.check_admission()


# -- interaction between both limits ----------------------------------------


def test_admission_both_limits_checked_independently():
    llm = _make_async_llm(
        max_num_queued_reqs=100,
        max_num_queued_tokens=1000,
        num_unfinished=5,
        num_queued_tokens=1000,
    )
    with pytest.raises(MaxQueuedTokensError):
        llm.check_admission()


def test_admission_req_limit_checked_before_token_limit():
    llm = _make_async_llm(
        max_num_queued_reqs=10,
        max_num_queued_tokens=1000,
        num_unfinished=10,
        num_queued_tokens=1000,
    )
    _attach_prometheus_logger(llm)
    with pytest.raises(QueueOverflowError):
        llm.check_admission()
    assert _admission_rejection_count("max_num_queued_reqs") == 1
    assert _admission_rejection_count("max_num_queued_tokens") == 0


# -- n derived from params at the add_request call site ---------------------


@pytest.mark.parametrize("params", [SamplingParams(), PoolingParams()])
def test_admission_params_without_explicit_n_count_as_one_slot(params):
    """PoolingParams has no `.n`; add_request must fall back to 1."""
    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=9)
    llm.check_admission(getattr(params, "n", 1) or 1)

    llm = _make_async_llm(max_num_queued_reqs=10, num_unfinished=10)
    with pytest.raises(QueueOverflowError):
        llm.check_admission(getattr(params, "n", 1) or 1)


@pytest.mark.asyncio
async def test_concurrent_single_request_admission_respects_limit():
    """Concurrent n=1 admissions cannot consume the same slot."""
    llm = _make_async_llm(max_num_queued_reqs=1)
    output_processor: MagicMock = llm.output_processor
    request_states: dict[str, SimpleNamespace] = {}
    output_processor.get_num_unfinished_requests.side_effect = lambda: len(
        request_states
    )
    output_processor.has_request.side_effect = request_states.__contains__

    def add_request(request, *_args, **_kwargs):
        request_states[request.request_id] = _make_req_state(
            len(request.prompt_token_ids)
        )

    output_processor.add_request.side_effect = add_request

    async def add_request_async(_request):
        await asyncio.sleep(0)

    llm.engine_core = SimpleNamespace(
        add_request_async=AsyncMock(side_effect=add_request_async),
        shutdown=MagicMock(),
    )
    llm.log_requests = False

    requests = [
        SimpleNamespace(request_id=f"request-{idx}", prompt_token_ids=[idx])
        for idx in range(2)
    ]
    results = await asyncio.gather(
        *(
            llm._add_request(request, None, None, 0, MagicMock())
            for request in requests
        ),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 1
    assert sum(isinstance(result, QueueOverflowError) for result in results) == 1
    assert len(request_states) == 1


def test_admission_preflight_pass_then_reject_records_once():
    llm = _make_async_llm(max_num_queued_reqs=1, num_unfinished=0)
    _attach_prometheus_logger(llm)
    llm.check_admission()
    output_processor: MagicMock = llm.output_processor
    output_processor.get_num_unfinished_requests.return_value = 1
    with pytest.raises(QueueOverflowError):
        llm.check_admission()
    assert _admission_rejection_count("max_num_queued_reqs") == 1
    assert _admission_rejection_count("max_num_queued_tokens") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("first_n", [1, 3])
async def test_parallel_admission_is_all_or_nothing(first_n: int):
    """An n>1 request reserves either all its capacity or none of it."""

    async def add_request_async(_request):
        await asyncio.sleep(0)

    llm = _make_request_test_llm(3, add_request_async)
    second_n = 3 if first_n == 1 else 1
    first = _make_engine_request("first", first_n)
    second = _make_engine_request("second", second_n)
    results = await asyncio.gather(
        llm.add_request("first", first, first.params),
        llm.add_request("second", second, second.params),
        return_exceptions=True,
    )

    assert not isinstance(results[0], Exception)
    assert isinstance(results[1], QueueOverflowError)
    assert llm.output_processor.get_num_unfinished_requests() == first_n
    assert llm.engine_core.add_request_async.await_count == first_n


@pytest.mark.asyncio
async def test_parallel_admission_cancellation_cleans_up_all_children():
    """Cancellation during core submission must release every reserved slot."""
    first_submission_started = asyncio.Event()

    async def add_request_async(_request):
        first_submission_started.set()
        await asyncio.Event().wait()

    llm = _make_request_test_llm(3, add_request_async)
    request = _make_engine_request("parallel", 3)
    output = llm.generate(request, request.params, request.request_id)
    generate_task = asyncio.create_task(anext(output))

    await first_submission_started.wait()
    generate_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await generate_task

    assert llm.engine_core.add_request_async.await_count == 1
    assert llm.output_processor.get_num_unfinished_requests() == 0
    aborted_ids = llm.engine_core.abort_requests_async.await_args.args[0]
    assert set(aborted_ids) == {"0_parallel", "1_parallel", "2_parallel"}


# ---------------------------------------------------------------------------
# create_error_response integration
# ---------------------------------------------------------------------------


def test_queue_overflow_maps_to_503():
    resp = create_error_response(QueueOverflowError())
    assert resp.error.code == HTTPStatus.SERVICE_UNAVAILABLE.value
    assert resp.error.type == HTTPStatus.SERVICE_UNAVAILABLE.phrase
    assert resp.error.param is None
    msg = resp.error.message.lower()
    assert "busy" in msg or "try again" in msg


def test_max_queued_tokens_maps_to_503():
    resp = create_error_response(MaxQueuedTokensError())
    assert resp.error.code == HTTPStatus.SERVICE_UNAVAILABLE.value
    assert resp.error.type == HTTPStatus.SERVICE_UNAVAILABLE.phrase
    msg = resp.error.message.lower()
    assert "backlog" in msg or "try again" in msg


def test_custom_graceful_error_maps_to_its_status():
    err = GracefulHTTPError("custom", HTTPStatus.SERVICE_UNAVAILABLE)
    resp = create_error_response(err)
    assert resp.error.code == HTTPStatus.SERVICE_UNAVAILABLE.value
    assert resp.error.type == HTTPStatus.SERVICE_UNAVAILABLE.phrase


# ---------------------------------------------------------------------------
# SchedulerConfig field defaults
# ---------------------------------------------------------------------------


def test_scheduler_config_defaults_are_none():
    config = _make_scheduler_config()
    assert config.max_num_queued_reqs is None
    assert config.max_num_queued_tokens is None


def test_scheduler_config_accepts_explicit_values():
    config = _make_scheduler_config(
        max_num_queued_reqs=100,
        max_num_queued_tokens=32000,
    )
    assert config.max_num_queued_reqs == 100
    assert config.max_num_queued_tokens == 32000


@pytest.mark.parametrize("field", ["max_num_queued_reqs", "max_num_queued_tokens"])
def test_scheduler_config_rejects_negative(field):
    with pytest.raises(ValidationError):
        _make_scheduler_config(**{field: -1})


# ---------------------------------------------------------------------------
# human_readable_int for CLI notation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "input_str, expected",
    [
        ("32k", 32_000),
        ("1k", 1_000),
        ("1K", 1_024),
        ("1m", 1_000_000),
        ("1M", 1_048_576),
        ("100", 100),
        ("2.5k", 2_500),
        ("0", 0),
    ],
)
def test_human_readable_int_parses_notation(input_str: str, expected: int):
    assert human_readable_int(input_str) == expected


@pytest.mark.parametrize("invalid", ["abc", "1x", "", "k", "1.5K"])
def test_human_readable_int_rejects_invalid(invalid: str):
    with pytest.raises((argparse.ArgumentTypeError, ValueError)):
        human_readable_int(invalid)


# ---------------------------------------------------------------------------
# Pre-registration admission reservations (#58192)
# ---------------------------------------------------------------------------


def _make_reservation_llm(
    max_reqs: int | None,
    *,
    max_tokens: int | None = None,
    shared_stats: SharedAdmissionStats | None = None,
    add_request_async: Callable[[EngineCoreRequest], Awaitable[None]] | None = None,
) -> AsyncLLM:
    async def _noop_add(_request: EngineCoreRequest) -> None:
        await asyncio.sleep(0)

    llm = _make_request_test_llm(
        max_reqs or 1,
        add_request_async or _noop_add,
    )
    llm.scheduler_config = SimpleNamespace(
        max_num_queued_reqs=max_reqs,
        max_num_queued_tokens=max_tokens,
    )
    llm.admission_stats = shared_stats
    llm.output_processor.admission_stats = shared_stats
    return llm


def test_reserve_admission_disabled_and_basic_lifecycle():
    disabled = _make_reservation_llm(None)
    assert disabled.reserve_admission(2) is None
    assert disabled.output_processor.num_reserved_requests == 0

    llm = _make_reservation_llm(1)
    _attach_prometheus_logger(llm)

    res = llm.reserve_admission(1)
    assert res is not None and res.remaining == 1
    assert llm.output_processor.num_reserved_requests == 1
    assert llm.get_num_unfinished_requests() == 0

    with pytest.raises(QueueOverflowError):
        llm.reserve_admission(1)
    assert _admission_rejection_count("max_num_queued_reqs") == 1

    # Release is idempotent and restores capacity.
    res.release()
    res.release()
    assert res.remaining == 0
    assert llm.output_processor.num_reserved_requests == 0
    with llm.reserve_admission(1) as res2:
        assert res2 is not None and llm.output_processor.num_reserved_requests == 1
    assert llm.output_processor.num_reserved_requests == 0


@pytest.mark.asyncio
async def test_token_cap_enforced_at_preflight_and_handoff():
    """Token cap blocks both preflight reserve (leaving 0 reserved) and
    hand-over if prefill backlog fills during render."""
    server_0, server_1 = _make_shared_stats()
    llm = _make_reservation_llm(3, max_tokens=5, shared_stats=server_0)
    _attach_prometheus_logger(llm)

    # A reserves 1 slot while token backlog is 0.
    res_a = llm.reserve_admission(1)
    assert res_a is not None and server_1.get_num_requests() == 1

    # B enters prefill with 5 tokens, reaching the token cap.
    req_b = _make_engine_request("req-b", 1)
    req_b.prompt_token_ids = [1, 2, 3, 4, 5]
    await llm.add_request("req-b", req_b, req_b.params)
    assert llm.get_num_queued_tokens() == 5

    # Preflight reserve hits token cap without leaking a slot.
    with pytest.raises(MaxQueuedTokensError):
        llm.reserve_admission(1)
    assert llm.output_processor.num_reserved_requests == 1
    assert server_1.get_num_requests() == 2

    # Hand-over for A must also hit token cap and release A's reservation.
    req_a = _make_engine_request("req-a", 1)
    with res_a, pytest.raises(MaxQueuedTokensError):
        await llm.add_request("req-a", req_a, req_a.params, admission_reservation=res_a)

    assert res_a.remaining == 0
    assert llm.output_processor.num_reserved_requests == 0
    assert llm.output_processor.get_num_unfinished_requests() == 1
    assert server_1.get_num_requests() == 1
    assert _admission_rejection_count("max_num_queued_tokens") == 2
    assert _admission_rejection_count("max_num_queued_reqs") == 0


@pytest.mark.asyncio
async def test_reservation_handoff_preserves_occupancy_across_servers(
    monkeypatch: pytest.MonkeyPatch,
):
    """Handoff from reserved -> unfinished publishes U + R once with no dip."""
    server_0, server_1 = _make_shared_stats()
    published: list[int] = []
    orig_set = server_0.set_num_requests
    monkeypatch.setattr(
        server_0,
        "set_num_requests",
        lambda count: (published.append(count), orig_set(count))[1],
    )

    llm = _make_reservation_llm(1, shared_stats=server_0)
    res = llm.reserve_admission(1)
    assert res is not None and published == [1]

    sibling = _make_reservation_llm(1, shared_stats=server_1)
    with pytest.raises(QueueOverflowError):
        sibling.reserve_admission(1)

    req = _make_engine_request("req-1", 1)
    await llm.add_request("req-1", req, req.params, admission_reservation=res)
    assert res.remaining == 0
    assert llm.output_processor.num_reserved_requests == 0
    assert llm.output_processor.get_num_unfinished_requests() == 1
    assert published == [1, 1]

    await llm.abort("req-1", internal=True)
    assert server_1.get_num_requests() == 0
    assert published == [1, 1, 0]


@pytest.mark.asyncio
async def test_reservation_isolation_out_of_order_and_invalid_callers():
    """Out-of-order handoff, unreserved theft, cross-engine, and streaming inputs."""
    llm_a = _make_reservation_llm(3)
    llm_b = _make_reservation_llm(2)

    res_a = llm_a.reserve_admission(2)
    res_b = llm_a.reserve_admission(1)
    assert res_a is not None and res_b is not None

    # Unreserved request cannot steal reserved slots.
    with pytest.raises(QueueOverflowError):
        req_c = _make_engine_request("req-c", 1)
        await llm_a.add_request("req-c", req_c, req_c.params)
    assert (res_a.remaining, res_b.remaining) == (2, 1)

    # Cross-engine and streaming-input handoff are rejected without consuming.
    with pytest.raises(ValueError, match="does not belong"):
        req_x = _make_engine_request("req-x", 1)
        await llm_b.add_request(
            "req-x", req_x, req_x.params, admission_reservation=res_b
        )

    async def empty_stream():
        if False:
            yield  # pragma: no cover

    with pytest.raises(ValueError, match="streaming inputs"):
        await llm_a.add_request(
            "req-s", empty_stream(), SamplingParams(), admission_reservation=res_b
        )
    assert res_b.remaining == 1

    # B registers out-of-order; A cancels -> only B remains.
    req_b = _make_engine_request("req-b", 1)
    await llm_a.add_request("req-b", req_b, req_b.params, admission_reservation=res_b)
    res_a.release()
    assert llm_a.output_processor.get_num_unfinished_requests() == 1
    assert llm_a.output_processor.num_reserved_requests == 0


@pytest.mark.asyncio
async def test_parallel_reservation_handoff_cancel_and_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """n>1 reservation covers exact-cap handoff, submit cancellation, and
    partial OutputProcessor registration failure."""
    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_add(_request: EngineCoreRequest) -> None:
        started.set()
        await release.wait()

    server_0, server_1 = _make_shared_stats()
    llm = _make_reservation_llm(3, shared_stats=server_0, add_request_async=gated_add)

    # 1. Exact cap n=3 handoff.
    release.set()
    res = llm.reserve_admission(3)
    assert res is not None and server_1.get_num_requests() == 3
    req = _make_engine_request("p-ok", 3)
    await llm.add_request("p-ok", req, req.params, admission_reservation=res)
    assert (res.remaining, llm.output_processor.get_num_unfinished_requests()) == (0, 3)
    await llm.abort("p-ok", internal=True)
    assert server_1.get_num_requests() == 0

    # 2. Cancellation during core submission aborts all children.
    started.clear()
    release.clear()
    res2 = llm.reserve_admission(3)
    assert res2 is not None
    req2 = _make_engine_request("p-cancel", 3)
    task = asyncio.create_task(
        llm.add_request("p-cancel", req2, req2.params, admission_reservation=res2)
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    res2.release()
    assert (
        llm.output_processor.num_reserved_requests,
        llm.output_processor.get_num_unfinished_requests(),
        server_1.get_num_requests(),
    ) == (0, 0, 0)

    # 3. Failure registering child 1 cleans up child 0 and remaining 2 slots.
    orig_add = llm.output_processor.add_request
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("boom on child 1")
        return orig_add(*args, **kwargs)

    monkeypatch.setattr(llm.output_processor, "add_request", fail_second)
    res3 = llm.reserve_admission(3)
    assert res3 is not None
    req3 = _make_engine_request("p-fail", 3)
    with res3, pytest.raises(RuntimeError, match="boom on child 1"):
        await llm.add_request("p-fail", req3, req3.params, admission_reservation=res3)
    assert (
        res3.remaining,
        llm.output_processor.num_reserved_requests,
        llm.output_processor.get_num_unfinished_requests(),
        server_1.get_num_requests(),
    ) == (0, 0, 0, 0)


@pytest.mark.asyncio
async def test_admission_releasing_stream_and_no_async_llm_cycle():
    llm = _make_reservation_llm(4)
    op = llm.output_processor

    # Exhaustion, error, unstarted aclose, and GC finalizer all release.
    async def gen_ok():
        yield "a"

    async def gen_err():
        raise RuntimeError("boom")
        yield "never"

    res1 = llm.reserve_admission(1)
    assert res1 is not None
    assert [x async for x in AdmissionReleasingStream(gen_ok(), res1)] == ["a"]
    assert res1.remaining == 0

    res2 = llm.reserve_admission(1)
    assert res2 is not None
    with pytest.raises(RuntimeError, match="boom"):
        await anext(AdmissionReleasingStream(gen_err(), res2))
    assert res2.remaining == 0

    res3 = llm.reserve_admission(1)
    assert res3 is not None
    await AdmissionReleasingStream(gen_ok(), res3).aclose()
    assert res3.remaining == 0

    # Concurrent anext() / aclose() guards must not release prematurely.
    entered, proceed = asyncio.Event(), asyncio.Event()

    async def gen_slow():
        try:
            entered.set()
            await proceed.wait()
            yield "ok"
        finally:
            entered.set()
            await proceed.wait()

    res4 = llm.reserve_admission(1)
    assert res4 is not None
    stream4 = AdmissionReleasingStream(gen_slow(), res4)
    t_next = asyncio.create_task(anext(stream4))
    await asyncio.wait_for(entered.wait(), timeout=5)
    with pytest.raises(RuntimeError, match="already running"):
        await stream4.aclose()
    with pytest.raises(RuntimeError, match="already running"):
        await anext(stream4)
    assert res4.remaining == 1

    proceed.set()
    assert await asyncio.wait_for(t_next, timeout=5) == "ok"

    entered.clear()
    proceed.clear()
    t_close = asyncio.create_task(stream4.aclose())
    await asyncio.wait_for(entered.wait(), timeout=5)
    with pytest.raises(RuntimeError, match="already running"):
        await stream4.aclose()
    assert not t_close.done() and res4.remaining == 1
    proceed.set()
    await asyncio.wait_for(t_close, timeout=5)
    assert res4.remaining == 0

    # Invalid asend/athrow and caught athrow must keep open reservation;
    # GeneratorExit must release it.
    async def gen_catch():
        try:
            yield "first"
        except ValueError:
            yield "recovered"

    res4b = llm.reserve_admission(1)
    assert res4b is not None
    stream4b = AdmissionReleasingStream(gen_catch(), res4b)
    from typing import Any

    bad_send: Any = 1
    bad_exc: Any = 123
    with pytest.raises(TypeError):
        await stream4b.asend(bad_send)
    with pytest.raises(TypeError):
        await stream4b.athrow(bad_exc)
    with pytest.raises(TypeError):
        await stream4b.athrow(ValueError("x"), "extra", None)
    assert res4b.remaining == 1
    assert await anext(stream4b) == "first"
    assert await stream4b.athrow(ValueError("soft")) == "recovered"
    assert res4b.remaining == 1
    with pytest.raises(GeneratorExit):
        await stream4b.athrow(GeneratorExit)
    assert res4b.remaining == 0

    # Uniterated stream GC finalizer releases on the event loop; reservation
    # does not create a reference cycle with AsyncLLM.
    res5 = llm.reserve_admission(1)
    assert res5 is not None
    s5 = AdmissionReleasingStream(gen_ok(), res5)
    del s5
    gc.collect()
    await asyncio.sleep(0)
    assert res5.remaining == 0 and op.num_reserved_requests == 0

    res6 = llm.reserve_admission(1)
    assert res6 is not None
    llm_ref = weakref.ref(llm)
    del llm
    gc.collect()
    assert llm_ref() is None
    res6.release()
    assert op.num_reserved_requests == 0
