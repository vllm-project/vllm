# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for client-processed multimodal tensors loaded from S3 and Azure Blob."""

import asyncio
import gc
import hashlib
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pytest
import torch
from azure.core.exceptions import HttpResponseError
from botocore.exceptions import ClientError
from safetensors.torch import save as save_safetensors

from vllm.config.mm_tensor_refs import MMTensorRefsConfig
from vllm.exceptions import RetryableRequestError
from vllm.multimodal import azure_transport, s3_transport
from vllm.multimodal.azure_transport import AzureBlobMMReader, AzureBlobMMReference
from vllm.multimodal.s3_transport import S3MMReader, S3MMReference
from vllm.multimodal.tensor_transport import (
    MMTensorMemoryBudget,
    MMTensorReadSlots,
    MMTensorTransportError,
    MultiStoreMMReader,
    ObjectStorageMMReference,
    ReleasingStream,
    run_in_read_slot,
    run_in_read_slots,
    validate_mm_tensor_request_size,
)
from vllm.utils.import_utils import PlaceholderModule

pytestmark = pytest.mark.cpu_test

URI = "s3://tensor-bucket/tenant/mm/request/image-0"
AZURE_URI = "az://tensor-container/tenant/mm/request/image-0"


class FakeBody(io.BytesIO):
    def __init__(self, payload: bytes):
        super().__init__(payload)
        self.read_sizes: list[int | None] = []

    def read(self, size: int | None = -1) -> bytes:
        self.read_sizes.append(size)
        return super().read(size)


class FakeS3Client:
    def __init__(
        self,
        payload: bytes | None,
        content_length: int | None = None,
        error: Exception | None = None,
    ):
        self.body = None if payload is None else FakeBody(payload)
        self.content_length = content_length
        self.error = error
        self.calls: list[dict[str, str]] = []

    def get_object(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return {"Body": self.body, "ContentLength": self.content_length}


class FakeAzureStream:
    def __init__(
        self,
        payload: bytes,
        size: int | None,
        chunk_error: Exception | None = None,
    ):
        self._payload = payload
        self._chunk_error = chunk_error
        self.properties = type("_Props", (), {"size": size})()
        self.closed = False

    def chunks(self):
        step = max(1, len(self._payload) // 2)
        for i in range(0, len(self._payload), step):
            if i > 0 and self._chunk_error is not None:
                raise self._chunk_error
            yield self._payload[i : i + step]
        if self._chunk_error is not None:
            raise self._chunk_error

    def close(self):
        self.closed = True


class FakeAzureBlobServiceClient:
    def __init__(
        self,
        payload: bytes | None,
        content_length: int | None = None,
        error: Exception | None = None,
        chunk_error: Exception | None = None,
    ):
        self.stream = (
            None
            if payload is None
            else FakeAzureStream(payload, content_length, chunk_error=chunk_error)
        )
        self.error = error
        self.calls: list[dict[str, str]] = []
        self.download_kwargs: list[dict[str, int | None]] = []

    def get_blob_client(self, *, container: str, blob: str):
        self.calls.append({"container": container, "blob": blob})
        parent = self

        class _BlobClient:
            def download_blob(
                self,
                *,
                offset: int | None = None,
                length: int | None = None,
                max_concurrency: int = 1,
            ):
                parent.download_kwargs.append(
                    {
                        "offset": offset,
                        "length": length,
                        "max_concurrency": max_concurrency,
                    }
                )
                if parent.error is not None:
                    raise parent.error
                return parent.stream

        return _BlobClient()


def _tensors() -> dict[str, torch.Tensor]:
    return {
        "pixel_values": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "num_patches": torch.tensor([3], dtype=torch.int64),
    }


def _reference(
    payload: bytes,
    *,
    uri: str = URI,
    nbytes: int | None = None,
    digest: str | None = None,
    store: str = "s3",
) -> ObjectStorageMMReference:
    cls = S3MMReference if store == "s3" else AzureBlobMMReference
    default_uri = URI if store == "s3" else AZURE_URI
    return cls(
        uri=default_uri if uri is URI and store == "az" else uri,
        format="safetensors-v1",
        nbytes=len(payload) if nbytes is None else nbytes,
        digest=hashlib.sha256(payload).hexdigest() if digest is None else digest,
    )


CONFIG = MMTensorRefsConfig(
    s3_allowed_uri_prefix="s3://tensor-bucket/tenant/mm",
    max_object_bytes=1024**2,
    max_request_bytes=3 * 1024**2,
    max_reserved_bytes=6 * 1024**2,
)
AZURE_CONFIG = MMTensorRefsConfig(
    azure_allowed_uri_prefix="az://tensor-container/tenant/mm",
    max_object_bytes=1024**2,
    max_request_bytes=3 * 1024**2,
    max_reserved_bytes=6 * 1024**2,
)


def _reader(client=None, config=None, store: str = "s3"):
    if store == "s3":
        return S3MMReader(config or CONFIG, object() if client is None else client)
    return AzureBlobMMReader(
        config or AZURE_CONFIG, object() if client is None else client
    )


def _http_error(store: str, status: int) -> Exception:
    if store == "s3":
        code = "NoSuchKey" if status == 404 else "SlowDown"
        return ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
            "GetObject",
        )
    err = HttpResponseError(message=f"HTTP {status}")
    err.status_code = status
    return err


def _fake_client(store: str, payload=None, content_length=None, error=None):
    cls = FakeS3Client if store == "s3" else FakeAzureBlobServiceClient
    return cls(payload, content_length=content_length, error=error)


@pytest.mark.parametrize("store", ["s3", "az"])
def test_reader_reads_at_most_declared_size_and_decodes(store):
    expected = _tensors()
    payload = save_safetensors(expected)
    client = _fake_client(store, payload, content_length=len(payload))

    tensors = _reader(client, store=store).read(_reference(payload, store=store))

    if store == "s3":
        assert client.calls == [
            {"Bucket": "tensor-bucket", "Key": "tenant/mm/request/image-0"}
        ]
        assert client.body is not None and client.body.read_sizes == [len(payload) + 1]
        assert client.body.closed
    else:
        assert client.calls == [
            {"container": "tensor-container", "blob": "tenant/mm/request/image-0"}
        ]
        assert client.download_kwargs == [
            {"offset": 0, "length": len(payload) + 1, "max_concurrency": 1}
        ]
        assert client.stream is not None and client.stream.closed
    assert tensors.keys() == expected.keys()
    assert all(torch.equal(tensors[k], v) for k, v in expected.items())


@pytest.mark.parametrize("store", ["s3", "az"])
@pytest.mark.parametrize(
    "uri_template",
    [
        "{scheme}://other-bucket/tenant/mm/request/image-0",
        "{scheme}://{root}/other/request/image-0",
        "{scheme}://{root}/tenant/mm-elsewhere/image-0",
        "{scheme}://{root}/tenant/mm/../other/image-0",
        "https://{root}/tenant/mm/request/image-0",
    ],
)
def test_reference_outside_allowed_prefix_is_rejected(store, uri_template):
    root = "tensor-bucket" if store == "s3" else "tensor-container"
    uri = uri_template.format(scheme=store, root=root)
    with pytest.raises(
        ValueError, match="configured prefix|Invalid S3 URI|Invalid Azure Blob URI"
    ):
        _reader(store=store).validate(_reference(b"x", uri=uri, store=store))


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({}, "At least one of s3_allowed_uri_prefix or azure_allowed_uri_prefix"),
        ({"s3_allowed_uri_prefix": "tensor-bucket/mm"}, "s3_allowed_uri_prefix"),
        (
            {"azure_allowed_uri_prefix": "tensor-container/mm"},
            "azure_allowed_uri_prefix",
        ),
        (
            {"s3_allowed_uri_prefix": "s3://b/p", "max_reserved_bytes": 2**30},
            "at least twice max_request_bytes",
        ),
    ],
)
def test_config_rejects_bad_settings(fields, match):
    with pytest.raises(ValueError, match=match):
        MMTensorRefsConfig(**fields)


@pytest.mark.parametrize("store", ["s3", "az"])
def test_bucket_only_prefix_allows_any_key(store):
    root = "tensor-bucket" if store == "s3" else "tensor-container"
    key = "s3_allowed_uri_prefix" if store == "s3" else "azure_allowed_uri_prefix"
    config = MMTensorRefsConfig(**{key: f"{store}://{root}"})
    assert _reader(config=config, store=store).validate(
        _reference(b"x", store=store)
    ) == (root, "tenant/mm/request/image-0")


def test_reference_over_size_limit_is_rejected():
    with pytest.raises(ValueError, match="configured limit"):
        _reader().validate(_reference(b"x", nbytes=1024**2 + 1))


@pytest.mark.parametrize("store", ["s3", "az"])
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (404, MMTensorTransportError),
        (503, RetryableRequestError),
        (429, RetryableRequestError),
    ],
)
def test_reader_maps_store_errors_by_status(store, status, expected):
    client = _fake_client(store, error=_http_error(store, status))
    with pytest.raises(expected, match="Could not load"):
        _reader(client, store=store).read(_reference(b"x", store=store))


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (404, MMTensorTransportError),
        (503, RetryableRequestError),
        (429, RetryableRequestError),
    ],
)
def test_azure_reader_maps_http_errors_during_chunk_iteration(status, expected):
    """Range-request HTTP errors raised during chunks() match download_blob()."""
    payload = b"abcd"
    client = FakeAzureBlobServiceClient(
        payload,
        content_length=len(payload),
        chunk_error=_http_error("az", status),
    )
    ref = _reference(payload, store="az")
    with pytest.raises(expected) as excinfo:
        _reader(client, store="az").read(ref)

    assert str(excinfo.value) == f"Could not load multimodal tensor object '{ref.uri}'"
    assert client.stream is not None and client.stream.closed


def test_azure_transport_sizes_the_connection_pool(monkeypatch):
    """`max_concurrent_reads` must reach the HTTP pool, not only the read
    semaphore: azure-core silently ignores unknown transport keywords."""
    captured = {}

    class FakeServiceClient:
        @classmethod
        def from_connection_string(cls, connection_string, *, transport):
            captured["transport"] = transport
            return object()

    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "UseDevelopmentStorage=true")
    monkeypatch.setattr(azure_transport, "BlobServiceClient", FakeServiceClient)

    config = MMTensorRefsConfig(
        azure_allowed_uri_prefix="az://tensor-container/tenant/mm",
        max_concurrent_reads=32,
    )
    azure_transport._create_blob_service_client(config)

    transport = captured["transport"]
    transport.open()
    session = transport.session
    assert session is not None
    for scheme in ("http://", "https://"):
        adapter = session.get_adapter(scheme)
        assert adapter._pool_maxsize == 32
        assert adapter._pool_connections == 32


@pytest.mark.parametrize("store", ["s3", "az"])
@pytest.mark.parametrize(
    ("served", "content_length", "digest"),
    [
        ("missing", None, None),
        ("payload", None, None),
        ("payload", 1, None),
        ("short", "declared", None),
        ("long", "declared", None),
        ("payload", "declared", "0" * 64),
    ],
)
def test_reader_errors_dont_reveal_the_object(store, served, content_length, digest):
    """Missing and mismatched objects fail alike, without their size or status."""
    payload = save_safetensors(_tensors())
    body = {"payload": payload, "short": payload[:-1], "long": payload + b"x"}
    if served == "missing":
        client = _fake_client(store, error=_http_error(store, 404))
    else:
        length = len(payload) if content_length == "declared" else content_length
        client = _fake_client(store, body[served], content_length=length)

    ref = _reference(payload, digest=digest, store=store)
    with pytest.raises(MMTensorTransportError) as excinfo:
        _reader(client, store=store).read(ref)

    assert str(excinfo.value) == f"Could not load multimodal tensor object '{ref.uri}'"
    handle = client.body if store == "s3" else client.stream
    if handle is not None:
        assert handle.closed


@pytest.mark.parametrize("store", ["s3", "az"])
def test_reader_without_sdk_fails_at_startup_not_per_request(store, monkeypatch):
    """Without optional SDKs, a bad reference is still 400; only client init fails."""
    if store == "s3":
        monkeypatch.setattr(s3_transport, "boto3", PlaceholderModule("boto3_missing"))
        monkeypatch.setattr(
            s3_transport, "botocore", PlaceholderModule("botocore_missing")
        )
        bad_uri, cls, cfg = "s3://other-bucket/k", S3MMReader, CONFIG
    else:
        monkeypatch.setattr(
            azure_transport,
            "RequestsTransport",
            PlaceholderModule("azure_core_missing").placeholder_attr(
                "RequestsTransport"
            ),
        )
        monkeypatch.setattr(
            azure_transport,
            "BlobServiceClient",
            PlaceholderModule("azure_blob_missing").placeholder_attr(
                "BlobServiceClient"
            ),
        )
        bad_uri, cls, cfg = "az://other-container/k", AzureBlobMMReader, AZURE_CONFIG

    with pytest.raises(ValueError, match="configured prefix"):
        _reader(store=store).read(_reference(b"x", uri=bad_uri, store=store))
    with pytest.raises(ImportError):
        cls(cfg)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (b"not safetensors", "Could not decode"),
        (save_safetensors({}), "contains no tensors"),
    ],
)
def test_reader_rejects_bad_payload(payload, match):
    client = FakeS3Client(payload, content_length=len(payload))

    with pytest.raises(MMTensorTransportError, match=match):
        _reader(client).read(_reference(payload))


def test_multi_store_reader_dispatches_and_rejects_unconfigured_schemes():
    expected = _tensors()
    payload = save_safetensors(expected)
    s3_client = FakeS3Client(payload, content_length=len(payload))
    az_client = FakeAzureBlobServiceClient(payload, content_length=len(payload))

    router = MultiStoreMMReader(
        {"s3": _reader(s3_client, store="s3"), "az": _reader(az_client, store="az")}
    )
    assert router.read(_reference(payload, store="s3")).keys() == expected.keys()
    assert router.read(_reference(payload, store="az")).keys() == expected.keys()

    azure_only = MultiStoreMMReader({"az": _reader(az_client, store="az")})
    with pytest.raises(ValueError, match="Unsupported multimodal tensor URI scheme"):
        azure_only.validate(_reference(payload, store="s3"))


def test_request_size_limit_counts_every_reference():
    references = [_reference(b"x", nbytes=1024**2) for _ in range(3)]
    assert validate_mm_tensor_request_size(references, 3 * 1024**2) == 3 * 1024**2

    with pytest.raises(ValueError, match="in one request declare 4194304 bytes"):
        validate_mm_tensor_request_size([*references, references[0]], 3 * 1024**2)


@pytest.mark.asyncio
async def test_cancelled_read_keeps_its_slot_until_the_read_finishes():
    """A client disconnect cancels the request, but not the executor thread."""
    slots = asyncio.Semaphore(1)
    unblock = threading.Event()
    started: list[str] = []

    def blocked_read() -> str:
        started.append("first")
        unblock.wait(timeout=30)
        return "first"

    def next_read() -> str:
        started.append("second")
        return "second"

    first = asyncio.create_task(run_in_read_slot(slots, blocked_read))
    async with asyncio.timeout(10):
        while not started:
            await asyncio.sleep(0.01)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    # Still held by the cancelled read, before anyone else asks for it.
    assert slots.locked()

    second = asyncio.create_task(run_in_read_slot(slots, next_read))
    await asyncio.sleep(0)
    assert not second.done()
    assert started == ["first"]

    unblock.set()
    async with asyncio.timeout(10):
        assert await second == "second"
    assert started == ["first", "second"]


@pytest.mark.asyncio
async def test_memory_budget_waits_in_order_and_survives_cancellation():
    budget = MMTensorMemoryBudget(100)
    first = await budget.reserve(60)

    cancelled = asyncio.create_task(budget.reserve(50))
    queued = asyncio.create_task(budget.reserve(40))
    await asyncio.sleep(0)
    assert not cancelled.done() and not queued.done()

    # The waiter at the head leaves; the next one fits and gets its bytes.
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    second = await asyncio.wait_for(queued, timeout=10)
    assert budget.used_nbytes == 100

    first.release()
    second.release()
    assert budget.used_nbytes == 0
    with pytest.raises(ValueError, match="max_reserved_bytes"):
        await budget.reserve(101)


@pytest.mark.asyncio
async def test_reservation_outlives_a_cancelled_read():
    """The read thread keeps its bytes after the request lets go of them."""
    budget = MMTensorMemoryBudget(100)
    reservation = await budget.reserve(100)
    started = threading.Event()
    unblock = threading.Event()

    def blocked_read() -> bool:
        started.set()
        return unblock.wait(timeout=30)

    read = asyncio.create_task(
        run_in_read_slot(asyncio.Semaphore(1), blocked_read, reservation)
    )
    async with asyncio.timeout(10):
        while not started.is_set():
            await asyncio.sleep(0.01)
    read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await read
    reservation.release()
    assert budget.used_nbytes == 100

    unblock.set()
    async with asyncio.timeout(10):
        while budget.used_nbytes:
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("consume", ["fully", "partly_then_close", "never"])
async def test_releasing_stream_returns_its_reservation(consume):
    """Including a stream dropped unread, e.g. after an early disconnect."""
    budget = MMTensorMemoryBudget(10)
    reservation = await budget.reserve(10)

    async def chunks():
        yield "a"
        yield "b"

    stream = ReleasingStream(chunks(), [reservation])
    if consume == "fully":
        assert [chunk async for chunk in stream] == ["a", "b"]
    elif consume == "partly_then_close":
        assert await anext(stream) == "a"
        await stream.aclose()
    else:
        del stream
        gc.collect()

    async with asyncio.timeout(10):
        while budget.used_nbytes:
            await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_reads_run_on_the_given_executor():
    with ThreadPoolExecutor(1, thread_name_prefix="test-read") as executor:
        name = await run_in_read_slot(
            asyncio.Semaphore(1),
            lambda: threading.current_thread().name,
            executor=executor,
        )
    assert name.startswith("test-read")


@pytest.mark.asyncio
async def test_extra_reads_dont_queue_ahead_of_other_requests():
    """A request with many objects takes free slots only. Once another
    request waits, that request gets the next free slot."""
    slots = MMTensorReadSlots(2)
    started: list[str] = []
    unblock = {name: threading.Event() for name in ("a0", "a1", "a2", "b")}

    def read(name: str) -> str:
        started.append(name)
        unblock[name].wait(timeout=30)
        return name

    many = asyncio.create_task(
        run_in_read_slots(slots, [partial(read, f"a{i}") for i in range(3)])
    )
    async with asyncio.timeout(10):
        while len(started) < 2:
            await asyncio.sleep(0.01)
    one = asyncio.create_task(run_in_read_slot(slots, partial(read, "b")))
    await asyncio.sleep(0)
    assert len(started) == 2

    unblock["a0"].set()
    async with asyncio.timeout(10):
        while len(started) < 3:
            await asyncio.sleep(0.01)
    assert set(started[:2]) == {"a0", "a1"}
    assert started[2] == "b"

    for event in unblock.values():
        event.set()
    async with asyncio.timeout(10):
        assert await many == ["a0", "a1", "a2"]
        assert await one == "b"


@pytest.mark.asyncio
async def test_extra_reads_take_slots_other_requests_free():
    """A request whose own read is slow still starts its next read when
    another request frees a slot."""
    slots = MMTensorReadSlots(2)
    started: list[str] = []
    unblock = {name: threading.Event() for name in ("a0", "a1", "b")}

    def read(name: str) -> str:
        started.append(name)
        unblock[name].wait(timeout=30)
        return name

    other = asyncio.create_task(run_in_read_slot(slots, partial(read, "b")))
    many = asyncio.create_task(
        run_in_read_slots(slots, [partial(read, "a0"), partial(read, "a1")])
    )
    async with asyncio.timeout(10):
        while len(started) < 2:
            await asyncio.sleep(0.01)

    unblock["b"].set()
    async with asyncio.timeout(10):
        assert await other == "b"
        while "a1" not in started:
            await asyncio.sleep(0.01)

    unblock["a0"].set()
    unblock["a1"].set()
    async with asyncio.timeout(10):
        assert await many == ["a0", "a1"]


@pytest.mark.asyncio
async def test_failed_read_stops_later_reads_and_waits_for_started_ones():
    slots = MMTensorReadSlots(2)
    started: list[int] = []
    unblock = threading.Event()

    def read(i: int) -> int:
        started.append(i)
        if i == 0:
            unblock.wait(timeout=30)
        if i == 1:
            raise MMTensorTransportError("object 1")
        return i

    request = asyncio.create_task(
        run_in_read_slots(slots, [partial(read, i) for i in range(3)])
    )
    async with asyncio.timeout(10):
        while len(started) < 2 or slots.locked():
            await asyncio.sleep(0.01)
    done, _ = await asyncio.wait({request}, timeout=0.1)
    assert not done

    unblock.set()
    async with asyncio.timeout(10):
        with pytest.raises(MMTensorTransportError, match="object 1"):
            await request
    assert sorted(started) == [0, 1]


@pytest.mark.asyncio
async def test_cancelled_requests_keep_slots_and_bytes_until_started_reads_end():
    """Started reads keep their slot and the request's reservation, and
    reads that haven't started never start."""
    budget = MMTensorMemoryBudget(100)
    reservation = await budget.reserve(100)
    slots = MMTensorReadSlots(2)
    started: list[str] = []
    unblock = threading.Event()

    def read(name: str) -> str:
        started.append(name)
        unblock.wait(timeout=30)
        return name

    many = asyncio.create_task(
        run_in_read_slots(
            slots, [partial(read, f"a{i}") for i in range(2)], reservation
        )
    )
    async with asyncio.timeout(10):
        while len(started) < 2:
            await asyncio.sleep(0.01)
    queued = asyncio.create_task(
        run_in_read_slots(slots, [partial(read, f"b{i}") for i in range(2)])
    )
    await asyncio.sleep(0)
    for request in (many, queued):
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    reservation.release()
    assert slots.locked()
    assert budget.used_nbytes == 100

    unblock.set()
    async with asyncio.timeout(10):
        assert await run_in_read_slot(slots, lambda: "next") == "next"
        while budget.used_nbytes:
            await asyncio.sleep(0.01)
    assert sorted(started) == ["a0", "a1"]
