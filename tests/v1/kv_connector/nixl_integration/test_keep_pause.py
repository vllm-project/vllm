# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""P/D with NixlConnector across a keep pause.

A trainer pauses every server with mode="keep" to swap weights. The decode is
generating, and a request queued on it has its KV on the prefill or already
loaded.
"""

import json
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager

from tests.models.utils import check_logprobs_close
from tests.utils import RemoteOpenAIServer
from tests.v1.kv_connector.nixl_integration.test_checkpoint_restore import (
    MODEL,
    PROMPT,
    _metric,
    _output,
    _post,
)
from vllm.utils.network_utils import get_open_port

LEASE = 12
# Tokens of the request that is generating when the pause arrives.
LONG = 1024


def _server(gpu: str, *args: str) -> RemoteOpenAIServer:
    kv_transfer_config = {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"kv_lease_duration": LEASE},
    }
    return RemoteOpenAIServer(
        MODEL,
        [
            "--enforce-eager",
            "--gpu-memory-utilization",
            "0.2",
            "--max-model-len",
            "8192",
            "--kv-transfer-config",
            json.dumps(kv_transfer_config),
            *args,
        ],
        env_dict={
            "CUDA_VISIBLE_DEVICES": gpu,
            "VLLM_NIXL_SIDE_CHANNEL_PORT": str(get_open_port()),
            "VLLM_SERVER_DEV_MODE": "1",
        },
        max_wait_seconds=1200,
    )


def _wait_for(server: RemoteOpenAIServer, name: str, value: float) -> None:
    deadline = time.monotonic() + 60
    while _metric(server, name) < value:
        assert time.monotonic() < deadline, f"{name} did not reach {value}"
        time.sleep(0.1)


def _body(i: int) -> dict:
    return {
        "model": MODEL,
        "prompt": f"{i}. {PROMPT}",
        "temperature": 0,
        "max_tokens": 16,
        "logprobs": 5,
    }


def _prefill(prefill: RemoteOpenAIServer, body: dict) -> dict:
    """Run the prefill, which then holds the KV for a decode to read."""
    params = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    prefilled = _post(
        prefill.url_for("v1", "completions"),
        {**body, "max_tokens": 1, "kv_transfer_params": params},
    ).json()
    return {**body, "kv_transfer_params": prefilled["kv_transfer_params"]}


@contextmanager
def _busy_decode(
    *decode_args: str,
) -> Iterator[
    tuple[RemoteOpenAIServer, RemoteOpenAIServer, ThreadPoolExecutor, Future]
]:
    """Yield a prefill, a decode whose only slot is generating, a pool to send
    requests from and the generating request."""
    servers: list[RemoteOpenAIServer] = []
    pool = ThreadPoolExecutor(max_workers=2)
    try:
        servers.append(_server("0"))
        # One running request fills the decode, so the next one queues.
        servers.append(_server("1", "--max-num-seqs", "1", *decode_args))
        prefill, decode = servers
        completions = decode.url_for("v1", "completions")
        # The first P/D request makes the decode handshake with the prefill.
        _post(completions, _prefill(prefill, _body(0)))
        long_body = {**_body(2), "max_tokens": LONG, "ignore_eos": True}
        generating = pool.submit(_post, completions, long_body)
        _wait_for(decode, "vllm:num_requests_running", 1)
        yield prefill, decode, pool, generating
    finally:
        # Each server's own shutdown would wait on the other's GPU memory.
        RemoteOpenAIServer.shutdown_many(servers)
        pool.shutdown()


def _resume_and_check(
    prefill: RemoteOpenAIServer,
    decode: RemoteOpenAIServer,
    generating: Future,
    decoding: Future,
) -> None:
    """Both requests complete after the resume, the P/D one like prefill alone."""
    for server in (prefill, decode):
        _post(server.url_for("resume"))
    generated = generating.result(timeout=300).json()
    assert generated["usage"]["completion_tokens"] == LONG
    expected = _post(prefill.url_for("v1", "completions"), _body(1)).json()
    check_logprobs_close(
        outputs_0_lst=[_output(expected)],
        outputs_1_lst=[_output(decoding.result(timeout=300).json())],
        name_0="prefill",
        name_1="p/d",
    )


def test_keep_pause_outlasts_kv_lease():
    with _busy_decode() as (prefill, decode, pool, generating):
        transfers = _metric(decode, "vllm:nixl_bytes_transferred_count")
        failed = _metric(decode, "vllm:nixl_num_failed_transfers_total")
        # The busy decode queues the request; the prefill holds its KV.
        completions = decode.url_for("v1", "completions")
        decoding = pool.submit(_post, completions, _prefill(prefill, _body(1)))
        _wait_for(decode, "vllm:num_requests_waiting", 1)

        start = time.monotonic()
        for server in (decode, prefill):
            _post(server.url_for("pause") + "?mode=keep&clear_cache=false")
        pause_seconds = time.monotonic() - start

        while time.monotonic() < start + 2 * LEASE:
            assert _metric(prefill, "vllm:nixl_num_kv_expired_reqs_total") == 0
            time.sleep(0.5)
        # Neither pause waited for a request to finish or a lease to run out.
        assert pause_seconds < LEASE / 2
        assert not generating.done() and not decoding.done()

        _resume_and_check(prefill, decode, generating, decoding)
        assert _metric(decode, "vllm:nixl_bytes_transferred_count") > transfers
        assert _metric(decode, "vllm:nixl_num_failed_transfers_total") == failed


def test_keep_pause_clearing_cache_releases_queued_kv():
    with _busy_decode() as (prefill, decode, pool, generating):
        transfers = _metric(decode, "vllm:nixl_bytes_transferred_count")
        completions = decode.url_for("v1", "completions")
        decoding = pool.submit(_post, completions, _prefill(prefill, _body(1)))
        _wait_for(decode, "vllm:num_requests_waiting", 1)

        start = time.monotonic()
        for server in (decode, prefill):
            _post(server.url_for("pause") + "?mode=keep&clear_cache=true")
        # The decode released the KV of its queued request, so the prefill's
        # pause did not wait for the lease to run out.
        assert time.monotonic() - start < LEASE / 2
        assert _metric(prefill, "vllm:nixl_num_kv_expired_reqs_total") == 0
        assert not generating.done() and not decoding.done()

        _resume_and_check(prefill, decode, generating, decoding)
        # The decode computed the prompt instead of reading the KV.
        assert _metric(decode, "vllm:nixl_bytes_transferred_count") == transfers


def test_keep_pause_clearing_cache_drops_loaded_kv():
    # The cap lets a queued request load its KV while the decode is full.
    with _busy_decode("--max-num-inflight-kv-loads", "1") as (
        prefill,
        decode,
        pool,
        generating,
    ):
        transfers = _metric(decode, "vllm:nixl_bytes_transferred_count")
        completions = decode.url_for("v1", "completions")
        decoding = pool.submit(_post, completions, _prefill(prefill, _body(1)))
        _wait_for(decode, "vllm:nixl_bytes_transferred_count", transfers + 1)
        loaded = _metric(decode, "vllm:nixl_bytes_transferred_count")

        for server in (decode, prefill):
            _post(server.url_for("pause") + "?mode=keep&clear_cache=true")
        assert not generating.done() and not decoding.done()

        _resume_and_check(prefill, decode, generating, decoding)
        # The decode recomputed the prompt instead of reading the KV again.
        assert _metric(decode, "vllm:nixl_bytes_transferred_count") == loaded
