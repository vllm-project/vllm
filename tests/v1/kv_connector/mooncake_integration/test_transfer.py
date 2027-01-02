# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check one cold P/D request on otherwise idle Mooncake servers."""

import os
import time

from tests.v1.kv_connector.pd_test_utils import (
    PROMPT_SOURCES,
    complete,
    fetch_metrics,
    metrics_delta,
)

BYTES = "vllm:mooncake_bytes_transferred_sum"
FAILURES = (
    "vllm:mooncake_num_failed_transfers_total",
    "vllm:mooncake_num_failed_recvs_total",
)


def test_cold_transfer():
    """A cold dense prompt without speculative decoding needs no local tail."""
    mode = os.environ["MOONCAKE_MODE"]
    prefill = f"http://localhost:{os.environ['PREFILL_PORT']}"
    decode = f"http://localhost:{os.environ['DECODE_PORT']}"
    proxy = f"http://localhost:{os.environ['PROXY_PORT']}"
    prompt = (
        "Station codes:\nOslo: 7183\n"
        + "".join(f"Station {i}: {137 * i + 42}\n" for i in range(32))
        + "Oslo:"
    )

    def check_request(url: str, source: str):
        p0 = fetch_metrics(prefill, BYTES, *FAILURES)
        d0 = fetch_metrics(decode, BYTES, *FAILURES)
        response = complete(
            url,
            os.environ["TEST_MODEL"],
            prompt,
            max_tokens=8,
            ignore_eos=True,
            return_token_ids=True,
        )
        choice = response["choices"][0]
        assert choice["finish_reason"] == "length"
        assert len(choice["token_ids"]) == 8
        prompt_len = len(choice["prompt_token_ids"])
        assert prompt_len > 0

        # The two engines publish stats independently of the response.
        # Once D has accounted for this prompt, a wrong source is conclusive.
        deadline = time.monotonic() + 15
        while True:
            p = metrics_delta(p0, fetch_metrics(prefill, BYTES, *FAILURES))
            d = metrics_delta(d0, fetch_metrics(decode, BYTES, *FAILURES))
            for name in FAILURES:
                assert p[name] == d[name] == 0, f"Mooncake failure: P={p} D={d}"
            total = sum(d[key] for key in PROMPT_SOURCES)
            if total >= prompt_len:
                assert total == d[source] == prompt_len, (
                    f"Expected {prompt_len} tokens from {source} on D: {d}"
                )
                transferred = (d if mode == "pull" else p)[BYTES]
                if source == "local_compute":
                    assert transferred == 0
                    break
                if transferred > 0:
                    break
            assert time.monotonic() < deadline, f"Missing {mode} metrics: P={p} D={d}"
            time.sleep(0.2)

        print(f"Mooncake {mode} {url} deltas: P={p} D={d}")
        return choice

    local = check_request(decode, "local_compute")
    remote = check_request(proxy, "external_kv_transfer")
    assert remote["prompt_token_ids"] == local["prompt_token_ids"]
    assert remote["token_ids"] == local["token_ids"]
