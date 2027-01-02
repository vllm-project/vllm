# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Protocol-only local fixture; it is not GPU performance evidence."""

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

from benchmarks.adaptive_prefill.compare import compare
from benchmarks.adaptive_prefill.serve import run
from benchmarks.adaptive_prefill.simulate import probe_after_drain


class Handler(BaseHTTPRequestHandler):
    mode = "single"
    release_stall = threading.Event()

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        if self.mode == "truncated":
            return
        if self.mode == "stall_long" and len(payload["prompt"]) == 8:
            self.release_stall.wait(5)
            return
        count = payload["max_tokens"]
        chunks = [count] if self.mode == "multi" else [1] * count
        for n in chunks:
            data: dict[str, Any] = {
                "choices": [
                    {
                        "text": "x" * n,
                        "logprobs": {"tokens": ["x"] * n},
                        "token_ids": (
                            [17] * n if payload.get("return_token_ids") else None
                        ),
                        "finish_reason": None,
                    }
                ]
            }
            self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
        data = {
            "choices": [{"text": "", "finish_reason": "length"}],
            "usage": {"completion_tokens": count},
        }
        self.wfile.write(
            ("data: " + json.dumps(data) + "\n\ndata: [DONE]\n\n").encode()
        )


class TestAfterDrainProbe(unittest.TestCase):
    def test_context_cost_mismatch(self):
        for divisor, expected_grant, expected_estimate, expected_cost in (
            (4096, 732, 39.98, 22.46),
            (8192, 1316, 39.98, 39.98),
            (32768, 2048, 31.46, 61.94),
        ):
            with self.subTest(device_context_divisor=divisor):
                result = probe_after_drain(divisor)
                self.assertEqual(result["fresh_prefill_tokens"], expected_grant)
                self.assertEqual(result["estimated_ms"], expected_estimate)
                self.assertEqual(result["synthetic_ms"], expected_cost)


class TestStreamingBenchmark(unittest.TestCase):
    def setUp(self):
        Handler.mode = "single"
        Handler.release_stall.clear()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.args = SimpleNamespace(
            url=f"http://127.0.0.1:{self.server.server_port}",
            model="fixture",
            label="protocol-test-not-gpu",
            seed=1,
            vocab_size=100,
            long_tokens=8,
            short_tokens=4,
            long_output=2,
            short_output=3,
            long_requests=1,
            short_requests=2,
            long_interval=0.0,
            short_interval=0.0,
            short_delay=0.0,
            warmup_requests=0,
            warmup_long_requests=0,
            timeout=5,
            output="unused",
        )

    def tearDown(self):
        Handler.release_stall.set()
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def test_single_token_chunks_and_compare(self):
        result = asyncio.run(run(self.args))
        self.assertEqual(result["failures"], 0)
        self.assertIsNotNone(result["decode_token_gap_p99_ms"])
        self.assertTrue(result["all_long_requests_completed"])
        comparison = compare(result, result)
        self.assertIsNotNone(comparison["long_stream_event_gap_p99_ms"]["baseline"])
        self.assertEqual(comparison["output_tokens_per_s"]["change_percent"], 0)
        for kind in ("short", "long"):
            durations = [
                row["duration_ms"] for row in result["requests"] if row["kind"] == kind
            ]
            self.assertEqual(
                comparison[f"{kind}_completion_p95_ms"]["baseline"], max(durations)
            )
        changed_rows = [row.copy() for row in result["requests"]]
        changed_rows[1]["output_token_ids"] = [18, 17, 17]
        changed_rows[2].pop("output_token_ids")
        diagnostic = compare(result, {**result, "requests": changed_rows})
        short_ids = diagnostic["token_id_mismatch"]["short"]
        self.assertEqual(short_ids["mismatch_rate"], 1 / 3)
        self.assertEqual(short_ids["unavailable_requests"], 1)
        changed_rows[0]["output_tokens"] -= 1
        with self.assertRaisesRegex(
            ValueError, "output token counts or finish reasons"
        ):
            compare(result, {**result, "requests": changed_rows})
        with self.assertRaisesRegex(ValueError, "Invalid request ID"):
            compare(
                result, {**result, "requests": [changed_rows[0]] * len(changed_rows)}
            )

    def test_multitoken_chunks_are_not_token_latency(self):
        Handler.mode = "multi"
        result = asyncio.run(run(self.args))
        self.assertIsNone(result["decode_token_gap_p99_ms"])

    def test_workload_deadline_preserves_completed_requests(self):
        Handler.mode = "stall_long"
        self.args.timeout = 1
        result = asyncio.run(run(self.args))
        self.assertEqual(result["failures"], 1)
        self.assertFalse(result["all_long_requests_completed"])
        self.assertIsNone(result["output_tokens_per_s"])
        self.assertIsNotNone(result["short_ttft_p95_ms"])
        self.assertEqual(result["requests"][0]["error"], "Workload deadline reached")
        self.assertEqual(
            [row["output_tokens"] for row in result["requests"][1:]], [3, 3]
        )
        with self.assertRaises(ValueError):
            compare(result, result)

    def test_truncated_stream_fails_closed(self):
        Handler.mode = "truncated"
        result = asyncio.run(run(self.args))
        self.assertEqual(result["failures"], 3)
        with self.assertRaises(ValueError):
            compare(result, result)


if __name__ == "__main__":
    unittest.main()
