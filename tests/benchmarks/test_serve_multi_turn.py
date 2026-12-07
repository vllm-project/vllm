# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-turn mode of `vllm bench serve` (`--multi-turn`).

The benchmark runs are driven against a stub OpenAI chat server: no GPU or
model.
"""

import asyncio
import json
import time
from collections.abc import Collection
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from transformers import AutoTokenizer

from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.datasets.multi_turn import (
    Conversation,
    ConversationTurn,
    generate_random_conversations,
)
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput
from vllm.benchmarks.lib.multi_turn import (
    ConversationResult,
    calculate_multi_turn_metrics,
    validate_multi_turn_args,
)
from vllm.benchmarks.serve import TaskType, add_cli_args, benchmark
from vllm.utils.argparse_utils import FlexibleArgumentParser

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("openai-community/gpt2")


def _conversations(num_conversations: int, num_turns: int) -> list[Conversation]:
    return [
        Conversation(
            conversation_id=f"conv-{c}",
            turns=[
                ConversationTurn(
                    user_message=f"c{c}-t{t}", user_message_len=1, expected_output_len=4
                )
                for t in range(num_turns)
            ],
        )
        for c in range(num_conversations)
    ]


async def _run(
    conversations: list[Conversation],
    fail: Collection[str] = (),
    max_concurrency: int | None = None,
    delay_ms: float = 0.0,
    response_delay_s: float = 0.0,
    custom_replies: dict[str, tuple[list[dict], bool]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run multi-turn mode against a stub server.

    Returns the benchmark result and, per request received, its request id,
    session header, body and receive time. Requests whose id is in `fail`
    get HTTP 500. Each reply is "reply:<request id>" and the reported prompt
    tokens equal 10 * len(messages). `custom_replies` maps a request id to
    the SSE chunks to stream instead and whether to end with `[DONE]`.
    """
    custom_replies = custom_replies or {}
    received: list[dict[str, Any]] = []

    async def chat(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        request_id = request.headers["x-request-id"]
        received.append(
            {
                "id": request_id,
                "session": request.headers.get("X-Session-ID"),
                "body": body,
                "time": time.perf_counter(),
            }
        )
        if request_id in fail:
            return web.Response(status=500, text="boom")
        await asyncio.sleep(response_delay_s)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        chunks, send_done = custom_replies.get(
            request_id,
            (
                [
                    {"choices": [{"delta": {"content": "reply:"}}]},
                    {"choices": [{"delta": {"content": request_id}}]},
                    {
                        "usage": {
                            "prompt_tokens": 10 * len(body["messages"]),
                            "completion_tokens": 2,
                        }
                    },
                ],
                True,
            ),
        )
        for chunk in chunks:
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        if send_done:
            await response.write(b"data: [DONE]\n\n")
        return response

    app = web.Application()
    app.router.add_post("/v1/chat/completions", chat)
    async with TestServer(app) as server:
        base_url = str(server.make_url("")).rstrip("/")
        result = await benchmark(
            task_type=TaskType.GENERATION,
            endpoint_type="openai-chat",
            api_url=f"{base_url}/v1/chat/completions",
            base_url=base_url,
            model_id="stub",
            model_name="stub",
            tokenizer=None,
            input_requests=[
                SampleRequest(
                    prompt=c.turns[0].user_message,
                    prompt_len=1,
                    expected_output_len=4,
                )
                for c in conversations
            ],
            logprobs=None,
            request_rate=float("inf"),
            burstiness=1.0,
            disable_tqdm=True,
            num_warmups=0,
            profile=False,
            selected_percentile_metrics=["ttft", "tpot", "itl", "e2el"],
            selected_percentiles=[99.0],
            ignore_eos=False,
            goodput_config_dict={},
            max_concurrency=max_concurrency,
            lora_modules=None,
            extra_headers=None,
            extra_body={"temperature": 0},
            ready_check_timeout_sec=0,
            conversations=conversations,
            multi_turn_delay_ms=delay_ms,
        )
    return result, received


def test_each_turn_sends_history_with_server_replies():
    result, received = asyncio.run(_run(_conversations(2, 3), max_concurrency=2))

    assert len(received) == 6
    for req in received:
        conv_id, turn = req["id"].rsplit("-turn", 1)
        turn_idx = int(turn)
        expected = []
        for t in range(turn_idx + 1):
            expected.append({"role": "user", "content": f"c{conv_id[-1]}-t{t}"})
            if t < turn_idx:
                expected.append(
                    {"role": "assistant", "content": f"reply:{conv_id}-turn{t}"}
                )
        assert req["body"]["messages"] == expected
        assert req["session"] == conv_id
        # Reply length is pinned per turn; --extra-body is still applied.
        assert req["body"]["min_tokens"] == 4
        assert req["body"]["max_completion_tokens"] == 4
        assert req["body"]["temperature"] == 0

    per_turn = result["multi_turn"]["per_turn"]
    assert [t["completed"] for t in per_turn] == [2, 2, 2]
    # Server-reported prompt tokens grow with the history: 1, 3, 5 messages.
    assert [t["mean_input_tokens"] for t in per_turn] == [10.0, 30.0, 50.0]
    conv = result["multi_turn"]["conversations"]
    assert conv["completed_conversations"] == 2
    assert conv["turns_completed"] == 6
    assert result["completed"] == 6
    assert result["turn_indices"] == [1, 2, 3, 1, 2, 3]


def test_failed_turn_stops_its_conversation():
    result, received = asyncio.run(
        _run(_conversations(2, 3), fail={"conv-0-turn1"}, max_concurrency=2)
    )

    ids = sorted(r["id"] for r in received)
    assert ids == [
        "conv-0-turn0",
        "conv-0-turn1",
        "conv-1-turn0",
        "conv-1-turn1",
        "conv-1-turn2",
    ]
    per_turn = result["multi_turn"]["per_turn"]
    assert [(t["completed"], t["failed"], t["skipped"]) for t in per_turn] == [
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
    ]
    conv = result["multi_turn"]["conversations"]
    assert conv["completed_conversations"] == 1
    assert conv["failed_conversations"] == 1
    assert conv["turns_skipped"] == 1
    assert result["failed"] == 1
    failed = result["conversation_details"][0]
    assert failed["failed_turn"] == 2 and failed["turns_sent"] == 2


_USAGE = {"usage": {"prompt_tokens": 10, "completion_tokens": 2}}


@pytest.mark.parametrize(
    ("chunks", "send_done", "error"),
    [
        # Truncated: the connection closes without the usage chunk or [DONE].
        ([{"choices": [{"delta": {"content": "partial"}}]}], False, "truncated"),
        (
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call-0",
                                        "type": "function",
                                        "function": {"name": "f", "arguments": "{}"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                _USAGE,
            ],
            True,
            "tool calls",
        ),
        (
            [{"choices": [{"delta": {"reasoning": "thinking"}}]}, _USAGE],
            True,
            "no text content",
        ),
    ],
    ids=["truncated", "tool-calls", "reasoning-only"],
)
def test_unreplayable_reply_fails_turn_and_stops_conversation(chunks, send_done, error):
    result, received = asyncio.run(
        _run(
            _conversations(2, 3),
            max_concurrency=2,
            custom_replies={"conv-0-turn0": (chunks, send_done)},
        )
    )

    # conv-0 stops at the bad reply instead of sending it as history.
    assert sorted(r["id"] for r in received) == [
        "conv-0-turn0",
        "conv-1-turn0",
        "conv-1-turn1",
        "conv-1-turn2",
    ]
    conv = result["multi_turn"]["conversations"]
    assert conv["completed_conversations"] == 1
    assert conv["turns_skipped"] == 2
    assert result["failed"] == 1
    assert error in result["errors"][0]
    assert result["conversation_details"][0]["failed_turn"] == 1


def test_conversation_duration_includes_queue_wait():
    response_delay_s = 0.3
    result, _ = asyncio.run(
        _run(
            _conversations(2, 1),
            max_concurrency=1,
            response_delay_s=response_delay_s,
        )
    )

    # Both conversations start at once; the second one waits for the only
    # slot, and that wait counts toward its duration.
    durations = sorted(d["duration_ms"] for d in result["conversation_details"])
    assert durations[1] >= 2 * response_delay_s * 1000 * 0.95


def test_inter_turn_delay_does_not_hold_concurrency_slot():
    delay_ms = 400
    start = time.perf_counter()
    result, received = asyncio.run(
        _run(_conversations(2, 2), max_concurrency=1, delay_ms=delay_ms)
    )
    elapsed = time.perf_counter() - start

    # While conv-0 waits out its delay, conv-1's first turn takes the slot.
    turns = [r["id"].rsplit("-turn", 1)[1] for r in received]
    assert turns == ["0", "0", "1", "1"]
    # Holding the slot through the delay would serialize two delays.
    assert elapsed < 2 * delay_ms / 1000
    by_id = {r["id"]: r["time"] for r in received}
    assert by_id["conv-0-turn1"] - by_id["conv-0-turn0"] >= delay_ms / 1000 * 0.95
    assert result["multi_turn"]["conversations"]["completed_conversations"] == 2


def test_max_concurrency_bounds_in_flight_turns():
    _, received = asyncio.run(
        _run(_conversations(4, 2), max_concurrency=2, response_delay_s=0.2)
    )
    times = sorted(r["time"] for r in received)
    # Requests arrive in waves of 2: the 3rd waits for one of the first 2.
    assert times[2] - times[0] >= 0.15


def test_per_turn_metrics_aggregate_by_turn_index():
    def out(ttft: float, latency: float, tokens: int) -> RequestFuncOutput:
        return RequestFuncOutput(
            success=True,
            ttft=ttft,
            latency=latency,
            output_tokens=tokens,
            itl=[(latency - ttft) / (tokens - 1)] * (tokens - 1),
            prompt_len=100,
            start_time=0.0,
        )

    results = [
        ConversationResult("a", 2, [out(0.1, 1.1, 11), out(0.3, 1.3, 11)], 0.0, 2.0),
        ConversationResult("b", 2, [out(0.2, 2.2, 21), out(0.5, 2.5, 21)], 0.0, 3.0),
    ]
    metrics = calculate_multi_turn_metrics(results, 4.0, [50.0])

    turn1, turn2 = metrics["per_turn"]
    assert turn1["mean_ttft_ms"] == pytest.approx(150.0)
    assert turn2["mean_ttft_ms"] == pytest.approx(400.0)
    assert turn1["mean_tpot_ms"] == pytest.approx(100.0)
    assert turn1["mean_e2el_ms"] == pytest.approx(1650.0)
    assert turn2["p50_e2el_ms"] == pytest.approx(1900.0)
    conv = metrics["conversations"]
    assert conv["mean_conversation_duration_ms"] == pytest.approx(2500.0)
    assert conv["conversation_throughput"] == pytest.approx(0.5)


def test_conversation_duration_covers_failed_conversations():
    ok = RequestFuncOutput(success=True, latency=1.0, ttft=0.1, output_tokens=2)
    failed = RequestFuncOutput(success=False, error="boom")
    results = [
        ConversationResult("a", 1, [ok], 0.0, 2.0),
        ConversationResult("b", 2, [ok, failed], 0.0, 6.0),
    ]
    conv = calculate_multi_turn_metrics(results, 8.0, [50.0])["conversations"]

    # Durations include the failed conversation; throughput counts only
    # completed conversations.
    assert conv["mean_conversation_duration_ms"] == pytest.approx(4000.0)
    assert conv["conversation_throughput"] == pytest.approx(1 / 8)


def test_random_conversations_turn_counts_and_lengths(tokenizer):
    kwargs = dict(
        tokenizer=tokenizer,
        num_conversations=20,
        min_turns=2,
        max_turns=5,
        input_len=40,
        output_len=8,
        per_turn_input_len=12,
        prefix_len=6,
        seed=3,
        request_id_prefix="p-",
    )
    conversations = generate_random_conversations(**kwargs)

    assert [c.conversation_id for c in conversations] == [
        f"p-conv-{i}" for i in range(20)
    ]
    counts = {len(c.turns) for c in conversations}
    assert counts <= {2, 3, 4, 5} and len(counts) > 1
    for c in conversations:
        # The shared prefix is prepended to the first turn only.
        assert abs(c.turns[0].user_message_len - 46) <= 1
        assert all(abs(t.user_message_len - 12) <= 1 for t in c.turns[1:])
        assert all(t.expected_output_len == 8 for t in c.turns)
    assert len({c.turns[1].user_message for c in conversations}) == 20
    assert generate_random_conversations(**kwargs) == conversations


def _parse(*argv: str):
    parser = FlexibleArgumentParser()
    add_cli_args(parser)
    return parser.parse_args(list(argv))


CHAT = ("--backend", "openai-chat", "--endpoint", "/v1/chat/completions")


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (("--multi-turn-num-turns", "4"), "requires --multi-turn"),
        (("--multi-turn", "--dataset-name", "random"), "openai-chat"),
        ((*CHAT, "--multi-turn", "--dataset-name", "hf"), "--dataset-name random"),
        (
            (*CHAT, "--multi-turn", "--dataset-name", "random", "--request-rate", "5"),
            "--request-rate",
        ),
        (
            (*CHAT, "--multi-turn", "--dataset-name", "random")
            + ("--multi-turn-min-turns", "5", "--multi-turn-max-turns", "3"),
            "must not exceed",
        ),
        (
            (*CHAT, "--multi-turn", "--dataset-name", "random")
            + ("--random-range-ratio", "0.5"),
            "--random-range-ratio",
        ),
        (
            (*CHAT, "--multi-turn", "--dataset-name", "random")
            + ("--multi-turn-delay-ms", "-1"),
            "non-negative",
        ),
    ],
)
def test_invalid_multi_turn_args(argv, match):
    with pytest.raises(ValueError, match=match):
        validate_multi_turn_args(_parse(*argv))


def test_turn_range_normalization():
    args = _parse(
        *CHAT,
        "--multi-turn",
        "--dataset-name",
        "random",
        "--multi-turn-num-turns",
        "4",
        "--multi-turn-min-turns",
        "2",
    )
    validate_multi_turn_args(args)
    assert (args.multi_turn_min_turns, args.multi_turn_max_turns) == (2, 4)
