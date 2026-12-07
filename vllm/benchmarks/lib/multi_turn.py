# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-turn conversation runner and metrics for `vllm bench serve`.

All conversations start at once. Within a conversation, turns run strictly
in order: each turn sends the full chat history (user messages plus the
assistant replies the server actually generated) and waits for the reply
before the next turn. `max_concurrency` bounds the number of in-flight turn
requests across all conversations; the optional inter-turn delay is spent
outside that limit, so a conversation that is "thinking" does not hold a
concurrency slot. This matches the Rust benchmark client's `--multi-turn`
mode.
"""

import asyncio
import contextlib
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np
from tqdm.asyncio import tqdm

from vllm.benchmarks.datasets.datasets import _parse_range_ratio
from vllm.benchmarks.datasets.multi_turn import (
    Conversation,
    generate_random_conversations,
)
from vllm.benchmarks.lib.endpoint_request_func import (
    RequestFunc,
    RequestFuncInput,
    RequestFuncOutput,
)
from vllm.benchmarks.lib.utils import compute_tpot, summarize_latencies_ms

MILLISECONDS_PER_SECOND = 1000.0
LATENCY_METRICS = ("ttft", "tpot", "itl", "e2el")


@dataclass
class ConversationResult:
    conversation_id: str
    num_turns_planned: int
    # One output per turn that was sent, in turn order. A conversation stops
    # at its first failed turn, so only the last output can be a failure.
    outputs: list[RequestFuncOutput] = field(default_factory=list)
    # From the start of the conversation task (including the wait for the
    # first concurrency slot) to the end of its last sent turn, inter-turn
    # delays included. Same as the Rust client.
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def completed(self) -> bool:
        return len(self.outputs) == self.num_turns_planned and all(
            o.success for o in self.outputs
        )

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)


def assign_conversation_loras(
    num_conversations: int,
    lora_modules: Sequence[str] | None,
    lora_assignment: Literal["random", "round-robin"],
) -> list[str | None]:
    """Pick one LoRA per conversation; all turns of a conversation share it."""
    if not lora_modules:
        return [None] * num_conversations
    modules = list(lora_modules)
    if lora_assignment == "round-robin":
        return [modules[i % len(modules)] for i in range(num_conversations)]
    return [random.choice(modules) for _ in range(num_conversations)]


def unusable_reply_error(output: RequestFuncOutput) -> str | None:
    """Why a successful reply cannot become the next turn's history, if so.

    Only the streamed text content is replayed as the assistant message, so
    a truncated stream, tool calls or a reply without text (e.g. reasoning
    only) would send a wrong history to the next turn.
    """
    if not output.success:
        return None
    if not output.stream_completed:
        return (
            "Multi-turn: the response stream ended before [DONE] or the usage "
            "chunk, so the reply may be truncated."
        )
    if output.has_tool_calls:
        return (
            "Multi-turn: the reply contains tool calls, which cannot be "
            "replayed as chat history."
        )
    if not output.generated_text:
        return (
            "Multi-turn: the reply has no text content (e.g. reasoning only), "
            "so the next turn would send an empty assistant message."
        )
    return None


async def run_conversation(
    conversation: Conversation,
    request_func: RequestFunc,
    request_template: RequestFuncInput,
    session: Any,
    semaphore: asyncio.Semaphore | contextlib.nullcontext,
    delay_s: float = 0.0,
    lora_module: str | None = None,
    pbar: tqdm | None = None,
) -> ConversationResult:
    conv_id = conversation.conversation_id
    result = ConversationResult(
        conversation_id=conv_id,
        num_turns_planned=len(conversation.turns),
        start_time=time.perf_counter(),
    )
    messages: list[dict[str, Any]] = []
    context_tokens = 0
    headers = {**(request_template.extra_headers or {}), "X-Session-ID": conv_id}
    base_body = request_template.extra_body or {}
    num_turns = len(conversation.turns)

    for turn_idx, turn in enumerate(conversation.turns):
        messages.append({"role": "user", "content": turn.user_message})
        body = dict(base_body)
        # Pin the reply length so the context grows predictably, unless the
        # user already controls it (ignore_eos or an explicit min_tokens).
        if not request_template.ignore_eos and "min_tokens" not in body:
            body["min_tokens"] = turn.expected_output_len
        request_input = replace(
            request_template,
            prompt=turn.user_message,
            # Estimate; the chat backend replaces it with the server-reported
            # prompt token count (which includes the chat template).
            prompt_len=context_tokens + turn.user_message_len,
            output_len=turn.expected_output_len,
            chat_messages=list(messages),
            request_id=f"{conv_id}-turn{turn_idx}",
            extra_headers=headers,
            extra_body=body,
        )
        if lora_module is not None:
            request_input.model = lora_module
            request_input.model_name = lora_module

        arrival_time = time.perf_counter()
        async with semaphore:
            output = await request_func(
                request_func_input=request_input, session=session, pbar=pbar
            )
        output.client_queue_time = output.start_time - arrival_time
        if (error := unusable_reply_error(output)) is not None:
            output.success = False
            output.error = error
        result.outputs.append(output)

        if not output.success:
            if pbar is not None:
                pbar.update(num_turns - turn_idx - 1)
            break

        messages.append({"role": "assistant", "content": output.generated_text})
        context_tokens = output.prompt_len + (
            output.output_tokens or turn.expected_output_len
        )
        if delay_s > 0 and turn_idx + 1 < num_turns:
            # Sleep outside the semaphore: the delay models user think time
            # and must not occupy a concurrency slot.
            await asyncio.sleep(delay_s)

    result.end_time = time.perf_counter()
    return result


async def run_conversations(
    conversations: Sequence[Conversation],
    request_func: RequestFunc,
    request_template: RequestFuncInput,
    session: Any,
    max_concurrency: int | None,
    delay_s: float = 0.0,
    lora_modules: Sequence[str | None] | None = None,
    pbar: tqdm | None = None,
) -> list[ConversationResult]:
    semaphore: asyncio.Semaphore | contextlib.nullcontext = (
        asyncio.Semaphore(max_concurrency)
        if max_concurrency
        else contextlib.nullcontext()
    )
    loras = lora_modules or [None] * len(conversations)
    return await asyncio.gather(
        *(
            run_conversation(
                conversation,
                request_func,
                request_template,
                session,
                semaphore,
                delay_s=delay_s,
                lora_module=lora,
                pbar=pbar,
            )
            for conversation, lora in zip(conversations, loras)
        )
    )


def _distribution_ms(
    values_s: Sequence[float], selected_percentiles: Sequence[float]
) -> dict[str, float]:
    stats = summarize_latencies_ms(values_s, selected_percentiles)
    distribution = {
        "mean": float(stats.mean),
        "median": float(stats.median),
        "std": float(stats.std),
    }
    for p, value in stats.percentiles:
        p_word = str(int(p)) if int(p) == p else str(p)
        distribution[f"p{p_word}"] = float(value)
    return distribution


def _turn_latencies(output: RequestFuncOutput) -> dict[str, list[float]]:
    tpot = compute_tpot(output.latency, output.ttft, output.output_tokens or 0)
    return {
        "ttft": [output.ttft],
        "itl": list(output.itl),
        "e2el": [output.latency],
        "tpot": [] if tpot is None else [tpot],
    }


def calculate_multi_turn_metrics(
    results: Sequence[ConversationResult],
    duration_s: float,
    selected_percentiles: Sequence[float],
) -> dict[str, Any]:
    """Aggregate per-turn-index and conversation-level metrics.

    Latency fields are in milliseconds. `per_turn[i]` covers every request
    sent as turn `i` (0-based) of any conversation; latency statistics only
    include successful requests. Conversation durations cover every
    conversation, completed or not (as in the Rust client); the conversation
    throughput counts completed conversations only.
    """
    max_turns = max((r.num_turns_planned for r in results), default=0)

    per_turn: list[dict[str, Any]] = []
    for turn_idx in range(max_turns):
        sent = [r.outputs[turn_idx] for r in results if len(r.outputs) > turn_idx]
        ok = [o for o in sent if o.success]
        planned = sum(1 for r in results if r.num_turns_planned > turn_idx)
        entry: dict[str, Any] = {
            "turn": turn_idx + 1,
            "planned": planned,
            "sent": len(sent),
            "completed": len(ok),
            "failed": len(sent) - len(ok),
            "skipped": planned - len(sent),
            "mean_input_tokens": (
                float(np.mean([o.prompt_len for o in ok])) if ok else 0.0
            ),
            "mean_output_tokens": (
                float(np.mean([o.output_tokens or 0 for o in ok])) if ok else 0.0
            ),
        }
        collected: dict[str, list[float]] = {m: [] for m in LATENCY_METRICS}
        for output in ok:
            lat = _turn_latencies(output)
            for m in LATENCY_METRICS:
                collected[m].extend(lat[m])
        for m in LATENCY_METRICS:
            for stat, value in _distribution_ms(
                collected[m], selected_percentiles
            ).items():
                entry[f"{stat}_{m}_ms"] = value
        per_turn.append(entry)

    completed = [r for r in results if r.completed]
    turns_planned = sum(r.num_turns_planned for r in results)
    turns_sent = sum(len(r.outputs) for r in results)
    turns_completed = sum(1 for r in results for o in r.outputs if o.success)
    final_context = [
        r.outputs[-1].prompt_len + (r.outputs[-1].output_tokens or 0) for r in completed
    ]
    conversations: dict[str, Any] = {
        "num_conversations": len(results),
        "completed_conversations": len(completed),
        "failed_conversations": len(results) - len(completed),
        "turns_planned": turns_planned,
        "turns_sent": turns_sent,
        "turns_completed": turns_completed,
        "turns_failed": turns_sent - turns_completed,
        "turns_skipped": turns_planned - turns_sent,
        "mean_turns_per_conversation": (
            turns_planned / len(results) if results else 0.0
        ),
        "conversation_throughput": (
            len(completed) / duration_s if duration_s > 0 else 0.0
        ),
        "mean_final_context_tokens": (
            float(np.mean(final_context)) if final_context else 0.0
        ),
    }
    for stat, value in _distribution_ms(
        [r.duration for r in results], selected_percentiles
    ).items():
        conversations[f"{stat}_conversation_duration_ms"] = value

    return {"conversations": conversations, "per_turn": per_turn}


def conversation_details(results: Sequence[ConversationResult]) -> list[dict]:
    """Per-conversation records for `--save-detailed`."""
    details = []
    for r in results:
        failed = next((o for o in r.outputs if not o.success), None)
        details.append(
            {
                "conversation_id": r.conversation_id,
                "num_turns_planned": r.num_turns_planned,
                "turns_sent": len(r.outputs),
                "completed": r.completed,
                "duration_ms": r.duration * MILLISECONDS_PER_SECOND,
                "failed_turn": (r.outputs.index(failed) + 1) if failed else None,
                "error": failed.error if failed else None,
            }
        )
    return details


def print_multi_turn_metrics(metrics: dict[str, Any]) -> None:
    conv = metrics["conversations"]
    print("{s:{c}^{n}}".format(s="Multi-turn Conversations", n=50, c="-"))
    for label, key, fmt in (
        ("Conversations:", "num_conversations", "{:<10}"),
        ("Completed conversations:", "completed_conversations", "{:<10}"),
        ("Failed conversations:", "failed_conversations", "{:<10}"),
        ("Turns planned:", "turns_planned", "{:<10}"),
        ("Turns completed:", "turns_completed", "{:<10}"),
        ("Turns failed:", "turns_failed", "{:<10}"),
        ("Turns skipped after failure:", "turns_skipped", "{:<10}"),
        ("Conversation throughput (conv/s):", "conversation_throughput", "{:<10.3f}"),
        (
            "Mean conversation duration (ms):",
            "mean_conversation_duration_ms",
            "{:<10.2f}",
        ),
        (
            "Median conversation duration (ms):",
            "median_conversation_duration_ms",
            "{:<10.2f}",
        ),
        ("Mean final context (tokens):", "mean_final_context_tokens", "{:<10.1f}"),
    ):
        print(f"{label:<40} " + fmt.format(conv[key]))

    per_turn = metrics["per_turn"]
    if not per_turn:
        return
    columns = [("ttft", "TTFT"), ("tpot", "TPOT"), ("itl", "ITL"), ("e2el", "E2EL")]
    columns = [(m, name) for m, name in columns if f"mean_{m}_ms" in per_turn[0]]
    print("{s:{c}^{n}}".format(s="Per-turn Latency (ms)", n=50, c="-"))
    header = f"{'Turn':>4} {'OK':>4} {'Fail':>4} {'In tok':>8} {'Out tok':>8}"
    for _, name in columns:
        header += f" {name + ' mean':>10} {name + ' P99':>9}"
    print(header)
    for entry in per_turn:
        row = (
            f"{entry['turn']:>4} {entry['completed']:>4} {entry['failed']:>4} "
            f"{entry['mean_input_tokens']:>8.1f} {entry['mean_output_tokens']:>8.1f}"
        )
        for m, _ in columns:
            p99 = entry.get(f"p99_{m}_ms")
            row += f" {entry[f'mean_{m}_ms']:>10.2f}"
            row += f" {p99:>9.2f}" if p99 is not None else f" {'-':>9}"
        print(row)


def add_multi_turn_args(parser: Any) -> None:
    """Multi-turn flags, named after the Rust client's `--multi-turn*` flags."""
    group = parser.add_argument_group(
        "multi-turn conversation options",
        "Replay conversations turn by turn with a growing chat history. "
        "Requires --backend openai-chat and --dataset-name random. "
        "--num-prompts is the number of conversations; --max-concurrency "
        "bounds in-flight turn requests across all conversations.",
    )
    group.add_argument(
        "--multi-turn",
        action="store_true",
        help="Enable multi-turn conversation mode. Each conversation sends its "
        "turns sequentially; every turn includes the full history (previous "
        "user messages and the assistant replies generated by the server). "
        "A conversation stops at its first failed turn; a reply that cannot "
        "be replayed as history (truncated stream, tool calls, or no text "
        "content) fails its turn. Prints and saves "
        "per-turn and conversation-level metrics in addition to the overall "
        "metrics. --request-rate and ramp-up are not supported: all "
        "conversations start at once and --max-concurrency limits load.",
    )
    group.add_argument(
        "--multi-turn-num-turns",
        type=int,
        default=3,
        help="Turns per conversation for synthetic (random) conversations.",
    )
    group.add_argument(
        "--multi-turn-min-turns",
        type=int,
        default=0,
        help="Minimum turns per synthetic conversation; the turn count is "
        "drawn uniformly from [min, max]. 0 = use --multi-turn-num-turns.",
    )
    group.add_argument(
        "--multi-turn-max-turns",
        type=int,
        default=0,
        help="Maximum turns per synthetic conversation. "
        "0 = use --multi-turn-num-turns.",
    )
    group.add_argument(
        "--multi-turn-delay-ms",
        type=float,
        default=0,
        help="Delay between consecutive turns of a conversation in "
        "milliseconds, simulating user think time. The delay does not hold "
        "a --max-concurrency slot.",
    )
    group.add_argument(
        "--per-turn-input-len",
        type=int,
        default=0,
        help="Input tokens of each synthetic user message after the first "
        "turn. 0 = use --random-input-len.",
    )


def validate_multi_turn_args(args: Any) -> None:
    """Validate multi-turn flags and normalize the turn range in place.

    Sets `args.multi_turn_min_turns` / `args.multi_turn_max_turns` to the
    effective values.
    """
    if not getattr(args, "multi_turn", False):
        # getattr: programmatic callers may build a Namespace without these.
        set_flags = [
            flag
            for flag, attr, default in (
                ("--multi-turn-num-turns", "multi_turn_num_turns", 3),
                ("--multi-turn-min-turns", "multi_turn_min_turns", 0),
                ("--multi-turn-max-turns", "multi_turn_max_turns", 0),
                ("--multi-turn-delay-ms", "multi_turn_delay_ms", 0),
                ("--per-turn-input-len", "per_turn_input_len", 0),
            )
            if getattr(args, attr, default) != default
        ]
        if set_flags:
            raise ValueError(f"{', '.join(set_flags)} requires --multi-turn.")
        args.multi_turn = False
        return

    if args.backend != "openai-chat":
        raise ValueError(
            "--multi-turn requires --backend openai-chat "
            "(and --endpoint /v1/chat/completions)."
        )
    if args.dataset_name != "random":
        raise ValueError(
            "--multi-turn supports --dataset-name random (synthetic "
            f"conversations), got '{args.dataset_name}'."
        )
    if args.request_rate != float("inf") or args.ramp_up_strategy is not None:
        raise ValueError(
            "--multi-turn does not support --request-rate or ramp-up; all "
            "conversations start at once. Use --max-concurrency to limit "
            "in-flight requests and --multi-turn-delay-ms for think time."
        )
    if args.skip_tokenizer_init:
        raise ValueError("--multi-turn requires a tokenizer.")
    if args.multi_turn_delay_ms < 0:
        raise ValueError("--multi-turn-delay-ms must be non-negative.")
    if args.per_turn_input_len < 0:
        raise ValueError("--per-turn-input-len must be non-negative.")
    if args.multi_turn_min_turns < 0 or args.multi_turn_max_turns < 0:
        raise ValueError("--multi-turn-min/max-turns must be non-negative.")

    _normalize_synthetic_turns(args)


def _normalize_synthetic_turns(args: Any) -> None:
    ratio = args.random_range_ratio
    if isinstance(ratio, str):
        ratio = _parse_range_ratio(ratio)
    ratios = ratio.values() if isinstance(ratio, dict) else [ratio]
    if any(float(r) != 0 for r in ratios):
        raise ValueError(
            "--random-range-ratio is not supported with --multi-turn; "
            "use --multi-turn-min-turns/--multi-turn-max-turns to vary "
            "conversation length."
        )
    if args.multi_turn_num_turns < 1:
        raise ValueError("--multi-turn-num-turns must be at least 1.")
    min_turns = args.multi_turn_min_turns or args.multi_turn_num_turns
    max_turns = args.multi_turn_max_turns or args.multi_turn_num_turns
    if min_turns > max_turns:
        raise ValueError(
            f"--multi-turn-min-turns ({min_turns}) must not exceed "
            f"--multi-turn-max-turns ({max_turns})."
        )
    args.multi_turn_min_turns = min_turns
    args.multi_turn_max_turns = max_turns


def load_conversations(args: Any, tokenizer: Any) -> list[Conversation]:
    """Build conversations from validated args (see validate_multi_turn_args)."""
    return generate_random_conversations(
        tokenizer=tokenizer,
        num_conversations=args.num_prompts,
        min_turns=args.multi_turn_min_turns,
        max_turns=args.multi_turn_max_turns,
        input_len=args.random_input_len,
        output_len=args.random_output_len,
        per_turn_input_len=args.per_turn_input_len,
        prefix_len=args.random_prefix_len,
        seed=args.seed,
        request_id_prefix=args.request_id_prefix,
    )
