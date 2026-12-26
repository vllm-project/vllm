# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""This example implements a stateful Model Runner V2 custom logits processor,
`BanAfterTriggerLogitsProcessor`, that stays correct under speculative
decoding.

Once a request has generated its trigger token, the processor bans a set of
tokens for the rest of the generation. The prompt does not count, and banned
ids outside the vocabulary are ignored. Configure it per request through
`extra_args`::

    LLM(..., logits_processors=[BanAfterTriggerLogitsProcessor])
    SamplingParams(extra_args={"trigger_token": 4, "banned_token_ids": [5, 20]})

The implementation follows "Speculative Decoding and Stateful Processors" in
`docs/features/custom_logitsprocs.md`. Thinking-budget forcing runs after
custom processors and can override the ban. Batch-sharded sampling is refused
at construction.

Run the example with::

    python examples/features/logits_processor/ban_after_trigger.py
    python examples/features/logits_processor/ban_after_trigger.py \
        --speculative-config '{"method": "ngram", "num_speculative_tokens": 3,
                               "prompt_lookup_max": 4, "prompt_lookup_min": 2}'

It first generates greedily without the processor, picks as the trigger a
token whose first occurrence is not the first generated token, and bans the
tokens that followed it, so that with speculative decoding the trigger and a
banned token are often drafted in the same step. It then generates again with
the processor (at `--temperature`, greedy by default) and exits with status 1
if a banned token follows the first generated trigger, if no request generated
its trigger, or if speculative decoding drafted no tokens.
"""

from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

MAX_BANNED_TOKENS = 64

STR_BATCH_SHARDED_REJECTS = (
    "BanAfterTriggerLogitsProcessor does not support batch-sharded sampling."
)


def _is_token_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class BanAfterTriggerLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        # With batch-sharded sampling, each TP rank applies only the requests
        # it samples in a step, so an instance can miss a request for any
        # number of steps and the fixed scan window below would miss tokens.
        if vllm_config.parallel_config.enable_batch_sharded_sampling:
            raise ValueError(STR_BATCH_SHARDED_REJECTS)
        self.req_states = req_states
        self.vocab_size = req_states.vocab_size
        n = req_states.max_num_reqs
        device = req_states.device
        # Otherwise apply() sees a request in every step it is sampled, so at
        # most num_speculative_tokens accepted drafts plus one bonus token are
        # committed between two calls that cover it.
        self.window = torch.arange(
            vllm_config.num_speculative_tokens + 1, device=device
        )

        # Host staging, written by add_request() and flushed per admitted slot.
        self.enabled = np.zeros(n, dtype=bool)
        self.trigger_np = np.full(n, -1, dtype=np.int64)
        self.banned_np = np.zeros((n, MAX_BANNED_TOKENS), dtype=np.int64)
        self.admitted: set[int] = set()

        self.trigger = torch.full((n,), -1, dtype=torch.int64, device=device)
        self.banned = torch.zeros(
            n, MAX_BANNED_TOKENS, dtype=torch.int64, device=device
        )
        # Whether a committed output token was the trigger, and how many
        # tokens of the slot have been scanned for it.
        self.triggered = torch.zeros(n, dtype=torch.bool, device=device)
        self.seen = torch.zeros(n, dtype=torch.int64, device=device)

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = sampling_params.extra_args or {}
        trigger = extra.get("trigger_token")
        banned = extra.get("banned_token_ids")
        if trigger is None and banned is None:
            return
        if not _is_token_id(trigger):
            raise ValueError(f"trigger_token must be a token id, got {trigger!r}.")
        if (
            not isinstance(banned, (list, tuple))
            or not 0 < len(banned) <= MAX_BANNED_TOKENS
            or not all(_is_token_id(t) for t in banned)
        ):
            raise ValueError(
                f"banned_token_ids must be a list of 1 to {MAX_BANNED_TOKENS} "
                f"token ids, got {banned!r}."
            )

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        extra = sampling_params.extra_args or {}
        trigger = extra.get("trigger_token")
        banned = [t for t in extra.get("banned_token_ids") or () if t < self.vocab_size]
        enabled = trigger is not None and len(banned) > 0
        # Every admission resets the slot, including declined requests.
        self.admitted.add(req_idx)
        self.enabled[req_idx] = enabled
        self.trigger_np[req_idx] = trigger if enabled else -1
        if enabled:
            # Pad with the first id: repeated scatter indices then carry the
            # same value.
            self.banned_np[req_idx] = banned[0]
            self.banned_np[req_idx, : len(banned)] = banned
        return enabled

    def apply_staged_writes(self) -> None:
        if not self.admitted:
            return
        slots = np.array(sorted(self.admitted), dtype=np.int64)
        self.admitted.clear()
        device = self.trigger.device
        idx = async_tensor_h2d(slots, device)
        trigger = async_tensor_h2d(self.trigger_np[slots], device)
        self.trigger.index_copy_(0, idx, trigger)
        self.banned.index_copy_(0, idx, async_tensor_h2d(self.banned_np[slots], device))

        # A request resumed after preemption comes back with its earlier output
        # at positions [prompt_len, prefill_len) of all_token_ids, which the
        # model runner has already flushed to the device.
        start = self.req_states.prompt_len.np[slots].astype(np.int64)
        end = self.req_states.prefill_len.np[slots].astype(np.int64)
        scan_end = np.where(self.enabled[slots], end, start)
        width = int((scan_end - start).max())
        bounds = async_tensor_h2d(np.stack([start, scan_end, end]), device)
        pos = bounds[0, :, None] + torch.arange(width, device=device)
        valid = pos < bounds[1, :, None]
        tokens = self.req_states.all_token_ids.gpu[
            idx[:, None], torch.where(valid, pos, 0)
        ]
        hit = (tokens == trigger[:, None]) & valid
        self.triggered.index_copy_(0, idx, hit.any(dim=1))
        self.seen.index_copy_(0, idx, bounds[2])

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not np.any(self.enabled[ctx.idx_mapping_np]):
            return logits
        rs = self.req_states

        # 1. Advance the per-slot state with the tokens committed since the
        # last scan. apply() may see only a subset of the batch, so track it
        # per slot.
        reqs = ctx.idx_mapping.long()
        total = rs.total_len.gpu[reqs].long()
        pos = total[:, None] - 1 - self.window
        start = torch.maximum(self.seen[reqs], rs.prompt_len.gpu[reqs].long())
        tokens = rs.all_token_ids.gpu[reqs[:, None], pos.clamp(min=0)]
        hit = (tokens == self.trigger[reqs, None]) & (pos >= start[:, None])
        self.triggered[reqs] |= hit.any(dim=1)
        self.seen[reqs] = total

        # 2. Per logits row. Row j of a request (expanded_local_pos == j) is
        # conditioned on the committed tokens plus the draft tokens fed at rows
        # 1..j, its own input included. Rows of a request are contiguous, so a
        # cumulative sum over rows minus its value at the request's first row
        # counts the drafted triggers each row has seen. Row 0's input is
        # already in all_token_ids; placeholder drafts are -1 and never match.
        slot = ctx.expanded_idx_mapping.long()
        local_pos = ctx.expanded_local_pos.long()
        trigger = self.trigger[slot]
        drafted = (local_pos > 0) & (ctx.input_ids.long() == trigger) & (trigger >= 0)
        count = drafted.cumsum(0)
        first_row = torch.arange(slot.shape[0], device=slot.device) - local_pos
        ban = self.triggered[slot] | (count > count[first_row])

        # 3. Mask without a host sync: rows that are not banned get their own
        # values written back.
        ids = self.banned[slot]
        values = logits.gather(1, ids).masked_fill_(ban[:, None], float("-inf"))
        return logits.scatter_(1, ids, values)


# ---------------------------------------------------------------------------
# The demo
# ---------------------------------------------------------------------------


def pick_trigger(token_ids: list[int]) -> tuple[int, list[int]] | None:
    """Pick a trigger and the tokens that followed it in the baseline.

    The first generated token comes from the prefill step, which has no
    drafts, so the trigger is a token first seen later in the output: there it
    can be drafted together with the token after it, which exercises the
    draft-row path of `apply()`.
    """
    for i, trigger in enumerate(token_ids):
        if i == 0 or trigger in token_ids[:i]:
            continue
        rest = token_ids[i:]
        followers = {b for a, b in zip(rest, rest[1:]) if a == trigger}
        followers.discard(trigger)
        if followers:
            return trigger, sorted(followers)[:MAX_BANNED_TOKENS]
    return None


def banned_after_trigger(token_ids: list[int], trigger: int, banned: list[int]) -> int:
    if trigger not in token_ids:
        return 0
    return sum(t in banned for t in token_ids[token_ids.index(trigger) + 1 :])


def main():
    # Imported here so that loading the processor from this module does not
    # import LLM.
    from vllm import LLM, EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.metrics.reader import Counter

    parser = FlexibleArgumentParser()
    EngineArgs.add_cli_args(parser)
    parser.set_defaults(model="facebook/opt-125m", disable_log_stats=False)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--temperature", type=float, default=0.0, help="For the run with the ban."
    )
    args = vars(parser.parse_args())
    max_tokens = args.pop("max_tokens")
    temperature = args.pop("temperature")
    args["logits_processors"] = [BanAfterTriggerLogitsProcessor]
    llm = LLM(**args)

    prompts = [
        "The cat sat on the mat. The dog sat on the log. The cat sat on the",
        "1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3,",
        "The future of AI is",
    ]
    greedy = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    baseline = llm.generate(prompts, greedy)

    requests = []
    for prompt, output in zip(prompts, baseline):
        base_ids = list(output.outputs[0].token_ids)
        picked = pick_trigger(base_ids)
        if picked is not None:
            requests.append((prompt, base_ids, *picked))
    if not requests:
        raise SystemExit("No generated token recurs; try a larger --max-tokens.")
    use_spec = args.get("speculative_config") is not None
    params = [
        SamplingParams(
            temperature=temperature,
            seed=0,
            max_tokens=max_tokens,
            extra_args={"trigger_token": trigger, "banned_token_ids": banned},
        )
        for _, _, trigger, banned in requests
    ]
    outputs = llm.generate([prompt for prompt, *_ in requests], params)

    tokenizer = llm.get_tokenizer()
    violations = triggered = 0
    print("-" * 60)
    for (prompt, base_ids, trigger, banned), out in zip(requests, outputs):
        out_ids = list(out.outputs[0].token_ids)
        before = banned_after_trigger(base_ids, trigger, banned)
        after = banned_after_trigger(out_ids, trigger, banned)
        violations += after
        triggered += trigger in out_ids
        print(f"Prompt:  {prompt!r}")
        print(f"Trigger: {tokenizer.decode([trigger])!r}, banned: {len(banned)} ids")
        print(f"Banned tokens after the trigger: {before} without, {after} with")
        print(f"Output:  {out.outputs[0].text!r}")
        print("-" * 60)

    counts = {m.name: m.value for m in llm.get_metrics() if isinstance(m, Counter)}
    drafted = counts.get("vllm:spec_decode_num_draft_tokens", 0)
    if use_spec:
        accepted = counts.get("vllm:spec_decode_num_accepted_tokens", 0)
        print(f"Draft tokens: {drafted}, accepted: {accepted}")

    problems = []
    if violations:
        problems.append(f"{violations} banned tokens after a generated trigger")
    if not triggered:
        problems.append("no request generated its trigger, so nothing was checked")
    if use_spec and not drafted:
        problems.append("speculative decoding drafted no tokens")
    if problems:
        raise SystemExit("FAILED: " + "; ".join(problems))
    print(f"OK: no banned token after the trigger in {triggered} requests")


if __name__ == "__main__":
    main()
