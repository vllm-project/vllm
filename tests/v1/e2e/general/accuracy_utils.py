# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical checks against an independent, teacher-forced target model."""

import json
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import torch
import xgrammar as xgr
from tokenizers.decoders import DecodeStream

from tests.conftest import HfRunner
from vllm import SamplingParams
from vllm.logprobs import Logprob
from vllm.outputs import RequestOutput
from vllm.tokenizers.detokenizer_utils import convert_ids_list_to_tokens
from vllm.v1.engine.logprobs import LogprobsProcessor
from vllm.v1.structured_output.utils import allocate_token_bitmask


@dataclass(frozen=True, slots=True)
class AccuracyTolerance:
    logprob_atol: float
    greedy_atol: float
    logprob_mean_atol: float = 0.1
    greedy_total_atol: float = 0.5

    def logprob_error(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.full_like(reference, self.logprob_atol)


def check_first_divergence(
    baseline: RequestOutput,
    actual: RequestOutput,
    params: SamplingParams,
    tolerance: AccuracyTolerance,
    context: str,
) -> None:
    """Require the two engines' scores to justify their first different choice."""
    assert baseline.finished and actual.finished, context
    assert len(baseline.outputs) == len(actual.outputs) == 1, context
    assert baseline.prompt_token_ids is not None, context
    assert baseline.prompt_token_ids == actual.prompt_token_ids, context
    base, other = baseline.outputs[0], actual.outputs[0]
    position = next(
        (i for i, (a, b) in enumerate(zip(base.token_ids, other.token_ids)) if a != b),
        None,
    )
    if position is None:
        assert len(base.token_ids) == len(other.token_ids), (
            f"{context}: one completion is a strict prefix of the other"
        )
        assert (base.finish_reason, base.stop_reason) == (
            other.finish_reason,
            other.stop_reason,
        ), f"{context}: identical tokens have different stopping reasons"
        return

    assert isinstance(params.logprobs, int) and params.logprobs > 0, context
    assert params.temperature == 0.0, context
    assert params.presence_penalty == 0.0 and params.repetition_penalty == 1.0
    assert not params.logit_bias, context
    a, b = base.token_ids[position], other.token_ids[position]
    counts = Counter(base.token_ids[:position])
    context = (
        f"{context}, first divergence position={position}, "
        f"baseline token={a}, actual token={b}"
    )
    for side, completion, selected, alternative in (
        ("baseline", base, a, b),
        ("actual", other, b, a),
    ):
        assert completion.logprobs is not None, context
        assert len(completion.logprobs) == len(completion.token_ids), context
        scores = completion.logprobs[position]
        assert selected in scores, f"{context}, {side}: missing selected token score"
        chosen = scores[selected].logprob
        assert math.isfinite(chosen), f"{context}, {side}: non-finite selected score"
        known = alternative in scores
        if known:
            competing = scores[alternative].logprob
            assert math.isfinite(competing), (
                f"{context}, {side}: divergent token has a non-finite score"
            )
        else:
            # The sampled token may be returned in addition to the requested
            # top-k. An omitted token's raw score is bounded by the kth score.
            top_scores = [
                score.logprob
                for token, score in scores.items()
                if len(scores) == params.logprobs or token != selected
            ]
            assert len(top_scores) == params.logprobs, context
            assert not any(math.isnan(score) for score in top_scores), context
            competing = min(top_scores)

        # Both candidates were emitted with the same history and constraints;
        # frequency penalties are the only supported transform changing their
        # finite score difference. Prompt tokens do not contribute to counts.
        chosen -= params.frequency_penalty * counts[selected]
        competing -= params.frequency_penalty * counts[alternative]
        gap = chosen - competing
        detail = (
            f"{context}, {side}: selected={selected}, alternative={alternative}, "
            f"{'gap' if known else 'gap lower bound'}={gap}"
        )
        if known:
            # Log-softmax and reconstructing penalties may round in FP32, but
            # a near tie cannot excuse selecting the engine's own worse token.
            assert gap >= -1e-5, f"{detail}: selected token is below its alternative"
        # Same FP32 rounding slack as above, applied to the upper bound.
        assert gap <= tolerance.greedy_atol + 1e-5, (
            f"{detail}: divergence exceeds near-tie bound="
            f"{tolerance.greedy_atol} (+1e-5 slack)"
        )


@torch.inference_mode()
def reference_witnesses(
    hf_model: torch.nn.Module,
    exact_model: torch.nn.Module,
    inputs: torch.Tensor,
    batch_sizes: tuple[int, ...] = (2, 3),
) -> torch.Tensor:
    """Return FP32 logits, then the model-dtype logits at other batch sizes.

    The reference rounds too, and its kernels round differently per batch
    shape. Row 0 holds `exact_model`'s logits for the one sequence in `inputs`;
    each later row repeats `hf_model` with the sequence stacked that many times.
    """
    rows = [exact_model(input_ids=inputs, use_cache=False).logits[0].float()]
    for n in batch_sizes:
        repeated = inputs.expand(n, -1)
        rows.append(hf_model(input_ids=repeated, use_cache=False).logits[0].float())
    return torch.stack(rows)


def check_logprobs(
    scores: dict[int, Logprob],
    reference: torch.Tensor,
    token: int,
    requested: int,
    tolerance: AccuracyTolerance,
    context: str,
    witnesses: torch.Tensor | None = None,
) -> torch.Tensor:
    """Check every score, reported rank, and the complete requested top-k.

    With `witnesses` (see `reference_witnesses`, normalized like `reference`),
    scores are compared with FP32 and the bound grows by the farthest the
    model-dtype reference lies from FP32 at the scored tokens. That accepts
    every score within the bound of `reference`, and others only where the
    reference is uncertain.
    """
    assert all(0 <= token_id < reference.numel() for token_id in scores), context
    assert token in scores, f"{context}: missing score for token {token}"
    assert max(1, requested) <= len(scores) <= requested + 1, context
    assert not torch.isnan(reference).any(), context
    assert all(s.rank is not None and s.rank >= 1 for s in scores.values()), context
    ids = torch.tensor(list(scores), device=reference.device)
    actual = torch.tensor(
        [score.logprob for score in scores.values()], device=reference.device
    )
    expected = reference[ids]
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(actual), finite), (
        f"{context}: finite/masked logprobs differ: {scores}"
    )
    assert torch.equal(actual[~finite], expected[~finite]), context
    assert (actual[finite] <= 0).all(), f"{context}: positive log probability"
    errors = (actual[finite] - expected[finite]).abs()
    bounds = tolerance.logprob_error(expected[finite])
    distance = errors
    if witnesses is not None and finite.any():
        exact, *resampled = witnesses[:, ids[finite]]
        moved = torch.stack([expected[finite], *resampled]) - exact
        distance = (actual[finite] - exact).abs()
        bounds = bounds + moved[torch.isfinite(moved)].abs().max()
    assert (distance <= bounds).all(), (
        f"{context}: token IDs={ids[finite].tolist()}, "
        f"actual={actual[finite].tolist()}, reference={expected[finite].tolist()}, "
        f"error={distance.tolist()}, bound={bounds.tolist()}"
    )

    for token_id, score in scores.items():
        value = reference[token_id]
        if not torch.isfinite(value):
            continue
        delta = tolerance.logprob_error(value)
        lower = 1 + int((reference > value + 2 * delta).sum())
        upper = max(1, int((reference >= value - 2 * delta).sum()))
        assert score.rank is not None and lower <= score.rank <= upper, (
            f"{context}: token={token_id}, rank={score.rank}, "
            f"reference rank interval=[{lower}, {upper}]"
        )

    if requested:
        # The sampled token can be outside top-k even when it ties the kth
        # score. Its strict-greater rank can therefore duplicate a top-k rank.
        top_ids = (
            list(scores)
            if len(scores) == requested
            else [t for t in scores if t != token]
        )
        assert len(top_ids) == requested, f"{context}: incomplete top-k"
        assert {scores[t].rank for t in top_ids} == set(range(1, requested + 1)), (
            context
        )

        def rank_of(token_id: int) -> int:
            rank = scores[token_id].rank
            assert rank is not None
            return rank

        ordered = sorted(top_ids, key=rank_of)
        assert all(
            scores[a].logprob >= scores[b].logprob for a, b in zip(ordered, ordered[1:])
        ), f"{context}: top-k scores disagree with their reported ranks"
        boundary = reference.topk(requested).values[-1]
        if torch.isfinite(boundary):
            delta = tolerance.logprob_error(boundary)
            required = (reference > boundary + 2 * delta).nonzero().flatten()
            assert set(required.tolist()) <= scores.keys(), (
                f"{context}: missing an unambiguously top-{requested} token"
            )
            assert (reference[top_ids] >= boundary - 2 * delta).all(), (
                f"{context}: returned token below the top-{requested} boundary"
            )
    return errors


def check_greedy_token(
    logits: torch.Tensor,
    token: int,
    tolerance: AccuracyTolerance,
    context: str,
    witnesses: torch.Tensor | None = None,
) -> float:
    """Require `token` to be within the near-tie bound of the best token.

    With `witnesses` (see `reference_witnesses`, processed like `logits`), a
    token whose FP32 gap is within the unchanged bound is accepted too: the
    reference's own rounding can put a near-tie on the wrong side of it.
    """
    assert not torch.isnan(logits).any(), context
    assert torch.isfinite(logits[token]), (
        f"{context}: selected token {token} is forbidden by the sampling parameters"
    )
    best = int(logits.argmax())
    gap = float(logits[best] - logits[token])
    distance = gap
    if witnesses is not None:
        distance = min(gap, float(witnesses[0].amax(-1) - witnesses[0, token]))
    # FP32 rounding can push a true near-tie fractionally past the bound.
    assert distance <= tolerance.greedy_atol + 1e-5, (
        f"{context}: selected token={token}, reference best={best}, "
        f"logit gap={distance}, bound={tolerance.greedy_atol} (+1e-5 slack)"
    )
    return gap


def check_accuracy_budget(errors, gaps, tolerance, context):
    """Reject systematic sub-bound errors within each request and score stream."""
    if errors:
        finite_errors = torch.cat(errors)
        if finite_errors.numel():
            mean_error = float(finite_errors.mean())
            assert mean_error <= tolerance.logprob_mean_atol, (
                f"{context}: mean logprob error={mean_error}, "
                f"bound={tolerance.logprob_mean_atol}"
            )
    assert sum(gaps) <= tolerance.greedy_total_atol, (
        f"{context}: total greedy logit gap={sum(gaps)}, "
        f"bound={tolerance.greedy_total_atol}"
    )


def _check_decoded_tokens(processor, scores, history, context):
    ids = list(scores)
    decoded = convert_ids_list_to_tokens(processor.tokenizer, ids)
    decoded = processor._verify_tokens(decoded, ids, context_token_ids=history[-4:])
    for token, text in zip(ids, decoded, strict=True):
        assert scores[token].decoded_token == text, (
            f"{context}: incorrect decoded text for token {token}"
        )


@torch.inference_mode()
def check_request_accuracy(
    hf: HfRunner,
    request: RequestOutput,
    params: SamplingParams,
    tolerance: AccuracyTolerance,
    context: str,
    exact: Callable[[], torch.nn.Module] | None = None,
) -> None:
    """Score the actual continuation, including positions after any divergence.

    A request the reference rejects is scored again with `exact()`, an FP32
    copy of `hf.model`, so the score and greedy checks allow for the
    reference's own rounding: scores where it is measured to be large, and
    tokens that are near-ties in FP32. That cannot reject a request the
    reference accepts, so those skip the second scoring.
    Each request accepted only by the second scoring is printed.
    """
    try:
        _check_request_accuracy(hf, request, params, tolerance, context, None)
    except AssertionError as rejected:
        if exact is None:
            raise
        _check_request_accuracy(hf, request, params, tolerance, context, exact)
        print(f"REFERENCE ROUNDING ALLOWED: {rejected}")


def _check_request_accuracy(
    hf: HfRunner,
    request: RequestOutput,
    params: SamplingParams,
    tolerance: AccuracyTolerance,
    context: str,
    exact: Callable[[], torch.nn.Module] | None,
) -> None:
    assert request.finished and len(request.outputs) == 1, context
    (completion,) = request.outputs
    prompt = request.prompt_token_ids
    assert prompt is not None and len(prompt) > 0, context
    tokens = list(completion.token_ids)
    assert params.max_tokens is not None and 0 < len(tokens) <= params.max_tokens, (
        context
    )
    # Incremental decoding buffers incomplete UTF-8; decoding the final token
    # list in one call can incorrectly append a replacement character.
    stream = DecodeStream(skip_special_tokens=params.skip_special_tokens)
    tokenizer = hf.tokenizer.backend_tokenizer
    for token in prompt:
        stream.step(tokenizer, token)
    visible = tokens
    if completion.finish_reason == "stop" and not params.include_stop_str_in_output:
        visible = tokens[:-1]
    expected_text = "".join(stream.step(tokenizer, token) or "" for token in visible)
    assert completion.text == expected_text, (
        f"{context}: decoded text does not match generated token IDs"
    )
    inputs = torch.tensor([prompt + tokens], device=hf.device)
    logits = hf.model(input_ids=inputs, use_cache=False).logits[0].float()
    witnesses = None
    if exact is not None:
        witnesses = reference_witnesses(hf.model, exact(), inputs)
    # Use the existing byte-fallback handling with an independent request
    # history; numerical scores always come from the HF model above.
    decoder = LogprobsProcessor(
        tokenizer=hf.tokenizer,
        logprobs=None,
        prompt_logprobs=None,
        cumulative_logprob=None,
        num_logprobs=None,
        num_prompt_logprobs=None,
    )
    # Prompt token i is predicted by the causal logits at position i - 1.
    if params.prompt_logprobs is None:
        assert request.prompt_logprobs is None, context
    else:
        assert request.prompt_logprobs is not None, context
        assert len(request.prompt_logprobs) == len(prompt), context
        assert request.prompt_logprobs[0] is None, context
        errors = []
        for i, scores in enumerate(request.prompt_logprobs[1:], 1):
            assert scores is not None, context
            _check_decoded_tokens(decoder, scores, prompt[1:i], context)
            errors.append(
                check_logprobs(
                    scores,
                    logits[i - 1].log_softmax(-1),
                    prompt[i],
                    params.prompt_logprobs,
                    tolerance,
                    f"{context}, prompt position={i}",
                    None if witnesses is None else witnesses[:, i - 1].log_softmax(-1),
                )
            )
        check_accuracy_budget(errors, [], tolerance, f"{context}, prompt logprobs")

    if params.logprobs is None:
        assert completion.logprobs is None, context
    else:
        assert completion.logprobs is not None, context
        assert len(completion.logprobs) == len(tokens), context

    reference = SamplingReference(
        hf.tokenizer,
        logits.shape[-1],
        hf.model.generation_config.to_dict(),
        params,
    )
    errors = []
    gaps = []
    for i, token in enumerate(tokens):
        raw, processed = reference.distributions(
            logits[len(prompt) + i - 1], tokens[:i]
        )
        position = f"{context}, generated position={i}"
        raw_witnesses = processed_witnesses = None
        if witnesses is not None:
            raw_witnesses, processed_witnesses = reference.distributions(
                witnesses[:, len(prompt) + i - 1], tokens[:i]
            )
        gaps.append(
            check_greedy_token(
                processed, token, tolerance, position, processed_witnesses
            )
        )
        if completion.logprobs is not None:
            _check_decoded_tokens(decoder, completion.logprobs[i], tokens[:i], position)
            errors.append(
                check_logprobs(
                    completion.logprobs[i],
                    raw.log_softmax(-1),
                    token,
                    params.logprobs,
                    tolerance,
                    position,
                    None if raw_witnesses is None else raw_witnesses.log_softmax(-1),
                )
            )
    check_accuracy_budget(errors, gaps, tolerance, f"{context}, completion")
    # Advance the grammar through the last token too; an incomplete JSON prefix
    # is allowed at max_tokens, but every emitted token must remain valid.
    reference.accept_history(tokens)
    check_stopping(
        tokens,
        completion.finish_reason,
        reference.stop_ids,
        params,
        context,
        eos_token_id=hf.tokenizer.eos_token_id,
        stop_reason=completion.stop_reason,
    )


def check_stopping(
    tokens,
    finish_reason,
    stop_ids,
    params,
    context,
    *,
    eos_token_id: int | None,
    stop_reason: int | str | None,
):
    assert not params.ignore_eos and not params.stop, context
    assert not stop_ids.intersection(tokens[:-1]), (
        f"{context}: generation continued after a stop token"
    )
    if tokens[-1] in stop_ids:
        assert finish_reason == "stop", (
            f"{context}: stop token did not terminate output"
        )
        expected_stop_reason = None if tokens[-1] == eos_token_id else tokens[-1]
        assert stop_reason == expected_stop_reason, (
            f"{context}: stop reason={stop_reason}, expected={expected_stop_reason}"
        )
    else:
        assert finish_reason == "length" and len(tokens) == params.max_tokens, context
        assert stop_reason is None, f"{context}: length cap has a stop reason"


@lru_cache(maxsize=4)
def _compiler(tokenizer, vocab_size: int):
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
    return xgr.GrammarCompiler(info, max_threads=1, cache_enabled=True)


class SamplingReference:
    """One request's reference; histories must grow without changing their prefix."""

    def __init__(
        self,
        tokenizer,
        vocab_size: int,
        generation_config: dict,
        params: "SamplingParams",
    ):
        assert params.temperature == 0.0, "Only the original greedy matrix is supported"
        assert params.presence_penalty == 0.0 and params.repetition_penalty == 1.0
        assert params.allowed_token_ids is None and not params.logit_bias
        self.vocab_size = vocab_size
        self.min_tokens = params.min_tokens
        self.frequency_penalty = params.frequency_penalty
        self.stop_ids = set(params.stop_token_ids or [])
        for eos in (tokenizer.eos_token_id, generation_config.get("eos_token_id")):
            if eos is not None:
                self.stop_ids.update([eos] if isinstance(eos, int) else eos)
        assert all(0 <= token < vocab_size for token in self.stop_ids)

        # Match public bad-word tokenization semantics without using sampler code.
        self.bad_words: list[list[int]] = []
        for word in params.bad_words or []:
            plain = tokenizer.encode(word.lstrip(), add_special_tokens=False)
            spaced = tokenizer.encode(" " + word.lstrip(), add_special_tokens=False)
            assert plain, f"Empty bad-word tokenization: {word!r}"
            self.bad_words.append(plain)
            if spaced and len(spaced) == len(plain) and spaced[0] != plain[0]:
                self.bad_words.append(spaced)

        self.history: list[int] = []
        self.matcher = None
        self.bitmask = None
        if params.structured_outputs is not None:
            schema = params.structured_outputs.json
            assert schema is not None, "Only the original JSON schema is supported"
            # Preserve dictionary order: xgrammar's default grammar orders fields.
            schema = schema if isinstance(schema, str) else json.dumps(schema)
            compiled = _compiler(tokenizer, vocab_size).compile_json_schema(
                schema, any_whitespace=True
            )
            self.matcher = xgr.GrammarMatcher(
                compiled, override_stop_tokens=sorted(self.stop_ids) or None
            )
            self.bitmask = allocate_token_bitmask(1, vocab_size)

    def accept_history(self, generated_ids: list[int]) -> bool:
        """Validate newly generated grammar tokens, including the final EOS.

        Return whether the grammar has terminated. Use this after the final
        output token; no next-token distribution exists after termination.
        """
        assert generated_ids[: len(self.history)] == self.history, (
            "Each reference belongs to one monotonically growing request history"
        )
        if self.matcher is not None:
            for token in generated_ids[len(self.history) :]:
                assert self.matcher.accept_token(token), (
                    f"Grammar rejected token {token} at position {len(self.history)}"
                )
                self.history.append(token)
            return self.matcher.is_terminated()
        else:
            self.history = generated_ids.copy()
            return False

    def distributions(
        self, raw_logits: torch.Tensor, generated_ids: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return FP32 logits before and after non-grammar sampling transforms.

        `raw_logits` scores the next token after the prompt and
        `generated_ids`; leading dimensions stack several scorings of it.
        Returned tensors do not alias the model's tensor.
        Normalize the first result to check reported completion logprobs;
        the second supplies the greedy decision reference.
        """
        assert raw_logits.shape[-1] == self.vocab_size
        assert not self.accept_history(generated_ids), (
            "Cannot generate a distribution after grammar EOS"
        )

        grammar_logits = raw_logits.float().clone()
        if self.matcher is not None:
            assert self.bitmask is not None
            self.matcher.fill_next_token_bitmask(self.bitmask)
            words = self.bitmask[0, :, None]
            allowed = ((words >> torch.arange(32)) & 1).flatten()
            allowed = allowed[: self.vocab_size].bool().to(raw_logits.device)
            grammar_logits.masked_fill_(~allowed, -torch.inf)

        processed = grammar_logits.clone()
        for bad_word in self.bad_words:
            prefix = bad_word[:-1]
            if not prefix or generated_ids[-len(prefix) :] == prefix:
                processed[..., bad_word[-1]] = -torch.inf

        if len(generated_ids) < self.min_tokens and self.stop_ids:
            stop_ids = sorted(self.stop_ids)
            stop_scores = processed[..., stop_ids].clone()
            processed[..., stop_ids] = -torch.inf
            # A completed grammar may have no continuation except a stop token.
            if self.matcher is not None and torch.isneginf(processed).all():
                processed[..., stop_ids] = stop_scores

        if self.frequency_penalty:
            for token, count in Counter(generated_ids).items():
                processed[..., token] -= self.frequency_penalty * count
        return grammar_logits, processed
