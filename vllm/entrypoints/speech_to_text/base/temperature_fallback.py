# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Temperature fallback for greedy transcription, as in HF Whisper
`generate_with_fallback` (transformers.models.whisper.generation_whisper)."""

import math
import zlib
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any

from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams

# HF temperatures and logprob cutoff. The gzip cutoff is 2.4 rather than HF's
# 1.35: a single clip can repeat a short phrase without being a loop, and n-gram
# loops compress well above 2.4. Multi-chunk audio does not use this cutoff.
TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
COMPRESSION_RATIO_THRESHOLD = 2.4
LOGPROB_THRESHOLD = -1.0
# A sentence said twice in one 30s chunk is real audio. A loop is a short
# n-gram repeated back-to-back.
_MAX_NGRAM_SIZE = 8
_MIN_NGRAM_REPEATS = 4


def _ratio(raw: bytes) -> float:
    if not raw:
        return 0.0
    return len(raw) / len(zlib.compress(raw))


def compression_ratio(token_ids: Sequence[int], vocab_size: int) -> float:
    width = int(math.log2(vocab_size) / 8) + 1
    raw = b"".join(int(t).to_bytes(width, "little") for t in token_ids)
    return _ratio(raw)


def _has_repeated_ngram(token_ids: Sequence[int]) -> bool:
    """True when a short token n-gram repeats back-to-back several times."""
    n = len(token_ids)
    max_size = min(_MAX_NGRAM_SIZE, n // _MIN_NGRAM_REPEATS)
    for size in range(1, max_size + 1):
        limit = n - size * _MIN_NGRAM_REPEATS + 1
        for start in range(limit):
            piece = token_ids[start : start + size]
            pos = start + size
            repeats = 1
            while pos + size <= n and token_ids[pos : pos + size] == piece:
                repeats += 1
                if repeats >= _MIN_NGRAM_REPEATS:
                    return True
                pos += size
    return False


def needs_fallback(
    completion: CompletionOutput,
    vocab_size: int,
    *,
    long_form: bool = False,
) -> bool:
    # A warmer attempt must not replace a failed request; the caller reports it.
    if completion.finish_reason in ("error", "abort"):
        return False
    token_ids = completion.token_ids
    # Unlike HF, vLLM strips EOS, so an immediate EOS yields no tokens at all.
    if not token_ids:
        return True
    # A long recording is split into 30s chunks. A sentence that appears twice
    # in one chunk is the audio, so gzip and logprob must not retry it.
    if long_form:
        return _has_repeated_ngram(token_ids)
    # Gzip the decoded text, as HF does. Token bytes are only a stand-in when
    # the completion has not been detokenized.
    text = completion.text
    ratio = _ratio(text.encode()) if text else compression_ratio(token_ids, vocab_size)
    if ratio > COMPRESSION_RATIO_THRESHOLD:
        return True
    logprob = completion.cumulative_logprob
    return logprob is not None and logprob / len(token_ids) < LOGPROB_THRESHOLD


async def generate_with_temperature_fallback(
    generate: Callable[..., AsyncGenerator[RequestOutput, None]],
    prompt: Any,
    sampling_params: SamplingParams,
    request_id: str,
    vocab_size: int,
    *,
    long_form: bool = False,
    **kwargs: Any,
) -> AsyncGenerator[RequestOutput, None]:
    """Run `generate` at increasing temperatures until the output passes the
    checks, then yield the accepted attempt.

    For a single clip, the checks are gzip and average logprob. For a chunk of
    a longer recording, only an empty decode or a short n-gram loop is retried,
    and the temperature-0 text is kept when every warmer attempt still fails.
    """
    first_outputs: list[RequestOutput] | None = None
    for i, temperature in enumerate(TEMPERATURES):
        params = sampling_params.clone()
        params.temperature = temperature
        if params.logprobs is None:
            # Needed to populate cumulative_logprob.
            params.logprobs = 0
        attempt_id = request_id if i == 0 else f"{request_id}-fallback-{i}"
        outputs = [out async for out in generate(prompt, params, attempt_id, **kwargs)]
        if i == 0:
            first_outputs = outputs
        failed = needs_fallback(outputs[-1].outputs[0], vocab_size, long_form=long_form)
        if not failed:
            for out in outputs:
                yield out
            return
        if i == len(TEMPERATURES) - 1:
            kept = first_outputs if long_form else outputs
            assert kept is not None
            for out in kept:
                yield out
            return
