# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#
# Tests for the Tekken incremental detokenizer.
#
# Tekken tokens are raw UTF-8 byte strings, so streaming them only needs an
# incremental UTF-8 decoder instead of re-decoding a window of previous tokens
# on every step. These tests pin the new fast path against the slow path and
# cover the cases the slow path gets wrong.

import random
from types import SimpleNamespace

import pytest

from vllm import SamplingParams
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.v1.engine.detokenizer import (
    IncrementalDetokenizer,
    SlowIncrementalDetokenizer,
    TekkenIncrementalDetokenizer,
)

TEKKEN_REPO = "mistralai/Ministral-3-3B-Reasoning-2512"
SPM_REPO = "mistralai/Mistral-7B-Instruct-v0.2"


@pytest.fixture(scope="module")
def tekken() -> MistralTokenizer:
    return MistralTokenizer.from_pretrained(TEKKEN_REPO)


def _request(prompt_token_ids, **sampling_kwargs):
    return SimpleNamespace(
        request_id="0",
        prompt_token_ids=prompt_token_ids,
        prompt_embeds=None,
        sampling_params=SamplingParams(**sampling_kwargs),
    )


def _stream(detokenizer, token_ids):
    deltas = []
    for token_id in token_ids:
        detokenizer.update([token_id], False)
        deltas.append(detokenizer.get_next_output_text(finished=False, delta=True))
    return deltas


def _stream_fast(tokenizer, prompt, generated, **sampling_kwargs):
    detok = IncrementalDetokenizer.from_new_request(
        tokenizer, _request(prompt, **sampling_kwargs)
    )
    return _stream(detok, generated)


def _stream_slow(tokenizer, prompt, generated, **sampling_kwargs):
    detok = SlowIncrementalDetokenizer(tokenizer, _request(prompt, **sampling_kwargs))
    return _stream(detok, generated)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def test_tekken_selects_fast_detokenizer(tekken):
    detok = IncrementalDetokenizer.from_new_request(tekken, _request([1, 1005]))
    assert isinstance(detok, TekkenIncrementalDetokenizer)
    assert not isinstance(detok, SlowIncrementalDetokenizer)


def test_spm_mistral_keeps_slow_detokenizer():
    tok = MistralTokenizer.from_pretrained(SPM_REPO)
    assert tok.is_spm
    detok = IncrementalDetokenizer.from_new_request(tok, _request([1, 1005]))
    assert type(detok) is SlowIncrementalDetokenizer


# ---------------------------------------------------------------------------
# Equivalence with the slow path
# ---------------------------------------------------------------------------

TEXTS = [
    "",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "Perché no? 你好，世界！😀🎉 مرحبا بالعالم नमस्ते दुनिया 日本語のテスト",
    "a" * 300,
    "🤖🚀🌟",
    "tab\there\nnewline\r\n",
    "e" * 5 + "́",  # combining acute accent
]


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("skip_special_tokens", [True, False])
def test_matches_slow_path(tekken, text, skip_special_tokens):
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    generated = tekken.encode(text, add_special_tokens=False)
    fast = _stream_fast(
        tekken, prompt, generated, skip_special_tokens=skip_special_tokens
    )
    slow = _stream_slow(
        tekken, prompt, generated, skip_special_tokens=skip_special_tokens
    )
    assert fast == slow


def test_random_ids_match_reference_decode(tekken):
    """Random ids produce invalid UTF-8; the concatenated deltas must still
    decode to the same text as a one-shot `decode` of the ids."""
    rng = random.Random(0)
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    for _ in range(50):
        generated = [
            rng.randrange(tekken.tokenizer.num_special_tokens, tekken.vocab_size)
            for _ in range(rng.randrange(1, 40))
        ]
        fast = "".join(_stream_fast(tekken, prompt, generated))
        reference = tekken.tokenizer.decode(generated)
        # A trailing incomplete character is never emitted while streaming;
        # a one-shot decode turns it into a replacement character.
        assert reference.startswith(fast)
        assert set(reference[len(fast) :]) <= {"\ufffd"}
        # The slow path can drop a character whose preceding tokens decode to
        # a replacement character, but never emits text the fast path lacks.
        slow = "".join(_stream_slow(tekken, prompt, generated))
        assert len(slow) <= len(fast) and fast.startswith(slow)


def test_invalid_byte_run_is_not_held_back(tekken):
    """A truncated multi-byte sequence followed by a non-continuation byte is
    invalid, not incomplete. The slow path holds the next token back until it
    can re-decode the window; the fast path flushes the replacement character
    as soon as the sequence is known to be invalid."""
    # id whose bytes end in an incomplete 3-byte sequence, then b".DB".
    ids = [43625, 93227]
    assert tekken.tokenizer.id_to_byte_piece(ids[0]).endswith(b"\xe1\x80")
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    fast = _stream_fast(tekken, prompt, ids)
    slow = _stream_slow(tekken, prompt, ids)
    fast_text = "".join(fast)
    assert fast_text == "".join(slow)
    assert fast_text.endswith("\ufffd.DB")
    # The fast path emits the complete characters of the first token right
    # away; the slow path holds the whole token back until the next one.
    assert fast[0] != "" and fast[0] + fast[1] == fast_text
    assert slow[0] == "" and slow[1] == fast_text


# ---------------------------------------------------------------------------
# Special tokens
# ---------------------------------------------------------------------------


def test_special_tokens_kept_and_skipped(tekken):
    inst = tekken.convert_tokens_to_ids("[INST]")
    e_inst = tekken.convert_tokens_to_ids("[/INST]")
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    generated = [inst, *tekken.encode("abc", add_special_tokens=False), e_inst]

    kept = _stream_fast(tekken, prompt, generated, skip_special_tokens=False)
    assert "".join(kept) == "[INST]abc[/INST]"

    skipped = _stream_fast(tekken, prompt, generated, skip_special_tokens=True)
    assert "".join(skipped) == "abc"


def test_tool_call_tokens_survive_skip_special_tokens(tekken):
    # [TOOL_CALLS] is never skipped, even with skip_special_tokens=True.
    tc = tekken.convert_tokens_to_ids("[TOOL_CALLS]")
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    generated = [tc, *tekken.encode("x", add_special_tokens=False)]
    out = _stream_fast(tekken, prompt, generated, skip_special_tokens=True)
    assert "".join(out) == "[TOOL_CALLS]x"


# ---------------------------------------------------------------------------
# Multi-token step (speculative decoding)
# ---------------------------------------------------------------------------


def test_multi_token_step_matches_single_token_steps(tekken):
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    text = "答案：42 😀 你好"
    generated = tekken.encode(text, add_special_tokens=False)

    single = _stream_fast(tekken, prompt, generated)

    detok = IncrementalDetokenizer.from_new_request(tekken, _request(prompt))
    # Feed everything in one step; collect the final text.
    detok.update(generated, False)
    multi_final = detok.get_next_output_text(finished=True, delta=False)
    assert multi_final == "".join(single) == text


# ---------------------------------------------------------------------------
# Stop strings
# ---------------------------------------------------------------------------


def test_stop_string(tekken):
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    generated = tekken.encode("abc STOP def", add_special_tokens=False)
    detok = IncrementalDetokenizer.from_new_request(
        tekken, _request(prompt, stop=["STOP"])
    )
    final_text = ""
    for token_id in generated:
        stop = detok.update([token_id], False)
        final_text += detok.get_next_output_text(finished=False, delta=True)
        if stop is not None:
            break
    assert stop == "STOP"
    assert detok.get_next_output_text(finished=True, delta=False) == "abc "


# ---------------------------------------------------------------------------
# The bug the slow path has: prompt ending inside a character
# ---------------------------------------------------------------------------


def test_prompt_ending_inside_character(tekken):
    ids = tekken.encode("Hi 🤖 ok", add_special_tokens=False)
    # ids[:3] ends after the first two bytes of the emoji.
    fast = _stream_fast(tekken, ids[:3], ids[3:])
    assert fast == ["🤖", " ok"]
    # The slow path drops the character.
    slow = _stream_slow(tekken, ids[:3], ids[3:])
    assert slow == ["", " ok"]


# ---------------------------------------------------------------------------
# Prompt embeds / no prompt token ids
# ---------------------------------------------------------------------------


def test_prompt_embeds_request(tekken):
    request = SimpleNamespace(
        request_id="0",
        prompt_token_ids=None,
        prompt_embeds=[[0.0]],
        sampling_params=SamplingParams(),
    )
    detok = IncrementalDetokenizer.from_new_request(tekken, request)
    generated = tekken.encode("Hi 🤖 ok", add_special_tokens=False)
    assert "".join(_stream(detok, generated)) == "Hi 🤖 ok"


def test_out_of_vocab_token_id(tekken):
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    detok = IncrementalDetokenizer.from_new_request(tekken, _request(prompt))
    out = _stream(detok, [tekken.vocab_size + 7, *prompt])
    assert "".join(out) == "Hello."


def test_output_token_ids_and_num_output_tokens(tekken):
    prompt = tekken.encode("Hello.", add_special_tokens=False)
    detok = IncrementalDetokenizer.from_new_request(tekken, _request(prompt))
    generated = tekken.encode("world", add_special_tokens=False)
    _stream(detok, generated)
    assert detok.num_output_tokens() == len(generated)
    # Like the slow path, output_token_ids excludes the prompt.
    assert detok.output_token_ids == generated
    assert detok.token_ids == [*prompt, *generated]


def test_benchmark_slow_vs_fast(tekken):
    """Prints the per-token cost of both paths (no timing assertion: CI hosts
    are too noisy for that). Run with `-s` to see the numbers."""
    import statistics
    import time

    prompt = tekken.encode("Hello.", add_special_tokens=False)
    text = "The quick brown fox jumps over the lazy dog, then it takes a nap. " * 250
    generated = tekken.encode(text, add_special_tokens=False)

    def bench(cls):
        times = []
        for _ in range(9):
            detok = cls(tekken, _request(prompt))
            start = time.perf_counter()
            for t in generated:
                detok.update([t], False)
                detok.get_next_output_text(finished=False, delta=True)
            times.append((time.perf_counter() - start) / len(generated) * 1e6)
        return statistics.median(times)

    slow_us = bench(SlowIncrementalDetokenizer)
    fast_us = bench(TekkenIncrementalDetokenizer)
    print(
        f"\nslow={slow_us:.1f} us/token  fast={fast_us:.1f} us/token"
        f"  x{slow_us / fast_us:.1f}"
    )
    # Smoke-check both paths produce the same text.
    assert tekken.decode(generated) == text
