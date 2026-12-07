# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for Whisper previous-chunk context (#25750)."""

from __future__ import annotations

import numpy as np

from vllm.config.speech_to_text import SpeechToTextConfig, SpeechToTextParams
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.model_executor.models.whisper import WhisperForConditionalGeneration


class _FakeTokenizer:
    """Minimal tokenizer: one token per whitespace-separated word."""

    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(f"w{i}" for i in token_ids)


# --- Whisper prompt construction -------------------------------------------


def _params(prompt: str, previous_text: str) -> SpeechToTextParams:
    return SpeechToTextParams(
        audio=np.zeros(100, dtype=np.float32),
        stt_config=SpeechToTextConfig(),
        model_config=None,  # type: ignore[arg-type]
        language="en",
        task_type="transcribe",
        request_prompt=prompt,
        previous_text=previous_text,
    )


def test_whisper_prompt_includes_previous_text_after_user_prompt():
    prompt = WhisperForConditionalGeneration.get_generation_prompt(
        _params("custom vocabulary", "previous chunk transcript")
    )
    decoder = prompt["decoder_prompt"]["prompt"]
    assert decoder.startswith(
        "<|startofprev|> custom vocabulary previous chunk transcript"
    )
    assert decoder.endswith(
        "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )


def test_whisper_prompt_without_context_unchanged():
    prompt = WhisperForConditionalGeneration.get_generation_prompt(
        _params("custom vocabulary", "")
    )
    assert prompt["decoder_prompt"]["prompt"] == (
        "<|startofprev|> custom vocabulary"
        "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )


def test_whisper_prompt_empty_prompt_and_context():
    prompt = WhisperForConditionalGeneration.get_generation_prompt(
        _params("", "")
    )
    assert prompt["decoder_prompt"]["prompt"] == (
        "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )


def test_whisper_declares_previous_context_support():
    assert WhisperForConditionalGeneration.supports_previous_chunk_context is True


# --- Truncation -------------------------------------------------------------


def test_truncate_previous_context_keeps_tail_within_budget():
    text = " ".join(f"word{i}" for i in range(20))
    out = SpeechToTextBaseServing._truncate_previous_context(
        text, _FakeTokenizer(), max_tokens=5
    )
    assert out == "w15 w16 w17 w18 w19"


def test_truncate_previous_context_short_text_unchanged():
    text = "short transcript"
    assert (
        SpeechToTextBaseServing._truncate_previous_context(
            text, _FakeTokenizer(), max_tokens=10
        )
        == text
    )


def test_truncate_previous_context_zero_budget():
    assert (
        SpeechToTextBaseServing._truncate_previous_context(
            "anything", _FakeTokenizer(), max_tokens=0
        )
        == ""
    )


# --- Config default ---------------------------------------------------------


def test_previous_chunk_context_disabled_by_default():
    assert SpeechToTextConfig().enable_previous_chunk_context is False
    assert SpeechToTextConfig().previous_context_max_tokens == 200
