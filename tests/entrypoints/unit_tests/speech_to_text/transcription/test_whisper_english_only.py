# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline unit tests for English-only Whisper (`*.en`) checkpoints (#72142)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from transformers import WhisperConfig, WhisperTokenizer

from vllm.config import ModelConfig, SpeechToTextConfig
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.model_executor.models.whisper import WhisperForConditionalGeneration
from vllm.tokenizers.registry import cached_tokenizer_from_config

pytestmark = pytest.mark.cpu_test

_SERVING_PATCH = "vllm.entrypoints.speech_to_text.base.serving"


def _create_whisper_model_config(
    tmp_path: Path,
    name: str,
    *,
    vocab_size: int,
    is_multilingual: bool | None = None,
    include_lang_and_task_tokens: bool = True,
) -> ModelConfig:
    model_dir = tmp_path / name
    model_dir.mkdir()
    vocab = {
        "<|endoftext|>": 0,
        "<|startoftranscript|>": 1,
        "<|notimestamps|>": 2,
        "<|0.00|>": 3,
        "<|startofprev|>": 4,
        "hello": 5,
    }
    added = [
        "<|endoftext|>",
        "<|startoftranscript|>",
        "<|notimestamps|>",
        "<|0.00|>",
        "<|startofprev|>",
    ]
    # Real HuggingFace English-only checkpoints (e.g. openai/whisper-small.en)
    # still retain <|en|>, <|transcribe|>, <|translate|>, and partial language
    # tokens in added_tokens.json even though is_multilingual=False.
    if include_lang_and_task_tokens:
        for tok in ("<|en|>", "<|de|>", "<|transcribe|>", "<|translate|>"):
            vocab[tok] = len(vocab)
            added.append(tok)

    tokenizer = WhisperTokenizer(vocab=vocab, merges=[])
    tokenizer.add_special_tokens({"additional_special_tokens": added})
    tokenizer.save_pretrained(model_dir)
    WhisperConfig(
        vocab_size=vocab_size,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
        decoder_start_token_id=1,
    ).save_pretrained(model_dir)
    if is_multilingual is not None:
        (model_dir / "generation_config.json").write_text(
            json.dumps({"is_multilingual": is_multilingual}),
            encoding="utf-8",
        )
    return ModelConfig(model=str(model_dir), max_model_len=448)


@pytest.mark.parametrize(
    ("name", "vocab_size", "is_multilingual", "expected_default"),
    [
        # Official HF *.en checkpoints (e.g. openai/whisper-small.en)
        ("en-with-gen-config", 51864, False, "en"),
        # Legacy/custom *.en checkpoints without generation_config.json
        ("en-no-gen-config", 51864, None, "en"),
        # Resized-vocab *.en fine-tune declaring is_multilingual=False
        ("en-resized-vocab", 51900, False, "en"),
        # Official HF multilingual checkpoints (v1/v2=51865, v3=51866)
        ("multi-with-gen-config", 51865, True, None),
        # Multilingual checkpoint without generation_config.json
        ("multi-no-gen-config", 51865, None, None),
    ],
)
def test_whisper_default_language_detection(
    tmp_path: Path,
    name: str,
    vocab_size: int,
    is_multilingual: bool | None,
    expected_default: str | None,
):
    model_config = _create_whisper_model_config(
        tmp_path,
        name,
        vocab_size=vocab_size,
        is_multilingual=is_multilingual,
        include_lang_and_task_tokens=True,
    )
    assert (
        WhisperForConditionalGeneration.get_default_language(model_config)
        == expected_default
    )


def test_whisper_get_language_token_ids_filters_missing_and_unk(tmp_path: Path):
    stripped_config = _create_whisper_model_config(
        tmp_path,
        "stripped-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=False,
    )
    partial_config = _create_whisper_model_config(
        tmp_path,
        "partial-multi",
        vocab_size=51865,
        is_multilingual=True,
        include_lang_and_task_tokens=True,
    )

    stripped_tokenizer = cached_tokenizer_from_config(stripped_config)
    partial_tokenizer = cached_tokenizer_from_config(partial_config)

    assert (
        WhisperForConditionalGeneration.get_language_token_ids(stripped_tokenizer) == []
    )
    partial_ids = WhisperForConditionalGeneration.get_language_token_ids(
        partial_tokenizer
    )
    assert partial_ids == [
        partial_tokenizer.convert_tokens_to_ids("<|en|>"),
        partial_tokenizer.convert_tokens_to_ids("<|de|>"),
    ]
    assert partial_tokenizer.unk_token_id not in partial_ids


@pytest.mark.parametrize("language", [None, "en"])
@pytest.mark.parametrize(
    ("request_prompt", "expected_prefix"),
    [("", ""), ("Prior context.", "<|startofprev|> Prior context.")],
)
def test_whisper_english_only_generation_prompt_omits_lang_and_task(
    tmp_path: Path,
    language: str | None,
    request_prompt: str,
    expected_prefix: str,
):
    # Realistic *.en checkpoint: retains <|en|> and <|transcribe|> in vocab.
    en_config = _create_whisper_model_config(
        tmp_path,
        "whisper-small-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=True,
    )
    prompt = WhisperForConditionalGeneration.get_generation_prompt(
        SpeechToTextParams(
            audio=np.zeros(160, dtype=np.float32),
            stt_config=SpeechToTextConfig(),
            model_config=en_config,
            language=language,
            task_type="transcribe",
            request_prompt=request_prompt,
        )
    )
    assert (
        prompt["decoder_prompt"]["prompt"]
        == f"{expected_prefix}<|startoftranscript|><|notimestamps|>"
    )


def test_whisper_english_only_rejects_non_english_and_translation(tmp_path: Path):
    en_config = _create_whisper_model_config(
        tmp_path,
        "whisper-small-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=True,
    )
    base_kwargs = {
        "audio": np.zeros(160, dtype=np.float32),
        "stt_config": SpeechToTextConfig(),
        "model_config": en_config,
    }

    with pytest.raises(ValueError, match="language='en'"):
        WhisperForConditionalGeneration.get_generation_prompt(
            SpeechToTextParams(language="fr", task_type="transcribe", **base_kwargs)
        )

    with pytest.raises(ValueError, match="only support transcription"):
        WhisperForConditionalGeneration.get_generation_prompt(
            SpeechToTextParams(language="en", task_type="translate", **base_kwargs)
        )


def test_whisper_multilingual_generation_prompt_unchanged(tmp_path: Path):
    multi_config = _create_whisper_model_config(
        tmp_path,
        "whisper-multi",
        vocab_size=51865,
        is_multilingual=True,
        include_lang_and_task_tokens=True,
    )
    prompt = WhisperForConditionalGeneration.get_generation_prompt(
        SpeechToTextParams(
            audio=np.zeros(160, dtype=np.float32),
            stt_config=SpeechToTextConfig(),
            model_config=multi_config,
            language="en",
            task_type="transcribe",
            request_prompt="Hello.",
        )
    )
    assert prompt["decoder_prompt"]["prompt"] == (
        "<|startofprev|> Hello."
        "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>"
    )

    with pytest.raises(ValueError, match="Language must be specified"):
        WhisperForConditionalGeneration.get_generation_prompt(
            SpeechToTextParams(
                audio=np.zeros(160, dtype=np.float32),
                stt_config=SpeechToTextConfig(),
                model_config=multi_config,
                language=None,
                task_type="transcribe",
            )
        )


def test_parse_language_detection_output_raises_value_error(tmp_path: Path):
    multi_config = _create_whisper_model_config(
        tmp_path,
        "whisper-multi",
        vocab_size=51865,
        is_multilingual=True,
        include_lang_and_task_tokens=True,
    )
    tokenizer = cached_tokenizer_from_config(multi_config)
    en_id = tokenizer.convert_tokens_to_ids("<|en|>")
    hello_id = tokenizer.convert_tokens_to_ids("hello")

    assert (
        WhisperForConditionalGeneration.parse_language_detection_output(
            [en_id], tokenizer
        )
        == "en"
    )
    with pytest.raises(ValueError, match="returned no tokens"):
        WhisperForConditionalGeneration.parse_language_detection_output([], tokenizer)
    with pytest.raises(ValueError, match="Unexpected token"):
        WhisperForConditionalGeneration.parse_language_detection_output(
            [hello_id], tokenizer
        )
    with pytest.raises(ValueError, match="Unsupported language code"):
        WhisperForConditionalGeneration.parse_language_detection_output(
            [tokenizer.convert_tokens_to_ids("<|endoftext|>")], tokenizer
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("language", [None, "en"])
@pytest.mark.parametrize("response_format", ["json", "verbose_json"])
async def test_english_only_serving_skips_language_detection(
    tmp_path: Path, language: str | None, response_format: str
):
    en_config = _create_whisper_model_config(
        tmp_path,
        "whisper-small-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=True,
    )
    audio = np.zeros(160, dtype=np.float32)

    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving._decode_and_chunk_speech_async = AsyncMock(return_value=([audio], 0.01))
    serving._detect_language = AsyncMock(
        side_effect=AssertionError("should not detect language on English-only model")
    )
    serving.asr_config = SpeechToTextConfig()
    serving.model_cls = WhisperForConditionalGeneration
    serving.model_config = en_config
    serving.task_type = "transcribe"  # type: ignore[misc]
    serving.renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(side_effect=lambda prompts: prompts)
    )

    request = SimpleNamespace(
        language=language,
        to_language=None,
        response_format=response_format,
        build_stt_params=lambda **kwargs: SpeechToTextParams(
            language=request.language, **kwargs
        ),
    )

    with patch(f"{_SERVING_PATCH}.parse_model_prompt", side_effect=lambda _mc, p: p):
        engine_inputs, _, _ = await serving._preprocess_speech_to_text(
            request=request,
            audio_data=b"\x00",
            request_id="req-en",
        )

    assert request.language == "en"
    serving._detect_language.assert_not_awaited()
    expected_prompt = (
        "<|startoftranscript|><|0.00|>"
        if response_format == "verbose_json"
        else "<|startoftranscript|><|notimestamps|>"
    )
    assert engine_inputs[0]["decoder_prompt"]["prompt"] == expected_prompt


@pytest.mark.asyncio
async def test_english_only_serving_rejects_translation_without_detecting(
    tmp_path: Path,
):
    en_config = _create_whisper_model_config(
        tmp_path,
        "whisper-small-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=True,
    )
    audio = np.zeros(160, dtype=np.float32)

    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving._decode_and_chunk_speech_async = AsyncMock(return_value=([audio], 0.01))
    serving._detect_language = AsyncMock(
        side_effect=AssertionError("should not detect language on English-only model")
    )
    serving.asr_config = SpeechToTextConfig()
    serving.model_cls = WhisperForConditionalGeneration
    serving.model_config = en_config
    serving.task_type = "translate"  # type: ignore[misc]
    serving.renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(side_effect=lambda prompts: prompts)
    )

    request = SimpleNamespace(
        language=None,
        to_language=None,
        response_format="json",
        build_stt_params=lambda **kwargs: SpeechToTextParams(
            language=request.language, **kwargs
        ),
    )

    with pytest.raises(ValueError, match="only support transcription"):
        await serving._preprocess_speech_to_text(
            request=request,
            audio_data=b"\x00",
            request_id="req-en-translate",
        )

    serving._detect_language.assert_not_awaited()


@pytest.mark.asyncio
async def test_multilingual_serving_still_runs_language_detection(tmp_path: Path):
    multi_config = _create_whisper_model_config(
        tmp_path,
        "whisper-multi",
        vocab_size=51865,
        is_multilingual=True,
        include_lang_and_task_tokens=True,
    )
    audio = np.zeros(160, dtype=np.float32)

    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving._decode_and_chunk_speech_async = AsyncMock(return_value=([audio], 0.01))
    serving._detect_language = AsyncMock(return_value="de")
    serving.asr_config = SpeechToTextConfig()
    serving.model_cls = WhisperForConditionalGeneration
    serving.model_config = multi_config
    serving.task_type = "transcribe"  # type: ignore[misc]
    serving.renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(side_effect=lambda prompts: prompts)
    )

    request = SimpleNamespace(
        language=None,
        to_language=None,
        response_format="json",
        build_stt_params=lambda **kwargs: SpeechToTextParams(
            language=request.language, **kwargs
        ),
    )

    with patch(f"{_SERVING_PATCH}.parse_model_prompt", side_effect=lambda _mc, p: p):
        engine_inputs, _, _ = await serving._preprocess_speech_to_text(
            request=request,
            audio_data=b"\x00",
            request_id="req-multi",
        )

    assert request.language == "de"
    serving._detect_language.assert_awaited_once()
    assert (
        engine_inputs[0]["decoder_prompt"]["prompt"]
        == "<|startoftranscript|><|de|><|transcribe|><|notimestamps|>"
    )


@pytest.mark.asyncio
async def test_detect_language_raises_clear_error_when_no_language_tokens(
    tmp_path: Path,
):
    stripped_config = _create_whisper_model_config(
        tmp_path,
        "stripped-en",
        vocab_size=51864,
        is_multilingual=False,
        include_lang_and_task_tokens=False,
    )
    stripped_tokenizer = cached_tokenizer_from_config(stripped_config)

    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving.asr_config = SpeechToTextConfig()
    serving.tokenizer = stripped_tokenizer
    serving.model_cls = WhisperForConditionalGeneration
    serving.engine_client = SimpleNamespace(
        generate=Mock(
            side_effect=AssertionError("should fail before calling engine_client")
        )
    )

    with pytest.raises(ValueError, match="does not define any supported language"):
        await serving._detect_language(
            np.zeros(160, dtype=np.float32), "req-no-lang-tokens"
        )
