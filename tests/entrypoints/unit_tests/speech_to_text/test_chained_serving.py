# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for chained previous-chunk context in STT serving."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from vllm.config.speech_to_text import SpeechToTextConfig
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text.split())))

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(f"w{i}" for i in token_ids)


def _output(text: str) -> RequestOutput:
    return RequestOutput(
        request_id="test",
        prompt="",
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text=text,
                token_ids=[],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            )
        ],
        finished=True,
    )


class _StubModel:
    supports_previous_chunk_context = True
    supports_explicit_language_detection = False
    no_space_languages: frozenset[str] = frozenset()

    @classmethod
    def get_generation_prompt(cls, params):
        # Mimic Whisper's startofprev format so we can inspect the prompt.
        context = " ".join(
            p for p in (params.request_prompt, params.previous_text) if p
        )
        return {
            "encoder_prompt": {"prompt": "", "multi_modal_data": {}},
            "decoder_prompt": {
                "prompt": (
                    (f"<|startofprev|> {context}" if context else "")
                    + f"<|startoftranscript|><|{params.language}|><|notimestamps|>"
                )
            },
        }


@pytest.mark.asyncio
async def test_chained_preprocess_feeds_previous_transcript_to_next_prompt():
    """Chunk N's transcript becomes chunk N+1's previous_text."""
    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving.asr_config = SpeechToTextConfig(
        enable_previous_chunk_context=True,
        previous_context_max_tokens=200,
    )
    serving.model_cls = _StubModel
    serving.model_config = SimpleNamespace(max_model_len=8192, is_encoder_decoder=True)
    serving.tokenizer = _FakeTokenizer()
    serving.task_type = "transcribe"
    serving.default_sampling_params = {}
    serving.enable_force_include_usage = False

    chunks = [
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
        np.zeros(100, dtype=np.float32),
    ]
    serving._decode_and_chunk_speech_async = AsyncMock(return_value=(chunks, 90.0))

    # Capture the prompt passed to build_stt_params via a fake request.
    seen_prev: list[str] = []

    def build_stt_params(
        *, audio, stt_config, model_config, task_type, previous_text=""
    ):
        seen_prev.append(previous_text)
        return SimpleNamespace(
            audio=audio,
            stt_config=stt_config,
            model_config=model_config,
            language="en",
            task_type=task_type,
            request_prompt="custom vocab",
            previous_text=previous_text,
        )

    request = SimpleNamespace(
        language="en",
        response_format="json",
        build_stt_params=build_stt_params,
    )
    serving._log_inputs = MagicMock()
    serving.renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(side_effect=lambda ps: [{"prompt": ps}])
    )
    serving._get_trace_headers = AsyncMock(return_value=None)

    texts = [
        "first chunk transcript",
        "second chunk transcript",
        "third chunk transcript",
    ]

    async def fake_generate(prompt, sampling_params, request_id, **kwargs):
        # Synchronous observation: the prompt for chunk N must already
        # contain chunk N-1's transcript at generation time.
        idx = len(seen_prev) - 1
        if idx > 0:
            decoder = prompt["prompt"][0]["decoder_prompt"]["prompt"]
            assert texts[idx - 1] in decoder
        yield _output(texts[idx])

    serving.engine_client = SimpleNamespace(generate=fake_generate)

    (
        engine_inputs,
        duration,
        offsets,
        all_outputs,
        req_ids,
    ) = await serving._chained_preprocess_and_generate(
        audio_data=b"fake",
        request=request,
        request_id="req-1",
        raw_request=None,
        lora_request=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(max_tokens=64),
    )

    assert seen_prev == ["", "first chunk transcript", "second chunk transcript"]
    assert duration == 90.0
    assert len(offsets) == 3
    assert len(engine_inputs) == 3
    assert [o[0].outputs[0].text for o in all_outputs] == texts
    assert req_ids == ["req-1-0", "req-1-1", "req-1-2"]


@pytest.mark.asyncio
async def test_chained_preprocess_truncates_context_to_budget():
    """Long transcripts are truncated to the most recent tokens."""
    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving.asr_config = SpeechToTextConfig(
        enable_previous_chunk_context=True,
        previous_context_max_tokens=5,
    )
    serving.model_cls = _StubModel
    serving.model_config = SimpleNamespace(max_model_len=8192, is_encoder_decoder=True)
    serving.tokenizer = _FakeTokenizer()
    serving.task_type = "transcribe"
    serving.default_sampling_params = {}
    serving.enable_force_include_usage = False

    chunks = [np.zeros(100, dtype=np.float32) for _ in range(2)]
    serving._decode_and_chunk_speech_async = AsyncMock(return_value=(chunks, 60.0))
    seen_prev: list[str] = []

    def build_stt_params(
        *, audio, stt_config, model_config, task_type, previous_text=""
    ):
        seen_prev.append(previous_text)
        return SimpleNamespace(
            audio=audio,
            stt_config=stt_config,
            model_config=model_config,
            language="en",
            task_type=task_type,
            request_prompt="",
            previous_text=previous_text,
        )

    request = SimpleNamespace(
        language="en",
        response_format="json",
        build_stt_params=build_stt_params,
    )
    serving._log_inputs = MagicMock()
    serving.renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(side_effect=lambda ps: [{"prompt": ps}])
    )
    serving._get_trace_headers = AsyncMock(return_value=None)

    long_text = " ".join(f"word{i}" for i in range(20))

    async def fake_generate(prompt, sampling_params, request_id, **kwargs):
        idx = len(seen_prev) - 1
        yield _output(long_text if idx == 0 else "ok")

    serving.engine_client = SimpleNamespace(generate=fake_generate)

    await serving._chained_preprocess_and_generate(
        audio_data=b"fake",
        request=request,
        request_id="req-2",
        raw_request=None,
        lora_request=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(max_tokens=64),
    )

    # 20 words truncated to last 5 (mapped to w15..w19 by FakeTokenizer).
    assert seen_prev == ["", "w15 w16 w17 w18 w19"]


def test_uses_previous_chunk_context_conditions():
    serving = SpeechToTextBaseServing.__new__(SpeechToTextBaseServing)
    serving.asr_config = SpeechToTextConfig(enable_previous_chunk_context=False)
    serving.model_cls = _StubModel
    req = SimpleNamespace(use_beam_search=False)
    assert serving._uses_previous_chunk_context(req) is False

    serving.asr_config = SpeechToTextConfig(enable_previous_chunk_context=True)
    assert serving._uses_previous_chunk_context(req) is True

    # Beam search is excluded.
    req_beam = SimpleNamespace(use_beam_search=True)
    assert serving._uses_previous_chunk_context(req_beam) is False

    # Models that don't opt in are excluded.
    serving.model_cls = SimpleNamespace(supports_previous_chunk_context=False)
    assert serving._uses_previous_chunk_context(req) is False
