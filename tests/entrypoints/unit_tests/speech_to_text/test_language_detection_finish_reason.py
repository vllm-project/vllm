# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engine-side finish reasons during Whisper language detection.

A language-detection request that finishes with `abort` or `error` produces
no tokens; parsing must not index into an empty token list (issue #79586).
"""

import json

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers import models as tokenizer_models
from transformers import (
    TokenizersBackend,
    WhisperConfig,
    WhisperFeatureExtractor,
)

from vllm.config import ModelConfig
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.speech_to_text.base.serving import SpeechToTextBaseServing
from vllm.exceptions import GenerationError, RetryableRequestError
from vllm.model_executor.models.whisper import WhisperForConditionalGeneration
from vllm.outputs import CompletionOutput, RequestOutput

pytestmark = pytest.mark.cpu_test

# Matches the vocabulary built in `whisper_model_config`.
_EN_TOKEN_ID = 2 + list(WhisperForConditionalGeneration.supported_languages).index("en")


@pytest.fixture(scope="module")
def whisper_model_config(tmp_path_factory):
    """A real Whisper ModelConfig backed by local files, no Hub access."""
    model_dir = tmp_path_factory.mktemp("whisper_stt")
    WhisperConfig(architectures=["WhisperForConditionalGeneration"]).save_pretrained(
        model_dir
    )
    WhisperFeatureExtractor().save_pretrained(model_dir)

    vocab = {"[UNK]": 0, "<|startoftranscript|>": 1}
    for i, lang in enumerate(WhisperForConditionalGeneration.supported_languages):
        vocab[f"<|{lang}|>"] = i + 2
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(
            tokenizer_models.WordLevel(vocab=vocab, unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        pad_token="[UNK]",
        eos_token="[UNK]",
        bos_token="[UNK]",
    )
    tokenizer.save_pretrained(model_dir)
    config_path = model_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text())
    config["tokenizer_class"] = "TokenizersBackend"
    config_path.write_text(json.dumps(config))

    return ModelConfig(model=str(model_dir), tokenizer=str(model_dir))


class _FinishedEngine:
    """Engine stub (external service) yielding one finished RequestOutput."""

    def __init__(self, model_config, output):
        self.model_config = model_config
        self.renderer = None
        self.input_processor = None
        self._output = output

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        yield self._output

    async def abort(self, request_id):
        pass


def _finished_output(finish_reason, token_ids):
    return RequestOutput(
        request_id="lang-detect",
        prompt=None,
        prompt_token_ids=[1],
        prompt_logprobs=None,
        outputs=[
            CompletionOutput(
                index=0,
                text="",
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
            )
        ],
        finished=True,
    )


@pytest.fixture
def make_serving(whisper_model_config):
    servings = []

    def _make(output):
        engine = _FinishedEngine(whisper_model_config, output)
        models = OpenAIServingModels(
            engine,
            [BaseModelPath(name="whisper", model_path=whisper_model_config.model)],
        )
        serving = SpeechToTextBaseServing(engine, models, request_logger=None)
        servings.append(serving)
        return serving

    yield _make
    for serving in servings:
        serving.shutdown()


@pytest.mark.asyncio
async def test_aborted_language_detection_is_retryable(make_serving):
    serving = make_serving(_finished_output("abort", []))
    with pytest.raises(RetryableRequestError):
        await serving._detect_language(np.zeros(1600, dtype=np.float32), "req")


@pytest.mark.asyncio
async def test_errored_language_detection_raises_generation_error(make_serving):
    serving = make_serving(_finished_output("error", []))
    with pytest.raises(GenerationError) as exc_info:
        await serving._detect_language(np.zeros(1600, dtype=np.float32), "req")
    assert not isinstance(exc_info.value, RetryableRequestError)


@pytest.mark.asyncio
async def test_finished_language_detection_returns_language(make_serving):
    serving = make_serving(_finished_output("stop", [_EN_TOKEN_ID]))
    lang = await serving._detect_language(np.zeros(1600, dtype=np.float32), "req")
    assert lang == "en"
