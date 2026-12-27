# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock

import pytest
from starlette.datastructures import State
from transformers import Gemma3nConfig

from tests.config_utils import create_test_model_config
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.speech_to_text.factories import init_speech_to_text_state
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize("workers", [1, 3])
def test_max_audio_preprocess_workers_sizes_both_pools(workers):
    """The flag must reach the thread pool of each audio endpoint."""
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(
        ["--max-audio-preprocess-workers", str(workers)]
    )
    engine_client = MagicMock()
    engine_client.model_config = create_test_model_config(
        Gemma3nConfig(architectures=["Gemma3nForConditionalGeneration"])
    )
    state = State()
    state.openai_serving_models = OpenAIServingModels(
        engine_client, [BaseModelPath(name="audio", model_path="audio")]
    )

    init_speech_to_text_state(engine_client, state, args, None, ("transcription",))

    for serving in (
        state.openai_serving_transcription,
        state.openai_serving_translation,
    ):
        assert serving._preprocess_executor._max_workers == workers
        serving.shutdown()
