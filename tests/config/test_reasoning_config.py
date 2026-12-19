# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
from pathlib import Path
from queue import Queue

import pytest

from vllm.config import (
    ModelConfig,
    ReasoningConfig,
    StructuredOutputsConfig,
    VllmConfig,
    replace,
)
from vllm.reasoning import ReasoningParserManager

MODEL = "vllm/llama-68m"  # public; only its config and tokenizer files are fetched
PARSER = "config_test_reasoning"
# An end string but no start string: the token ids stay uninitialized, so the
# parser's name is looked up again wherever the config is rebuilt.
PLUGIN = f'''
from vllm.reasoning import ReasoningParser, ReasoningParserManager


@ReasoningParserManager.register_module("{PARSER}")
class ConfigTestReasoningParser(ReasoningParser):
    @property
    def reasoning_end_str(self):
        return "</think>"

    def is_reasoning_end(self, input_ids):
        return False

    def extract_content_ids(self, input_ids):
        return input_ids

    def extract_reasoning(self, model_output, request):
        return None, model_output

    def extract_reasoning_streaming(self, *args, **kwargs):
        return None
'''


def _rebuild(vllm_config: VllmConfig, found: Queue[str]) -> None:
    replace(vllm_config)
    found.put(ReasoningParserManager.get_reasoning_parser(PARSER).__name__)


@pytest.mark.cpu_test
def test_plugin_parser_is_found_where_the_config_is_rebuilt(tmp_path: Path):
    plugin = tmp_path / "reasoning_parser_plugin.py"
    plugin.write_text(PLUGIN)
    # The entrypoints import the plugin before the engine config is built.
    ReasoningParserManager.import_reasoning_parser(str(plugin))
    vllm_config = VllmConfig(
        model_config=ModelConfig(MODEL),
        reasoning_config=ReasoningConfig(reasoning_parser=PARSER),
        structured_outputs_config=StructuredOutputsConfig(
            reasoning_parser_plugin=str(plugin)
        ),
    )

    # A spawned worker gets the config from another process and rebuilds it,
    # as the DFlash loader does for the draft model.
    context = multiprocessing.get_context("spawn")
    found: Queue[str] = context.Queue()
    worker = context.Process(target=_rebuild, args=(vllm_config, found), daemon=True)
    worker.start()
    worker.join(timeout=300)
    assert worker.exitcode == 0, "the worker could not resolve the plugin parser"
    assert found.get() == "ConfigTestReasoningParser"
