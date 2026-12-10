# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.registered_adapters import LlamaJsonParserToolAdapter


class LlamaJsonEngineToolParser(LlamaJsonParserToolAdapter):
    structural_tag_model = "llama"
