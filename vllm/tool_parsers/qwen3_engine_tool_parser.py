# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.registered_adapters import (
    Qwen3ParserToolAdapter,
    Qwen3StrictParserToolAdapter,
)


class Qwen3EngineToolParser(Qwen3ParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "qwen_3_coder"


class Qwen3StrictEngineToolParser(
    Qwen3StrictParserToolAdapter  # ty: ignore[unsupported-base]
):
    structural_tag_model = "qwen_3_coder"
