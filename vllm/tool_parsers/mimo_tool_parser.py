# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.parser.engine.registered_adapters import MiMoParserToolAdapter


class MiMoToolParser(MiMoParserToolAdapter):  # ty: ignore[unsupported-base]
    structural_tag_model = "mimo"
