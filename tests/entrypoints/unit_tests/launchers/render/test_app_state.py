# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

import pytest
from starlette.datastructures import State

from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers.render.app_state import init_render_app_state
from vllm.reasoning.gptoss_reasoning_parser import GptOssReasoningParser
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _render_cli_args(*argv: str) -> Namespace:
    """Parse `argv` the way `vllm launch render` does, so new serve flags
    carry their defaults instead of needing a hand-maintained `Namespace`."""
    args = make_arg_parser(FlexibleArgumentParser()).parse_args(list(argv))
    if args.model_tag is not None:
        args.model = args.model_tag
    return args


@pytest.mark.asyncio
async def test_render_app_state_uses_config_resolved_reasoning_parser():
    """gpt_oss defaults its reasoning parser through verify_and_update_config;
    the render server must pick up that resolved value like the main API
    server does, otherwise harmony markup leaks unparsed into derender output.
    """
    model_config = ModelConfig("openai/gpt-oss-20b", skip_tokenizer_init=True)
    vllm_config = VllmConfig(model_config=model_config)
    assert vllm_config.structured_outputs_config.reasoning_parser == "openai_gptoss"

    args = _render_cli_args("openai/gpt-oss-20b")
    state = State()
    await init_render_app_state(vllm_config, state, args)

    parser = state.online_renderer.parser
    assert parser is not None
    assert parser.reasoning_parser_cls is GptOssReasoningParser
    assert state.online_derenderer.parser is parser


def test_explicit_reasoning_parser_flag_wins_over_model_default():
    """An explicit --reasoning-parser must survive VllmConfig construction
    for models that define their own default (gpt_oss); the default only
    applies when the resolved value is empty."""
    from vllm.engine.arg_utils import AsyncEngineArgs

    engine_args = AsyncEngineArgs(
        model="openai/gpt-oss-20b", reasoning_parser="deepseek_r1"
    )
    model_config = engine_args.create_model_config()
    vllm_config = VllmConfig(
        model_config=model_config,
        structured_outputs_config=engine_args.create_structured_outputs_config(),
    )

    assert vllm_config.structured_outputs_config.reasoning_parser == "deepseek_r1"
