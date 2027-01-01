# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

from starlette.datastructures import State

from vllm.config import VllmConfig
from vllm.entrypoints.common.cli_args import (
    resolve_default_chat_template_kwargs,
    resolve_skip_model_name_validation,
)
from vllm.entrypoints.mcp.tool_server import init_tool_server
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIModelRegistry
from vllm.entrypoints.scale_out.factories import init_render_state
from vllm.entrypoints.scale_out.render.fingerprint import (
    render_fingerprint_settings,
)
from vllm.entrypoints.serve.tokenize.serving import ServingTokenization
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.logger import init_logger
from vllm.plugins.endpoint_plugins.interface import init_endpoint_plugins_state
from vllm.renderers import renderer_from_config
from vllm.renderers.chat_utils import ChatTemplateConfig, load_chat_template
from vllm.renderers.fingerprint import raw_chat_template
from vllm.renderers.online_derenderer import OnlineDerenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.renderers.types import MultiModalRequestPolicy

logger = init_logger(__name__)


async def init_render_app_state(
    vllm_config: VllmConfig,
    state: State,
    args: Namespace,
) -> None:
    """Initialise FastAPI app state for a CPU-only render server.

    Unlike `init_app_state` this function does not require an
    `EngineClient`; it bootstraps the
    preprocessing pipeline (renderer, input_processor)
    directly from the `VllmConfig`.
    """
    served_model_names = args.served_model_name or [args.model]
    model_registry = OpenAIModelRegistry(
        model_config=vllm_config.model_config,
        base_model_paths=[
            BaseModelPath(name=name, model_path=args.model)
            for name in served_model_names
        ],
        skip_model_name_validation=resolve_skip_model_name_validation(
            args.skip_model_name_validation
        ),
    )

    if args.enable_log_requests:
        request_logger = RequestLogger(max_log_len=args.max_log_len)
    else:
        request_logger = None

    renderer = renderer_from_config(vllm_config)
    resolved_chat_template = load_chat_template(args.chat_template)
    default_chat_template_kwargs = resolve_default_chat_template_kwargs(
        args, tokenizer_mode=vllm_config.model_config.tokenizer_mode
    )
    state.tool_server = await init_tool_server(args)

    # The config-resolved reasoning parser carries both the CLI flag (merged
    # in the entrypoint via `create_structured_outputs_config`) and any
    # model-specific default applied by `verify_and_update_config`
    # (e.g. "openai_gptoss" for gpt_oss), matching the main API server.
    # Keep `args.reasoning_parser` as the first source so callers that build
    # a VllmConfig without that merge still honor an explicit flag.
    reasoning_parser = (
        args.reasoning_parser or vllm_config.structured_outputs_config.reasoning_parser
    )

    # Entrypoints in this app share this renderer instance.
    # Set shared chat template defaults here once at startup.
    # If an entrypoint needs different defaults, override them separately.
    chat_template_config = ChatTemplateConfig(
        chat_template=resolved_chat_template,
        raw_chat_template=raw_chat_template(args.chat_template),
        chat_template_content_format=args.chat_template_content_format,
        trust_request_chat_template=args.trust_request_chat_template,
        default_chat_template_kwargs=default_chat_template_kwargs,
        reasoning_effort_map=args.reasoning_effort_map,
        constitution=args.constitution,
        constitution_mode=args.constitution_mode,
    )
    renderer.set_chat_template_config(chat_template_config)
    from vllm.renderers.constitution import constitution_sha256

    state.constitution_sha256 = (
        constitution_sha256(chat_template_config.constitution)
        if chat_template_config.constitution
        else None
    )
    if state.constitution_sha256:
        logger.info(
            "Constitution active: sha256=%s (~%d tokens)",
            state.constitution_sha256,
            len(chat_template_config.constitution) // 4,
        )
    renderer.set_mm_request_policy(
        MultiModalRequestPolicy(trust_request_mm_kwargs=args.trust_request_mm_kwargs)
    )

    state.online_renderer = OnlineRenderer(
        model_config=vllm_config.model_config,
        renderer=renderer,
        request_logger=request_logger,
        enable_prompt_token_ids=args.enable_prompt_token_ids,
        enable_auto_tools=args.enable_auto_tool_choice,
        exclude_tools_when_tool_choice_none=args.exclude_tools_when_tool_choice_none,
        tool_parser=args.tool_call_parser,
        tool_strict_level=args.tool_strict_level,
        reasoning_parser=reasoning_parser,
        log_error_stack=args.log_error_stack,
    )
    state.online_renderer.warmup()

    state.online_derenderer = OnlineDerenderer(
        online_renderer=state.online_renderer,
        response_role=args.response_role,
        return_tokens_as_token_ids=args.return_tokens_as_token_ids,
    )

    fingerprint_settings = await render_fingerprint_settings(
        args, state.online_renderer
    )
    if fingerprint_settings is not None:
        renderer.set_fingerprint_settings(fingerprint_settings)

    state.openai_serving_models = model_registry
    state.serving_tokenization = ServingTokenization(
        model_registry,
        state.online_renderer,
        request_logger=request_logger,
        max_tokenize_tokens=args.max_tokenize_tokens,
    )

    init_render_state(
        state,
        request_logger,
        disabled_thinking_effort=args.anthropic_disabled_thinking_effort,
    )

    state.vllm_config = vllm_config
    # Disable stats logging — there is no engine to poll.
    state.log_stats = False
    state.engine_client = None
    state.args = args
    state.enable_server_load_tracking = False
    state.server_load_metrics = 0

    # No `EngineClient` exists for the render server, so plugins get `None` and
    # must handle it themselves (see `EndpointPlugin.init_state`).
    await init_endpoint_plugins_state(None, state, args)
