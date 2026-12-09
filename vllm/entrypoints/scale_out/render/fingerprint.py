# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Server settings of the `render_fingerprint` that come from the CLI."""

from argparse import Namespace
from typing import TYPE_CHECKING

from vllm.renderers.fingerprint import RenderFingerprintSettings

if TYPE_CHECKING:
    from vllm.renderers.online_renderer import OnlineRenderer


def _configured_reasoning_parser(args: Namespace) -> str | None:
    """The parser set by `--reasoning-parser` or `--structured-outputs-config`.

    `validate_parsed_serve_args` keeps it, because a model's default parser is
    later resolved into `args.structured_outputs_config` and must stay out.
    """
    configured = getattr(args, "_configured_reasoning_parser", args.reasoning_parser)
    return configured or None


async def render_fingerprint_settings(
    args: Namespace, online_renderer: "OnlineRenderer"
) -> RenderFingerprintSettings | None:
    """Gather the settings of the fingerprint that the renderer does not hold.

    Args:
        args: Parsed CLI arguments; flags are recorded as configured.
        online_renderer: Renders the probe prompts that show what
            `--anthropic-disabled-thinking-effort` does to a prompt.

    Returns:
        The settings, or None for a server without a tokenizer, which renders
        nothing to probe and has no fingerprint.

    """
    from vllm.entrypoints.anthropic.serving import DisabledThinkingEffortResolver

    renderer = online_renderer.renderer
    if renderer.tokenizer is None:
        return None

    disabled_thinking_effort = await DisabledThinkingEffortResolver(
        online_renderer, args.anthropic_disabled_thinking_effort
    ).rendered_effort()
    return RenderFingerprintSettings(
        tokenizer_mode=args.tokenizer_mode,
        config_format=args.config_format,
        trust_remote_code=args.trust_remote_code,
        reasoning_parser=_configured_reasoning_parser(args),
        exclude_tools_when_tool_choice_none=args.exclude_tools_when_tool_choice_none,
        hf_overrides=args.hf_overrides,
        mm_processor_kwargs=args.mm_processor_kwargs,
        media_io_kwargs=args.media_io_kwargs,
        anthropic_disabled_thinking_effort=disabled_thinking_effort,
    )
